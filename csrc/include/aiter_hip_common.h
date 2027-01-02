// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

#ifdef _WIN32
#define AITER_C_ITFS extern "C" __declspec(dllexport)
#else
#define AITER_C_ITFS extern "C" __attribute__((visibility("default")))
#endif

#include "aiter_enum.h"
#include "aiter_logger.h"
#if !ENABLE_CK
#include "ck_tile_shim.h"
#else
#include "ck_tile/core.hpp"
#endif
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <hip/hip_runtime.h>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <utility>
#ifdef AITER_EMBEDDED_HSA_HEADER
#include AITER_EMBEDDED_HSA_HEADER
#endif

// ROCm 6.x HIP headers do not declare __syncwarp(); ROCm 7 does. Same lowering as the
// ROCm 7 version: wavefront-scope release fence, wave barrier, acquire fence.
#if defined(__HIPCC__) && defined(HIP_VERSION_MAJOR) && HIP_VERSION_MAJOR < 7
__device__ __forceinline__ void __syncwarp()
{
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}
#endif

namespace aiter_detail {

inline thread_local bool g_aiter_can_throw = false;

// Makes AITER_CHECK throw instead of abort() for the duration of a scope, and
// restores the previous mode on exit. Use at entry points that are reached from
// a language binding, where a failed check has to surface as a catchable error
// rather than take the process down. Save/restore rather than a plain store:
// the flag is thread-local, and a binding thread is shared with other ops.
class AiterThrowGuard
{
    public:
    AiterThrowGuard() : prev_(g_aiter_can_throw) { g_aiter_can_throw = true; }
    ~AiterThrowGuard() noexcept { g_aiter_can_throw = prev_; }
    AiterThrowGuard(const AiterThrowGuard&)            = delete;
    AiterThrowGuard& operator=(const AiterThrowGuard&) = delete;

    private:
    bool prev_;
};

template <typename... Args>
[[noreturn, gnu::noinline]] inline void
aiter_check_fatal(const char* file, size_t line, Args&&... args)
{
    std::cerr << "[AITER] " << file << ":" << line << " ";
    (std::cerr << ... << std::forward<Args>(args)) << std::endl;
    std::abort();
}

template <typename... Args>
[[noreturn]] inline void check_fail(const char* file, int line, Args&&... args)
{
    std::ostringstream oss;
    oss << "[AITER] " << file << ":" << line;
    if constexpr(sizeof...(Args) > 0)
    {
        oss << " ";
        (oss << ... << std::forward<Args>(args));
    }
    else
    {
        oss << " check failed";
    }
    std::string msg = oss.str();
    std::cerr << msg << std::endl;
    if(g_aiter_can_throw)
    {
        throw std::runtime_error(std::move(msg));
    }
    std::abort();
}
} // namespace aiter_detail

#define AITER_CHECK(x, ...)                                                          \
    do                                                                               \
    {                                                                                \
        if(!(x)) [[unlikely]]                                                        \
        {                                                                            \
            aiter_detail::check_fail(__FILE__, __LINE__ __VA_OPT__(, ) __VA_ARGS__); \
        }                                                                            \
    } while(0)

// Fatal on any HIP error -- use for init/teardown/resource management where
// failure means unrecoverable state.
#define HIP_CALL(call)                                                                  \
    do                                                                                  \
    {                                                                                   \
        hipError_t err = call;                                                          \
        if(err != hipSuccess) [[unlikely]]                                              \
        {                                                                               \
            aiter_detail::aiter_check_fatal(__FILE__,                                   \
                                            __LINE__,                                   \
                                            "fail to call " #call " ---> [HIP error](", \
                                            hipGetErrorString(err),                     \
                                            ')');                                       \
        }                                                                               \
    } while(0)

// Launch-specific HIP error handling.
// - hipErrorInvalidValue is treated as recoverable because it commonly means
//   a software configuration problem (for example invalid grid/block dims)
//   that tuning code can catch and skip without leaving the GPU in a bad state.
// - All other launch failures remain fatal because they may indicate runtime
//   or hardware problems after which continuing is unsafe.
#define HIP_CALL_LAUNCH(call)                                                               \
    do                                                                                      \
    {                                                                                       \
        hipError_t err = call;                                                              \
        if(err != hipSuccess) [[unlikely]]                                                  \
        {                                                                                   \
            if(err == hipErrorInvalidValue)                                                 \
            {                                                                               \
                aiter_detail::check_fail(__FILE__,                                          \
                                         __LINE__,                                          \
                                         "fail to call " #call " ---> [HIP error](",        \
                                         hipGetErrorString(err),                            \
                                         ')');                                              \
            }                                                                               \
            else                                                                            \
            {                                                                               \
                aiter_detail::aiter_check_fatal(__FILE__,                                   \
                                                __LINE__,                                   \
                                                "fail to call " #call " ---> [HIP error](", \
                                                hipGetErrorString(err),                     \
                                                ')');                                       \
            }                                                                               \
        }                                                                                   \
    } while(0)

struct p3
{
    unsigned int _p0;
    unsigned int _p1;
    unsigned int _p2;
};
struct p2
{
    unsigned int _p0;
    unsigned int _p1;
};
struct p1
{
    unsigned int _p0;
};

struct AiterAsmKernelArgs
{
    void* args_ptr;
    size_t* arg_size_ptr;
    int gdx;
    int gdy;
    int gdz;
    int bdx;
    int bdy;
    int bdz;
    const hipStream_t stream;
    // Optional workgroup-cluster dims (gfx1250+). Default 1x1x1 = clusters off
    // (plain hipModuleLaunchKernel). Any dim > 1 launches via hipDrvLaunchKernelEx
    // with a hipLaunchAttributeClusterDimension attribute; each cluster dim must
    // evenly divide the corresponding grid dim.
    int cluster_x = 1;
    int cluster_y = 1;
    int cluster_z = 1;

    unsigned int smem = 0;
};

static const std::string get_gpu_arch();

namespace aiter_detail {
// Taken from
// https://github.com/llvm/llvm-project/blob/b0230f59969b9e8e7e0aff44cd34718987098462/llvm/lib/Frontend/Offloading/OffloadWrapper.cpp#L226
struct FatBinaryWrapper
{
    uint32_t magic     = 0x48495046; // "HIPF";
    uint32_t version   = 1;
    const void* binary = nullptr;
    intptr_t __pad     = 0;
};

extern "C" void* __hipRegisterFatBinary(const FatBinaryWrapper* data) noexcept;
extern "C" void __hipUnregisterFatBinary(void* module) noexcept;
extern "C" void __hipRegisterFunction(void* module,
                                      const void* hostFunction,
                                      const char* deviceFunction,
                                      const char* deviceName,
                                      int threadLimit,
                                      void* tid,
                                      void* bid,
                                      void* blockDim,
                                      void* gridDim,
                                      void* wSize) noexcept;
} // namespace aiter_detail

// ---- gfx1250 asm B0-only gate ------------------------------------------------
// Gates the shipped asm code objects only; the OPUS .co path is not gated.

// Soft (non-aborting): false when gfx1250-strict or a legacy gfx1250 A0
// (asicRevision 0) is seen.
// Undeterminable arch -> true (the load-site gate is the hard stop). Callers
// also use it to pick a fallback path (e.g. fmha_v3_bwd -> CK).
//
// Node-wide and answered once per process, like get_asic_revision() in
// aiter/jit/utils/chip_info.py: every visible device is scanned and the lowest
// stepping wins, so the answer does not depend on which device is current when
// a kernel happens to be loaded (asm kernels are cached process-wide by name).
static inline bool gfx1250_a0_asm_allowed()
{
    static const bool allowed = [] {
        const char* e = std::getenv("AITER_GFX1250_A0_ALLOW_ASM");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return allowed;
}

static inline bool is_gfx1250_asm_supported()
{
    static const bool supported = [] {
        if(gfx1250_a0_asm_allowed())
            return true;
        int count = 0;
        if(hipGetDeviceCount(&count) != hipSuccess)
            return true; // cannot tell -> do not over-block
        for(int dev = 0; dev < count; ++dev)
        {
            hipDeviceProp_t prop;
            if(hipGetDeviceProperties(&prop, dev) != hipSuccess)
                continue;
            std::string arch = prop.gcnArchName;
            size_t colon_pos = arch.find(':');
            if(colon_pos != std::string::npos)
                arch = arch.substr(0, colon_pos);
            if(arch == "gfx1250-strict")
                return false; // strict is the compiler/runtime identity for A0
            if(arch != "gfx1250")
                continue;
            if(prop.asicRevision < 1) // gfx1250: shipped asm is B0+ only
                return false;
        }
        return true;
    }();
    return supported;
}

// Kernels verified to ALSO run on gfx1250 A0, matched by EXACT name. Empty
// today (all shipped gfx1250 asm is B0-only); add an exact kernel name to allow.
// Keep in sync with _A0_ALLOWLIST in aiter/jit/utils/asm_guard.py, which is
// keyed by op name instead.
static inline bool is_gfx1250_asm_a0_ok(const char* kernel_name)
{
    if(kernel_name == nullptr)
        return false;
    static const char* const kA0AllowList[] = {
        nullptr, // sentinel -- keep last; add "exact_kernel_name" entries above
    };
    const std::string_view name{kernel_name};
    for(const char* const* p = kA0AllowList; *p != nullptr; ++p)
        if(name == *p)
            return true;
    return false;
}

// Hard stop for asm load sites: THROWS (never std::abort()) on gfx1250 A0 so
// pybind/ctypes callers get a Python RuntimeError, not a SIGABRT. Deliberately
// not AITER_CHECK: that aborts unless g_aiter_can_throw is set, which would
// downgrade the pybind path from a catchable exception to a crash. Every entry
// point that can load gfx1250 asm is either pybind or AITER_CTYPES_DEFINE_*,
// both of which catch; the message is also printed in case a future plain
// extern "C" entry lets this cross an unwindable frame.
[[maybe_unused]] static inline void require_gfx1250_asm_or_throw(const char* kernel_name)
{
    if(is_gfx1250_asm_supported() || is_gfx1250_asm_a0_ok(kernel_name))
        return;
    std::string msg = std::string(kernel_name ? kernel_name : "<unknown>") +
                      " asm code object targets gfx1250 B0+; running device is MI450 A0 (gfx1250-strict, or gfx1250 asicRevision 0).";
    std::cerr << "[AITER] " << msg << std::endl;
    throw std::runtime_error(std::move(msg));
}

namespace {

class AiterAsmKernelFast
{
    private:
    void* module = nullptr;

    protected:
    AiterAsmKernelFast() = default;
    // Gate here, not in the ctors: every asm load funnels through init().
    void init(const char* kernel_name, const void* hsaco)
    {
        require_gfx1250_asm_or_throw(kernel_name);
        init_ungated(kernel_name, hsaco);
    }

    void init_ungated(const char* kernel_name, const void* hsaco)
    {
        aiter_detail::FatBinaryWrapper fat_bin{};
        fat_bin.binary = hsaco;
        // A constructor failure does not run this object's destructor. Own the
        // registration locally until the function is validated, so throwing on
        // an unsupported image/runtime unregisters before its bytes are freed.
        auto unregister = [](void* handle) { aiter_detail::__hipUnregisterFatBinary(handle); };
        std::unique_ptr<void, decltype(unregister)> registration(
            aiter_detail::__hipRegisterFatBinary(&fat_bin), unregister);
        AITER_CHECK(registration != nullptr, "failed to load module for ", kernel_name);
        aiter_detail::__hipRegisterFunction(registration.get(),
                                            static_cast<void*>(this),
                                            kernel_name,
                                            kernel_name,
                                            -1,
                                            nullptr,
                                            nullptr,
                                            nullptr,
                                            nullptr,
                                            nullptr);
        // Verify registration succeeded. __hipRegisterFunction returns void so
        // we probe via hipGetFuncBySymbol -- if it returns null the runtime silently
        // rejected the kernel (e.g. resource limits, arch mismatch). This runs
        // once per kernel variant at init time, not on every launch.
        hipFunction_t probe = nullptr;
        const hipError_t probe_status = hipGetFuncBySymbol(&probe, reinterpret_cast<void*>(this));
        AITER_CHECK(probe_status == hipSuccess && probe != nullptr,
                    "kernel registration failed for '", kernel_name, "': ",
                    hipGetErrorString(probe_status));
        module = registration.release();
    }

    public:
    // Opt-out tag for OPUS-managed .co: compiler output, not shipped asm, so
    // the gfx1250 B0-only contract does not apply to it.
    struct SkipGfx1250Gate
    {
    };

    AiterAsmKernelFast(const char* kernel_name, const void* hsaco) { init(kernel_name, hsaco); };

    AiterAsmKernelFast(const char* kernel_name, const void* hsaco, SkipGfx1250Gate)
    {
        init_ungated(kernel_name, hsaco);
    };

    // module stays null when init() rejects the load (gfx1250 A0): a throw from
    // a derived ctor body still runs this base dtor.
    ~AiterAsmKernelFast()
    {
        if(module != nullptr)
            aiter_detail::__hipUnregisterFatBinary(module);
    }

    AiterAsmKernelFast(AiterAsmKernelFast&)             = delete;
    AiterAsmKernelFast(AiterAsmKernelFast&&)            = delete;
    AiterAsmKernelFast& operator=(AiterAsmKernelFast&)  = delete;
    AiterAsmKernelFast& operator=(AiterAsmKernelFast&&) = delete;

    void launch_kernel(const AiterAsmKernelArgs& kargs)
    {
        void* config[]            = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
                                     kargs.args_ptr,
                                     HIP_LAUNCH_PARAM_BUFFER_SIZE,
                                     kargs.arg_size_ptr,
                                     HIP_LAUNCH_PARAM_END};
        hipFunction_t kernel_func = nullptr;
        // Resolve against the current device on every launch. Construction only
        // validates its original device, so do not silently launch a null handle
        // after a device/context mismatch.
        const hipError_t function_status =
            hipGetFuncBySymbol(&kernel_func, reinterpret_cast<void*>(this));
        AITER_CHECK(function_status == hipSuccess && kernel_func != nullptr,
                    "cannot resolve registered kernel on the current HIP device: ",
                    hipGetErrorString(function_status));

        if(kargs.cluster_x > 1 || kargs.cluster_y > 1 || kargs.cluster_z > 1)
        {
#ifdef AITER_ENABLE_CLUSTER_LAUNCH
            hipLaunchAttribute attrs[1];
            attrs[0].id              = hipLaunchAttributeClusterDimension;
            attrs[0].val.clusterDim.x = static_cast<unsigned int>(kargs.cluster_x);
            attrs[0].val.clusterDim.y = static_cast<unsigned int>(kargs.cluster_y);
            attrs[0].val.clusterDim.z = static_cast<unsigned int>(kargs.cluster_z);

            HIP_LAUNCH_CONFIG launch_config{};
            launch_config.gridDimX      = static_cast<unsigned int>(kargs.gdx);
            launch_config.gridDimY      = static_cast<unsigned int>(kargs.gdy);
            launch_config.gridDimZ      = static_cast<unsigned int>(kargs.gdz);
            launch_config.blockDimX     = static_cast<unsigned int>(kargs.bdx);
            launch_config.blockDimY     = static_cast<unsigned int>(kargs.bdy);
            launch_config.blockDimZ     = static_cast<unsigned int>(kargs.bdz);
            launch_config.sharedMemBytes = kargs.smem;
            launch_config.hStream       = kargs.stream;
            launch_config.attrs         = attrs;
            launch_config.numAttrs      = 1;

            HIP_CALL_LAUNCH(
                hipDrvLaunchKernelEx(&launch_config, kernel_func, nullptr, (void**)&config));
            return;
#else
            // Cluster dims were requested at runtime, but this build was compiled
            // without cluster launch support. Fail loudly rather than silently
            // dropping the cluster configuration (which would launch a plain grid
            // and produce wrong results for a cluster-aware kernel).
            AITER_CHECK(false,
                        "workgroup-cluster launch requested (cluster=",
                        kargs.cluster_x, "x", kargs.cluster_y, "x", kargs.cluster_z,
                        ") but this build lacks cluster support; rebuild with "
                        "AITER_ENABLE_CLUSTER_LAUNCH on gfx1250+ / HIP >= 7.0");
#endif
        }

        HIP_CALL_LAUNCH(hipModuleLaunchKernel(kernel_func,
                                              kargs.gdx,
                                              kargs.gdy,
                                              kargs.gdz,
                                              kargs.bdx,
                                              kargs.bdy,
                                              kargs.bdz,
                                              kargs.smem,
                                              kargs.stream,
                                              nullptr,
                                              (void**)&config));
    };
};

class AiterAsmKernel : private AiterAsmKernelFast
{
    private:
    std::unique_ptr<char[]> hsaco_data;

    static void validate_hsaco_lds(const char* kernel_name,
                                   const std::string& path,
                                   const char* data,
                                   size_t size)
    {
        // The AMDGPU metadata is stored as msgpack in an ELF .note section -- not as
        // raw ASCII. We scan for the amdhsa kernel descriptor's group_segment_fixed_size
        // field in the binary kernel descriptor block instead. In the AMDHSA kernel
        // descriptor (64 bytes at the start of the .text symbol), byte offset 0 is a
        // uint32_t group_segment_fixed_size. However the most reliable approach without
        // linking a msgpack parser is to search the raw ELF for the msgpack integer that
        // follows the "group_segment_fixed_size" msgpack string key.
        //
        // Msgpack format for the key: 0xd9 <len8> <bytes> or 0xda <len16> <bytes> or
        // fixstr (0xa0|len) <bytes>. The value follows immediately as a msgpack uint.
        // We do a byte-level search: find "group_segment_fixed_size" as raw bytes, then
        // decode the msgpack uint that follows.

        static const char key[]     = "group_segment_fixed_size";
        static const size_t key_len = sizeof(key) - 1;

        const char* p   = data;
        const char* end = data + size;

        while(p < end)
        {
            // Find the key bytes in the blob
            const char* found = std::search(p, end, key, key + key_len);
            if(found == end)
                return;

            // The msgpack value follows the key bytes. Skip any msgpack string prefix
            // byte (the byte before 'g' in "group_...") was already part of the key
            // detection; now p points right after the key.
            const char* vp = found + key_len;
            if(vp >= end)
                return;

            // Decode the following msgpack integer
            uint64_t declared_lds = 0;
            uint8_t tag           = static_cast<uint8_t>(*vp);
            if(tag <= 0x7f) // positive fixint
                declared_lds = tag;
            else if(tag == 0xcc && vp + 1 < end) // uint8
                declared_lds = static_cast<uint8_t>(vp[1]);
            else if(tag == 0xcd && vp + 2 < end) // uint16 big-endian
                declared_lds = (static_cast<uint64_t>(static_cast<uint8_t>(vp[1])) << 8) |
                               static_cast<uint64_t>(static_cast<uint8_t>(vp[2]));
            else if(tag == 0xce && vp + 4 < end) // uint32 big-endian
                declared_lds = (static_cast<uint64_t>(static_cast<uint8_t>(vp[1])) << 24) |
                               (static_cast<uint64_t>(static_cast<uint8_t>(vp[2])) << 16) |
                               (static_cast<uint64_t>(static_cast<uint8_t>(vp[3])) << 8) |
                               static_cast<uint64_t>(static_cast<uint8_t>(vp[4]));
            else
            {
                p = found + 1;
                continue; // not a uint we recognise; keep searching
            }

            if(declared_lds == 0)
            {
                p = found + 1;
                continue;
            }

            hipDevice_t dev;
            int max_lds = 0;
            HIP_CALL(hipGetDevice(&dev));
            HIP_CALL(
                hipDeviceGetAttribute(&max_lds, hipDeviceAttributeMaxSharedMemoryPerBlock, dev));

            AITER_CHECK(static_cast<int64_t>(declared_lds) <= static_cast<int64_t>(max_lds),
                        "kernel '",
                        kernel_name,
                        "' in ",
                        path.c_str(),
                        ": group_segment_fixed_size=",
                        static_cast<uint32_t>(declared_lds),
                        " exceeds device LDS limit=",
                        max_lds,
                        " bytes. Rebuild the .co with a smaller LDS allocation.");
            return; // validated OK
        }
    }

    // Largest .co we are willing to map. The shipped objects are a few hundred KB;
    // this only exists so a corrupt or bogus tellg() cannot turn into a huge new[].
    static constexpr std::streamoff kMaxHsacoBytes = 64ll << 20;

    // hsaco_path is a build-generated relative name (e.g. "fmha_v3_bwd/foo.co"). It is
    // joined onto a configured directory, so it must not be able to walk out of it.
    static void validate_relative_hsaco_path(const char* hsaco_path)
    {
        std::string_view rel(hsaco_path);
        AITER_CHECK(!rel.empty(), "empty hsaco path");
        AITER_CHECK(rel.front() != '/', "hsaco path must be relative, got ", hsaco_path);
        size_t pos = 0;
        while(true)
        {
            size_t next = rel.find('/', pos);
            size_t len  = (next == std::string_view::npos ? rel.size() : next) - pos;
            AITER_CHECK(
                rel.substr(pos, len) != "..", "hsaco path must not contain '..', got ", hsaco_path);
            if(next == std::string_view::npos)
                break;
            pos = next + 1;
        }
    }

    const void* load_hsaco_from_dir(const char* kernel_name,
                                    const char* asm_dir,
                                    const std::string& arch_name,
                                    const char* hsaco_path)
    {
        validate_relative_hsaco_path(hsaco_path);

        std::string full_path = std::string(asm_dir) + "/" + arch_name + "/" + hsaco_path;
        AITER_LOG_INFO("LoadKernel: " << kernel_name << " hsaco: " << full_path);

        std::ifstream file(full_path, std::ios::binary | std::ios::ate);

        AITER_CHECK(file.is_open(), "failed to open ", full_path.c_str());

        // tellg() returns -1 on failure; assigning that straight into a size_t used to
        // produce a SIZE_MAX allocation.
        std::streamoff size_off = file.tellg();
        AITER_CHECK(size_off > 0, "empty or unseekable hsaco ", full_path.c_str());
        AITER_CHECK(size_off <= kMaxHsacoBytes,
                    "hsaco ",
                    full_path.c_str(),
                    " is ",
                    static_cast<long long>(size_off),
                    " bytes, above the ",
                    static_cast<long long>(kMaxHsacoBytes),
                    " byte limit");

        size_t file_size = static_cast<size_t>(size_off);
        hsaco_data.reset(new char[file_size]);

        file.seekg(0, std::ios::beg);
        AITER_CHECK(file.read(hsaco_data.get(), file_size), "failed to read ", full_path.c_str());

        // Reject anything that is not an ELF up front, so a truncated or wrong-format
        // file fails here instead of somewhere inside the HIP loader.
        const unsigned char* magic = reinterpret_cast<const unsigned char*>(hsaco_data.get());
        AITER_CHECK(file_size >= 4 && magic[0] == 0x7f && magic[1] == 'E' && magic[2] == 'L' &&
                        magic[3] == 'F',
                    full_path.c_str(),
                    " is not an ELF code object");

        validate_hsaco_lds(kernel_name, full_path, hsaco_data.get(), file_size);

        return hsaco_data.get();
    }

    const void* load_hsaco_file(const char* kernel_name, const char* hsaco_path)
    {
        const char* AITER_ASM_DIR = std::getenv("AITER_ASM_DIR");
        std::string arch_name     = get_gpu_arch();

#if defined(AITER_EMBEDDED_HSA_HEADER) && defined(AITER_EMBEDDED_HSA_MAP)
        // This build embedded its code objects at compile time, so they -- not the
        // environment -- are the trusted source. Redirecting the loader to an arbitrary
        // directory is a debug facility and has to be opted into by the builder
        // (-DAITER_ALLOW_ASM_DIR_OVERRIDE), otherwise AITER_ASM_DIR is ignored.
        if(AITER_ASM_DIR != nullptr)
        {
#if defined(AITER_ALLOW_ASM_DIR_OVERRIDE)
            AITER_LOG_WARNING("AITER_ASM_DIR=" << AITER_ASM_DIR
                                               << " overrides the embedded code objects for '"
                                               << kernel_name << "'; loading unverified GPU code");
            return load_hsaco_from_dir(kernel_name, AITER_ASM_DIR, arch_name, hsaco_path);
#else
            AITER_LOG_WARNING("ignoring AITER_ASM_DIR="
                              << AITER_ASM_DIR
                              << "; this build uses embedded code objects. Rebuild with "
                                 "AITER_ALLOW_ASM_DIR_OVERRIDE to allow the override.");
#endif
        }

        std::string fname = "hsa/" + arch_name + "/" + hsaco_path;
        auto hasco_obj    = AITER_EMBEDDED_HSA_MAP.find(fname);
        AITER_CHECK(hasco_obj != AITER_EMBEDDED_HSA_MAP.end(), "hasco_obj not found");
        AITER_CHECK(hasco_obj->second.data() != nullptr, "hasco_obj is nullptr");
        AITER_LOG_INFO("LoadKernel: " << kernel_name << " hsaco: [embedded] " << fname);
        return hasco_obj->second.data();
#else
        // No embedded objects in this build, so loading from disk is the only mechanism.
        // aiter.jit sets AITER_ASM_DIR to the packaged hsa/ directory on import.
        AITER_CHECK(AITER_ASM_DIR != nullptr, "AITER_ASM_DIR not set");
        return load_hsaco_from_dir(kernel_name, AITER_ASM_DIR, arch_name, hsaco_path);
#endif
    }

    public:
    // Private inheritance hides the base's tag; re-export it for OPUS callers.
    using SkipGfx1250Gate = AiterAsmKernelFast::SkipGfx1250Gate;

    AiterAsmKernel(const char* kernel_name, const char* hsaco_path)
    {
        init(kernel_name, load_hsaco_file(kernel_name, hsaco_path));
    };

    AiterAsmKernel(const char* kernel_name, const char* hsaco_path, SkipGfx1250Gate)
    {
        init_ungated(kernel_name, load_hsaco_file(kernel_name, hsaco_path));
    };

    using AiterAsmKernelFast::launch_kernel;
};

} // namespace

// The arch an asm kernel table is keyed by, for the gcnArchName prefix `arch`.
static inline std::string asm_arch_id(std::string arch)
{
    // With the A0 opt-in, gfx1250-strict loads the gfx1250 asm code objects.
    if(arch == "gfx1250-strict" && gfx1250_a0_asm_allowed())
        return "gfx1250";
    return arch;
}

static const std::string get_gpu_arch()
{
    int device_count;
    HIP_CALL(hipGetDeviceCount(&device_count));
    if(device_count == 0)
    {
        return "No GPU Found";
    }

    hipDevice_t dev;
    hipDeviceProp_t dev_prop;
    HIP_CALL(hipGetDevice(&dev));
    HIP_CALL(hipGetDeviceProperties(&dev_prop, dev));

    std::string arch_full = dev_prop.gcnArchName;
    size_t colon_pos      = arch_full.find(':');
    return asm_arch_id(colon_pos != std::string::npos ? arch_full.substr(0, colon_pos) : arch_full);
}

// The arch an asm kernel table is keyed by, for the caller's arch `arch` (as
// get_gfx_runtime() names it), or the device's when `arch` is null or empty. A
// query that takes the arch from its caller runs without a device: an AOT
// replay hides the GPUs and names the arch in GPU_ARCHS, and asking HIP there
// aborts the process.
static inline std::string asm_arch_id_or_device(const char* arch)
{ return (arch == nullptr || arch[0] == '\0') ? get_gpu_arch() : asm_arch_id(arch); }

static inline bool is_fp8_ocp_arch()
{
    std::string arch = get_gpu_arch();
    for(auto a : fp8_ocp_archs)
        if(arch == a)
            return true;
    return false;
}

static uint32_t get_num_cu_func()
{
    auto get_num_cu_local = []() {
        hipDevice_t dev;
        hipDeviceProp_t dev_prop;
        HIP_CALL(hipGetDevice(&dev));
        HIP_CALL(hipGetDeviceProperties(&dev_prop, dev));
        return dev_prop.multiProcessorCount;
    };
    static const uint32_t num_cu = get_num_cu_local();
    return num_cu;
}

static uint32_t get_warp_size_func();

struct WarpSizeValue
{
    __host__ __device__ constexpr operator int() const
    {
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__GFX9__)
        return 64;
#else
        return 32;
#endif
#else
        if(__builtin_is_constant_evaluated())
        {
            return 64; // host pass fallback
        }
        return static_cast<int>(get_warp_size_func());
#endif
    }
};

// WARNING: Do not use WARP_SIZE as const/constexpr in host code;
// it will take the host-pass fallback path and cause a compile error.
inline constexpr WarpSizeValue WARP_SIZE{};

#if HIP_VERSION_MAJOR < 7
// hipDeviceAttributePciChipId only exists from ROCm 7.0. Before that, take the
// PCI device id that KFD reports for the GPU node at the same PCI location (the
// node ROCr reads for the attribute). Returns 0 if no readable node matches.
static inline int get_pci_chip_id_from_kfd_topology(int domain, int bus, int device)
{
    // location_id[15:0] is the PCI BDF (bus << 8 | device << 3 | function);
    // partitioned (CPX/DPX/QPX) nodes also set the partition id in [31:28].
    const long location = (static_cast<long>(bus) << 8) | (device << 3);
    std::error_code ec;
    for(std::filesystem::directory_iterator it("/sys/class/kfd/kfd/topology/nodes", ec), end;
        !ec && it != end;
        it.increment(ec))
    {
        // Skip unreadable nodes and malformed lines instead of misparsing them.
        std::ifstream props(it->path() / "properties");
        std::string line;
        long node_domain = -1, node_location = -1, node_device_id = 0;
        while(std::getline(props, line))
        {
            std::istringstream fields(line);
            std::string key, value, extra;
            if(!(fields >> key >> value) || (fields >> extra))
                continue;
            // Parse only the keys used here: others (unique_id) overflow long.
            long* target = key == "domain"        ? &node_domain
                           : key == "location_id" ? &node_location
                           : key == "device_id"   ? &node_device_id
                                                  : nullptr;
            if(target == nullptr)
                continue;
            char* parsed_end  = nullptr;
            errno             = 0;
            const long parsed = std::strtol(value.c_str(), &parsed_end, 10);
            if(errno == 0 && *parsed_end == '\0' && parsed >= 0)
                *target = parsed;
        }
        // CPU nodes report device_id 0. Older kernels do not export domain.
        if(node_device_id != 0 && node_location >= 0 && (node_location & 0xFFF8L) == location &&
           (node_domain < 0 || node_domain == domain))
            return static_cast<int>(node_device_id);
    }
    return 0;
}
#endif

static int get_pci_chip_id()
{
    static const int chip_id = []() {
        hipDevice_t dev;
        int id = 0;
        HIP_CALL(hipGetDevice(&dev));
#if HIP_VERSION_MAJOR >= 7
        HIP_CALL(hipDeviceGetAttribute(&id, hipDeviceAttributePciChipId, dev));
#else
        // PciDeviceId is the BDF device (slot) number, not the 0x74xx PCI device id.
        int domain = 0, bus = 0, device = 0;
        HIP_CALL(hipDeviceGetAttribute(&domain, hipDeviceAttributePciDomainID, dev));
        HIP_CALL(hipDeviceGetAttribute(&bus, hipDeviceAttributePciBusId, dev));
        HIP_CALL(hipDeviceGetAttribute(&device, hipDeviceAttributePciDeviceId, dev));
        id = get_pci_chip_id_from_kfd_topology(domain, bus, device);
        // Do not throw: this runs in a static initializer shared by every op.
        if(id == 0)
            AITER_LOG_WARNING("pciChipId: device " << dev << " not found in the KFD topology");
#endif
        AITER_LOG_INFO("pciChipId: 0x" << std::hex << id << std::dec
                                       << ", CU count: " << get_num_cu_func());
        return id;
    }();
    return chip_id;
}

static bool is_mi308_device()
{
    int chip_id = get_pci_chip_id();
    // Chip id unknown (ROCm 6.x without a matching KFD node): MI308X has 80 CUs.
    if(chip_id == 0)
        return get_num_cu_func() == 80;
    return chip_id == 0x74a2 || chip_id == 0x74a8 || chip_id == 0x74b6 || chip_id == 0x74bc;
}

class HipDeviceGuard
{
    public:
    explicit HipDeviceGuard(int device_id)
    {
        HIP_CALL(hipGetDevice(&prev_device_));
        HIP_CALL(hipSetDevice(device_id));
    }
    ~HipDeviceGuard() noexcept { HIP_CALL(hipSetDevice(prev_device_)); }
    HipDeviceGuard(const HipDeviceGuard&)            = delete;
    HipDeviceGuard& operator=(const HipDeviceGuard&) = delete;

    private:
    int prev_device_{};
};

template <class Key, class T, class Hash = std::hash<Key>, class KeyEqual = std::equal_to<Key>>
struct SynchronizedCache
{
    template <typename K, typename F>
    inline T& get_or_create(K&& k, F&& factory)
    {
        std::lock_guard<std::mutex> map_mu_guard(map_mu);

        struct Wrapper
        {
            F& f;
            // Makes sure we only invoke lambda on insert
            operator T() && { return f(); }
        };

        auto [it, _] = map.try_emplace(std::forward<K>(k), Wrapper{factory});
        return it->second;
    }

    private:
    std::mutex map_mu;
    std::unordered_map<Key, T, Hash, KeyEqual> map;
};

static uint32_t get_warp_size_func()
{
    static SynchronizedCache<int, uint32_t> cache;
    int device = -1;
    HIP_CALL(hipGetDevice(&device));
    return cache.get_or_create(device, [device]() {
        hipDeviceProp_t prop{};
        HIP_CALL(hipGetDeviceProperties(&prop, device));
        return static_cast<uint32_t>(prop.warpSize);
    });
}

static size_t get_smem_size_func()
{
    static SynchronizedCache<int, size_t> cache;
    int device = -1;
    HIP_CALL(hipGetDevice(&device));
    return cache.get_or_create(device, [device]() {
        hipDeviceProp_t prop{};
        HIP_CALL(hipGetDeviceProperties(&prop, device));
        return prop.sharedMemPerBlock;
    });
}
