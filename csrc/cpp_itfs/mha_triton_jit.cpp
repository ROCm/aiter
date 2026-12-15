// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#include "mha_triton_jit.h"

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <spawn.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace {
  namespace fs = std::filesystem;

  constexpr uint32_t cache_magic = 0x574A4954;

  struct Kernel {
    hipFunction_t function;
    unsigned shared;
    unsigned block_m;
    unsigned threads;
  };

  class FileLock {
  public:
    explicit FileLock(const fs::path& path)
      : fd_(open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600)) {
      if (fd_ < 0)
        throw std::runtime_error("cannot open cache lock");
      if (flock(fd_, LOCK_EX) != 0) {
        close(fd_);
        throw std::runtime_error("cannot acquire cache lock");
      }
    }

    ~FileLock() { close(fd_); }
    FileLock(const FileLock&) = delete;
    FileLock& operator=(const FileLock&) = delete;

  private:
    int fd_;
  };

  void compile_on_miss(const std::string& arch, int warp_size, int heads, const fs::path& image) {
    const char* helper = std::getenv("AITER_WHISPER_JIT_HELPER");
    if (!helper || !*helper)
      throw std::runtime_error("set AITER_WHISPER_JIT_HELPER to the MHA JIT compile.py for a cold cache");

    std::string python = std::getenv("AITER_WHISPER_PYTHON") ?
      std::getenv("AITER_WHISPER_PYTHON") : "python3";
    std::string script = helper;
    std::string target = arch;
    std::string wave = std::to_string(warp_size);
    std::string head_count = std::to_string(heads);
    std::string output = image.string();
    char* arguments[] = {python.data(), script.data(), target.data(), wave.data(),
                         head_count.data(), output.data(), nullptr};
    pid_t child;
    if (posix_spawnp(&child, python.c_str(), nullptr, nullptr, arguments, environ) != 0)
      throw std::runtime_error("cannot start the AITER Triton compiler");

    int status = 0;
    pid_t waited;
    do {
      waited = waitpid(child, &status, 0);
    } while (waited < 0 && errno == EINTR);
    if (waited == child && WIFEXITED(status) && WEXITSTATUS(status) == 78)
      throw hipErrorNotSupported;
    if (waited != child || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
      throw std::runtime_error("AITER Triton compilation failed");
  }

  void check_hip(hipError_t status) {
    if (status != hipSuccess)
      throw status;
  }

  Kernel load_kernel(int device, int heads) {
    hipDeviceProp_t properties;
    check_hip(hipGetDeviceProperties(&properties, device));
    std::string arch = properties.gcnArchName;
    arch = arch.substr(0, arch.find(':'));

    const char* root = std::getenv("AITER_WHISPER_JIT_CACHE");
    if (!root || !*root)
      throw std::runtime_error("set AITER_WHISPER_JIT_CACHE to a private cache directory");

    // The caller uses a separate cache when changing AITER or Triton versions.
    const fs::path directory = fs::path(root) / "whisper-fp16-d64-v1"
      / (arch + "-w" + std::to_string(properties.warpSize));
    fs::create_directories(directory);
    const fs::path image = directory / ("heads-" + std::to_string(heads) + ".bin");
    std::ifstream input;
    {
      const FileLock lock(image.string() + ".lock");
      if (!fs::exists(image))
        compile_on_miss(arch, properties.warpSize, heads, image);
      input.open(image, std::ios::binary);
    }

    uint32_t manifest[5]{};
    if (!input.read(reinterpret_cast<char*>(manifest), sizeof(manifest))
        || manifest[0] != cache_magic || manifest[2] == 0 || manifest[3] == 0
        || manifest[4] == 0 || manifest[4] > 1024)
      throw std::runtime_error("invalid AITER Whisper JIT cache image");
    const auto [magic, shared, block_m, threads, name_size] = manifest;
    std::string name(name_size, '\0');
    if (!input.read(name.data(), name.size()))
      throw std::runtime_error("missing AITER Whisper JIT kernel name");
    const std::vector<char> code{std::istreambuf_iterator<char>(input), {}};
    if (code.empty())
      throw std::runtime_error("empty AITER Whisper JIT code object");

    hipModule_t module;
    check_hip(hipModuleLoadData(&module, code.data()));
    hipFunction_t function;
    const hipError_t status = hipModuleGetFunction(&function, module, name.c_str());
    if (status != hipSuccess) {
      (void)hipModuleUnload(module);
      throw status;
    }
    return {function, shared, block_m, threads};
  }

  Kernel get_kernel(int device, int heads) {
    // Keep successful modules loaded for the process lifetime. Launches are asynchronous.
    static std::mutex mutex;
    static std::map<std::pair<int, int>, Kernel> kernels;
    const std::lock_guard<std::mutex> lock(mutex);
    const auto key = std::make_pair(device, heads);
    const auto found = kernels.find(key);
    if (found != kernels.end())
      return found->second;
    return kernels.emplace(key, load_kernel(device, heads)).first->second;
  }
}

hipError_t aiter_whisper_jit_fwd(const void* q, const void* k, const void* v, void* output,
                                int batch, int sequence, int heads, float scale,
                                hipStream_t stream) {
  if (heads != 6 && heads != 8 && heads != 12 && heads != 16 && heads != 20)
    return hipErrorNotSupported;
  if (!q || !k || !v || !output || batch <= 0 || sequence <= 0
      || int64_t(batch) * sequence > std::numeric_limits<int>::max() / (heads * 64))
    return hipErrorInvalidValue;

  try {
    int device;
    check_hip(hipGetDevice(&device));
    const Kernel kernel = get_kernel(device, heads);
    void* global_scratch = nullptr;
    void* profile_scratch = nullptr;
    void* arguments[] = {&q, &k, &v, &output, &sequence, &batch, &scale,
                         &global_scratch, &profile_scratch};
    const auto blocks = batch * heads * ((sequence + kernel.block_m - 1) / kernel.block_m);
    return hipModuleLaunchKernel(kernel.function, blocks, 1, 1, kernel.threads, 1, 1,
                                 kernel.shared, stream, arguments, nullptr);
  } catch (hipError_t status) {
    return status;
  } catch (const std::exception& error) {
    std::cerr << "AITER Whisper JIT: " << error.what() << '\n';
    return hipErrorUnknown;
  }
}
