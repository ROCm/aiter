// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#include "mha_triton_jit.h"

#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

static void check(hipError_t error) {
  if (error != hipSuccess)
    throw std::runtime_error(hipGetErrorString(error));
}

int main() {
  constexpr int batch = 2;
  constexpr int sequence = 193;
  constexpr int heads = 12;
  const size_t elements = batch * sequence * heads * 64;
  const size_t bytes = elements * sizeof(uint16_t);
  std::vector<uint16_t> values(elements, 0x3400);  // FP16 0.25.
  std::vector<uint16_t> output(elements);
  void* q;
  void* k;
  void* v;
  void* out;
  hipStream_t stream;
  check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  check(hipMalloc(&q, bytes));
  check(hipMalloc(&k, bytes));
  check(hipMalloc(&v, bytes));
  check(hipMalloc(&out, bytes));
  check(hipMemsetAsync(q, 0, bytes, stream));
  check(hipMemsetAsync(k, 0, bytes, stream));
  check(hipMemcpyAsync(v, values.data(), bytes, hipMemcpyHostToDevice, stream));
  check(hipStreamSynchronize(stream));

  for (int i = 0; i < 2; ++i) {
    const auto start = std::chrono::steady_clock::now();
    check(aiter_whisper_jit_fwd(q, k, v, out, batch, sequence, heads, 0.125f, stream));
    check(hipStreamSynchronize(stream));
    const auto elapsed = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - start);
    check(hipMemcpy(output.data(), out, bytes, hipMemcpyDeviceToHost));
    if (output != values)
      throw std::runtime_error("unexpected FP16 attention output");
    std::cout << "call " << i + 1 << " passed in " << elapsed.count() << " ms" << std::endl;
  }
  check(hipFree(q));
  check(hipFree(k));
  check(hipFree(v));
  check(hipFree(out));
  check(hipStreamDestroy(stream));
}
