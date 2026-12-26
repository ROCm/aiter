// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#include "mha_triton_jit.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
  constexpr int batch = 2, sequence = 193, heads = 12, dim = 64;
  constexpr float scale = 0.125f;
  constexpr size_t elements = batch * sequence * heads * dim;
  constexpr size_t bytes = elements * sizeof(_Float16);

  void check(hipError_t error) {
    if (error != hipSuccess)
      throw std::runtime_error(hipGetErrorString(error));
  }

  // Independent BSHD reference. Accumulate both matrix products and softmax in FP32.
  std::vector<float> reference(const _Float16* q, const _Float16* k, const _Float16* v) {
    std::vector<float> result(elements);
    std::vector<float> scores(sequence);
    for (int b = 0; b < batch; ++b) {
      for (int h = 0; h < heads; ++h) {
        const auto row = [=](int s) { return ((b * sequence + s) * heads + h) * dim; };
        for (int i = 0; i < sequence; ++i) {
          const int dst = row(i);
          for (int j = 0; j < sequence; ++j) {
            float dot = 0;
            for (int d = 0; d < dim; ++d)
              dot += float(q[dst + d]) * float(k[row(j) + d]);
            scores[j] = dot * scale;
          }
          const float maximum = *std::max_element(scores.begin(), scores.end());
          float sum = 0;
          for (float& score : scores) {
            score = std::exp(score - maximum);
            sum += score;
          }
          for (int j = 0; j < sequence; ++j) {
            const float weight = scores[j] / sum;
            for (int d = 0; d < dim; ++d)
              result[dst + d] += weight * float(v[row(j) + d]);
          }
        }
      }
    }
    return result;
  }
}

int main() {
  hipStream_t stream;
  check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  _Float16* host[4];
  _Float16* gpu[4];
  for (int i = 0; i < 4; ++i) {
    check(hipHostMalloc(&host[i], bytes));
    check(hipMalloc(&gpu[i], bytes + sizeof(_Float16)));
  }
  const auto launch = [&] {
    return aiter_whisper_jit_fwd(gpu[0], gpu[1], gpu[2], gpu[3], batch, sequence, heads, scale, stream);
  };
  for (auto& ptr : gpu) {
    ++ptr;
    if (launch() != hipErrorInvalidValue)
      throw std::runtime_error("misaligned pointer was not rejected");
    --ptr;
  }

  std::mt19937 rng(17);
  std::uniform_real_distribution<float> value(-1.0f, 1.0f);
  for (int i = 0; i < 3; ++i)
    std::generate_n(host[i], elements, [&] { return _Float16(value(rng)); });
  const auto expected = reference(host[0], host[1], host[2]);

  for (int pass = 0; pass < 3; ++pass) {
    std::fill_n(host[3], elements, _Float16(NAN));
    // Capture the final warm call. A launch on another stream cannot overwrite the
    // NaN sentinel between the producer and readback nodes during replay.
    if (pass == 2)
      check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    for (int i = 0; i < 3; ++i)
      check(hipMemcpyAsync(gpu[i], host[i], bytes, hipMemcpyHostToDevice, stream));
    check(hipMemsetAsync(gpu[3], 0xff, bytes, stream));
    check(launch());
    check(hipMemcpyAsync(host[3], gpu[3], bytes, hipMemcpyDeviceToHost, stream));
    if (pass == 2) {
      hipGraph_t graph;
      hipGraphExec_t exec;
      check(hipStreamEndCapture(stream, &graph));
      check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
      check(hipGraphLaunch(exec, stream));
      check(hipStreamSynchronize(stream));
      check(hipGraphExecDestroy(exec));
      check(hipGraphDestroy(graph));
    } else {
      check(hipStreamSynchronize(stream));
    }
    float max_error = 0;
    for (size_t i = 0; i < elements; ++i) {
      const float error = std::abs(float(host[3][i]) - expected[i]);
      if (!std::isfinite(error) || error > 0.002f + 0.005f * std::abs(expected[i]))
        throw std::runtime_error("FP32 mismatch on call " + std::to_string(pass + 1)
                                 + " at element " + std::to_string(i));
      max_error = std::max(max_error, error);
    }
    std::cout << "call " << pass + 1 << " passed, max abs error " << max_error << std::endl;
  }
  for (int i = 0; i < 4; ++i) {
    check(hipFree(gpu[i]));
    check(hipHostFree(host[i]));
  }
  check(hipStreamDestroy(stream));
}
