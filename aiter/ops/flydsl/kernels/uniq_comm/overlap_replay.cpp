// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

#include <hip/hip_runtime_api.h>
#include <array>
#include <new>
#include <vector>

// Each shared/dispatch graph contains one complete S292/D268 launch. Keep
// quant's ready reset, its source lifetime, routed work and combine in the
// same actual queue, without launching an inactive branch or waiting on it.
struct UniqueFusedReplay {
  hipStream_t main;
  std::vector<std::array<hipGraphExec_t, 4>> layers;
};

extern "C" int uniq_fused_chain_destroy(void* handle) {
  delete static_cast<UniqueFusedReplay*>(handle);
  return 0;
}

extern "C" void* uniq_fused_chain_create(void* main, int count, void** graphs) {
  if (count < 1 || !graphs) return nullptr;
  auto* state = new (std::nothrow) UniqueFusedReplay;
  if (!state) return nullptr;
  state->main = static_cast<hipStream_t>(main);
  state->layers.resize(count);
  for (int layer = 0; layer < count; ++layer) {
    for (int graph = 0; graph < 4; ++graph) {
      if (!graphs[layer * 4 + graph]) {
        uniq_fused_chain_destroy(state);
        return nullptr;
      }
      state->layers[layer][graph] = static_cast<hipGraphExec_t>(graphs[layer * 4 + graph]);
    }
  }
  return state;
}

extern "C" int uniq_fused_chain_replay(void* handle) {
  auto* state = static_cast<UniqueFusedReplay*>(handle);
  if (!state) return -1;
  for (const auto& layer : state->layers) {
    for (auto graph : layer) {
      auto status = hipGraphLaunch(graph, state->main);
      if (status != hipSuccess) return static_cast<int>(status);
    }
  }
  return 0;
}
