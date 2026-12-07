// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

// Keep quant/route on the caller's queue and the two branches on their real
// CU-masked queues. The route graph waits only for dispatch; combine joins shared.
#include <hip/hip_runtime_api.h>
#include <array>
#include <initializer_list>
#include <new>
#include <vector>

struct UniqueReplay {
  hipStream_t main, shared, dispatch;
  hipEvent_t input = nullptr, shared_done = nullptr, dispatch_done = nullptr;
  std::vector<std::array<hipGraphExec_t, 5>> layers;
};

extern "C" int uniq_chain_destroy(void* handle) {
  auto* state = static_cast<UniqueReplay*>(handle);
  if (!state) return 0;
  int result = 0;
  for (auto event : {state->input, state->shared_done, state->dispatch_done}) {
    if (event) {
      auto status = hipEventDestroy(event);
      if (status != hipSuccess) result = static_cast<int>(status);
    }
  }
  delete state;
  return result;
}

extern "C" void* uniq_chain_create(void* main, void* shared, void* dispatch,
                                    int count, void** graphs) {
  if (count < 1 || main == shared || main == dispatch || shared == dispatch) return nullptr;
  auto* state = new (std::nothrow) UniqueReplay;
  if (!state) return nullptr;
  state->main = static_cast<hipStream_t>(main);
  state->shared = static_cast<hipStream_t>(shared);
  state->dispatch = static_cast<hipStream_t>(dispatch);
  for (auto pointer : {&state->input, &state->shared_done, &state->dispatch_done}) {
    unsigned flags = hipEventDisableTiming;
    if (pointer == &state->shared_done) flags |= hipEventReleaseToDevice;
    if (hipEventCreateWithFlags(pointer, flags) != hipSuccess) {
      uniq_chain_destroy(state);
      return nullptr;
    }
  }
  state->layers.resize(count);
  for (int layer = 0; layer < count; ++layer)
    for (int graph = 0; graph < 5; ++graph)
      state->layers[layer][graph] = static_cast<hipGraphExec_t>(graphs[layer * 5 + graph]);
  return state;
}

extern "C" int uniq_chain_replay(void* handle) {
  auto* state = static_cast<UniqueReplay*>(handle);
  if (!state) return -1;
  hipError_t status;
#define CHECK(call) do { status = (call); if (status != hipSuccess) return static_cast<int>(status); } while (0)
  for (const auto& graph : state->layers) {
    CHECK(hipGraphLaunch(graph[0], state->main));
    CHECK(hipEventRecord(state->input, state->main));
    CHECK(hipStreamWaitEvent(state->shared, state->input, 0));
    CHECK(hipStreamWaitEvent(state->dispatch, state->input, 0));
    CHECK(hipGraphLaunch(graph[2], state->dispatch));
    CHECK(hipGraphLaunch(graph[1], state->shared));
    CHECK(hipEventRecord(state->dispatch_done, state->dispatch));
    CHECK(hipEventRecord(state->shared_done, state->shared));
    CHECK(hipStreamWaitEvent(state->main, state->dispatch_done, 0));
    CHECK(hipGraphLaunch(graph[3], state->main));
    CHECK(hipStreamWaitEvent(state->main, state->shared_done, 0));
    CHECK(hipGraphLaunch(graph[4], state->main));
  }
  return 0;
#undef CHECK
}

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
