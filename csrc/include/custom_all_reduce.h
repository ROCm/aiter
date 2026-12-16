#pragma once
/*
 * Copyright (C) Advanced Micro Devices, Inc. All rights reserved.
 * Copyright (C) 2024-2026, The vLLM team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <cstdint>
#include <optional>
#include <vector>
#include "aiter_tensor.h"

// all reduce
using fptr_t = int64_t;

namespace aiter {

fptr_t init_custom_ar(int64_t meta_ptr,
                      int64_t rank_data_ptr,
                      int64_t rank_data_sz,
                      const std::vector<int64_t>& ipc_handle_ptrs,
                      const std::vector<int64_t>& offsets,
                      int64_t rank,
                      bool fully_connected);
void all_reduce(fptr_t _fa,
                const aiter_tensor_t& inp,
                const aiter_tensor_t& out,
                bool use_new,
                bool open_fp8_quant,
                int64_t reg_inp_ptr,
                int64_t reg_inp_bytes);
// All-reduce of (inp + addend). reg_inp_ptr must be the registered input
// buffer; it stages the sum for kernels that read peer inputs over IPC.
void all_reduce_add(fptr_t _fa,
                    const aiter_tensor_t& inp,
                    const aiter_tensor_t& addend,
                    const aiter_tensor_t& out,
                    bool use_new,
                    bool open_fp8_quant,
                    int64_t reg_inp_ptr,
                    int64_t reg_inp_bytes);
void all_reduce_residual(fptr_t _fa,
                         const aiter_tensor_t& inp,
                         const aiter_tensor_t& out,
                         const aiter_tensor_t& residual,
                         int64_t reg_inp_ptr,
                         int64_t reg_inp_bytes);
// Whether all_reduce(inp, use_new=True) runs a one-shot kernel (lamport
// one-shot, LL, LL128 or 1-stage). registered_input is reg_inp_ptr == 0 in all_reduce.
bool all_reduce_one_shot(fptr_t _fa, const aiter_tensor_t& inp, bool registered_input);
// reduce_scatter dispatcher. (m, n, k, split_dim) describe the canonical
// shape the Python wrapper collapsed the input to:
//   split_dim = 0 (kFirst): only `k` (= numel) used
//   split_dim = 1 (kLast) : input reshaped to (n, k); m=0
//   split_dim = 2 (kMid)  : input reshaped to (m, n, k)
// In all cases the scattered dim length is the input dim (k for kFirst,
// n for kLast/kMid); output's scattered dim = that / ngpus.
void reduce_scatter(fptr_t _fa,
                    const aiter_tensor_t& inp,
                    const aiter_tensor_t& out,
                    int64_t m,
                    int64_t n,
                    int64_t k,
                    int64_t split_dim,
                    int64_t reg_ptr,
                    int64_t reg_bytes);
void all_gather_reg(fptr_t _fa,
                    const aiter_tensor_t& inp,
                    const aiter_tensor_t& out,
                    int64_t dim);
void all_gather_lastdim_add(fptr_t _fa,
                            const aiter_tensor_t& inp,
                            const aiter_tensor_t& out,
                            const aiter_tensor_t& add_b,
                            std::optional<aiter_tensor_t> add_c,
                            int64_t reg_ptr,
                            int64_t reg_bytes);
void all_gather_unreg(fptr_t _fa,
                      const aiter_tensor_t& inp,
                      int64_t reg_buffer,
                      const aiter_tensor_t& out,
                      int64_t reg_bytes,
                      int64_t dim);
void all_gatherv(fptr_t _fa,
                 std::vector<aiter_tensor_t> const& inps,
                 std::vector<aiter_tensor_t> const& outs,
                 std::vector<int64_t> const& sizes,
                 int64_t reg_buffer,
                 int64_t reg_bytes);
void fused_allreduce_rmsnorm(fptr_t _fa,
                             const aiter_tensor_t& inp,
                             const aiter_tensor_t& res_inp,
                             const aiter_tensor_t& res_out,
                             const aiter_tensor_t& out,
                             const aiter_tensor_t& w,
                             double eps,
                             int64_t reg_ptr,
                             int64_t reg_bytes,
                             bool use_1stage,
                             bool gemma_norm       = false,
                             int64_t num_norm_rows = -1,
                             bool skip_residual    = false);
void fused_allreduce_rmsnorm_pad(fptr_t _fa,
                                 const aiter_tensor_t& inp,
                                 const aiter_tensor_t& res_inp,
                                 const aiter_tensor_t& res_out,
                                 const aiter_tensor_t& out,
                                 const aiter_tensor_t& w,
                                 double eps,
                                 int64_t reg_ptr,
                                 int64_t reg_bytes,
                                 bool use_1stage,
                                 bool gemma_norm = false);
void fused_allreduce_rmsnorm_quant(fptr_t _fa,
                                   const aiter_tensor_t& inp,
                                   const aiter_tensor_t& res_inp,
                                   const aiter_tensor_t& res_out,
                                   const aiter_tensor_t& out,
                                   const aiter_tensor_t& scale_out,
                                   const aiter_tensor_t& w,
                                   double eps,
                                   int64_t reg_ptr,
                                   int64_t reg_bytes,
                                   bool use_1stage,
                                   bool gemma_norm    = false,
                                   int64_t bf16_out_ptr = 0);
void fused_allreduce_rmsnorm_quant_per_group(fptr_t _fa,
                                             const aiter_tensor_t& inp,
                                             const aiter_tensor_t& res_inp,
                                             const aiter_tensor_t& res_out,
                                             const aiter_tensor_t& out,
                                             const aiter_tensor_t& scale_out,
                                             const aiter_tensor_t& w,
                                             double eps,
                                             int64_t group_size,
                                             int64_t reg_ptr,
                                             int64_t reg_bytes,
                                             bool use_1stage,
                                             int64_t bf16_out_ptr = 0,
                                             bool transpose_scale = false,
                                             bool gemma_norm      = false);
void fused_allreduce_rmsnorm_mxfp4_quant(fptr_t _fa,
                                         const aiter_tensor_t& inp,
                                         const aiter_tensor_t& res_inp,
                                         const aiter_tensor_t& res_out,
                                         const aiter_tensor_t& out,
                                         const aiter_tensor_t& scale_out,
                                         const aiter_tensor_t& w,
                                         double eps,
                                         int64_t reg_ptr,
                                         int64_t reg_bytes,
                                         bool use_1stage,
                                         int64_t bf16_out_ptr = 0,
                                         bool gemma_norm      = false,
                                         bool hadamard_rotate = false);
void fused_qknorm_allreduce(fptr_t _fa,
                            const aiter_tensor_t& qkv_in,
                            const aiter_tensor_t& q_w,
                            const aiter_tensor_t& k_w,
                            const aiter_tensor_t& q_out,
                            const aiter_tensor_t& k_out,
                            const aiter_tensor_t& v_out,
                            double eps,
                            int64_t reg_ptr,
                            int64_t reg_bytes);
void fused_qknorm_allreduce_rope(fptr_t _fa,
                                 const aiter_tensor_t& qkv_in,
                                 const aiter_tensor_t& q_w,
                                 const aiter_tensor_t& k_w,
                                 const aiter_tensor_t& q_out,
                                 const aiter_tensor_t& k_out,
                                 const aiter_tensor_t& v_out,
                                 const aiter_tensor_t& cos_sin_cache,
                                 const aiter_tensor_t& position_ids,
                                 int64_t head_dim,
                                 int64_t rotary_dim,
                                 double eps,
                                 int64_t reg_ptr,
                                 int64_t reg_bytes);
void dispose(fptr_t _fa);
int64_t meta_size();
int64_t lamportBufferSize(int64_t world_size);
void initLamport(fptr_t _fa,
                 int64_t self_ptr,
                 const std::vector<int64_t>& ipc_handle_ptrs,
                 const std::vector<int64_t>& offsets);
int64_t lamportKernel(fptr_t _fa, int64_t numel);
void lamportAllReduce(fptr_t _fa, const aiter_tensor_t& inp, const aiter_tensor_t& out, int64_t kernel);
void lamportAllReduceAdd(fptr_t _fa,
                         const aiter_tensor_t& inp,
                         const aiter_tensor_t& other,
                         const aiter_tensor_t& out,
                         int64_t kernel);
int64_t fused_allreduce_rmsnorm_lamport_kernel(fptr_t _fa, int64_t numel, int64_t hidden);
void fused_allreduce_rmsnorm_lamport(fptr_t _fa,
                                     const aiter_tensor_t& inp,
                                     const aiter_tensor_t& residual,
                                     const aiter_tensor_t& weight,
                                     double eps,
                                     const aiter_tensor_t& out,
                                     const aiter_tensor_t& residual_out,
                                     int64_t kernel,
                                     bool gemma_norm);
void register_input_buffer(fptr_t _fa,
                           int64_t self_ptr,
                           const std::vector<int64_t>& ipc_handle_ptrs,
                           const std::vector<int64_t>& offsets);
void register_output_buffer(fptr_t _fa,
                            int64_t self_ptr,
                            const std::vector<int64_t>& ipc_handle_ptrs,
                            const std::vector<int64_t>& offsets);
int64_t get_graph_buffer_count(fptr_t _fa);
void get_graph_buffer_ipc_meta(fptr_t _fa,
                               int64_t handle_out,
                               int64_t offset_out);
void register_graph_buffers(fptr_t _fa,
                            const std::vector<int64_t>& handle_ptrs,
                            const std::vector<int64_t>& offset_ptrs);
#ifdef USE_ROCM
int64_t allocate_meta_buffer(int64_t size);
int64_t allocate_data_buffer(int64_t size);
void free_meta_buffer(int64_t ptr);
void get_meta_buffer_ipc_handle(int64_t inp_ptr, int64_t out_handle_ptr);
#endif

} // namespace aiter
