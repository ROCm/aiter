#pragma once
/*
 * Copyright (C) Advanced Micro Devices, Inc. All rights reserved.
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
 *
 * gfx1250 (MI450) custom allreduce — pointer-based API (no hipIpc).
 */
#include <cstdint>
#include <vector>
#include "aiter_tensor.h"

using fptr_t = int64_t;

namespace aiter {

// init_custom_ar receives direct device pointers for each rank's meta buffer
// (already mapped by torch's cross-process sharing), not IPC handles.
fptr_t init_custom_ar(int64_t meta_ptr,
                      int64_t rank_data_ptr,
                      int64_t rank_data_sz,
                      const std::vector<int64_t>& all_meta_ptrs,
                      int64_t rank,
                      bool fully_connected);
// IPC transport variant (ROCm >= 7.15): peer buffers shared via hipIpc
// handles+offsets instead of direct pointers. Same gfx1250 kernel.
fptr_t init_custom_ar_ipc(int64_t meta_ptr,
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
void all_gather(fptr_t _fa,
                const aiter_tensor_t& inp,
                const aiter_tensor_t& out,
                int64_t dim,
                int64_t reg_inp_ptr,
                int64_t reg_inp_bytes);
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
                             bool gemma_norm);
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
                                   bool gemma_norm,
                                   int64_t bf16_out_ptr);
// Lamport one-shot fused allreduce + residual + RMSNorm. all_ptrs are every
// rank's buffer of lamport_ar_rms_buffer_size bytes, mapped here; max_bytes is
// the largest input a call takes.
int64_t lamport_ar_rms_buffer_size(int64_t world_size, int64_t max_bytes);
void init_lamport_ar_rms(fptr_t _fa, const std::vector<int64_t>& all_ptrs, int64_t max_bytes);
void fused_allreduce_rmsnorm_lamport(fptr_t _fa,
                                     const aiter_tensor_t& inp,
                                     const aiter_tensor_t& res_inp,
                                     const aiter_tensor_t& res_out,
                                     const aiter_tensor_t& out,
                                     const aiter_tensor_t& w,
                                     double eps,
                                     bool gemma_norm);
// The same with the per-token FP8 quant of fused_allreduce_rmsnorm_quant: out
// FP8, one FP32 scale a row, and the bf16/fp16 output at bf16_out_ptr unless 0.
// With an E8M0 scale_out (rows x hidden / 32) it is MXFP8 instead, the bytes of
// per_1x32_mx_quant_hip(fp8, e8m0) of the bf16/fp16 output (bf16_out_ptr 0).
void fused_allreduce_rmsnorm_quant_lamport(fptr_t _fa,
                                           const aiter_tensor_t& inp,
                                           const aiter_tensor_t& res_inp,
                                           const aiter_tensor_t& res_out,
                                           const aiter_tensor_t& out,
                                           const aiter_tensor_t& scale_out,
                                           const aiter_tensor_t& w,
                                           double eps,
                                           bool gemma_norm,
                                           int64_t bf16_out_ptr);
// Lamport one-shot all-reduce of inp fused with AttnRes, on the
// init_lamport_ar_rms inbox: the optional operands as pointers (0: none), out FP8
// with a scale_ptr (one FP32 a row), else inp's dtype.
void fused_allreduce_attn_res_lamport(fptr_t _fa,
                                      const aiter_tensor_t& inp,
                                      const aiter_tensor_t& blocks,
                                      const aiter_tensor_t& norm_weight,
                                      const aiter_tensor_t& qk_weight,
                                      const aiter_tensor_t& out,
                                      int64_t prefix_ptr,
                                      int64_t ar_out_ptr,
                                      int64_t out_norm_weight_ptr,
                                      int64_t scale_ptr,
                                      int64_t num_blocks,
                                      int64_t block_write_idx,
                                      double eps,
                                      double out_eps,
                                      double quant_max,
                                      int64_t packs_per_thread);
// Lamport one-shot all-reduce of inp + other on the init_lamport_ar_rms inbox.
void allreduce_add_lamport(fptr_t _fa,
                           const aiter_tensor_t& inp,
                           const aiter_tensor_t& other,
                           const aiter_tensor_t& out);
// Lamport all-reduce of inp on the init_lamport_ar_rms inbox: one-shot
// (fp16/bf16), or with two_shot a reduce-scatter and an all-gather
// (fp16/bf16/fp32), one lane a pack (fused) or in wave groups a step (split).
void allreduce_lamport(fptr_t _fa,
                       const aiter_tensor_t& inp,
                       const aiter_tensor_t& out,
                       bool two_shot,
                       bool split = false);
// Lamport one-shot all-gather on the init_lamport_ar_rms inbox. dim 0
// concatenates the ranks' inputs, any other dim gathers along the last dim.
// An input the kernel cannot read in place (unaligned, or overlapping out other
// than as its own dim-0 slice) is copied into the registered buffer reg_inp_ptr
// of reg_inp_bytes first. Bit for bit, except that a 0xffff half-word of an
// fp16/bf16 input comes out 0x7fff (both NaN).
void all_gather_lamport(fptr_t _fa,
                        const aiter_tensor_t& inp,
                        const aiter_tensor_t& out,
                        int64_t dim,
                        int64_t reg_inp_ptr,
                        int64_t reg_inp_bytes);
void p2p_bw_test(fptr_t _fa,
                  const aiter_tensor_t& inp,
                  const aiter_tensor_t& out,
                  int64_t unroll,
                  int64_t threads,
                  int64_t blocks,
                  int64_t reg_inp_ptr,
                  int64_t reg_inp_bytes);
void reduce_scatter(fptr_t _fa,
                    const aiter_tensor_t& inp,
                    const aiter_tensor_t& out,
                    int64_t m, int64_t n, int64_t k,
                    int64_t split_dim,
                    int64_t reg_ptr, int64_t reg_bytes);
void dispose(fptr_t _fa);
int64_t meta_size(int64_t world_size);
int64_t ll_ar_max_bytes(int64_t world_size);
int64_t dcp_merge_max_rows(fptr_t _fa);
void dcp_merge(fptr_t _fa,
               const aiter_tensor_t& o,
               const aiter_tensor_t& lse,
               int64_t owned_ptr,
               const aiter_tensor_t& out,
               int64_t out_lse_ptr);
// register_input/output_buffer receive direct device pointers per rank.
void register_input_buffer(fptr_t _fa,
                           int64_t self_ptr,
                           const std::vector<int64_t>& all_ptrs);
void register_output_buffer(fptr_t _fa,
                            int64_t self_ptr,
                            const std::vector<int64_t>& all_ptrs);
// IPC transport variants (ROCm >= 7.15): peer buffers via handles+offsets.
void register_input_buffer_ipc(fptr_t _fa,
                               int64_t self_ptr,
                               const std::vector<int64_t>& ipc_handle_ptrs,
                               const std::vector<int64_t>& offsets);
void register_output_buffer_ipc(fptr_t _fa,
                                int64_t self_ptr,
                                const std::vector<int64_t>& ipc_handle_ptrs,
                                const std::vector<int64_t>& offsets);
int64_t get_graph_buffer_count(fptr_t _fa);
void get_graph_buffer_ptrs(fptr_t _fa, int64_t ptrs_out);
void register_graph_buffers(fptr_t _fa,
                            const std::vector<int64_t>& ptrs_per_rank);
// IPC transport variants (ROCm >= 7.15): captured buffers as handles+offsets.
void get_graph_buffer_ipc_meta(fptr_t _fa, int64_t handle_out, int64_t offset_out);
void register_graph_buffers_ipc(fptr_t _fa,
                                const std::vector<int64_t>& handle_ptrs,
                                const std::vector<int64_t>& offset_ptrs);
void start_sync_latency(fptr_t _fa, int64_t blocks);
void end_sync_latency(fptr_t _fa, int64_t blocks);
void two_sync_latency(fptr_t _fa, int64_t blocks);

} // namespace aiter
