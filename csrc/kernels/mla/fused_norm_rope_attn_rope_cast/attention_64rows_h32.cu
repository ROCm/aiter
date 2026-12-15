// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#include "attention_64rows.cuh"

hipError_t run_fused_norm_rope_attn_rope_cast_fwd_h16(const FusedNormRopeAttnRopeCastParams& args,
                                                      hipStream_t stream);

hipError_t
run_fused_norm_rope_attn_rope_cast_h32_tile16_attention(const FusedNormRopeAttnRopeCastParams& args,
                                                        hipStream_t stream);

hipError_t
run_fused_norm_rope_attn_rope_cast_fwd_small_heads(const FusedNormRopeAttnRopeCastParams& args,
                                                   hipStream_t stream)
{
    if(args.H == 16)
        return run_fused_norm_rope_attn_rope_cast_fwd_h16(args, stream);
    if(args.H == 32)
    {
        const bool whole_tile16 =
            args.num_splits == 1 && fused_norm_rope_attn_rope_cast_policy::h32_whole_tile_size(args.N) &&
            !args.q_norm && !args.q_is_rotated && !args.lse_ptr && !args.max_ptr &&
            !args.out_ptr && !args.debug_ptr &&
            wide_decode_geometry(args.N, args.prefix_capacity, args.extend_capacity, args.prefix_rows,
                                 args.stride_kv_prefix, args.stride_kv_scale_prefix,
                                 args.stride_kv_extend, args.stride_kv_scale_extend);
        if(whole_tile16 ||
           fused_norm_rope_attn_rope_cast_policy::prefer_h32_split_head_tile16(args.N, args.num_splits))
        {
            const auto status =
                run_fused_norm_rope_attn_rope_cast_h32_tile16_attention(args, stream);
            if(status != hipSuccess || whole_tile16)
                return status;
            if(!args.debug_ptr && !args.max_ptr && !args.out_ptr &&
               (!args.lse_ptr || use_fused_split_reduce(args)))
                return launch_small_head_output_reduce(args, stream);
            return launch_small_head_full_reduce(args, stream);
        }
        return run_fused_norm_rope_attn_rope_cast_small_heads<32>(args, stream);
    }
    return hipErrorInvalidValue;
}

namespace {

__global__ __launch_bounds__(256, 1) void h32_compact_tail_forward(FusedNormRopeAttnRopeCastParams a,
                                                                   int bulk)
{
#if defined(__gfx950__)
    using namespace fused_norm_rope_attn_rope_cast_fwd;
    using Whole = FusedNormRopeAttnRopeCastConfig<true, 0, 32, 32, true, false, true>;
    using Part  = FusedNormRopeAttnRopeCastConfig<true, 0, 32, 32>;
    static_assert(Whole::smem_bytes() == Part::smem_bytes());
    __shared__ __align__(16) char smem[Whole::smem_bytes() + 2 * 68 * sizeof(int)];
    specialize_heads<32>(a);
    const int chunk = bulk / 4;
    if(blockIdx.x < chunk)
    {
        // Each split plane owns distinct whole queries before its tail slices.
        const int token = blockIdx.z * chunk + blockIdx.x;
        if(indices_valid<Whole>(a, token))
            fused_norm_rope_attn_rope_cast_fwd_impl<Whole, false, true>(a, smem, token);
        else
            fused_norm_rope_attn_rope_cast_fwd_impl<Whole, true>(a, smem, token);
        return;
    }
    const int token = bulk + blockIdx.x - chunk;
    if(empty_decode_row(a, token))
    {
        // One CTA writes the ordinary empty result; no partials are consumed.
        if(blockIdx.z == 0)
            fused_norm_rope_attn_rope_cast_fwd_impl<Part, false>(a, smem, token);
        return;
    }
    if(indices_valid<Part, true>(a, token))
        fused_norm_rope_attn_rope_cast_fwd_impl<Part, false, true, true>(a, smem, token, bulk);
    else
        fused_norm_rope_attn_rope_cast_fwd_impl<Part, true, false, true>(a, smem, token, bulk);
#endif
}

} // namespace

hipError_t launch_h32_compact_tail(const FusedNormRopeAttnRopeCastParams& args,
                                   int bulk,
                                   hipStream_t stream)
{
    auto tail = args;
    tail.N -= bulk;
    const dim3 grid(bulk / 4 + tail.N, 1, 4);
    h32_compact_tail_forward<<<grid, 256, 0, stream>>>(args, bulk);
    const auto status = hipGetLastError();
    if(status != hipSuccess)
        return status;
    tail.positions_ptr = static_cast<const char*>(args.positions_ptr) +
                         int64_t(bulk) * (args.positions64 ? sizeof(int64_t) : sizeof(int));
    tail.kv_indptr_prefix += bulk;
    tail.kv_indptr_extend += bulk;
    tail.output_q_ptr += int64_t(bulk) * 32 * 512;
    tail.output_s_ptr += int64_t(bulk) * 32 * 16;
    return reduce_h32_compact_tail(tail, stream);
}
