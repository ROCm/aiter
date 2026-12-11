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
