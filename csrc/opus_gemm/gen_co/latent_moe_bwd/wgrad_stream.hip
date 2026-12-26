// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

#include "gfx950/opus_gemm_pipeline_a16w16_grouped_gfx950.cuh"

using Tile = opus_gemm_a16w16_grouped_traits_gfx950<256, 256, true, true, true>;
using Args = opus_gemm_a16w16_k_grouped_kargs_gfx950;

static_assert(sizeof(Args) == 80);

extern "C" __global__ __launch_bounds__(Tile::BLOCK_SIZE, Tile::WG_PER_CU)
void opus_gemm_gfx950_bf16_k_grouped_256x256x256x64_2x2_16x16x32_0x0x0_tn_f32_stream(Args args) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx950__)
    using namespace opus;
    using namespace opus_a16w16_grouped;

    // run1 visits two consecutive tiles of each expert before alternating
    // within the pair. The plan gives each record one complete K reduction.
    const int block = opus::block_id_x();
    const int item = 2 * opus::block_id_y() + ((block >> 1) & 1);
    const int slot = (block >> 2) * 2 + (block & 1);
    const int* const record = args.table + 4 * item;
    const int expert = record[0];
    const int rows = record[2];
    if (expert < 0) return;

    if (rows == 0) {
        if (!args.write_empty) return;
        // Zero a contiguous slab. Each expert owns a dense, aligned output,
        // so the empty path can use the original run1 linear stores.
        constexpr int elements = Tile::B_M * Tile::B_N;
        constexpr int vec = 4;
        auto* const ptr = static_cast<float*>(args.ptr_c)
            + expert * args.stride_c_group + slot * elements;
        auto output = make_gmem(ptr, elements * sizeof(float));
        const vector_t<float, vec> zero{};
        const int lane_offset = opus::thread_id_x() * vec;
        opus::static_for<elements / (Tile::BLOCK_SIZE * vec)>([&](auto i) {
            store<vec>(output, zero, lane_offset + i.value * Tile::BLOCK_SIZE * vec,
                       0, opus::number<5>{});
        });
        return;
    }

    int m_tile, n_tile;
    mixed_band_order(slot, args.m / Tile::B_M, args.n / Tile::B_N, m_tile, n_tile);
    const tile_t tile{
        m_tile * Tile::B_M, args.m, expert, 0, Tile::B_M, record[1], rows,
    };
    __shared__ __attribute__((aligned(16))) char smem[Tile::LDS_BYTES];
    gemm_a16w16_grouped_tile_body<Tile, false, true>(args, tile, n_tile * Tile::B_N, smem);
#else
    (void)args;
#endif
}
