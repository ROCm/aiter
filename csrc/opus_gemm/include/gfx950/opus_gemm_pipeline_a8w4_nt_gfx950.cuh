// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#include "opus_gemm_a8w4_nt_gfx950.cuh"

// One software pipeline for every gfx950 MXFP8 x MXFP4 NT or NN tile.
//
// Each K step is 128 wide. Every wave owns a (FragsM x FragsN) grid of 16x16
// MFMA outputs, split into four quadrants. The quadrants of tile k run as
// C00(k) C10(k) C01(k) C11(k), and the LDS reads of tile k+1 fill the gaps
// that the quadrants leave in the register file: B0 after C10, A0 after C01,
// A1/B1 under C00(k+1). The LDS ring has Stages stages, three by default.
// Tile k+Stages-1 is copied in two halves under C10(k) and C01(k), so a
// single barrier per step both publishes tile k+1 and retires the stage of
// tile k-1. A deeper ring keeps more tiles in flight per workgroup.
//
// WaveK > 1 splits K inside the workgroup. Each stage then holds WaveK
// consecutive K tiles, wave group g consumes tile g and the partial sums are
// reduced through LDS. The schedule above is unchanged.
//
// Without a K split the epilogue stages the BF16 tile in the idle ring, so
// every global store writes whole rows instead of 32 bytes in each of 16.
//
// SplitK additionally splits K across gridDim.z workgroups per tile. They
// write FP32 partial sums, which split_reduce adds up, see SplitArgs.
// StreamK runs a persistent grid instead, see gemm_stream_k.
namespace opus_a8w4_nt_pipe {

// Fixed physical registers for the fragments, accumulators and scales. The
// [[clang::amdgpu_pin_*]] attributes exist only in the amdgpu-pin-op-dst LLVM.
#if defined(__has_cpp_attribute)
#if __has_cpp_attribute(clang::amdgpu_pin_agpr)
#define OPUS_A8W4_HAS_PIN 1
#endif
#endif
#ifdef OPUS_A8W4_HAS_PIN
#define OPUS_A8W4_PIN_AGPR(r) [[clang::amdgpu_pin_agpr(r)]]
#define OPUS_A8W4_PIN_VGPR(r) [[clang::amdgpu_pin_vgpr(r)]]
#else
#define OPUS_A8W4_PIN_AGPR(r)
#define OPUS_A8W4_PIN_VGPR(r)
#endif
#define OPUS_A8W4_PIN(agpr, r, lhs, rhs)                         \
    do {                                                         \
        if constexpr(agpr) { OPUS_A8W4_PIN_AGPR(r) lhs = rhs; }  \
        else { OPUS_A8W4_PIN_VGPR(r) lhs = rhs; }                \
    } while(0)

#ifdef OPUS_A8W4_HAS_PIN
inline constexpr bool HasPin = true;
#else
inline constexpr bool HasPin = false;
#endif

struct NoPin {
    static constexpr bool Enabled = false;
};

enum class ScalePin { None, Agpr, Vgpr };
template<class Pin> constexpr ScalePin scale_pin() {
    if constexpr(Pin::Enabled) return Pin::Scales;
    else return ScalePin::None;
}

// A in a[0:FragsM*8), B after it, then the accumulator quadrants: C00 and
// C10 in AGPRs after B, C01 and C11 at the top of the arch VGPRs. Scales go
// to the AGPRs after C10 or to the arch VGPRs just below C01.
template<ScalePin Scales_ = ScalePin::None>
struct QuadrantPin {
    static constexpr bool Enabled = true;
    static constexpr ScalePin Scales = Scales_;
};

// NN keeps B as [K][N/2] bytes, two N values per byte. A tile then holds 128
// K rows of BN/2 bytes, and a 16B chunk c of row r sits in LDS slot
// c ^ nn_swizzle(r), which puts the 16 rows read by one ds_read_b64_tr_b4
// lane group in 16 different 16B bank groups.
template<int Chunks>
__host__ __device__ constexpr int nn_swizzle(int row) {
    return (row * Chunks / 16) & (Chunks - 1);
}

template<int Chunks>
constexpr bool nn_rows_spread() {
    for(int base = 0; base < 128; base += 16) {
        for(int chunk = 0; chunk < Chunks; ++chunk) {
            bool used[16]{};
            for(int r = base; r < base + 16; ++r) {
                const int group = (r * Chunks + (chunk ^ nn_swizzle<Chunks>(r))) % 16;
                if(used[group]) return false;
                used[group] = true;
            }
        }
    }
    return true;
}
static_assert(nn_rows_spread<1>() && nn_rows_spread<2>() && nn_rows_spread<4>() &&
              nn_rows_spread<8>() && nn_rows_spread<16>());

template<int BM, int BN, int WM, int WN, int WK = 1, unsigned GM = 16, bool Xcd_ = false,
         class Pin_ = NoPin, bool LateBarrier_ = false, bool BNN_ = false, bool SplitK_ = false,
         int Stages_ = 3, bool StreamK_ = false>
struct Traits {
    using Pin = Pin_;
    // Publish the next stage after C01 instead of C10, see late_step.
    static constexpr bool LateBarrier = LateBarrier_;
    // B is [K][N/2] instead of [N][K/2].
    static constexpr bool BNN = BNN_;
    // gridDim.z splits K across workgroups, see SplitArgs.
    static constexpr bool SplitK = SplitK_;
    // Persistent stream-K schedule, see gemm_stream_k.
    static constexpr bool StreamK = StreamK_;
    // LDS ring depth. Step k prefetches tile k + Stages - 1.
    static constexpr int Stages = Stages_;
    static constexpr int Ahead = Stages - 1;
    static constexpr int BlockM = BM;
    static constexpr int BlockN = BN;
    static constexpr int BlockK = 128;
    static constexpr int WaveM = WM;
    static constexpr int WaveN = WN;
    static constexpr int WaveK = WK;
    static constexpr int GroupWaves = WM * WN;
    static constexpr int Waves = GroupWaves * WK;
    static constexpr unsigned GroupM = GM;
    static constexpr bool XcdOrder = Xcd_;
    static constexpr int FragsM = BM / WM / 16;
    static constexpr int FragsN = BN / WN / 16;
    static constexpr int HalfM = FragsM / 2;
    static constexpr int HalfN = FragsN / 2;
    static constexpr int PanelBytes = 64 * sizeof(int32_t);
    static constexpr int PanelsA = (BM + 63) / 64;
    static constexpr int PanelsB = (BN + 63) / 64;
    static constexpr int ABytes = BM * 128;
    static constexpr int BBytes = BN * 64;
    static constexpr int TileBytes = ABytes + BBytes + (PanelsA + PanelsB) * PanelBytes;
    static constexpr int StageBytes = WK * TileBytes;
    static constexpr int LdsBytes = Stages * StageBytes;
    // One DMA issue moves 1 KiB: 8 rows of A or 16 rows of B.
    static constexpr int IssuesA = BM / 8;
    static constexpr int IssuesB = BN / 16;
    // NN: a B row of the tile is BN/2 bytes, one issue covers 2048/BN rows.
    static constexpr int BRowBytes = BN / 2;
    static constexpr int BRowChunks = BN / 32;
    static constexpr int BRowsPerIssue = 64 / BRowChunks;
    static constexpr int SlotsA = WK * IssuesA / Waves;
    static constexpr int SlotsB = WK * IssuesB / Waves;
    static constexpr int Slots = SlotsA + SlotsB;
    static constexpr int Half0 = Slots / 2;
    static constexpr int ScaleIssues = WK * (PanelsA + PanelsB);
    // DMA issues of one whole tile that every wave has made, a lower bound
    // for the vmcnt of each tile still in flight.
    static constexpr int TileIssues = Slots + ScaleIssues / Waves;
    static constexpr int ScaleWordsA = (FragsM + 3) / 4;
    static constexpr int ScaleWordsB = (FragsN + 3) / 4;
    static constexpr int PartialBytes = WK == 1 ? 0 : WK * GroupWaves * FragsM * FragsN * 64 * 16;
    // Pinned register layout, see QuadrantPin.
    static constexpr ScalePin PinScales = scale_pin<Pin>();
    static constexpr int QuadRegs = HalfM * HalfN * 4;
    static constexpr int PinA = 0;
    static constexpr int PinB = PinA + FragsM * 8;
    static constexpr int PinC00 = PinB + FragsN * 4;
    static constexpr int PinC10 = PinC00 + QuadRegs;
    static constexpr int PinC11 = 256 - QuadRegs;
    static constexpr int PinC01 = PinC11 - QuadRegs;
    // sa, sb and the next tile's raw words.
    static constexpr int ScaleRegs = 2 * (ScaleWordsA + ScaleWordsB);
    static constexpr int PinScale = PinScales == ScalePin::Agpr ? PinC10 + QuadRegs : PinC01 - ScaleRegs;

    static_assert(Waves == 4 || Waves == 8);
    static_assert(BM % (WM * 32) == 0 && BN % (WN * 32) == 0);
    // A packed scale word covers 64 rows: either one 32-row wave tile or whole words.
    static_assert(FragsM == 2 || FragsM % 4 == 0);
    static_assert(FragsN == 2 || FragsN % 4 == 0);
    // Every wave issues the same operand in the same DMA slot.
    static_assert(WK * IssuesA % Waves == 0 && WK * IssuesB % Waves == 0);
    static_assert(Half0 > 0);
    static_assert(!BNN || (BN >= 32 && BN <= 512));
    // The XCD order assumes a two-dimensional grid.
    static_assert(!SplitK || (!Xcd_ && !Pin::Enabled));
    static_assert(Stages >= 3 && (!LateBarrier || Stages == 3));
    static_assert(!StreamK || (WK == 1 && !SplitK && !Xcd_ && !Pin::Enabled));
    static_assert(LdsBytes <= 160 * 1024 && PartialBytes <= LdsBytes);
    static_assert(GM > 0);
    // A stock compiler drops the attributes. Refuse to build an unpinned
    // kernel under a pinned name.
    static_assert(!Pin::Enabled || HasPin, "register pinning needs the amdgpu-pin-op-dst LLVM");
    static_assert(!Pin::Enabled || (WK == 1 && PinC10 + QuadRegs +
                  (PinScales == ScalePin::Agpr ? ScaleRegs : 0) <= 256 && PinC01 >= 64));
};

#if defined(__gfx950__)

using opus_a8w4_nt::Args;
using opus_a8w4_nt::F32x4;
using opus_a8w4_nt::I32x2;
using opus_a8w4_nt::I32x4;
using opus_a8w4_nt::I32x8;
using opus_a8w4_nt::Swizzle;
using opus_a8w4_nt::swizzle;
using BF16x4 = __bf16 __attribute__((ext_vector_type(4)));

template<int Chunks>
OPUS_D I32x4 read_chunk(const OPUS_LDS_ADDR char* base, int row, int chunk) {
    const int offset = row * Chunks + (chunk ^ swizzle<Chunks, Swizzle::Fixed>(row));
    return *reinterpret_cast<const OPUS_LDS_ADDR I32x4*>(base + offset * 16);
}

// ds_read_b64_tr_b4. The builtin takes a non-const pointer but only reads.
OPUS_D I32x2 read_tr4(const OPUS_LDS_ADDR char* p) {
    return __builtin_amdgcn_ds_read_tr4_b64_v2i32(
        reinterpret_cast<OPUS_LDS_ADDR I32x2*>(const_cast<OPUS_LDS_ADDR char*>(p)));
}

OPUS_D I32x8 join(I32x4 lo, I32x4 hi) {
    return {lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]};
}

// Spread the LDS reads and DMA issues of one quadrant between its MFMAs.
template<int Mfmas, int Reads, int Copies = 0>
OPUS_D void schedule_quadrant() {
    opus::static_for<Mfmas>([&](auto i) {
        constexpr int I = decltype(i)::value;
        __builtin_amdgcn_sched_group_barrier(0x008, 1, 0);
        constexpr int Ds = Reads * (I + 1) / Mfmas - Reads * I / Mfmas;
        if constexpr(Ds > 0) __builtin_amdgcn_sched_group_barrier(0x100, Ds, 0);
        constexpr int Dma = Copies * (I + 1) / Mfmas - Copies * I / Mfmas;
        if constexpr(Dma > 0) __builtin_amdgcn_sched_group_barrier(0x820, Dma, 0);
    });
}

// Accumulator quadrant (MH, NH) lives in AGPRs unless the pinned layout puts
// it in arch VGPRs (C01 and C11).
template<class T, int NH>
constexpr bool acc_in_agpr() { return !T::Pin::Enabled || NH == 0; }

template<class T, int MH, int NH>
constexpr int acc_pin_base() {
    if constexpr(NH == 0) return MH == 0 ? T::PinC00 : T::PinC10;
    else return MH == 0 ? T::PinC01 : T::PinC11;
}

// Keep the accumulators of a quadrant in their bank across the following
// wait or producer branch. The constraint emits no instruction.
template<bool Agpr>
OPUS_D void anchor_one(const F32x4& c) {
    if constexpr(Agpr) asm volatile("" :: "a"(c) : "memory");
    else asm volatile("" :: "v"(c) : "memory");
}

template<class T, int MH, int NH>
OPUS_D void anchor(const F32x4 (&acc)[T::FragsM][T::FragsN]) {
    opus::static_for<T::HalfM>([&](auto i) {
        opus::static_for<T::HalfN>([&](auto j) {
            anchor_one<acc_in_agpr<T, NH>()>(
                acc[MH * T::HalfM + decltype(i)::value][NH * T::HalfN + decltype(j)::value]);
        });
    });
}


// A stream-K range: the output tile and its K tiles [k_begin, k_begin + k_tiles).
struct TileWork {
    unsigned tile_m, tile_n;
    int k_begin, k_tiles;
};

// Where a wave's fragments sit in the output tile, for the stream-K hook.
struct TileCoords {
    int m0, n0, wave_m, wave_n, wave_mn, row, q, lane, group;
};

// Stream-K kernels pass the range in work and a hook that sees the
// accumulators before the store and returns whether the tile is stored.
template<class T, class Hook = std::nullptr_t>
OPUS_D void gemm(Args args, float* partials = nullptr, TileWork work = {}, Hook&& hook = nullptr) {
    __shared__ __align__(16) uint8_t stages[T::LdsBytes];
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const int lane = threadIdx.x % 64;
    const int row = lane % 16;
    const int q = lane / 16;
    const int group = wave / T::GroupWaves;
    const int wave_mn = wave % T::GroupWaves;
    const int wave_m = (wave_mn % T::WaveM) * T::FragsM * 16;
    const int wave_n = (wave_mn / T::WaveM) * T::FragsN * 16;

    constexpr unsigned GroupM = T::GroupM;
    unsigned tile_m = blockIdx.y;
    unsigned tile_n = blockIdx.x;
    if constexpr(T::StreamK) {
        tile_m = work.tile_m;
        tile_n = work.tile_n;
    }
    if constexpr(T::XcdOrder) {
        // Workgroups are dealt to the eight XCDs round robin. Give each XCD a
        // contiguous range of logical tiles so the bands below share its L2.
        constexpr unsigned Xcds = 8;
        const unsigned total = gridDim.x * gridDim.y;
        const unsigned linear = tile_m * gridDim.x + tile_n;
        const unsigned xcd = linear % Xcds;
        const unsigned logical = xcd * (total / Xcds) + min(xcd, total % Xcds) + linear / Xcds;
        tile_n = logical % gridDim.x;
        tile_m = logical / gridDim.x;
    }
    if(gridDim.y > 1) {
        const unsigned panel_start = tile_m / GroupM * GroupM;
        const unsigned panel_index = (tile_m - panel_start) * gridDim.x + tile_n;
        const unsigned panel_rows = min(GroupM, gridDim.y - panel_start);
        tile_m = panel_start + panel_index % panel_rows;
        tile_n = panel_index / panel_rows;
    }
    const int m0 = tile_m * T::BlockM;
    const int n0 = tile_n * T::BlockN;
    const int b_pitch = T::BNN ? args.n / 2 : args.k / 2;
    // A split-K workgroup runs K tiles [k_begin, k_begin + k_tiles). The
    // launcher sizes the grid so that no range is empty.
    int k_begin = 0;
    int k_tiles = args.k / T::BlockK;
    if constexpr(T::SplitK) {
        const int per_split = (k_tiles + gridDim.z - 1) / gridDim.z;
        k_begin = blockIdx.z * per_split;
        k_tiles = min(per_split, k_tiles - k_begin);
    }
    if constexpr(T::StreamK) {
        k_begin = work.k_begin;
        k_tiles = work.k_tiles;
    }
    const int steps = (k_tiles + T::WaveK - 1) / T::WaveK;
    const int a_bytes = min(T::BlockM, args.m - m0) * args.k;
    const int b_bytes = T::BNN ? (args.k - 1) * b_pitch + min(T::BlockN, args.n - n0) / 2
                               : min(T::BlockN, args.n - n0) * b_pitch;
    auto ga = opus::make_gmem(args.a + int64_t(m0) * args.k, a_bytes);
    auto gb = opus::make_gmem(args.b + (T::BNN ? int64_t(n0) / 2 : int64_t(n0) * b_pitch), b_bytes);
    const int a_groups = (args.m + 63) / 64;
    const int b_groups = (args.n + 63) / 64;

    // K tiles past the end of a split-K stage read out of bounds, which
    // fills the stage with zeros and leaves the accumulators unchanged.
    auto prefetch_half = [&](auto half, int step, uint8_t* stage) {
        constexpr int Begin = decltype(half)::value == 0 ? 0 : T::Half0;
        constexpr int End = decltype(half)::value == 0 ? T::Half0 : T::Slots;
        opus::static_for<End - Begin>([&](auto s) {
            constexpr int Slot = Begin + decltype(s)::value;
            if constexpr(Slot < T::SlotsA) {
                const int issue = Slot * T::Waves + wave;
                const int g = issue / T::IssuesA;
                const int block = issue % T::IssuesA;
                const int r = block * 8 + lane / 8;
                const int chunk = (lane % 8) ^ swizzle<8, Swizzle::Fixed>(r);
                const int kt = step * T::WaveK + g;
                int offset = r * args.k + (k_begin + kt) * 128 + chunk * 16;
                if constexpr(T::WaveK > 1) offset = kt < k_tiles ? offset : a_bytes;
                ga.template async_load<16>(stage + g * T::TileBytes + block * 1024, offset);
            } else {
                const int issue = (Slot - T::SlotsA) * T::Waves + wave;
                const int g = issue / T::IssuesB;
                const int block = issue % T::IssuesB;
                const int kt = step * T::WaveK + g;
                int offset;
                if constexpr(T::BNN) {
                    const int r = block * T::BRowsPerIssue + lane / T::BRowChunks;
                    const int chunk = (lane % T::BRowChunks) ^ nn_swizzle<T::BRowChunks>(r);
                    offset = ((k_begin + kt) * 128 + r) * b_pitch + chunk * 16;
                } else {
                    const int r = block * 16 + lane / 4;
                    const int chunk = (lane % 4) ^ swizzle<4, Swizzle::Fixed>(r);
                    offset = r * b_pitch + (k_begin + kt) * 64 + chunk * 16;
                }
                if constexpr(T::WaveK > 1) offset = kt < k_tiles ? offset : b_bytes;
                gb.template async_load<16>(stage + g * T::TileBytes + T::ABytes + block * 1024, offset);
            }
        });
    };
    auto prefetch_scales = [&](int step, uint8_t* stage) {
        constexpr int PerGroup = T::PanelsA + T::PanelsB;
        opus::static_for<(T::ScaleIssues + T::Waves - 1) / T::Waves>([&](auto i) {
            constexpr int Round = decltype(i)::value;
            const int issue = Round * T::Waves + wave;
            auto copy = [&]() {
                const int g = issue / PerGroup;
                const int p = issue % PerGroup;
                const int kt = step * T::WaveK + g;
                const bool is_a = p < T::PanelsA;
                const int panel = is_a ? m0 / 64 + p : n0 / 64 + p - T::PanelsA;
                const int groups = is_a ? a_groups : b_groups;
                const bool valid = panel < groups && kt < k_tiles;
                const int32_t* src = is_a ? args.a_scale : args.b_scale;
                auto g_scale = opus::make_gmem(src + (valid ? (int64_t(k_begin + kt) * groups + panel) * 64 : 0),
                                               valid ? T::PanelBytes : 0);
                g_scale.template async_load<1>(
                    stage + g * T::TileBytes + T::ABytes + T::BBytes + p * T::PanelBytes, lane);
            };
            if constexpr((Round + 1) * T::Waves <= T::ScaleIssues) copy();
            else if(issue < T::ScaleIssues) copy();
        });
    };
    auto init_stage = [&](int step, uint8_t* stage) {
        prefetch_half(opus::number<0>{}, step, stage);
        prefetch_half(opus::number<1>{}, step, stage);
        prefetch_scales(step, stage);
    };
    auto tile_view = [&](int slot) {
        return opus::make_smem(stages + slot * T::StageBytes + group * T::TileBytes).ptr;
    };

    I32x8 a[T::FragsM];
    I32x4 b[T::FragsN];
    uint32_t sa[T::ScaleWordsA];
    uint32_t sb[T::ScaleWordsB];
    F32x4 acc[T::FragsM][T::FragsN];
    opus::static_for<T::FragsM>([&](auto fm) {
        opus::static_for<T::FragsN>([&](auto fn) {
            constexpr int FM = decltype(fm)::value;
            constexpr int FN = decltype(fn)::value;
            if constexpr(T::Pin::Enabled) {
                constexpr int MH = FM / T::HalfM;
                constexpr int NH = FN / T::HalfN;
                constexpr int Reg = acc_pin_base<T, MH, NH>() + ((FM % T::HalfM) * T::HalfN + FN % T::HalfN) * 4;
                OPUS_A8W4_PIN((acc_in_agpr<T, NH>()), Reg, acc[FM][FN], F32x4{});
            } else {
                acc[FM][FN] = F32x4{};
            }
        });
    });

    auto read_a = [&](auto half, const OPUS_LDS_ADDR char* tile) {
        opus::static_for<T::HalfM>([&](auto i) {
            constexpr int F = decltype(half)::value * T::HalfM + decltype(i)::value;
            const int r = wave_m + F * 16 + row;
            const auto v = join(read_chunk<8>(tile, r, q), read_chunk<8>(tile, r, q + 4));
            if constexpr(T::Pin::Enabled) OPUS_A8W4_PIN(true, T::PinA + F * 8, a[F], v);
            else a[F] = v;
        });
    };
    // NN: lane (q, row) of tr read h points at K row 32q + 16h + row. The
    // transpose hands lane row the 16 nibbles of column n of those rows, so
    // the two reads give the 32 K values of the NT fragment in order.
    const int nn_swz = T::BNN ? nn_swizzle<T::BRowChunks>(row) : 0;
    auto read_b = [&](auto half, const OPUS_LDS_ADDR char* tile) {
        opus::static_for<T::HalfN>([&](auto j) {
            constexpr int F = decltype(half)::value * T::HalfN + decltype(j)::value;
            I32x4 v;
            if constexpr(T::BNN) {
                const int col = wave_n + F * 16;
                const int byte = ((col / 32) ^ nn_swz) * 16 + (col / 16 % 2) * 8;
                const auto* base = tile + T::ABytes + (q * 32 + row) * T::BRowBytes + byte;
                const auto lo = read_tr4(base);
                const auto hi = read_tr4(base + 16 * T::BRowBytes);
                v = I32x4{lo[0], lo[1], hi[0], hi[1]};
            } else {
                v = read_chunk<4>(tile + T::ABytes, wave_n + F * 16 + row, q);
            }
            if constexpr(T::Pin::Enabled) OPUS_A8W4_PIN(true, T::PinB + F * 4, b[F], v);
            else b[F] = v;
        });
    };
    // Scale registers: sa, sb, then the raw words of the next tile.
    auto pin_scale = [&](auto slot, uint32_t& dst, uint32_t v) {
        constexpr int S = decltype(slot)::value;
        if constexpr(T::PinScales != ScalePin::None)
            OPUS_A8W4_PIN((T::PinScales == ScalePin::Agpr), T::PinScale + S, dst, v);
        else
            dst = v;
    };
    // Raw packed words. A 32-row wave tile selects its half of the word
    // after the read has landed.
    auto read_scales = [&](const OPUS_LDS_ADDR char* tile, uint32_t (&wa)[T::ScaleWordsA],
                           uint32_t (&wb)[T::ScaleWordsB]) {
        const auto* panels = reinterpret_cast<const OPUS_LDS_ADDR uint32_t*>(tile + T::ABytes + T::BBytes);
        constexpr int Words = T::ScaleWordsA + T::ScaleWordsB;
        opus::static_for<T::ScaleWordsA>([&](auto w) {
            constexpr int W = decltype(w)::value;
            const int p = (m0 % 64 + wave_m) / 64 + W;
            pin_scale(opus::number<Words + W>{}, wa[W], panels[p * 64 + lane]);
        });
        opus::static_for<T::ScaleWordsB>([&](auto w) {
            constexpr int W = decltype(w)::value;
            const int p = (n0 % 64 + wave_n) / 64 + W;
            pin_scale(opus::number<Words + T::ScaleWordsA + W>{}, wb[W], panels[(T::PanelsA + p) * 64 + lane]);
        });
    };
    const int shift_a = ((m0 + wave_m) % 64) / 16 * 8;
    const int shift_b = ((n0 + wave_n) % 64) / 16 * 8;
    auto set_scales = [&](const uint32_t (&wa)[T::ScaleWordsA], const uint32_t (&wb)[T::ScaleWordsB]) {
        opus::static_for<T::ScaleWordsA>([&](auto w) {
            constexpr int W = decltype(w)::value;
            pin_scale(opus::number<W>{}, sa[W], T::FragsM == 2 ? wa[W] >> shift_a : wa[W]);
        });
        opus::static_for<T::ScaleWordsB>([&](auto w) {
            constexpr int W = decltype(w)::value;
            pin_scale(opus::number<T::ScaleWordsA + W>{}, sb[W], T::FragsN == 2 ? wb[W] >> shift_b : wb[W]);
        });
    };

    auto mma = [&](auto mh, auto nh) {
        constexpr int MH = decltype(mh)::value;
        constexpr int NH = decltype(nh)::value;
        opus::static_for<T::HalfM>([&](auto i) {
            constexpr int FM = MH * T::HalfM + decltype(i)::value;
            opus::static_for<T::HalfN>([&](auto j) {
                constexpr int FN = NH * T::HalfN + decltype(j)::value;
                // B is MFMA source A so each lane owns four consecutive N outputs.
                const auto c = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(
                    join(b[FN], I32x4{}), a[FM], acc[FM][FN],
                    4, 0, FN % 4, sb[FN / 4], FM % 4, sa[FM / 4]);
                if constexpr(T::Pin::Enabled) {
                    constexpr int Reg = acc_pin_base<T, MH, NH>() + (decltype(i)::value * T::HalfN + decltype(j)::value) * 4;
                    OPUS_A8W4_PIN((acc_in_agpr<T, NH>()), Reg, acc[FM][FN], c);
                } else {
                    acc[FM][FN] = c;
                }
            });
        });
    };
    constexpr int QuadMfmas = T::HalfM * T::HalfN;
    constexpr int ReadsA = 2 * T::HalfM;
    constexpr int ReadsB = T::BNN ? 2 * T::HalfN : T::HalfN;
    constexpr int ReadsScale = T::ScaleWordsA + T::ScaleWordsB;
    using N0 = opus::number<0>;
    using N1 = opus::number<1>;

    // The late-barrier schedule leaves the LDS waits to the compiler, which
    // waits per fragment. LDS reads land in order, so A1, which C10 needs
    // first, goes ahead of B1 (C01).
    constexpr bool ImplicitWait = T::LateBarrier;
    auto read_second = [&](const OPUS_LDS_ADDR char* tile) {
        if constexpr(ImplicitWait) {
            read_a(N1{}, tile);
            read_b(N1{}, tile);
        } else {
            read_b(N1{}, tile);
            read_a(N1{}, tile);
        }
    };
    auto wait_reads = [&]() {
        if constexpr(!ImplicitWait) opus::s_waitcnt_lgkmcnt(opus::number<0>{});
        __builtin_amdgcn_sched_barrier(0);
    };

    // Fill Ahead stages, then wait for tile 0 only.
    init_stage(0, stages);
    if constexpr(T::Stages == 3) {
        if(steps > 1) {
            init_stage(1, stages + T::StageBytes);
            opus::s_waitcnt_vmcnt(opus::number<T::TileIssues>{});
        } else {
            opus::s_waitcnt_vmcnt(opus::number<0>{});
        }
    } else {
        opus::static_for<T::Ahead - 1>([&](auto i) {
            constexpr int Tile = decltype(i)::value + 1;
            if(steps > Tile) init_stage(Tile, stages + Tile * T::StageBytes);
        });
        opus::static_for<T::Ahead>([&](auto i) {
            constexpr int Later = T::Ahead - 1 - decltype(i)::value;
            if(min(steps, T::Ahead) - 1 == Later) opus::s_waitcnt_vmcnt(opus::number<Later * T::TileIssues>{});
        });
    }
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_sched_barrier(0);
    {
        const auto* first = tile_view(0);
        uint32_t wa[T::ScaleWordsA];
        uint32_t wb[T::ScaleWordsB];
        read_a(N0{}, first);
        read_b(N0{}, first);
        read_scales(first, wa, wb);
        opus::s_waitcnt_lgkmcnt(opus::number<0>{});
        __builtin_amdgcn_sched_barrier(0);
        set_scales(wa, wb);
        read_second(first);
        mma(N0{}, N0{});
        schedule_quadrant<QuadMfmas, ReadsA + ReadsB>();
        __builtin_amdgcn_sched_barrier(0);
    }

    int next_slot = 1;
    // by < Stages, so one wrap suffices.
    auto advance = [](int slot, int by) {
        if constexpr(T::Stages == 3) {
            if(by == 1) return slot == 2 ? 0 : slot + 1;
        }
        slot += by;
        return slot >= T::Stages ? slot - T::Stages : slot;
    };
    // C10 and C01 run from registers while both halves of step+2 are issued.
    // One barrier then publishes step+1, which C11 and C00 read.
    auto late_step = [&](auto has_future, int st, const OPUS_LDS_ADDR char* __restrict__ next) {
        constexpr bool HasFuture = decltype(has_future)::value;
        const int future_slot = advance(next_slot, 1);
        auto* future = stages + future_slot * T::StageBytes;
        wait_reads();
        if constexpr(HasFuture) {
            prefetch_half(N0{}, st + 2, future);
            mma(N1{}, N0{});
            schedule_quadrant<QuadMfmas, 0, T::Half0>();
            anchor<T, 1, 0>(acc);
            __builtin_amdgcn_sched_barrier(0);
            prefetch_half(N1{}, st + 2, future);
            mma(N0{}, N1{});
            schedule_quadrant<QuadMfmas, 0, T::Slots - T::Half0>();
            anchor<T, 0, 1>(acc);
            __builtin_amdgcn_sched_barrier(0);
            // The newest Slots loads are step+2; everything older is step+1.
            opus::s_waitcnt_vmcnt(opus::number<T::Slots>{});
        } else {
            mma(N1{}, N0{});
            anchor<T, 1, 0>(acc);
            mma(N0{}, N1{});
            anchor<T, 0, 1>(acc);
            opus::s_waitcnt_vmcnt(opus::number<0>{});
        }
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_sched_barrier(0);
        if constexpr(HasFuture) {
            prefetch_scales(st + 2, future);
            __builtin_amdgcn_sched_barrier(0);
        }

        // C10 was the last reader of B0 and C01 of A0. C11 uses A1 and B1.
        uint32_t wa[T::ScaleWordsA];
        uint32_t wb[T::ScaleWordsB];
        read_scales(next, wa, wb);
        read_b(N0{}, next);
        read_a(N0{}, next);
        mma(N1{}, N1{});
        schedule_quadrant<QuadMfmas, ReadsScale + ReadsB + ReadsA>();
        __builtin_amdgcn_sched_barrier(0);
        wait_reads();
        set_scales(wa, wb);

        read_second(next);
        mma(N0{}, N0{});
        schedule_quadrant<QuadMfmas, ReadsA + ReadsB>();
        __builtin_amdgcn_sched_barrier(0);
        next_slot = future_slot;
    };
    // Step st computes tile st and publishes tile st+1. Later is the number of
    // whole tiles after st+1 that are still in flight; with a future, the
    // first half of tile st+Ahead joins them.
    auto step = [&](auto has_future, auto later, int st, const OPUS_LDS_ADDR char* __restrict__ next) {
        constexpr bool HasFuture = decltype(has_future)::value;
        constexpr int Later = decltype(later)::value;
        const int future_slot = advance(next_slot, T::Ahead - 1);
        auto* future = stages + future_slot * T::StageBytes;
        wait_reads();

        // The first half of step+Ahead flies while every wave publishes step+1.
        if constexpr(HasFuture) {
            prefetch_half(N0{}, st + T::Ahead, future);
            mma(N1{}, N0{});
            schedule_quadrant<QuadMfmas, 0, T::Half0>();
            anchor<T, 1, 0>(acc);
            __builtin_amdgcn_sched_barrier(0);
            opus::s_waitcnt_vmcnt(opus::number<Later * T::TileIssues + T::Half0>{});
        } else {
            mma(N1{}, N0{});
            anchor<T, 1, 0>(acc);
            opus::s_waitcnt_vmcnt(opus::number<Later * T::TileIssues>{});
        }
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_sched_barrier(0);

        // C11 still consumes the current scales, so the new words wait aside.
        uint32_t wa[T::ScaleWordsA];
        uint32_t wb[T::ScaleWordsB];
        read_scales(next, wa, wb);
        read_b(N0{}, next);
        if constexpr(HasFuture) {
            prefetch_half(N1{}, st + T::Ahead, future);
            mma(N0{}, N1{});
            schedule_quadrant<QuadMfmas, ReadsB + ReadsScale, T::Slots - T::Half0>();
        } else {
            mma(N0{}, N1{});
            schedule_quadrant<QuadMfmas, ReadsB + ReadsScale>();
        }
        anchor<T, 0, 1>(acc);
        __builtin_amdgcn_sched_barrier(0);
        // The scale producer may branch. Keep it out of the quadrant groups.
        if constexpr(HasFuture) {
            prefetch_scales(st + T::Ahead, future);
            __builtin_amdgcn_sched_barrier(0);
        }

        // C01 was the last reader of A0. C11 still uses A1 and B1.
        read_a(N0{}, next);
        mma(N1{}, N1{});
        schedule_quadrant<QuadMfmas, ReadsA>();
        __builtin_amdgcn_sched_barrier(0);
        wait_reads();
        set_scales(wa, wb);

        read_second(next);
        mma(N0{}, N0{});
        schedule_quadrant<QuadMfmas, ReadsA + ReadsB>();
        __builtin_amdgcn_sched_barrier(0);
        next_slot = T::Ahead == 2 ? future_slot : advance(next_slot, 1);
    };
    auto run_step = [&](auto has_future, auto later, int st) {
        if constexpr(T::LateBarrier) late_step(has_future, st, tile_view(next_slot));
        else step(has_future, later, st, tile_view(next_slot));
    };
    for(int st = 0; st + T::Ahead < steps; ++st)
        run_step(std::true_type{}, opus::number<T::Ahead - 2>{}, st);
    // The last Ahead - 1 steps drain the ring, with fewer tiles behind each.
    opus::static_for<T::Ahead - 1>([&](auto i) {
        constexpr int Later = T::Ahead - 2 - decltype(i)::value;
        if(steps > 1 + Later) run_step(std::false_type{}, opus::number<Later>{}, steps - 2 - Later);
    });

    opus::s_waitcnt_lgkmcnt(opus::number<0>{});
    __builtin_amdgcn_sched_barrier(0);
    mma(N1{}, N0{});
    mma(N0{}, N1{});
    mma(N1{}, N1{});

    // With a K split, wave group g reduces and stores the fragments F with
    // F % WaveK == g.
    constexpr int Frags = T::FragsM * T::FragsN;
    if constexpr(T::WaveK > 1) {
        constexpr int GroupBytes = T::GroupWaves * Frags * 64 * 16;
        // The slot of tile steps-2 was never filled (steps < 2) or was retired
        // by the barrier of the last step, so only the readers need a barrier.
        constexpr bool OneSlot = T::WaveK * GroupBytes <= T::StageBytes;
        const int slot = OneSlot ? (steps + T::Stages - 2) % T::Stages : 0;
        if constexpr(!OneSlot) __syncthreads();
        auto* partial = reinterpret_cast<OPUS_LDS_ADDR F32x4*>(
            opus::make_smem(stages + slot * T::StageBytes).ptr);
        auto index = [&](int g, int f) { return ((g * T::GroupWaves + wave_mn) * Frags + f) * 64 + lane; };
        opus::static_for<T::FragsM>([&](auto fm) {
            opus::static_for<T::FragsN>([&](auto fn) {
                constexpr int F = decltype(fm)::value * T::FragsN + decltype(fn)::value;
                partial[index(group, F)] = acc[decltype(fm)::value][decltype(fn)::value];
            });
        });
        __syncthreads();
        opus::static_for<T::FragsM>([&](auto fm) {
            opus::static_for<T::FragsN>([&](auto fn) {
                constexpr int F = decltype(fm)::value * T::FragsN + decltype(fn)::value;
                if(F % T::WaveK == group) {
                    F32x4 sum = partial[index(0, F)];
                    opus::static_for<T::WaveK - 1>([&](auto g) { sum += partial[index(decltype(g)::value + 1, F)]; });
                    acc[decltype(fm)::value][decltype(fn)::value] = sum;
                }
            });
        });
    }

    // A K range of a split launch stores raw FP32 sums for split_reduce. The
    // kernel boundary makes them visible to it, so no ordering is needed here.
    if constexpr(T::SplitK) {
        if(gridDim.z > 1) {
            float* part = partials + int64_t(blockIdx.z) * args.m * args.n;
            opus::static_for<T::FragsM>([&](auto fm) {
                constexpr int FM = decltype(fm)::value;
                const int out_m = m0 + wave_m + FM * 16 + row;
                opus::static_for<T::FragsN>([&](auto fn) {
                    constexpr int FN = decltype(fn)::value;
                    const int out_n = n0 + wave_n + FN * 16 + q * 4;
                    const bool owner = T::WaveK == 1 || (FM * T::FragsN + FN) % T::WaveK == group;
                    if(owner && out_m < args.m && out_n < args.n)
                        *reinterpret_cast<F32x4*>(part + int64_t(out_m) * args.n + out_n) = acc[FM][FN];
                });
            });
            return;
        }
    }

    if constexpr(T::StreamK) {
        if(!hook(acc, TileCoords{m0, n0, wave_m, wave_n, wave_mn, row, q, lane, group})) return;
    }

    const bool aligned = (reinterpret_cast<uintptr_t>(args.out) & 7) == 0;
    const bool full = aligned && m0 <= args.m - T::BlockM && n0 <= args.n - T::BlockN;
    auto store = [&](auto is_full) {
        constexpr bool Full = decltype(is_full)::value;
        opus::static_for<T::FragsM>([&](auto fm) {
            constexpr int FM = decltype(fm)::value;
            const int out_m = m0 + wave_m + FM * 16 + row;
            opus::static_for<T::FragsN>([&](auto fn) {
                constexpr int FN = decltype(fn)::value;
                const int out_n = n0 + wave_n + FN * 16 + q * 4;
                const bool owner = T::WaveK == 1 || (FM * T::FragsN + FN) % T::WaveK == group;
                if(owner && (Full || (out_m < args.m && out_n < args.n))) {
                    auto* out = args.out + int64_t(out_m) * args.n + out_n;
                    // Two v_cvt_pk_bf16_f32, the same RNE result as hip_bfloat16.
                    const auto v = __builtin_bit_cast(opus::vector_t<uint16_t, 4>,
                                                      __builtin_convertvector(acc[FM][FN], BF16x4));
                    if(Full || aligned) {
                        __builtin_memcpy(__builtin_assume_aligned(out, 8), &v, sizeof(v));
                    } else {
                        opus::static_for<4>([&](auto i) {
                            constexpr int E = decltype(i)::value;
                            out[E] = __builtin_bit_cast(hip_bfloat16, v[E]);
                        });
                    }
                }
            });
        });
    };
    // Stage the BF16 tile in LDS so each wave store writes 1 KiB of whole rows.
    // A direct store writes 32 bytes into each of 16 rows.
    auto staged_store = [&](auto is_full) {
        constexpr bool Full = decltype(is_full)::value;
        constexpr int Pitch = T::BlockN * 2 + 32;
        constexpr int RowChunks = T::BlockN * 2 / 16;
        constexpr int Threads = T::Waves * 64;
        static_assert(T::BlockM * Pitch <= T::LdsBytes && T::BlockM * RowChunks % Threads == 0);
        auto* tile = opus::make_smem(stages).ptr;
        // Every wave has finished reading the ring.
        __syncthreads();
        opus::static_for<T::FragsM>([&](auto fm) {
            constexpr int FM = decltype(fm)::value;
            opus::static_for<T::FragsN>([&](auto fn) {
                constexpr int FN = decltype(fn)::value;
                const auto v = __builtin_bit_cast(uint64_t, __builtin_convertvector(acc[FM][FN], BF16x4));
                const int r = wave_m + FM * 16 + row;
                const int c = wave_n + FN * 16 + q * 4;
                *reinterpret_cast<OPUS_LDS_ADDR uint64_t*>(tile + r * Pitch + c * 2) = v;
            });
        });
        __syncthreads();
        opus::static_for<T::BlockM * RowChunks / Threads>([&](auto i) {
            const int index = decltype(i)::value * Threads + threadIdx.x;
            const int r = index / RowChunks;
            const int c = index % RowChunks * 8;
            const auto v = *reinterpret_cast<const OPUS_LDS_ADDR I32x4*>(tile + r * Pitch + c * 2);
            if(Full || (m0 + r < args.m && n0 + c < args.n))
                *reinterpret_cast<I32x4*>(args.out + int64_t(m0 + r) * args.n + n0 + c) = v;
        });
    };
    if constexpr(T::WaveK == 1) {
        if((reinterpret_cast<uintptr_t>(args.out) & 15) == 0) {
            if(m0 <= args.m - T::BlockM && n0 <= args.n - T::BlockN) staged_store(std::true_type{});
            else staged_store(std::false_type{});
            return;
        }
    }
    if(full) store(std::true_type{});
    else store(std::false_type{});
}

// Stream-K, see StreamKArgs. Workgroup g owns iterations
// [total * g / G, total * (g + 1) / G). Only its first range can start inside
// a tile, so it leaves at most one partial; only its last range can hold a
// tile's first K tile without the rest, so it reduces at most one tile, and
// only from workgroups g' > g, which publish before doing anything else.
// All G workgroups are resident, so the wait always ends. Partials and flags
// use SC1 loads and stores, which bypass the per-XCD L2 for coherence.
template<class T>
OPUS_D void gemm_stream_k(opus_a8w4_nt::StreamKArgs sk) {
    static_assert(T::StreamK);
    const Args& args = sk.base;
    constexpr int Frags = T::FragsM * T::FragsN;
    constexpr int TileFloats = T::BlockM * T::BlockN;
    constexpr opus::number<16> Coherent{};
    const int iters = args.k / T::BlockK;
    const int tiles_n = (args.n + T::BlockN - 1) / T::BlockN;
    const int64_t total = int64_t(tiles_n) * ((args.m + T::BlockM - 1) / T::BlockM) * iters;
    auto range_begin = [&](int g) { return total * g / gridDim.x; };
    auto slot = [&](int g) { return opus::make_gmem(sk.partials + int64_t(g) * TileFloats, TileFloats * sizeof(float)); };
    auto index = [](const TileCoords& c, int f) { return ((c.wave_mn * Frags + f) * 64 + c.lane) * 4; };
    const int g = blockIdx.x;
    const int64_t begin = range_begin(g);
    const int64_t end = range_begin(g + 1);
    for(int64_t it = begin; it < end;) {
        const int t = it / iters;
        const int k0 = it % iters;
        const int len = min(int64_t(iters - k0), end - it);
        // The previous range may still be reading its staged output from LDS.
        if(it != begin) __syncthreads();
        const TileWork work{unsigned(t / tiles_n), unsigned(t % tiles_n), k0, len};
        gemm<T>(args, nullptr, work, [&](auto& acc, const TileCoords& c) {
            if(k0 > 0) {
                auto part = slot(g);
                opus::static_for<T::FragsM>([&](auto fm) {
                    opus::static_for<T::FragsN>([&](auto fn) {
                        constexpr int FM = decltype(fm)::value, FN = decltype(fn)::value;
                        part.template store<4>(acc[FM][FN], index(c, FM * T::FragsN + FN), 0, Coherent);
                    });
                });
                opus::s_waitcnt_vmcnt(opus::number<0>{});
                __syncthreads();
                if(threadIdx.x == 0) __hip_atomic_store(sk.flags + g, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                return false;
            }
            const int64_t tile_end = int64_t(t + 1) * iters;
            for(int w = g + 1; len < iters && range_begin(w) < tile_end; ++w) {
                if(threadIdx.x == 0) {
                    while(__hip_atomic_load(sk.flags + w, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == 0)
                        __builtin_amdgcn_s_sleep(1);
                    __hip_atomic_store(sk.flags + w, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
                __syncthreads();
                auto part = slot(w);
                opus::static_for<T::FragsM>([&](auto fm) {
                    opus::static_for<T::FragsN>([&](auto fn) {
                        constexpr int FM = decltype(fm)::value, FN = decltype(fn)::value;
                        acc[FM][FN] += part.template load<4>(index(c, FM * T::FragsN + FN), 0, Coherent);
                    });
                });
            }
            return true;
        });
        it += len;
    }
}

// out = BF16(sum over z of partials[z]), four consecutive outputs per thread,
// added in split order so that the result is reproducible. N % 4 == 0.
OPUS_D void split_reduce(opus_a8w4_nt::SplitReduceArgs args) {
    const int64_t quads = int64_t(args.m) * args.n / 4;
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if(i >= quads) return;
    const auto* src = reinterpret_cast<const F32x4*>(args.partials) + i;
    F32x4 sum = src[0];
#pragma unroll 4
    for(int s = 1; s < args.splits; ++s) sum += src[s * quads];
    const auto v = __builtin_bit_cast(opus::vector_t<uint16_t, 4>, __builtin_convertvector(sum, BF16x4));
    auto* out = args.out + i * 4;
    if((reinterpret_cast<uintptr_t>(args.out) & 7) == 0) {
        __builtin_memcpy(__builtin_assume_aligned(out, 8), &v, sizeof(v));
    } else {
        opus::static_for<4>([&](auto e) { out[decltype(e)::value] = __builtin_bit_cast(hip_bfloat16, v[decltype(e)::value]); });
    }
}

#endif // __gfx950__

} // namespace opus_a8w4_nt_pipe
