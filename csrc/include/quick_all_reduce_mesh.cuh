#pragma once
// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// INT4 "mesh" all-reduce for bf16 payloads. The two-shot is the HIP port of the FlyDSL mesh
// schedule (aiter/ops/flydsl/kernels/comm/quick_allreduce_mesh.py, codec in
// quick_allreduce_codec.py) and produces the same bits as the FlyDSL kernel for the same tile
// row; the one-shot (MeshOneShot, TP2/TP4) trades wire bytes for a hop.
//
// Wire format of a rank-tile (kBlock threads x one 16 B atom): one nibble word per thread, eight
// INT4 codes q + 8 in [0, 15], then one signed E5M2 scale byte (bias 12) per group of 16 values
// (a thread and its xor-1 neighbour), four bytes per i32, padded to a 64 B sector. Arithmetic is
// packed fp16: bf16 is converted on load and back on store.
//
// Each tile is quantized once per destination into LDS, then fanned out to the N-1 peers with
// 16 B non-temporal stores, one quad (a 64 B sector) per (peer, sector), and published by a 64 B
// colour sector after the payload. This rank's reduce-scatter share and its reduced chunk never
// leave registers. The grid is persistent: block b of every rank owns tiles b, b + grid, ... and
// pairs with block b of its peers through one inbox slot per (phase, block, source rank).
#include "quick_all_reduce_base.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace aiter {
namespace qr_mesh {

static constexpr int kQuadLanes = 4;  // 4 lanes x 16 B: one 64 B sector
static constexpr int kSectorI32 = 16; // i32 per 64 B sector
static constexpr int kFlagLanes = 8;  // the colour sector, as 8 lanes x 8 B
static constexpr int kPhases    = 2;  // reduce-scatter, all-gather
static constexpr int kMaxWorld  = 8;
// sc0 sc1: the inbox loads go past L1 and L2.
static constexpr int kRecvAux = 1 | 16;

struct KernelArgs
{
    void const* inp; // bf16
    void* out;       // bf16
    uint32_t nbytes;
    uint32_t num_tiles;        // units: row / block of them per tile of the payload
    uint32_t grid;             // inbox slots per (phase, source rank), and colours
    uint32_t* colors;          // one per block, advanced on the device
    uint8_t* inbox[kMaxWorld]; // this configuration's inbox region on every rank
#ifdef QR_MESH_TRACE
    uint64_t* trace; // per block, s_memrealtime at the phase boundaries of its first tile
#endif
};

#ifdef QR_MESH_TRACE
inline uint64_t* g_trace = nullptr;
#define QR_MESH_MARK(a, i, n)                                                              \
    do                                                                                     \
    {                                                                                      \
        if((a).trace != nullptr && (i) == 0 && tid == 0)                                  \
            (a).trace[blockIdx.x * 16 + (n)] = __builtin_amdgcn_s_memrealtime();          \
    } while(0)
#else
#define QR_MESH_MARK(a, i, n) \
    do                        \
    {                         \
    } while(0)
#endif

// Rank-tile geometry: the nibble plane, then the scale plane (four scale bytes per i32, one per
// kGroup values) padded to a sector.
template <int kBlock, int kGroup = 16>
struct Int4Tile
{
    static_assert(kGroup == 16 || kGroup == 32);
    static constexpr int kThreadsPerScaleI32 = kGroup / 2; // 8 values a thread, 4 bytes an i32
    static constexpr int kScaleOffI32 = kBlock;
    static constexpr int kScaleI32 =
        (kBlock / kThreadsPerScaleI32 + kSectorI32 - 1) / kSectorI32 * kSectorI32;
    static constexpr int kRankTileI32 = kBlock + kScaleI32;
    static constexpr int kSectors     = kRankTileI32 / kSectorI32;
};

// Bytes of one configuration's inbox: one slot per (phase, block, source rank), each holding
// super_tile rank payloads and the colour sector, or the one-shot's whole-unit packets.
inline int64_t inbox_bytes(int world_size, int block, int super_tile, int grid, int proto)
{
    if(proto >= 2) // two colour parities of whole-unit packets
    {
        int const tps = proto == 3 ? 16 : 8;
        int const sc  = (block / tps + kSectorI32 - 1) / kSectorI32 * kSectorI32;
        return int64_t(2) * grid * world_size * (int64_t(kAtoms) * (block + sc) + kSectorI32) * 4;
    }
    int const scale_i32         = (block / 8 + kSectorI32 - 1) / kSectorI32 * kSectorI32;
    int64_t const rank_tile_i32 = block + scale_i32;
    int64_t const wire_tile_i32 =
        int64_t(super_tile) * (kAtoms / world_size) * rank_tile_i32 + kSectorI32;
    return int64_t(kPhases) * grid * world_size * wire_tile_i32 * 4;
}

using f16x2_t  = _Float16 __attribute__((ext_vector_type(2)));
using bf16x2_t = __bf16 __attribute__((ext_vector_type(2)));
using f32x2_t  = float __attribute__((ext_vector_type(2)));

__device__ __forceinline__ f16x2_t as_f16x2(uint32_t v) { return __builtin_bit_cast(f16x2_t, v); }
__device__ __forceinline__ uint32_t as_u32(f16x2_t v) { return __builtin_bit_cast(uint32_t, v); }

__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t v)
{
    f32x2_t const f = __builtin_convertvector(__builtin_bit_cast(bf16x2_t, v), f32x2_t);
    return as_u32(__builtin_convertvector(f, f16x2_t));
}

__device__ __forceinline__ uint32_t f16x2_to_bf16x2(uint32_t v)
{
    f32x2_t const f = __builtin_convertvector(as_f16x2(v), f32x2_t);
    return __builtin_bit_cast(uint32_t, __builtin_convertvector(f, bf16x2_t));
}

__device__ __forceinline__ int32x4_t atom_bf16_to_f16(int32x4_t v)
{
    int32x4_t r;
#pragma unroll
    for(int i = 0; i < 4; i++)
        r[i] = bf16x2_to_f16x2(v[i]);
    return r;
}

__device__ __forceinline__ int32x4_t atom_f16_to_bf16(int32x4_t v)
{
    int32x4_t r;
#pragma unroll
    for(int i = 0; i < 4; i++)
        r[i] = f16x2_to_bf16x2(v[i]);
    return r;
}

__device__ __forceinline__ static int32_t
buffer_load_dword(int32x4_t srsrc,
                  int32_t voffset,
                  int32_t soffset,
                  int32_t aux) __asm("llvm.amdgcn.raw.buffer.load.i32");

// The value of the xor-1 neighbour lane (quad_perm [1, 0, 3, 2]).
__device__ __forceinline__ uint32_t lane_xor1(uint32_t v)
{
    return __builtin_amdgcn_update_dpp(0, static_cast<int>(v), 0xB1, 0xF, 0xF, false);
}

// The value of the xor-2 neighbour lane (quad_perm [2, 3, 0, 1]).
__device__ __forceinline__ uint32_t lane_xor2(uint32_t v)
{
    return __builtin_amdgcn_update_dpp(0, static_cast<int>(v), 0x4E, 0xF, 0xF, false);
}

// The scale word of a 16-lane group with group-32 scales: on its first lane, the bytes of lanes
// +0, +4, +8, +12 (row_shl stays inside the row). Only that lane stores it.
__device__ __forceinline__ uint32_t gather_scale_word32(uint32_t e)
{
    int const v       = static_cast<int>(e);
    uint32_t const e1 = __builtin_amdgcn_update_dpp(0, v, 0x104, 0xF, 0xF, false);
    uint32_t const e2 = __builtin_amdgcn_update_dpp(0, v, 0x108, 0xF, 0xF, false);
    uint32_t const e3 = __builtin_amdgcn_update_dpp(0, v, 0x10C, 0xF, 0xF, false);
    return e | (e1 << 8) | (e2 << 16) | (e3 << 24);
}

// The scale word of an 8-lane group: on its first lane, the bytes of lanes +0, +2, +4, +6
// (row_shl stays inside a 16-lane row). Only that lane stores it.
__device__ __forceinline__ uint32_t gather_scale_word(uint32_t e)
{
    int const v       = static_cast<int>(e);
    uint32_t const e1 = __builtin_amdgcn_update_dpp(0, v, 0x102, 0xF, 0xF, false);
    uint32_t const e2 = __builtin_amdgcn_update_dpp(0, v, 0x104, 0xF, 0xF, false);
    uint32_t const e3 = __builtin_amdgcn_update_dpp(0, v, 0x106, 0xF, 0xF, false);
    return e | (e1 << 8) | (e2 << 16) | (e3 << 24);
}

// Signed E5M2 scale byte, bias 12: +-(1 + m/4) * 2**(e - 12), 0x00 only for zero. The mantissa
// rounds to nearest, the exponent saturates at both ends.
__device__ __forceinline__ uint32_t scale_encode(float x)
{
    uint32_t const sign = x < 0.f ? 0x80u : 0u;
    uint32_t const bits = __float_as_uint(x) & 0x7FFFFFFFu;
    int e               = static_cast<int>(bits >> 23) - 127;
    uint32_t m2         = ((bits & 0x7FFFFFu) + (1u << 20)) >> 21;
    if(m2 == 4)
    {
        e += 1;
        m2 = 0;
    }
    int e5              = e + 12;
    bool const overflow = e5 > 31;
    if(overflow)
        m2 = 3;
    e5                  = e5 < 0 ? 0 : (overflow ? 31 : e5);
    uint32_t const byte = sign | (static_cast<uint32_t>(e5) << 2) | (m2 & 3u);
    return x == 0.f ? 0u : (byte == 0u ? 1u : byte);
}

__device__ __forceinline__ float scale_value(uint32_t b)
{
    uint32_t const e5 = (b >> 2) & 31u;
    uint32_t const m2 = b & 3u;
    float const mag   = __uint_as_float(((e5 + 127u - 12u) << 23) | (m2 << 21));
    float const v     = (b & 0x80u) ? -mag : mag;
    return b == 0u ? 0.f : v;
}

// The dequantization step of a group, -scale / 8: the signed extremum decodes to code 0.
__device__ __forceinline__ f16x2_t decode_scale(uint32_t e)
{
    return f16x2_t(static_cast<_Float16>(scale_value(e) * -0.125f));
}

// 1 / y, correctly rounded, for |y| in [1e-7, 2**17]: the steps of the compiler's f32 division
// with no operand scaling. Spelled out because under -fgpu-flush-denormals-to-zero the compiler
// brackets its own sequence with MODE register writes; nothing here is denormal.
__device__ __forceinline__ float reciprocal(float y)
{
    float r       = __builtin_amdgcn_rcpf(y);
    r             = __builtin_fmaf(__builtin_fmaf(-y, r, 1.0f), r, r);
    float const q = __builtin_fmaf(__builtin_fmaf(-y, r, 1.0f), r, r);
    return __builtin_fmaf(__builtin_fmaf(-y, q, 1.0f), r, q);
}

// Per fp16 lane, the operand of the larger magnitude; ties take b.
__device__ __forceinline__ uint32_t pick_larger_magnitude(uint32_t a, uint32_t b)
{
    uint32_t const lo = (a & 0x7FFFu) > (b & 0x7FFFu) ? (a & 0xFFFFu) : (b & 0xFFFFu);
    uint32_t const hi =
        ((a >> 16) & 0x7FFFu) > ((b >> 16) & 0x7FFFu) ? (a & 0xFFFF0000u) : (b & 0xFFFF0000u);
    return lo | hi;
}

// Quantizes one atom (8 fp16) against the signed extremum of its kGroup-value group (a thread
// and its xor-1 neighbour, or the whole quad). Returns the nibble word; e is the group's scale
// byte.
template <int kGroup = 16>
__device__ __forceinline__ uint32_t quant_atom(int32x4_t const& x, uint32_t& e)
{
#pragma clang fp contract(off)
    f16x2_t const p0 = as_f16x2(x[0]);
    f16x2_t const p1 = as_f16x2(x[1]);
    f16x2_t const p2 = as_f16x2(x[2]);
    f16x2_t const p3 = as_f16x2(x[3]);
    f16x2_t wmax     = __builtin_elementwise_max(__builtin_elementwise_max(p0, p1),
                                             __builtin_elementwise_max(p2, p3));
    f16x2_t wmin     = __builtin_elementwise_min(__builtin_elementwise_min(p0, p1),
                                             __builtin_elementwise_min(p2, p3));
    wmax = __builtin_elementwise_max(wmax, as_f16x2(lane_xor1(as_u32(wmax))));
    wmin = __builtin_elementwise_min(wmin, as_f16x2(lane_xor1(as_u32(wmin))));
    if constexpr(kGroup == 32)
    {
        wmax = __builtin_elementwise_max(wmax, as_f16x2(lane_xor2(as_u32(wmax))));
        wmin = __builtin_elementwise_min(wmin, as_f16x2(lane_xor2(as_u32(wmin))));
    }

    uint32_t const pk       = pick_larger_magnitude(as_u32(wmax), as_u32(wmin));
    uint32_t const lo       = pk & 0xFFFFu;
    uint32_t const hi       = pk >> 16;
    uint16_t const ext_bits = static_cast<uint16_t>((lo & 0x7FFFu) > (hi & 0x7FFFu) ? lo : hi);
    float const ext         = static_cast<float>(__builtin_bit_cast(_Float16, ext_bits));

    e             = scale_encode(ext);
    float const d = scale_value(e) * -0.125f;
    // An all-zero group has d == 0; the epsilon and the clamp keep the fp16 factor finite.
    float enc = reciprocal(d + 1e-7f);
    enc       = enc < -65504.f ? -65504.f : enc;
    enc       = enc > 65504.f ? 65504.f : enc;

    f16x2_t const enc2 = f16x2_t(static_cast<_Float16>(enc));
    f16x2_t const qmin = f16x2_t(static_cast<_Float16>(-8.0f));
    f16x2_t const qmax = f16x2_t(static_cast<_Float16>(7.0f));
    // In [1024, 2048) the fp16 ulp is 1: adding 1024 + 8 rounds half to even and leaves q + 8
    // in the low mantissa bits.
    f16x2_t const magic = f16x2_t(static_cast<_Float16>(1032.0f));
    uint32_t word       = 0;
#pragma unroll
    for(int i = 0; i < 4; i++)
    {
        f16x2_t const w =
            __builtin_elementwise_min(__builtin_elementwise_max(as_f16x2(x[i]) * enc2, qmin), qmax);
        word |= (as_u32(w + magic) & 0x000F000Fu) << (4 * i);
    }
    return word;
}

// code | 0x6400 is 1024 + code in fp16; adding -(1024 + 8) leaves code - 8.
__device__ __forceinline__ f16x2_t unpack_codes(uint32_t word, int i)
{
#pragma clang fp contract(off)
    return as_f16x2(((word >> (4 * i)) & 0x000F000Fu) | 0x64006400u) + as_f16x2(0xE408E408u);
}

__device__ __forceinline__ int32x4_t dequant_atom(uint32_t word, f16x2_t scale)
{
#pragma clang fp contract(off)
    int32x4_t r;
#pragma unroll
    for(int i = 0; i < 4; i++)
        r[i] = as_u32(unpack_codes(word, i) * scale);
    return r;
}

__device__ __forceinline__ void dequant_acc(uint32_t word, f16x2_t scale, int32x4_t& acc)
{
#pragma unroll
    for(int i = 0; i < 4; i++)
        acc[i] =
            as_u32(__builtin_elementwise_fma(unpack_codes(word, i), scale, as_f16x2(acc[i])));
}

__device__ __forceinline__ int32x4_t add_atom(int32x4_t const& a, int32x4_t const& b)
{
#pragma clang fp contract(off)
    int32x4_t r;
#pragma unroll
    for(int i = 0; i < 4; i++)
        r[i] = as_u32(as_f16x2(a[i]) + as_f16x2(b[i]));
    return r;
}

// Only LDS needs ordering at the workgroup barriers: peer stores stay in flight until publish.
// A one-wave workgroup issues its LDS accesses in order and needs no barrier at all.
template <int kBlock>
__device__ __forceinline__ void block_barrier()
{
    if constexpr(kBlock == kWavefront)
        asm volatile("" ::: "memory");
    else
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

// kRow is the tile row the payload is cut into and the ranks' shares are taken from, in
// threads; a workgroup of kBlock threads runs one kRow / kBlock-th of every row of a tile (a
// unit). The ownership, and so every output bit, depends on kRow alone.
template <int kWorld, int kRank, int kBlock, int kSuperTile, int kRow>
struct Mesh
{
    static_assert(kWorld == 2 || kWorld == 4 || kWorld == 8);
    static_assert(kRank >= 0 && kRank < kWorld);
    static_assert(kBlock % kWavefront == 0);
    static_assert(kRow % kBlock == 0, "a unit is a whole fraction of a tile row");

    using Tile                        = Int4Tile<kBlock>;
    static constexpr int kRankAtoms   = kAtoms / kWorld;
    static constexpr int kPush        = kWorld - 1;
    static constexpr int kRankTileI32 = Tile::kRankTileI32;
    static constexpr int kSectors     = Tile::kSectors;
    static constexpr int kScaleOffI32 = Tile::kScaleOffI32;
    static constexpr int kPayloadI32  = kRankAtoms * kRankTileI32;
    static constexpr int kReleaseI32  = kSuperTile * kPayloadI32;
    static constexpr int kWireTileI32 = kReleaseI32 + kSectorI32;
    static constexpr int kQuads       = kBlock / kQuadLanes;
    static constexpr int kPackRows       = kPush * kRankAtoms;
    static constexpr uint32_t kSubs      = kRow / kBlock; // units per tile
    static constexpr uint32_t kTileBytes = kRow * kAtoms * sizeof(int32x4_t);
    static constexpr uint32_t kAtomBytes = kRow * sizeof(int32x4_t);
    static_assert(kPush * kFlagLanes <= kWavefront, "the colour stores must fit in wave 0");

    // Destination j in rank order, skipping this rank.
    static constexpr int push_peer(int j) { return j < kRank ? j : j + 1; }

    int tid;
    int quad_id;
    int lane_in_quad;
    int scale_slot;
    int pair_in_slot;
    bool scale_leader;
    uint8_t* fan_peer; // this quad's fanout destination
    uint8_t* flag_peer;
    uint8_t* self_inbox;
    int32x4_t inbox_rsrc;
    int32x4_t in_rsrc;
    int32x4_t out_rsrc;
    uint32_t slot_base[kPhases]; // i32 offset of (phase, this block, source 0)
    int32_t* pack;

    __device__ static uint8_t* select_push_peer(KernelArgs const& a, int j)
    {
        uint8_t* base = a.inbox[push_peer(0)];
#pragma unroll
        for(int i = 1; i < kPush; i++)
            base = j == i ? a.inbox[push_peer(i)] : base;
        return base;
    }

    __device__ uint32_t slot(int phase, int src, uint32_t sub) const
    {
        return slot_base[phase] + src * kWireTileI32 + sub * kPayloadI32;
    }

    // Byte offset of this thread's 16 B of an atom of a unit. The whole offset goes in the
    // VGPR operand: the bounds check that drops a partial last tile's loads and stores does
    // not include the SGPR offset.
    __device__ uint32_t atom_offset(uint32_t unit, int atom) const
    {
        uint32_t const tile = unit / kSubs;
        uint32_t const col  = (unit % kSubs) * kBlock + tid;
        return tile * kTileBytes + atom * kAtomBytes + col * 16;
    }

    __device__ int32x4_t load_atom(uint32_t unit, int atom) const
    {
        return atom_bf16_to_f16(buffer_load_dwordx4(in_rsrc, atom_offset(unit, atom), 0, 0));
    }

    __device__ void store_atom(uint32_t unit, int atom, int32x4_t const& v) const
    {
        buffer_store_dwordx4(atom_f16_to_bf16(v), out_rsrc, atom_offset(unit, atom), 0, 0);
    }

    __device__ void lds_write_packet(int row, uint32_t word, uint32_t scale_word) const
    {
        pack[row * kRankTileI32 + tid] = word;
        if(scale_leader)
            pack[row * kRankTileI32 + kScaleOffI32 + scale_slot] = scale_word;
    }

    // Quantizes every destination's slice of the tile into LDS; this rank's slice is not packed.
    __device__ void pack_reduce_scatter(int32x4_t const (&x)[kAtoms]) const
    {
#pragma unroll
        for(int j = 0; j < kPush; j++)
        {
#pragma unroll
            for(int k = 0; k < kRankAtoms; k++)
            {
                uint32_t e;
                uint32_t const word = quant_atom(x[push_peer(j) * kRankAtoms + k], e);
                lds_write_packet(j * kRankAtoms + k, word, gather_scale_word(e));
            }
        }
    }

    // Quantizes the reduced chunk once, into the rows every destination reads, and decodes this
    // rank's own copy from the same packet so that every rank stores the same bits.
    __device__ void pack_all_gather(int32x4_t const (&acc)[kRankAtoms],
                                    int32x4_t (&own)[kRankAtoms]) const
    {
#pragma unroll
        for(int k = 0; k < kRankAtoms; k++)
        {
            uint32_t e;
            uint32_t const word = quant_atom(acc[k], e);
            lds_write_packet(k, word, gather_scale_word(e));
            own[k] = dequant_atom(word, decode_scale(e));
        }
    }

    // NT-stores one rank-tile per rank-atom from LDS into every destination's inbox: per
    // rank-atom, stripes of up to 8 sectors, one quad per (destination, sector) of a stripe,
    // destinations fastest, so one store instruction reaches every peer.
    template <int kPhase>
    __device__ void fanout(uint32_t sub) const
    {
        constexpr int kWidth = (kQuads / kPush) < 8 ? (kQuads / kPush) : 8;
        uint32_t const dst   = slot(kPhase, kRank, sub);
        int const j          = quad_id % kPush;
        int const s_in       = quad_id / kPush;
#pragma unroll
        for(int k = 0; k < kRankAtoms; k++)
        {
#pragma unroll
            for(int base = 0; base < kSectors; base += kWidth)
            {
                int const width = (kSectors - base) < kWidth ? (kSectors - base) : kWidth;
                if(s_in < width)
                {
                    int const vec = (base + s_in) * kSectorI32 + lane_in_quad * 4;
                    int const row = kPhase == 0 ? j * kRankAtoms + k : k;
                    int32x4_t const v =
                        *reinterpret_cast<int32x4_t const*>(pack + row * kRankTileI32 + vec);
                    uint32_t const off = (dst + k * kRankTileI32 + vec) * 4;
                    __builtin_nontemporal_store(v, reinterpret_cast<int32x4_t*>(fan_peer + off));
                }
            }
        }
    }

    // Drains this block's payload stores, then writes the colour sector into every peer.
    __device__ void publish(int phase, uint32_t color) const
    {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        block_barrier<kBlock>();
        if(tid < kPush * kFlagLanes)
        {
            uint32_t const off =
                (slot(phase, kRank, 0) + kReleaseI32 + (tid % kFlagLanes) * 2) * 4;
            uint64_t const v = (static_cast<uint64_t>(color) << 32) | color;
            __builtin_nontemporal_store(v, reinterpret_cast<uint64_t*>(flag_peer + off));
        }
    }

    // Lane t < N-1 watches one source's colour sector; the payload loads follow the barrier.
    __device__ void wait_release(int phase, uint32_t color) const
    {
        if(tid < kPush)
        {
            int const src      = tid + (tid >= kRank ? 1 : 0);
            uint32_t const off = (slot(phase, src, 0) + kReleaseI32) * 4;
            uint32_t* flag     = reinterpret_cast<uint32_t*>(self_inbox + off);
            while(__hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) != color) {}
        }
        block_barrier<kBlock>();
    }

    __device__ void
    recv(int phase, int src, uint32_t sub, int k, uint32_t& word, uint32_t& scale_word) const
    {
        uint32_t const base = (slot(phase, src, sub) + k * kRankTileI32) * 4;
        word = buffer_load_dword(inbox_rsrc, tid * 4, base, kRecvAux);
        scale_word =
            buffer_load_dword(inbox_rsrc, (kScaleOffI32 + scale_slot) * 4, base, kRecvAux);
    }

    __device__ f16x2_t recv_scale(uint32_t scale_word) const
    {
        return decode_scale((scale_word >> (pair_in_slot * 8)) & 0xFFu);
    }

    // Dequant-accumulates every peer's reduce-scatter packet and this rank's own share, in rank
    // order.
    __device__ void reduce_scattered(uint32_t sub,
                                     int32x4_t const (&own)[kRankAtoms],
                                     int32x4_t (&acc)[kRankAtoms]) const
    {
        uint32_t word[kWorld][kRankAtoms];
        uint32_t scale_word[kWorld][kRankAtoms];
#pragma unroll
        for(int src = 0; src < kWorld; src++)
        {
            if(src == kRank)
                continue;
#pragma unroll
            for(int k = 0; k < kRankAtoms; k++)
                recv(0, src, sub, k, word[src][k], scale_word[src][k]);
        }
        // Keeps every packet load in flight together: left alone, the scheduler interleaves each
        // scale extraction with its load and waits for each source in turn.
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for(int src = 0; src < kWorld; src++)
        {
#pragma unroll
            for(int k = 0; k < kRankAtoms; k++)
            {
                if(src == kRank)
                    acc[k] = src == 0 ? own[k] : add_atom(own[k], acc[k]);
                else if(src == 0)
                    acc[k] = dequant_atom(word[src][k], recv_scale(scale_word[src][k]));
                else
                    dequant_acc(word[src][k], recv_scale(scale_word[src][k]), acc[k]);
            }
        }
    }

    // Decodes every peer's all-gather packet and stores the tile; this rank's chunk is own, or
    // already stored when store_own is false.
    __device__ void finish_all_gather(uint32_t tile,
                                      uint32_t sub,
                                      int32x4_t const (&own)[kRankAtoms],
                                      bool store_own) const
    {
        uint32_t word[kWorld][kRankAtoms];
        uint32_t scale_word[kWorld][kRankAtoms];
#pragma unroll
        for(int src = 0; src < kWorld; src++)
        {
            if(src == kRank)
                continue;
#pragma unroll
            for(int k = 0; k < kRankAtoms; k++)
                recv(1, src, sub, k, word[src][k], scale_word[src][k]);
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for(int src = 0; src < kWorld; src++)
        {
#pragma unroll
            for(int k = 0; k < kRankAtoms; k++)
            {
                int const atom = src * kRankAtoms + k;
                if(src == kRank)
                {
                    if(store_own)
                        store_atom(tile, atom, own[k]);
                }
                else
                    store_atom(tile,
                               atom,
                               dequant_atom(word[src][k], recv_scale(scale_word[src][k])));
            }
        }
    }

    __device__ void run(KernelArgs const& a, int32_t* lds)
    {
        set_fp16_ovfl(true);
        pack             = lds;
        tid              = threadIdx.x;
        int const flag_j = tid / kFlagLanes;
        quad_id          = tid / kQuadLanes;
        lane_in_quad     = tid % kQuadLanes;
        scale_slot       = tid / 8;
        pair_in_slot     = (tid / 2) % 4;
        scale_leader     = (tid % 8) == 0;
        fan_peer         = select_push_peer(a, quad_id % kPush);
        flag_peer        = select_push_peer(a, flag_j < kPush ? flag_j : 0);
        self_inbox       = a.inbox[kRank];
        inbox_rsrc       = BufferResource(self_inbox, 0xFFFFFFFFu).descriptor;
        in_rsrc          = BufferResource(const_cast<void*>(a.inp), a.nbytes).descriptor;
        out_rsrc         = BufferResource(a.out, a.nbytes).descriptor;

        uint32_t const bid      = blockIdx.x;
        uint32_t const n_blocks = gridDim.x;
        slot_base[0]            = bid * kWorld * kWireTileI32;
        slot_base[1]            = (a.grid + bid) * kWorld * kWireTileI32;
        uint32_t const n_tiles  = (a.num_tiles - bid + n_blocks - 1) / n_blocks;
        uint32_t color          = a.colors[bid];

        if constexpr(kSuperTile == 1)
        {
            for(uint32_t i = 0; i < n_tiles; i++)
            {
                uint32_t const tile = bid + i * n_blocks;
                QR_MESH_MARK(a, i, 0);
                int32x4_t x[kAtoms];
#pragma unroll
                for(int atom = 0; atom < kAtoms; atom++)
                    x[atom] = load_atom(tile, atom);
                pack_reduce_scatter(x);
                QR_MESH_MARK(a, i, 1);
                block_barrier<kBlock>();
                fanout<0>(0);
                QR_MESH_MARK(a, i, 2);
                publish(0, color);
                QR_MESH_MARK(a, i, 3);

                wait_release(0, color);
                QR_MESH_MARK(a, i, 4);
                int32x4_t own[kRankAtoms], acc[kRankAtoms];
#pragma unroll
                for(int k = 0; k < kRankAtoms; k++)
                    own[k] = x[kRank * kRankAtoms + k];
                reduce_scattered(0, own, acc);

                int32x4_t own_ag[kRankAtoms];
                pack_all_gather(acc, own_ag);
                QR_MESH_MARK(a, i, 5);
                block_barrier<kBlock>();
                fanout<1>(0);
                publish(1, color);
                QR_MESH_MARK(a, i, 6);

                wait_release(1, color);
                QR_MESH_MARK(a, i, 7);
                finish_all_gather(tile, 0, own_ag, true);
                QR_MESH_MARK(a, i, 8);

                color = color + 1 == 0 ? 1 : color + 1; // 0 is the unset sentinel
            }
        }
        else
        {
            for(uint32_t i = 0; i < n_tiles; i += kSuperTile)
            {
                uint32_t const n_this = n_tiles - i < kSuperTile ? n_tiles - i : kSuperTile;
                for(uint32_t s = 0; s < n_this; s++)
                {
                    uint32_t const tile = bid + (i + s) * n_blocks;
                    int32x4_t x[kAtoms];
#pragma unroll
                    for(int atom = 0; atom < kAtoms; atom++)
                        x[atom] = load_atom(tile, atom);
                    pack_reduce_scatter(x);
                    block_barrier<kBlock>();
                    fanout<0>(s);
                    // The next sub-tile's packing must not overwrite rows still being read.
                    if(s + 1 < n_this)
                        block_barrier<kBlock>();
                }
                publish(0, color);
                wait_release(0, color);

                for(uint32_t s = 0; s < n_this; s++)
                {
                    // Nothing is carried from the first loop: this rank's share is reloaded,
                    // and its reduced chunk is stored now.
                    uint32_t const tile = bid + (i + s) * n_blocks;
                    int32x4_t own[kRankAtoms], acc[kRankAtoms], own_ag[kRankAtoms];
#pragma unroll
                    for(int k = 0; k < kRankAtoms; k++)
                        own[k] = load_atom(tile, kRank * kRankAtoms + k);
                    reduce_scattered(s, own, acc);
                    pack_all_gather(acc, own_ag);
#pragma unroll
                    for(int k = 0; k < kRankAtoms; k++)
                        store_atom(tile, kRank * kRankAtoms + k, own_ag[k]);
                    block_barrier<kBlock>();
                    fanout<1>(s);
                    if(s + 1 < n_this)
                        block_barrier<kBlock>();
                }
                publish(1, color);
                wait_release(1, color);

                for(uint32_t s = 0; s < n_this; s++)
                {
                    uint32_t const tile = bid + (i + s) * n_blocks;
                    int32x4_t none[kRankAtoms];
                    finish_all_gather(tile, s, none, false);
                }
                color = color + 1 == 0 ? 1 : color + 1;
            }
        }
        if(tid == 0)
            a.colors[bid] = color;
    }
};

// Workgroups per CU the configurations need: TP4 runs four 256-thread workgroups per CU.
template <int kWorld, int kBlock>
constexpr int min_waves_per_eu()
{
    if constexpr(kBlock >= 512)
        return 2;
    return (kWorld == 2 && kBlock == 256) ? 3 : 4;
}

template <int kWorld, int kRank, int kBlock, int kSuperTile, int kRow>
__global__ __launch_bounds__(kBlock, (min_waves_per_eu<kWorld, kBlock>())) void
qr_mesh_int4_kernel(KernelArgs args)
{
    using M = Mesh<kWorld, kRank, kBlock, kSuperTile, kRow>;
    __shared__ __attribute__((aligned(16))) int32_t lds[M::kPackRows * M::kRankTileI32];
    M mesh;
    mesh.run(args, lds);
}

// One hop instead of two: every rank sends its whole quantized unit to every peer, and every rank
// decodes all of them, its own included, and sums them in rank order with the same fused
// multiply-add, so all ranks store the same bits. Each value is quantized once. TP2 moves the
// same bytes as the two-shot; from TP4 each rank sends (N-1)/2 times as much.
// Slots alternate with the colour's parity: a rank writes colour c only after receiving every
// peer's colour c-1, which a peer sends after reading colour c-2 from the same slot.
// kGroup 32 halves the scale plane (4.25 instead of 4.5 bits a value), within the accuracy the
// single quantization leaves.
template <int kWorld, int kRank, int kBlock, int kRow, int kGroup>
struct MeshOneShot
{
    static_assert(kWorld == 2 || kWorld == 4, "one-shot runs where its wire bytes stay small");
    static_assert(kRow % kBlock == 0, "a unit is a whole fraction of a tile row");

    using Tile                        = Int4Tile<kBlock, kGroup>;
    static constexpr int kTps         = Tile::kThreadsPerScaleI32;
    // The unit goes out in two halves, so the first stores leave while the rest is quantized.
    static constexpr int kHalf        = kAtoms / 2;
    static constexpr int kPush        = kWorld - 1;
    static constexpr int kRankTileI32 = Tile::kRankTileI32;
    static constexpr int kSectors     = Tile::kSectors;
    static constexpr int kScaleOffI32 = Tile::kScaleOffI32;
    static constexpr int kReleaseI32  = kAtoms * kRankTileI32;
    static constexpr int kWireTileI32 = kReleaseI32 + kSectorI32;
    static constexpr int kQuads       = kBlock / kQuadLanes;
    // Fanout: each of kQuadsPerPeer quads per destination walks that destination's (atom,
    // sector) pairs, so a quad's destination is fixed.
    static constexpr int kQuadsPerPeer   = kQuads / kPush;
    static constexpr int kFanPairs       = kHalf * kSectors;
    static constexpr int kFanRounds      = (kFanPairs + kQuadsPerPeer - 1) / kQuadsPerPeer;
    static constexpr uint32_t kSubs      = kRow / kBlock;
    static constexpr uint32_t kTileBytes = kRow * kAtoms * sizeof(int32x4_t);
    static constexpr uint32_t kAtomBytes = kRow * sizeof(int32x4_t);
    static_assert(kPush * kFlagLanes <= kWavefront, "the colour stores must fit in wave 0");

    static constexpr int push_peer(int j) { return j < kRank ? j : j + 1; }

    int tid;
    int quad_id;
    int lane_in_quad;
    int scale_slot;
    int pair_in_slot;
    bool scale_leader;
    int fan_slot; // this quad's first (atom, sector) pair
    bool fan_active;
    uint8_t* fan_peer;
    uint8_t* flag_peer;
    uint8_t* self_inbox;
    int32x4_t inbox_rsrc;
    int32x4_t in_rsrc;
    int32x4_t out_rsrc;
    uint32_t grid;
    uint32_t bid;
    int32_t* pack;

    __device__ static uint8_t* select_push_peer(KernelArgs const& a, int j)
    {
        uint8_t* base = a.inbox[push_peer(0)];
#pragma unroll
        for(int i = 1; i < kPush; i++)
            base = j == i ? a.inbox[push_peer(i)] : base;
        return base;
    }

    // Colours alternate in parity, 0 (the unset sentinel) skipped by stepping to 2.
    static __device__ uint32_t next_color(uint32_t c) { return c + 1 == 0 ? 2 : c + 1; }

    __device__ uint32_t slot(uint32_t color, int src) const
    {
        return (((color & 1) * grid + bid) * kWorld + src) * kWireTileI32;
    }

    __device__ uint32_t atom_offset(uint32_t unit, int atom) const
    {
        uint32_t const tile = unit / kSubs;
        uint32_t const col  = (unit % kSubs) * kBlock + tid;
        return tile * kTileBytes + atom * kAtomBytes + col * 16;
    }

    __device__ int32x4_t load_atom(uint32_t unit, int atom) const
    {
        return atom_bf16_to_f16(buffer_load_dwordx4(in_rsrc, atom_offset(unit, atom), 0, 0));
    }

    __device__ void store_atom(uint32_t unit, int atom, int32x4_t const& v) const
    {
        buffer_store_dwordx4(atom_f16_to_bf16(v), out_rsrc, atom_offset(unit, atom), 0, 0);
    }

    __device__ void run(KernelArgs const& a, int32_t* lds)
    {
        set_fp16_ovfl(true);
        pack             = lds;
        tid              = threadIdx.x;
        int const flag_j = tid / kFlagLanes;
        quad_id          = tid / kQuadLanes;
        lane_in_quad     = tid % kQuadLanes;
        scale_slot       = tid / kTps;
        pair_in_slot     = (tid / (kTps / 4)) % 4;
        scale_leader     = (tid % kTps) == 0;
        fan_active       = quad_id < kQuadsPerPeer * kPush;
        fan_slot         = quad_id / kPush;
        fan_peer         = select_push_peer(a, fan_active ? quad_id % kPush : 0);
        flag_peer        = select_push_peer(a, flag_j < kPush ? flag_j : 0);
        self_inbox       = a.inbox[kRank];
        inbox_rsrc       = BufferResource(self_inbox, 0xFFFFFFFFu).descriptor;
        in_rsrc          = BufferResource(const_cast<void*>(a.inp), a.nbytes).descriptor;
        out_rsrc         = BufferResource(a.out, a.nbytes).descriptor;
        grid             = a.grid;
        bid              = blockIdx.x;

        uint32_t const n_blocks = gridDim.x;
        uint32_t const n_units  = (a.num_tiles - bid + n_blocks - 1) / n_blocks;
        uint32_t color          = a.colors[bid];

        for(uint32_t i = 0; i < n_units; i++)
        {
            uint32_t const unit = bid + i * n_blocks;
            QR_MESH_MARK(a, i, 0);
            uint32_t own_word[kAtoms], own_e[kAtoms];
            int32x4_t x[kAtoms];
#pragma unroll
            for(int atom = 0; atom < kAtoms; atom++)
                x[atom] = load_atom(unit, atom);
            uint32_t const dst = slot(color, kRank);
#pragma unroll
            for(int h = 0; h < 2; h++)
            {
#pragma unroll
                for(int atom = h * kHalf; atom < (h + 1) * kHalf; atom++)
                {
                    own_word[atom] = quant_atom<kGroup>(x[atom], own_e[atom]);
                    pack[atom * kRankTileI32 + tid] = own_word[atom];
                    uint32_t const sw = kGroup == 32 ? gather_scale_word32(own_e[atom])
                                                     : gather_scale_word(own_e[atom]);
                    if(scale_leader)
                        pack[atom * kRankTileI32 + kScaleOffI32 + scale_slot] = sw;
                }
                if(h == 0)
                    QR_MESH_MARK(a, i, 1);
                block_barrier<kBlock>();
#pragma unroll
                for(int r = 0; r < kFanRounds; r++)
                {
                    int const p = r * kQuadsPerPeer + fan_slot;
                    if(fan_active && (kFanPairs % kQuadsPerPeer == 0 || p < kFanPairs))
                    {
                        int const atom   = h * kHalf + p / kSectors;
                        int const sector = p % kSectors;
                        int const vec    = sector * kSectorI32 + lane_in_quad * 4;
                        int32x4_t const v =
                            *reinterpret_cast<int32x4_t const*>(pack + atom * kRankTileI32 + vec);
                        uint32_t const off = (dst + atom * kRankTileI32 + vec) * 4;
                        __builtin_nontemporal_store(v,
                                                    reinterpret_cast<int32x4_t*>(fan_peer + off));
                    }
                }
            }

            QR_MESH_MARK(a, i, 2);
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            block_barrier<kBlock>();
            QR_MESH_MARK(a, i, 3);
            if(tid < kPush * kFlagLanes)
            {
                uint32_t const off = (dst + kReleaseI32 + (tid % kFlagLanes) * 2) * 4;
                uint64_t const v   = (static_cast<uint64_t>(color) << 32) | color;
                __builtin_nontemporal_store(v, reinterpret_cast<uint64_t*>(flag_peer + off));
            }
            if(tid < kPush)
            {
                int const src      = tid + (tid >= kRank ? 1 : 0);
                uint32_t const off = (slot(color, src) + kReleaseI32) * 4;
                uint32_t* flag     = reinterpret_cast<uint32_t*>(self_inbox + off);
                while(__hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) !=
                      color) {}
            }
            block_barrier<kBlock>();
            QR_MESH_MARK(a, i, 4);

            uint32_t word[kWorld][kAtoms], scale_word[kWorld][kAtoms];
#pragma unroll
            for(int src = 0; src < kWorld; src++)
            {
                if(src == kRank)
                    continue;
                uint32_t const base = slot(color, src);
#pragma unroll
                for(int atom = 0; atom < kAtoms; atom++)
                {
                    uint32_t const at = (base + atom * kRankTileI32) * 4;
                    word[src][atom]   = buffer_load_dword(inbox_rsrc, tid * 4, at, kRecvAux);
                    scale_word[src][atom] = buffer_load_dword(
                        inbox_rsrc, (kScaleOffI32 + scale_slot) * 4, at, kRecvAux);
                }
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for(int atom = 0; atom < kAtoms; atom++)
            {
                int32x4_t acc;
#pragma unroll
                for(int src = 0; src < kWorld; src++)
                {
                    uint32_t const w = src == kRank ? own_word[atom] : word[src][atom];
                    uint32_t const e = src == kRank
                                           ? own_e[atom]
                                           : (scale_word[src][atom] >> (pair_in_slot * 8)) & 0xFFu;
                    if(src == 0)
                        acc = dequant_atom(w, decode_scale(e));
                    else
                        dequant_acc(w, decode_scale(e), acc);
                }
                store_atom(unit, atom, acc);
            }
            QR_MESH_MARK(a, i, 8);
            color = next_color(color);
        }
        if(tid == 0)
            a.colors[bid] = color;
    }
};

// Small payloads run few units, so registers matter more than residency.
template <int kWorld, int kRank, int kBlock, int kRow, int kGroup>
__global__ __launch_bounds__(kBlock, 2) void qr_mesh_oneshot_kernel(KernelArgs args)
{
    using M = MeshOneShot<kWorld, kRank, kBlock, kRow, kGroup>;
    __shared__ __attribute__((aligned(16))) int32_t lds[kAtoms * M::kRankTileI32];
    M mesh;
    mesh.run(args, lds);
}

// Host side.

// The (block, super_tile, proto, row, worlds) configurations with compiled kernels, for every
// rank of the world sizes in the mask (1 TP2, 2 TP4, 4 TP8). proto 0 is the two-shot, 2 the
// one-shot (TP2/TP4) and 3 the one-shot with group-32 scales, which takes super_tile 1. A build
// can define QR_MESH_KERNELS before including this header to compile others.
#ifndef QR_MESH_KERNELS
#define QR_MESH_KERNELS(X)                                                                     \
    X(64, 1, 0, 64, 6) X(128, 1, 0, 256, 6) X(128, 2, 0, 256, 4) X(256, 1, 0, 256, 6)            \
        X(256, 2, 0, 256, 4) X(256, 4, 0, 256, 6) X(256, 8, 0, 256, 4) X(256, 1, 3, 256, 1)
#endif

constexpr int world_bit(int world_size) { return world_size == 2 ? 1 : world_size == 4 ? 2 : 4; }

struct Config
{
    int block;
    int super_tile;
    int grid;
    int64_t region_offset; // in each rank's IPC buffer, from the start of the mesh area
    int64_t region_bytes;
    uint32_t* colors;
    uint32_t min_bytes; // smallest payload of this rung; UINT32_MAX for a fallback
    int fallback;       // super-tile rungs: the block's single-tile config, else -1
    int proto;          // 0 two-shot, 2/3 one-shot (group 16/32)
    int row;            // tile row in threads: the ownership the bits follow
};

// A ladder rung: payloads of at least min_bytes run (block, super_tile) on at most grid_cap
// workgroups. A super-tile rung falls back to its block's single-tile config when no block
// owns more than one tile.
struct Rung
{
    uint32_t min_bytes;
    int block;
    int super_tile;
    int grid_cap;
    int proto;
    int row;
};

// gfx950 / xGMI ladders, from sweeps against the FlyDSL mesh ladder (MESH_ST_LADDER):
//  TP2: the group-32 one-shot at every size.
//  TP4: block 64 below 2 MiB; half-row workgroups on 256-thread rows up to 8 MiB; block 256,
//       with four tiles a publish from 64 MiB.
//  TP8: block 64 below 2 MiB; half-row workgroups, two tiles a publish, up to 16 MiB; block 256
//       with two, four, then (from 256 MiB) eight tiles a publish.
inline std::vector<Rung> default_ladder(int world_size)
{
    constexpr uint32_t MiB = 1u << 20;
    switch(world_size)
    {
    case 2: return {{0, 256, 1, 256, 3, 256}};
    case 4:
        return {{0, 64, 1, 1024, 0, 64},
                {2 * MiB, 128, 1, 2048, 0, 256},
                {8 * MiB, 256, 1, 512, 0, 256},
                {64 * MiB, 256, 4, 256, 0, 256}};
    default:
        return {{0, 64, 1, 1024, 0, 64},
                {2 * MiB, 128, 2, 768, 0, 256},
                {16 * MiB, 256, 2, 384, 0, 256},
                {64 * MiB, 256, 4, 384, 0, 256},
                {256 * MiB, 256, 8, 768, 0, 256}};
    }
}

// AITER_QR_MESH_LADDER_TP<n>, else AITER_QR_MESH_LADDER, overrides the ladder:
// "min_kib:block:super_tile:grid_cap[:proto[:row]],..." in ascending min_kib, the first at 0;
// row defaults to block. Every rank must set the same value.
inline std::vector<Rung> ladder(int world_size)
{
    std::string const key = "AITER_QR_MESH_LADDER_TP" + std::to_string(world_size);
    char const* env       = std::getenv(key.c_str());
    if(env == nullptr)
        env = std::getenv("AITER_QR_MESH_LADDER");
    if(env == nullptr || env[0] == '\0')
        return default_ladder(world_size);
    std::vector<Rung> rungs;
    std::string const spec(env);
    size_t pos = 0;
    while(pos < spec.size())
    {
        size_t end = spec.find(',', pos);
        if(end == std::string::npos)
            end = spec.size();
        unsigned kib = 0;
        int block = 0, st = 0, cap = 0, proto = 0, row = 0;
        int const n = std::sscanf(spec.substr(pos, end - pos).c_str(),
                                  "%u:%d:%d:%d:%d:%d",
                                  &kib,
                                  &block,
                                  &st,
                                  &cap,
                                  &proto,
                                  &row);
        if(n < 4)
            return {};
        if(proto != 0 && (st != 1 || (proto != 2 && proto != 3)))
            return {};
        rungs.push_back({kib * 1024u, block, st, cap, proto, n >= 6 ? row : block});
        pos = end + 1;
    }
    if(rungs.empty() || rungs[0].min_bytes != 0)
        return {};
    for(size_t i = 1; i < rungs.size(); i++)
        if(rungs[i].min_bytes <= rungs[i - 1].min_bytes)
            return {};
    return rungs;
}

inline bool compiled(int world_size, int block, int super_tile, int proto, int row)
{
#define QR_MESH_COMPILED(B, ST, P, R, M)                                                         \
    if(((M) & world_bit(world_size)) != 0 && block == B && super_tile == ST && proto == P &&   \
       row == R)                                                                               \
        return true;
    QR_MESH_KERNELS(QR_MESH_COMPILED)
#undef QR_MESH_COMPILED
    return false;
}

// Units a payload takes under a configuration: kRow-wide tiles, row / block units each.
inline uint32_t units(Config const& c, uint32_t nbytes)
{
    uint32_t const tile_bytes = c.row * kAtoms * 16;
    return (nbytes + tile_bytes - 1) / tile_bytes * (c.row / c.block);
}

inline int select_config(std::vector<Config> const& cfgs, uint32_t nbytes)
{
    int pick = 0;
    for(int i = 0; i < static_cast<int>(cfgs.size()); i++)
        if(cfgs[i].min_bytes != UINT32_MAX && cfgs[i].min_bytes <= nbytes)
            pick = i;
    Config const& c = cfgs[pick];
    if(c.super_tile > 1 && c.fallback >= 0 && units(c, nbytes) <= static_cast<uint32_t>(c.grid))
        return c.fallback;
    return pick;
}

template <int kWorld, int kRank, int kBlock, int kSuperTile, int kProto, int kRow>
void launch_one(KernelArgs const& a, uint32_t grid_x, hipStream_t stream)
{
    if constexpr(kProto >= 2)
    {
        if constexpr(kWorld <= 4)
            hipLaunchKernelGGL(
                (qr_mesh_oneshot_kernel<kWorld, kRank, kBlock, kRow, kProto == 3 ? 32 : 16>),
                               dim3(grid_x),
                               dim3(kBlock),
                               0,
                               stream,
                               a);
    }
    else
        hipLaunchKernelGGL((qr_mesh_int4_kernel<kWorld, kRank, kBlock, kSuperTile, kRow>),
                           dim3(grid_x),
                           dim3(kBlock),
                           0,
                           stream,
                           a);
}

template <int kWorld, int kRank, int kBlock, int kSuperTile, int kProto, int kRow>
int resident_one()
{
    int n = 0;
    hipError_t err = hipErrorInvalidValue;
    if constexpr(kProto >= 2)
    {
        if constexpr(kWorld <= 4)
            err = hipOccupancyMaxActiveBlocksPerMultiprocessor(
                &n,
                qr_mesh_oneshot_kernel<kWorld, kRank, kBlock, kRow, kProto == 3 ? 32 : 16>,
                kBlock,
                0);
    }
    else
        err = hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &n, qr_mesh_int4_kernel<kWorld, kRank, kBlock, kSuperTile, kRow>, kBlock, 0);
    return err == hipSuccess ? n : 0;
}

template <int kWorld, int kBlock, int kSuperTile, int kProto, int kRow, int kRank = 0>
void launch_rank(int rank, KernelArgs const& a, uint32_t grid_x, hipStream_t stream)
{
    if constexpr(kRank < kWorld)
    {
        if(rank == kRank)
            launch_one<kWorld, kRank, kBlock, kSuperTile, kProto, kRow>(a, grid_x, stream);
        else
            launch_rank<kWorld, kBlock, kSuperTile, kProto, kRow, kRank + 1>(
                rank, a, grid_x, stream);
    }
}

// The fewest resident workgroups per CU over every rank's binary: all ranks must launch the
// same grid, and each binary has its own register count.
template <int kWorld, int kBlock, int kSuperTile, int kProto, int kRow, int kRank = 0>
int resident_min()
{
    if constexpr(kRank == kWorld)
        return 1 << 30;
    else
    {
        int const n    = resident_one<kWorld, kRank, kBlock, kSuperTile, kProto, kRow>();
        int const rest = resident_min<kWorld, kBlock, kSuperTile, kProto, kRow, kRank + 1>();
        return n < rest ? n : rest;
    }
}

template <int kWorld>
void launch_world(int rank, Config const& c, KernelArgs const& a, uint32_t grid_x, hipStream_t s)
{
#define QR_MESH_LAUNCH(B, ST, P, R, M)                                                 \
    if constexpr(((M) & world_bit(kWorld)) != 0)                                       \
    {                                                                                  \
        if(c.block == B && c.super_tile == ST && c.proto == P && c.row == R)           \
        {                                                                              \
            launch_rank<kWorld, B, ST, P, R>(rank, a, grid_x, s);                      \
            return;                                                                    \
        }                                                                              \
    }
    QR_MESH_KERNELS(QR_MESH_LAUNCH)
#undef QR_MESH_LAUNCH
}

template <int kWorld>
int resident_world(int block, int super_tile, int proto, int row)
{
#define QR_MESH_RESIDENT(B, ST, P, R, M)                                       \
    if constexpr(((M) & world_bit(kWorld)) != 0)                               \
    {                                                                          \
        if(block == B && super_tile == ST && proto == P && row == R)           \
            return resident_min<kWorld, B, ST, P, R>();                        \
    }
    QR_MESH_KERNELS(QR_MESH_RESIDENT)
#undef QR_MESH_RESIDENT
    return 0;
}

inline int resident_blocks_per_cu(int world_size, int block, int super_tile, int proto, int row)
{
    if(proto >= 2 && world_size == 8)
        return 0;
    switch(world_size)
    {
    case 2: return resident_world<2>(block, super_tile, proto, row);
    case 4: return resident_world<4>(block, super_tile, proto, row);
    default: return resident_world<8>(block, super_tile, proto, row);
    }
}

inline void launch(int world_size,
                   int rank,
                   Config const& c,
                   KernelArgs const& a,
                   uint32_t grid_x,
                   hipStream_t stream)
{
    switch(world_size)
    {
    case 2: launch_world<2>(rank, c, a, grid_x, stream); break;
    case 4: launch_world<4>(rank, c, a, grid_x, stream); break;
    default: launch_world<8>(rank, c, a, grid_x, stream); break;
    }
}

// The configurations of a ladder: one per rung, then a single-tile fallback for every block a
// super-tile rung uses, at the smallest cap among that block's rungs. Grids are capped by
// the resident workgroups of every rank's binary. Empty when a rung has no compiled kernel.
inline std::vector<Config> build_configs(int world_size, int num_cus)
{
    std::vector<Rung> const rungs = ladder(world_size);
    std::vector<Config> cfgs;
    auto add = [&](int block, int super_tile, int cap, uint32_t min_bytes, int proto, int row) {
        if(!compiled(world_size, block, super_tile, proto, row))
            return -1;
        int const resident = resident_blocks_per_cu(world_size, block, super_tile, proto, row);
        int const grid     = std::min(cap, resident * num_cus);
        if(grid < 1)
            return -1;
        cfgs.push_back({block, super_tile, grid, 0, 0, nullptr, min_bytes, -1, proto, row});
        return static_cast<int>(cfgs.size()) - 1;
    };
    for(Rung const& r : rungs)
        if(add(r.block, r.super_tile, r.grid_cap, r.min_bytes, r.proto, r.row) < 0)
            return {};
    for(size_t i = 0; i < rungs.size(); i++)
    {
        if(rungs[i].super_tile == 1)
            continue;
        int cap = rungs[i].grid_cap;
        for(Rung const& r : rungs)
            if(r.block == rungs[i].block && r.row == rungs[i].row)
                cap = std::min(cap, r.grid_cap);
        int fb = -1;
        for(size_t k = 0; k < cfgs.size(); k++)
            if(cfgs[k].min_bytes == UINT32_MAX && cfgs[k].block == rungs[i].block &&
               cfgs[k].row == rungs[i].row)
                fb = static_cast<int>(k);
        if(fb < 0)
            fb = add(rungs[i].block, 1, cap, UINT32_MAX, 0, rungs[i].row);
        if(fb < 0)
            return {};
        cfgs[i].fallback = fb;
    }
    int64_t offset = 0;
    for(Config& c : cfgs)
    {
        c.region_offset = offset;
        c.region_bytes  = inbox_bytes(world_size, c.block, c.super_tile, c.grid, c.proto);
        offset += (c.region_bytes + 255) / 256 * 256;
    }
    return cfgs;
}

// The mesh serves INT4 bf16 all-reduce on gfx950 unless AITER_QR_MESH=0. The ladder above is
// tuned there; AITER_QR_MESH=1 also enables it on gfx942.
inline bool enabled_for(hipDeviceProp_t const& prop, int world_size)
{
    char const* env = std::getenv("AITER_QR_MESH");
    if(env != nullptr && env[0] == '0')
        return false;
    bool const forced = env != nullptr && env[0] == '1';
    std::string const arch(prop.gcnArchName);
    bool const arch_ok =
        arch.rfind("gfx950", 0) == 0 || (forced && arch.rfind("gfx942", 0) == 0);
    return arch_ok && (world_size == 2 || world_size == 4 || world_size == 8);
}

} // namespace qr_mesh
} // namespace aiter
