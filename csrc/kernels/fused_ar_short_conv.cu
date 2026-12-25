// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

// The custom all-reduce of bf16 rows in fp32 (the 2-stage kernel of
// all_reduce into fp32), whose stage 2 runs a short convolution's decode step
// on the sums in place of storing them. For each row r and column c, with x
// the fp32 sum of the ranks' inputs in rank order:
//
//   conv     = fma(s0, w[c][0], 0), then fma(s1, w[c][1], .), fma(s2, w[c][2], .),
//              fma(x, w[c][3], .); (conv + x) * scale
//   out      = partial + attention + conv (0 + partial, then + attention, then
//              + conv), or attention + conv without partial
//   state    = (s1, s2, x): the window shifts by one and keeps x
//
// where s0, s1, s2 are conv_state[conv_state_indices[r], 0..2, c], oldest
// first, and 0 for a row without state. That is the decode step of a width-4
// causal short convolution with its input added back, then the residual
// stream's add. Every step is one fp32 operation, none contracted, so the
// result is that of the all-reduce into fp32 followed by the same steps in a
// separate kernel.

#include "fused_ar_short_conv.h"
#include "aiter_hip_common.h"
#include "aiter_stream.h"
#include "custom_all_reduce.cuh"

namespace aiter {

namespace {

constexpr int kStateWidth = 3; // the convolution's width less one

struct ShortConvArgs
{
    const void* weight;   // [dim, 4]
    void* conv_state;     // [slots, 3, dim], unit column stride
    const int64_t* state_indices;
    const uint8_t* has_state;
    const uint8_t* track_mask; // null: no track copies
    const int64_t* track_indices;
    const void* partial; // null: out = attention + conv
    const void* attention;
    void* out;
    int64_t state_stride0; // in elements
    int64_t state_stride1;
    int64_t state_slots; // conv_state.size(0)
    int dim;
    float scale;
};

// fp32 to bf16, round to nearest even; a NaN stays a NaN
DINLINE uint16_t bf16_rtne(float f)
{
    uint32_t u = __float_as_uint(f);
    if((u & 0x7fffffffu) > 0x7f800000u)
        return uint16_t((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

// 4 consecutive elements of an fp32 (float) or bf16 (uint16_t) tensor, as fp32
template <typename T>
DINLINE void load4(const T* p, float (&v)[4]);
template <>
DINLINE void load4<float>(const float* p, float (&v)[4])
{
    float4 x = *reinterpret_cast<const float4*>(p);
    v[0]     = x.x;
    v[1]     = x.y;
    v[2]     = x.z;
    v[3]     = x.w;
}
template <>
DINLINE void load4<uint16_t>(const uint16_t* p, float (&v)[4])
{
    uint2 x = *reinterpret_cast<const uint2*>(p);
    v[0]    = __uint_as_float(x.x << 16);
    v[1]    = __uint_as_float(x.x & 0xffff0000u);
    v[2]    = __uint_as_float(x.y << 16);
    v[3]    = __uint_as_float(x.y & 0xffff0000u);
}

template <typename T>
DINLINE void store4(T* p, const float (&v)[4]);
template <>
DINLINE void store4<float>(float* p, const float (&v)[4])
{
    *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
}
template <>
DINLINE void store4<uint16_t>(uint16_t* p, const float (&v)[4])
{
    uint2 x;
    x.x = uint32_t(bf16_rtne(v[0])) | (uint32_t(bf16_rtne(v[1])) << 16);
    x.y = uint32_t(bf16_rtne(v[2])) | (uint32_t(bf16_rtne(v[3])) << 16);
    *reinterpret_cast<uint2*>(p) = x;
}

// 4 state elements as stored, moved without conversion
template <typename T>
struct Raw4;
template <>
struct Raw4<float>
{
    using type = float4;
};
template <>
struct Raw4<uint16_t>
{
    using type = uint2;
};

DINLINE float raw_elem(const float4& x, int j)
{
    return j == 0 ? x.x : j == 1 ? x.y : j == 2 ? x.z : x.w;
}
DINLINE float raw_elem(const uint2& x, int j)
{
    uint32_t w = j < 2 ? x.x : x.y;
    return __uint_as_float((j & 1) ? (w & 0xffff0000u) : (w << 16));
}

// Stage 2's epilogue of cross_device_reduce_2stage_upcast: the short
// convolution of each pack of 4 sums (4 columns of one row: dim is a multiple
// of 4). WT, ST, OT: the weight's, the state's and attention / partial / out's
// element types, float or uint16_t (bf16).
template <typename WT, typename ST, typename OT, bool has_partial>
struct ShortConvEpilogue
{
    ShortConvArgs a;

    // The all-reduce keeps the build's fp32 denormal mode (this module, like
    // module_custom_all_reduce, builds with -fgpu-flush-denormals-to-zero);
    // the convolution keeps fp32 denormals, as a separate kernel built without
    // that flag would (MODE.FP_DENORM, its fp32 bits, set to 3).
    DINLINE void begin() const { __builtin_amdgcn_s_setreg(1 | (4 << 6) | ((2 - 1) << 11), 3); }

    DINLINE void operator()(int idx, const UpcastSums& sums) const
    {
#pragma clang fp contract(off)
        using R            = typename Raw4<ST>::type;
        const int e        = idx * kUpcastPack;
        const int row      = e / a.dim;
        const int col      = e - row * a.dim;
        const int64_t slot = a.state_indices[row];
        // a row without state, or on a slot outside 1..state_slots - 1 (slot 0
        // is the padding slot), reads zeros and writes no state; the pointer
        // below forms from slot 0 for such a row (never read or written
        // without `has`), so an extreme int64 index never reaches the multiply
        const bool has = a.has_state[row] != 0 && slot > 0 && slot < a.state_slots;
        ST* s = reinterpret_cast<ST*>(a.conv_state) + (has ? slot : 0) * a.state_stride0 + col;
        const R zero   = {};
        const R old0   = has ? *reinterpret_cast<const R*>(s) : zero;
        const R old1   = has ? *reinterpret_cast<const R*>(s + a.state_stride1) : zero;
        const R old2   = has ? *reinterpret_cast<const R*>(s + 2 * a.state_stride1) : zero;
        float w[4][4]; // [column][tap]
#pragma unroll
        for(int j = 0; j < 4; ++j)
            load4<WT>(reinterpret_cast<const WT*>(a.weight) + (int64_t)(col + j) * 4, w[j]);
        const int64_t off = (int64_t)row * a.dim + col;
        float x[4], att[4], par[4], res[4];
#pragma unroll
        for(int j = 0; j < 4; ++j)
            x[j] = sums[j];
        load4<OT>(reinterpret_cast<const OT*>(a.attention) + off, att);
        if constexpr(has_partial)
            load4<OT>(reinterpret_cast<const OT*>(a.partial) + off, par);
#pragma unroll
        for(int j = 0; j < 4; ++j)
        {
            float conv = 0.0f;
            conv       = __builtin_fmaf(raw_elem(old0, j), w[j][0], conv);
            conv       = __builtin_fmaf(raw_elem(old1, j), w[j][1], conv);
            conv       = __builtin_fmaf(raw_elem(old2, j), w[j][2], conv);
            conv       = __builtin_fmaf(x[j], w[j][3], conv);
            conv       = conv + x[j];
            conv       = conv * a.scale;
            if constexpr(has_partial)
            {
                float total = 0.0f;
                total += par[j];
                total += att[j];
                total += conv;
                res[j] = total;
            }
            else
            {
                res[j] = att[j] + conv;
            }
        }
        store4<OT>(reinterpret_cast<OT*>(a.out) + off, res);
        if(has)
        {
            *reinterpret_cast<R*>(s)                    = old1;
            *reinterpret_cast<R*>(s + a.state_stride1) = old2;
            store4<ST>(s + 2 * a.state_stride1, x);
            // no track copy to a slot outside 1..state_slots - 1
            const int64_t track = a.track_mask != nullptr && a.track_mask[row] != 0
                                      ? a.track_indices[row]
                                      : 0;
            if(track > 0 && track < a.state_slots)
            {
                ST* t = reinterpret_cast<ST*>(a.conv_state) + track * a.state_stride0 + col;
                *reinterpret_cast<R*>(t)                    = old1;
                *reinterpret_cast<R*>(t + a.state_stride1) = old2;
                store4<ST>(t + 2 * a.state_stride1, x);
            }
        }
    }
};

template <typename WT, typename ST, typename OT>
void launch_typed(CustomAllreduce* fa,
                  hipStream_t stream,
                  opus::bf16_t* input,
                  int numel,
                  const ShortConvArgs& a)
{
    if(a.partial != nullptr)
        fa->launch_2stage_upcast<opus::bf16_t>(
            stream, input, numel, ShortConvEpilogue<WT, ST, OT, true>{a});
    else
        fa->launch_2stage_upcast<opus::bf16_t>(
            stream, input, numel, ShortConvEpilogue<WT, ST, OT, false>{a});
}

bool is_float(const aiter_tensor_t& t) { return t.dtype() == AITER_DTYPE_fp32; }

bool aligned16(const aiter_tensor_t& t)
{
    return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
}

// the bytes from t's first element to its last (torch strides are not negative)
size_t span_bytes(const aiter_tensor_t& t)
{
    if(t.numel() == 0)
        return 0;
    int64_t last = 0;
    for(int d = 0; d < t.dim(); ++d)
        last += (t.size(d) - 1) * t.stride(d);
    return (last + 1) * t.element_size();
}

// a contiguous [rows] or longer vector of int64, or of uint8 (a bool mask), on
// inp's device: one element per row
void check_per_row(const aiter_tensor_t& t,
                   AiterDtype dtype,
                   int64_t rows,
                   int device_id,
                   const char* what)
{
    if(t.dtype() != dtype || !t.is_contiguous() || (int64_t)t.numel() < rows ||
       t.device_id != device_id)
        throw std::runtime_error(std::string("fused_allreduce_short_conv: ") + what +
                                 " must be a contiguous " +
                                 (dtype == AITER_DTYPE_i64 ? "int64" : "uint8 (or bool)") +
                                 " vector of one element per row on inp's device");
}

} // namespace

void fused_allreduce_short_conv(fptr_t _fa,
                                const aiter_tensor_t& inp,
                                const aiter_tensor_t& out,
                                const aiter_tensor_t& attention,
                                const aiter_tensor_t& weight,
                                const aiter_tensor_t& conv_state,
                                const aiter_tensor_t& conv_state_indices,
                                const aiter_tensor_t& has_state,
                                double scale,
                                std::optional<aiter_tensor_t> partial,
                                std::optional<aiter_tensor_t> track_mask,
                                std::optional<aiter_tensor_t> track_indices,
                                int64_t reg_ptr,
                                int64_t reg_bytes)
{
    // Before the guard: its hipSetDevice aborts on a CPU tensor's device id (-1).
    if(!inp.is_gpu())
        throw std::runtime_error("fused_allreduce_short_conv: inp must be on a GPU");
    HipDeviceGuard device_guard(inp.device_id);
    // _fa is a CustomAllreduce of custom_all_reduce.cuh only on gfx942 and
    // gfx950: on gfx1250 it is custom_all_reduce_gfx1250.cuh's class, a
    // different layout. This op is exported on its own, so check inp's device
    // here, before _fa is read; launch_fused_allreduce_short_conv checks the
    // same list (FUSED_AR_SHORT_CONV_GFX) for its callers.
    const std::string arch = get_gpu_arch();
    if(arch != "gfx942" && arch != "gfx950")
        throw std::runtime_error("fused_allreduce_short_conv runs on gfx942 and gfx950, not " +
                                 arch);
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto fa            = reinterpret_cast<CustomAllreduce*>(_fa);
    const int dev      = inp.device_id;

    if(inp.dtype() != AITER_DTYPE_bf16 || inp.dim() != 2 || !inp.is_contiguous())
        throw std::runtime_error(
            "fused_allreduce_short_conv: inp must be a contiguous bf16 [rows, dim]");
    const int64_t rows  = inp.size(0);
    const int64_t dim   = inp.size(1);
    const int64_t numel = rows * dim;
    if(dim % kUpcastPack != 0 || (numel / kUpcastPack) % fa->world_size_ != 0 ||
       numel > std::numeric_limits<int>::max())
        throw std::runtime_error("fused_allreduce_short_conv: dim must be a multiple of 4, "
                                 "and rows * dim / 4 a multiple of the world size");
    fa->check_upcast(numel);

    // attention, partial and out: [rows, dim], one dtype, bf16 or fp32
    const AiterDtype io = attention.dtype();
    auto check_rows     = [&](const aiter_tensor_t& t, const char* what) {
        if(t.dtype() != io || t.dim() != 2 || t.size(0) != rows || t.size(1) != dim ||
           !t.is_contiguous() || !aligned16(t) || t.device_id != dev)
            throw std::runtime_error(std::string("fused_allreduce_short_conv: ") + what +
                                     " must be a contiguous, 16B aligned [rows, dim] of "
                                     "attention's dtype on inp's device");
    };
    if(io != AITER_DTYPE_bf16 && io != AITER_DTYPE_fp32)
        throw std::runtime_error("fused_allreduce_short_conv: attention must be bf16 or fp32");
    check_rows(attention, "attention");
    check_rows(out, "out");
    if(partial)
        check_rows(*partial, "partial");
    if((weight.dtype() != AITER_DTYPE_bf16 && weight.dtype() != AITER_DTYPE_fp32) ||
       weight.dim() != 2 || weight.size(0) != dim || weight.size(1) != 4 ||
       !weight.is_contiguous() || !aligned16(weight) || weight.device_id != dev)
        throw std::runtime_error("fused_allreduce_short_conv: weight must be a contiguous, "
                                 "16B aligned bf16 or fp32 [dim, 4] on inp's device");
    if((conv_state.dtype() != AITER_DTYPE_bf16 && conv_state.dtype() != AITER_DTYPE_fp32) ||
       conv_state.dim() != 3 || conv_state.size(1) != kStateWidth ||
       conv_state.size(2) != dim || conv_state.stride(2) != 1 ||
       conv_state.stride(0) % 4 != 0 || conv_state.stride(1) % 4 != 0 ||
       !aligned16(conv_state) || conv_state.device_id != dev)
        throw std::runtime_error(
            "fused_allreduce_short_conv: conv_state must be a 16B aligned bf16 or fp32 "
            "[slots, 3, dim] with unit column stride and the other strides multiples of 4 "
            "on inp's device");
    check_per_row(conv_state_indices, AITER_DTYPE_i64, rows, dev, "conv_state_indices");
    check_per_row(has_state, AITER_DTYPE_u8, rows, dev, "has_state");
    if(track_mask.has_value() != track_indices.has_value())
        throw std::runtime_error(
            "fused_allreduce_short_conv: track_mask and track_indices come together");
    if(track_mask)
    {
        check_per_row(*track_mask, AITER_DTYPE_u8, rows, dev, "track_mask");
        check_per_row(*track_indices, AITER_DTYPE_i64, rows, dev, "track_indices");
    }
    if(reg_ptr == 0)
    {
        // inp is registered: every rank loads it in place (bytes_overlap)
        const size_t inp_bytes = numel * inp.element_size();
        if(reinterpret_cast<uintptr_t>(inp.data_ptr()) % kUpcastLoadBytes != 0)
            throw std::runtime_error("fused_allreduce_short_conv: a registered inp must be " +
                                     std::to_string(kUpcastLoadBytes) + "B aligned");
        if(bytes_overlap(inp.data_ptr(), inp_bytes, out.data_ptr(), span_bytes(out)) ||
           bytes_overlap(inp.data_ptr(), inp_bytes, conv_state.data_ptr(), span_bytes(conv_state)))
            throw std::runtime_error("fused_allreduce_short_conv: out and conv_state must not "
                                     "overlap a registered inp");
    }
    if(numel == 0)
        return;

    void* actual_inp = inp.data_ptr();
    if(reg_ptr != 0)
    {
        const int64_t data_bytes = numel * (int64_t)inp.element_size();
        if(data_bytes > reg_bytes)
            throw std::runtime_error("registered buffer is too small to contain the input");
        HIP_CALL(hipMemcpyAsync((void*)reg_ptr, actual_inp, data_bytes, hipMemcpyDeviceToDevice,
                                stream));
        actual_inp = (void*)reg_ptr;
    }

    ShortConvArgs a;
    a.weight        = weight.data_ptr();
    a.conv_state    = conv_state.data_ptr();
    a.state_indices = reinterpret_cast<const int64_t*>(conv_state_indices.data_ptr());
    a.has_state     = reinterpret_cast<const uint8_t*>(has_state.data_ptr());
    a.track_mask = track_mask ? reinterpret_cast<const uint8_t*>(track_mask->data_ptr()) : nullptr;
    a.track_indices =
        track_indices ? reinterpret_cast<const int64_t*>(track_indices->data_ptr()) : nullptr;
    a.partial       = partial ? partial->data_ptr() : nullptr;
    a.attention     = attention.data_ptr();
    a.out           = out.data_ptr();
    a.state_stride0 = conv_state.stride(0);
    a.state_stride1 = conv_state.stride(1);
    a.state_slots   = conv_state.size(0);
    a.dim           = static_cast<int>(dim);
    a.scale         = static_cast<float>(scale);

    auto* in = reinterpret_cast<opus::bf16_t*>(actual_inp);
    const int n = static_cast<int>(numel);
#define SHORT_CONV_LAUNCH(WT, ST, OT) launch_typed<WT, ST, OT>(fa, stream, in, n, a)
    switch(is_float(weight) | is_float(conv_state) << 1 | is_float(attention) << 2)
    {
    case 0: SHORT_CONV_LAUNCH(uint16_t, uint16_t, uint16_t); break;
    case 1: SHORT_CONV_LAUNCH(float, uint16_t, uint16_t); break;
    case 2: SHORT_CONV_LAUNCH(uint16_t, float, uint16_t); break;
    case 3: SHORT_CONV_LAUNCH(float, float, uint16_t); break;
    case 4: SHORT_CONV_LAUNCH(uint16_t, uint16_t, float); break;
    case 5: SHORT_CONV_LAUNCH(float, uint16_t, float); break;
    case 6: SHORT_CONV_LAUNCH(uint16_t, float, float); break;
    case 7: SHORT_CONV_LAUNCH(float, float, float); break;
    }
#undef SHORT_CONV_LAUNCH
}

} // namespace aiter
