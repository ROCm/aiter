#pragma once

// Fused inverse-RoPE + per-32 UE8M0 MXFP8 output epilogue helpers for the vLLM direct-paged FP8 sparse prefill
// kernels (gfx950). Contract: vLLM's rocm_inverse_rope_mxfp8_rows / AITER Triton _mxfp8 epilogue.
//
//   x      = bf16-rounded attention output (the unfused flow quantizes the bf16 tensor)
//   rotate : trailing 64 columns, GPT-J pairs (2k, 2k + 1), inverse rotation by cs[pos] = [cos(32) | sin(32)]
//            out_even = even * cos + odd * sin,   out_odd = odd * cos - even * sin
//   scale  : per 32 contiguous columns, byte = clamp(ceil(log2(max(amax, FLT_MIN) / 448)) + 127, 0, 254)
//   code   : e4m3 RNE of x / 2^(byte - 127)
//
// The code is only meaningful for the gfx950 device pass.

namespace opus_mla_mxfp8_epilogue {

constexpr float FLT_MIN_NORMAL = 1.17549435e-38f;

// RNE to bf16 and back.
__device__ inline float bf16_round(float x) { return static_cast<float>(static_cast<__bf16>(x)); }

// Biased E8M0 byte of a group whose max |x| is `amax`: clamp(ceil(log2(max(amax, FLT_MIN) / 448)) + 127, 0, 254)
// (0xFF is the E8M0 NaN). A small amax / 448 is subnormal and may be flushed, so the exponent is read from
// amax * 2^64 / 448 and 64 is taken back off.
__device__ inline int e8m0_exponent(float amax) {
    amax = fmaxf(amax, FLT_MIN_NORMAL);
    const bool small = amax < 1.0e-30f;
    const float ratio = small ? (amax * 1.8446744073709552e19f) * (1.0f / 448.0f) : amax * (1.0f / 448.0f);
    const unsigned bits = __builtin_bit_cast(unsigned, ratio);
    const int e = static_cast<int>((bits + 0x7fffffu) >> 23) - (small ? 64 : 0);
    return e < 0 ? 0 : (e < 254 ? e : 254);
}

// Four consecutive columns -> four e4m3 bytes, packed little-endian: RNE of x / 2^(exponent - 127), saturating.
// Byte 0 means 2^-127, which no normal float holds (and a flush-to-zero build would turn into 0), so those groups are
// scaled up by 2^127 and converted with a unit scale instead -- the same x * 2^(127 - byte) the Triton epilogue uses.
__device__ inline unsigned pack_fp8x4(float a, float b, float c, float d, int exponent) {
#if defined(__gfx950__)
    using s16x2 = short __attribute__((ext_vector_type(2)));
    const bool tiny = exponent < 1;
    const float pre = tiny ? 1.7014118346046923e38f : 1.0f; // 2^127
    const float dq = tiny ? 1.0f : __builtin_bit_cast(float, static_cast<unsigned>(exponent) << 23);
    const s16x2 lo = __builtin_amdgcn_cvt_scalef32_pk_fp8_f32(s16x2{0, 0}, a * pre, b * pre, dq, false);
    const s16x2 hi = __builtin_amdgcn_cvt_scalef32_pk_fp8_f32(s16x2{0, 0}, c * pre, d * pre, dq, false);
    return static_cast<unsigned>(static_cast<unsigned short>(lo[0])) |
           (static_cast<unsigned>(static_cast<unsigned short>(hi[0])) << 16);
#else
    (void)a; (void)b; (void)c; (void)d; (void)exponent;
    return 0u;
#endif
}

// Inverse GPT-J rotation of one (even, odd) pair.
__device__ inline void inverse_rope_pair(float& even, float& odd, float cos_k, float sin_k) {
    const float e = even * cos_k + odd * sin_k;
    const float o = odd * cos_k - even * sin_k;
    even = e;
    odd = o;
}

// cos_sin_cache row of this token, or nullptr when the output is only quantized.
__device__ inline const float* rope_row(const opus_mla_prefill_mxfp8_args& mx, int token) {
    if (mx.cs_ptr == nullptr) return nullptr;
    const long long pos = mx.pos_is_i64 ? reinterpret_cast<const long long*>(mx.pos_ptr)[token]
                                        : static_cast<long long>(reinterpret_cast<const int*>(mx.pos_ptr)[token]);
    return mx.cs_ptr + pos * mx.stride_cs_pos;
}

} // namespace opus_mla_mxfp8_epilogue
