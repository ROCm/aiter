// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
// gfx1250 tensor data mover helpers (field layout from aiter csrc/include/opus/opus.hpp)
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>
typedef int   v4i  __attribute__((ext_vector_type(4)));
typedef int   v8i  __attribute__((ext_vector_type(8)));
typedef int   v16i __attribute__((ext_vector_type(16)));
typedef float v2f  __attribute__((ext_vector_type(2)));
typedef float v8f  __attribute__((ext_vector_type(8)));
typedef float v16f __attribute__((ext_vector_type(16)));
#define DI __device__ __forceinline__
#define AS3 __attribute__((address_space(3)))
#define RFL(x) __builtin_amdgcn_readfirstlane(x)
DI uint64_t rfl64(uint64_t v) { return ((uint64_t)(uint32_t)RFL((int)(v >> 32)) << 32) | (uint32_t)RFL((int)v); }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wundefined-inline"
__device__ void ll_wait_tensor(short) __asm("llvm.amdgcn.s.wait.tensorcnt");
__device__ void ll_wait_ds(short) __asm("llvm.amdgcn.s.wait.dscnt");
__device__ void ll_wait_store(short) __asm("llvm.amdgcn.s.wait.storecnt");
#pragma clang diagnostic pop
DI void twait(int n) {   // wait until at most n tensor loads of this wave are open
    switch (n) { case 0: ll_wait_tensor(0); break; case 1: ll_wait_tensor(1); break; case 2: ll_wait_tensor(2); break; case 3: ll_wait_tensor(3); break; case 4: ll_wait_tensor(4); break;
                 case 5: ll_wait_tensor(5); break; case 6: ll_wait_tensor(6); break; case 7: ll_wait_tensor(7); break; case 8: ll_wait_tensor(8); break; case 9: ll_wait_tensor(9); break;
                 default: if (n < 0) ll_wait_tensor(0); else ll_wait_tensor(10); }
}
// PAD: 16 bytes after every 2^(3+PI) bytes when PI>0
template <int PI> DI int g1w0() { return PI ? (int)((1u << 20) | ((unsigned)PI << 22) | (3u << 25)) : 0; }
template <int PI, int CP> DI void tdm2d(uint32_t lds, uint64_t ga, uint32_t rowb, uint32_t rows, uint32_t stride) {
    v4i g0 = {1, (int)lds, (int)(uint32_t)ga, (int)(((uint32_t)(ga >> 32) & 0x01FFFFFFu) | (2u << 30))};
    v8i g1 = {g1w0<PI>(), (int)(rowb << 16), (int)((rowb >> 16) | (rows << 16)), (int)((rows >> 16) | (rowb << 16)), (int)rows, (int)stride, 1 << 16, 0};
    v4i z = {0, 0, 0, 0}; v8i z8 = {0, 0, 0, 0, 0, 0, 0, 0};
    __builtin_amdgcn_tensor_load_to_lds(g0, g1, z, z, z8, CP);
}
// gather up to 16 rows, 16-bit row numbers packed in ix (8 dwords); rows >= nrow are zero filled without a fetch
template <int PI, int CP> DI void tdm_gather(uint32_t lds, uint64_t ga, uint32_t rowb, uint32_t rows, uint32_t stride, uint32_t nrow, v8i ix) {
    v4i g0 = {(int)0x80000001u, (int)lds, (int)(uint32_t)ga, (int)(((uint32_t)(ga >> 32) & 0x01FFFFFFu) | (2u << 30))};
    v8i g1 = {g1w0<PI>(), (int)(rowb << 16), (int)((rowb >> 16) | (nrow << 16)), (int)((nrow >> 16) | (rowb << 16)), (int)rows, (int)stride, 1 << 16, 0};
    v4i a = {ix[0], ix[1], ix[2], ix[3]}, b = {ix[4], ix[5], ix[6], ix[7]}; v8i z8 = {0, 0, 0, 0, 0, 0, 0, 0};
    __builtin_amdgcn_tensor_load_to_lds(g0, g1, a, b, z8, CP);
}
