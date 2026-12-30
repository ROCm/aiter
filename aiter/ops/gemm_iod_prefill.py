# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Opt-in pooled phase-0 IOD-local + 4-wave GL2 prefetch and AOT routing for gfx1250 prefill GEMMs."""

from __future__ import annotations

import atexit
import ctypes
import hashlib
import json
import logging
import os
import pathlib
import subprocess
import threading
import weakref
from collections.abc import Callable
from typing import NamedTuple

import torch

from aiter.jit.core import get_asm_dir, get_user_jit_dir
from aiter.ops.shuffle import shuffle_mxfp8fp4_scale
from aiter.utility import dtypes

logger = logging.getLogger("aiter")

_MAX_SLABS_PER_DEV = 8  # 8 * 1.0 GiB = 8.0 GiB
_SLAB_CHUNK_BYTES = 1024 * 1024 * 1024  # 1.0 GiB (fits inside 4 GiB VA window cleanly)
_SA_SCRATCH_BYTES = 16 * 1024 * 1024  # Covers up to M=32768, K=8192
_SCRATCH_SLOTS_PER_DEV = 8  # Pre-allocated static pool without wraparound
_MAX_SUPPORTED_M = (
    32768  # Safe 32-bit byte offset bound (32768 * 32768 * 2 == 2 GiB < 2^32)
)

_KNL_4X4 = "_ZN5aiter57f8gemm_bf16_mxfp8fp8_BpreShuffle_256x256_4x4_ps_iod_n32k4E"
_CO_4X4 = "f8gemm_bf16_mxfp8fp8_BpreShuffle_256x256_4x4_ps_iod_n32k4.co"

# Dual-verified (Cold-L2 + CUDAGraph Warm-L2) ASM IOD+L2PF winners on gfx1250:
_SUPPORTED_NK_MIN_M: dict[tuple[int, int], int] = {
    (32768, 1280): 3072,  # wq_b DEP4: wins Cold & GraphWarm across M=3072..32768
    (5120, 8192): 14336,  # wo_b DEP4: wins Cold & GraphWarm on long Eager M>=14336
}


def enabled() -> bool:
    return (
        os.getenv("AITER_DSV41_PROFILE") == "dep4"
        and os.getenv("AITER_PREFILL_IOD", "0") == "1"
    )


def select_cluster_y(m: int, n: int, k: int) -> int | None:
    """Return 4 when ASM IOD+L2PF strictly beats tuned FlyDSL at (m, n, k), else None."""
    if m > _MAX_SUPPORTED_M:
        return None
    min_m = _SUPPORTED_NK_MIN_M.get((n, k))
    if min_m is None or m < min_m:
        return None
    return 4


def allocated_bytes(index: int | None = None) -> int:
    """Return physical bytes already allocated for slabs and static scratch pools."""
    with _LOCK:
        slabs = (
            _SLABS.get(index, [])
            if index is not None
            else [s for sl in _SLABS.values() for s in sl]
        )
        pools = (
            [_DEV_SCRATCH_POOL[index]]
            if index is not None and index in _DEV_SCRATCH_POOL
            else list(_DEV_SCRATCH_POOL.values())
        )
        scratch_b = sum(len(p) * _SA_SCRATCH_BYTES for p in pools)
        return sum(s.raw_bytes for s in slabs) + scratch_b


def reserve_bytes(tp_size: int = 1, num_layers: int = 40) -> int:
    """Upper-bound contiguous slab + scratch budget per rank for KV cache reservation."""
    if not enabled() or int(tp_size) > 1:
        return 0
    layers = max(1, int(num_layers))
    needed = layers * (96 << 20)
    n_slabs = min(
        _MAX_SLABS_PER_DEV,
        max(1, (needed + _SLAB_CHUNK_BYTES - 1) // _SLAB_CHUNK_BYTES),
    )
    scratch_budget = _SCRATCH_SLOTS_PER_DEV * _SA_SCRATCH_BYTES
    return n_slabs * (_SLAB_CHUNK_BYTES + (132 << 20)) + scratch_budget


_C_SRC = r"""
#include <hip/hip_runtime.h>
#include <hip/hip_ext.h>
#include <stdint.h>
#include <stdio.h>
#include <algorithm>
#include <vector>

static constexpr size_t kIodPage = 2ULL << 20;
static constexpr size_t kMaxPayloadBytes = (4ULL << 30) - 66 * kIodPage;
static constexpr unsigned kIodVotes = 3;
static inline unsigned iod_phase(unsigned pg) { return ((pg >> 2) ^ (pg >> 5)) & 1; }

struct __attribute__((packed)) Mxfp8KernelArgs {
    void *ptr_D;
    void *ptr_A;
    void *ptr_B;
    void *ptr_ScaleA;
    void *ptr_ScaleB;
    unsigned int stride_C;
    unsigned int stride_A;
    unsigned int stride_B;
    unsigned int ScaleA_K;
    unsigned int ScaleB_K;
    unsigned int M;
    unsigned int N;
    unsigned int K;
    unsigned int batch_size;
    unsigned int splitk;
};
static_assert(sizeof(Mxfp8KernelArgs) == 80, "Mxfp8KernelArgs must be 80B");

__global__ void drain_l2_ro(const uint32_t *buf, uint32_t *sink) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t v = buf[i];
    if (v == 0xffffffffu) sink[0] = v;
}

__global__ void iod_page_phase_kern(const uint32_t *arena, unsigned vote, unsigned long long *t_out) {
    unsigned src;
    asm volatile("s_sendmsg_rtn_b32 %0, 0x87\n\ts_wait_kmcnt 0" : "=s"(src) :: "memory");
    src = (src >> 18) & 1;
    const uint32_t *page = arena + (size_t)blockIdx.x * (kIodPage / 4);
    unsigned long long t0 = 0, t1 = 0;
    uint32_t sink = 0;
    for (unsigned i = 0; i < 256; ++i) {
        unsigned q = (i >> 1) & 63, f = (i ^ (i >> 7)) & 1;
        unsigned line = (q * 37 + (2 * vote + (i >> 7)) * 53) & 127;
        unsigned h = src ^ f ^ (((q >> 2) ^ (q >> 5)) & 1);
        const volatile uint32_t *p = page + ((q * 2 + h) * 16384 + line * 128) / 4 + threadIdx.x;
        auto b = wall_clock64();
        asm volatile("" ::: "memory");
        sink ^= *p;
        asm volatile("s_wait_loadcnt 0" ::: "memory");
        auto d = wall_clock64() - b;
        if (f) t1 += d; else t0 += d;
    }
    if (threadIdx.x == 0) {
        t_out[2 * blockIdx.x] = t0;
        t_out[2 * blockIdx.x + 1] = t1 + (sink == 0x9e3779b9u);
    }
}

__global__ __launch_bounds__(128)
void iod_cluster_map_probe(uint32_t *out, int gx, int cx, int cy, int map_mode) {
    if (threadIdx.x == 0) {
        unsigned loc;
        asm volatile("s_sendmsg_rtn_b32 %0, 0x87\n\ts_wait_kmcnt 0" : "=s"(loc) :: "memory");
        unsigned cx_id = blockIdx.x / (unsigned)cx;
        unsigned cy_id = blockIdx.y / (unsigned)cy;
        unsigned mem_x = blockIdx.x % (unsigned)cx;
        unsigned mem_y = blockIdx.y % (unsigned)cy;
        unsigned c = cy_id * (unsigned)gx + cx_id;
        unsigned idx = (c * (unsigned)(cx * cy) + mem_y * (unsigned)cx + mem_x) * 2;
        unsigned vxcc = (loc >> 16) & 0xf;
        unsigned se = loc & 0xf;
        unsigned u = (map_mode == 1)
            ? (((vxcc & 3) << 2) | ((se & 1) << 1) | ((vxcc >> 2) & 1))
            : ((c & ~7u) | ((vxcc & 3) << 1) | ((vxcc >> 2) & 1));
        if (idx + 1 < 512) {
            out[idx] = u;
            out[idx + 1] = loc | (1u << 31);
        }
    }
}

__global__ __launch_bounds__(256)
void pack_sa_n32k4_kern(const uint32_t *__restrict__ src, uint32_t *__restrict__ dst,
                        int M, int K_u32) {
    __shared__ uint32_t smem[32][33];
    int k_base = blockIdx.x << 5;
    int m_grp = blockIdx.y;
    int m_base = m_grp << 5;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int k_ld = k_base + tx;
    #pragma unroll
    for (int i = 0; i < 32; i += 8) {
        int r = ty + i;
        int m = m_base + r;
        smem[tx][r] = (k_ld < K_u32 && m < M) ? src[(size_t)m * K_u32 + k_ld] : 0x7f7f7f7fu;
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 32; i += 8) {
        int k_off = ty + i;
        int k_col = k_base + k_off;
        if (k_col < K_u32) {
            dst[((size_t)m_grp * K_u32 + k_col) * 32 + tx] = smem[k_off][tx];
        }
    }
}

static unsigned get_full_cu_mask_bits() {
    static unsigned full_bits = 0;
    if (full_bits == 0) {
        hipStream_t tmp = nullptr;
        uint32_t m[16] = {0};
        if (hipStreamCreateWithFlags(&tmp, hipStreamNonBlocking) == hipSuccess) {
            if (hipExtStreamGetCUMask(tmp, 16, m) == hipSuccess) {
                for (int i = 0; i < 16; ++i) full_bits += (unsigned)__builtin_popcount(m[i]);
            } else {
                (void)hipGetLastError();
            }
            (void)hipStreamDestroy(tmp);
        }
    }
    return full_bits;
}

extern "C" int iod_prefill_stream_unmasked(void *stream_ptr) {
    if (!stream_ptr) return 1;
    uint32_t mask[16] = {0};
    if (hipExtStreamGetCUMask((hipStream_t)stream_ptr, 16, mask) != hipSuccess) {
        (void)hipGetLastError();
        return 1;
    }
    unsigned bits = 0;
    for (int i = 0; i < 16; ++i) bits += (unsigned)__builtin_popcount(mask[i]);
    unsigned full = get_full_cu_mask_bits();
    return (bits == 0 || full == 0 || bits >= full) ? 1 : 0;
}

extern "C" int iod_prefill_verify_map(int dev_idx, int cx, int cy, int map_mode) {
    int prev_dev = 0;
    (void)hipGetDevice(&prev_dev);
    struct DevRestore { int d; ~DevRestore() { (void)hipSetDevice(d); } } guard{prev_dev};
    if (hipSetDevice(dev_idx) != hipSuccess) return -1;
    const int cluster_size = cx * cy;
    const int clusters = 256 / cluster_size;
    const int gx = clusters;
    const int gdx = gx * cx;
    const int gdy = cy;

    uint32_t *d_out = nullptr;
    if (hipMalloc(&d_out, 512 * sizeof(uint32_t)) != hipSuccess) return -3;
    (void)hipMemset(d_out, 0, 512 * sizeof(uint32_t));
    (void)hipFuncSetAttribute(
        (const void *)iod_cluster_map_probe,
        hipFuncAttributeMaxDynamicSharedMemorySize,
        327680
    );

    hipLaunchAttribute attr{};
    attr.id = hipLaunchAttributeClusterDimension;
    attr.val.clusterDim = {(unsigned)cx, (unsigned)cy, 1u};
    hipLaunchConfig_t cfg{};
    cfg.gridDim = dim3((unsigned)gdx, (unsigned)gdy, 1u);
    cfg.blockDim = dim3(128u, 1u, 1u);
    cfg.dynamicSmemBytes = 327680;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;

    if (hipLaunchKernelEx(&cfg, iod_cluster_map_probe, d_out, gx, cx, cy, map_mode) != hipSuccess ||
        hipDeviceSynchronize() != hipSuccess) {
        (void)hipFree(d_out);
        return -4;
    }
    std::vector<uint32_t> h(512);
    (void)hipMemcpy(h.data(), d_out, 512 * sizeof(uint32_t), hipMemcpyDeviceToHost);
    (void)hipFree(d_out);

    std::vector<int> seen(clusters, 0);
    for (int c = 0; c < clusters; ++c) {
        uint32_t u0 = 0, loc0 = 0;
        for (int m = 0; m < cluster_size; ++m) {
            uint32_t u = h[(c * cluster_size + m) * 2];
            uint32_t loc = h[(c * cluster_size + m) * 2 + 1];
            if (!(loc >> 31)) return -6;
            loc &= 0x7fffffffu;
            if (m == 0) { u0 = u; loc0 = loc; }
            else if (u != u0 || loc != loc0) return -7;
        }
        unsigned vxcc = (loc0 >> 16) & 0xf;
        unsigned se = loc0 & 0xf;
        if (vxcc >= 8 || se >= 2 || u0 >= (uint32_t)clusters) return -8;
        if ((u0 & 1u) != ((vxcc >> 2) & 1u)) return -9;
        if (++seen[u0] != 1) return -10;
    }
    return 0;
}

extern "C" int iod_prefill_alloc_slab(int dev_idx, size_t payload_bytes, void **out_raw, void **out_arena, size_t *out_raw_bytes) {
    int prev_dev = 0;
    (void)hipGetDevice(&prev_dev);
    struct DevRestore { int d; ~DevRestore() { (void)hipSetDevice(d); } } guard{prev_dev};
    if (hipSetDevice(dev_idx) != hipSuccess) return -11;
    if (payload_bytes == 0 || payload_bytes > kMaxPayloadBytes) return -12;

    const size_t pages = (payload_bytes + kIodPage - 1) / kIodPage + 65;
    const size_t raw_bytes = pages * kIodPage;
    std::vector<void *> held;
    void *raw = nullptr;
    uint8_t *base = nullptr;
    for (int t = 0; t < 6; ++t) {
        void *cand = nullptr;
        if (hipExtMallocWithFlags(&cand, raw_bytes, hipDeviceMallocContiguous) != hipSuccess || !cand) {
            (void)hipGetLastError();
            for (void *p : held) (void)hipFree(p);
            return -1;
        }
        uint8_t *b = (uint8_t *)(((uintptr_t)cand + kIodPage - 1) & ~(uintptr_t)(kIodPage - 1));
        if ((((uintptr_t)b) >> 32) == ((((uintptr_t)b) + 64 * kIodPage + payload_bytes - 1) >> 32)) {
            raw = cand;
            base = b;
            break;
        }
        held.push_back(cand);
    }
    for (void *p : held) (void)hipFree(p);
    if (!raw) return -2;

    const size_t drain_bytes = 384ULL << 20;
    uint32_t *db = nullptr, *ds = nullptr;
    if (hipMalloc(&db, drain_bytes) == hipSuccess && hipMalloc(&ds, 64) == hipSuccess) {
        (void)hipMemset(db, 0, drain_bytes);
        drain_l2_ro<<<(drain_bytes / 4) / 256, 256>>>(db, ds);
        (void)hipDeviceSynchronize();
    }
    if (db) (void)hipFree(db);
    if (ds) (void)hipFree(ds);

    const size_t cnt = 64, n = 2 * cnt;
    unsigned long long *dt = nullptr;
    if (hipMalloc(&dt, kIodVotes * n * sizeof(unsigned long long)) != hipSuccess) {
        (void)hipFree(raw);
        return -4;
    }
    for (unsigned v = 0; v < kIodVotes; ++v)
        iod_page_phase_kern<<<cnt, 32>>>((const uint32_t *)base, v, dt + v * n);
    std::vector<unsigned long long> tv(kIodVotes * n);
    if (hipMemcpy(tv.data(), dt, tv.size() * 8, hipMemcpyDeviceToHost) != hipSuccess) {
        (void)hipFree(dt);
        (void)hipFree(raw);
        return -4;
    }
    (void)hipFree(dt);

    std::vector<uint8_t> ph(cnt);
    for (size_t pg = 0; pg < cnt; ++pg) {
        unsigned ones = 0;
        for (unsigned v = 0; v < kIodVotes; ++v)
            ones += tv[v * n + 2 * pg + 1] < tv[v * n + 2 * pg];
        ph[pg] = 2 * ones > kIodVotes;
    }
    unsigned shift = 0, best = 65, second = 65;
    for (unsigned p = 0; p < 64; ++p) {
        unsigned e = 0;
        for (unsigned i = 0; i < 64; ++i) e += ph[i] != iod_phase(p + i);
        if (e < best) { second = best; best = e; shift = p; }
        else second = std::min(second, e);
    }
    if (best > 4 || best == second) {
        (void)hipFree(raw);
        return -5;
    }
    *out_raw = raw;
    *out_arena = base + ((64 - shift) & 63) * kIodPage;
    *out_raw_bytes = raw_bytes;
    return 0;
}

extern "C" void iod_prefill_free_raw(void *raw) {
    if (raw) (void)hipFree(raw);
}

extern "C" int iod_prefill_load_func(int dev_idx, const char *co_path, const char *knl_name, void **out_mod, void **out_fn) {
    int prev_dev = 0;
    (void)hipGetDevice(&prev_dev);
    struct DevRestore { int d; ~DevRestore() { (void)hipSetDevice(d); } } guard{prev_dev};
    if (hipSetDevice(dev_idx) != hipSuccess) return -1;
    hipModule_t mod = nullptr;
    hipFunction_t fn = nullptr;
    if (hipModuleLoad(&mod, co_path) != hipSuccess) return -2;
    if (hipModuleGetFunction(&fn, mod, knl_name) != hipSuccess) {
        (void)hipModuleUnload(mod);
        return -3;
    }
    *out_mod = (void *)mod;
    *out_fn = (void *)fn;
    return 0;
}

extern "C" int iod_prefill_launch(
    void *fn_ptr,
    void *ptr_D,
    const void *ptr_A,
    const void *ptr_B,
    const void *ptr_raw_sa,
    void *ptr_sa_scratch,
    const void *ptr_sb,
    unsigned int slab_base_lo,
    int M,
    int N,
    int K,
    int cluster_y,
    void *stream_ptr
) {
    hipStream_t stream = (hipStream_t)stream_ptr;
    int M_blk = (M + 31) >> 5;
    int K_u32 = K >> 7;
    dim3 pgrid((unsigned)((K_u32 + 31) >> 5), (unsigned)M_blk, 1u);
    dim3 pblock(32u, 8u, 1u);
    (void)hipGetLastError();
    hipLaunchKernelGGL(pack_sa_n32k4_kern, pgrid, pblock, 0, stream,
                       (const uint32_t *)ptr_raw_sa, (uint32_t *)ptr_sa_scratch, M, K_u32);
    if (hipGetLastError() != hipSuccess) return -2;

    Mxfp8KernelArgs kargs{};
    kargs.ptr_D = ptr_D;
    kargs.ptr_A = const_cast<void *>(ptr_A);
    kargs.ptr_B = const_cast<void *>(ptr_B);
    kargs.ptr_ScaleA = ptr_sa_scratch;
    kargs.ptr_ScaleB = const_cast<void *>(ptr_sb);
    kargs.stride_C = (unsigned int)(N * 2);
    kargs.stride_A = (unsigned int)K;
    kargs.stride_B = (unsigned int)K;
    kargs.ScaleA_K = (unsigned int)(K / 32);
    kargs.ScaleB_K = (unsigned int)(K / 32);
    kargs.M = (unsigned int)M;
    kargs.N = (unsigned int)N;
    kargs.K = (unsigned int)K;
    kargs.batch_size = slab_base_lo;
    kargs.splitk = 1u;

    size_t arg_size = sizeof(Mxfp8KernelArgs);
    void *config[] = {
        HIP_LAUNCH_PARAM_BUFFER_POINTER, &kargs,
        HIP_LAUNCH_PARAM_BUFFER_SIZE, &arg_size,
        HIP_LAUNCH_PARAM_END
    };
    const int cx = 4;
    const int cy = cluster_y;
    const int gdx = (256 / (cx * cy)) * cx;
    const int gdy = cy;

    hipLaunchAttribute attr{};
    attr.id = hipLaunchAttributeClusterDimension;
    attr.val.clusterDim = {(unsigned)cx, (unsigned)cy, 1u};
    HIP_LAUNCH_CONFIG lcfg{};
    lcfg.gridDimX = (unsigned)gdx;
    lcfg.gridDimY = (unsigned)gdy;
    lcfg.gridDimZ = 1u;
    lcfg.blockDimX = 128u;
    lcfg.blockDimY = 1u;
    lcfg.blockDimZ = 1u;
    lcfg.sharedMemBytes = 0;
    lcfg.hStream = stream;
    lcfg.attrs = &attr;
    lcfg.numAttrs = 1;

    hipError_t st = hipDrvLaunchKernelEx(&lcfg, (hipFunction_t)fn_ptr, nullptr, (void **)&config);
    return (st == hipSuccess) ? 0 : -1;
}
"""


class _Slab:
    def __init__(
        self, tensor: torch.Tensor, base_lo: int, capacity: int, raw_bytes: int
    ):
        self.tensor = tensor
        self.base_lo = int(base_lo)
        self.capacity = int(capacity)
        self.raw_bytes = int(raw_bytes)
        self.offset = 0


def _version(t: torch.Tensor) -> int | None:
    # Inference weights and scales are immutable until explicit invalidation.
    return None if t.is_inference() else t._version


class _PackedEntry(NamedTuple):
    source: torch.Tensor
    version: int | None
    scale: torch.Tensor
    scale_version: int | None
    scale_block: str
    b_ptr: int
    sb_ptr: int
    slab_base_lo: int
    charged_bytes: int

    def matches(self, weight, scale, block) -> bool:
        # The lookup key already covers weight address, device and shape.
        return (
            self.scale_block == block
            and self.scale.data_ptr() == scale.data_ptr()
            and self.scale_version == _version(scale)
            and self.version == _version(weight)
            and self.source.dtype == weight.dtype
            and self.scale.dtype == scale.dtype
            and self.scale.device == scale.device
            and self.scale.shape == scale.shape
            and self.scale.stride() == scale.stride()
        )


class _Holder:
    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (int(nbytes),),
            "typestr": "|u1",
            "data": (int(ptr), False),
            "version": 3,
        }


_LOCK = threading.Lock()
_LIB = None
_SEALED = False
_DRAFT_CHECKER: Callable[[], bool] | None = None
_PARTITION_OK: dict[int, bool] = {}
_FUNCS: dict[tuple[int, int], int] = {}
_MODULES: list[int] = []
_SLABS: dict[int, list[_Slab]] = {}
_PACKED: dict[tuple[int, int, int, int], _PackedEntry] = {}
_DEV_SCRATCH_POOL: dict[int, list[torch.Tensor]] = {}
_SCRATCH: dict[tuple[int, int], torch.Tensor] = {}
_HITS: dict[tuple[int, int, int, str], int] = {}
_EAGER_HITS_POST_SEAL: int = 0
_FALLBACKS: dict[str, int] = {}


def set_draft_checker(fn: Callable[[], bool] | None) -> None:
    global _DRAFT_CHECKER
    _DRAFT_CHECKER = fn


def _atomic_write_json(target: pathlib.Path, payload: str) -> None:
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(payload)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def _dump_stats_file(index: int | None = None) -> None:
    stats_path = os.getenv("AITER_PREFILL_IOD_STATS_FILE", "").strip()
    if not stats_path:
        return
    try:
        p = pathlib.Path(stats_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if index is not None:
            payload = json.dumps(stats(index), indent=2)
            if p.suffix == ".json":
                sidecar = p.with_name(f"{p.stem}.dev{index}{p.suffix}")
                _atomic_write_json(sidecar, payload)
            _atomic_write_json(p, payload)
        else:
            with _LOCK:
                devs = sorted(_SLABS.keys())
            for d in devs:
                d_payload = json.dumps(stats(d), indent=2)
                if p.suffix == ".json":
                    sidecar = p.with_name(f"{p.stem}.dev{d}{p.suffix}")
                    _atomic_write_json(sidecar, d_payload)
            _atomic_write_json(p, json.dumps(stats(None), indent=2))
    except Exception:
        logger.debug("[prefill_iod] cannot write stats", exc_info=True)


atexit.register(_dump_stats_file)


def seal_prefill_iod(sealed: bool = True, index: int | None = None) -> None:
    global _SEALED
    with _LOCK:
        _SEALED = bool(sealed)
    if _SEALED:
        _dump_stats_file(index)


def is_sealed() -> bool:
    return _SEALED


def invalidate(ptr: int | None = None) -> None:
    """Drop placed prefill layouts (or all layouts when ptr is None) and unseal."""
    global _SEALED, _EAGER_HITS_POST_SEAL
    try:
        capturing = bool(torch.cuda.is_current_stream_capturing())
    except RuntimeError:
        capturing = False
    if capturing:
        raise RuntimeError(
            "Cannot invalidate prefill IOD placed weights during HIP graph capture"
        )
    with _LOCK:
        has_live = bool(
            _PACKED
            or _SCRATCH
            or any(sl.offset > 0 for sl_list in _SLABS.values() for sl in sl_list)
        )
        if _SEALED and (has_live or ptr is not None):
            raise RuntimeError(
                "Cannot invalidate live prefill IOD placed weights while sealed; "
                "call seal_prefill_iod(False) after quiescing captured graphs"
            )
        if ptr is None:
            _PACKED.clear()
            _SCRATCH.clear()
            for sl_list in _SLABS.values():
                for sl in sl_list:
                    sl.offset = 0
            _SEALED = False
            _EAGER_HITS_POST_SEAL = 0
        else:
            for key in list(_PACKED):
                if key[1] == ptr:
                    _PACKED.pop(key, None)


def _note_fallback(reason: str) -> None:
    _FALLBACKS[reason] = _FALLBACKS.get(reason, 0) + 1


def stats(index: int | None = None) -> dict:
    with _LOCK:
        slabs = (
            _SLABS.get(index, [])
            if index is not None
            else [s for sl in _SLABS.values() for s in sl]
        )
        packed = sum(
            1
            for k, v in _PACKED.items()
            if index is None or v.source.device.index == index
        )
        return {
            "enabled": enabled(),
            "sealed": _SEALED,
            "placed_weights": packed,
            "slab_count": len(slabs),
            "slab_allocated_bytes": sum(s.capacity for s in slabs),
            "slab_raw_bytes": sum(s.raw_bytes for s in slabs),
            "slab_used_bytes": sum(s.offset for s in slabs),
            "scratch_streams": sum(
                1 for d, _ in _SCRATCH if index is None or d == index
            ),
            "hits_total": sum(_HITS.values()),
            "eager_hits_post_seal": _EAGER_HITS_POST_SEAL,
            "hits_by_bucket": {
                f"({n},{k}):M{m}:{tag}": c
                for (m, n, k, tag), c in sorted(_HITS.items())
            },
            "fallbacks_total": sum(_FALLBACKS.values()),
            "fallbacks_by_reason": dict(sorted(_FALLBACKS.items())),
        }


def reset_stats() -> None:
    global _EAGER_HITS_POST_SEAL
    with _LOCK:
        _HITS.clear()
        _FALLBACKS.clear()
        _EAGER_HITS_POST_SEAL = 0


def _load_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    try:
        rocm_path = pathlib.Path(os.environ.get("ROCM_PATH", "/opt/rocm"))
        key = f"{_C_SRC}\n{rocm_path}\n{torch.version.hip}".encode()
        digest = hashlib.sha256(key).hexdigest()[:12]
        jit_dir = pathlib.Path(get_user_jit_dir()) / "gemm_iod_prefill"
        jit_dir.mkdir(parents=True, exist_ok=True)
        so_path = jit_dir / f"gemm_iod_prefill_{digest}.so"
        if not so_path.is_file():
            if _SEALED or torch.cuda.is_current_stream_capturing():
                return None
            pid = os.getpid()
            cu_path = jit_dir / f"gemm_iod_prefill_{digest}.{pid}.cu"
            tmp_obj = jit_dir / f"gemm_iod_prefill_{digest}.{pid}.o"
            tmp_so = jit_dir / f"gemm_iod_prefill_{digest}.{pid}.so"
            try:
                cu_path.write_text(_C_SRC)
                hipcc_cand = rocm_path / "bin" / "hipcc"
                hipcc = str(hipcc_cand) if hipcc_cand.is_file() else "hipcc"
                subprocess.check_call(
                    [
                        hipcc,
                        "--offload-arch=gfx1250",
                        "-O3",
                        "-fPIC",
                        "-c",
                        str(cu_path),
                        "-o",
                        str(tmp_obj),
                    ]
                )
                loaded_hip = None
                try:
                    for line in (
                        pathlib.Path("/proc/self/maps").read_text().splitlines()
                    ):
                        if "libamdhip64.so.7" in line:
                            cand = line.strip().split()[-1]
                            if pathlib.Path(cand).is_file():
                                loaded_hip = cand
                                break
                except OSError:
                    pass
                so_cand = rocm_path / "lib" / "libamdhip64.so.7"
                hip_link = (
                    [loaded_hip]
                    if loaded_hip
                    else (
                        [str(so_cand)]
                        if so_cand.is_file()
                        else [f"-L{rocm_path / 'lib'}", "-lamdhip64"]
                    )
                )
                subprocess.check_call(
                    ["g++", "-shared", str(tmp_obj), *hip_link, "-o", str(tmp_so)]
                )
                os.replace(tmp_so, so_path)
            finally:
                cu_path.unlink(missing_ok=True)
                tmp_obj.unlink(missing_ok=True)
                tmp_so.unlink(missing_ok=True)

        lib = ctypes.CDLL(str(so_path))
        lib.iod_prefill_stream_unmasked.argtypes = [ctypes.c_void_p]
        lib.iod_prefill_stream_unmasked.restype = ctypes.c_int
        lib.iod_prefill_verify_map.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.iod_prefill_verify_map.restype = ctypes.c_int
        lib.iod_prefill_alloc_slab.argtypes = [
            ctypes.c_int,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.iod_prefill_alloc_slab.restype = ctypes.c_int
        lib.iod_prefill_free_raw.argtypes = [ctypes.c_void_p]
        lib.iod_prefill_free_raw.restype = None
        lib.iod_prefill_load_func.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.iod_prefill_load_func.restype = ctypes.c_int
        lib.iod_prefill_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.iod_prefill_launch.restype = ctypes.c_int
        _LIB = lib
        return _LIB
    except Exception as exc:
        logger.warning(
            "[prefill_iod] helper compilation/load skipped: %s", exc, exc_info=True
        )
        return None


def _ensure_device_ready(dev_idx: int) -> bool:
    if dev_idx in _PARTITION_OK:
        return _PARTITION_OK[dev_idx]
    if _SEALED or torch.cuda.is_current_stream_capturing():
        return False
    try:
        from aiter.ops.flydsl.dep4 import partition_supported

        if not partition_supported(dev_idx):
            _PARTITION_OK[dev_idx] = False
            return False
        lib = _load_lib()
        if lib is None:
            _PARTITION_OK[dev_idx] = False
            return False
        if lib.iod_prefill_verify_map(dev_idx, 4, 4, 1) != 0:
            _PARTITION_OK[dev_idx] = False
            return False

        asm_dir = pathlib.Path(get_asm_dir()) / "mxfp8fp4gemm"
        co_path = asm_dir / _CO_4X4
        if not co_path.is_file():
            _PARTITION_OK[dev_idx] = False
            return False
        mod_p = ctypes.c_void_p()
        fn_p = ctypes.c_void_p()
        if (
            lib.iod_prefill_load_func(
                dev_idx,
                str(co_path).encode("utf-8"),
                _KNL_4X4.encode("utf-8"),
                ctypes.byref(mod_p),
                ctypes.byref(fn_p),
            )
            != 0
        ):
            _PARTITION_OK[dev_idx] = False
            return False
        _MODULES.append(int(mod_p.value))
        _FUNCS[(dev_idx, 4)] = int(fn_p.value)

        dev = torch.device("cuda", dev_idx)
        with torch.cuda.device(dev):
            _DEV_SCRATCH_POOL[dev_idx] = [
                torch.empty(_SA_SCRATCH_BYTES, dtype=torch.uint8, device=dev)
                for _ in range(_SCRATCH_SLOTS_PER_DEV)
            ]
            # Prime full CU-mask bit count eagerly under _LOCK before sealing
            probe_s = torch.cuda.Stream(device=dev)
            lib.iod_prefill_stream_unmasked(ctypes.c_void_p(int(probe_s.cuda_stream)))
        _PARTITION_OK[dev_idx] = True
        return True
    except Exception as exc:
        logger.warning(
            "[prefill_iod] device readiness check failed: %s", exc, exc_info=True
        )
        _PARTITION_OK[dev_idx] = False
        return False


def _popcount32(x: torch.Tensor) -> torch.Tensor:
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    return (((x + (x >> 4)) & 0x0F0F0F0F) * 0x01010101) >> 24


def _alloc_from_slabs(dev_idx: int, needed_bytes: int) -> tuple[_Slab, int, int] | None:
    slabs = _SLABS.setdefault(dev_idx, [])
    for sl in slabs:
        aligned = (sl.offset + 65535) & ~65535
        if aligned + needed_bytes <= sl.capacity:
            prev_off = sl.offset
            sl.offset = aligned + needed_bytes
            return sl, aligned, prev_off
    if len(slabs) >= _MAX_SLABS_PER_DEV:
        return None
    lib = _load_lib()
    if lib is None:
        return None
    cap = max(
        _SLAB_CHUNK_BYTES,
        ((needed_bytes + (2 << 20) - 1) // (2 << 20)) * (2 << 20),
    )
    raw_p = ctypes.c_void_p()
    ar_p = ctypes.c_void_p()
    raw_b = ctypes.c_size_t()
    rc = lib.iod_prefill_alloc_slab(
        dev_idx, cap, ctypes.byref(raw_p), ctypes.byref(ar_p), ctypes.byref(raw_b)
    )
    if rc != 0 or not ar_p.value:
        logger.warning("[prefill_iod] alloc_slab failed on dev %d (rc=%d)", dev_idx, rc)
        return None
    try:
        dev = torch.device("cuda", dev_idx)
        with torch.cuda.device(dev):
            t = torch.as_tensor(_Holder(int(ar_p.value), cap), device=dev)
        fin = weakref.finalize(
            t.untyped_storage(), lib.iod_prefill_free_raw, ctypes.c_void_p(raw_p.value)
        )
        fin.atexit = False
        raw_p = ctypes.c_void_p()
    finally:
        if raw_p.value:
            lib.iod_prefill_free_raw(raw_p)
    sl = _Slab(t, int(ar_p.value) & 0xFFFFFFFF, cap, int(raw_b.value))
    sl.offset = needed_bytes
    slabs.append(sl)
    return sl, 0, 0


def _pack_weight_locked(
    WQ: torch.Tensor, w_scale: torch.Tensor, w_scale_block: str
) -> _PackedEntry | None:
    dev_idx = WQ.device.index
    N, K = WQ.shape
    T = K // 128
    N_pad = ((N + 2047) // 2048) * 2048
    K_pad = ((K + 2047) // 2048) * 2048
    b_bytes = N_pad * K
    sb_bytes = N_pad * (K_pad // 32)
    sb_rel = (b_bytes + 32767) & ~32767
    total_needed = sb_rel + sb_bytes

    res = _alloc_from_slabs(dev_idx, total_needed)
    if res is None:
        return None
    sl, sub_off_b, prev_offset = res
    sub_off_sb = sub_off_b + sb_rel

    try:
        torch.cuda.synchronize(WQ.device)
        with torch.cuda.device(WQ.device):
            if N_pad != N:
                b_pad = torch.zeros((N_pad, K), dtype=torch.uint8, device=WQ.device)
                b_pad[:N].copy_(WQ.view(torch.uint8))
            else:
                b_pad = WQ.view(torch.uint8)

            if w_scale_block == "32x32":
                ws_1x32 = w_scale.view(torch.uint8).repeat_interleave(32, dim=0)
                sb_raw = torch.full(
                    (N_pad, K_pad // 32), 0x7F, dtype=torch.uint8, device=WQ.device
                )
                sb_raw[:N, : K // 32].copy_(ws_1x32)
                sb_pad = shuffle_mxfp8fp4_scale(sb_raw.view(dtypes.fp8_e8m0)).view(
                    torch.uint8
                )
            else:
                sb_pad = torch.full(
                    (N_pad, K_pad // 32), 0x7F, dtype=torch.uint8, device=WQ.device
                )
                sb_pad[:N, : K // 32].copy_(w_scale.view(torch.uint8))

            outer = N_pad // 2048
            pairs = N_pad // 512
            bv = (
                b_pad.view(outer, 2, 4, 2, 8, T, 2048)
                .permute(0, 2, 5, 3, 1, 4, 6)
                .contiguous()
                .view(pairs, T, 2, 2, 16384)
            )
            idx_b = (
                sub_off_b
                + torch.arange(pairs * T, device=WQ.device, dtype=torch.int64).view(
                    pairs, T
                )
                * 65536
            )
            par_b = (_popcount32((idx_b & 0x04920000).to(torch.int32)) & 1).to(
                torch.bool
            )
            bv_sw = torch.where(par_b[:, :, None, None, None], bv.flip(dims=[3]), bv)
            sl.tensor[sub_off_b : sub_off_b + b_bytes].copy_(bv_sw.reshape(-1))

            qs_cnt = K_pad // 2048
            sv = (
                sb_pad.view(outer, 2, 4, 8, qs_cnt, 16, 128)
                .permute(0, 2, 4, 1, 5, 3, 6)
                .contiguous()
                .view(pairs, qs_cnt, 2, 16384)
            )
            idx_s = (
                sub_off_sb
                + torch.arange(
                    pairs * qs_cnt, device=WQ.device, dtype=torch.int64
                ).view(pairs, qs_cnt)
                * 32768
            )
            par_s = (_popcount32((idx_s & 0x04920000).to(torch.int32)) & 1).to(
                torch.bool
            )
            sv_sw = torch.where(par_s[:, :, None, None], sv.flip(dims=[2]), sv)
            sl.tensor[sub_off_sb : sub_off_sb + sb_bytes].copy_(sv_sw.reshape(-1))
            torch.cuda.current_stream(WQ.device).synchronize()

        base_ptr = int(sl.tensor.data_ptr())
        return _PackedEntry(
            WQ.detach(),
            _version(WQ),
            w_scale.detach(),
            _version(w_scale),
            w_scale_block,
            base_ptr + sub_off_b,
            base_ptr + sub_off_sb,
            sl.base_lo,
            total_needed,
        )
    except Exception as exc:
        sl.offset = prev_offset
        logger.warning(
            "[prefill_iod] weight pack rolled back for %sx%s: %s",
            N,
            K,
            exc,
            exc_info=True,
        )
        return None


def _bind_stream_scratch(
    dev_idx: int, stream_ptr: int, capturing: bool
) -> tuple[torch.Tensor | None, str]:
    if (
        not capturing
        and _LIB is not None
        and _LIB.iod_prefill_stream_unmasked(ctypes.c_void_p(stream_ptr)) == 0
    ):
        return None, "cu_masked_stream"
    sc_key = (dev_idx, stream_ptr)
    buf = _SCRATCH.get(sc_key)
    if buf is not None:
        return buf, ""
    pool = _DEV_SCRATCH_POOL.get(dev_idx)
    if not pool:
        return None, "missing_scratch_pool"
    slot = sum(1 for d, _ in _SCRATCH if d == dev_idx)
    if slot >= len(pool):
        return None, "scratch_slots_exhausted"
    buf = pool[slot]
    _SCRATCH[sc_key] = buf
    return buf, ""


def try_run_prefill_iod(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Y: torch.Tensor,
    w_scale_block: str,
) -> bool:
    """Opt-in prefill dispatcher (AITER_PREFILL_IOD=1): pooled phase-0 ASM IOD+L2PF."""
    if not enabled():
        return False
    if _DRAFT_CHECKER is not None and _DRAFT_CHECKER():
        return False
    if (
        XQ.dtype != dtypes.fp8
        or WQ.dtype != dtypes.fp8
        or x_scale.dtype != dtypes.fp8_e8m0
        or w_scale.dtype != dtypes.fp8_e8m0
        or Y.dtype != dtypes.bf16
        or any(len(t.shape) != 2 for t in (XQ, WQ, x_scale, w_scale, Y))
        or w_scale_block not in ("32x32", "1x32")
        or not XQ.is_cuda
        or not (XQ.device == WQ.device == x_scale.device == w_scale.device == Y.device)
        or not XQ.is_contiguous()
        or not WQ.is_contiguous()
        or not x_scale.is_contiguous()
        or not w_scale.is_contiguous()
        or not Y.is_contiguous()
    ):
        return False

    M, K = XQ.shape
    N = WQ.shape[0]
    if (
        not 256 <= M <= _MAX_SUPPORTED_M
        or (N, K) not in _SUPPORTED_NK_MIN_M
        or WQ.shape != (N, K)
        or x_scale.shape != (M, K // 32)
        or w_scale.shape != (N // 32 if w_scale_block == "32x32" else N, K // 32)
        or Y.shape != (M, N)
    ):
        return False
    # 1x32 shuffled scale cannot be K-padded in chunked n32k4 order unless K % 2048 == 0
    if w_scale_block == "1x32" and K % 2048 != 0:
        return False

    dev_idx = XQ.device.index
    if dev_idx is None or torch.cuda.current_device() != dev_idx:
        return False

    stream_ptr = int(torch.cuda.current_stream(XQ.device).cuda_stream)
    capturing = torch.cuda.is_current_stream_capturing()
    if (
        not capturing
        and _LIB is not None
        and _LIB.iod_prefill_stream_unmasked(ctypes.c_void_p(stream_ptr)) == 0
    ):
        _note_fallback("cu_masked_stream")
        return False

    sc_key = (dev_idx, stream_ptr)
    cy = select_cluster_y(M, N, K)
    # Smaller eager calls prewarm the same entry used by eligible launches.
    if cy is None and (_SEALED or capturing):
        return False

    M_pad = ((M + 31) // 32) * 32
    if M_pad * (K // 32) > _SA_SCRATCH_BYTES:
        _note_fallback("sa_scratch_overflow")
        return False

    w_key = (dev_idx, int(WQ.data_ptr()), N, K)
    entry = _PACKED.get(w_key)
    if entry is None or not entry.matches(WQ, w_scale, w_scale_block):
        if _SEALED or capturing:
            _note_fallback("sealed_or_capturing_miss")
            return False
        with _LOCK:
            if _SEALED:
                _note_fallback("sealed_or_capturing_miss")
                return False
            if not _ensure_device_ready(dev_idx):
                _note_fallback("device_not_supported")
                return False
            sb_init, reason = _bind_stream_scratch(dev_idx, stream_ptr, False)
            if sb_init is None:
                _note_fallback(reason)
                return False
            entry = _PACKED.get(w_key)
            if entry is None or not entry.matches(WQ, w_scale, w_scale_block):
                entry = _pack_weight_locked(WQ, w_scale, w_scale_block)
                if entry is None:
                    _note_fallback("slab_full_or_probe_failed")
                    return False
                _PACKED[w_key] = entry

    if cy is None:
        return False
    sa_buf = _SCRATCH.get(sc_key)
    if sa_buf is None:
        with _LOCK:
            sa_buf, reason = _bind_stream_scratch(dev_idx, stream_ptr, capturing)
        if sa_buf is None:
            _note_fallback(reason)
            return False

    fn_ptr = _FUNCS.get((dev_idx, cy))
    if fn_ptr is None or _LIB is None:
        _note_fallback("missing_runtime_state")
        return False

    rc = _LIB.iod_prefill_launch(
        ctypes.c_void_p(fn_ptr),
        ctypes.c_void_p(int(Y.data_ptr())),
        ctypes.c_void_p(int(XQ.data_ptr())),
        ctypes.c_void_p(entry.b_ptr),
        ctypes.c_void_p(int(x_scale.data_ptr())),
        ctypes.c_void_p(int(sa_buf.data_ptr())),
        ctypes.c_void_p(entry.sb_ptr),
        ctypes.c_uint32(entry.slab_base_lo),
        ctypes.c_int(M),
        ctypes.c_int(N),
        ctypes.c_int(K),
        ctypes.c_int(cy),
        ctypes.c_void_p(stream_ptr),
    )
    if rc != 0:
        _note_fallback("launch_error")
        return False

    global _EAGER_HITS_POST_SEAL
    tag = f"4x{cy}:cap" if capturing else f"4x{cy}:eager"
    hkey = (M, N, K, tag)
    _HITS[hkey] = _HITS.get(hkey, 0) + 1
    if _SEALED and not capturing:
        _EAGER_HITS_POST_SEAL += 1
        if _EAGER_HITS_POST_SEAL == 1 or (_EAGER_HITS_POST_SEAL & 255) == 0:
            _dump_stats_file(dev_idx)
    return True
