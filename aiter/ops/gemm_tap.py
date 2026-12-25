# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Contiguous phase-zero TAP (Topology-Aware Prefetching) helper for gfx1250 ASM GEMM."""

from __future__ import annotations

import ctypes
import gc
import hashlib
import os
import pathlib
import subprocess
import threading
import weakref

import torch

from aiter.jit.core import get_user_jit_dir

_MAX_PAYLOAD_BYTES = (4 << 30) - 66 * (2 << 20)

_PROBE_SRC = r"""
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <algorithm>
#include <mutex>
#include <vector>

static constexpr size_t kTapPage = 2ULL << 20;
static constexpr size_t kMaxPayloadBytes = (4ULL << 30) - 66 * kTapPage;
static constexpr unsigned kTapVotes = 3;
static inline unsigned tap_phase(unsigned page) { return ((page >> 2) ^ (page >> 5)) & 1; }

__global__ void drain_l2_ro(const uint32_t *buf, uint32_t *sink) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t v = buf[i];
    if (v == 0xffffffffu) sink[0] = v;
}

__global__ void tap_page_phase_kern(const uint32_t *arena, unsigned vote, unsigned long long *t_out) {
    unsigned src;
    asm volatile("s_sendmsg_rtn_b32 %0, 0x87\n\ts_wait_kmcnt 0" : "=s"(src) :: "memory");
    src = (src >> 18) & 1;
    const uint32_t *page = arena + (size_t)blockIdx.x * (kTapPage / 4);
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
void tap_cluster_map_probe(uint32_t *out, int gx, int cx, int cy, int map_mode) {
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

extern "C" int tap_verify_cluster_map(int dev_idx, int gdx, int gdy, int cx, int cy, int map_mode) {
    int prev_dev = 0;
    (void)hipGetDevice(&prev_dev);
    struct DevRestore {
        int d;
        ~DevRestore() { (void)hipSetDevice(d); }
    } restore_guard{prev_dev};
    if (hipSetDevice(dev_idx) != hipSuccess) return -1;
    if (cx <= 0 || cy <= 0 || gdx <= 0 || gdy <= 0) return -2;
    const int cluster_size = cx * cy;
    if (gdx % cx != 0 || gdy % cy != 0) return -2;
    const int gx = gdx / cx;
    const int gy = gdy / cy;
    const int clusters = gx * gy;
    if (clusters * cluster_size != 256 || (gx & (gx - 1)) != 0) return -2;

    uint32_t *d_out = nullptr;
    if (hipMalloc(&d_out, 512 * sizeof(uint32_t)) != hipSuccess) return -3;
    (void)hipMemset(d_out, 0, 512 * sizeof(uint32_t));
    (void)hipFuncSetAttribute(
        (const void *)tap_cluster_map_probe,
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

    hipError_t st = hipLaunchKernelEx(&cfg, tap_cluster_map_probe, d_out, gx, cx, cy, map_mode);
    if (st != hipSuccess || hipDeviceSynchronize() != hipSuccess) {
        (void)hipFree(d_out);
        return -4;
    }
    std::vector<uint32_t> h(512);
    if (hipMemcpy(h.data(), d_out, 512 * sizeof(uint32_t), hipMemcpyDeviceToHost) != hipSuccess) {
        (void)hipFree(d_out);
        return -5;
    }
    (void)hipFree(d_out);

    std::vector<int> seen(clusters, 0);
    for (int c = 0; c < clusters; ++c) {
        uint32_t u0 = 0, loc0 = 0;
        for (int m = 0; m < cluster_size; ++m) {
            uint32_t u = h[(c * cluster_size + m) * 2];
            uint32_t loc = h[(c * cluster_size + m) * 2 + 1];
            if (!(loc >> 31)) return -6;
            loc &= 0x7fffffffu;
            if (m == 0) {
                u0 = u;
                loc0 = loc;
            } else if (u != u0 || loc != loc0) {
                return -7;
            }
        }
        unsigned vxcc = (loc0 >> 16) & 0xf;
        unsigned se = loc0 & 0xf;
        if (vxcc >= 8 || se >= 2 || u0 >= (uint32_t)clusters) return -8;
        if ((u0 & 1u) != ((vxcc >> 2) & 1u)) return -9;
        if (++seen[u0] != 1) return -10;
    }
    return 0;
}

extern "C" int tap_alloc_phase0(int dev_idx, size_t payload_bytes, void **out_raw, void **out_arena,
                                int *out_shift, int *out_err, int *out_cnt) {
    int hip_ver = 0;
    if (hipRuntimeGetVersion(&hip_ver) != hipSuccess || hip_ver < 71726405) {
        fprintf(stderr, "Error: HIP runtime %d < 7.17.26405 maps hipDeviceMallocContiguous uncached\n", hip_ver);
        return -10;
    }
    int prev_dev = 0;
    (void)hipGetDevice(&prev_dev);
    struct DevRestore {
        int d;
        ~DevRestore() { (void)hipSetDevice(d); }
    } restore_guard{prev_dev};
    if (hipSetDevice(dev_idx) != hipSuccess) return -11;
    if (payload_bytes == 0 || payload_bytes > kMaxPayloadBytes) return -12;

    const size_t pages = (payload_bytes + kTapPage - 1) / kTapPage + 65;
    std::vector<void *> held;
    void *raw = nullptr;
    uint8_t *base = nullptr;
    for (int try_idx = 0; try_idx < 64; ++try_idx) {
        void *cand = nullptr;
        if (hipExtMallocWithFlags(&cand, pages * kTapPage, hipDeviceMallocContiguous) != hipSuccess || !cand) {
            for (void *p : held) (void)hipFree(p);
            return -1;
        }
        uint8_t *b = (uint8_t *)(((uintptr_t)cand + kTapPage - 1) & ~(uintptr_t)(kTapPage - 1));
        uintptr_t lo = (uintptr_t)b;
        uintptr_t hi = lo + 64 * kTapPage + payload_bytes - 1;
        if ((lo >> 32) == (hi >> 32)) {
            raw = cand;
            base = b;
            break;
        }
        held.push_back(cand);
    }
    for (void *p : held) (void)hipFree(p);
    if (!raw) return -2;

    static std::mutex g_tap_mu;
    std::lock_guard<std::mutex> probe_lk(g_tap_mu);

    const size_t count = std::min<size_t>(pages - 1, 64);
    const size_t drain_bytes = 384ULL << 20;
    uint32_t *drain_buf = nullptr, *drain_sink = nullptr;
    (void)hipGetLastError();
    if (hipMalloc(&drain_buf, drain_bytes) != hipSuccess || hipMalloc(&drain_sink, 64) != hipSuccess) {
        if (drain_buf) (void)hipFree(drain_buf);
        if (drain_sink) (void)hipFree(drain_sink);
        (void)hipFree(raw);
        return -3;
    }
    (void)hipMemset(drain_buf, 0, drain_bytes);
    drain_l2_ro<<<(drain_bytes / 4) / 256, 256>>>(drain_buf, drain_sink);
    bool drain_ok = (hipGetLastError() == hipSuccess && hipDeviceSynchronize() == hipSuccess);
    (void)hipFree(drain_buf);
    (void)hipFree(drain_sink);
    if (!drain_ok) {
        (void)hipFree(raw);
        return -3;
    }

    const size_t n = 2 * count;
    unsigned long long *d_t = nullptr;
    if (hipMalloc(&d_t, kTapVotes * n * sizeof(unsigned long long)) != hipSuccess) {
        (void)hipFree(raw);
        return -4;
    }
    (void)hipMemset(d_t, 0, kTapVotes * n * sizeof(unsigned long long));
    for (unsigned v = 0; v < kTapVotes; ++v)
        tap_page_phase_kern<<<count, 32>>>((const uint32_t *)base, v, d_t + v * n);
    if (hipGetLastError() != hipSuccess || hipDeviceSynchronize() != hipSuccess) {
        (void)hipFree(d_t);
        (void)hipFree(raw);
        return -4;
    }
    std::vector<unsigned long long> t(kTapVotes * n);
    if (hipMemcpy(t.data(), d_t, t.size() * sizeof(t[0]), hipMemcpyDeviceToHost) != hipSuccess) {
        (void)hipFree(d_t);
        (void)hipFree(raw);
        return -4;
    }
    (void)hipFree(d_t);

    std::vector<uint8_t> phase(count);
    for (size_t pg = 0; pg < count; ++pg) {
        unsigned ones = 0;
        for (unsigned v = 0; v < kTapVotes; ++v)
            ones += t[v * n + 2 * pg + 1] < t[v * n + 2 * pg];
        phase[pg] = 2 * ones > kTapVotes;
    }
    unsigned shift = 0, best = 65, second = 65;
    for (unsigned p = 0; p < 64; ++p) {
        unsigned err = 0;
        for (unsigned i = 0; i < 64; ++i) err += phase[i] != tap_phase(p + i);
        if (err < best) {
            second = best;
            best = err;
            shift = p;
        } else {
            second = std::min(second, err);
        }
    }
    size_t total_err = best;
    for (size_t i = 64; i < count; ++i) total_err += phase[i] != tap_phase(shift + i);
    *out_shift = (int)shift;
    *out_err = (int)total_err;
    *out_cnt = (int)count;
    if (best > 4 || best == second || total_err * 16 > count) {
        (void)hipFree(raw);
        return -5;
    }
    *out_raw = raw;
    *out_arena = base + ((64 - shift) & 63) * kTapPage;
    return 0;
}

extern "C" void tap_free_raw(void *raw) {
    if (raw) (void)hipFree(raw);
}
"""

_INIT_LOCK = threading.RLock()
_LIB = None
_VERIFIED_MAPS: set[tuple[int, int, int, int, int, int]] = set()
_LIVE_TAP_ARENAS: dict[
    int,
    set[tuple[int, str, str | None, int | None, int | None, tuple[int, ...]]],
] = {}
_F4_TUNE_SNAPSHOT_READY = False
_F4_TUNE_SNAPSHOT: str | None = None


def snapshot_f4_tune_env() -> str | None:
    """Snapshot AITER_F4GEMM_TUNE once on the first persistent MXFP4 launch, matching asm_f4gemm.cu."""
    global _F4_TUNE_SNAPSHOT_READY, _F4_TUNE_SNAPSHOT
    if not _F4_TUNE_SNAPSHOT_READY:
        with _INIT_LOCK:
            if not _F4_TUNE_SNAPSHOT_READY:
                _F4_TUNE_SNAPSHOT = os.environ.get("AITER_F4GEMM_TUNE")
                _F4_TUNE_SNAPSHOT_READY = True
    return _F4_TUNE_SNAPSHOT


def _free_tap_arena(lib, raw_ptr: int, arena_ptr: int) -> None:
    _LIVE_TAP_ARENAS.pop(arena_ptr, None)
    lib.tap_free_raw(ctypes.c_void_p(raw_ptr))


def is_tap_packed(
    t: torch.Tensor,
    tap_format: str,
    *,
    role: str | None = None,
    N: int | None = None,
    K: int | None = None,
) -> bool:
    """Check whether tensor t is backed by a live phase-0 TAP arena matching shape and launch metadata."""
    if (
        not isinstance(t, torch.Tensor)
        or t.device.type != "cuda"
        or not t.is_contiguous()
    ):
        return False
    tags = _LIVE_TAP_ARENAS.get(int(t.data_ptr()))
    if not tags:
        return False
    log_bytes = t.numel() * t.element_size()
    shape = tuple(int(d) for d in t.shape)
    for t_bytes, t_fmt, t_role, t_n, t_k, t_shape in tags:
        if t_bytes != log_bytes or t_fmt != tap_format or t_shape != shape:
            continue
        if role is not None and t_role != role:
            continue
        if N is not None and t_n != N:
            continue
        if K is not None and t_k != K:
            continue
        return True
    return False


def _resolve_device_index(device: torch.device | str | int) -> int:
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(
            f"TAP contiguous placement requires a CUDA/HIP device, got {dev}"
        )
    return torch.cuda.current_device() if dev.index is None else int(dev.index)


def _load_probe_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    with _INIT_LOCK:
        if _LIB is not None:
            return _LIB
        rocm_path = pathlib.Path(os.environ.get("ROCM_PATH", "/opt/rocm"))
        key = f"{_PROBE_SRC}\n{rocm_path}\n{torch.version.hip}".encode()
        digest = hashlib.sha256(key).hexdigest()[:12]
        jit_dir = pathlib.Path(get_user_jit_dir()) / "gemm_tap_phase"
        jit_dir.mkdir(parents=True, exist_ok=True)
        so_path = jit_dir / f"gemm_tap_phase_{digest}.so"
        if not so_path.is_file():
            tag = f"{os.getpid()}.{threading.get_ident()}"
            cu_path = jit_dir / f"gemm_tap_phase_{digest}.{tag}.cu"
            tmp_so = jit_dir / f"gemm_tap_phase_{digest}.{tag}.so"
            tmp_obj = jit_dir / f"gemm_tap_phase_{digest}.{tag}.o"
            try:
                cu_path.write_text(_PROBE_SRC)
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
                so_cand = rocm_path / "lib" / "libamdhip64.so.7"
                hip_link = (
                    [str(so_cand)]
                    if so_cand.is_file()
                    else [f"-L{rocm_path / 'lib'}", "-lamdhip64"]
                )
                subprocess.check_call(
                    ["g++", "-shared", str(tmp_obj), *hip_link, "-o", str(tmp_so)]
                )
                tmp_so.replace(so_path)
            finally:
                cu_path.unlink(missing_ok=True)
                tmp_obj.unlink(missing_ok=True)
                tmp_so.unlink(missing_ok=True)
        lib = ctypes.CDLL(str(so_path))
        lib.tap_alloc_phase0.argtypes = [
            ctypes.c_int,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.tap_alloc_phase0.restype = ctypes.c_int
        lib.tap_verify_cluster_map.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.tap_verify_cluster_map.restype = ctypes.c_int
        lib.tap_free_raw.argtypes = [ctypes.c_void_p]
        lib.tap_free_raw.restype = None
        _LIB = lib
        return _LIB


def verify_cluster_bijection(
    device: torch.device | str | int,
    gdx: int,
    gdy: int,
    cluster_x: int,
    cluster_y: int,
    map_mode: int,
) -> None:
    """Verify once per launch geometry that the 0x87 static cluster map is a valid bijection."""
    dev_idx = _resolve_device_index(device)
    key = (dev_idx, gdx, gdy, cluster_x, cluster_y, map_mode)
    if key in _VERIFIED_MAPS:
        return
    lib = _load_probe_lib()
    rc = lib.tap_verify_cluster_map(dev_idx, gdx, gdy, cluster_x, cluster_y, map_mode)
    if rc != 0:
        raise RuntimeError(
            f"TAP static cluster map preflight failed (rc={rc}) for grid=({gdx},{gdy}), "
            f"cluster=({cluster_x},{cluster_y}), map_mode={map_mode}; requires full 8-XCC SPX mode"
        )
    with _INIT_LOCK:
        _VERIFIED_MAPS.add(key)


class _ArenaHolder:
    def __init__(self, arena_ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (int(nbytes),),
            "typestr": "|u1",
            "data": (int(arena_ptr), False),
            "version": 3,
        }


def alloc_phase0_bytes(nbytes: int, device: torch.device | str | int) -> torch.Tensor:
    dev_idx = _resolve_device_index(device)
    target_dev = torch.device("cuda", dev_idx)
    lib = _load_probe_lib()
    torch.cuda.synchronize(target_dev)
    raw = ctypes.c_void_p()
    arena = ctypes.c_void_p()
    shift = ctypes.c_int()
    err = ctypes.c_int()
    cnt = ctypes.c_int()
    with torch.cuda.device(target_dev):
        rc = lib.tap_alloc_phase0(
            ctypes.c_int(dev_idx),
            ctypes.c_size_t(nbytes),
            ctypes.byref(raw),
            ctypes.byref(arena),
            ctypes.byref(shift),
            ctypes.byref(err),
            ctypes.byref(cnt),
        )
        if rc in (-1, -2):
            gc.collect()
            torch.cuda.empty_cache()
            rc = lib.tap_alloc_phase0(
                ctypes.c_int(dev_idx),
                ctypes.c_size_t(nbytes),
                ctypes.byref(raw),
                ctypes.byref(arena),
                ctypes.byref(shift),
                ctypes.byref(err),
                ctypes.byref(cnt),
            )
    if rc != 0 or not arena.value:
        raise RuntimeError(
            f"tap_alloc_phase0 failed (rc={rc}, shift={shift.value}, err={err.value}/{cnt.value})"
        )
    try:
        holder = _ArenaHolder(arena.value, nbytes)
        with torch.cuda.device(target_dev):
            t = torch.as_tensor(holder, device=target_dev)
        if t.data_ptr() != arena.value or t.numel() != nbytes or t.device != target_dev:
            raise RuntimeError(
                "tap_alloc_phase0 wrapped tensor pointer/device mismatch"
            )
        arena_addr = int(arena.value)
        raw_addr = int(raw.value)
        with _INIT_LOCK:
            _LIVE_TAP_ARENAS.setdefault(arena_addr, set())
        fin = weakref.finalize(
            t.untyped_storage(), _free_tap_arena, lib, raw_addr, arena_addr
        )
        fin.atexit = False
        raw = ctypes.c_void_p()
        return t
    finally:
        if raw.value:
            lib.tap_free_raw(raw)


def _unwrap_arg(x):
    if isinstance(x, ContigTAPTensor):
        return x.as_subclass(torch.Tensor)
    if isinstance(x, tuple):
        return tuple(_unwrap_arg(v) for v in x)
    if isinstance(x, list):
        return [_unwrap_arg(v) for v in x]
    return x


class ContigTAPTensor(torch.Tensor):
    """Preserves distinct contiguous phase-0 backing on every run_perftest deepcopy rotation."""

    @staticmethod
    def wrap(
        t: torch.Tensor,
        tap_format: str,
        backing_tensor: torch.Tensor,
        backing_bytes: int,
        *,
        role: str | None = None,
        packed_n: int | None = None,
        packed_k: int | None = None,
    ) -> ContigTAPTensor:
        out = t.as_subclass(ContigTAPTensor)
        out._tap_format = tap_format
        out._tap_backing_tensor = backing_tensor
        out._tap_backing_bytes = backing_bytes
        out._tap_role = role
        out._tap_packed_n = packed_n
        out._tap_packed_k = packed_k
        if out.device.type == "cuda":
            ptr = int(out.data_ptr())
            logical_bytes = out.numel() * out.element_size()
            shape = tuple(int(d) for d in out.shape)
            with _INIT_LOCK:
                _LIVE_TAP_ARENAS.setdefault(ptr, set()).add(
                    (logical_bytes, tap_format, role, packed_n, packed_k, shape)
                )
        return out

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        unwrapped_args = tuple(_unwrap_arg(a) for a in args)
        unwrapped_kwargs = {k: _unwrap_arg(v) for k, v in kwargs.items()}
        return func(*unwrapped_args, **unwrapped_kwargs)

    def __deepcopy__(self, memo):
        if id(self) in memo:
            return memo[id(self)]
        full_bytes = int(
            getattr(self, "_tap_backing_bytes", self.numel() * self.element_size())
        )
        src_backing = getattr(
            self, "_tap_backing_tensor", self.view(torch.uint8).reshape(-1)
        )
        log_bytes = self.numel() * self.element_size()
        tap_fmt = getattr(self, "_tap_format", None)
        tap_role = getattr(self, "_tap_role", None)
        tap_n = getattr(self, "_tap_packed_n", None)
        tap_k = getattr(self, "_tap_packed_k", None)

        # Always allocate a fresh, strictly disjoint phase-0 arena per deepcopy
        # so run_perftest cold-L2 rotation never shares weights across iterations.
        buf = alloc_phase0_bytes(full_bytes, self.device)
        buf.copy_(src_backing)
        torch.cuda.synchronize(self.device)
        out = (
            buf[:log_bytes]
            .view(self.dtype)
            .view(self.shape)
            .as_subclass(ContigTAPTensor)
        )
        out._tap_format = tap_fmt
        out._tap_backing_bytes = full_bytes
        out._tap_backing_tensor = buf
        out._tap_role = tap_role
        out._tap_packed_n = tap_n
        out._tap_packed_k = tap_k
        if tap_fmt is not None and out.device.type == "cuda":
            ptr = int(out.data_ptr())
            shape = tuple(int(d) for d in out.shape)
            with _INIT_LOCK:
                _LIVE_TAP_ARENAS.setdefault(ptr, set()).add(
                    (log_bytes, tap_fmt, tap_role, tap_n, tap_k, shape)
                )
        memo[id(self)] = out
        return out


def _popcount32(x: torch.Tensor) -> torch.Tensor:
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    return (((x + (x >> 4)) & 0x0F0F0F0F) * 0x01010101) >> 24


def pack_mxfp8_tap_into(
    B_shuf: torch.Tensor,
    sB_shuf: torch.Tensor,
    b_arena: torch.Tensor,
    sb_arena: torch.Tensor,
    N: int,
    K: int,
    *,
    tile_n: int = 256,
) -> None:
    """Device-agnostic MXFP8 TAP repacking into zero-phase 16 KiB half-page pairs."""
    if tile_n not in (128, 256) or N <= 0 or N % 16 or K <= 0 or K % 128:
        raise ValueError("invalid MXFP8 TAP tile or dimensions")
    dev = B_shuf.device
    T = K // 128
    outer = (N + 8 * tile_n - 1) // (8 * tile_n)
    N_pad = outer * 8 * tile_n
    if N_pad != N:
        b_pad = torch.zeros((N_pad, K), dtype=torch.uint8, device=dev)
        b_pad[:N].copy_(B_shuf.view(torch.uint8))
        sb_pad = torch.full((N_pad, K // 32), 0x7F, dtype=torch.uint8, device=dev)
        sb_pad[: (N + 31) // 32 * 32].copy_(sB_shuf.view(torch.uint8))
    else:
        b_pad = B_shuf.view(torch.uint8)
        sb_pad = sB_shuf.view(torch.uint8)

    pairs = outer * 4
    halves = tile_n // 128

    bv = (
        b_pad.view(outer, 2, 4, halves, 8, T, 2048)
        .permute(0, 2, 5, 3, 1, 4, 6)
        .contiguous()
        .view(pairs, T, halves, 2, 16384)
    )
    idx_b = torch.arange(pairs * T, device=dev, dtype=torch.int64).view(pairs, T) * (
        halves * 32768
    )
    par_b = (_popcount32((idx_b & 0x04920000).to(torch.int32)) & 1).to(torch.bool)
    bv_swapped = torch.where(par_b[:, :, None, None, None], bv.flip(dims=[3]), bv)
    b_arena.copy_(bv_swapped.reshape(-1))

    groups = tile_n // 32
    steps = 16384 // (groups * 128)
    qs_cnt = (T + steps - 1) // steps
    if T % steps:
        padded = torch.full(
            (outer, 2, 4, groups, qs_cnt * steps, 128),
            0x7F,
            device=dev,
            dtype=torch.uint8,
        )
        padded[..., :T, :].copy_(sb_pad.view(outer, 2, 4, groups, T, 128))
        sb_pad = padded
    sv = (
        sb_pad.view(outer, 2, 4, groups, qs_cnt, steps, 128)
        .permute(0, 2, 4, 1, 5, 3, 6)
        .contiguous()
        .view(pairs, qs_cnt, 2, 16384)
    )
    idx_s = (
        torch.arange(pairs * qs_cnt, device=dev, dtype=torch.int64).view(pairs, qs_cnt)
        * 32768
    )
    par_s = (_popcount32((idx_s & 0x04920000).to(torch.int32)) & 1).to(torch.bool)
    sv_swapped = torch.where(par_s[:, :, None, None], sv.flip(dims=[2]), sv)
    sb_arena.copy_(sv_swapped.reshape(-1))


def prepare_mxfp8_tap(
    B_shuf: torch.Tensor,
    sB_shuf: torch.Tensor,
    M: int,
    N: int,
    K: int,
    *,
    splitk: int = 1,
    cluster_y: int = 4,
    tile_n: int = 256,
):
    """Repack preshuffled MXFP8 B and E8M0 sB into contiguous phase-0 TAP arenas."""
    if tile_n == 128:
        if (
            cluster_y != 4
            or splitk != 1
            or M <= 0
            or N <= 0
            or M % 512 != 0
            or N % 512 != 0
            or K < 1024
            or K > (1 << 24)
            or K % 128 != 0
        ):
            raise ValueError(
                f"MXFP8 128x128 TAP requires cluster_y=4, splitk=1, M%512==0, N%512==0, "
                f"1024<=K<=2^24 and K%128==0 (got {M}x{N}x{K}, splitk={splitk}, cy={cluster_y})"
            )
    elif tile_n == 256:
        tail4x2 = (
            M == 512
            and cluster_y == 2
            and splitk == 1
            and N > 0
            and N % 1024 == 0
            and K >= 1536
            and K % 512 == 0
        )
        if not tail4x2 and (
            M <= 0 or N <= 0 or N % 256 != 0 or K < 2048 or K % 2048 != 0
        ):
            raise ValueError(
                f"MXFP8 TAP requires M>0, N%256==0 and K%2048==0 (got {M}x{N}x{K})"
            )
        if not tail4x2 and (
            splitk < 1 or (splitk & (splitk - 1)) != 0 or (K // splitk) % 2048 != 0
        ):
            raise ValueError(
                f"MXFP8 TAP requires power-of-two splitk with (K//splitk)%2048==0 (got K={K}, splitk={splitk})"
            )
        if cluster_y not in (2, 4):
            raise ValueError(f"MXFP8 TAP supports cluster_y in {{2, 4}}, got {cluster_y}")
    else:
        raise ValueError(f"MXFP8 TAP supports tile_n in {{128, 256}}, got {tile_n}")

    n_group = tile_n * 8
    k_group = 16384 * 32 // tile_n
    N_pad = ((N + n_group - 1) // n_group) * n_group
    b_full = N_pad * K
    sb_full = N_pad * (((K + k_group - 1) // k_group) * (k_group // 32))
    if b_full > _MAX_PAYLOAD_BYTES or sb_full > _MAX_PAYLOAD_BYTES:
        raise ValueError(
            f"MXFP8 TAP requires arena <= {_MAX_PAYLOAD_BYTES} bytes (got B={b_full} for {M}x{N}x{K})"
        )

    dev = B_shuf.device
    gdx = (256 // (4 * cluster_y)) * 4
    gdy = cluster_y
    map_mode = 2 if (tile_n == 128 or cluster_y == 2) else 1
    verify_cluster_bijection(dev, gdx, gdy, 4, cluster_y, map_mode)

    b_arena = alloc_phase0_bytes(b_full, dev)
    sb_arena = alloc_phase0_bytes(sb_full, dev)
    pack_mxfp8_tap_into(B_shuf, sB_shuf, b_arena, sb_arena, N, K, tile_n=tile_n)
    torch.cuda.synchronize(dev)

    tap_format = "mxfp8_128" if tile_n == 128 else "mxfp8"
    B_out = ContigTAPTensor.wrap(
        b_arena[: N * K].view(B_shuf.dtype).view(B_shuf.shape),
        tap_format,
        b_arena,
        b_full,
        role="B",
        packed_n=N,
        packed_k=K,
    )
    sB_out = ContigTAPTensor.wrap(
        sb_arena[: sB_shuf.numel()].view(sB_shuf.dtype).view(sB_shuf.shape),
        tap_format,
        sb_arena,
        sb_full,
        role="ScaleB",
        packed_n=N,
        packed_k=K,
    )
    return B_out, sB_out


def pack_mxfp4_tap_into(
    src: torch.Tensor, dst: torch.Tensor, N: int, K: int, scale: bool
) -> None:
    """Device-agnostic MXFP4 TAP repacking for B (scale=False) or ScaleB (scale=True)."""
    tiles_n = N // 256
    T = K // 256
    qs_per_pair = (T + 7) // 8
    G, U = (8, 256) if scale else (16, 2048)
    src8 = src.view(torch.uint8)
    dst8 = dst.view(torch.uint8)
    if src8.numel() != tiles_n * G * T * U:
        raise ValueError(
            f"Unexpected preshuffled MXFP4 buffer size {src8.numel()} for N={N}, K={K}, scale={scale}"
        )
    blocks = src8.view(tiles_n, G, T, U)
    n = torch.arange(tiles_n, dtype=torch.int64, device=src.device)[:, None, None]
    g = torch.arange(G, dtype=torch.int64, device=src.device)[None, :, None]
    t = torch.arange(T, dtype=torch.int64, device=src.device)[None, None, :]
    slot = (n // 8) * 4 + (n % 4)
    home = (n >> 2) & 1
    q = slot * qs_per_pair + (t >> 3) if scale else 2 * (slot * T + t)
    parity = (_popcount32(((q * 32768) & 0x04920000).to(torch.int32)) & 1).to(
        torch.int64
    )
    h = home ^ parity
    if scale:
        off = (2 * q + h) * 16384 + (t & 7) * 2048 + g * 256
    else:
        off = (2 * (q + (g >> 3)) + h) * 16384 + (g & 7) * 2048
    idx = (off // U).reshape(-1)
    dst8.view(-1, U).index_copy_(0, idx, blocks.reshape(-1, U))


def _resolve_f4_launch_geometry(
    M: int, N: int, *, use_snapshot: bool = False
) -> tuple[int, int, int, int]:
    """Mirror asm_f4gemm.cu get_launch_geometry(M, N) to validate cluster_x=4, cluster_y in {2,4}, even grid_x."""
    tune = (
        snapshot_f4_tune_env()
        if use_snapshot
        else os.environ.get("AITER_F4GEMM_TUNE")
    )
    if tune is not None:
        parts = tune.split(",")
        if len(parts) != 3 or not all(
            p.isascii() and p.isdigit() and int(p) > 0 for p in parts
        ):
            raise ValueError(f"Invalid AITER_F4GEMM_TUNE={tune!r}")
        cx, cy, gy = (int(p) for p in parts)
        if (
            (cx & (cx - 1)) != 0
            or (cy & (cy - 1)) != 0
            or (gy & (gy - 1)) != 0
            or cx > 8
            or cy > 8
            or cx * cy < 2
            or cx * cy > 16
            or gy > 256 // (cx * cy)
        ):
            raise ValueError(f"Invalid AITER_F4GEMM_TUNE={tune!r}")
    else:
        tiles_m = M // 256 + int(M % 256 != 0)
        tiles_n = N // 256 + int(N % 256 != 0)
        cx, cy = 4, 4
        while cx > 1 and tiles_n % cx != 0:
            cx >>= 1
        while cy > 1 and tiles_m % cy != 0:
            cy >>= 1
        if cx * cy == 1:
            if tiles_n >= tiles_m:
                cx = 2
            else:
                cy = 2
        cluster_rows = (tiles_m + cy - 1) // cy
        gy = 1
        while gy < 4 and gy < cluster_rows:
            gy <<= 1
    clusters = 256 // (cx * cy)
    gx = clusters // gy
    return gx, gy, cx, cy


def prepare_mxfp4_tap(
    B_shuf: torch.Tensor, sB_shuf: torch.Tensor, M: int, N: int, K: int
):
    """Repack preshuffled MXFP4 B and E8M0 sB into contiguous phase-0 TAP arenas."""
    if M <= 0 or N <= 0 or N % 1024 != 0 or K < 256 or K % 256 != 0:
        raise ValueError(
            f"MXFP4 256x256 TAP requires M>0, N%1024==0 and K%256==0 (got {M}x{N}x{K})"
        )
    gx, gy, cx, cy = _resolve_f4_launch_geometry(M, N, use_snapshot=True)
    if cx != 4 or cy not in (2, 4) or gx < 2 or gx % 2 != 0:
        raise ValueError(
            f"MXFP4 256x256 TAP requires launch cluster_x=4, cluster_y in {{2,4}}, even grid_x>=2 "
            f"(got cluster={cx}x{cy}, grid={gx}x{gy} for {M}x{N}x{K})"
        )

    N_pad = ((N + 2047) // 2048) * 2048
    K_pad = ((K + 2047) // 2048) * 2048
    b_full = N_pad * (K // 2)
    sb_full = N_pad * (K_pad // 32)
    if b_full > _MAX_PAYLOAD_BYTES or sb_full > _MAX_PAYLOAD_BYTES:
        raise ValueError(
            f"MXFP4 256x256 TAP requires arena <= {_MAX_PAYLOAD_BYTES} bytes (got B={b_full} for {M}x{N}x{K})"
        )

    dev = B_shuf.device
    verify_cluster_bijection(dev, gx * cx, gy * cy, cx, cy, 2)

    b_arena = alloc_phase0_bytes(b_full, dev)
    sb_arena = alloc_phase0_bytes(sb_full, dev)
    if N_pad != N:
        b_arena.zero_()
    if N_pad != N or K_pad != K:
        sb_arena.fill_(0x7F)
    pack_mxfp4_tap_into(B_shuf, b_arena, N, K, scale=False)
    pack_mxfp4_tap_into(sB_shuf, sb_arena, N, K, scale=True)
    torch.cuda.synchronize(dev)

    b_log = N * (K // 2)
    sb_log = N * (K // 32)
    B_out = ContigTAPTensor.wrap(
        b_arena[:b_log].view(B_shuf.dtype).view(B_shuf.shape),
        "mxfp4",
        b_arena,
        b_full,
        role="B",
        packed_n=N,
        packed_k=K,
    )
    sB_out = ContigTAPTensor.wrap(
        sb_arena[:sb_log].view(sB_shuf.dtype).view(sB_shuf.shape),
        "mxfp4",
        sb_arena,
        sb_full,
        role="ScaleB",
        packed_n=N,
        packed_k=K,
    )
    return B_out, sB_out
