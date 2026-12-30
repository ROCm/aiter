# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Bit-exact host and ROCm device tests for hip_float8.h and hip_float8_impl.h.

Verifies:
1. Exhaustive software OCP E4M3FN and FNUZ E4M3FNUZ encoding (all 65,536 FP16
   values) and decoding (all 256 bytes) against PyTorch FP8 dtypes, plus
   UBSan-checked deep-subnormal shift-count UB regression values.
2. Runtime fp8_ocp_archs consistency with __HIP__FP8_OCP__ / defaultDtypes.
3. On ROCm GPUs, device-side hip_fp8(float) / float(hip_fp8) and software
   E4M3FN round-trips compiled with hipcc for the active GPU architecture.
"""

import os
import re
import shutil
import subprocess
import tempfile
import textwrap

import pytest
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
INCLUDE_DIR = os.path.join(REPO_ROOT, "csrc", "include")

_HOST_CPP = textwrap.dedent(r"""
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "hip_float8_impl.h"

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = -14;
            while ((mant & 0x400) == 0) { mant <<= 1; e--; }
            mant &= 0x3FF;
            bits = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

int main() {
    // 1. All 65,536 FP16 inputs -> OCP E4M3FN (sat) and FNUZ E4M3FNUZ (sat)
    for (uint32_t h = 0; h < 65536; ++h) {
        float v = f16_to_f32((uint16_t)h);
        uint8_t ocp = hip_fp8_impl::to_float8<4, 3, float, false, true>(v);
        uint8_t fnuz = hip_fp8_impl::to_float8<4, 3, float, true, true>(v);
        std::printf("E %u %u %u\n", h, (unsigned)ocp, (unsigned)fnuz);
    }
    // 2. All 256 FP8 byte patterns -> float32 bits (OCP and FNUZ)
    for (uint32_t b = 0; b < 256; ++b) {
        float ocp = hip_fp8_impl::from_float8<4, 3, float, false>((uint8_t)b);
        float fnuz = hip_fp8_impl::from_float8<4, 3, float, true>((uint8_t)b);
        uint32_t ob, fb;
        std::memcpy(&ob, &ocp, 4);
        std::memcpy(&fb, &fnuz, 4);
        std::printf("D %u %u %u\n", b, ob, fb);
    }
    // 3. Deep subnormal shift-count UB regression values (must be 0x00 / 0x80)
    const float tinies[] = {
        1.0e-12f, -1.0e-12f, std::ldexp(1.0f, -38), std::ldexp(1.0f, -39),
        1.0e-21f, 1.0e-38f, FLT_TRUE_MIN, -FLT_TRUE_MIN,
    };
    for (float v : tinies) {
        uint8_t ocp = hip_fp8_impl::to_float8<4, 3, float, false, true>(v);
        uint8_t fnuz = hip_fp8_impl::to_float8<4, 3, float, true, true>(v);
        uint8_t expected_ocp = std::signbit(v) ? 0x80 : 0x00;
        if (ocp != expected_ocp || fnuz != 0x00) {
            std::fprintf(stderr, "tiny fail v=%e ocp=0x%02x fnuz=0x%02x\n", v, ocp, fnuz);
            return 2;
        }
    }
    return 0;
}
""")

_DEVICE_HIP = textwrap.dedent(r"""
#include <hip/hip_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "hip_float8.h"

__global__ void test_encode_kernel(
    const float* in,
    uint8_t* out_hip_fp8,
    uint8_t* out_sw_ocp,
    uint8_t* out_sw_fnuz,
    int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out_hip_fp8[i] = hip_fp8(in[i]).data;
        out_sw_ocp[i] = hip_fp8_impl::to_float8<4, 3, float, false, true>(in[i]);
        out_sw_fnuz[i] = hip_fp8_impl::to_float8<4, 3, float, true, true>(in[i]);
    }
}

__global__ void test_decode_kernel(
    uint32_t* out_hip_fp8,
    uint32_t* out_sw_ocp,
    uint32_t* out_sw_fnuz) {
    int b = threadIdx.x;
    if (b < 256) {
        float f_dev = static_cast<float>(hip_fp8((uint8_t)b, hip_fp8::from_bits()));
        float f_ocp = hip_fp8_impl::from_float8<4, 3, float, false>((uint8_t)b);
        float f_fnuz = hip_fp8_impl::from_float8<4, 3, float, true>((uint8_t)b);
        uint32_t b_dev, b_ocp, b_fnuz;
        memcpy(&b_dev, &f_dev, 4);
        memcpy(&b_ocp, &f_ocp, 4);
        memcpy(&b_fnuz, &f_fnuz, 4);
        out_hip_fp8[b] = b_dev;
        out_sw_ocp[b] = b_ocp;
        out_sw_fnuz[b] = b_fnuz;
    }
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = -14;
            while ((mant & 0x400) == 0) { mant <<= 1; e--; }
            mant &= 0x3FF;
            bits = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

int main() {
    const int N = 65536 + 6;
    float* h_in = new float[N];
    for (int i = 0; i < 65536; ++i) h_in[i] = f16_to_f32((uint16_t)i);
    h_in[65536] = 1.0e-12f;
    h_in[65537] = -1.0e-12f;
    h_in[65538] = std::ldexp(1.0f, -38);
    h_in[65539] = std::ldexp(1.0f, -39);
    h_in[65540] = FLT_TRUE_MIN;
    h_in[65541] = -FLT_TRUE_MIN;

    float* d_in = nullptr;
    uint8_t *d_dev = nullptr, *d_ocp = nullptr, *d_fnuz = nullptr;
    uint32_t *d_dec_dev = nullptr, *d_dec_ocp = nullptr, *d_dec_fnuz = nullptr;
    if (hipMalloc(&d_in, N * sizeof(float)) != hipSuccess) return 10;
    if (hipMalloc(&d_dev, N) != hipSuccess) return 11;
    if (hipMalloc(&d_ocp, N) != hipSuccess) return 12;
    if (hipMalloc(&d_fnuz, N) != hipSuccess) return 13;
    if (hipMalloc(&d_dec_dev, 256 * sizeof(uint32_t)) != hipSuccess) return 14;
    if (hipMalloc(&d_dec_ocp, 256 * sizeof(uint32_t)) != hipSuccess) return 15;
    if (hipMalloc(&d_dec_fnuz, 256 * sizeof(uint32_t)) != hipSuccess) return 16;
    hipMemcpy(d_in, h_in, N * sizeof(float), hipMemcpyHostToDevice);

    test_encode_kernel<<<(N + 255) / 256, 256>>>(d_in, d_dev, d_ocp, d_fnuz, N);
    test_decode_kernel<<<1, 256>>>(d_dec_dev, d_dec_ocp, d_dec_fnuz);
    if (hipDeviceSynchronize() != hipSuccess) return 17;

    uint8_t* h_dev = new uint8_t[N];
    uint8_t* h_ocp = new uint8_t[N];
    uint8_t* h_fnuz = new uint8_t[N];
    uint32_t h_dec_dev[256], h_dec_ocp[256], h_dec_fnuz[256];
    hipMemcpy(h_dev, d_dev, N, hipMemcpyDeviceToHost);
    hipMemcpy(h_ocp, d_ocp, N, hipMemcpyDeviceToHost);
    hipMemcpy(h_fnuz, d_fnuz, N, hipMemcpyDeviceToHost);
    hipMemcpy(h_dec_dev, d_dec_dev, sizeof(h_dec_dev), hipMemcpyDeviceToHost);
    hipMemcpy(h_dec_ocp, d_dec_ocp, sizeof(h_dec_ocp), hipMemcpyDeviceToHost);
    hipMemcpy(h_dec_fnuz, d_dec_fnuz, sizeof(h_dec_fnuz), hipMemcpyDeviceToHost);

    for (int i = 0; i < N; ++i) {
        std::printf(
            "E %d %u %u %u\n",
            i,
            (unsigned)h_dev[i],
            (unsigned)h_ocp[i],
            (unsigned)h_fnuz[i]);
    }
    for (int b = 0; b < 256; ++b) {
        std::printf("D %d %u %u %u\n", b, h_dec_dev[b], h_dec_ocp[b], h_dec_fnuz[b]);
    }
    delete[] h_in;
    delete[] h_dev;
    delete[] h_ocp;
    delete[] h_fnuz;
    hipFree(d_in);
    hipFree(d_dev);
    hipFree(d_ocp);
    hipFree(d_fnuz);
    hipFree(d_dec_dev);
    hipFree(d_dec_ocp);
    hipFree(d_dec_fnuz);
    return 0;
}
""")


def _torch_fp8_reference(dtype, sat: bool = True):
    """Return expected uint8 encode table for all 65,536 FP16 patterns and
    uint32 float32 decode table for all 256 byte patterns."""
    u16 = torch.arange(65536, dtype=torch.int32).to(torch.uint16)
    f32 = u16.view(torch.float16).to(torch.float32)
    src = f32
    if sat:
        max_val = torch.finfo(dtype).max
        src = torch.where(torch.isfinite(f32), f32.clamp(-max_val, max_val), f32)
    enc = src.to(dtype).view(torch.uint8).tolist()
    u8 = torch.arange(256, dtype=torch.uint8)
    dec_f32 = u8.view(dtype).to(torch.float32)
    dec_bits = dec_f32.view(torch.int32).tolist()
    return f32, enc, [b & 0xFFFFFFFF for b in dec_bits]


def _f32_bits_equal_or_both_nan(a: int, b: int) -> bool:
    if a == b:
        return True
    a_nan = (a & 0x7FFFFFFF) > 0x7F800000
    b_nan = (b & 0x7FFFFFFF) > 0x7F800000
    return a_nan and b_nan


def _is_ocp_nan(byte: int) -> bool:
    return (byte & 0x7F) == 0x7F


def test_fp8_ocp_archs_covers_gfx950_and_gfx12xx():
    enum_path = os.path.join(INCLUDE_DIR, "aiter_enum.h")
    text = open(enum_path, encoding="utf-8").read()
    m = re.search(r"fp8_ocp_archs\[\]\s*=\s*\{([^}]+)\}", text)
    assert m is not None, "fp8_ocp_archs not found in csrc/include/aiter_enum.h"
    archs = set(re.findall(r'"([^"]+)"', m.group(1)))
    for expected in ("gfx950", "gfx1200", "gfx1201", "gfx1250", "gfx1250-strict"):
        assert expected in archs, f"{expected} missing from fp8_ocp_archs: {archs}"


def test_hip_float8_impl_software_host():
    cxx = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if cxx is None:
        pytest.skip("No host C++ compiler available")

    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "probe.cpp")
        exe = os.path.join(tmp, "probe")
        with open(src, "w", encoding="utf-8") as f:
            f.write(_HOST_CPP)
        cmd = [cxx, "-O2", "-std=c++17", f"-I{INCLUDE_DIR}", src, "-o", exe]
        # Enable UBSan when supported to catch any shift-count UB regression
        ub = subprocess.run(
            cmd + ["-fsanitize=undefined"], capture_output=True, text=True
        )
        if ub.returncode != 0:
            subprocess.run(cmd, check=True)
        res = subprocess.run([exe], capture_output=True, text=True, check=True)
        assert "runtime error:" not in res.stderr, res.stderr

    f32, ref_ocp_enc, ref_ocp_dec = _torch_fp8_reference(torch.float8_e4m3fn)
    _, ref_fnuz_enc, ref_fnuz_dec = _torch_fp8_reference(torch.float8_e4m3fnuz)
    is_nan = torch.isnan(f32).tolist()
    is_inf = torch.isinf(f32).tolist()

    enc_checked = 0
    dec_checked = 0
    for line in res.stdout.splitlines():
        parts = line.split()
        if parts[0] == "E":
            idx, got_ocp, got_fnuz = int(parts[1]), int(parts[2]), int(parts[3])
            enc_checked += 1
            if is_nan[idx]:
                assert _is_ocp_nan(got_ocp), f"OCP NaN idx={idx} got=0x{got_ocp:02x}"
                assert got_fnuz == 0x80, f"FNUZ NaN idx={idx} got=0x{got_fnuz:02x}"
            elif is_inf[idx]:
                # OCP E4M3FN (clip=true) saturates +-Inf to +-448.0; FNUZ maps +-Inf to 0x80 (NaN)
                neg = f32[idx].item() < 0
                assert got_ocp == (
                    0xFE if neg else 0x7E
                ), f"OCP Inf idx={idx} got=0x{got_ocp:02x}"
                assert got_fnuz == 0x80, f"FNUZ Inf idx={idx} got=0x{got_fnuz:02x}"
            else:
                assert got_ocp == ref_ocp_enc[idx], (
                    f"OCP enc mismatch idx={idx} val={f32[idx].item()}: "
                    f"got=0x{got_ocp:02x} expected=0x{ref_ocp_enc[idx]:02x}"
                )
                assert got_fnuz == ref_fnuz_enc[idx], (
                    f"FNUZ enc mismatch idx={idx} val={f32[idx].item()}: "
                    f"got=0x{got_fnuz:02x} expected=0x{ref_fnuz_enc[idx]:02x}"
                )
        elif parts[0] == "D":
            b, got_ocp, got_fnuz = int(parts[1]), int(parts[2]), int(parts[3])
            dec_checked += 1
            assert _f32_bits_equal_or_both_nan(
                got_ocp, ref_ocp_dec[b]
            ), f"OCP dec mismatch byte=0x{b:02x}: got=0x{got_ocp:08x} expected=0x{ref_ocp_dec[b]:08x}"
            assert _f32_bits_equal_or_both_nan(
                got_fnuz, ref_fnuz_dec[b]
            ), f"FNUZ dec mismatch byte=0x{b:02x}: got=0x{got_fnuz:08x} expected=0x{ref_fnuz_dec[b]:08x}"

    assert enc_checked == 65536
    assert dec_checked == 256


@pytest.mark.skipif(
    not (torch.cuda.is_available() and getattr(torch.version, "hip", None)),
    reason="Requires ROCm GPU",
)
def test_hip_float8_device_roundtrip():
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    if not os.path.exists(hipcc):
        pytest.skip("hipcc not available")

    props = torch.cuda.get_device_properties(0)
    arch = getattr(props, "gcnArchName", "").split(":")[0]
    if not arch:
        pytest.skip("Could not detect gcnArchName")

    is_ocp = arch in {"gfx950", "gfx1200", "gfx1201", "gfx1250", "gfx1250-strict"}
    dev_dtype = torch.float8_e4m3fn if is_ocp else torch.float8_e4m3fnuz

    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "dev_probe.hip")
        exe = os.path.join(tmp, "dev_probe")
        with open(src, "w", encoding="utf-8") as f:
            f.write(_DEVICE_HIP)
        subprocess.run(
            [
                hipcc,
                "-O2",
                f"--offload-arch={arch}",
                f"-I{INCLUDE_DIR}",
                src,
                "-o",
                exe,
            ],
            check=True,
        )
        res = subprocess.run([exe], capture_output=True, text=True, check=True)

    f32, ref_dev_enc, ref_dev_dec = _torch_fp8_reference(dev_dtype)
    _, ref_ocp_enc, ref_ocp_dec = _torch_fp8_reference(torch.float8_e4m3fn)
    _, ref_fnuz_enc, ref_fnuz_dec = _torch_fp8_reference(torch.float8_e4m3fnuz)
    is_nan = torch.isnan(f32).tolist()
    is_inf = torch.isinf(f32).tolist()
    f32_vals = f32.tolist()

    ocp_high_range_checked = 0
    tiny_checked = 0
    dec_checked = 0
    for line in res.stdout.splitlines():
        parts = line.split()
        if parts[0] == "E":
            idx = int(parts[1])
            got_dev, got_ocp, got_fnuz = int(parts[2]), int(parts[3]), int(parts[4])
            if idx >= 65536:
                # Deep subnormal regression values must underflow cleanly on device
                # for hip_fp8, software OCP, and software FNUZ (gfx942 path).
                tiny_checked += 1
                neg = idx in (65537, 65541)
                expected_dev = 0x80 if (is_ocp and neg) else 0x00
                expected_ocp = 0x80 if neg else 0x00
                assert (
                    got_dev == expected_dev
                ), f"dev tiny idx={idx} got=0x{got_dev:02x}"
                assert (
                    got_ocp == expected_ocp
                ), f"sw OCP tiny idx={idx} got=0x{got_ocp:02x}"
                assert got_fnuz == 0x00, f"sw FNUZ tiny idx={idx} got=0x{got_fnuz:02x}"
            elif is_nan[idx]:
                if is_ocp:
                    assert _is_ocp_nan(
                        got_dev
                    ), f"dev OCP NaN idx={idx} got=0x{got_dev:02x}"
                else:
                    assert (
                        got_dev == 0x80
                    ), f"dev FNUZ NaN idx={idx} got=0x{got_dev:02x}"
                assert _is_ocp_nan(got_ocp), f"sw OCP NaN idx={idx} got=0x{got_ocp:02x}"
                assert got_fnuz == 0x80, f"sw FNUZ NaN idx={idx} got=0x{got_fnuz:02x}"
            elif is_inf[idx]:
                # Device to_fp8_from_fp32 propagates +-Inf unclipped to hardware
                # v_cvt_pk_fp8_f32 -> NaN (0x7F/0xFF on OCP, 0x80 on FNUZ);
                # software to_float8<..., clip=true> saturates OCP +-Inf to +-448.0
                # and maps FNUZ +-Inf to 0x80 (NaN).
                neg = f32_vals[idx] < 0
                if is_ocp:
                    assert _is_ocp_nan(
                        got_dev
                    ), f"dev OCP Inf idx={idx} got=0x{got_dev:02x}"
                else:
                    assert (
                        got_dev == 0x80
                    ), f"dev FNUZ Inf idx={idx} got=0x{got_dev:02x}"
                assert got_ocp == (0xFE if neg else 0x7E)
                assert got_fnuz == 0x80
            else:
                if 256.0 <= abs(f32_vals[idx]) <= 448.0:
                    # Explicitly retain OCP finite range 256-448 coverage.
                    ocp_high_range_checked += 1
                    assert not _is_ocp_nan(got_ocp)
                    if is_ocp:
                        assert not _is_ocp_nan(got_dev)
                        assert got_dev == ref_ocp_enc[idx]
                assert got_dev == ref_dev_enc[idx], (
                    f"dev enc mismatch arch={arch} idx={idx}: "
                    f"got=0x{got_dev:02x} expected=0x{ref_dev_enc[idx]:02x}"
                )
                assert got_ocp == ref_ocp_enc[idx], (
                    f"sw OCP enc mismatch idx={idx}: "
                    f"got=0x{got_ocp:02x} expected=0x{ref_ocp_enc[idx]:02x}"
                )
                assert got_fnuz == ref_fnuz_enc[idx], (
                    f"sw FNUZ enc mismatch idx={idx}: "
                    f"got=0x{got_fnuz:02x} expected=0x{ref_fnuz_enc[idx]:02x}"
                )
        elif parts[0] == "D":
            b = int(parts[1])
            got_dev, got_ocp, got_fnuz = int(parts[2]), int(parts[3]), int(parts[4])
            dec_checked += 1
            assert _f32_bits_equal_or_both_nan(got_dev, ref_dev_dec[b]), (
                f"dev dec mismatch arch={arch} byte=0x{b:02x}: "
                f"got=0x{got_dev:08x} expected=0x{ref_dev_dec[b]:08x}"
            )
            assert _f32_bits_equal_or_both_nan(got_ocp, ref_ocp_dec[b]), (
                f"sw OCP dec mismatch byte=0x{b:02x}: "
                f"got=0x{got_ocp:08x} expected=0x{ref_ocp_dec[b]:08x}"
            )
            assert _f32_bits_equal_or_both_nan(got_fnuz, ref_fnuz_dec[b]), (
                f"sw FNUZ dec mismatch byte=0x{b:02x}: "
                f"got=0x{got_fnuz:08x} expected=0x{ref_fnuz_dec[b]:08x}"
            )

    assert ocp_high_range_checked > 0
    assert tiny_checked == 6
    assert dec_checked == 256
