# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""
Test OPUS device kernels via a ctypes wrapper around opus_device_test.so.

The .so is built by setup.py using hipcc directly (no torch/pybind11 headers
needed at compile time). Python loads it via ctypes and calls the extern "C"
launcher functions, passing device pointers obtained from torch tensors.

Covers:
  - MFMA variants (fp32, fp16, bf16, fp8, bf8)
  - MXFP variants (fp8, fp4) -- gfx950 only
  - vector_add, async_load, tr_load_f16, dtype_convert, predicated_copy,
    free_func_add, predicated_async_load, numeric_limits, finfo, mdiv,
    workgroup_barrier
"""

import ctypes
import os
import subprocess
import sys

try:
    import torch
except ImportError as e:
    print(f"SKIP: PyTorch not available ({e})")
    sys.exit(0)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SO_NAME = "opus_device_test.so"


# ---------------------------------------------------------------------------
# Build helpers
# ---------------------------------------------------------------------------


def _build_so():
    """Build opus_device_test.so via setup.py (hipcc, no torch/pybind11)."""
    so_path = os.path.join(_THIS_DIR, _SO_NAME)
    try:
        subprocess.run(
            [sys.executable, "setup.py"],
            cwd=_THIS_DIR,
            check=True,
        )
    except subprocess.CalledProcessError as e:
        print(f"FAIL: Build exited with code {e.returncode}", file=sys.stderr)
        return None
    if not os.path.isfile(so_path):
        print(f"FAIL: {_SO_NAME} not found after build", file=sys.stderr)
        return None
    return so_path


# ---------------------------------------------------------------------------
# ctypes wrapper -- same interface as the old pybind11 module
# ---------------------------------------------------------------------------

_VP = ctypes.c_void_p
_I = ctypes.c_int


class OpusDeviceLib:
    """Thin ctypes wrapper that provides the same call interface as the old
    pybind11 module so test functions don't need to change."""

    def __init__(self, so_path):
        self._lib = ctypes.CDLL(so_path)

    @staticmethod
    def _ptr(tensor):
        return ctypes.c_void_p(tensor.data_ptr())

    # -- MFMA --
    def run_mfma(self, A, B, C, variant):
        fn = getattr(self._lib, f"run_mfma_{variant}")
        fn.restype = None
        fn.argtypes = [_VP, _VP, _VP, _I, _I, _I]
        fn(
            self._ptr(A),
            self._ptr(B),
            self._ptr(C),
            int(A.stride(0)),
            int(B.stride(0)),
            int(C.stride(0)),
        )

    # -- WMMA --
    def run_wmma(self, A, B, C, variant):
        fn = getattr(self._lib, f"run_wmma_{variant}")
        fn.restype = None
        fn.argtypes = [_VP, _VP, _VP, _I, _I, _I]
        fn(
            self._ptr(A),
            self._ptr(B),
            self._ptr(C),
            int(A.stride(0)),
            int(B.stride(0)),
            int(C.stride(0)),
        )

    # -- MXFP --
    def run_mxfp(self, A, B, C, variant, scale_a=127, scale_b=127):
        fn = getattr(self._lib, f"run_{variant}")
        fn.restype = None
        fn.argtypes = [_VP, _VP, _VP, _I, _I]
        fn(self._ptr(A), self._ptr(B), self._ptr(C), int(scale_a), int(scale_b))

    # -- WMMA Scale (BX32: int scale, BX16: long scale) --
    def run_wmma_scale_bx32(
        self, A, B, C, variant, scale_a=0x7F7F7F7F, scale_b=0x7F7F7F7F
    ):
        fn = getattr(self._lib, f"run_{variant}")
        fn.restype = None
        fn.argtypes = [_VP, _VP, _VP, _I, _I]
        fn(self._ptr(A), self._ptr(B), self._ptr(C), int(scale_a), int(scale_b))

    def run_wmma_scale_bx16(
        self, A, B, C, variant, scale_a=0x7F7F7F7F7F7F7F7F, scale_b=0x7F7F7F7F7F7F7F7F
    ):
        _L = ctypes.c_long
        fn = getattr(self._lib, f"run_{variant}")
        fn.restype = None
        fn.argtypes = [_VP, _VP, _VP, _L, _L]
        fn(self._ptr(A), self._ptr(B), self._ptr(C), _L(scale_a), _L(scale_b))

    def run_wmma_scale_perlane(self, A, B, C, variant, scale_a_buf, scale_b_buf):
        """Run WMMA scale with per-lane scale buffers (int32[32] each)."""
        fn = getattr(self._lib, f"run_{variant}")
        fn.restype = None
        fn.argtypes = [_VP, _VP, _VP, _VP, _VP]
        fn(
            self._ptr(A),
            self._ptr(B),
            self._ptr(C),
            self._ptr(scale_a_buf),
            self._ptr(scale_b_buf),
        )

    def run_tiled_wmma_scale(
        self, A, B, C, variant, scale_a=0x7F7F7F7F, scale_b=0x7F7F7F7F
    ):
        fn = getattr(self._lib, f"run_{variant}")
        fn.restype = None
        fn.argtypes = [_VP, _VP, _VP, _I, _I, _I, _I, _I]
        fn(
            self._ptr(A),
            self._ptr(B),
            self._ptr(C),
            int(A.stride(0)),
            int(B.stride(0)),
            int(C.stride(0)),
            int(scale_a),
            int(scale_b),
        )

    # -- MMA step_k --
    def run_mma_step_k_bf16(self, A, B, C):
        fn = self._lib.run_mma_step_k_bf16
        fn.restype = None
        fn.argtypes = [_VP, _VP, _VP, _I, _I, _I]
        fn(
            self._ptr(A),
            self._ptr(B),
            self._ptr(C),
            int(A.stride(0)),
            int(B.stride(0)),
            int(C.stride(0)),
        )

    # -- vector_add --
    def run_vector_add(self, A, B, Result):
        fn = self._lib.run_vector_add
        fn.restype = None
        fn.argtypes = [_VP, _VP, _VP, _I]
        fn(self._ptr(A), self._ptr(B), self._ptr(Result), int(A.numel()))

    # -- opus_gmem_gfx1201 (verifies opus.hpp parses + opus utils work on gfx1201) --
    def run_opus_gmem_gfx1201(self, A, B, Result):
        fn = self._lib.run_opus_gmem_gfx1201
        fn.restype = None
        fn.argtypes = [_VP, _VP, _VP, _I]
        fn(self._ptr(A), self._ptr(B), self._ptr(Result), int(A.numel()))

    # -- wmma_gfx1201 (8 wave32 16x16x16 variants via __builtin_amdgcn_wmma_*_w32_gfx12) --
    def _run_wmma_gfx1201(self, suffix, A, B, C):
        fn = getattr(self._lib, f"run_wmma_gfx1201_{suffix}")
        fn.restype = None
        fn.argtypes = [_VP, _VP, _VP, _I, _I, _I]
        fn(
            self._ptr(A),
            self._ptr(B),
            self._ptr(C),
            int(A.stride(0)),
            int(B.stride(0)),
            int(C.stride(0)),
        )

    def run_wmma_gfx1201_f32_f16(self, A, B, C):
        self._run_wmma_gfx1201("f32_f16", A, B, C)

    def run_wmma_gfx1201_f32_bf16(self, A, B, C):
        self._run_wmma_gfx1201("f32_bf16", A, B, C)

    def run_wmma_gfx1201_f16_f16(self, A, B, C):
        self._run_wmma_gfx1201("f16_f16", A, B, C)

    def run_wmma_gfx1201_bf16_bf16(self, A, B, C):
        self._run_wmma_gfx1201("bf16_bf16", A, B, C)

    def run_wmma_gfx1201_f32_fp8_fp8(self, A, B, C):
        self._run_wmma_gfx1201("f32_fp8_fp8", A, B, C)

    def run_wmma_gfx1201_f32_fp8_bf8(self, A, B, C):
        self._run_wmma_gfx1201("f32_fp8_bf8", A, B, C)

    def run_wmma_gfx1201_f32_bf8_fp8(self, A, B, C):
        self._run_wmma_gfx1201("f32_bf8_fp8", A, B, C)

    def run_wmma_gfx1201_f32_bf8_bf8(self, A, B, C):
        self._run_wmma_gfx1201("f32_bf8_bf8", A, B, C)

    # -- wmma_gfx1201_w64 (4 wave64 16x16x16 variants via __builtin_amdgcn_wmma_*_w64_gfx12) --
    def _run_wmma_gfx1201_w64(self, suffix, A, B, C):
        fn = getattr(self._lib, f"run_wmma_gfx1201_w64_{suffix}")
        fn.restype = None
        fn.argtypes = [_VP, _VP, _VP, _I, _I, _I]
        fn(
            self._ptr(A),
            self._ptr(B),
            self._ptr(C),
            int(A.stride(0)),
            int(B.stride(0)),
            int(C.stride(0)),
        )

    def run_wmma_gfx1201_w64_f32_f16(self, A, B, C):
        self._run_wmma_gfx1201_w64("f32_f16", A, B, C)

    def run_wmma_gfx1201_w64_f32_bf16(self, A, B, C):
        self._run_wmma_gfx1201_w64("f32_bf16", A, B, C)

    def run_wmma_gfx1201_w64_f16_f16(self, A, B, C):
        self._run_wmma_gfx1201_w64("f16_f16", A, B, C)

    def run_wmma_gfx1201_w64_bf16_bf16(self, A, B, C):
        self._run_wmma_gfx1201_w64("bf16_bf16", A, B, C)

    # -- wmma_gfx1201_tiled (make_tiled_mma + partition_layout, C = A @ B^T via swap_ab) --
    def _run_wmma_gfx1201_tiled(self, suffix, A, B, C):
        fn = getattr(self._lib, f"run_wmma_gfx1201_tiled_{suffix}")
        fn.restype = None
        fn.argtypes = [_VP, _VP, _VP, _I, _I, _I]
        fn(
            self._ptr(A),
            self._ptr(B),
            self._ptr(C),
            int(A.stride(0)),
            int(B.stride(0)),
            int(C.stride(0)),
        )

    def run_wmma_gfx1201_tiled_f32_f16(self, A, B, C):
        self._run_wmma_gfx1201_tiled("f32_f16", A, B, C)

    def run_wmma_gfx1201_tiled_f32_bf16(self, A, B, C):
        self._run_wmma_gfx1201_tiled("f32_bf16", A, B, C)

    # -- async_load --
    def run_async_load(self, Src, Dst):
        fn = self._lib.run_async_load
        fn.restype = None
        fn.argtypes = [_VP, _VP, _I]
        fn(self._ptr(Src), self._ptr(Dst), int(Src.numel()))

    # -- async_load with compile-time immediate offset (i_os) --
    def run_async_load_ioffset(self, Src, Dst, ios_bytes):
        fn = self._lib.run_async_load_ioffset
        fn.restype = None
        fn.argtypes = [_VP, _VP, _I]
        fn(self._ptr(Src), self._ptr(Dst), int(ios_bytes))

    # -- tr_load_f16 --
    def run_tr_load_f16(self, Src, Dst):
        fn = self._lib.run_tr_load_f16
        fn.restype = None
        fn.argtypes = [_VP, _VP]
        fn(self._ptr(Src), self._ptr(Dst))

    # -- dtype_convert --
    def run_dtype_convert(self, In, Out, variant):
        fn = getattr(self._lib, f"run_dtype_convert_{variant}")
        fn.restype = None
        fn.argtypes = [_VP, _VP, _I]
        fn(self._ptr(In), self._ptr(Out), int(In.numel()))

    # -- predicated_copy --
    def run_predicated_copy(self, Src, Dst):
        fn = self._lib.run_predicated_copy
        fn.restype = None
        fn.argtypes = [_VP, _VP, _I]
        fn(self._ptr(Src), self._ptr(Dst), int(Src.numel()))

    # -- predicated_copy_2d --
    def run_predicated_copy_2d(
        self, Src, Dst, actual_rows, actual_cols, total_rows, stride
    ):
        fn = self._lib.run_predicated_copy_2d
        fn.restype = None
        fn.argtypes = [_VP, _VP, _I, _I, _I, _I]
        fn(self._ptr(Src), self._ptr(Dst), actual_rows, actual_cols, total_rows, stride)

    # -- free_func_add --
    def run_free_func_add(self, A, B, Result):
        fn = self._lib.run_free_func_add
        fn.restype = None
        fn.argtypes = [_VP, _VP, _VP, _I]
        fn(self._ptr(A), self._ptr(B), self._ptr(Result), int(A.numel()))

    # -- predicated_async_load --
    def run_predicated_async_load(self, Src, Dst, n_padded):
        fn = self._lib.run_predicated_async_load
        fn.restype = None
        fn.argtypes = [_VP, _VP, _I, _I]
        fn(self._ptr(Src), self._ptr(Dst), int(Src.numel()), int(n_padded))

    # -- numeric_limits --
    def run_numeric_limits(self, Out):
        fn = self._lib.run_numeric_limits
        fn.restype = None
        fn.argtypes = [_VP]
        fn(self._ptr(Out))

    # -- finfo --
    def run_finfo(self, Out):
        fn = self._lib.run_finfo
        fn.restype = None
        fn.argtypes = [_VP]
        fn(self._ptr(Out))

    # -- mdiv --
    def run_mdiv(self, Dividends, OutQ, OutR, divisor):
        fn = self._lib.run_mdiv
        fn.restype = None
        fn.argtypes = [_VP, _VP, _VP, _I, _I]
        fn(
            self._ptr(Dividends),
            self._ptr(OutQ),
            self._ptr(OutR),
            int(divisor),
            int(Dividends.numel()),
        )

    # -- workgroup_barrier --
    def run_wb_cumulative(self, Accum, n_workgroups):
        fn = self._lib.run_workgroup_barrier_cumulative
        fn.restype = None
        fn.argtypes = [_VP, _I]
        fn(self._ptr(Accum), int(n_workgroups))

    def run_wb_streamk_reduce(self, Input, Workspace, Result, n_chunks):
        fn = self._lib.run_workgroup_barrier_streamk_reduce
        fn.restype = None
        fn.argtypes = [_VP, _VP, _VP, _I]
        fn(self._ptr(Input), self._ptr(Workspace), self._ptr(Result), int(n_chunks))

    # -- tdm functional coverage (gfx1250) --
    def run_tdm_feature_suite(self):
        fn = self._lib.run_tdm_feature_suite
        fn.restype = _I
        fn.argtypes = []
        return int(fn())


def _get_gpu_arch():
    """Return the GCN architecture name of the current GPU, e.g. 'gfx942'."""
    props = torch.cuda.get_device_properties(0)
    return getattr(props, "gcnArchName", "").split(":")[0]


def _skip_if_missing_symbol(mod, sym, label):
    """Print SKIP + return True if the .so wasn't built with `sym` (setup.py
    skips arch-incompatible sources per _ARCH_SKIP_SOURCES)."""
    if not hasattr(mod._lib, sym):
        print(f"  SKIP: {label} ({sym} not built for arch={_get_gpu_arch()})")
        return True
    return False


# ---------------------------------------------------------------------------
# Individual test functions
# ---------------------------------------------------------------------------

# Arch sets for runtime gating
_MFMA_ARCHS_GFX942 = {"gfx942"}  # 32x32x8, 16x16x16
_MFMA_ARCHS_GFX942_GFX950 = {"gfx942", "gfx950"}  # 32x32x16, 16x16x32
_MFMA_ALL = _MFMA_ARCHS_GFX942 | _MFMA_ARCHS_GFX942_GFX950  # all archs with MFMA
_WMMA_ARCHS_GFX1250 = {"gfx1250"}  # WMMA 16x16x32 (wave32)
_TR_LOAD_ARCHS_GFX950 = {"gfx950"}  # smem tr_load


# FP8/BF8 torch dtypes differ by architecture:
#   gfx942: float8_e4m3fnuz / float8_e5m2fnuz  (OCP "fnuz" format)
#   gfx950: float8_e4m3fn   / float8_e5m2       (OCP non-"nuz" format)
_FP8_LIKE_DTYPES = {
    torch.float8_e4m3fnuz,
    torch.float8_e5m2fnuz,
    torch.float8_e4m3fn,
    torch.float8_e5m2,
}


def _get_fp8_dtype():
    """Return the correct FP8 (e4m3) torch dtype for the current GPU arch."""
    arch = _get_gpu_arch()
    if arch in ("gfx950", "gfx1250", "gfx1201", "gfx1200"):
        return torch.float8_e4m3fn
    return torch.float8_e4m3fnuz  # gfx942 default


def _get_bf8_dtype():
    """Return the correct BF8 (e5m2) torch dtype for the current GPU arch."""
    arch = _get_gpu_arch()
    if arch in ("gfx950", "gfx1250", "gfx1201", "gfx1200"):
        return torch.float8_e5m2
    return torch.float8_e5m2fnuz  # gfx942 default


def _test_mfma_variant(mod, variant, M, N, K, dtype, supported_archs):
    """Test a single MFMA variant. Returns 0 on pass, 1 on fail.

    For fp8/bf8 dtypes the kernel outputs raw fp32 accumulator (no cast back),
    so C is float32 and we compare against an fp32 reference.
    """
    arch = _get_gpu_arch()
    if arch not in supported_archs:
        print(f"  SKIP: mfma_{variant} requires {supported_archs}, got '{arch}'")
        return 0

    device = torch.device("cuda")
    is_fp8_like = dtype in _FP8_LIKE_DTYPES

    torch.manual_seed(12345)
    if is_fp8_like:
        # Use small integers that are exactly representable in fp8/bf8
        A = torch.randint(-3, 4, (M, K), device=device).float().to(dtype)
        B = torch.randint(-3, 4, (N, K), device=device).float().to(dtype)
        out_dtype = torch.float32  # kernel stores fp32 accumulator
    else:
        A = torch.randint(-10, 11, (M, K), device=device).to(dtype)
        B = torch.randint(-10, 11, (N, K), device=device).to(dtype)
        out_dtype = dtype

    C = torch.empty(M, N, device=device, dtype=out_dtype)

    mod.run_mfma(A, B, C, variant)

    # swap_ab net result in row-major memory: C = A @ B^T
    # Kernel uses opus::cast with RNE for bf16, matching PyTorch .to(bfloat16).
    # For fp8/bf8: inputs are exact small ints, accumulator is fp32 -> exact result.
    C_ref = torch.mm(A.float(), B.float().t()).to(out_dtype)

    atol, rtol = 1e-3, 1e-3
    ok = torch.allclose(C.float(), C_ref.float(), atol=atol, rtol=rtol)
    max_diff = (C.float() - C_ref.float()).abs().max().item()
    if not ok:
        diff_count = (
            (C.float() - C_ref.float())
            .abs()
            .gt(atol + rtol * C_ref.float().abs())
            .sum()
            .item()
        )
        print(
            f"  FAIL: mfma_{variant} max_diff={max_diff:.4f}, "
            f"{diff_count} elements outside tol"
        )
        return 1
    print(f"  PASS: mfma_{variant}, max_diff={max_diff:.4f}")
    return 0


def test_mfma_32x32x2_f32(mod):
    """Test MFMA 32x32x2 fp32 kernel (gfx942 + gfx950)."""
    return _test_mfma_variant(
        mod, "32x32x2_f32", 32, 32, 2, torch.float32, _MFMA_ARCHS_GFX942_GFX950
    )


def test_mfma_16x16x4_f32(mod):
    """Test MFMA 16x16x4 fp32 kernel (gfx942 + gfx950)."""
    return _test_mfma_variant(
        mod, "16x16x4_f32", 16, 16, 4, torch.float32, _MFMA_ARCHS_GFX942_GFX950
    )


def test_mfma_32x32x8_f16(mod):
    """Test MFMA 32x32x8 fp16 kernel (gfx942 only)."""
    return _test_mfma_variant(
        mod, "32x32x8_f16", 32, 32, 8, torch.float16, _MFMA_ARCHS_GFX942
    )


def test_mfma_32x32x8_bf16(mod):
    """Test MFMA 32x32x8 bf16 kernel (gfx942 only)."""
    return _test_mfma_variant(
        mod, "32x32x8_bf16", 32, 32, 8, torch.bfloat16, _MFMA_ARCHS_GFX942
    )


def test_mfma_16x16x16_f16(mod):
    """Test MFMA 16x16x16 fp16 kernel (gfx942 only)."""
    return _test_mfma_variant(
        mod, "16x16x16_f16", 16, 16, 16, torch.float16, _MFMA_ARCHS_GFX942
    )


def test_mfma_16x16x16_bf16(mod):
    """Test MFMA 16x16x16 bf16 kernel (gfx942 only)."""
    return _test_mfma_variant(
        mod, "16x16x16_bf16", 16, 16, 16, torch.bfloat16, _MFMA_ARCHS_GFX942
    )


def test_mfma_32x32x16_f16(mod):
    """Test MFMA 32x32x16 fp16 kernel (gfx942 step_k + gfx950 native)."""
    return _test_mfma_variant(
        mod, "32x32x16_f16", 32, 32, 16, torch.float16, _MFMA_ARCHS_GFX942_GFX950
    )


def test_mfma_32x32x16_bf16(mod):
    """Test MFMA 32x32x16 bf16 kernel (gfx942 step_k + gfx950 native)."""
    return _test_mfma_variant(
        mod, "32x32x16_bf16", 32, 32, 16, torch.bfloat16, _MFMA_ARCHS_GFX942_GFX950
    )


def test_mfma_16x16x32_f16(mod):
    """Test MFMA 16x16x32 fp16 kernel (gfx942 step_k + gfx950 native)."""
    return _test_mfma_variant(
        mod, "16x16x32_f16", 16, 16, 32, torch.float16, _MFMA_ARCHS_GFX942_GFX950
    )


def test_mfma_16x16x32_bf16(mod):
    """Test MFMA 16x16x32 bf16 kernel (gfx942 step_k + gfx950 native)."""
    return _test_mfma_variant(
        mod, "16x16x32_bf16", 16, 16, 32, torch.bfloat16, _MFMA_ARCHS_GFX942_GFX950
    )


def test_mfma_32x32x16_fp8(mod):
    """Test MFMA 32x32x16 fp8 kernel (native, fp32 output)."""
    return _test_mfma_variant(
        mod,
        "32x32x16_fp8",
        32,
        32,
        16,
        _get_fp8_dtype(),
        _MFMA_ARCHS_GFX942_GFX950,
    )


def test_mfma_32x32x16_bf8(mod):
    """Test MFMA 32x32x16 bf8 kernel (native, fp32 output)."""
    return _test_mfma_variant(
        mod,
        "32x32x16_bf8",
        32,
        32,
        16,
        _get_bf8_dtype(),
        _MFMA_ARCHS_GFX942_GFX950,
    )


def test_mfma_16x16x32_fp8(mod):
    """Test MFMA 16x16x32 fp8 kernel (native, fp32 output)."""
    return _test_mfma_variant(
        mod,
        "16x16x32_fp8",
        16,
        16,
        32,
        _get_fp8_dtype(),
        _MFMA_ARCHS_GFX942_GFX950,
    )


def test_mfma_16x16x32_bf8(mod):
    """Test MFMA 16x16x32 bf8 kernel (native, fp32 output)."""
    return _test_mfma_variant(
        mod,
        "16x16x32_bf8",
        16,
        16,
        32,
        _get_bf8_dtype(),
        _MFMA_ARCHS_GFX942_GFX950,
    )


# ---------------------------------------------------------------------------
# WMMA tests (gfx1250 only)
# ---------------------------------------------------------------------------


def _test_wmma_variant(mod, variant, M, N, K, dtype, supported_archs):
    """Test a single WMMA variant. Returns 0 on pass, 1 on fail.

    WMMA kernel outputs fp32 accumulator (C = A @ B^T via swap_ab).
    """
    arch = _get_gpu_arch()
    if arch not in supported_archs:
        print(f"  SKIP: wmma_{variant} requires {supported_archs}, got '{arch}'")
        return 0

    device = torch.device("cuda")

    torch.manual_seed(12345)
    A = torch.randint(-10, 11, (M, K), device=device).to(dtype)
    B = torch.randint(-10, 11, (N, K), device=device).to(dtype)
    C = torch.empty(M, N, device=device, dtype=torch.float32)

    mod.run_wmma(A, B, C, variant)

    # swap_ab net result: C = A @ B^T
    C_ref = torch.mm(A.float(), B.float().t())

    atol, rtol = 1e-3, 1e-3
    ok = torch.allclose(C.float(), C_ref.float(), atol=atol, rtol=rtol)
    max_diff = (C.float() - C_ref.float()).abs().max().item()
    if not ok:
        diff_count = (
            (C.float() - C_ref.float())
            .abs()
            .gt(atol + rtol * C_ref.float().abs())
            .sum()
            .item()
        )
        print(
            f"  FAIL: wmma_{variant} max_diff={max_diff:.4f}, "
            f"{diff_count} elements outside tol"
        )
        return 1
    print(f"  PASS: wmma_{variant}, max_diff={max_diff:.4f}")
    return 0


def _test_wmma_variant_generic(
    mod, variant, M, N, K, in_dtype, out_dtype, supported_archs, atol=1e-3, rtol=1e-3
):
    """Test a WMMA variant with explicit input and output dtypes."""
    arch = _get_gpu_arch()
    if arch not in supported_archs:
        print(f"  SKIP: wmma_{variant} requires {supported_archs}, got '{arch}'")
        return 0

    device = torch.device("cuda")
    torch.manual_seed(12345)

    # For fp8 types, use small integer range to avoid overflow
    is_fp8 = in_dtype in (
        torch.float8_e4m3fn,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2,
        torch.float8_e5m2fnuz,
    )
    if is_fp8:
        A = torch.randint(-3, 4, (M, K), device=device).to(torch.float32).to(in_dtype)
        B = torch.randint(-3, 4, (N, K), device=device).to(torch.float32).to(in_dtype)
    else:
        A = torch.randint(-10, 11, (M, K), device=device).to(in_dtype)
        B = torch.randint(-10, 11, (N, K), device=device).to(in_dtype)

    C = torch.empty(M, N, device=device, dtype=out_dtype)

    mod.run_wmma(A, B, C, variant)

    # swap_ab net result: C = A @ B^T
    C_ref = torch.mm(A.float(), B.float().t())

    ok = torch.allclose(C.float(), C_ref.float(), atol=atol, rtol=rtol)
    max_diff = (C.float() - C_ref.float()).abs().max().item()
    if not ok:
        diff_count = (
            (C.float() - C_ref.float())
            .abs()
            .gt(atol + rtol * C_ref.float().abs())
            .sum()
            .item()
        )
        print(
            f"  FAIL: wmma_{variant} max_diff={max_diff:.4f}, "
            f"{diff_count} elements outside tol"
        )
        return 1
    print(f"  PASS: wmma_{variant}, max_diff={max_diff:.4f}")
    return 0


def test_wmma_16x16x32_f16(mod):
    return _test_wmma_variant(
        mod, "16x16x32_f16", 16, 16, 32, torch.float16, _WMMA_ARCHS_GFX1250
    )


def test_wmma_16x16x32_bf16(mod):
    return _test_wmma_variant(
        mod, "16x16x32_bf16", 16, 16, 32, torch.bfloat16, _WMMA_ARCHS_GFX1250
    )


def test_wmma_16x16x32_f16_f16(mod):
    return _test_wmma_variant_generic(
        mod,
        "16x16x32_f16_f16",
        16,
        16,
        32,
        torch.float16,
        torch.float16,
        _WMMA_ARCHS_GFX1250,
    )


def test_wmma_16x16x32_bf16_bf16(mod):
    return _test_wmma_variant_generic(
        mod,
        "16x16x32_bf16_bf16",
        16,
        16,
        32,
        torch.bfloat16,
        torch.bfloat16,
        _WMMA_ARCHS_GFX1250,
        atol=4.0,
        rtol=1e-2,  # bf16 output has ~3 decimal digits precision
    )


def test_wmma_16x16x4_f32(mod):
    return _test_wmma_variant_generic(
        mod, "16x16x4_f32", 16, 16, 4, torch.float32, torch.float32, _WMMA_ARCHS_GFX1250
    )


def test_wmma_16x16x64_fp8_f32(mod):
    return _test_wmma_variant_generic(
        mod,
        "16x16x64_fp8_f32",
        16,
        16,
        64,
        _get_fp8_dtype(),
        torch.float32,
        _WMMA_ARCHS_GFX1250,
    )


def test_wmma_16x16x64_bf8_f32(mod):
    return _test_wmma_variant_generic(
        mod,
        "16x16x64_bf8_f32",
        16,
        16,
        64,
        _get_bf8_dtype(),
        torch.float32,
        _WMMA_ARCHS_GFX1250,
    )


def test_wmma_16x16x64_fp8_f16(mod):
    return _test_wmma_variant_generic(
        mod,
        "16x16x64_fp8_f16",
        16,
        16,
        64,
        _get_fp8_dtype(),
        torch.float16,
        _WMMA_ARCHS_GFX1250,
    )


def test_wmma_16x16x128_fp8_f32(mod):
    return _test_wmma_variant_generic(
        mod,
        "16x16x128_fp8_f32",
        16,
        16,
        128,
        _get_fp8_dtype(),
        torch.float32,
        _WMMA_ARCHS_GFX1250,
    )


def test_wmma_16x16x128_bf8_f32(mod):
    return _test_wmma_variant_generic(
        mod,
        "16x16x128_bf8_f32",
        16,
        16,
        128,
        _get_bf8_dtype(),
        torch.float32,
        _WMMA_ARCHS_GFX1250,
    )


def test_wmma_16x16x128_fp8_f16(mod):
    return _test_wmma_variant_generic(
        mod,
        "16x16x128_fp8_f16",
        16,
        16,
        128,
        _get_fp8_dtype(),
        torch.float16,
        _WMMA_ARCHS_GFX1250,
    )


# ---------------------------------------------------------------------------
# MXFP tests (gfx950 only)
# ---------------------------------------------------------------------------

_MXFP_SUPPORTED_ARCHS = {"gfx950"}

# FP4 E2M1 representable magnitudes (3-bit unsigned magnitude code)
_FP4_MAGNITUDES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
_FP4_ALL_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0] + [
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
]


def _fp32_to_fp4_nibble(val):
    """Convert a single fp32 value to a 4-bit FP4 E2M1 code."""
    sign_bit = 0
    v = float(val)
    if v < 0.0:
        sign_bit = 8  # bit 3
        v = -v
    elif v == 0.0:
        return 0
    for code, mag in enumerate(_FP4_MAGNITUDES):
        if abs(v - mag) < 1e-6:
            return sign_bit | code
    raise ValueError(f"Value {val} is not representable in FP4 E2M1")


def _pack_fp4_tensor(fp32_tensor):
    """Pack fp32 tensor of FP4-representable values into uint8 (2 fp4 per byte).

    Packing is along the last dimension (which must be even):
      byte[..., j] = fp4_encode(tensor[..., 2*j]) | (fp4_encode(tensor[..., 2*j+1]) << 4)
    """
    assert fp32_tensor.shape[-1] % 2 == 0, "Last dim must be even for fp4 packing"
    flat = fp32_tensor.contiguous().view(-1).tolist()
    packed = []
    for i in range(0, len(flat), 2):
        lo = _fp32_to_fp4_nibble(flat[i])
        hi = _fp32_to_fp4_nibble(flat[i + 1])
        packed.append(lo | (hi << 4))
    shape = list(fp32_tensor.shape)
    shape[-1] //= 2
    return torch.tensor(packed, dtype=torch.uint8).reshape(shape)


def _test_mxfp8(mod, variant, M, N, K):
    """Test an MXFP8 variant. Returns 0 on pass/skip, 1 on fail."""
    arch = _get_gpu_arch()
    if arch not in _MXFP_SUPPORTED_ARCHS:
        print(f"  SKIP: {variant} requires {_MXFP_SUPPORTED_ARCHS}, " f"got '{arch}'")
        return 0

    device = torch.device("cuda")
    fp8_dtype = _get_fp8_dtype()

    torch.manual_seed(42)
    # Small integers exactly representable in fp8
    A = torch.randint(-3, 4, (M, K), device=device).float().to(fp8_dtype)
    B = torch.randint(-3, 4, (K, N), device=device).float().to(fp8_dtype)
    C = torch.empty(M, N, device=device, dtype=torch.float32)

    # scale=127 -> 2^0 = 1.0 (no scaling)
    mod.run_mxfp(A, B, C, variant, 127, 127)

    # Reference: standard matmul (C = A @ B, no transpose)
    C_ref = torch.mm(A.float(), B.float())

    atol, rtol = 1e-3, 1e-3
    ok = torch.allclose(C, C_ref, atol=atol, rtol=rtol)
    max_diff = (C - C_ref).abs().max().item()
    if not ok:
        diff_count = (C - C_ref).abs().gt(atol + rtol * C_ref.abs()).sum().item()
        print(
            f"  FAIL: {variant} max_diff={max_diff:.4f}, "
            f"{diff_count} elements outside tol"
        )
        return 1
    print(f"  PASS: {variant}, max_diff={max_diff:.4f}")
    return 0


def _test_mxfp4(mod, variant, M, N, K):
    """Test an MXFP4 variant. Returns 0 on pass/skip, 1 on fail."""
    arch = _get_gpu_arch()
    if arch not in _MXFP_SUPPORTED_ARCHS:
        print(f"  SKIP: {variant} requires {_MXFP_SUPPORTED_ARCHS}, " f"got '{arch}'")
        return 0

    device = torch.device("cuda")

    # Generate random FP4-representable values
    fp4_values = torch.tensor(_FP4_ALL_VALUES, dtype=torch.float32)
    torch.manual_seed(42)
    A_fp32 = fp4_values[torch.randint(0, len(fp4_values), (M, K))]
    B_fp32 = fp4_values[torch.randint(0, len(fp4_values), (K, N))]

    # Pack into fp4 bytes (2 values per byte)
    A_packed = _pack_fp4_tensor(A_fp32).to(device)  # [M, K//2] uint8
    B_packed = _pack_fp4_tensor(B_fp32).to(device)  # [K, N//2] uint8
    C = torch.empty(M, N, device=device, dtype=torch.float32)

    # scale=127 -> 2^0 = 1.0 (no scaling)
    mod.run_mxfp(A_packed, B_packed, C, variant, 127, 127)

    # Reference: standard matmul in fp32
    C_ref = torch.mm(A_fp32.to(device), B_fp32.to(device))

    atol, rtol = 1e-3, 1e-3
    ok = torch.allclose(C, C_ref, atol=atol, rtol=rtol)
    max_diff = (C - C_ref).abs().max().item()
    if not ok:
        diff_count = (C - C_ref).abs().gt(atol + rtol * C_ref.abs()).sum().item()
        print(
            f"  FAIL: {variant} max_diff={max_diff:.4f}, "
            f"{diff_count} elements outside tol"
        )
        return 1
    print(f"  PASS: {variant}, max_diff={max_diff:.4f}")
    return 0


def test_mxfp8_32x32x64(mod):
    """Test MXFP8 32x32x64 fp8*fp8 (gfx950 only)."""
    return _test_mxfp8(mod, "mxfp8_32x32x64", 32, 32, 64)


def test_mxfp8_16x16x128(mod):
    """Test MXFP8 16x16x128 fp8*fp8 (gfx950 only)."""
    return _test_mxfp8(mod, "mxfp8_16x16x128", 16, 16, 128)


def test_mxfp4_32x32x64(mod):
    """Test MXFP4 32x32x64 fp4*fp4 (gfx950 only)."""
    return _test_mxfp4(mod, "mxfp4_32x32x64", 32, 32, 64)


def test_mxfp4_16x16x128(mod):
    """Test MXFP4 16x16x128 fp4*fp4 (gfx950 only)."""
    return _test_mxfp4(mod, "mxfp4_16x16x128", 16, 16, 128)


# -- WMMA Scale tests (gfx1250 only) -----------------------------------------

_WMMA_SCALE_ARCHS = {"gfx1250"}


def _wmma_scale_unavailable(mod, variant, arch):
    """Whether to skip a wmma_scale variant, on either of the two grounds it can be
    absent: the arch has no such instruction, or setup.py left test_wmma_scale.cu out of
    the .so. The second needs checking too -- every launcher here is looked up by name at
    call time, so a missing one raises out of the whole run instead of skipping one test.
    """
    if arch not in _WMMA_SCALE_ARCHS:
        print(f"  SKIP: {variant} requires {_WMMA_SCALE_ARCHS}, got '{arch}'")
        return True
    return _skip_if_missing_symbol(mod, f"run_{variant}", variant)


def _test_wmma_scale_fp8(mod, variant, bx16=False):
    """Test WMMA scale fp8 (16x16x128 f8f6f4). Returns 0 on pass, 1 on fail."""
    arch = _get_gpu_arch()
    if _wmma_scale_unavailable(mod, variant, arch):
        return 0
    M, N, K = 16, 16, 128
    device = torch.device("cuda")
    fp8_dtype = _get_fp8_dtype()
    torch.manual_seed(12345)
    A = torch.randint(-15, 16, (M, K), device=device).float().to(fp8_dtype)
    B = torch.randint(-15, 16, (N, K), device=device).float().to(fp8_dtype)
    C = torch.empty(M, N, device=device, dtype=torch.float32)
    # scale=no-scaling (127 packed)
    if bx16:
        mod.run_wmma_scale_bx16(A, B, C, variant)
    else:
        mod.run_wmma_scale_bx32(A, B, C, variant)
    C_ref = torch.mm(A.float(), B.float().t())
    ok = torch.equal(C, C_ref)
    max_diff = (C - C_ref).abs().max().item()
    if not ok:
        diff_count = (C != C_ref).sum().item()
        print(f"  FAIL: {variant} max_diff={max_diff:.4f}, {diff_count} mismatches")
        return 1
    print(f"  PASS: {variant}, max_diff={max_diff:.4f}")
    return 0


def _test_wmma_scale_fp4(mod, variant, M, N, K, bx16=False):
    """Test WMMA scale fp4. Returns 0 on pass, 1 on fail."""
    arch = _get_gpu_arch()
    if _wmma_scale_unavailable(mod, variant, arch):
        return 0
    device = torch.device("cuda")
    torch.manual_seed(54321)
    # fp4 E2M1 representable: {0, 0.5, 1, 1.5, 2, 3, 4, 6} + negatives
    fp4_vals = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]
    )
    # Generate random indices and pack as fp4x2 bytes
    a_idx = torch.randint(0, 16, (M, K), device="cpu")
    b_idx = torch.randint(0, 16, (N, K), device="cpu")
    a_vals = fp4_vals[a_idx]
    b_vals = fp4_vals[b_idx]
    # Pack fp4 nibbles into bytes
    a_packed = ((a_idx[:, 1::2] << 4) | a_idx[:, 0::2]).to(torch.uint8)
    b_packed = ((b_idx[:, 1::2] << 4) | b_idx[:, 0::2]).to(torch.uint8)
    A = a_packed.to(device)
    B = b_packed.to(device)
    C = torch.empty(M, N, device=device, dtype=torch.float32)
    if bx16:
        mod.run_wmma_scale_bx16(A, B, C, variant)
    else:
        mod.run_wmma_scale_bx32(A, B, C, variant)
    C_ref = torch.mm(a_vals.float(), b_vals.float().t()).to(device)
    ok = torch.equal(C, C_ref)
    max_diff = (C - C_ref).abs().max().item()
    if not ok:
        diff_count = (C != C_ref).sum().item()
        print(f"  FAIL: {variant} max_diff={max_diff:.4f}, {diff_count} mismatches")
        return 1
    print(f"  PASS: {variant}, max_diff={max_diff:.4f}")
    return 0


def _test_tiled_wmma_scale_fp8(mod, variant):
    """Test tiled WMMA scale fp8 via make_tiled_mma (C = A @ B^T)."""
    arch = _get_gpu_arch()
    if _wmma_scale_unavailable(mod, variant, arch):
        return 0
    M, N, K = 16, 16, 128
    device = torch.device("cuda")
    fp8_dtype = _get_fp8_dtype()
    torch.manual_seed(99999)
    A = torch.randint(-15, 16, (M, K), device=device).float().to(fp8_dtype)
    B = torch.randint(-15, 16, (N, K), device=device).float().to(fp8_dtype)
    C = torch.empty(M, N, device=device, dtype=torch.float32)
    mod.run_tiled_wmma_scale(A, B, C, variant)
    C_ref = torch.mm(A.float(), B.float().t())
    ok = torch.equal(C, C_ref)
    max_diff = (C - C_ref).abs().max().item()
    if not ok:
        diff_count = (C != C_ref).sum().item()
        print(f"  FAIL: {variant} max_diff={max_diff:.4f}, {diff_count} mismatches")
        return 1
    print(f"  PASS: {variant}, max_diff={max_diff:.4f}")
    return 0


def test_wmma_scale_16x16x128_fp8_bx32(mod):
    return _test_wmma_scale_fp8(mod, "wmma_scale_16x16x128_fp8_bx32")


def test_wmma_scale16_16x16x128_fp8_bx16(mod):
    return _test_wmma_scale_fp8(mod, "wmma_scale16_16x16x128_fp8_bx16", bx16=True)


def test_wmma_scale_16x16x128_fp4_bx32(mod):
    return _test_wmma_scale_fp4(mod, "wmma_scale_16x16x128_fp4_bx32", 16, 16, 128)


def test_wmma_scale16_16x16x128_fp4_bx16(mod):
    return _test_wmma_scale_fp4(
        mod, "wmma_scale16_16x16x128_fp4_bx16", 16, 16, 128, bx16=True
    )


def test_wmma_scale_32x16x128_fp4_bx32(mod):
    return _test_wmma_scale_fp4(mod, "wmma_scale_32x16x128_fp4_bx32", 32, 16, 128)


def test_wmma_scale16_32x16x128_fp4_bx16(mod):
    return _test_wmma_scale_fp4(
        mod, "wmma_scale16_32x16x128_fp4_bx16", 32, 16, 128, bx16=True
    )


def test_tiled_wmma_scale_16x16x128_fp8(mod):
    return _test_tiled_wmma_scale_fp8(mod, "tiled_wmma_scale_16x16x128_fp8")


def _test_tiled_wmma_scale_fp8_multi(mod, variant, M, N, K):
    """Test tiled WMMA scale fp8 with multiple waves (C = A @ B^T)."""
    arch = _get_gpu_arch()
    if _wmma_scale_unavailable(mod, variant, arch):
        return 0
    device = torch.device("cuda")
    fp8_dtype = _get_fp8_dtype()
    torch.manual_seed(11111)
    A = torch.randint(-15, 16, (M, K), device=device).float().to(fp8_dtype)
    B = torch.randint(-15, 16, (N, K), device=device).float().to(fp8_dtype)
    C = torch.empty(M, N, device=device, dtype=torch.float32)
    mod.run_tiled_wmma_scale(A, B, C, variant)
    C_ref = torch.mm(A.float(), B.float().t())
    ok = torch.equal(C, C_ref)
    max_diff = (C - C_ref).abs().max().item()
    if not ok:
        diff_count = (C != C_ref).sum().item()
        print(
            f"  FAIL: {variant} max_diff={max_diff:.4f}, {diff_count}/{M*N} mismatches"
        )
        return 1
    print(f"  PASS: {variant} ({M}x{N}x{K}), max_diff={max_diff:.4f}")
    return 0


def test_tiled_wmma_scale_fp8_2x2(mod):
    """T_M=2, T_N=2: 4 waves, 32x32 block."""
    return _test_tiled_wmma_scale_fp8_multi(
        mod, "tiled_wmma_scale_16x16x128_fp8_2x2", 32, 32, 128
    )


def test_tiled_wmma_scale_fp8_4x1(mod):
    """T_M=4, T_N=1: 4 waves, 64x16 block."""
    return _test_tiled_wmma_scale_fp8_multi(
        mod, "tiled_wmma_scale_16x16x128_fp8_4x1", 64, 16, 128
    )


# -- WMMA Scale tests with random per-row/col scale values -------------------


def _pack_bx32_scales(exponents):
    """Pack per-lane E8M0 exponents into BX32 int: same byte repeated 4x.
    Returns values as unsigned 32-bit integers to avoid signed overflow."""
    import struct

    result = []
    for e in exponents:
        e = int(e) & 0xFF
        u32 = e | (e << 8) | (e << 16) | (e << 24)
        # Reinterpret as signed int32 for torch
        (i32,) = struct.unpack("i", struct.pack("I", u32))
        result.append(i32)
    return result


def _test_wmma_scale_fp8_with_scaling(mod, variant, bx16=False):
    """Test WMMA scale fp8 with random per-row/col E8M0 scale values."""
    arch = _get_gpu_arch()
    if _wmma_scale_unavailable(mod, variant, arch):
        return 0
    M, N, K = 16, 16, 128
    device = torch.device("cuda")
    fp8_dtype = _get_fp8_dtype()
    torch.manual_seed(77777)

    A = torch.randint(-15, 16, (M, K), device=device).float().to(fp8_dtype)
    B = torch.randint(-15, 16, (N, K), device=device).float().to(fp8_dtype)
    C = torch.empty(M, N, device=device, dtype=torch.float32)

    # Random per-row/col scale exponents in [122..133] (2^-5 to 2^6)
    sa_exps = torch.randint(122, 134, (M,))  # per m-row
    sb_exps = torch.randint(122, 134, (N,))  # per n-col

    # Build per-lane scale arrays (32 lanes: lanes 0-15 = data, 16-31 = k-group1)
    # Scale comes from lanes 0-15 (scale_sel=0), so lanes 16-31 don't matter.
    sa_per_lane = _pack_bx32_scales([sa_exps[lane % 16] for lane in range(32)])
    sb_per_lane = _pack_bx32_scales([sb_exps[lane % 16] for lane in range(32)])

    sa_buf = torch.tensor(sa_per_lane, dtype=torch.int32, device=device)
    sb_buf = torch.tensor(sb_per_lane, dtype=torch.int32, device=device)

    mod.run_wmma_scale_perlane(A, B, C, variant, sa_buf, sb_buf)

    # Reference: C[m][n] = 2^(sa[m]-127) * 2^(sb[n]-127) * dot(A[m,:], B[n,:])
    dot = torch.mm(A.float(), B.float().t())  # on device
    sa_scale = (2.0 ** (sa_exps.float() - 127)).unsqueeze(1).to(device)  # [M,1]
    sb_scale = (2.0 ** (sb_exps.float() - 127)).unsqueeze(0).to(device)  # [1,N]
    C_ref = dot * sa_scale * sb_scale

    ok = torch.equal(C, C_ref)
    max_diff = (C - C_ref).abs().max().item()
    if not ok:
        diff_count = (C != C_ref).sum().item()
        print(f"  FAIL: {variant} max_diff={max_diff:.4f}, {diff_count} mismatches")
        return 1
    print(f"  PASS: {variant}, max_diff={max_diff:.4f}")
    return 0


def test_wmma_scale_16x16x128_fp8_bx32_scaled(mod):
    return _test_wmma_scale_fp8_with_scaling(
        mod, "wmma_scale_16x16x128_fp8_bx32_perlane"
    )


def test_mma_step_k_bf16(mod):
    """Test tiled_mma_adaptor::step_k() for bf16 32x32x128."""
    arch = _get_gpu_arch()
    if arch not in _MFMA_ARCHS_GFX942_GFX950:
        print(
            f"  SKIP: mma_step_k_32x32x128_bf16 requires {_MFMA_ARCHS_GFX942_GFX950}, got '{arch}'"
        )
        return 0

    device = torch.device("cuda")
    torch.manual_seed(12345)
    A = torch.randint(-10, 11, (32, 128), device=device).to(torch.bfloat16)
    B = torch.randint(-10, 11, (32, 128), device=device).to(torch.bfloat16)
    C = torch.empty(32, 32, device=device, dtype=torch.bfloat16)

    mod.run_mma_step_k_bf16(A, B, C)

    C_ref = torch.mm(A.float(), B.float().t()).to(torch.bfloat16)

    atol, rtol = 1e-3, 1e-3
    ok = torch.allclose(C.float(), C_ref.float(), atol=atol, rtol=rtol)
    max_diff = (C.float() - C_ref.float()).abs().max().item()
    if not ok:
        diff_count = (
            (C.float() - C_ref.float())
            .abs()
            .gt(atol + rtol * C_ref.float().abs())
            .sum()
            .item()
        )
        print(
            f"  FAIL: mma_step_k_bf16 max_diff={max_diff:.4f}, "
            f"{diff_count} elements outside tol"
        )
        return 1
    print(f"  PASS: mma_step_k_32x32x128_bf16, max_diff={max_diff:.4f}")
    return 0


def test_vector_add(mod):
    """Test vector addition kernel."""
    n = 1310720
    device = torch.device("cuda")
    dtype = torch.float32

    torch.manual_seed(42)
    A = torch.randn(n, device=device, dtype=dtype)
    B = torch.randn(n, device=device, dtype=dtype)
    Result = torch.empty(n, device=device, dtype=dtype)

    mod.run_vector_add(A, B, Result)

    Ref = A + B

    atol, rtol = 1e-5, 1e-5
    ok = torch.allclose(Result, Ref, atol=atol, rtol=rtol)
    max_diff = (Result - Ref).abs().max().item()
    if not ok:
        diff_count = (Result - Ref).abs().gt(atol + rtol * Ref.abs()).sum().item()
        print(
            f"  FAIL: vector_add max_diff={max_diff:.6e}, "
            f"{diff_count} elements outside tol"
        )
        return 1
    print(f"  PASS: vector_add (n={n}), max_diff={max_diff:.6e}")
    return 0


# Archs where the opus.hpp gfx12 (Navi 44/48 RDNA4) path is active. The kernel
# body in test_opus_gmem_gfx1201.cu is gated by __gfx1201__ / __gfx1200__ --
# on other archs the launcher runs an empty kernel, so we skip the correctness
# check to avoid a misleading failure.
_OPUS_PARSE_GFX1201_ARCHS = {"gfx1201", "gfx1200"}


def test_opus_gmem_gfx1201(mod):
    """Verify opus.hpp parses + opus utilities (make_gmem / .load/.store /
    cast) work on gfx1201. Mirrors the load -> cast<float> -> store pattern
    in sample_kernels.cu. Skips on other archs (kernel body is gfx1201-only)."""
    arch = _get_gpu_arch()
    if arch not in _OPUS_PARSE_GFX1201_ARCHS:
        print(f"  SKIP: opus_gmem_gfx1201 (arch={arch}, gfx1201-only test)")
        return 0

    n = 1310720
    device = torch.device("cuda")
    dtype = torch.float32

    torch.manual_seed(42)
    A = torch.randn(n, device=device, dtype=dtype)
    B = torch.randn(n, device=device, dtype=dtype)
    Result = torch.empty(n, device=device, dtype=dtype)

    mod.run_opus_gmem_gfx1201(A, B, Result)

    Ref = A + B

    atol, rtol = 1e-5, 1e-5
    ok = torch.allclose(Result, Ref, atol=atol, rtol=rtol)
    max_diff = (Result - Ref).abs().max().item()
    if not ok:
        diff_count = (Result - Ref).abs().gt(atol + rtol * Ref.abs()).sum().item()
        print(
            f"  FAIL: opus_gmem_gfx1201 max_diff={max_diff:.6e}, "
            f"{diff_count} elements outside tol"
        )
        return 1
    print(f"  PASS: opus_gmem_gfx1201 (arch={arch}, n={n}), max_diff={max_diff:.6e}")
    return 0


# WMMA tests for gfx1200/gfx1201 (Navi 44/48, RDNA4). Both archs share the
# same gfx12 wmma-128b ISA so the kernel bodies in test_wmma_gfx1201.cu are
# gated by __gfx1201__ / __gfx1200__ -- on other archs the launcher runs an
# empty kernel so we skip the correctness check.
_WMMA_GFX1201_ARCHS = {"gfx1201", "gfx1200"}


def _wmma_gfx1201_tolerances(out_dtype):
    # f32 acc is bit-exact against the FP32 reference matmul; f16/bf16 acc
    # picks up one ULP of rounding error.
    if out_dtype == torch.float32:
        return 5e-2, 1e-2
    if out_dtype == torch.float16:
        return 1e-1, 1e-2
    if out_dtype == torch.bfloat16:
        return 5e-1, 5e-2
    return 1e-2, 1e-2


def _test_wmma_gfx1201_variant(mod, name, runner, in_dtype_a, in_dtype_b, out_dtype):
    """Drive one wmma_gfx1201 variant: build random 16x16 A/B, call the
    WMMA kernel, compare against fp32 torch matmul cast to out_dtype."""
    arch = _get_gpu_arch()
    if arch not in _WMMA_GFX1201_ARCHS:
        print(f"  SKIP: wmma_gfx1201_{name} (arch={arch}, gfx1201-only)")
        return 0

    M = N = K = 16
    device = torch.device("cuda")

    torch.manual_seed(42)
    a_ref = torch.randn(M, K, dtype=torch.float32, device=device) * 2.0
    b_ref = torch.randn(K, N, dtype=torch.float32, device=device) * 2.0
    A = a_ref.to(in_dtype_a)
    B = b_ref.to(in_dtype_b)
    C = torch.zeros(M, N, dtype=out_dtype, device=device)

    Ref = (A.to(torch.float32) @ B.to(torch.float32)).to(out_dtype)

    runner(A, B, C)

    atol, rtol = _wmma_gfx1201_tolerances(out_dtype)
    Cf = C.to(torch.float32)
    Rf = Ref.to(torch.float32)
    ok = torch.allclose(Cf, Rf, atol=atol, rtol=rtol)
    max_diff = (Cf - Rf).abs().max().item()
    if not ok:
        print(f"  FAIL: wmma_gfx1201_{name} max_diff={max_diff:.4e} (atol={atol})")
        return 1
    print(
        f"  PASS: wmma_gfx1201_{name} (in=({in_dtype_a}, {in_dtype_b}), out={out_dtype}, max_diff={max_diff:.4e})"
    )
    return 0


def test_wmma_gfx1201_f32_f16(mod):
    return _test_wmma_gfx1201_variant(
        mod,
        "f32_f16",
        mod.run_wmma_gfx1201_f32_f16,
        torch.float16,
        torch.float16,
        torch.float32,
    )


def test_wmma_gfx1201_f32_bf16(mod):
    return _test_wmma_gfx1201_variant(
        mod,
        "f32_bf16",
        mod.run_wmma_gfx1201_f32_bf16,
        torch.bfloat16,
        torch.bfloat16,
        torch.float32,
    )


def test_wmma_gfx1201_f16_f16(mod):
    return _test_wmma_gfx1201_variant(
        mod,
        "f16_f16",
        mod.run_wmma_gfx1201_f16_f16,
        torch.float16,
        torch.float16,
        torch.float16,
    )


def test_wmma_gfx1201_bf16_bf16(mod):
    return _test_wmma_gfx1201_variant(
        mod,
        "bf16_bf16",
        mod.run_wmma_gfx1201_bf16_bf16,
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
    )


def test_wmma_gfx1201_f32_fp8_fp8(mod):
    return _test_wmma_gfx1201_variant(
        mod,
        "f32_fp8_fp8",
        mod.run_wmma_gfx1201_f32_fp8_fp8,
        torch.float8_e4m3fn,
        torch.float8_e4m3fn,
        torch.float32,
    )


def test_wmma_gfx1201_f32_fp8_bf8(mod):
    return _test_wmma_gfx1201_variant(
        mod,
        "f32_fp8_bf8",
        mod.run_wmma_gfx1201_f32_fp8_bf8,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.float32,
    )


def test_wmma_gfx1201_f32_bf8_fp8(mod):
    return _test_wmma_gfx1201_variant(
        mod,
        "f32_bf8_fp8",
        mod.run_wmma_gfx1201_f32_bf8_fp8,
        torch.float8_e5m2,
        torch.float8_e4m3fn,
        torch.float32,
    )


def test_wmma_gfx1201_f32_bf8_bf8(mod):
    return _test_wmma_gfx1201_variant(
        mod,
        "f32_bf8_bf8",
        mod.run_wmma_gfx1201_f32_bf8_bf8,
        torch.float8_e5m2,
        torch.float8_e5m2,
        torch.float32,
    )


# WMMA wave64 tests for gfx1200/gfx1201 (RDNA4). The _w64_gfx12 builtins
# use 64 lanes with 4 elem/lane instead of wave32's 8 elem/lane.


def _test_wmma_gfx1201_w64_variant(
    mod, name, runner, in_dtype_a, in_dtype_b, out_dtype
):
    arch = _get_gpu_arch()
    if arch not in _WMMA_GFX1201_ARCHS:
        print(f"  SKIP: wmma_gfx1201_w64_{name} (arch={arch}, gfx1201-only)")
        return 0
    if _skip_if_missing_symbol(
        mod, f"run_wmma_gfx1201_w64_{name}", f"wmma_gfx1201_w64_{name}"
    ):
        return 0

    M = N = K = 16
    device = torch.device("cuda")

    torch.manual_seed(42)
    a_ref = torch.randn(M, K, dtype=torch.float32, device=device) * 2.0
    b_ref = torch.randn(K, N, dtype=torch.float32, device=device) * 2.0
    A = a_ref.to(in_dtype_a)
    B = b_ref.to(in_dtype_b)
    C = torch.zeros(M, N, dtype=out_dtype, device=device)

    Ref = (A.to(torch.float32) @ B.to(torch.float32)).to(out_dtype)

    runner(A, B, C)

    atol, rtol = _wmma_gfx1201_tolerances(out_dtype)
    Cf = C.to(torch.float32)
    Rf = Ref.to(torch.float32)
    ok = torch.allclose(Cf, Rf, atol=atol, rtol=rtol)
    max_diff = (Cf - Rf).abs().max().item()
    if not ok:
        print(f"  FAIL: wmma_gfx1201_w64_{name} max_diff={max_diff:.4e} (atol={atol})")
        return 1
    print(
        f"  PASS: wmma_gfx1201_w64_{name} (in=({in_dtype_a}, {in_dtype_b}), out={out_dtype}, max_diff={max_diff:.4e})"
    )
    return 0


def test_wmma_gfx1201_w64_f32_f16(mod):
    return _test_wmma_gfx1201_w64_variant(
        mod,
        "f32_f16",
        mod.run_wmma_gfx1201_w64_f32_f16,
        torch.float16,
        torch.float16,
        torch.float32,
    )


def test_wmma_gfx1201_w64_f32_bf16(mod):
    return _test_wmma_gfx1201_w64_variant(
        mod,
        "f32_bf16",
        mod.run_wmma_gfx1201_w64_f32_bf16,
        torch.bfloat16,
        torch.bfloat16,
        torch.float32,
    )


def test_wmma_gfx1201_w64_f16_f16(mod):
    return _test_wmma_gfx1201_w64_variant(
        mod,
        "f16_f16",
        mod.run_wmma_gfx1201_w64_f16_f16,
        torch.float16,
        torch.float16,
        torch.float16,
    )


def test_wmma_gfx1201_w64_bf16_bf16(mod):
    return _test_wmma_gfx1201_w64_variant(
        mod,
        "bf16_bf16",
        mod.run_wmma_gfx1201_w64_bf16_bf16,
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
    )


# Tiled WMMA tests for gfx1200/gfx1201: make_tiled_mma + partition_layout + gmem (C = A @ B^T).


def _test_wmma_gfx1201_tiled_variant(mod, name, runner, in_dtype, out_dtype):
    arch = _get_gpu_arch()
    if arch not in _WMMA_GFX1201_ARCHS:
        print(f"  SKIP: wmma_gfx1201_tiled_{name} (arch={arch}, gfx1201-only)")
        return 0
    if _skip_if_missing_symbol(
        mod, f"run_wmma_gfx1201_tiled_{name}", f"wmma_gfx1201_tiled_{name}"
    ):
        return 0

    M = N = K = 16
    device = torch.device("cuda")
    torch.manual_seed(42)
    A = torch.randn(M, K, dtype=torch.float32, device=device) * 2.0
    B = torch.randn(N, K, dtype=torch.float32, device=device) * 2.0
    a = A.to(in_dtype)
    b = B.to(in_dtype)
    C = torch.zeros(M, N, dtype=out_dtype, device=device)
    Ref = (a.to(torch.float32) @ b.to(torch.float32).t()).to(out_dtype)

    runner(a, b, C)

    atol, rtol = _wmma_gfx1201_tolerances(out_dtype)
    ok = torch.allclose(C.float(), Ref.float(), atol=atol, rtol=rtol)
    max_diff = (C.float() - Ref.float()).abs().max().item()
    if not ok:
        print(
            f"  FAIL: wmma_gfx1201_tiled_{name} max_diff={max_diff:.4e} (atol={atol})"
        )
        return 1
    print(
        f"  PASS: wmma_gfx1201_tiled_{name} (in={in_dtype}, out={out_dtype}, max_diff={max_diff:.4e})"
    )
    return 0


def test_wmma_gfx1201_tiled_f32_f16(mod):
    return _test_wmma_gfx1201_tiled_variant(
        mod,
        "f32_f16",
        mod.run_wmma_gfx1201_tiled_f32_f16,
        torch.float16,
        torch.float32,
    )


def test_wmma_gfx1201_tiled_f32_bf16(mod):
    return _test_wmma_gfx1201_tiled_variant(
        mod,
        "f32_bf16",
        mod.run_wmma_gfx1201_tiled_f32_bf16,
        torch.bfloat16,
        torch.float32,
    )


def test_async_load(mod):
    """Test async_load: copy data through LDS and verify integrity."""
    if _skip_if_missing_symbol(mod, "run_async_load", "async_load"):
        return 0
    # n should be a multiple of BLOCK_SIZE (256)
    n = 1048576  # 1M elements
    device = torch.device("cuda")
    dtype = torch.float32

    torch.manual_seed(99)
    Src = torch.randn(n, device=device, dtype=dtype)
    Dst = torch.empty(n, device=device, dtype=dtype)

    mod.run_async_load(Src, Dst)

    # Output should be bit-identical to input (float copy, no arithmetic)
    ok = torch.equal(Src, Dst)
    if not ok:
        diff = (Src - Dst).abs()
        max_diff = diff.max().item()
        diff_count = diff.gt(0).sum().item()
        print(
            f"  FAIL: async_load max_diff={max_diff:.6e}, "
            f"{diff_count}/{n} elements differ"
        )
        return 1
    print(f"  PASS: async_load (n={n}), bit-exact copy")
    return 0


# Sentinel that the i_os kernel pre-fills into LDS; must match
# ASYNC_LOAD_IOS_SENTINEL in test_async_load.cu.
_ASYNC_LOAD_IOS_SENTINEL = -123456.0


def _test_async_load_ioffset_one(mod, ios_bytes):
    """Validate that a non-zero compile-time i_os shifts BOTH ends of the
    async copy (source read AND LDS destination write), as documented in
    opus.hpp gmem::_async_load.
    """
    if _skip_if_missing_symbol(
        mod, "run_async_load_ioffset", f"async_load_ioffset(i_os={ios_bytes})"
    ):
        return 0

    BLOCK_SIZE = 256
    ios_elems = ios_bytes // 4  # float32
    lds_size = BLOCK_SIZE + ios_elems
    device = torch.device("cuda")

    torch.manual_seed(99 + ios_bytes)
    Src = torch.randn(lds_size, device=device, dtype=torch.float32)
    Dst = torch.full((lds_size,), 7777.0, device=device, dtype=torch.float32)

    mod.run_async_load_ioffset(Src, Dst, ios_bytes)

    ref = Src.clone()
    ref[:ios_elems] = _ASYNC_LOAD_IOS_SENTINEL

    ok = torch.equal(Dst, ref)
    if not ok:
        # Diagnose which end failed for a clearer message.
        sentinel_ok = torch.equal(
            Dst[:ios_elems],
            torch.full((ios_elems,), _ASYNC_LOAD_IOS_SENTINEL, device=device),
        )
        data_ok = torch.equal(Dst[ios_elems:], Src[ios_elems:])
        reason = []
        if not sentinel_ok:
            reason.append("LDS dest not shifted (sentinel region clobbered)")
        if not data_ok:
            reason.append("source not shifted (data region mismatch)")
        max_diff = (Dst - ref).abs().max().item()
        print(
            f"  FAIL: async_load_ioffset(i_os={ios_bytes}) max_diff={max_diff:.4e}; "
            f"{'; '.join(reason) or 'unexpected mismatch'}"
        )
        return 1
    print(f"  PASS: async_load_ioffset(i_os={ios_bytes}), both ends shifted")
    return 0


def test_async_load_ioffset(mod):
    """i_os boundary values: 32 bytes (small) and 4092 bytes (= 1023 floats,
    the dword-aligned max within the CDNA 12-bit OFFSET range [0,4095], valid
    on every arch's per-arch static_assert)."""
    rc = 0
    rc += _test_async_load_ioffset_one(mod, 32)
    rc += _test_async_load_ioffset_one(mod, 4092)
    return rc


def test_tr_load_f16(mod):
    """16x32 row-major fp16 -> LDS -> tr_load -> MFMA B layout store; expect 32x16 = input.T."""
    arch = _get_gpu_arch()
    if arch not in _TR_LOAD_ARCHS_GFX950:
        print(f"  SKIP: tr_load_f16 requires {_TR_LOAD_ARCHS_GFX950}, got '{arch}'")
        return 0

    device = torch.device("cuda")
    torch.manual_seed(42)
    inp = torch.randn(16, 32, device=device, dtype=torch.float16)
    out = torch.empty(32, 16, device=device, dtype=torch.float16)
    ref = inp.t().contiguous()

    mod.run_tr_load_f16(inp, out)

    ok = torch.equal(out, ref)
    max_diff = (out.float() - ref.float()).abs().max().item()
    if not ok:
        diff_count = (out != ref).sum().item()
        print(f"  FAIL: tr_load_f16 max_diff={max_diff:.4f}, {diff_count} mismatches")
        return 1
    print(f"  PASS: tr_load_f16 16x32 -> 32x16, max_diff={max_diff:.4f}")
    return 0


def test_dtype_convert_fp32_bf16(mod):
    """Test FP32 -> BF16 -> FP32 round-trip via OPUS cast (RNE on all archs).

    The kernel uses round-to-nearest-even for FP32->BF16 on every architecture:
      - gfx942: opus::cast<bf16_t>(val, 0_I) -- explicit RNE via 2nd parameter
      - gfx950: opus::cast<bf16_t>(val)       -- hardware default is RNE
    PyTorch .to(bfloat16) also uses RNE, so we compare against that directly.
    """
    n = 1048576  # 1M elements
    device = torch.device("cuda")

    torch.manual_seed(200)
    In = torch.randn(n, device=device, dtype=torch.float32)
    Out = torch.empty(n, device=device, dtype=torch.float32)

    mod.run_dtype_convert(In, Out, "fp32_bf16")

    # Both gfx942 (with 0_I) and gfx950 (native) use RNE,
    # which matches PyTorch's .to(bfloat16).
    Ref = In.to(torch.bfloat16).to(torch.float32)

    ok = torch.equal(Out, Ref)
    if not ok:
        diff = (Out - Ref).abs()
        max_diff = diff.max().item()
        diff_count = diff.gt(0).sum().item()
        print(
            f"  FAIL: dtype_convert fp32<->bf16 max_diff={max_diff:.6e}, "
            f"{diff_count}/{n} elements differ"
        )
        return 1
    print(f"  PASS: dtype_convert fp32<->bf16 (n={n}), bit-exact")
    return 0


def _check_fp32_bf16_bits(mod, variant, cases):
    """Run an FP32 -> raw BF16 bit-pattern kernel and verify exact 16-bit outputs."""
    device = torch.device("cuda")
    in_bits = [bits for bits, _ in cases]
    exp_bits = [exp for _, exp in cases]
    in_i32 = [b if b < 0x80000000 else b - 0x100000000 for b in in_bits]

    In = torch.tensor(in_i32, device=device, dtype=torch.int32).view(torch.float32)
    Out = torch.empty(len(cases), device=device, dtype=torch.int16)

    mod.run_dtype_convert(In, Out, variant)

    got_bits = [x & 0xFFFF for x in Out.cpu().tolist()]
    mismatches = [
        f"idx={i} in=0x{in_bits[i]:08x}: got=0x{got:04x} expected=0x{exp:04x}"
        for i, (got, exp) in enumerate(zip(got_bits, exp_bits))
        if got != exp
    ]
    if mismatches:
        print(f"  FAIL: dtype_convert {variant}: " + ", ".join(mismatches[:4]))
        return 1
    print(f"  PASS: dtype_convert {variant} (n={len(cases)}), bit-exact")
    return 0


def test_dtype_convert_fp32_bf16_rm1(mod):
    """Pin exact BF16 bits for fp32_to_bf16 rm=1 (truncate_with_nan)."""
    cases = [
        (0x00000000, 0x0000),  # +0.0f
        (0x80000000, 0x8000),  # -0.0f
        (0x3F800000, 0x3F80),  # 1.0f
        (0xBF800000, 0xBF80),  # -1.0f
        (0x3F808000, 0x3F80),  # rounding tie (even LSB)
        (0x3F818000, 0x3F81),  # rounding tie (odd LSB, truncates)
        (0x3F808001, 0x3F80),  # just above midpoint (truncates)
        (0xBF818000, 0xBF81),  # negative rounding tie (odd LSB, truncates)
        (0x00400000, 0x0040),  # subnormal 2^-127
        (0x00018000, 0x0001),  # subnormal rounding tie (truncates)
        (0x00007FFF, 0x0000),  # tiny subnormal
        (0x7F800000, 0x7F80),  # +Inf
        (0xFF800000, 0xFF80),  # -Inf
        (0x7FC00000, 0x7FC0),  # quiet NaN
        (0x7F800001, 0x7F81),  # signaling NaN with low bits only (preserved)
        (0xFF800001, 0xFF81),  # negative signaling NaN with low bits only
        (0x7FFF0000, 0x7FFF),  # canonical NaN
    ]
    return _check_fp32_bf16_bits(mod, "fp32_bf16_rm1", cases)


def test_dtype_convert_fp32_bf16_rm3(mod):
    """Pin exact BF16 bits for fp32_to_bf16 rm=3 (fp32_to_bf16_rtn_asm)."""
    arch = _get_gpu_arch()
    if arch not in _MFMA_ARCHS_GFX942_GFX950:
        print(
            "  SKIP: dtype_convert fp32_bf16_rm3 requires "
            f"{_MFMA_ARCHS_GFX942_GFX950}, got '{arch}'"
        )
        return 0

    cases = [
        (0x00000000, 0x0000),  # +0.0f
        (0x80000000, 0x8000),  # -0.0f
        (0x3F800000, 0x3F80),  # 1.0f
        (0xBF800000, 0xBF80),  # -1.0f
        (0x3F808000, 0x3F80),  # rounding tie (even LSB -> round to even)
        (0x3F818000, 0x3F82),  # rounding tie (odd LSB -> round to even)
        (0x3F808001, 0x3F81),  # just above midpoint -> round up
        (0xBF818000, 0xBF82),  # negative rounding tie (odd LSB -> round to even)
        (0x00400000, 0x0040),  # subnormal 2^-127
        (0x00018000, 0x0002),  # subnormal rounding tie (odd LSB -> round to even)
        (0x00007FFF, 0x0000),  # tiny subnormal (also matches round_bias)
        (0x7F800000, 0x7F80),  # +Inf
        (0xFF800000, 0xFF80),  # -Inf
        (0x7FC00000, 0x7FFF),  # quiet NaN -> canonical 0x7fff
        (0x7F800001, 0x7FFF),  # signaling NaN -> canonical 0x7fff
        (0xFF800001, 0x7FFF),  # negative signaling NaN -> canonical 0x7fff
        (0x7FFF0000, 0x7FFF),  # NaN matching f32_nan constant -> 0x7fff
    ]
    return _check_fp32_bf16_bits(mod, "fp32_bf16_rm3", cases)


def test_dtype_convert_fp32_fp16(mod):
    """Test FP32 -> FP16 -> FP32 round-trip via OPUS cast."""
    n = 1048576  # 1M elements
    device = torch.device("cuda")

    torch.manual_seed(201)
    # Use a smaller range to stay within fp16 representable values
    In = torch.randn(n, device=device, dtype=torch.float32)
    Out = torch.empty(n, device=device, dtype=torch.float32)

    mod.run_dtype_convert(In, Out, "fp32_fp16")

    # Reference: PyTorch fp32 -> fp16 -> fp32 round-trip
    Ref = In.to(torch.float16).to(torch.float32)

    atol, rtol = 1e-4, 1e-4
    ok = torch.allclose(Out, Ref, atol=atol, rtol=rtol)
    max_diff = (Out - Ref).abs().max().item()
    if not ok:
        diff_count = (Out - Ref).abs().gt(atol + rtol * Ref.abs()).sum().item()
        print(
            f"  FAIL: dtype_convert fp32<->fp16 max_diff={max_diff:.6e}, "
            f"{diff_count}/{n} elements outside tol"
        )
        return 1
    print(f"  PASS: dtype_convert fp32<->fp16 (n={n}), max_diff={max_diff:.6e}")
    return 0


def test_dtype_convert_fp32_bf16_vec4(mod):
    """Test vectorized FP32x4 -> BF16x4 -> FP32x4 round-trip via opus::cast<bf16_t>(fp32x4_t).

    Exercises the generic vectorized cast() entry point (element-wise bf16 conversion
    applied to a 4-wide vector), unlike the scalar test which converts one element at a time.
    """
    n = 1048576
    device = torch.device("cuda")

    torch.manual_seed(210)
    In = torch.randn(n, device=device, dtype=torch.float32)
    Out = torch.empty(n, device=device, dtype=torch.float32)

    mod.run_dtype_convert(In, Out, "fp32_bf16_vec4")

    Ref = In.to(torch.bfloat16).to(torch.float32)

    ok = torch.equal(Out, Ref)
    if not ok:
        diff = (Out - Ref).abs()
        max_diff = diff.max().item()
        diff_count = diff.gt(0).sum().item()
        print(
            f"  FAIL: dtype_convert fp32<->bf16 vec4 max_diff={max_diff:.6e}, "
            f"{diff_count}/{n} elements differ"
        )
        return 1
    print(f"  PASS: dtype_convert fp32<->bf16 vec4 (n={n}), bit-exact")
    return 0


def test_dtype_convert_fp32_fp16_vec4(mod):
    """Test vectorized FP32x4 -> FP16x4 -> FP32x4 round-trip via opus::cast<fp16_t>(fp32x4_t).

    Exercises the generic vectorized cast() entry point for fp16.
    """
    n = 1048576
    device = torch.device("cuda")

    torch.manual_seed(211)
    In = torch.randn(n, device=device, dtype=torch.float32)
    Out = torch.empty(n, device=device, dtype=torch.float32)

    mod.run_dtype_convert(In, Out, "fp32_fp16_vec4")

    Ref = In.to(torch.float16).to(torch.float32)

    atol, rtol = 1e-4, 1e-4
    ok = torch.allclose(Out, Ref, atol=atol, rtol=rtol)
    max_diff = (Out - Ref).abs().max().item()
    if not ok:
        diff_count = (Out - Ref).abs().gt(atol + rtol * Ref.abs()).sum().item()
        print(
            f"  FAIL: dtype_convert fp32<->fp16 vec4 max_diff={max_diff:.6e}, "
            f"{diff_count}/{n} elements outside tol"
        )
        return 1
    print(f"  PASS: dtype_convert fp32<->fp16 vec4 (n={n}), max_diff={max_diff:.6e}")
    return 0


_FP8_SUPPORTED_ARCHS = {"gfx942", "gfx950", "gfx1250"}
_FP4_SUPPORTED_ARCHS = {"gfx950", "gfx1250"}


def test_dtype_convert_fp32_fp8_scalar(mod):
    """Test scalar FP32 -> FP8 (e4m3) -> FP32 round-trip via opus::cast (one element per thread)."""
    arch = _get_gpu_arch()
    if arch not in _FP8_SUPPORTED_ARCHS:
        print(
            f"  SKIP: dtype_convert fp32<->fp8 scalar requires {_FP8_SUPPORTED_ARCHS}, got '{arch}'"
        )
        return 0

    n = 1048576
    device = torch.device("cuda")

    torch.manual_seed(220)
    In = torch.randn(n, device=device, dtype=torch.float32) * 2.0
    Out = torch.empty(n, device=device, dtype=torch.float32)

    mod.run_dtype_convert(In, Out, "fp32_fp8_scalar")

    fp8_dtype = _get_fp8_dtype()
    Ref = In.to(fp8_dtype).to(torch.float32)

    atol, rtol = 0.5, 0.25
    ok = torch.allclose(Out, Ref, atol=atol, rtol=rtol)
    max_diff = (Out - Ref).abs().max().item()
    if not ok:
        diff_count = (Out - Ref).abs().gt(atol + rtol * Ref.abs()).sum().item()
        print(
            f"  FAIL: dtype_convert fp32<->fp8 scalar max_diff={max_diff:.6e}, "
            f"{diff_count}/{n} elements outside tol"
        )
        return 1
    print(f"  PASS: dtype_convert fp32<->fp8 scalar (n={n}), max_diff={max_diff:.6e}")
    return 0


def test_dtype_convert_fp32_fp8(mod):
    """Test FP32 -> FP8 (e4m3) -> FP32 round-trip via OPUS packed cast."""
    arch = _get_gpu_arch()
    if arch not in _FP8_SUPPORTED_ARCHS:
        print(
            f"  SKIP: dtype_convert fp32<->fp8 requires {_FP8_SUPPORTED_ARCHS}, got '{arch}'"
        )
        return 0

    # n must be a multiple of BLOCK_SIZE * 4 = 1024
    n = 1048576  # 1M elements
    device = torch.device("cuda")

    torch.manual_seed(202)
    # FP8 e4m3 range is approx [-448, 448]; keep values small to avoid overflow
    In = torch.randn(n, device=device, dtype=torch.float32) * 2.0
    Out = torch.empty(n, device=device, dtype=torch.float32)

    mod.run_dtype_convert(In, Out, "fp32_fp8")

    # Reference: PyTorch fp32 -> fp8 -> fp32 round-trip (arch-dependent dtype)
    fp8_dtype = _get_fp8_dtype()
    Ref = In.to(fp8_dtype).to(torch.float32)

    # FP8 has low precision (3 mantissa bits) so tolerance is larger
    atol, rtol = 0.5, 0.25
    ok = torch.allclose(Out, Ref, atol=atol, rtol=rtol)
    max_diff = (Out - Ref).abs().max().item()
    if not ok:
        diff_count = (Out - Ref).abs().gt(atol + rtol * Ref.abs()).sum().item()
        print(
            f"  FAIL: dtype_convert fp32<->fp8 max_diff={max_diff:.6e}, "
            f"{diff_count}/{n} elements outside tol"
        )
        return 1
    print(f"  PASS: dtype_convert fp32<->fp8 (n={n}), max_diff={max_diff:.6e}")
    return 0


def test_dtype_convert_fp32_fp4(mod):
    """Test FP32 -> FP4 (e2m1) -> FP32 round-trip via OPUS packed cast (gfx950 only)."""
    arch = _get_gpu_arch()
    if arch not in _FP4_SUPPORTED_ARCHS:
        print(
            f"  SKIP: dtype_convert fp32<->fp4 requires {_FP4_SUPPORTED_ARCHS}, got '{arch}'"
        )
        return 0

    # n must be a multiple of BLOCK_SIZE * 8 = 2048
    n = 1048576  # 1M elements
    device = torch.device("cuda")

    # FP4 E2M1 representable values (with scale=1.0):
    #   +-{0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    # Use exactly representable values so the round-trip is bit-exact.
    fp4_values = torch.tensor(
        [
            -6.0,
            -4.0,
            -3.0,
            -2.0,
            -1.5,
            -1.0,
            -0.5,
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
        ],
        dtype=torch.float32,
    )

    torch.manual_seed(203)
    indices = torch.randint(0, len(fp4_values), (n,))
    In = fp4_values[indices].to(device=device)
    Out = torch.empty(n, device=device, dtype=torch.float32)

    mod.run_dtype_convert(In, Out, "fp32_fp4")

    # Reference: input values are exactly representable in FP4,
    # so the round-trip should be bit-exact.
    Ref = In

    ok = torch.equal(Out, Ref)
    if not ok:
        diff = (Out - Ref).abs()
        max_diff = diff.max().item()
        diff_count = diff.gt(0).sum().item()
        print(
            f"  FAIL: dtype_convert fp32<->fp4 max_diff={max_diff:.6e}, "
            f"{diff_count}/{n} elements differ"
        )
        return 1
    print(f"  PASS: dtype_convert fp32<->fp4 (n={n}), bit-exact")
    return 0


def test_dtype_convert_fp32_fp8_x2(mod):
    """Test FP32x2 -> FP8x2 -> FP32x2 round-trip via opus::cast packed x2."""
    arch = _get_gpu_arch()
    if arch not in _FP8_SUPPORTED_ARCHS:
        print(
            f"  SKIP: dtype_convert fp32<->fp8 x2 requires {_FP8_SUPPORTED_ARCHS}, got '{arch}'"
        )
        return 0

    n = 1048576
    device = torch.device("cuda")

    torch.manual_seed(212)
    In = torch.randn(n, device=device, dtype=torch.float32) * 2.0
    Out = torch.empty(n, device=device, dtype=torch.float32)

    mod.run_dtype_convert(In, Out, "fp32_fp8_x2")

    fp8_dtype = _get_fp8_dtype()
    Ref = In.to(fp8_dtype).to(torch.float32)

    atol, rtol = 0.5, 0.25
    ok = torch.allclose(Out, Ref, atol=atol, rtol=rtol)
    max_diff = (Out - Ref).abs().max().item()
    if not ok:
        diff_count = (Out - Ref).abs().gt(atol + rtol * Ref.abs()).sum().item()
        print(
            f"  FAIL: dtype_convert fp32<->fp8 x2 max_diff={max_diff:.6e}, "
            f"{diff_count}/{n} elements outside tol"
        )
        return 1
    print(f"  PASS: dtype_convert fp32<->fp8 x2 (n={n}), max_diff={max_diff:.6e}")
    return 0


def test_dtype_convert_fp32_fp8_vec8(mod):
    """Test FP32x8 -> FP8(auto-fold 2x x4) -> FP32x8 round-trip.

    Exercises the generic vectorized cast() auto-folding path for fp8 with 8-wide input.
    """
    arch = _get_gpu_arch()
    if arch not in _FP8_SUPPORTED_ARCHS:
        print(
            f"  SKIP: dtype_convert fp32<->fp8 vec8 requires {_FP8_SUPPORTED_ARCHS}, got '{arch}'"
        )
        return 0

    n = 1048576
    device = torch.device("cuda")

    torch.manual_seed(213)
    In = torch.randn(n, device=device, dtype=torch.float32) * 2.0
    Out = torch.empty(n, device=device, dtype=torch.float32)

    mod.run_dtype_convert(In, Out, "fp32_fp8_vec8")

    fp8_dtype = _get_fp8_dtype()
    Ref = In.to(fp8_dtype).to(torch.float32)

    atol, rtol = 0.5, 0.25
    ok = torch.allclose(Out, Ref, atol=atol, rtol=rtol)
    max_diff = (Out - Ref).abs().max().item()
    if not ok:
        diff_count = (Out - Ref).abs().gt(atol + rtol * Ref.abs()).sum().item()
        print(
            f"  FAIL: dtype_convert fp32<->fp8 vec8 max_diff={max_diff:.6e}, "
            f"{diff_count}/{n} elements outside tol"
        )
        return 1
    print(f"  PASS: dtype_convert fp32<->fp8 vec8 (n={n}), max_diff={max_diff:.6e}")
    return 0


def test_dtype_convert_fp32_fp4_x2(mod):
    """Test FP32x2 -> FP4(x2) -> FP32x2 round-trip via opus::cast packed x2 (gfx950 only)."""
    arch = _get_gpu_arch()
    if arch not in _FP4_SUPPORTED_ARCHS:
        print(
            f"  SKIP: dtype_convert fp32<->fp4 x2 requires {_FP4_SUPPORTED_ARCHS}, got '{arch}'"
        )
        return 0

    n = 1048576
    device = torch.device("cuda")
    fp4_values = torch.tensor(
        [
            -6.0,
            -4.0,
            -3.0,
            -2.0,
            -1.5,
            -1.0,
            -0.5,
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
        ],
        dtype=torch.float32,
    )
    torch.manual_seed(214)
    indices = torch.randint(0, len(fp4_values), (n,))
    In = fp4_values[indices].to(device=device)
    Out = torch.empty(n, device=device, dtype=torch.float32)

    mod.run_dtype_convert(In, Out, "fp32_fp4_x2")

    Ref = In
    ok = torch.equal(Out, Ref)
    if not ok:
        diff = (Out - Ref).abs()
        max_diff = diff.max().item()
        diff_count = diff.gt(0).sum().item()
        print(
            f"  FAIL: dtype_convert fp32<->fp4 x2 max_diff={max_diff:.6e}, "
            f"{diff_count}/{n} elements differ"
        )
        return 1
    print(f"  PASS: dtype_convert fp32<->fp4 x2 (n={n}), bit-exact")
    return 0


def test_dtype_convert_fp32_fp4_x4(mod):
    """Test FP32x4 -> FP4(x4) -> FP32x4 round-trip via opus::cast packed x4 (gfx950 only)."""
    arch = _get_gpu_arch()
    if arch not in _FP4_SUPPORTED_ARCHS:
        print(
            f"  SKIP: dtype_convert fp32<->fp4 x4 requires {_FP4_SUPPORTED_ARCHS}, got '{arch}'"
        )
        return 0

    n = 1048576
    device = torch.device("cuda")
    fp4_values = torch.tensor(
        [
            -6.0,
            -4.0,
            -3.0,
            -2.0,
            -1.5,
            -1.0,
            -0.5,
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
        ],
        dtype=torch.float32,
    )
    torch.manual_seed(215)
    indices = torch.randint(0, len(fp4_values), (n,))
    In = fp4_values[indices].to(device=device)
    Out = torch.empty(n, device=device, dtype=torch.float32)

    mod.run_dtype_convert(In, Out, "fp32_fp4_x4")

    Ref = In
    ok = torch.equal(Out, Ref)
    if not ok:
        diff = (Out - Ref).abs()
        max_diff = diff.max().item()
        diff_count = diff.gt(0).sum().item()
        print(
            f"  FAIL: dtype_convert fp32<->fp4 x4 max_diff={max_diff:.6e}, "
            f"{diff_count}/{n} elements differ"
        )
        return 1
    print(f"  PASS: dtype_convert fp32<->fp4 x4 (n={n}), bit-exact")
    return 0


# ---------------------------------------------------------------------------
# Predicated load/store and free function API tests (all GPUs)
# ---------------------------------------------------------------------------


def test_predicated_copy(mod):
    """Test gmem load_if/store_if via free function wrappers (boundary predicate)."""
    if _skip_if_missing_symbol(mod, "run_predicated_copy", "predicated_copy"):
        return 0
    # Use n not aligned to block*4 to create a partial boundary condition
    n = 1001
    BLOCK_SIZE = 256
    ELEMS = 4
    total_threads = (n + ELEMS - 1) // ELEMS
    n_padded = ((total_threads + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE * ELEMS

    device = torch.device("cuda")

    torch.manual_seed(42)
    Src = torch.randn(n, device=device, dtype=torch.float32)
    Dst = torch.full((n_padded,), -1.0, device=device, dtype=torch.float32)

    mod.run_predicated_copy(Src, Dst)

    # In-bounds elements should match source
    ok_data = torch.equal(Dst[:n], Src)
    # Out-of-bounds elements should be untouched (sentinel = -1.0)
    ok_sentinel = torch.equal(Dst[n:], torch.full((n_padded - n,), -1.0, device=device))

    if not ok_data or not ok_sentinel:
        if not ok_data:
            diff = (Dst[:n] - Src).abs()
            print(
                f"  FAIL: predicated_copy data mismatch, "
                f"max_diff={diff.max().item():.6e}, "
                f"{diff.gt(0).sum().item()}/{n} elements differ"
            )
        if not ok_sentinel:
            bad = (Dst[n:] != -1.0).sum().item()
            print(
                f"  FAIL: predicated_copy sentinel corrupted, "
                f"{bad}/{n_padded - n} sentinel elements modified"
            )
        return 1
    print(f"  PASS: predicated_copy (n={n}), bit-exact with boundary predicate")
    return 0


def test_predicated_copy_2d(mod):
    """Test 2D predicated load_if/store_if with multi-index predicate (i_row, i_col).

    Catches bugs where _if methods pass flat index instead of multi-index to predicates.
    Uses a 2D layout with row/col boundary checking -- the predicate receives (i_row, i_col)
    and uses them to check bounds, which would fail if given a single flat index.
    """
    if _skip_if_missing_symbol(mod, "run_predicated_copy_2d", "predicated_copy_2d"):
        return 0
    ROWS = 4  # issue space rows per workgroup
    COLS = 4  # issue space cols per thread
    BLOCK_SIZE = 256  # threads per block
    stride = BLOCK_SIZE * COLS  # row stride in elements

    # Actual data: slightly smaller than full tile to trigger boundary predicate
    actual_rows = 6  # < ROWS * num_blocks for last block
    actual_cols = BLOCK_SIZE * COLS - 3  # not aligned, last few cols should be masked
    total_rows = ((actual_rows + ROWS - 1) // ROWS) * ROWS  # padded to full tiles
    total_elems = total_rows * stride

    device = torch.device("cuda")
    torch.manual_seed(123)
    Src = torch.randn(total_elems, device=device, dtype=torch.float32)
    Dst = torch.full((total_elems,), -1.0, device=device, dtype=torch.float32)

    mod.run_predicated_copy_2d(Src, Dst, actual_rows, actual_cols, total_rows, stride)

    # Build expected: copy only elements where row < actual_rows AND col < actual_cols
    Expected = torch.full((total_elems,), -1.0, device=device, dtype=torch.float32)
    for r in range(actual_rows):
        for c in range(actual_cols):
            Expected[r * stride + c] = Src[r * stride + c]

    ok = torch.equal(Dst, Expected)
    if not ok:
        diff = (Dst - Expected).abs()
        n_diff = diff.gt(0).sum().item()
        print(
            f"  FAIL: predicated_copy_2d mismatch, {n_diff}/{total_elems} elements differ, max_diff={diff.max().item():.6e}"
        )
        return 1
    print(
        f"  PASS: predicated_copy_2d ({actual_rows}x{actual_cols}), 2D multi-index predicate"
    )
    return 0


def test_free_func_vector_add(mod):
    """Test opus::load / opus::store free function wrappers (vector add)."""
    if _skip_if_missing_symbol(mod, "run_free_func_add", "free_func_vector_add"):
        return 0
    n = 1310720  # same as regular vector_add test
    device = torch.device("cuda")
    dtype = torch.float32

    torch.manual_seed(99)
    A = torch.randn(n, device=device, dtype=dtype)
    B = torch.randn(n, device=device, dtype=dtype)
    Result = torch.empty(n, device=device, dtype=dtype)

    mod.run_free_func_add(A, B, Result)

    Ref = A + B

    atol, rtol = 1e-5, 1e-5
    ok = torch.allclose(Result, Ref, atol=atol, rtol=rtol)
    max_diff = (Result - Ref).abs().max().item()
    if not ok:
        diff_count = (Result - Ref).abs().gt(atol + rtol * Ref.abs()).sum().item()
        print(
            f"  FAIL: free_func_vector_add max_diff={max_diff:.6e}, "
            f"{diff_count} elements outside tol"
        )
        return 1
    print(f"  PASS: free_func_vector_add (n={n}), max_diff={max_diff:.6e}")
    return 0


def test_predicated_async_load(mod):
    """Test gmem async_load_if via free function wrapper (boundary predicate)."""
    if _skip_if_missing_symbol(
        mod, "run_predicated_async_load", "predicated_async_load"
    ):
        return 0
    n = 1001
    BLOCK_SIZE = 256
    n_padded = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE  # 1024

    device = torch.device("cuda")

    torch.manual_seed(77)
    Src = torch.randn(n, device=device, dtype=torch.float32)
    Dst = torch.full((n_padded,), -1.0, device=device, dtype=torch.float32)

    mod.run_predicated_async_load(Src, Dst, n_padded)

    # In-bounds: should match source
    ok_data = torch.equal(Dst[:n], Src)
    # Out-of-bounds: async_load_if zero-fills smem, so dst[n:] should be 0.0
    ok_zeros = torch.equal(Dst[n:], torch.zeros(n_padded - n, device=device))

    if not ok_data or not ok_zeros:
        if not ok_data:
            diff = (Dst[:n] - Src).abs()
            print(
                f"  FAIL: predicated_async_load data mismatch, "
                f"max_diff={diff.max().item():.6e}, "
                f"{diff.gt(0).sum().item()}/{n} elements differ"
            )
        if not ok_zeros:
            bad = (Dst[n:] != 0.0).sum().item()
            print(
                f"  FAIL: predicated_async_load OOB not zeroed, "
                f"{bad}/{n_padded - n} elements non-zero"
            )
        return 1
    print(f"  PASS: predicated_async_load (n={n}), bit-exact with boundary predicate")
    return 0


# ---------------------------------------------------------------------------
# mdiv tests
# ---------------------------------------------------------------------------


def test_mdiv(mod):
    """Test opus::mdiv magic division against native integer division."""
    device = torch.device("cuda")

    divisors = [1, 2, 3, 7, 13, 32, 64, 127, 255, 1024, 65537]
    n = 100000

    torch.manual_seed(99)
    # Unsigned 32-bit range: use int32 tensor with values in [0, 2^31-1)
    dividends = torch.randint(0, 2**31 - 1, (n,), device=device, dtype=torch.int32)

    fails = 0
    for d in divisors:
        out_q = torch.empty(n, device=device, dtype=torch.int32)
        out_r = torch.empty(n, device=device, dtype=torch.int32)
        mod.run_mdiv(dividends, out_q, out_r, d)

        # Reference: unsigned division via Python
        vals = dividends.to(torch.int64)  # avoid overflow
        ref_q = (vals // d).to(torch.int32)
        ref_r = (vals % d).to(torch.int32)

        q_ok = torch.equal(out_q, ref_q)
        r_ok = torch.equal(out_r, ref_r)
        if not q_ok or not r_ok:
            q_bad = (out_q != ref_q).sum().item()
            r_bad = (out_r != ref_r).sum().item()
            print(f"  FAIL: mdiv divisor={d}, q_mismatch={q_bad}, r_mismatch={r_bad}")
            fails += 1
        else:
            print(f"  PASS: mdiv divisor={d}")

    if fails:
        print(f"  mdiv: {fails}/{len(divisors)} divisors FAILED")
        return 1
    print(f"  PASS: mdiv all {len(divisors)} divisors correct")
    return 0


def test_numeric_limits(mod):
    """Test opus::numeric_limits against torch reference values (bitwise comparison)."""
    import struct

    arch = _get_gpu_arch()
    device = torch.device("cuda")

    N = 55  # 11 types * 5 fields
    out = torch.zeros(N, device=device, dtype=torch.int32)
    mod.run_numeric_limits(out)
    raw = [(out[i].item()) & 0xFFFFFFFF for i in range(N)]

    fails = 0
    fields = ["min", "max", "lowest", "quiet_nan", "infinity"]

    def float_to_u32(f):
        return struct.unpack("I", struct.pack("f", float(f)))[0]

    def tensor_to_bits(t, size):
        if size == 4:
            return t.reshape(1).view(torch.int32).item() & 0xFFFFFFFF
        elif size == 2:
            return t.reshape(1).view(torch.int16).item() & 0xFFFF
        else:
            return t.reshape(1).view(torch.uint8).item()

    def ref_float(dtype, size, has_inf):
        fi = torch.finfo(dtype)
        ref = {}
        for field in fields:
            if field == "min":
                ref[field] = tensor_to_bits(torch.tensor(fi.tiny, dtype=dtype), size)
            elif field == "max":
                ref[field] = tensor_to_bits(torch.tensor(fi.max, dtype=dtype), size)
            elif field == "lowest":
                ref[field] = tensor_to_bits(torch.tensor(fi.min, dtype=dtype), size)
            elif field == "quiet_nan":
                ref[field] = tensor_to_bits(
                    torch.tensor(float("nan"), dtype=dtype), size
                )
            elif field == "infinity":
                if not has_inf:
                    ref[field] = 0
                    continue
                ref[field] = tensor_to_bits(
                    torch.tensor(float("inf"), dtype=dtype), size
                )
        return ref

    def ref_int(dtype, size):
        ii = torch.iinfo(dtype)
        mask = (1 << (size * 8)) - 1
        return {
            "min": ii.min & mask,
            "max": ii.max & mask,
            "lowest": ii.min & mask,
            "quiet_nan": 0,
            "infinity": 0,
        }

    fp8_dtype = _get_fp8_dtype()
    bf8_dtype = _get_bf8_dtype()

    # (name, offset, byte_size, is_float, torch_dtype, has_infinity)
    type_table = [
        ("fp32", 0, 4, True, torch.float32, True),
        ("fp16", 5, 2, True, torch.float16, True),
        ("bf16", 10, 2, True, torch.bfloat16, True),
        ("fp8", 15, 1, True, fp8_dtype, False),
        (
            "bf8",
            20,
            1,
            True,
            bf8_dtype,
            arch in ("gfx950", "gfx1250", "gfx1201", "gfx1200"),
        ),
        ("i32", 25, 4, False, torch.int32, False),
        ("i16", 35, 2, False, torch.int16, False),
        ("i8", 45, 1, False, torch.int8, False),
        ("u8", 50, 1, False, torch.uint8, False),
    ]

    for name, offset, size, is_float, dtype, has_inf in type_table:
        if is_float:
            ref = ref_float(dtype, size, has_inf)
        else:
            ref = ref_int(dtype, size)
        mask = (1 << (size * 8)) - 1
        width = size * 2
        type_fails = 0
        for j, field in enumerate(fields):
            actual = raw[offset + j] & mask
            expected = ref[field]
            if actual != expected:
                print(
                    f"    {name}.{field}: 0x{actual:0{width}X} "
                    f"!= expected 0x{expected:0{width}X}"
                )
                type_fails += 1
        if type_fails == 0:
            print(f"  PASS: numeric_limits<{name}> (all {len(fields)} fields)")
        else:
            print(f"  FAIL: numeric_limits<{name}> ({type_fails} field(s) wrong)")
            fails += type_fails

    if fails:
        print(f"  numeric_limits: {fails} field(s) FAILED")
        return 1
    print("  PASS: numeric_limits all types correct")
    return 0


def test_finfo(mod):
    """Test opus::finfo against torch.finfo reference values (bitwise comparison)."""
    import struct

    device = torch.device("cuda")

    N_TYPES = 7  # fp32, fp16, bf16, fp8, bf8, fp4, e8m0
    FIELDS_PER_TYPE = 5  # eps, max, min, tiny, bits
    N = N_TYPES * FIELDS_PER_TYPE
    out = torch.zeros(N, device=device, dtype=torch.float32)
    mod.run_finfo(out)
    raw = out.cpu()

    fails = 0
    fields = ["eps", "max", "min", "tiny", "bits"]

    def float_to_u32(f):
        return struct.unpack("I", struct.pack("f", float(f)))[0]

    def u32_to_float(u):
        return struct.unpack("f", struct.pack("I", u))[0]

    def ref_from_torch_finfo(dtype):
        fi = torch.finfo(dtype)
        return {
            "eps": fi.eps,
            "max": fi.max,
            "min": fi.min,
            "tiny": fi.tiny,
        }

    fp8_dtype = _get_fp8_dtype()
    bf8_dtype = _get_bf8_dtype()

    # (name, offset, torch_dtype_or_None, manual_ref_or_None)
    # For fp4 and e8m0 there is no torch.finfo, so we provide manual reference.
    fp4_ref = {"eps": 0.5, "max": 6.0, "min": -6.0, "tiny": 1.0, "bits": 4}
    e8m0_ref = {
        "eps": 1.0,
        "max": 2.0**127,
        "min": 2.0**-127,
        "tiny": 2.0**-127,
        "bits": 8,
    }

    type_table = [
        ("fp32", 0, torch.float32, 32, None),
        ("fp16", 5, torch.float16, 16, None),
        ("bf16", 10, torch.bfloat16, 16, None),
        ("fp8", 15, fp8_dtype, 8, None),
        ("bf8", 20, bf8_dtype, 8, None),
        ("fp4", 25, None, 4, fp4_ref),
        ("e8m0", 30, None, 8, e8m0_ref),
    ]

    for name, offset, dtype, expected_bits, manual_ref in type_table:
        if dtype is not None:
            ref = ref_from_torch_finfo(dtype)
            ref["bits"] = expected_bits
        else:
            ref = manual_ref

        type_fails = 0
        for j, field in enumerate(fields):
            actual_f32 = raw[offset + j].item()
            if field == "bits":
                # bits is stored as __int_as_float(bits), extract the int
                actual_val = struct.unpack("I", struct.pack("f", actual_f32))[0]
                expected_val = ref["bits"]
                if actual_val != expected_val:
                    print(
                        f"    {name}.{field}: {actual_val} != expected {expected_val}"
                    )
                    type_fails += 1
            else:
                expected_f32 = float(ref[field])
                actual_bits = float_to_u32(actual_f32)
                expected_bits_val = float_to_u32(expected_f32)
                if actual_bits != expected_bits_val:
                    print(
                        f"    {name}.{field}: 0x{actual_bits:08X} ({actual_f32}) "
                        f"!= expected 0x{expected_bits_val:08X} ({expected_f32})"
                    )
                    type_fails += 1
        if type_fails == 0:
            print(f"  PASS: finfo<{name}> (all {len(fields)} fields)")
        else:
            print(f"  FAIL: finfo<{name}> ({type_fails} field(s) wrong)")
            fails += type_fails

    if fails:
        print(f"  finfo: {fails} field(s) FAILED")
        return 1
    print("  PASS: finfo all types correct")
    return 0


def test_wb_cumulative(mod):
    """Test workgroup_barrier wait_lt + inc: N workgroups contribute i+1 sequentially."""
    device = torch.device("cuda")
    n_workgroups = 128
    accum = torch.zeros(1, device=device, dtype=torch.int32)
    mod.run_wb_cumulative(accum, n_workgroups)
    expected = n_workgroups * (n_workgroups + 1) // 2
    actual = accum.item()
    if actual != expected:
        print(f"  FAIL: wb_cumulative expected={expected}, got={actual}")
        return 1
    print(f"  PASS: wb_cumulative (n={n_workgroups}, accum={actual})")
    return 0


def test_wb_streamk_reduce(mod):
    """Test workgroup_barrier stream-K reduce: N producers + 1 consumer sum an array."""
    device = torch.device("cuda")
    for n_chunks in [1, 4, 16, 64]:
        n_elems = 256 * n_chunks
        torch.manual_seed(42)
        inp = torch.randn(n_elems, device=device, dtype=torch.float32)
        workspace = torch.empty(n_chunks, device=device, dtype=torch.float32)
        result = torch.empty(1, device=device, dtype=torch.float32)
        mod.run_wb_streamk_reduce(inp, workspace, result, n_chunks)
        expected = inp.sum().item()
        actual = result.item()
        rtol = 1e-4
        if abs(expected) > 0:
            rel_err = abs(actual - expected) / abs(expected)
        else:
            rel_err = abs(actual - expected)
        if rel_err > rtol:
            print(
                f"  FAIL: wb_streamk_reduce n_chunks={n_chunks}, "
                f"expected={expected:.6f}, got={actual:.6f}, rel_err={rel_err:.2e}"
            )
            return 1
        print(f"  PASS: wb_streamk_reduce n_chunks={n_chunks} (rel_err={rel_err:.2e})")
    return 0


def test_tdm_feature_suite(mod):
    """Functional coverage for opus::tdm on gfx1250: element sizes, tile ranks 2..5,
    gather/scatter, runtime descriptor state, padding, multicast and clamping.

    The checks are byte-exact against tile geometry and run on the C++ side, which owns
    the buffers and prints a line per check; this returns the number that failed. Stating
    the same expected layouts again in torch would give two descriptions of one geometry
    that have to be kept in agreement, and the copy that drifted would be this one.
    """
    if _get_gpu_arch() not in {"gfx1250"}:
        print("  SKIP: test_tdm_feature_suite (gfx1250 only)")
        return 0
    if _skip_if_missing_symbol(mod, "run_tdm_feature_suite", "test_tdm_feature_suite"):
        return 0

    import sys

    sys.stdout.flush()
    failures = mod.run_tdm_feature_suite()
    # Negative means the suite declined to run because the device is not gfx1250. The
    # arch gate above should already have caught that, so this is the second of two
    # answers to the same question -- kept because they are established differently: this
    # one from the device pass that was actually compiled, that one from a name torch
    # reports.
    if failures < 0:
        print("  SKIP: test_tdm_feature_suite (device is not gfx1250)")
        return 0
    if failures:
        print(f"  FAIL: tdm_feature_suite ({failures} checks failed)")
        return 1
    print("  PASS: tdm_feature_suite")
    return 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    if not torch.cuda.is_available():
        print("SKIP: CUDA not available")
        return 0

    arch = _get_gpu_arch()
    print(f"GPU arch: {arch}")
    print(f"Building {_SO_NAME} ...")
    so_path = _build_so()
    if so_path is None:
        return 1

    mod = OpusDeviceLib(so_path)

    failures = 0
    failures += test_mfma_32x32x2_f32(mod)
    failures += test_mfma_16x16x4_f32(mod)
    failures += test_mfma_32x32x8_f16(mod)
    failures += test_mfma_32x32x8_bf16(mod)
    failures += test_mfma_16x16x16_f16(mod)
    failures += test_mfma_16x16x16_bf16(mod)
    failures += test_mfma_32x32x16_f16(mod)
    failures += test_mfma_32x32x16_bf16(mod)
    failures += test_mfma_16x16x32_f16(mod)
    failures += test_mfma_16x16x32_bf16(mod)
    failures += test_mfma_32x32x16_fp8(mod)
    failures += test_mfma_32x32x16_bf8(mod)
    failures += test_mfma_16x16x32_fp8(mod)
    failures += test_mfma_16x16x32_bf8(mod)
    failures += test_wmma_16x16x32_f16(mod)
    failures += test_wmma_16x16x32_bf16(mod)
    failures += test_wmma_16x16x32_f16_f16(mod)
    failures += test_wmma_16x16x32_bf16_bf16(mod)
    failures += test_wmma_16x16x4_f32(mod)
    failures += test_wmma_16x16x64_fp8_f32(mod)
    failures += test_wmma_16x16x64_bf8_f32(mod)
    failures += test_wmma_16x16x64_fp8_f16(mod)
    failures += test_wmma_16x16x128_fp8_f32(mod)
    failures += test_wmma_16x16x128_bf8_f32(mod)
    failures += test_wmma_16x16x128_fp8_f16(mod)
    failures += test_mxfp8_32x32x64(mod)
    failures += test_mxfp8_16x16x128(mod)
    failures += test_mxfp4_32x32x64(mod)
    failures += test_mxfp4_16x16x128(mod)
    failures += test_wmma_scale_16x16x128_fp8_bx32(mod)
    failures += test_wmma_scale16_16x16x128_fp8_bx16(mod)
    failures += test_wmma_scale_16x16x128_fp4_bx32(mod)
    failures += test_wmma_scale16_16x16x128_fp4_bx16(mod)
    failures += test_wmma_scale_32x16x128_fp4_bx32(mod)
    failures += test_wmma_scale16_32x16x128_fp4_bx16(mod)
    failures += test_tiled_wmma_scale_16x16x128_fp8(mod)
    failures += test_tiled_wmma_scale_fp8_2x2(mod)
    failures += test_tiled_wmma_scale_fp8_4x1(mod)
    failures += test_wmma_scale_16x16x128_fp8_bx32_scaled(mod)
    failures += test_mma_step_k_bf16(mod)
    failures += test_vector_add(mod)
    failures += test_opus_gmem_gfx1201(mod)
    failures += test_wmma_gfx1201_f32_f16(mod)
    failures += test_wmma_gfx1201_f32_bf16(mod)
    failures += test_wmma_gfx1201_f16_f16(mod)
    failures += test_wmma_gfx1201_bf16_bf16(mod)
    failures += test_wmma_gfx1201_f32_fp8_fp8(mod)
    failures += test_wmma_gfx1201_f32_fp8_bf8(mod)
    failures += test_wmma_gfx1201_f32_bf8_fp8(mod)
    failures += test_wmma_gfx1201_f32_bf8_bf8(mod)
    failures += test_wmma_gfx1201_w64_f32_f16(mod)
    failures += test_wmma_gfx1201_w64_f32_bf16(mod)
    failures += test_wmma_gfx1201_w64_f16_f16(mod)
    failures += test_wmma_gfx1201_w64_bf16_bf16(mod)
    failures += test_wmma_gfx1201_tiled_f32_f16(mod)
    failures += test_wmma_gfx1201_tiled_f32_bf16(mod)
    failures += test_async_load(mod)
    failures += test_async_load_ioffset(mod)
    failures += test_tr_load_f16(mod)
    failures += test_dtype_convert_fp32_bf16(mod)
    failures += test_dtype_convert_fp32_bf16_rm1(mod)
    failures += test_dtype_convert_fp32_bf16_rm3(mod)
    failures += test_dtype_convert_fp32_fp16(mod)
    failures += test_dtype_convert_fp32_bf16_vec4(mod)
    failures += test_dtype_convert_fp32_fp16_vec4(mod)
    failures += test_dtype_convert_fp32_fp8_scalar(mod)
    failures += test_dtype_convert_fp32_fp8(mod)
    failures += test_dtype_convert_fp32_fp8_x2(mod)
    failures += test_dtype_convert_fp32_fp8_vec8(mod)
    failures += test_dtype_convert_fp32_fp4(mod)
    failures += test_dtype_convert_fp32_fp4_x2(mod)
    failures += test_dtype_convert_fp32_fp4_x4(mod)
    failures += test_predicated_copy(mod)
    failures += test_predicated_copy_2d(mod)
    failures += test_free_func_vector_add(mod)
    failures += test_predicated_async_load(mod)
    failures += test_numeric_limits(mod)
    failures += test_finfo(mod)
    failures += test_mdiv(mod)
    failures += test_wb_cumulative(mod)
    failures += test_wb_streamk_reduce(mod)
    failures += test_tdm_feature_suite(mod)

    if failures:
        print(f"\n{failures} test(s) FAILED")
    else:
        print("\nAll device tests PASSED")
    return failures


if __name__ == "__main__":
    sys.exit(main())
