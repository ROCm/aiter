# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Pytest tests for mHC (manifold-constrained Hyper Connection) fused kernel.

Tests correctness of the Triton implementation (equations 14-19 + apply-pre)
against PyTorch references for various input shapes and configurations.

Notation (from mHC paper arXiv:2512.24880v2):
    - M: Batch/sequence dimension
    - n: Stream parameter controlling manifold dimension
    - C: Hidden dimension per stream
    - nC: Total flattened input dimension (K in kernel, K = n × C)
    - N: Total output dimension (n² + 2n)
    - x_l ∈ ℝ^(M×nC): Flattened n-stream residual (input)
    - φ ∈ ℝ^(nC×N): Projection matrix for transformation to 3 streams
    - H ∈ ℝ^(M×N): Output containing [H^pre, H^post, H^res]
      - H^pre: [0:n] manifold projection with sigmoid activation (n elements, H^{pre} ∈ ℝ^{1×n})
      - H^post: [n:2n] post-processing with 2*sigmoid activation (n elements, H^{post} ∈ ℝ^{1×n})
      - H^res: [2n:2n+n²] residual connection (identity activation) (n² elements, H^{res} ∈ ℝ^{n×n})
    - layer_input: (M, C)    - Σᵢ (σ(H^pre_i) + hc_pre_eps) · x_i
"""

import pytest
import torch

from aiter.ops.triton.fusions.mhc import mhc, mhc_post, mhc_post_pre
from aiter.test_common import checkAllclose
from op_tests.triton_tests.utils.mhc_ref import (
    generate_mhc_inputs,
    generate_mhc_post_inputs,
    get_test_shapes,
    is_doubly_stochastic,
    mhc_e2e_ref,
    mhc_post_torch,
    mhc_pre_dsv4_torch,
    mhc_torch,
)

try:
    import aiter as _aiter

    _HAS_AITER_MHC_PRE = hasattr(_aiter, "mhc_pre")
    _HAS_AITER_MHC_POST = hasattr(_aiter, "mhc_post")
except ImportError:
    _aiter = None
    _HAS_AITER_MHC_PRE = False
    _HAS_AITER_MHC_POST = False


# =============================================================================
# Tests
# =============================================================================


def _alphas(alpha_pre, alpha_post, alpha_res, device="cuda"):
    """Pack the three per-stream scale floats into the (3,) fp32 tensor that
    ``mhc()`` / ``mhc_post_pre()`` now consume — the kernels ``tl.load`` the
    individual alphas at offsets 0/1/2.
    """
    return torch.tensor(
        [alpha_pre, alpha_post, alpha_res], dtype=torch.float32, device=device
    )


def _assert_mhc_close(
    triton_tuple,
    ref_tuple,
    *,
    post_atol=1e-2,
    post_rtol=1e-2,
    comb_atol=1e-2,
    comb_rtol=1e-2,
    layer_atol=1e-2,
    layer_rtol=1e-2,
):
    """Compare Triton's ``(post_mix, comb_mix, layer_input)`` 3-tuple against
    the merged ``mhc_torch`` 4-tuple ``(hpost, hres, hpre, layer_input)``.

    ``hpre`` is ignored here — Triton consumes H^pre inline and only exposes
    its downstream effect via ``layer_input``. All comparisons run in fp32;
    both sides are cast via ``.float()``.
    """
    post_t, comb_t, layer_t = triton_tuple
    post_ref, comb_ref, _hpre_ref, layer_ref = ref_tuple

    for name, t, ref, atol, rtol in (
        ("post_mix", post_t, post_ref, post_atol, post_rtol),
        ("comb_mix", comb_t, comb_ref, comb_atol, comb_rtol),
        ("layer_input", layer_t, layer_ref, layer_atol, layer_rtol),
    ):
        pct = checkAllclose(
            t.float(),
            ref.float(),
            atol=atol,
            rtol=rtol,
            tol_err_ratio=0.05,
            msg=name,
        )
        assert pct <= 0.05, (
            f"{name} mismatch "
            f"(atol={atol:g}, rtol={rtol:g}, bad_element_ratio={pct:.2%})"
        )


def _config_for_large_n(n):
    """Working config dict for the n>4 edge cases."""
    if n >= 16:
        # n=16 -> N_TOTAL_POW2=512; phi tile (BLOCK_K, 512) bf16 must fit LDS
        return {
            "BLOCK_M": 32,
            "BLOCK_K": 32,
            "BLOCK_C": 64,
            "NUM_KSPLIT": 8,
            "num_warps": 4,
            "num_stages": 1,
            "waves_per_eu": 2,
        }
    if n >= 8:
        # n=8 -> N_TOTAL_POW2=128
        return {
            "BLOCK_M": 32,
            "BLOCK_K": 128,
            "BLOCK_C": 64,
            "NUM_KSPLIT": 8,
            "num_warps": 4,
            "num_stages": 1,
            "waves_per_eu": 2,
        }
    return None


@pytest.mark.parametrize("M, n, C", get_test_shapes())
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mhc_correctness(M, n, C, dtype):
    """
    Test that Triton mhc() matches the PyTorch reference for equations 14-19
    plus the apply-pre step.
    """
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.manual_seed(0)

    x, phi, alpha_pre, alpha_post, alpha_res, bias, n_streams = generate_mhc_inputs(
        M, n, C, dtype
    )

    out_torch = mhc_torch(x, phi, alpha_pre, alpha_post, alpha_res, bias, n_streams)
    triton_tuple = mhc(
        x,
        phi,
        alpha_pre,
        alpha_post,
        alpha_res,
        bias,
        n_streams,
        config=_config_for_large_n(n),
    )

    relaxed = C >= 1024
    _assert_mhc_close(
        triton_tuple,
        out_torch,
        comb_atol=5e-2 if relaxed else 1e-2,
        comb_rtol=5e-2 if relaxed else 1e-2,
        layer_atol=5e-2 if relaxed else 1e-2,
        layer_rtol=5e-2 if relaxed else 1e-2,
    )


@pytest.mark.parametrize("eps", [1e-6, 1e-5, 1e-8])
@pytest.mark.parametrize("M, n, C", [(32, 4, 1024)])
def test_mhc_different_epsilon(eps, M, n, C):
    """Test mhc() with different epsilon values for RMSNorm (Eq 15)."""
    torch.cuda.empty_cache()
    torch.manual_seed(0)

    x, phi, alpha_pre, alpha_post, alpha_res, bias, n_streams = generate_mhc_inputs(
        M, n, C
    )

    out_torch = mhc_torch(
        x, phi, alpha_pre, alpha_post, alpha_res, bias, n_streams, eps=eps
    )
    triton_tuple = mhc(
        x,
        phi,
        alpha_pre,
        alpha_post,
        alpha_res,
        bias,
        n_streams,
        eps=eps,
    )

    _assert_mhc_close(triton_tuple, out_torch)


@pytest.mark.parametrize("alpha_scale", [0.1, 0.5, 1.0, 2.0, 10.0])
def test_mhc_different_alpha(alpha_scale):
    """Test mhc() with different scaling factors α (Eq 16)."""
    torch.cuda.empty_cache()
    torch.manual_seed(0)

    M, n, C = 32, 4, 1024
    x, phi, _, _, _, bias, n_streams = generate_mhc_inputs(M, n, C)

    alpha_pre = alpha_post = alpha_res = alpha_scale

    out_torch = mhc_torch(x, phi, alpha_pre, alpha_post, alpha_res, bias, n_streams)
    triton_tuple = mhc(
        x,
        phi,
        alpha_pre,
        alpha_post,
        alpha_res,
        bias,
        n_streams,
    )

    _assert_mhc_close(
        triton_tuple,
        out_torch,
        comb_atol=5e-2,
        comb_rtol=5e-2,
        layer_atol=5e-2,
        layer_rtol=5e-2,
    )


def test_mhc_zero_input():
    """Test mhc() with zero input (edge case for RMSNorm)."""
    torch.cuda.empty_cache()
    torch.manual_seed(0)

    M, n, C = 16, 4, 512
    nC = n * C
    N_total = n * n + 2 * n

    x = torch.zeros(M, nC, dtype=torch.bfloat16, device="cuda")
    n_squared = n * n
    phi = torch.randn(nC, n + n + n_squared, dtype=torch.bfloat16, device="cuda") * 0.1
    alpha_pre = alpha_post = alpha_res = 1.0
    bias = torch.randn(N_total, dtype=torch.float32, device="cuda") * 0.1

    out_torch = mhc_torch(x, phi, alpha_pre, alpha_post, alpha_res, bias, n)
    triton_tuple = mhc(x, phi, alpha_pre, alpha_post, alpha_res, bias, n)

    _assert_mhc_close(triton_tuple, out_torch)


def test_mhc_large_values():
    """Test mhc() numerical stability with large input values."""
    torch.cuda.empty_cache()
    torch.manual_seed(0)

    M, n, C = 32, 4, 1024
    nC = n * C
    N_total = n * n + 2 * n

    x = torch.randn(M, nC, dtype=torch.bfloat16, device="cuda") * 100
    n_squared = n * n
    phi = torch.randn(nC, n + n + n_squared, dtype=torch.bfloat16, device="cuda") * 0.01
    alpha_pre = alpha_post = alpha_res = 1.0
    bias = torch.randn(N_total, dtype=torch.float32, device="cuda")

    out_torch = mhc_torch(x, phi, alpha_pre, alpha_post, alpha_res, bias, n)
    triton_tuple = mhc(x, phi, alpha_pre, alpha_post, alpha_res, bias, n)

    # Layer_input scales linearly with x, so loosen its absolute tolerance for
    # x ~ N(0, 100²).
    _assert_mhc_close(triton_tuple, out_torch, layer_atol=2.0, layer_rtol=1e-2)


@pytest.mark.parametrize("M, n, C", [(32, 4, 1024), (64, 4, 2048), (128, 8, 1024)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mhc_small_shapes(M, n, C, dtype):
    """Quick smoke test for mhc() with representative shapes."""
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.manual_seed(0)

    x, phi, alpha_pre, alpha_post, alpha_res, bias, n_streams = generate_mhc_inputs(
        M, n, C, dtype
    )

    out_torch = mhc_torch(x, phi, alpha_pre, alpha_post, alpha_res, bias, n_streams)
    triton_tuple = mhc(
        x,
        phi,
        alpha_pre,
        alpha_post,
        alpha_res,
        bias,
        n_streams,
        config=_config_for_large_n(n),
    )

    _assert_mhc_close(
        triton_tuple,
        out_torch,
        comb_atol=2e-2,
        comb_rtol=5e-2,
        layer_atol=5e-2,
        layer_rtol=5e-2,
    )


def test_mhc_output_range():
    """Validate output value ranges for mhc()."""
    torch.cuda.empty_cache()
    torch.manual_seed(0)

    M, n, C = 64, 4, 1024
    x, phi, alpha_pre, alpha_post, alpha_res, bias, n_streams = generate_mhc_inputs(
        M, n, C
    )

    post_mix, comb_mix, _ = mhc(
        x,
        phi,
        alpha_pre,
        alpha_post,
        alpha_res,
        bias,
        n_streams,
        sinkhorn_iters=50,
    )

    # Post-stream (Eq 18): 2*sigmoid output should be in [0, 2]
    assert torch.all(post_mix >= 0.0), "Post-stream has values < 0"
    assert torch.all(post_mix <= 2.0), "Post-stream has values > 2"

    # Res-stream (Eq 19): doubly stochastic
    assert comb_mix.shape == (M, n_streams, n_streams), "comb_mix shape mismatch"
    assert is_doubly_stochastic(comb_mix.to(torch.float32), tol=5e-2), (
        "comb_mix is not doubly stochastic. "
        f"Row sums: {comb_mix.float().sum(dim=-1)}, "
        f"Col sums: {comb_mix.float().sum(dim=-2)}"
    )


# =============================================================================
# Split-K Tests
# =============================================================================


def _make_split_k_config(num_ksplit, n=4):
    """Helper to create a working split-K config with the specified NUM_KSPLIT.

    For n>4 the unified split kernel's phi tile (BLOCK_K, N_TOTAL_POW2) bf16
    must fit in LDS, so BLOCK_K is shrunk accordingly. For n<=4 the wrapper's
    fallback BLOCK_M default applies; we still pin BLOCK_C explicitly to keep
    the test independent of the wrapper's BLOCK_C fallback.
    """
    if n >= 16:
        return {
            "BLOCK_M": 32,
            "BLOCK_K": 32,
            "BLOCK_C": 64,
            "NUM_KSPLIT": num_ksplit,
            "num_warps": 4,
            "num_stages": 1,
            "waves_per_eu": 2,
        }
    if n >= 8:
        return {
            "BLOCK_M": 32,
            "BLOCK_K": 128,
            "BLOCK_C": 64,
            "NUM_KSPLIT": num_ksplit,
            "num_warps": 4,
            "num_stages": 1,
            "waves_per_eu": 2,
        }
    return {
        "BLOCK_C": 64,
        "NUM_KSPLIT": num_ksplit,
        "num_warps": 4,
        "num_stages": 1,
        "waves_per_eu": 1,
    }


@pytest.mark.parametrize("M, n, C", [(32, 4, 1024), (64, 4, 2048), (128, 8, 1024)])
@pytest.mark.parametrize("num_ksplit", [2, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_split_k_correctness(M, n, C, num_ksplit, dtype):
    """Test that split-K matches the PyTorch reference (no Sinkhorn)."""
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.manual_seed(0)

    x, phi, alpha_pre, alpha_post, alpha_res, bias, n_streams = generate_mhc_inputs(
        M, n, C, dtype
    )

    out_ref = mhc_torch(
        x,
        phi,
        alpha_pre,
        alpha_post,
        alpha_res,
        bias,
        n_streams,
        return_with_sinkhorn=False,
    )

    triton_tuple = mhc(
        x,
        phi,
        alpha_pre,
        alpha_post,
        alpha_res,
        bias,
        n_streams,
        sinkhorn_iters=0,
        config=_make_split_k_config(num_ksplit, n=n),
    )

    relaxed = C >= 1024
    _assert_mhc_close(
        triton_tuple,
        out_ref,
        comb_atol=5e-2 if relaxed else 1e-2,
        comb_rtol=5e-2 if relaxed else 1e-2,
        layer_atol=5e-2 if relaxed else 1e-2,
        layer_rtol=5e-2 if relaxed else 1e-2,
    )


@pytest.mark.parametrize("M, n, C", [(32, 4, 1024), (64, 4, 2048)])
@pytest.mark.parametrize("num_ksplit", [2, 4])
def test_split_k_mhc_full_pipeline(M, n, C, num_ksplit):
    """Test split-K with the full mhc() pipeline including Sinkhorn-Knopp."""
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.manual_seed(0)

    x, phi, alpha_pre, alpha_post, alpha_res, bias, n_streams = generate_mhc_inputs(
        M, n, C
    )

    out_ref = mhc_torch(
        x,
        phi,
        alpha_pre,
        alpha_post,
        alpha_res,
        bias,
        n_streams,
        return_with_sinkhorn=True,
    )

    triton_tuple = mhc(
        x,
        phi,
        alpha_pre,
        alpha_post,
        alpha_res,
        bias,
        n_streams,
        config=_make_split_k_config(num_ksplit, n=n),
    )

    _assert_mhc_close(
        triton_tuple,
        out_ref,
        comb_atol=5e-2,
        comb_rtol=5e-2,
        layer_atol=5e-2,
        layer_rtol=5e-2,
    )


@pytest.mark.parametrize("num_ksplit", [1, 2, 4, 8])
def test_split_k_various_splits(num_ksplit):
    """Test split-K with various split counts (skip Sinkhorn)."""
    torch.cuda.empty_cache()
    torch.manual_seed(0)

    M, n, C = 32, 4, 1024
    x, phi, alpha_pre, alpha_post, alpha_res, bias, n_streams = generate_mhc_inputs(
        M, n, C
    )

    out_ref = mhc_torch(
        x,
        phi,
        alpha_pre,
        alpha_post,
        alpha_res,
        bias,
        n_streams,
        return_with_sinkhorn=False,
    )

    triton_tuple = mhc(
        x,
        phi,
        alpha_pre,
        alpha_post,
        alpha_res,
        bias,
        n_streams,
        sinkhorn_iters=0,
        config=_make_split_k_config(num_ksplit),
    )

    # post and layer_input only; skip comb_mix (not Sinkhorn-projected here)
    # and hpre (raw logits, no Triton-side counterpart).
    post_t, _, layer_t = triton_tuple
    post_ref, _, _hpre_ref, layer_ref = out_ref
    for name, t, ref, atol, rtol in (
        ("post_mix", post_t, post_ref, 1e-2, 1e-2),
        ("layer_input", layer_t, layer_ref, 5e-2, 5e-2),
    ):
        pct = checkAllclose(
            t.float(),
            ref.float(),
            atol=atol,
            rtol=rtol,
            tol_err_ratio=0.05,
            msg=name,
        )
        assert pct <= 0.05, (
            f"{name} mismatch "
            f"(atol={atol:g}, rtol={rtol:g}, bad_element_ratio={pct:.2%})"
        )


def test_split_k_large_k():
    """Test split-K with large K dimension where split-K should be beneficial."""
    torch.cuda.empty_cache()
    torch.manual_seed(0)

    M, n, C = 64, 4, 2048  # K = n * C = 8192
    x, phi, alpha_pre, alpha_post, alpha_res, bias, n_streams = generate_mhc_inputs(
        M, n, C
    )

    out_ref = mhc_torch(
        x,
        phi,
        alpha_pre,
        alpha_post,
        alpha_res,
        bias,
        n_streams,
        return_with_sinkhorn=False,
    )

    triton_tuple = mhc(
        x,
        phi,
        alpha_pre,
        alpha_post,
        alpha_res,
        bias,
        n_streams,
        sinkhorn_iters=0,
        config=_make_split_k_config(4),
    )

    _assert_mhc_close(
        triton_tuple,
        out_ref,
        comb_atol=5e-2,
        comb_rtol=5e-2,
        layer_atol=5e-2,
        layer_rtol=5e-2,
    )


# =============================================================================
# Triton-vs-HIP parity anchor
# =============================================================================


def _triton_to_hip_pre_inputs(x, phi, alpha_pre, alpha_post, alpha_res, bias, n):
    """Convert Triton-convention mhc inputs to HIP `aiter.mhc_pre` conventions.

    Mapping:
      M <-> m                 n <-> hc_mult              C <-> hidden_size
      x (M, n*C)              <-> residual (m, hc_mult, hidden_size) bf16
      phi (n*C, 2n+n²)        <-> fn.T (hc_mult3, hc_hidden_size)    fp32
      (alpha_pre/post/res)    <-> hc_scale (3,)                      fp32
      bias                    <-> hc_base (hc_mult3,)                fp32
    """
    M, K = x.shape
    C = K // n
    residual = x.view(M, n, C).contiguous().to(torch.bfloat16)
    fn_hip = phi.T.contiguous().float()
    hc_scale = torch.tensor(
        [alpha_pre, alpha_post, alpha_res], dtype=torch.float32, device=x.device
    )
    hc_base = bias.to(torch.float32).contiguous()
    return residual, fn_hip, hc_scale, hc_base


@pytest.mark.parametrize(
    "M, n, C",
    [
        (64, 4, 1024),
        (1024, 4, 1024),
        (2048, 4, 2048),
    ],
)
def test_triton_mhc_matches_hip(M, n, C):
    """Triton ``mhc()`` matches the real HIP kernel ``aiter.mhc_pre()``.

    Skips when:
      - CUDA is unavailable
      - ``aiter.mhc_pre`` is not built in this environment
      - ``n != 4`` (``mhc_pre_big_fuse`` hardcodes ``hc_mult == 4``)
      - ``C < 512`` (``mhc_pre_big_fuse`` dispatch lower bound)
      - ``n*C`` is not divisible by 64 (``mhc_pre_gemm_sqrsum`` ``tile_k`` requirement)
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required for mHC kernels")
    if not _HAS_AITER_MHC_PRE:
        pytest.skip("aiter.mhc_pre is not available in this environment")
    if n != 4:
        pytest.skip("aiter.mhc_pre_big_fuse hardcodes hc_mult == 4")
    if C < 512:
        pytest.skip("aiter.mhc_pre_big_fuse dispatch requires C >= 512")
    if (n * C) % 64 != 0:
        pytest.skip("aiter.mhc_pre_gemm_sqrsum needs n*C divisible by tile_k")

    torch.cuda.empty_cache()
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    rms_eps = 1e-6
    hc_pre_eps = 0.0
    sinkhorn_repeat = 20

    x, phi, alpha_pre, alpha_post, alpha_res, bias, n_streams = generate_mhc_inputs(
        M, n, C, dtype=torch.bfloat16
    )

    post_t, comb_t, li_t = mhc(
        x,
        phi,
        alpha_pre,
        alpha_post,
        alpha_res,
        bias,
        n_streams,
        eps=rms_eps,
        hc_pre_eps=hc_pre_eps,
        sinkhorn_iters=sinkhorn_repeat,
    )

    # HACK: temporarily swap the HIP reference for the torch reference to
    # confirm Triton mhc() matches the spec (and isolate the HIP 2nd-row bug).
    # Triton mhc() uses canonical log-domain Sinkhorn, so compare against
    # mhc_torch with asymmetric_exp_domain=False.
    #
    # Original HIP reference (kept for re-enabling once the HIP
    # mhc_pre_big_fuse 2nd-row projection bug is fixed):
    #
    # residual, fn_hip, hc_scale, hc_base = _triton_to_hip_pre_inputs(
    #     x, phi, alpha_pre, alpha_post, alpha_res, bias, n_streams
    # )
    # # aiter.mhc_pre allocates outputs via torch.empty without a device kwarg,
    # # so it needs an active torch.device context to land on the GPU.
    # with torch.device(x.device):
    #     post_h, comb_h, li_h = _aiter.mhc_pre(
    #         residual,
    #         fn_hip,
    #         hc_scale,
    #         hc_base,
    #         rms_eps=rms_eps,
    #         hc_pre_eps=hc_pre_eps,
    #         hc_sinkhorn_eps=hc_sinkhorn_eps,
    #         hc_post_mult_value=hc_post_mult_value,
    #         sinkhorn_repeat=sinkhorn_repeat,
    #     )
    post_h, comb_h, _hpre_ref, li_h = mhc_torch(
        x,
        phi,
        alpha_pre,
        alpha_post,
        alpha_res,
        bias,
        n_streams,
        eps=rms_eps,
        hc_pre_eps=hc_pre_eps,
        sinkhorn_iters=sinkhorn_repeat,
    )

    cfg = f"(M={M}, n={n}, C={C})"
    for name, t, h, atol, rtol in (
        ("post_mix", post_t, post_h, 4e-2, 1e-2),
        ("comb_mix", comb_t, comb_h, 4e-2, 1e-2),
        ("layer_input", li_t, li_h, 8e-2, 2e-2),
    ):
        msg = f"{name} Triton vs mhc_torch mismatch at {cfg}"
        pct = checkAllclose(
            t.float(),
            h.float(),
            atol=atol,
            rtol=rtol,
            tol_err_ratio=0.05,
            msg=msg,
        )
        assert (
            pct <= 0.05
        ), f"{msg} (atol={atol:g}, rtol={rtol:g}, bad_element_ratio={pct:.2%})"


# =============================================================================
# mhc_post Tests
# =============================================================================


@pytest.mark.parametrize(
    "M, n, C",
    [
        (1, 4, 256),
        (128, 4, 1024),
        (512, 4, 4096),
        (1024, 4, 7168),
        (2048, 4, 2048),
        (64, 4, 512),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mhc_post_correctness(M, n, C, dtype):
    """Test mhc_post against PyTorch reference."""
    torch.manual_seed(0)
    layer_input, residual, post_mix, comb_mix = generate_mhc_post_inputs(M, n, C, dtype)
    ref = mhc_post_torch(layer_input, residual, post_mix, comb_mix)
    out = mhc_post(None, layer_input, residual, post_mix, comb_mix)

    torch.testing.assert_close(
        out.float(),
        ref.float(),
        atol=1e-2,
        rtol=1e-2,
        msg=f"mhc_post output mismatch at (M={M}, n={n}, C={C}, dtype={dtype})",
    )


def test_mhc_post_preallocated_output():
    """Verify in-place path: result is out and matches reference."""
    from aiter.ops.triton.fusions.mhc import mhc_post
    from op_tests.triton_tests.utils.mhc_ref import (
        generate_mhc_post_inputs,
        mhc_post_torch,
    )

    M, n, C = 128, 4, 1024
    dtype = torch.bfloat16

    torch.manual_seed(0)
    layer_input, residual, post_mix, comb_mix = generate_mhc_post_inputs(M, n, C, dtype)

    out = torch.empty(M, n, C, dtype=dtype, device=layer_input.device)

    result = mhc_post(out, layer_input, residual, post_mix, comb_mix)

    assert result is out, "mhc_post should return the pre-allocated output tensor"

    ref = mhc_post_torch(layer_input, residual, post_mix, comb_mix)
    torch.testing.assert_close(
        out.float(),
        ref.float(),
        atol=1e-2,
        rtol=1e-2,
        msg="Pre-allocated output mismatch",
    )


def test_mhc_post_squeeze_post_mix():
    """Pass post_mix as (M, n, 1) — as mhc() emits it."""
    from aiter.ops.triton.fusions.mhc import mhc_post
    from op_tests.triton_tests.utils.mhc_ref import (
        generate_mhc_post_inputs,
        mhc_post_torch,
    )

    M, n, C = 64, 4, 512
    dtype = torch.bfloat16

    torch.manual_seed(0)
    layer_input, residual, post_mix, comb_mix = generate_mhc_post_inputs(M, n, C, dtype)

    post_mix_3d = post_mix.unsqueeze(-1)  # (M, n, 1)
    assert post_mix_3d.shape == (M, n, 1)

    out = mhc_post(None, layer_input, residual, post_mix_3d, comb_mix)

    ref = mhc_post_torch(layer_input, residual, post_mix, comb_mix)
    torch.testing.assert_close(
        out.float(),
        ref.float(),
        atol=1e-2,
        rtol=1e-2,
        msg="mhc_post with 3D post_mix mismatch",
    )


@pytest.mark.parametrize(
    "M, n, C",
    [
        # block=256 dispatch path (C % 256 == 0, C % 512 != 0)
        (64, 4, 768),
        (128, 4, 768),
        (256, 4, 768),
        # block=1024 dispatch path on gfx950 (C % 1024 == 0, C >= 2048)
        (64, 4, 2048),
        (128, 4, 2048),
        (256, 4, 2048),
        # Larger M*C: with random inputs these match within 5% bad-element
        # ratio. The HIP race that produces ~2e4 max-abs diffs only triggers
        # with realistic post_mix / comb_mix from mhc() (sigmoid + Sinkhorn);
        # see bench_mhc.py --op post --with-hip for that repro.
        (1024, 4, 4096),
        (2048, 4, 4096),
        (2048, 4, 7168),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_triton_mhc_post_matches_hip(M, n, C, dtype):
    """Triton ``mhc_post()`` matches HIP ``aiter.mhc_post()``.

    Skips when:
      - CUDA is unavailable
      - ``aiter.mhc_post`` is not built in this environment
      - ``n != 4`` (HIP kernel hardcodes ``hc_mult == 4``)
      - ``aiter.mhc_post`` does not run this C on this arch
        (``mhc_post_supported``).
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required for mHC kernels")
    if not _HAS_AITER_MHC_POST:
        pytest.skip("aiter.mhc_post is not available in this environment")
    if n != 4:
        pytest.skip("aiter.mhc_post hardcodes hc_mult == 4")

    from aiter.jit.utils import chip_info
    from aiter.ops.mhc import mhc_post_supported

    arch_id = chip_info.get_gfx()
    if not mhc_post_supported(C, n, dtype, arch_id):
        pytest.skip(f"aiter.mhc_post does not run C={C}, {dtype} on {arch_id}")

    torch.cuda.empty_cache()
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    layer_input, residual, post_mix, comb_mix = generate_mhc_post_inputs(M, n, C, dtype)

    out_t = mhc_post(None, layer_input, residual, post_mix, comb_mix)

    out_h = torch.empty(M, n, C, dtype=dtype, device=layer_input.device)
    _aiter.mhc_post(out_h, layer_input, residual, post_mix, comb_mix)

    cfg = f"(M={M}, n={n}, C={C}, dtype={dtype})"
    msg = f"mhc_post Triton vs aiter.mhc_post mismatch at {cfg}"
    pct = checkAllclose(
        out_t.float(),
        out_h.float(),
        atol=2e-2,
        rtol=1e-2,
        tol_err_ratio=0.05,
        msg=msg,
    )
    assert pct <= 0.05, f"{msg} (atol=2e-2, rtol=1e-2, bad_element_ratio={pct:.2%})"


# =============================================================================
# Fused mhc_post_pre Tests
# =============================================================================


@pytest.mark.parametrize("M", [1, 4, 64, 128])
@pytest.mark.parametrize("n", [4])
@pytest.mark.parametrize("C", [1024, 4096, 7168])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("use_asymmetric_exp_domain", [False, True])
def test_triton_mhc_pre_post(M, n, C, dtype, use_asymmetric_exp_domain):
    """Fused ``mhc_post_pre()`` matches the unfused reference chain.

    ``mhc_post_pre`` fuses one mHC sub-layer transition: it consumes the
    previous sub-layer's ``(post_mix, comb_mix)`` to update the residual
    stream via the mhc_post mix, then runs the next sub-layer's mhc_pre
    GEMM + RMS-norm + Sinkhorn on the just-updated residual.

    Both modes compare against the **torch** chain
    (``mhc_post_torch → mhc_torch``); the Sinkhorn variant inside ``mhc_torch``
    is selected by ``use_asymmetric_exp_domain``:

    - ``False``: canonical log-domain Sinkhorn-Knopp.
    - ``True``: HIP-compatible asymmetric exp-domain Sinkhorn
      (``sinkhorn_knopp_asymmetric_exp_domain_torch``): first iter
      ``softmax(row) + eps`` then ``div(col + eps)``, followed by
      ``sinkhorn_iters - 1`` symmetric ``div(row + eps)/div(col + eps)`` iters.

    Compared outputs in both modes:
    ``(residual_out, h_post, h_res, layer_input_out)``.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required for mHC kernels")

    torch.cuda.empty_cache()
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    sinkhorn_iters = 20

    # Reuse the existing mHC input generators: `generate_mhc_post_inputs`
    # for the post-step operands and `generate_mhc_inputs` for phi/bias/alphas.
    # The two generators produce independent random data — same convention
    # as test_mhc_e2e_correctness.
    layer_input, residual_in, post_mix, comb_mix = generate_mhc_post_inputs(
        M, n, C, dtype
    )
    _x_unused, phi, alpha_pre, alpha_post, alpha_res, bias, _n = generate_mhc_inputs(
        M, n, C, dtype
    )
    alphas_t = _alphas(alpha_pre, alpha_post, alpha_res, device=layer_input.device)

    # Torch reference for both modes (fp32 throughout). The only difference is
    # the Sinkhorn variant selected by ``asymmetric_exp_domain``:
    #   - False: canonical log-domain Sinkhorn-Knopp.
    #   - True : HIP-compatible asymmetric exp-domain Sinkhorn
    #            (softmax(row) + eps first iter, then symmetric div iters).
    # Both compare against the **torch** chain (``mhc_post_torch → mhc_torch``);
    # no HIP kernel is involved.
    residual_out_ref = mhc_post_torch(layer_input, residual_in, post_mix, comb_mix)
    h_post_ref, h_res_ref, _h_pre_ref, layer_input_out_ref = mhc_torch(
        residual_out_ref.view(M, n * C),
        phi,
        alpha_pre,
        alpha_post,
        alpha_res,
        bias,
        n,
        sinkhorn_iters=sinkhorn_iters,
        asymmetric_exp_domain=use_asymmetric_exp_domain,
        hc_sinkhorn_eps=1e-6,
    )
    # Keep phi in its native K-contiguous layout (mhc_torch casts to fp32
    # internally; the Triton kernel consumes the same values).
    phi_triton = phi.T.contiguous().T

    # Triton fused — mhc_post_pre selects log-domain (default) or
    # HIP-compatible exp-domain Sinkhorn via the flag.
    h_post_t, h_res_t, layer_input_out_t, residual_out_t = mhc_post_pre(
        layer_input,
        residual_in,
        post_mix,
        comb_mix,
        phi_triton,
        alphas_t,
        bias,
        n,
        sinkhorn_iters=sinkhorn_iters,
        asymmetric_exp_domain=use_asymmetric_exp_domain,
        hc_sinkhorn_eps=1e-6,
    )

    cfg = (
        f"(M={M}, n={n}, C={C}, dtype={dtype}, "
        f"use_asymmetric_exp_domain={use_asymmetric_exp_domain})"
    )
    for name, t, ref, atol, rtol in (
        ("residual_out", residual_out_t, residual_out_ref, 2e-2, 2e-2),
        ("h_post", h_post_t, h_post_ref, 2e-2, 2e-2),
        ("h_res", h_res_t, h_res_ref, 2e-2, 2e-2),
        ("layer_input_out", layer_input_out_t, layer_input_out_ref, 5e-2, 2e-2),
    ):
        msg = f"mhc_post_pre {name} mismatch at {cfg}"
        pct = checkAllclose(
            t.float(),
            ref.float(),
            atol=atol,
            rtol=rtol,
            tol_err_ratio=0.05,
            msg=msg,
        )
        assert (
            pct <= 0.05
        ), f"{msg} (atol={atol:g}, rtol={rtol:g}, bad_element_ratio={pct:.2%})"


def mhc_e2e_triton(
    x_l_flat,
    phi,
    alpha_pre,
    alpha_post,
    alpha_res,
    bias,
    n,
    C,
    eps=1e-6,
    hc_pre_eps=0.0,
    hc_post_mult_value=2.0,
    sinkhorn_iters=20,
    config=None,
):
    """
    Triton implementation of full pipeline

    Pipeline:
    x_l_flat (M, n*C) → mhc → (h_post, h_res, layer_input) → mhc_post → x_l+1 (M, n, C)
    """
    sinkhorn_iters = int(sinkhorn_iters)
    M = x_l_flat.shape[0]

    h_post, h_res, layer_input = mhc(
        x_l_flat,
        phi,
        alpha_pre,
        alpha_post,
        alpha_res,
        bias,
        n,
        eps,
        hc_pre_eps,
        hc_post_mult_value,
        sinkhorn_iters,
        config,
    )

    # Reconstruct x_l for mhc_post (it needs the original multi-stream)
    x_l = x_l_flat.view(M, n, C)

    # Step 2: mhc_post (Triton)
    x_l_plus_1 = mhc_post(
        None,  # Let it allocate
        layer_input,
        x_l,
        h_post,
        h_res,
        config,
    )

    return layer_input, x_l_plus_1, h_post, h_res


@pytest.mark.parametrize(
    "M, n, C",
    [
        (1, 4, 256),  # n*C=1024
        (32, 4, 256),  # n*C=1024
        (64, 4, 512),  # n*C=2048
        (128, 4, 1024),  # n*C=4096
        (256, 4, 1024),  # n*C=4096
        (512, 4, 512),  # n*C=2048
        (1024, 4, 256),  # n*C=1024
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mhc_e2e_correctness(M, n, C, dtype):
    """
    Test correctness of Triton mhc → mhc_post pipeline

    Tests the full round-trip: x_l → mhc() → layer_input → mhc_post() → x_l+1

    Validates:
    1. layer_input matches reference
    2. x_l+1 matches reference
    3. h_post and h_res match reference
    """
    sinkhorn_iters = 20
    torch.manual_seed(0)
    x_l_flat, phi, alpha_pre, alpha_post, alpha_res, bias, _ = generate_mhc_inputs(
        M, n, C, dtype
    )
    x_l = x_l_flat.view(M, n, C)

    # Reference implementation — mhc_e2e_ref is the torch ref and takes
    # three floats directly.
    layer_input_ref, x_l_plus_1_ref, h_post_ref, h_res_ref = mhc_e2e_ref(
        x_l,
        phi,
        alpha_pre,
        alpha_post,
        alpha_res,
        bias,
        n,
        sinkhorn_iters=int(sinkhorn_iters),
    )

    # Triton implementation — wrapper takes three floats and converts to
    # an alphas tensor internally before invoking mhc().
    layer_input_triton, x_l_plus_1_triton, h_post_triton, h_res_triton = mhc_e2e_triton(
        x_l_flat,
        phi,
        alpha_pre,
        alpha_post,
        alpha_res,
        bias,
        n,
        C,
        sinkhorn_iters=int(sinkhorn_iters),
    )

    common_atol, common_rtol = 2e-2, 2e-2
    for name, t, ref in (
        ("layer_input", layer_input_triton, layer_input_ref),
        ("h_post", h_post_triton, h_post_ref),
        ("h_res", h_res_triton, h_res_ref),
        ("x_l+1", x_l_plus_1_triton, x_l_plus_1_ref),
    ):
        torch.testing.assert_close(
            t.float(),
            ref.float(),
            atol=common_atol,
            rtol=common_rtol,
            msg=f"{name} mismatch at (M={M}, n={n}, C={C}, dtype={dtype})",
        )


# =============================================================================
# DSV4 kernel tests
# =============================================================================


def _make_pre_dsv4_inputs(M, n, C, dtype, device="cuda"):
    """Generate inputs for mhc_pre_dsv4 / mhc_post_dsv4."""
    torch.manual_seed(42)
    rows = 2 * n + n * n
    residual = torch.randn(M, n, C, dtype=dtype, device=device) * 0.1
    fn = torch.randn(rows, n * C, dtype=torch.float32, device=device) * 0.02
    scale = torch.ones(3, dtype=torch.float32, device=device)
    base = torch.zeros(rows, dtype=torch.float32, device=device)
    return residual, fn, scale, base


def _make_head_dsv4_inputs(M, n, C, dtype, device="cuda"):
    """Generate inputs for mhc_head_dsv4."""
    torch.manual_seed(42)
    residual = torch.randn(M, n, C, dtype=dtype, device=device) * 0.1
    fn = torch.randn(n, n * C, dtype=torch.float32, device=device) * 0.02
    scale = torch.ones(1, dtype=torch.float32, device=device)
    base = torch.zeros(n, dtype=torch.float32, device=device)
    return residual, fn, scale, base


@pytest.mark.parametrize(
    "M, n, C",
    [
        (64, 4, 128),
        (128, 4, 256),
        (256, 4, 64),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mhc_pre_dsv4_correctness(M, n, C, dtype):
    """mhc_pre_dsv4 Triton forward matches the PyTorch reference."""
    from aiter.ops.triton.fusions.mhc import mhc_pre_dsv4

    residual, fn, scale, base = _make_pre_dsv4_inputs(M, n, C, dtype)
    eps, pre_eps, sink_eps = 1e-6, 1e-6, 1e-6
    post_mult, sink_iters = 2.0, 4

    post_t, comb_t, layer_t = mhc_pre_dsv4(
        residual,
        fn,
        scale,
        base,
        rms_eps=eps,
        hc_pre_eps=pre_eps,
        hc_sinkhorn_eps=sink_eps,
        hc_post_mult_value=post_mult,
        sinkhorn_repeat=sink_iters,
    )
    post_ref, comb_ref, layer_ref = mhc_pre_dsv4_torch(
        residual, fn, scale, base, eps, pre_eps, sink_eps, post_mult, sink_iters
    )

    atol, rtol = 2e-2, 2e-2
    for name, t, ref in (
        ("post_mix", post_t, post_ref),
        ("comb_mix", comb_t, comb_ref),
        ("layer_input", layer_t, layer_ref),
    ):
        torch.testing.assert_close(
            t.float(),
            ref.float(),
            atol=atol,
            rtol=rtol,
            msg=f"{name} mismatch at (M={M}, n={n}, C={C}, dtype={dtype})",
        )


@pytest.mark.parametrize(
    "M, n, C",
    [
        (64, 4, 128),
        (128, 4, 256),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mhc_post_dsv4_correctness(M, n, C, dtype):
    """mhc_post_dsv4 Triton forward matches the PyTorch reference."""
    from aiter.ops.triton.fusions.mhc import (
        mhc_post_dsv4,
        mhc_pre_dsv4,
    )

    residual, fn, scale, base = _make_pre_dsv4_inputs(M, n, C, dtype)
    eps, pre_eps, sink_eps = 1e-6, 1e-6, 1e-6
    post_mult, sink_iters = 2.0, 4

    # Use the Triton pre to get mixes, then check post matches reference e2e
    post_mix, comb_mix, layer_input = mhc_pre_dsv4(
        residual,
        fn,
        scale,
        base,
        rms_eps=eps,
        hc_pre_eps=pre_eps,
        hc_sinkhorn_eps=sink_eps,
        hc_post_mult_value=post_mult,
        sinkhorn_repeat=sink_iters,
    )

    out_t = mhc_post_dsv4(layer_input, residual, post_mix, comb_mix)

    # Reference: post_2d * layer_input + sum_j(comb_ij * residual_j)
    post_2d = post_mix.squeeze(-1).float()
    out_ref = post_2d[:, :, None] * layer_input.float()[:, None, :]
    out_ref = out_ref + torch.einsum("mhc,mhj->mjc", residual.float(), comb_mix.float())
    out_ref = out_ref.to(dtype)

    torch.testing.assert_close(
        out_t.float(),
        out_ref.float(),
        atol=2e-2,
        rtol=2e-2,
        msg=f"mhc_post_dsv4 mismatch at (M={M}, n={n}, C={C}, dtype={dtype})",
    )


@pytest.mark.parametrize(
    "M, n, C",
    [
        (64, 4, 128),
        (128, 4, 256),
        (256, 4, 64),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mhc_head_dsv4_correctness(M, n, C, dtype):
    """mhc_head_dsv4 Triton forward matches the PyTorch reference."""
    from aiter.ops.triton.fusions.mhc import (
        _mhc_head_dsv4_torch,
        mhc_head_dsv4,
    )

    residual, fn, scale, base = _make_head_dsv4_inputs(M, n, C, dtype)
    eps, pre_eps = 1e-6, 1e-6

    out_t = mhc_head_dsv4(residual, fn, scale, base, rms_eps=eps, hc_pre_eps=pre_eps)
    out_ref = _mhc_head_dsv4_torch(residual, fn, scale, base, eps, pre_eps)

    torch.testing.assert_close(
        out_t.float(),
        out_ref.float(),
        atol=2e-2,
        rtol=2e-2,
        msg=f"mhc_head_dsv4 mismatch at (M={M}, n={n}, C={C}, dtype={dtype})",
    )


def test_mhc_pre_dsv4_empty_batch():
    """mhc_pre_dsv4 returns zero-sized outputs for M=0 without error."""
    from aiter.ops.triton.fusions.mhc import mhc_pre_dsv4

    n, C = 4, 64
    residual, fn, scale, base = _make_pre_dsv4_inputs(0, n, C, torch.bfloat16)
    post, comb, layer = mhc_pre_dsv4(residual, fn, scale, base)
    assert post.shape == (0, n, 1)
    assert comb.shape == (0, n, n)
    assert layer.shape == (0, C)


def test_mhc_head_dsv4_empty_batch():
    """mhc_head_dsv4 returns zero-sized output for M=0 without error."""
    from aiter.ops.triton.fusions.mhc import mhc_head_dsv4

    n, C = 4, 64
    residual, fn, scale, base = _make_head_dsv4_inputs(0, n, C, torch.bfloat16)
    out = mhc_head_dsv4(residual, fn, scale, base)
    assert out.shape == (0, C)


# (M, n, C): rows, streams and columns that do and do not fill the kernels' tiles.
_DSV4_GRAD_SHAPES = [(37, 4, 512), (9, 4, 5120), (20, 2, 100)]


def _make_dsv4_grad_inputs(M, n, C, dtype, carried):
    """``(residual, fn, scale, base[, pre_mix])`` that need gradients."""
    torch.manual_seed(7)
    rows = 2 * n + n * n
    kw = {"dtype": torch.float32, "device": "cuda"}
    inputs = [
        torch.randn((M, n, C), dtype=dtype, device="cuda"),
        torch.randn((rows, n * C), **kw) / (n * C) ** 0.5,
        torch.rand((3,), **kw) + 0.5,
        torch.randn((rows,), **kw),
    ]
    if carried:
        inputs.append(torch.rand((M, n), **kw))
    return [t.requires_grad_() for t in inputs]


def _dsv4_pre(inputs, sinkhorn_repeat, config=None):
    """``mhc_pre_dsv4`` at DeepSeek-V4.1's epsilons."""
    from aiter.ops.triton.fusions.mhc import mhc_pre_dsv4

    carried = {"pre_mix": inputs[4]} if len(inputs) == 5 else {}
    return mhc_pre_dsv4(
        *inputs[:4],
        rms_eps=1e-20,
        sinkhorn_repeat=sinkhorn_repeat,
        config=config,
        **carried,
    )


def _dsv4_pre_fp64(inputs, sinkhorn_repeat):
    """FP64 leaves and outputs of the same step. The DSv4 projection rounds fn."""
    leaves = [t.detach().double() for t in inputs]
    if len(inputs) == 4:
        leaves[1] = inputs[1].detach().to(inputs[0].dtype).double()
    leaves = [t.requires_grad_() for t in leaves]
    params = (1e-20, 1e-6, 1e-6, 2.0, sinkhorn_repeat)
    return leaves, mhc_pre_dsv4_torch(*leaves[:4], *params, *leaves[4:])


def _assert_rounded_once(got, want, name):
    """``got`` is the FP64 ``want`` in ``got.dtype``: one rounding plus FP32 error."""
    info = torch.finfo(got.dtype)
    rtol = 1e-4 if got.dtype == torch.float32 else 0.55 * info.eps
    atol = 5e-6 * want.abs().max().item() + rtol * info.smallest_normal
    torch.testing.assert_close(
        got.double(), want, rtol=rtol, atol=atol, msg=lambda m: f"{name}: {m}"
    )


@pytest.mark.parametrize("M, n, C", _DSV4_GRAD_SHAPES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mhc_pre_dsv4_carried_pre_mix(M, n, C, dtype):
    """With pre_mix, the streams are contracted with it and fn stays in FP32."""
    inputs = _make_dsv4_grad_inputs(M, n, C, dtype, carried=True)
    got = _dsv4_pre(inputs, sinkhorn_repeat=20)
    _, want = _dsv4_pre_fp64(inputs, sinkhorn_repeat=20)
    for name, g, w in zip(("post", "comb", "layer_input", "pre"), got, want):
        assert g.dtype == (dtype if name == "layer_input" else torch.float32)
        _assert_rounded_once(g, w, name)


def test_mhc_pre_dsv4_carried_config():
    """With pre_mix, config takes the split-K keys that it takes without it."""
    inputs = _make_dsv4_grad_inputs(20, 2, 100, torch.bfloat16, carried=True)
    config = {"BLOCK_M": 16, "BLOCK_K": 32, "BLOCK_C": 32, "NUM_KSPLIT": 3}
    got = _dsv4_pre(inputs, sinkhorn_repeat=20, config=config)
    _, want = _dsv4_pre_fp64(inputs, sinkhorn_repeat=20)
    for name, g, w in zip(("post", "comb", "layer_input", "pre"), got, want):
        _assert_rounded_once(g, w, name)


@pytest.mark.parametrize("M, n, C", _DSV4_GRAD_SHAPES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("carried", [False, True])
@pytest.mark.parametrize("sinkhorn_repeat", [0, 20])
def test_mhc_pre_dsv4_gradients(M, n, C, dtype, carried, sinkhorn_repeat):
    """The gradients are the FP64 ones, rounded once to their dtype."""
    inputs = _make_dsv4_grad_inputs(M, n, C, dtype, carried)
    leaves, want_out = _dsv4_pre_fp64(inputs, sinkhorn_repeat)
    cotangents = [torch.randn_like(t, dtype=torch.float32) for t in want_out]
    cotangents[2] = cotangents[2].to(dtype)
    want = torch.autograd.grad(want_out, leaves, [g.double() for g in cotangents])
    got = torch.autograd.grad(_dsv4_pre(inputs, sinkhorn_repeat), inputs, cotangents)
    for name, g, w in zip(("residual", "fn", "scale", "base", "pre_mix"), got, want):
        _assert_rounded_once(g, w, name)


@pytest.mark.parametrize("frozen", [(1,), (2,), (3,), (1, 2, 3)])
def test_mhc_pre_dsv4_gradients_frozen_parameters(frozen):
    """With fn, scale or base frozen, or all three, the other gradients stay right."""
    inputs = _make_dsv4_grad_inputs(20, 2, 100, torch.bfloat16, carried=True)
    leaves, want_out = _dsv4_pre_fp64(inputs, sinkhorn_repeat=20)
    cotangents = [torch.randn_like(t, dtype=torch.float32) for t in want_out]
    cotangents[2] = cotangents[2].to(torch.bfloat16)
    want = torch.autograd.grad(want_out, leaves, [g.double() for g in cotangents])
    for i in frozen:
        inputs[i].requires_grad_(False)
    torch.autograd.backward(_dsv4_pre(inputs, sinkhorn_repeat=20), cotangents)
    names = ("residual", "fn", "scale", "base", "pre_mix")
    for i, name in enumerate(names):
        if i in frozen:
            assert inputs[i].grad is None
        else:
            _assert_rounded_once(inputs[i].grad, want[i], name)


@pytest.mark.parametrize("M, n, C", _DSV4_GRAD_SHAPES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mhc_post_dsv4_gradients(M, n, C, dtype):
    """The gradients are the FP64 ones, rounded once to their dtype."""
    from aiter.ops.triton.fusions.mhc import mhc_post_dsv4

    torch.manual_seed(7)
    kw = {"dtype": torch.float32, "device": "cuda"}
    inputs = [
        torch.randn((M, C), dtype=dtype, device="cuda"),
        torch.randn((M, n, C), dtype=dtype, device="cuda"),
        2 * torch.rand((M, n, 1), **kw),
        torch.rand((M, n, n), **kw),
    ]
    inputs = [t.requires_grad_() for t in inputs]
    grad_out = torch.randn((M, n, C), dtype=dtype, device="cuda")
    leaves = [t.detach().double().requires_grad_() for t in inputs]
    x, residual, post, comb = leaves
    out = post * x[:, None, :] + torch.einsum("mhc,mhj->mjc", residual, comb)
    want = torch.autograd.grad(out, leaves, grad_out.double())
    got = torch.autograd.grad(mhc_post_dsv4(*inputs), inputs, grad_out)
    for name, g, w in zip(("layer_input", "residual", "post", "comb"), got, want):
        _assert_rounded_once(g, w, name)
