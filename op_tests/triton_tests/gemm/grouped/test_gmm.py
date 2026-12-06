# SPDX-License-Identifier: MIT
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.


# Imports.
# ------------------------------------------------------------------------------

# Python standard library
import warnings
from functools import partial

# pytest
import pytest

# PyTorch
import torch
from torch import Tensor

# AITER: Triton kernel wrappers
from aiter.ops.triton.gemm.grouped.gmm import (
    gmm as triton_gmm,
)
from aiter.ops.triton.gemm.grouped.gmm import (
    nptgmm as triton_nptgmm,
)
from aiter.ops.triton.gemm.grouped.gmm import (
    ptgmm as triton_ptgmm,
)
from aiter.ops.triton._gluon_kernels.gfx950.gemm.grouped.gmm_dgrad import gmm_dgrad
from aiter.ops.triton._gluon_kernels.gfx950.gemm.grouped.gmm_fprop import gmm_fprop
from aiter.ops.triton._gluon_kernels.gfx950.gemm.grouped.gmm_wgrad import gmm_wgrad
from aiter.ops.triton.utils._triton.arch_info import get_arch

# AITER: GMM defaults and utility functions
from aiter.ops.triton.utils.gmm_common import (
    DTYPE,
    check_input_device_dtype,
    gen_gmm_tensors,
    gen_tgmm_tensors,
    get_gmm_output,
    get_gmm_shape,
    get_tgmm_bias_grad,
    get_tgmm_output,
    get_tgmm_shape,
)

# Common code shared by GMM and TGMM unit tests.
# ------------------------------------------------------------------------------


# Shapes.

# Shapes used only for test purposes.
# fmt: off
TEST_ONLY_SHAPES: list[tuple[int, int, int, int]] = [
    #  M,    K,    N,   G
    ( 10,    2,    3,   4),
    ( 32,   16,    8,   4),
]
# fmt: on

# Real shapes, used by real models.
# fmt: off
REAL_SHAPES: list[tuple[int, int, int, int]] = [
    #      M,     K,     N,   G
    (  49152,  1408,  2048,  64),  # deepseekv2-16B
    (3145728,  2048,  1408,   8),  # deepseekv2-16B
    (  32768,  6144, 16384,   8),  # Mixtral 8x22B
    (  32768, 16384,  6144,   8),  # Mixtral 8x22B
]
# fmt: on

# Test shapes are test only + real ones.
TEST_SHAPES: list[tuple[int, int, int, int]] = TEST_ONLY_SHAPES + REAL_SHAPES

# Other production workload: unknown model
#                                                   M,    K,    N,  G
OTHER_REAL_SHAPE: tuple[int, int, int, int] = (267424, 1280, 2560, 32)

# Transpositions.

TRANS_LSH_STR: set[str] = {f"tlhs{b}" for b in ("F", "T")}
TRANS_RHS_STR: set[str] = {f"trhs{b}" for b in ("F", "T")}


def trans_from_str(trans_str: str, tensor_str: str) -> bool:
    assert tensor_str in {"lhs", "rhs"}, f"Invalid tensor string ({tensor_str})."
    return trans_str.replace(f"t{tensor_str}", "") == "T"


trans_lhs_from_str = partial(trans_from_str, tensor_str="lhs")
trans_rhs_from_str = partial(trans_from_str, tensor_str="rhs")


# RNG seed.
RNG_SEED: int = 77

# Number of distinct group sizes for each test shape.
NUM_GROUP_SIZES: int = 3


# Tensor comparison.
def check_tensors(
    actual: Tensor,
    expected: Tensor,
    msg: str,
    atol: float | None = None,
    rtol: float | None = None,
) -> None:
    if atol is None:
        atol = 5e-3
    else:
        assert atol > 0, f"Absolute tolerance must be positive (it's {atol})."
    if rtol is None:
        rtol = 1e-2
    else:
        assert rtol > 0, f"Relative tolerance must be positive (it's {rtol})."
    torch.testing.assert_close(
        actual,
        expected,
        atol=atol,
        rtol=rtol,
        msg=lambda torch_msg: f"{msg}\n\n{torch_msg}\n",
    )


# GMM unit tests.
# ------------------------------------------------------------------------------


def torch_gmm(
    lhs: Tensor,
    rhs: Tensor,
    group_sizes: Tensor,
    preferred_element_type: torch.dtype = DTYPE,
    existing_out: Tensor | None = None,
    bias: Tensor | None = None,
) -> Tensor:
    check_input_device_dtype(lhs, rhs, group_sizes)

    M, K, N, G = get_gmm_shape(lhs, rhs, group_sizes)

    out = get_gmm_output(
        M,
        N,
        preferred_element_type=preferred_element_type,
        device=lhs.device,
        existing_out=existing_out,
    )

    # rhs has three supported storage layouts (see gmm() docstring):
    #   * Non-transposed:        shape (G, K, N), stride (K*N, N, 1).
    #   * Transposed (layout 1): shape (G, K, N), stride (K*N, 1, K).
    #   * Transposed (layout 2): shape (G, N, K), stride (K*N, K, 1).
    # For PyTorch matmul, only the tensor metadata matters: when rhs has shape
    # (G, N, K) (layout 2), we need to transpose rhs[g] from (N, K) to (K, N)
    # before the matmul. For the other two layouts, rhs[g] already has the
    # logical (K, N) shape; PyTorch handles the column-major stride of layout
    # 1 transparently via strides.
    is_rhs_layout_2 = rhs.shape[1] == N and rhs.shape[2] == K

    last_row = 0

    for g in range(G):
        m = int(group_sizes[g].item())

        # Skip group if there are no tokens assigned to the expert.
        if m == 0:
            continue

        start_idx = last_row
        end_idx = last_row + m

        # rhs_g is the (K, N) matrix for group g, regardless of storage layout.
        rhs_g = rhs[g].T if is_rhs_layout_2 else rhs[g]
        result = (lhs[start_idx:end_idx, :] @ rhs_g).to(torch.float32)
        if bias is not None:
            result += bias[g].to(torch.float32)
        out[start_idx:end_idx, :] = result.to(preferred_element_type)

        last_row += m

    return out


@pytest.mark.parametrize("M, K, N, G", TEST_SHAPES)
@pytest.mark.parametrize("trans_rhs_str", TRANS_RHS_STR)
@pytest.mark.parametrize("use_bias", [False, True])
def test_gmm(
    M: int,
    K: int,
    N: int,
    G: int,
    trans_rhs_str: str,
    use_bias: bool,
):
    in_dtype = out_dtype = DTYPE
    trans_rhs = trans_rhs_from_str(trans_rhs_str)

    lhs, rhs, multiple_group_sizes, out_torch, bias = gen_gmm_tensors(
        M,
        K,
        N,
        G,
        NUM_GROUP_SIZES,
        input_type=in_dtype,
        output_type=out_dtype,
        trans_rhs=trans_rhs,
        rng_seed=RNG_SEED,
        unif_group_sizes=True,  # 1st group_sizes in test is evenly distributed
        use_bias=use_bias,
    )
    out_triton = torch.empty_like(out_torch)

    for group_sizes in multiple_group_sizes:
        torch_gmm(
            lhs,
            rhs,
            group_sizes,
            preferred_element_type=out_dtype,
            existing_out=out_torch,
            bias=bias,
        )

        triton_gmm(
            lhs,
            rhs,
            group_sizes,
            bias=bias,
            preferred_element_type=out_dtype,
            existing_out=out_triton,
        )

        m = int(torch.sum(group_sizes).item())

        # Tolerance handling:
        # - Default (no bias): use strict global defaults (atol=5e-3, rtol=1e-2)
        # - With bias: allow slightly looser tolerances due to:
        #   * extra floating point op (add bias)
        #   * large problem sizes and mixed precision
        #   * very small fraction of elements differing by a few bf16/fp16 ULPs
        if use_bias:
            # Base tolerances for bias case.
            atol = 0.02
            rtol = 0.02
        else:
            atol = None
            rtol = None

        check_tensors(
            out_triton[:m],
            out_torch[:m],
            "Triton GMM doesn't match PyTorch reference GMM.",
            atol=atol,
            rtol=rtol,
        )


@pytest.mark.parametrize(
    "M, K, N, G", [OTHER_REAL_SHAPE, OTHER_REAL_SHAPE[:-1] + (17,)]
)
@pytest.mark.parametrize(
    "trans_rhs, alt_trans", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("grid_dim", [None, 240])
@pytest.mark.parametrize("work_stealing", [False, True])
def test_gmm_alt_trans_rhs_int64_group_sizes_grid_dim_override_work_stealing(
    M: int,
    K: int,
    N: int,
    G: int,
    trans_rhs: bool,
    alt_trans: bool,
    grid_dim: int | None,
    work_stealing: bool,
):
    lhs, rhs, multiple_group_sizes, out_torch, _ = gen_gmm_tensors(
        M,
        K,
        N,
        G,
        NUM_GROUP_SIZES,
        group_sizes_dtype=torch.int64,  # feature under test
        trans_rhs=trans_rhs,
        alt_trans=alt_trans,  # feature under test
        rng_seed=RNG_SEED,
        unif_group_sizes=True,
    )
    out_triton = torch.empty_like(out_torch)

    for group_sizes in multiple_group_sizes:
        torch_gmm(lhs, rhs, group_sizes, existing_out=out_torch)

        # Ignore expected warnings about grid dimension override.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore" if grid_dim is not None else "default")
            triton_gmm(
                lhs,
                rhs,
                group_sizes,
                existing_out=out_triton,
                grid_dim=grid_dim,  # feature under test
                work_stealing=work_stealing,  # feature under test
            )

        m = int(torch.sum(group_sizes).item())
        check_tensors(
            out_triton[:m],
            out_torch[:m],
            "Triton GMM doesn't match PyTorch reference GMM.",
        )


# Gluon GMM unit tests (gfx1250 only).
# ------------------------------------------------------------------------------

requires_gfx1250 = pytest.mark.skipif(
    get_arch() != "gfx1250", reason="Gluon GMM requires gfx1250"
)

# M, K, N, G and explicit group sizes (ragged, empty first/middle/last groups,
# K and N tails that are not multiples of the tile sizes). K != N, because K == N
# makes the rhs layouts ambiguous.
# fmt: off
GLUON_GMM_CASES: list[tuple[int, int, int, int, list[int]]] = [
    (128, 128, 96, 4, [32, 32, 32, 32]),
    (203, 100, 136, 5, [37, 0, 91, 75, 0]),
    (96, 64, 80, 3, [0, 0, 96]),
    (96, 64, 80, 3, [96, 0, 0]),
    (257, 192, 96, 4, [1, 130, 0, 126]),
]
# fmt: on

GLUON_RHS_LAYOUTS = [
    (False, False),
    (True, False),
    (True, True),
]  # trans_rhs, alt_trans


def _run_gluon_gmm_case(
    case, trans_rhs, alt_trans, use_bias, dtype, config=None, group_sizes_dtype=None
):
    M, K, N, G, sizes = case
    lhs, rhs, _, out_torch, bias = gen_gmm_tensors(
        M,
        K,
        N,
        G,
        1,
        input_type=dtype,
        output_type=dtype,
        trans_rhs=trans_rhs,
        alt_trans=alt_trans,
        rng_seed=RNG_SEED,
        use_bias=use_bias,
    )
    group_sizes = torch.tensor(
        sizes, dtype=group_sizes_dtype or torch.int32, device=lhs.device
    )
    out_gluon = torch.empty_like(out_torch)

    torch_gmm(
        lhs,
        rhs,
        group_sizes,
        preferred_element_type=dtype,
        existing_out=out_torch,
        bias=bias,
    )
    triton_gmm(
        lhs,
        rhs,
        group_sizes,
        bias=bias,
        preferred_element_type=dtype,
        existing_out=out_gluon,
        config=config,
        backend="gluon",
    )
    check_tensors(
        out_gluon,
        out_torch,
        "Gluon GMM doesn't match PyTorch reference GMM.",
        atol=0.02 if use_bias else None,
        rtol=0.02 if use_bias else None,
    )


@requires_gfx1250
@pytest.mark.parametrize("case", GLUON_GMM_CASES)
@pytest.mark.parametrize("trans_rhs, alt_trans", GLUON_RHS_LAYOUTS)
@pytest.mark.parametrize("use_bias", [False, True])
def test_gmm_gluon(case, trans_rhs: bool, alt_trans: bool, use_bias: bool):
    _run_gluon_gmm_case(case, trans_rhs, alt_trans, use_bias, torch.bfloat16)


@requires_gfx1250
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("group_sizes_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("trans_rhs, alt_trans", GLUON_RHS_LAYOUTS)
def test_gmm_gluon_dtypes(
    dtype: torch.dtype,
    group_sizes_dtype: torch.dtype,
    trans_rhs: bool,
    alt_trans: bool,
):
    _run_gluon_gmm_case(
        GLUON_GMM_CASES[1],
        trans_rhs,
        alt_trans,
        True,
        dtype,
        group_sizes_dtype=group_sizes_dtype,
    )


@requires_gfx1250
@pytest.mark.parametrize(
    "config",
    [
        {"BLOCK_M": 256, "BLOCK_N": 256, "BLOCK_K": 128, "NUM_BUFFERS": 2},
        {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "NUM_BUFFERS": 3},
    ],
)
def test_gmm_gluon_config_override(config: dict[str, int]):
    _run_gluon_gmm_case(
        GLUON_GMM_CASES[4], True, True, False, torch.bfloat16, config=config
    )


# TGMM unit tests.
# ------------------------------------------------------------------------------


def torch_tgmm(
    lhs: Tensor,
    rhs: Tensor,
    group_sizes: Tensor,
    preferred_element_type: torch.dtype = DTYPE,
    existing_out: Tensor | None = None,
    bias_grad: Tensor | None = None,
    accumulate: bool = False,
) -> Tensor:
    check_input_device_dtype(lhs, rhs, group_sizes)

    M, K, N, G = get_tgmm_shape(lhs, rhs, group_sizes)

    out = get_tgmm_output(
        K,
        N,
        G,
        preferred_element_type=preferred_element_type,
        device=lhs.device,
        existing_out=existing_out,
    )

    # Bias gradient handling (test/reference only).
    # Get or validate bias gradient tensor (validates and optionally zeros it).
    compute_bias_grad = bias_grad is not None
    bias_grad = get_tgmm_bias_grad(
        K,
        G,
        device=lhs.device,
        existing_bias_grad=bias_grad,
    )

    # lhs has three supported storage layouts (see ptgmm() / nptgmm() docstring):
    #   * Non-transposed:        shape (K, M), stride (M, 1).
    #   * Transposed (layout 1): shape (K, M), stride (1, K).
    #   * Transposed (layout 2): shape (M, K), stride (K, 1).
    # For PyTorch slicing along the m-dimension we need lhs to logically have
    # shape (K, M). Layout 2 has shape (M, K), so we transpose it. The other
    # two layouts already have shape (K, M); PyTorch handles the column-major
    # stride of layout 1 transparently via strides.
    is_lhs_layout_2 = lhs.shape[0] == M
    lhs_km = lhs.T if is_lhs_layout_2 else lhs

    last_col = 0

    for g in range(G):
        m = int(group_sizes[g].item())

        # Skip group if there are no columns assigned to the group.
        if m == 0:
            continue

        start_idx = last_col
        end_idx = last_col + m
        mm = lhs_km[:, start_idx:end_idx] @ rhs[start_idx:end_idx, :]
        out[g] = mm.to(preferred_element_type)

        # Bias gradient: sum lhs across m-dimension (columns) for each group.
        if compute_bias_grad:
            grad = lhs_km[:, start_idx:end_idx].sum(dim=1, dtype=torch.float32)
            bias_grad[g] += grad

        last_col += m

    return out


@pytest.mark.parametrize("persistent_str", {"p", "np"})
@pytest.mark.parametrize("with_bias_grad", [False, True])
@pytest.mark.parametrize("M, K, N, G", TEST_SHAPES)
@pytest.mark.parametrize("trans_lhs_str", TRANS_LSH_STR)
def test_tgmm(
    persistent_str: str,
    with_bias_grad: bool,
    M: int,
    K: int,
    N: int,
    G: int,
    trans_lhs_str: str,
):
    assert persistent_str in {"p", "np"}
    persistent: bool = persistent_str == "p"

    in_dtype = out_dtype = DTYPE
    trans_lhs = trans_lhs_from_str(trans_lhs_str)

    lhs, rhs, multiple_group_sizes, out_torch, bias_grad_torch = gen_tgmm_tensors(
        M,
        K,
        N,
        G,
        NUM_GROUP_SIZES,
        input_type=in_dtype,
        output_type=out_dtype,
        trans_lhs=trans_lhs,
        rng_seed=RNG_SEED,
        unif_group_sizes=True,  # 1st group_sizes in test is evenly distributed
        use_bias=with_bias_grad,
    )
    out_triton = torch.empty_like(out_torch)
    bias_grad_triton = torch.empty_like(bias_grad_torch) if with_bias_grad else None

    # For big shape (M, K, N, G) = (3145728, 2048, 1408, 8) there are some element
    # mismatches (125 / 23068672 ~ 0.00013%) with absolute error greater than the
    # default tolerance. This behavior is deterministic and, given a RNG seed,
    # always happen for the same output elements. So, absolute tolerance is increased
    # only for this shape.
    atol = 2.5e-2 if M > 1e6 else None

    kernel_wrapper = triton_ptgmm if persistent else triton_nptgmm

    for group_sizes in multiple_group_sizes:
        # Reference implementation.
        torch_tgmm(
            lhs,
            rhs,
            group_sizes,
            bias_grad=bias_grad_torch,
            preferred_element_type=out_dtype,
            existing_out=out_torch,
            accumulate=False,
        )

        # Triton kernel.
        kernel_wrapper(
            lhs,
            rhs,
            group_sizes,
            preferred_element_type=out_dtype,
            existing_out=out_triton,
            bias_grad=bias_grad_triton,
            accumulate=False,
        )
        non_empty_groups = group_sizes > 0

        # Compare TGMM outputs.
        check_tensors(
            out_triton[non_empty_groups],
            out_torch[non_empty_groups],
            f"Triton {'persistent' if persistent else 'non-persistent'} TGMM doesn't match PyTorch reference TGMM.",
            atol=atol,
        )

        # For persistent TGMM, also compare bias gradients on smaller shapes.
        #
        # For very large shapes (e.g., M > 1e6), bias_grad is an extremely long
        # float32 reduction with atomics in the Triton kernel and a different
        # reduction order in the PyTorch reference. Per-element comparisons
        # become dominated by reduction-order noise rather than meaningful
        # correctness checks, so we skip bias_grad comparison there and rely
        # only on the output tensor check above.
        if with_bias_grad and M <= 1e6:
            bias_atol = 1.7
            bias_rtol = 0.1

            check_tensors(
                bias_grad_triton[non_empty_groups],
                bias_grad_torch[non_empty_groups],
                "Triton persistent TGMM bias_grad doesn't match PyTorch reference TGMM bias_grad.",
                atol=bias_atol,
                rtol=bias_rtol,
            )


@pytest.mark.parametrize("persistent_str", {"p", "np"})
@pytest.mark.parametrize("with_bias_grad", [False, True])
def test_tgmm_accumulate(persistent_str: str, with_bias_grad: bool):
    persistent: bool = persistent_str == "p"

    """Test ACCUMULATE semantics for persistent TGMM on a small, focused case."""
    # Use the smallest TEST_ONLY_SHAPES entry to keep runtime low.
    M, K, N, G = TEST_ONLY_SHAPES[0]

    in_dtype = out_dtype = DTYPE

    lhs, rhs, multiple_group_sizes, out_torch, bias_grad_torch = gen_tgmm_tensors(
        M,
        K,
        N,
        G,
        NUM_GROUP_SIZES,
        input_type=in_dtype,
        output_type=out_dtype,
        trans_lhs=False,
        rng_seed=RNG_SEED,
        unif_group_sizes=True,
        use_bias=with_bias_grad,
    )

    # Take a single group_sizes configuration for this targeted test.
    group_sizes = multiple_group_sizes[0]
    non_empty_groups = group_sizes > 0

    # Base output to accumulate into.
    base_out = torch.randn_like(out_torch)

    # Reference: compute TGMM delta into a fresh buffer, then add to base_out.
    delta_ref = torch.empty_like(out_torch)
    torch_tgmm(
        lhs,
        rhs,
        group_sizes,
        preferred_element_type=out_dtype,
        existing_out=delta_ref,
        bias_grad=bias_grad_torch,
        accumulate=False,
    )
    expected = base_out.clone()
    expected[non_empty_groups] = (
        expected[non_empty_groups] + delta_ref[non_empty_groups]
    )

    # Triton PTGMM/NPTGMM with ACCUMULATE=True.
    out_triton = base_out.clone()
    bias_grad_triton = torch.empty_like(bias_grad_torch) if with_bias_grad else None

    if persistent:
        triton_ptgmm(
            lhs,
            rhs,
            group_sizes,
            bias_grad=bias_grad_triton,
            preferred_element_type=out_dtype,
            existing_out=out_triton,
            accumulate=True,
        )
    else:
        triton_nptgmm(
            lhs,
            rhs,
            group_sizes,
            bias_grad=bias_grad_triton,
            preferred_element_type=out_dtype,
            existing_out=out_triton,
            accumulate=True,
        )

    check_tensors(
        out_triton[non_empty_groups],
        expected[non_empty_groups],
        "Triton persistent TGMM ACCUMULATE semantics do not match reference behavior.",
    )

    # Check bias_grad
    if with_bias_grad:
        check_tensors(
            bias_grad_triton[non_empty_groups],
            bias_grad_torch[non_empty_groups],
            "Triton persistent TGMM bias_grad with ACCUMULATE=True does not match reference.",
        )


@pytest.mark.parametrize("persistent_str", {"p", "np"})
@pytest.mark.parametrize(
    "M, K, N, G", [OTHER_REAL_SHAPE, OTHER_REAL_SHAPE[:-1] + (13,)]
)
@pytest.mark.parametrize(
    "trans_lhs, alt_trans", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("grid_dim", [None, 228])
def test_tgmm_alt_trans_lhs_int64_group_sizes_grid_dim_override(
    persistent_str: str,
    M: int,
    K: int,
    N: int,
    G: int,
    trans_lhs: bool,
    alt_trans: bool,
    grid_dim: int | None,
):
    assert persistent_str in {"p", "np"}
    persistent: bool = persistent_str == "p"
    has_grid_dim: bool = grid_dim is not None

    if not persistent and has_grid_dim:
        pytest.skip("Grid dimension override is only applicable to persistent TGMM.")

    lhs, rhs, multiple_group_sizes, out_torch, _ = gen_tgmm_tensors(
        M,
        K,
        N,
        G,
        NUM_GROUP_SIZES,
        group_sizes_dtype=torch.int64,  # feature under test
        trans_lhs=trans_lhs,
        alt_trans=alt_trans,  # feature under test
        rng_seed=RNG_SEED,
        unif_group_sizes=True,
    )
    out_triton = torch.empty_like(out_torch)

    for group_sizes in multiple_group_sizes:
        torch_tgmm(lhs, rhs, group_sizes, existing_out=out_torch)

        if persistent:
            # Ignore expected warnings about grid dimension override.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore" if has_grid_dim else "default")
                triton_ptgmm(
                    lhs,
                    rhs,
                    group_sizes,
                    existing_out=out_triton,
                    grid_dim=grid_dim,  # feature under test
                )
        else:
            triton_nptgmm(lhs, rhs, group_sizes, existing_out=out_triton)

        non_empty_groups = group_sizes > 0
        check_tensors(
            out_triton[non_empty_groups],
            out_torch[non_empty_groups],
            f"Triton {'persistent' if persistent else 'non-persistent'} TGMM doesn't match PyTorch reference TGMM.",
        )


# Gluon fprop / dgrad / wgrad grouped GEMM unit tests (gfx950 only).
# ------------------------------------------------------------------------------

requires_gfx950 = pytest.mark.skipif(
    get_arch() != "gfx950", reason="Gluon grouped GMM requires gfx950"
)

# Fprop: Y = X @ W^T. Requires N % 256 == 0, K % 64 == 0, K // 64 >= 2.
# fmt: off
FPROP_SHAPES: list[tuple[int, int, int, int]] = [
    #  GM,    N,    K,   G
    (16384, 8192, 4096,  16),
    ( 8192, 4096, 4096,   8),
    ( 4096, 4096, 4096,   4),
    (  256, 4096, 4096,  16),
]
# fmt: on

# Dgrad: dX = dY @ W. Requires K % 256 == 0, N % 64 == 0, N // 64 >= 2.
# fmt: off
DGRAD_SHAPES: list[tuple[int, int, int, int]] = [
    #  GM,    N,    K,   G
    (16384, 8192, 4096,  16),
    ( 8192, 4096, 4096,   8),
    ( 4096, 4096, 4096,   4),
    (  256, 4096, 4096,  16),
]
# fmt: on

# fmt: off
WGRAD_SHAPES: list[tuple[int, int, int, int]] = [
    #  GM,    N,    K,   G
    (16384, 8192, 4096,  16),
    ( 8192, 4096, 4096,   8),
    (16384, 6144, 3072,  32),
    ( 4096, 4096, 4096,   4),
    (  256, 4096, 4096,  16),  # small M per group
]
# fmt: on


def _even_splits(gm: int, g: int, device: torch.device) -> Tensor:
    base, rem = divmod(gm, g)
    sizes = [base + (1 if i < rem else 0) for i in range(g)]
    return torch.tensor(sizes, dtype=torch.int32, device=device)


def _torch_fprop_ref(
    x: Tensor,
    w: Tensor,
    split_sizes: Tensor,
) -> Tensor:
    GM = x.shape[0]
    N = w.shape[1]
    ref = torch.zeros(GM, N, dtype=torch.float32, device=x.device)
    row = 0
    for g, rows in enumerate(split_sizes.tolist()):
        rows = int(rows)
        if rows > 0:
            ref[row : row + rows] = x[row : row + rows].float() @ w[g].float().T
        row += rows
    return ref


def _torch_dgrad_ref(
    dy: Tensor,
    w: Tensor,
    split_sizes: Tensor,
) -> Tensor:
    GM = dy.shape[0]
    K = w.shape[2]
    ref = torch.zeros(GM, K, dtype=torch.float32, device=dy.device)
    row = 0
    for g, rows in enumerate(split_sizes.tolist()):
        rows = int(rows)
        if rows > 0:
            ref[row : row + rows] = dy[row : row + rows].float() @ w[g].float()
        row += rows
    return ref


@requires_gfx950
@pytest.mark.parametrize("GM, N, K, G", FPROP_SHAPES)
def test_gmm_fprop(GM: int, N: int, K: int, G: int):
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(RNG_SEED)
    x = torch.randn(GM, K, dtype=torch.bfloat16, device=device, generator=gen)
    w = torch.randn(G, N, K, dtype=torch.bfloat16, device=device, generator=gen)
    splits = _even_splits(GM, G, device)

    ref = _torch_fprop_ref(x, w, splits)
    out = gmm_fprop(x, w, splits)

    torch.cuda.synchronize()
    check_tensors(
        out.float(),
        ref,
        f"Gluon fprop GMM doesn't match reference (GM={GM}, N={N}, K={K}, G={G}).",
        atol=0.02,
        rtol=0.02,
    )


@requires_gfx950
@pytest.mark.parametrize("GM, N, K, G", DGRAD_SHAPES)
def test_gmm_dgrad(GM: int, N: int, K: int, G: int):
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(RNG_SEED)
    dy = torch.randn(GM, N, dtype=torch.bfloat16, device=device, generator=gen)
    w = torch.randn(G, N, K, dtype=torch.bfloat16, device=device, generator=gen)
    splits = _even_splits(GM, G, device)

    ref = _torch_dgrad_ref(dy, w, splits)
    out = gmm_dgrad(dy, w, splits)

    torch.cuda.synchronize()
    check_tensors(
        out.float(),
        ref,
        f"Gluon dgrad GMM doesn't match reference (GM={GM}, N={N}, K={K}, G={G}).",
        atol=0.02,
        rtol=0.02,
    )


def _torch_wgrad_ref(
    dy: Tensor, x: Tensor, split_sizes: Tensor, dw_init: Tensor | None = None
) -> Tensor:
    G = split_sizes.shape[0]
    N = dy.shape[1]
    K = x.shape[1]
    ref = (
        dw_init.clone().float()
        if dw_init is not None
        else torch.zeros(G, N, K, dtype=torch.float32, device=dy.device)
    )
    row = 0
    for g, rows in enumerate(split_sizes.tolist()):
        rows = int(rows)
        if rows > 0:
            ref[g] += dy[row : row + rows].float().T @ x[row : row + rows].float()
        row += rows
    return ref


@requires_gfx950
@pytest.mark.parametrize("GM, N, K, G", WGRAD_SHAPES)
@pytest.mark.parametrize("accum", [False, True])
def test_gmm_wgrad(GM: int, N: int, K: int, G: int, accum: bool):
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(RNG_SEED)
    dy = torch.randn(GM, N, dtype=torch.bfloat16, device=device, generator=gen)
    x = torch.randn(GM, K, dtype=torch.bfloat16, device=device, generator=gen)
    splits = _even_splits(GM, G, device)

    if accum:
        dw = torch.randn(G, N, K, dtype=torch.float32, device=device, generator=gen)
        ref = _torch_wgrad_ref(dy, x, splits, dw_init=dw)
        out = gmm_wgrad(dy, x, splits, dw=dw, accum=True)
    else:
        ref = _torch_wgrad_ref(dy, x, splits)
        out = gmm_wgrad(dy, x, splits, accum=False)

    torch.cuda.synchronize()
    check_tensors(
        out,
        ref,
        f"Gluon wgrad GMM doesn't match reference (GM={GM}, N={N}, K={K}, G={G}, accum={accum}).",
        atol=0.02,
        rtol=0.02,
    )
