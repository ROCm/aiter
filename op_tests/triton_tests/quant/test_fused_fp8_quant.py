import pytest
import torch
import torch.nn.functional as F

import aiter
import aiter as rocm_aiter
from aiter.ops.triton.quant.fused_fp8_quant import (
    fused_flatten_fp8_group_quant,
    fused_reduce_act_mul_fp8_group_quant,
    fused_reduce_rms_fp8_group_quant,
    fused_rms_add_rms_fp8_group_quant,
    fused_rms_fp8_group_quant,
    fused_rms_fp8_per_tensor_static_quant,
    fused_silu_mul_fp8_per_tensor_static_quant,
)
from aiter.test_common import (
    assertAllclose,
)
from op_tests.triton_tests.utils.types import with_default_dtype

rocm_aiter_fp8_dtype = rocm_aiter.dtypes.fp8


def rmsnorm(input, weight, eps=1e-6):
    row_norm = input * input
    row_norm = torch.sum(row_norm, dim=-1)
    norm_factor = torch.rsqrt((row_norm / input.shape[1]) + eps)
    rms_norm = input * norm_factor[:, None] * weight[None, :]
    return rms_norm


def per_token_fp8_group_quant(x, dtype_quant, group_size=128):
    DTYPE_MAX = torch.finfo(dtype_quant).max
    M, N = x.shape
    if N % group_size > 0:
        num_pad = group_size - (N % group_size)
        x_reshape = F.pad(x, (0, num_pad, 0, 0), "constant", 0)
        x_reshape = x_reshape.reshape(
            M, (N + group_size - 1) // group_size, group_size
        ).to(torch.float32)
    else:
        x_reshape = x.reshape(M, N // group_size, group_size).to(torch.float32)
    x_max = torch.max(torch.abs(x_reshape), dim=-1, keepdim=True)[0]
    x_max = torch.where(x_max < 1e-10, 1e-10, x_max).to(torch.float32)
    x_scale = x_max / DTYPE_MAX
    scale_recip = 1.0 / x_scale
    x_quant = torch.clamp(x_reshape * scale_recip, -DTYPE_MAX, DTYPE_MAX).to(
        dtype_quant
    )
    x_quant = x_quant.reshape(M, (N + group_size - 1) // group_size * group_size)[:, :N]
    x_scale = x_scale.squeeze(-1)

    return x_quant, x_scale


def per_tensor_fp8_static_quant(x, dtype_quant, x_scale):
    DTYPE_MAX = torch.finfo(dtype_quant).max
    scale_recip = 1.0 / x_scale
    x_quant = torch.clamp(x * scale_recip, -DTYPE_MAX, DTYPE_MAX).to(dtype_quant)
    return x_quant


def upcast(x, s, dtype, group_size=128):
    x_N = x.shape[1]
    x = x.reshape(-1, x_N // group_size, group_size).to(torch.float32) * s.reshape(
        -1, s.shape[1], 1
    )
    x = x.reshape(-1, x_N)
    return x.to(dtype=dtype)


def run_torch_rms_fp8_group_quant(
    x1, w1, eps1, x2, w2, eps2, res1, dtype_quant, group_size
):
    s = x1 + res1
    y1 = rmsnorm(s, w1, eps1)
    y2 = rmsnorm(x2, w2, eps2)
    y1_q, y1_s = per_token_fp8_group_quant(y1, dtype_quant, group_size)
    return (y1_q, y1_s), y1.to(x1.dtype), y2.to(x1.dtype), s.to(x1.dtype)


def generate_fused_rms_quant_data(M, N1, N2, dtype=torch.bfloat16):
    x1 = torch.randn((M, N1), dtype=dtype, device="cuda") / 10
    x2 = torch.randn((M, N2), dtype=dtype, device="cuda") / 10
    w1 = torch.ones((N1,), dtype=torch.float32, device="cuda")
    w2 = torch.ones((N2,), dtype=torch.float32, device="cuda")
    res1 = torch.randn((M, N1), dtype=dtype, device="cuda") / 10
    return x1, w1, x2, w2, res1


def run_torch_rms_fp8_per_tensor_static_quant(
    x1, w1, eps1, x2, w2, eps2, res1, dtype_quant, x1_scale
):
    s = x1 + res1
    y1 = rmsnorm(s, w1, eps1)
    y2 = rmsnorm(x2, w2, eps2)
    y1_q = per_tensor_fp8_static_quant(y1, dtype_quant, x1_scale)
    return y1_q, y1.to(x1.dtype), y2.to(x1.dtype), s.to(x1.dtype)


@pytest.mark.parametrize("M", [1, 32, 256])
@pytest.mark.parametrize("N1, N2", [(128, 128), (128, 7168), (7168, 7168)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_rms_fp8_per_tensor_static_quant(M: int, N1: int, N2: int, dtype):
    torch.manual_seed(0)
    dtype_quant = aiter.dtypes.fp8
    scale = torch.randn(1, dtype=torch.float32, device="cuda")
    x1, w1, x2, w2, res1 = generate_fused_rms_quant_data(M, N1, N2, dtype)

    (
        y1_q_torch,
        y1_torch,
        y2_torch,
        y1_res_torch,
    ) = run_torch_rms_fp8_per_tensor_static_quant(
        x1, w1, 1e-6, x2, w2, 1e-6, res1, dtype_quant, scale
    )

    (
        y1_q_triton,
        y1_triton,
        y2_triton,
        y1_res_triton,
    ) = fused_rms_fp8_per_tensor_static_quant(
        x1,
        w1,
        1e-6,
        scale,
        inp2=x2,
        inp2_weight=w2,
        inp2_epsilon=1e-6,
        dtype_quant=dtype_quant,
        res1=res1,
        output_unquantized_inp1=True,
    )

    torch.testing.assert_close(y1_torch, y1_triton, atol=0.1, rtol=0.1)
    torch.testing.assert_close(y2_torch, y2_triton, atol=0.1, rtol=0.1)
    torch.testing.assert_close(y1_res_torch, y1_res_triton, atol=0.1, rtol=0.1)

    y1_upcast_torch = y1_q_torch.to(torch.float32) * scale
    y1_upcast_triton = y1_q_triton.to(torch.float32) * scale
    torch.testing.assert_close(y1_upcast_torch, y1_upcast_triton, atol=0.1, rtol=0.1)


@pytest.mark.parametrize("M", [1, 32, 256])
@pytest.mark.parametrize("N1, N2", [(128, 128), (128, 7168), (7168, 7168)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_rms_fp8_group_quant(M: int, N1: int, N2: int, dtype):
    torch.manual_seed(0)
    group_size = 128
    dtype_quant = aiter.dtypes.fp8
    x1, w1, x2, w2, res1 = generate_fused_rms_quant_data(M, N1, N2, dtype)

    (
        (y1_q_torch, y1_s_torch),
        y1_torch,
        y2_torch,
        y1_res_torch,
    ) = run_torch_rms_fp8_group_quant(
        x1, w1, 1e-6, x2, w2, 1e-6, res1, dtype_quant, group_size
    )

    (
        (y1_q_triton, y1_s_triton),
        y1_triton,
        y2_triton,
        y1_res_triton,
    ) = fused_rms_fp8_group_quant(
        x1,
        w1,
        1e-6,
        inp2=x2,
        inp2_weight=w2,
        inp2_epsilon=1e-6,
        group_size=group_size,
        dtype_quant=dtype_quant,
        res1=res1,
        output_unquantized_inp1=True,
    )

    torch.testing.assert_close(y1_torch, y1_triton, atol=0.1, rtol=0.1)
    torch.testing.assert_close(y2_torch, y2_triton, atol=0.1, rtol=0.1)
    torch.testing.assert_close(y1_res_torch, y1_res_triton, atol=0.1, rtol=0.1)

    y1_upcast_torch = upcast(
        y1_q_torch, y1_s_torch, dtype=torch.float32, group_size=group_size
    )
    y1_upcast_triton = upcast(
        y1_q_triton, y1_s_triton, dtype=torch.float32, group_size=group_size
    )
    torch.testing.assert_close(y1_upcast_torch, y1_upcast_triton, atol=0.1, rtol=0.1)


def rmsnorm_fp8_quantization_ref(x, w, x_scale, eps, rocm_fp8_dtype):
    rms_out = rmsnorm(x.to(torch.float32), w.to(torch.float32), eps).to(x.dtype)
    quant_out = per_tensor_fp8_static_quant(
        rms_out.to(torch.float32), rocm_fp8_dtype, x_scale.to(torch.float32)
    )
    return quant_out, rms_out


def triton_rmsnorm_fp8_quantization_fuse(x, w, x_scale, eps, rocm_fp8_dtype):
    quant_out, rms_out, _, _ = fused_rms_fp8_per_tensor_static_quant(
        x,
        w,
        eps,
        x_scale,
        None,
        None,
        eps,
        dtype_quant=rocm_fp8_dtype,
        res1=None,
        output_unquantized_inp1=True,
        rmsnorm_convert_to_inp1_type=True,
    )
    return quant_out, rms_out


@pytest.mark.parametrize(
    "m, n", [(m, n) for m in [1, 2, 4, 8, 256, 1024, 8192] for n in [128, 4096, 8192]]
)
def test_rmsnorm_quant_fuse(m, n):
    torch.manual_seed(0)
    eps = 0.0012
    rocm_fp8_dtype = rocm_aiter_fp8_dtype

    x_shape = (m, n)
    dtype = torch.bfloat16
    x = torch.randn(x_shape, dtype=dtype, device="cuda")
    w = torch.ones(n, dtype=dtype, device="cuda")

    DTYPE_MAX = (
        torch.finfo(rocm_fp8_dtype).max
        if torch.is_floating_point(x)
        else torch.iinfo(rocm_fp8_dtype).max
    )

    # calculate the correct scale value
    rms_out = rmsnorm(x.to(torch.float32), w.to(torch.float32), eps)
    rms_out_abs = torch.abs(rms_out)
    rms_out_abs_max = torch.max(rms_out_abs)
    scale_val = rms_out_abs_max / DTYPE_MAX
    x_scale = torch.tensor((scale_val), dtype=torch.float32, device="cuda")

    fp8_x_ref, rms_out_ref = rmsnorm_fp8_quantization_ref(
        x, w, x_scale, eps, rocm_fp8_dtype
    )
    fp8_x, rms_out = triton_rmsnorm_fp8_quantization_fuse(
        x, w, x_scale, eps, rocm_fp8_dtype
    )

    assertAllclose(rms_out, rms_out_ref)
    assertAllclose(fp8_x.to(torch.float32), fp8_x_ref.to(torch.float32))


# Inductor passes a Python float epsilon to a user Triton kernel as fp64. Before the
# fix that promoted the norm to fp64, which fails to compile on the base for these
# calls (Triton cannot convert fp64 to fp8 e4m3fnuz on gfx942) or diverges from the
# reference. Each call is compiled and checked against the PyTorch reference.
_COMPILE_EPS = 1e-5


def _compile_inputs(M=256, N=4096, dtype=torch.bfloat16):
    torch._dynamo.reset()
    torch.manual_seed(0)
    x = torch.randn((M, N), dtype=dtype, device="cuda") / 10
    w = torch.randn((N,), dtype=torch.float32, device="cuda")
    res = torch.randn((M, N), dtype=dtype, device="cuda") / 10
    return x, w, res


def test_fused_rms_fp8_per_tensor_static_quant_torch_compile():
    dtype_quant = aiter.dtypes.fp8
    x, w, res = _compile_inputs()
    scale = torch.tensor([0.01], dtype=torch.float32, device="cuda")

    def fn(x, w, res, scale):
        q, y, _, s = fused_rms_fp8_per_tensor_static_quant(
            x,
            w,
            _COMPILE_EPS,
            scale,
            dtype_quant=dtype_quant,
            res1=res,
            output_unquantized_inp1=True,
        )
        return q, y, s

    q, y, s = torch.compile(fn, fullgraph=True)(x, w, res, scale)
    q_ref, y_ref, _, s_ref = run_torch_rms_fp8_per_tensor_static_quant(
        x, w, _COMPILE_EPS, x, w, _COMPILE_EPS, res, dtype_quant, scale
    )

    torch.testing.assert_close(y, y_ref, atol=0.1, rtol=0.1)
    torch.testing.assert_close(s, s_ref, atol=0.1, rtol=0.1)
    torch.testing.assert_close(
        q.to(torch.float32) * scale, q_ref.to(torch.float32) * scale, atol=0.1, rtol=0.1
    )


def test_fused_rms_fp8_group_quant_torch_compile():
    group_size = 128
    dtype_quant = aiter.dtypes.fp8
    x, w, res = _compile_inputs()

    def fn(x, w, res):
        (q, qs), y, _, s = fused_rms_fp8_group_quant(
            x,
            w,
            _COMPILE_EPS,
            group_size=group_size,
            dtype_quant=dtype_quant,
            res1=res,
            output_unquantized_inp1=True,
        )
        return q, qs, y, s

    q, qs, y, s = torch.compile(fn, fullgraph=True)(x, w, res)
    (q_ref, qs_ref), y_ref, _, s_ref = run_torch_rms_fp8_group_quant(
        x, w, _COMPILE_EPS, x, w, _COMPILE_EPS, res, dtype_quant, group_size
    )

    torch.testing.assert_close(y, y_ref, atol=0.1, rtol=0.1)
    torch.testing.assert_close(s, s_ref, atol=0.1, rtol=0.1)
    torch.testing.assert_close(
        upcast(q, qs, dtype=torch.float32, group_size=group_size),
        upcast(q_ref, qs_ref, dtype=torch.float32, group_size=group_size),
        atol=0.1,
        rtol=0.1,
    )


def _assert_transpose_scale_layout(
    y1_s_transposed, y1_s_orig, M, num_bs_cols, is_x_scale_strided
):
    """Shared layout checks for transpose_scale=True under both presentations.

    Both is_x_scale_strided modes return the SAME column-major scale bytes; they
    differ only in stride(0), which is how the CK bpreshuffle GEMM detects the
    layout (PR #4406: is_x_scale_tranposed = x_scale.stride(0) != 1). In either
    mode, reading the storage column-major (strides (1, M)) recovers the
    row-major reference scale -- i.e. no scale value is ever scrambled.
    """
    assert y1_s_transposed.shape == (M, num_bs_cols)

    if is_x_scale_strided:
        # Strided column-major view: logical values match the reference directly;
        # strides (1, M) and the transpose is contiguous.
        torch.testing.assert_close(y1_s_transposed, y1_s_orig, atol=0, rtol=0)
        if num_bs_cols > 1 and M > 1:
            assert y1_s_transposed.stride() == (1, M)
            assert y1_s_transposed.T.is_contiguous()
            torch.testing.assert_close(
                y1_s_transposed, y1_s_orig.t().contiguous().t(), atol=0, rtol=0
            )
    else:
        # Default contiguous view: strides (num_bs_cols, 1); bit-exact with the
        # trans->contig->view form of the reference scale.
        assert y1_s_transposed.is_contiguous()
        assert y1_s_transposed.stride() == (num_bs_cols, 1)
        torch.testing.assert_close(
            y1_s_transposed,
            y1_s_orig.t().contiguous().view(M, num_bs_cols),
            atol=0,
            rtol=0,
        )

    # Shared invariant: reading the storage column-major recovers the reference,
    # regardless of how the flag presents it (this is what #4406 does for the GEMM).
    if num_bs_cols > 1 and M > 1:
        recovered = torch.as_strided(y1_s_transposed, (M, num_bs_cols), (1, M))
        torch.testing.assert_close(recovered, y1_s_orig, atol=0, rtol=0)


@pytest.mark.parametrize("M", [1, 32, 256])
@pytest.mark.parametrize("N1, N2", [(128, 128), (128, 7168), (7168, 7168)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("is_x_scale_strided", [False, True])
def test_fused_rms_fp8_group_quant_transpose_scale(
    M: int, N1: int, N2: int, dtype, is_x_scale_strided: bool
):
    """transpose_scale=True returns the (M, num_bs_cols) scale in column-major
    storage. is_x_scale_strided selects the presentation of the same bytes:
      False (default): contiguous view, strides (num_bs_cols, 1)  -> trans->contig->view
      True:            strided view,   strides (1, M)             -> trans->contig->trans
    Both are consumed by the CK bpreshuffle GEMM (PR #4406) via
    is_x_scale_tranposed = x_scale.stride(0) != 1.
    """
    torch.manual_seed(0)
    group_size = 128
    dtype_quant = aiter.dtypes.fp8
    x1, w1, x2, w2, res1 = generate_fused_rms_quant_data(M, N1, N2, dtype)

    # Call with transpose_scale=False (original behavior)
    (y1_q_orig, y1_s_orig), y1_orig, y2_orig, y1_res_orig = fused_rms_fp8_group_quant(
        x1,
        w1,
        1e-6,
        inp2=x2,
        inp2_weight=w2,
        inp2_epsilon=1e-6,
        group_size=group_size,
        dtype_quant=dtype_quant,
        res1=res1,
        output_unquantized_inp1=True,
        transpose_scale=False,
    )

    # Call with transpose_scale=True
    (
        (y1_q_transposed, y1_s_transposed),
        y1_transposed,
        y2_transposed,
        y1_res_transposed,
    ) = fused_rms_fp8_group_quant(
        x1,
        w1,
        1e-6,
        inp2=x2,
        inp2_weight=w2,
        inp2_epsilon=1e-6,
        group_size=group_size,
        dtype_quant=dtype_quant,
        res1=res1,
        output_unquantized_inp1=True,
        transpose_scale=True,
        is_x_scale_strided=is_x_scale_strided,
    )

    num_bs_cols = (N1 + group_size - 1) // group_size

    # Default path is row-major contiguous.
    assert y1_s_orig.shape == (
        M,
        num_bs_cols,
    ), f"Expected shape (M, num_bs_cols), got {y1_s_orig.shape}"
    assert y1_s_orig.stride() == (num_bs_cols, 1)
    assert y1_s_orig.is_contiguous()

    # transpose_scale=True layout checks (both is_x_scale_strided modes).
    _assert_transpose_scale_layout(
        y1_s_transposed, y1_s_orig, M, num_bs_cols, is_x_scale_strided
    )

    # Verify that other outputs are identical
    # For fp8 tensors, use exact bitwise comparison
    torch.testing.assert_close(y1_q_transposed, y1_q_orig, atol=0, rtol=0)
    torch.testing.assert_close(y1_transposed, y1_orig, atol=0.1, rtol=0.1)
    torch.testing.assert_close(y2_transposed, y2_orig, atol=0.1, rtol=0.1)
    torch.testing.assert_close(y1_res_transposed, y1_res_orig, atol=0.1, rtol=0.1)


def run_torch_flatten_fp8_group_quant(x, dtype_quant, group_size):
    y_q, y_s = per_token_fp8_group_quant(
        x.reshape(x.shape[0], -1), dtype_quant, group_size
    )
    return y_q, y_s


@pytest.mark.parametrize("M", [1, 32, 256])
@pytest.mark.parametrize("N1, N2", [(16, 128), (16, 7168)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_flatten_fp8_group_quant(M: int, N1: int, N2: int, dtype):
    torch.manual_seed(0)
    group_size = 128
    dtype_quant = aiter.dtypes.fp8
    x = torch.randn((N1, M, N2), dtype=dtype, device="cuda") / 10
    x = x.transpose(0, 1)

    y_q_torch, y_s_torch = run_torch_flatten_fp8_group_quant(x, dtype_quant, group_size)

    y_q_triton, y_s_triton = fused_flatten_fp8_group_quant(
        x,
        group_size=group_size,
        dtype_quant=dtype_quant,
    )

    y_upcast_torch = upcast(
        y_q_torch, y_s_torch, dtype=torch.float32, group_size=group_size
    )
    y_upcast_triton = upcast(
        y_q_triton, y_s_triton, dtype=torch.float32, group_size=group_size
    )
    torch.testing.assert_close(y_upcast_torch, y_upcast_triton, atol=0.1, rtol=0.1)


@pytest.mark.parametrize("M", [1, 32, 256])
@pytest.mark.parametrize("N1, N2", [(16, 128)])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_fused_flatten_fp8_group_quant_transpose_scale(M: int, N1: int, N2: int, dtype):
    """transpose_scale=True returns the same logical (M, num_bs_cols) scale
    tensor as the default path, but in column-major storage so consumers like
    CK bpreshuffle GEMM can read the transposed layout without an extra
    .transpose(-1, -2).contiguous() copy.
    """
    torch.manual_seed(0)
    group_size = 128
    dtype_quant = aiter.dtypes.fp8
    x = torch.randn((N1, M, N2), dtype=dtype, device="cuda") / 10
    x = x.transpose(0, 1)

    y_q_default, y_s_default = fused_flatten_fp8_group_quant(
        x,
        group_size=group_size,
        dtype_quant=dtype_quant,
        transpose_scale=False,
    )

    y_q_transposed, y_s_transposed = fused_flatten_fp8_group_quant(
        x,
        group_size=group_size,
        dtype_quant=dtype_quant,
        transpose_scale=True,
    )

    num_bs_cols = (N1 * N2 + group_size - 1) // group_size

    # Public shape is identical for both paths.
    assert y_s_default.shape == (M, num_bs_cols)
    assert y_s_transposed.shape == (M, num_bs_cols)

    # Default path is row-major contiguous: strides (num_bs_cols, 1).
    assert y_s_default.stride() == (num_bs_cols, 1)
    assert y_s_default.is_contiguous()

    # transpose_scale=True path is column-major: strides (1, M).
    # Underlying (num_bs_cols, M) buffer is row-major (and therefore .T is
    # contiguous), which is exactly the layout the CK bpreshuffle GEMM
    # consumer can read directly.
    assert y_s_transposed.stride() == (1, M)
    assert y_s_transposed.T.is_contiguous()

    # Logical values at [m, n] match between the two paths element-wise — the
    # flag only changes physical layout, not the per-token-group scales.
    torch.testing.assert_close(y_s_transposed, y_s_default, atol=0, rtol=0)

    # FP8 quantized tensor is bit-identical between the two paths.
    torch.testing.assert_close(y_q_transposed, y_q_default, atol=0, rtol=0)


def run_torch_reduce_act_mul_fp8_group_quant(
    x, x2, activation, dtype, dtype_quant, group_size=128
):
    torch.manual_seed(0)
    x = x.clone()
    y2 = None
    if x.dim() == 3:
        x = x.sum(axis=0)
        y2 = x2.sum(axis=0).to(dtype=dtype)
    else:
        assert x2 is None, "x2 must be None in x.dim() == 2 cases"
    n = x.shape[1] // 2
    x, x_mul = x.split([n, n], dim=-1)
    if activation == "silu":
        x = F.silu(x) * x_mul
    elif activation == "gelu":
        x = F.gelu(x) * x_mul
    elif activation == "gelu_tanh":
        x = F.gelu(x, approximate="tanh") * x_mul
    else:
        raise ValueError(f"unknown activation {activation}")

    y_q, y_s = per_token_fp8_group_quant(x, dtype_quant, group_size)

    return (y_q, y_s), y2


def generate_fused_reduce_act_mul_fp8_group_quant(
    M: int,
    N1: int,
    dtype=torch.bfloat16,
    SPK: int = 1,
    N2: int = 1,
):
    if SPK == 1:
        x = torch.randn((M, N1 * 2), dtype=dtype, device="cuda") / 10
    else:
        x = torch.randn((SPK, M, N1 * 2), dtype=torch.float32, device="cuda") / 10
    x2 = None
    if SPK > 1:
        x2 = torch.randn((SPK, M, N2), dtype=torch.float32, device="cuda") / 10

    return x, x2


@pytest.mark.parametrize("M", [1, 32, 256, 131072])
@pytest.mark.parametrize("N1, N2", [(256, 256)])
@pytest.mark.parametrize("SPK", [1, 4, 14])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("activation", ["silu", "gelu"])
def test_fused_reduce_act_mul_fp8_group_quant(
    M: int, N1: int, N2: int, SPK: int, dtype, activation
):
    torch.manual_seed(0)
    group_size = 128
    dtype_quant = aiter.dtypes.fp8

    x, x2 = generate_fused_reduce_act_mul_fp8_group_quant(
        M, N1, dtype=dtype, SPK=SPK, N2=N2
    )

    (y_q_torch, y_s_torch), y2_torch = run_torch_reduce_act_mul_fp8_group_quant(
        x, x2, activation, dtype, dtype_quant, group_size
    )

    (y_q_triton, y_s_triton), y2_triton = fused_reduce_act_mul_fp8_group_quant(
        x,
        activation=activation,
        x2=x2,
        group_size=group_size,
        dtype_quant=dtype_quant,
        dtype=dtype,
    )

    torch.testing.assert_close(y2_torch, y2_triton, atol=0.1, rtol=0.1)

    y_upcast_torch = upcast(
        y_q_torch, y_s_torch, dtype=torch.float32, group_size=group_size
    )
    y_upcast_triton = upcast(
        y_q_triton, y_s_triton, dtype=torch.float32, group_size=group_size
    )
    torch.testing.assert_close(y_upcast_torch, y_upcast_triton, atol=0.1, rtol=0.1)


def test_fused_reduce_act_mul_fp8_group_quant_dtype_none():
    """With dtype=None, y2 has the dtype of x2, not the default dtype."""
    torch.manual_seed(0)
    group_size = 128
    dtype_quant = aiter.dtypes.fp8
    x, x2 = generate_fused_reduce_act_mul_fp8_group_quant(32, 256, SPK=4, N2=256)
    _, y2_torch = run_torch_reduce_act_mul_fp8_group_quant(
        x, x2, "silu", x2.dtype, dtype_quant, group_size
    )

    # x2 is float32, the usual default dtype. A float64 default makes the test
    # fail if y2 takes the default dtype.
    with with_default_dtype(torch.float64):
        _, y2_triton = fused_reduce_act_mul_fp8_group_quant(
            x,
            activation="silu",
            x2=x2,
            group_size=group_size,
            dtype_quant=dtype_quant,
            dtype=None,
        )

    assert y2_triton.dtype == x2.dtype
    torch.testing.assert_close(y2_triton, y2_torch)


def run_torch_reduce_rms_fp8_group_quant(
    x1, w1, eps1, x2, w2, eps2, res1, x3, dtype_quant, dtype, group_size
):
    out_dtype = dtype if dtype is not None else x1.dtype
    if x1.dim() == 3:
        x1 = torch.sum(x1, dim=0)
        x2 = torch.sum(x2, dim=0)
        assert x3 is not None
        x3 = torch.sum(x3, dim=0).to(out_dtype)
    else:
        assert x3 is None
    if res1 is not None:
        s = x1 + res1
        y_res1 = s.to(out_dtype)
    else:
        s = x1
        y_res1 = None
    y1 = rmsnorm(s, w1, eps1)
    y2 = rmsnorm(x2, w2, eps2)
    y1_q, y1_s = per_token_fp8_group_quant(y1, dtype_quant, group_size)
    return (y1_q, y1_s), y1.to(out_dtype), y2.to(out_dtype), y_res1, x3


def generate_fused_reduce_rms_quant_data(M, N1, N2, N3, SPK, dtype=torch.bfloat16):
    if SPK > 1:
        x1 = torch.randn((SPK, M, N1), dtype=torch.float32, device="cuda") / 10
        x2 = torch.randn((SPK, M, N2), dtype=torch.float32, device="cuda") / 10
        x3 = torch.randn((SPK, M, N3), dtype=torch.float32, device="cuda") / 10
    else:
        x1 = torch.randn((M, N1), dtype=dtype, device="cuda") / 10
        x2 = torch.randn((M, N2), dtype=dtype, device="cuda") / 10
        x3 = None

    w1 = torch.ones((N1,), dtype=torch.float32, device="cuda")
    w2 = torch.ones((N2,), dtype=torch.float32, device="cuda")
    res1 = torch.randn((M, N1), dtype=dtype, device="cuda") / 10
    return x1, w1, x2, w2, res1, x3


@pytest.mark.parametrize("M", [1, 32, 256, 8192])
@pytest.mark.parametrize(
    "N1, N2, N3",
    [
        (128, 128, 128),
        (1536, 512, 64),
        (7168, 7168, 7168),
        # N2 != N1 with non-power-of-2 N2 (inp2 needs its own column mask)
        (128, 192, 64),
        (256, 192, 64),
        (1536, 576, 64),
        (1536, 7168, 64),
    ],
)
@pytest.mark.parametrize("SPK", [1, 4, 14])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_reduce_rms_fp8_group_quant(
    M: int, N1: int, N2: int, N3: int, SPK: int, dtype
):
    torch.manual_seed(0)
    group_size = 128
    dtype_quant = aiter.dtypes.fp8
    x1, w1, x2, w2, res1, x3 = generate_fused_reduce_rms_quant_data(
        M, N1, N2, N3, SPK, dtype
    )
    (
        (y1_q_torch, y1_s_torch),
        y1_torch,
        y2_torch,
        y1_res_torch,
        y3_torch,
    ) = run_torch_reduce_rms_fp8_group_quant(
        x1, w1, 1e-6, x2, w2, 1e-6, res1, x3, dtype_quant, dtype, group_size
    )

    (
        (y1_q_triton, y1_s_triton),
        y1_triton,
        y2_triton,
        y1_res_triton,
        y3_triton,
    ) = fused_reduce_rms_fp8_group_quant(
        x1,
        w1,
        1e-6,
        inp2=x2,
        inp2_weight=w2,
        inp2_epsilon=1e-6,
        inp3=x3,
        group_size=group_size,
        dtype_quant=dtype_quant,
        dtype=dtype,
        res1=res1,
        output_unquantized_inp1=True,
    )

    torch.testing.assert_close(y1_torch, y1_triton, atol=0.1, rtol=0.1)
    torch.testing.assert_close(y2_torch, y2_triton, atol=0.1, rtol=0.1)

    if y1_res_torch is not None:
        torch.testing.assert_close(y1_res_torch, y1_res_triton, atol=0.1, rtol=0.1)

    y1_upcast_torch = upcast(
        y1_q_torch, y1_s_torch, dtype=torch.float32, group_size=group_size
    )
    y1_upcast_triton = upcast(
        y1_q_triton, y1_s_triton, dtype=torch.float32, group_size=group_size
    )
    torch.testing.assert_close(y1_upcast_torch, y1_upcast_triton, atol=0.1, rtol=0.1)

    if y3_torch is not None:
        torch.testing.assert_close(y3_torch, y3_triton, atol=0.1, rtol=0.1)


@pytest.mark.parametrize("M", [1, 32, 256, 8192])
@pytest.mark.parametrize(
    "N1, N2, N3", [(128, 128, 128), (1536, 512, 64), (7168, 7168, 7168)]
)
@pytest.mark.parametrize("SPK", [1, 4, 14])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("is_x_scale_strided", [False, True])
def test_fused_reduce_rms_fp8_group_quant_transpose_scale(
    M: int, N1: int, N2: int, N3: int, SPK: int, dtype, is_x_scale_strided: bool
):
    """transpose_scale=True returns the (M, num_bs_cols) scale in column-major
    storage; is_x_scale_strided selects the presentation (contiguous view by
    default, strided view when True). See _assert_transpose_scale_layout."""
    torch.manual_seed(0)
    group_size = 128
    dtype_quant = aiter.dtypes.fp8
    x1, w1, x2, w2, res1, x3 = generate_fused_reduce_rms_quant_data(
        M, N1, N2, N3, SPK, dtype
    )

    # Call with transpose_scale=False (original behavior)
    (
        (y1_q_orig, y1_s_orig),
        y1_orig,
        y2_orig,
        y1_res_orig,
        y3_orig,
    ) = fused_reduce_rms_fp8_group_quant(
        x1,
        w1,
        1e-6,
        inp2=x2,
        inp2_weight=w2,
        inp2_epsilon=1e-6,
        inp3=x3,
        group_size=group_size,
        dtype_quant=dtype_quant,
        dtype=dtype,
        res1=res1,
        output_unquantized_inp1=True,
        transpose_scale=False,
    )

    # Call with transpose_scale=True
    (
        (y1_q_transposed, y1_s_transposed),
        y1_transposed,
        y2_transposed,
        y1_res_transposed,
        y3_transposed,
    ) = fused_reduce_rms_fp8_group_quant(
        x1,
        w1,
        1e-6,
        inp2=x2,
        inp2_weight=w2,
        inp2_epsilon=1e-6,
        inp3=x3,
        group_size=group_size,
        dtype_quant=dtype_quant,
        dtype=dtype,
        res1=res1,
        output_unquantized_inp1=True,
        transpose_scale=True,
        is_x_scale_strided=is_x_scale_strided,
    )

    num_bs_cols = (N1 + group_size - 1) // group_size

    # Default path is row-major contiguous.
    assert y1_s_orig.shape == (
        M,
        num_bs_cols,
    ), f"Expected shape (M, num_bs_cols), got {y1_s_orig.shape}"
    assert y1_s_orig.stride() == (num_bs_cols, 1)
    assert y1_s_orig.is_contiguous()

    # transpose_scale=True layout checks (both is_x_scale_strided modes).
    _assert_transpose_scale_layout(
        y1_s_transposed, y1_s_orig, M, num_bs_cols, is_x_scale_strided
    )

    # Verify that other outputs are identical
    # For fp8 tensors, use exact bitwise comparison
    torch.testing.assert_close(y1_q_transposed, y1_q_orig, atol=0, rtol=0)
    torch.testing.assert_close(y1_transposed, y1_orig, atol=0.1, rtol=0.1)
    torch.testing.assert_close(y2_transposed, y2_orig, atol=0.1, rtol=0.1)
    torch.testing.assert_close(y1_res_transposed, y1_res_orig, atol=0.1, rtol=0.1)
    torch.testing.assert_close(y3_transposed, y3_orig, atol=0.1, rtol=0.1)


def silu_mul_fp8_quantization_ref(x, x_scale, rocm_fp8_dtype):
    _m, n2 = x.shape
    assert n2 % 2 == 0
    n = n2 // 2
    x1, x2 = x.split([n, n], dim=-1)
    silu_out = (
        (F.silu(x1.to(torch.float32)) * x2.to(torch.float32))
        .to(x.dtype)
        .to(torch.float32)
    )
    quant_out = per_tensor_fp8_static_quant(silu_out, rocm_fp8_dtype, x_scale)
    return quant_out


def triton_silu_mul_fp8_quantization_fuse(x, x_scale, rocm_fp8_dtype):
    quant_out = fused_silu_mul_fp8_per_tensor_static_quant(
        x, x_scale, dtype_quant=rocm_fp8_dtype, silu_convert_to_inp_type=True
    )
    return quant_out


@pytest.mark.parametrize(
    "m, n", [(m, n) for m in [1, 2, 4, 8, 256, 1024, 8192] for n in [128, 4096, 8192]]
)
def test_silu_mul_quant_fuse(m, n):
    torch.manual_seed(0)
    rocm_fp8_dtype = rocm_aiter_fp8_dtype

    x_shape = (m, 2 * n)
    dtype = torch.bfloat16
    x = torch.randn(x_shape, dtype=dtype, device="cuda")

    DTYPE_MAX = (
        torch.finfo(rocm_fp8_dtype).max
        if torch.is_floating_point(x)
        else torch.iinfo(rocm_fp8_dtype).max
    )

    # calculate the correct scale value
    x1, x2 = x.split([n, n], dim=-1)
    silu_out = (
        (F.silu(x1.to(torch.float32)) * x2.to(torch.float32))
        .to(x.dtype)
        .to(torch.float32)
    )
    silu_out_abs = torch.abs(silu_out)
    silu_out_abs_max = torch.max(silu_out_abs)
    scale_val = silu_out_abs_max / DTYPE_MAX
    x_scale = torch.tensor((scale_val), dtype=torch.float32, device="cuda")

    fp8_x_ref = silu_mul_fp8_quantization_ref(x, x_scale, rocm_fp8_dtype)
    fp8_x = triton_silu_mul_fp8_quantization_fuse(x, x_scale, rocm_fp8_dtype)

    assertAllclose(fp8_x.to(torch.float32), fp8_x_ref.to(torch.float32))


def run_torch_rms_add_rms_fp8_group_quant(
    x, res, w1, eps1, w2, eps2, scale, dtype_quant, group_size
):
    y = rmsnorm(x.float(), w1.float(), eps1).to(x.dtype)
    r = y.float() + res.float()
    if scale is not None:
        r = r * scale.float()
    r = r.to(x.dtype)
    z = rmsnorm(r.float(), w2.float(), eps2)
    return per_token_fp8_group_quant(z, dtype_quant, group_size), r


@pytest.mark.parametrize("M", [1, 6, 32, 256, 1024])
@pytest.mark.parametrize("N", [128, 2048, 5376, 7168])
@pytest.mark.parametrize("with_scale", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_rms_add_rms_fp8_group_quant(M: int, N: int, with_scale: bool, dtype):
    torch.manual_seed(0)
    group_size = 128
    dtype_quant = aiter.dtypes.fp8
    x = torch.randn((M, N), dtype=dtype, device="cuda") * 4
    res = torch.randn((M, N), dtype=dtype, device="cuda") * 10
    # Gemma 4 norm weights are applied as is and span about -6 to 900
    w1 = (torch.rand((N,), device="cuda") * 20).to(dtype)
    w2 = (torch.rand((N,), device="cuda") ** 4 * 400 - 2).to(dtype)
    scale = (torch.rand((1,), device="cuda") + 0.05).to(dtype) if with_scale else None

    (q_torch, s_torch), res_torch = run_torch_rms_add_rms_fp8_group_quant(
        x, res, w1, 1e-6, w2, 1e-6, scale, dtype_quant, group_size
    )
    (q_triton, s_triton), res_triton = fused_rms_add_rms_fp8_group_quant(
        x,
        res,
        w1,
        1e-6,
        w2,
        1e-6,
        scale=scale,
        group_size=group_size,
        dtype_quant=dtype_quant,
    )

    assert res_triton.dtype == dtype and q_triton.dtype == dtype_quant
    assert s_triton.shape == (M, (N + group_size - 1) // group_size)
    torch.testing.assert_close(res_torch, res_triton, atol=0.1, rtol=0.02)
    # the reference's reductions run in another order: a residual 1 ulp apart
    # can move an FP8 value by one e4m3 step (at most 1/8 relative), rarely
    up_torch = upcast(q_torch, s_torch, dtype=torch.float32, group_size=group_size)
    up_triton = upcast(q_triton, s_triton, dtype=torch.float32, group_size=group_size)
    torch.testing.assert_close(up_torch, up_triton, atol=0.1, rtol=0.13)
    flips = (q_torch.view(torch.uint8) != q_triton.view(torch.uint8)).float().mean()
    assert flips.item() < 1e-3

    # the second half is fused_rms_fp8_group_quant on the new residual, bit for bit
    (q_ref, s_ref), _, _, _ = fused_rms_fp8_group_quant(
        res_triton, w2, 1e-6, group_size=group_size, dtype_quant=dtype_quant
    )
    assert torch.equal(q_ref.view(torch.uint8), q_triton.view(torch.uint8))
    assert torch.equal(s_ref, s_triton)


def test_fused_rms_add_rms_fp8_group_quant_strided_and_empty():
    group_size = 128
    dtype_quant = aiter.dtypes.fp8
    N = 5376
    wide = torch.randn((64, N + 128), dtype=torch.bfloat16, device="cuda")
    x = wide[:, :N]
    res = torch.randn((64, N), dtype=torch.bfloat16, device="cuda")
    w1 = torch.rand((N,), dtype=torch.bfloat16, device="cuda")
    w2 = torch.rand((N,), dtype=torch.bfloat16, device="cuda")
    (q, s), r = fused_rms_add_rms_fp8_group_quant(x, res, w1, 1e-6, w2, 1e-6)
    (q_c, s_c), r_c = fused_rms_add_rms_fp8_group_quant(
        x.contiguous(), res, w1, 1e-6, w2, 1e-6
    )
    assert torch.equal(r, r_c) and torch.equal(s, s_c)
    assert torch.equal(q.view(torch.uint8), q_c.view(torch.uint8))

    (q, s), r = fused_rms_add_rms_fp8_group_quant(
        x[:0],
        res[:0],
        w1,
        1e-6,
        w2,
        1e-6,
        group_size=group_size,
        dtype_quant=dtype_quant,
    )
    assert q.shape == (0, N) and s.shape == (0, N // group_size) and r.shape == (0, N)
