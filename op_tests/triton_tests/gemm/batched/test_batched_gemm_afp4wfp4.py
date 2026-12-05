import os

import pytest
import torch

from aiter.ops.triton.gemm.batched.batched_gemm_afp4wfp4 import batched_gemm_afp4wfp4
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.config_utils import resolve_config_dir
from op_tests.triton_tests.gemm.gemm_shapes import get_shapes

# Note this is specified by the HW and cannot be changed.
SCALE_GROUP_SIZE = 32


def generate_batched_gemm_afp4wfp4_inputs(
    B: int,
    M: int,
    N: int,
    K: int,
    dtype: str | torch.dtype,
    layout: str = "TN",
    output: bool = False,
):
    """
    Returns:
        - x: shape (B, M, K // 2)
        - w: shape (B, N, K // 2)
        - x_scales: shape (B, M, K // SCALE_GROUP_SIZE)
        - w_scales: shape (B, N, K // SCALE_GROUP_SIZE)
    """
    torch.manual_seed(5)
    if layout[0] == "T":
        # 34 is two packed e2m1 values 0010 which is 1.0.
        x_low = torch.randint(0, 16, (B, M, K // 2), dtype=torch.uint8, device="cuda")
        x_high = torch.randint(0, 16, (B, M, K // 2), dtype=torch.uint8, device="cuda")
    else:
        # 34 is two packed e2m1 values 0010 which is 1.0.
        x_low = torch.randint(
            0, 16, (B, K // 2, M), dtype=torch.uint8, device="cuda"
        ).permute(0, 2, 1)
        x_high = torch.randint(
            0, 16, (B, K // 2, M), dtype=torch.uint8, device="cuda"
        ).permute(0, 2, 1)
    x = x_low | x_high << 4  # Doing this computation with GPU tensors results in NaN

    if layout[1] == "N":
        w_low = torch.randint(0, 16, (B, N, K // 2), dtype=torch.uint8, device="cuda")
        w_high = torch.randint(0, 16, (B, N, K // 2), dtype=torch.uint8, device="cuda")
    else:
        w_low = torch.randint(
            0, 16, (B, K // 2, N), dtype=torch.uint8, device="cuda"
        ).permute(0, 2, 1)
        w_high = torch.randint(
            0, 16, (B, K // 2, N), dtype=torch.uint8, device="cuda"
        ).permute(0, 2, 1)
    w = w_low | w_high << 4
    # Scale of 1.0 in e8m0, bias 127.
    x_scales = torch.randint(
        124, 128, (B, K // SCALE_GROUP_SIZE, M), dtype=torch.uint8, device="cuda"
    )
    w_scales = torch.randint(
        124, 128, (B, K // SCALE_GROUP_SIZE, N), dtype=torch.uint8, device="cuda"
    )
    x_scales = x_scales.transpose(1, 2)
    w_scales = w_scales.transpose(1, 2)

    y = None
    if output:
        y = torch.empty(B, M, N, device=x.device, dtype=dtype)

    return x, w, x_scales, w_scales, y


def mxfp4_to_f32(x):
    """
    Converts a tensor of uint8 dtype (in mxfp4 format) to fp32.
    Args:
        - x: shape (..., D) where D is the packed dimension (K // 2)
    """
    # 2 because we pack fp4 in uint8.
    x = x.repeat_interleave(2, dim=-1)
    x[..., ::2] = x[..., ::2] & 0xF
    x[..., 1::2] = x[..., 1::2] >> 4
    mxfp4_list = [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ]
    mxfp4_in_f32 = torch.tensor(mxfp4_list, dtype=torch.float32, device="cuda")
    return mxfp4_in_f32[x.long()]


def e8m0_to_f32(x):
    x_f32 = 2 ** ((x - 127).to(torch.float32))
    x_f32[x_f32 == 128] = float("nan")
    return x_f32


def _run_torch_one_batch(x, w, x_scales, w_scales, dtype):
    # First convert the x and w inputs to f32.
    x_f32 = mxfp4_to_f32(x)  # -> (1, M, K)
    w_f32 = mxfp4_to_f32(w)  # -> (1, N, K)
    # Next convert the e8m0 scales to f32.
    x_scales = x_scales.repeat_interleave(SCALE_GROUP_SIZE, dim=-1).to(
        torch.float32
    )  # -> (1, M, K)
    x_scales_f32 = e8m0_to_f32(x_scales)
    x_f32 = x_f32 * x_scales_f32
    w_scales = w_scales.repeat_interleave(SCALE_GROUP_SIZE, dim=-1).to(
        torch.float32
    )  # -> (1, N, K)
    w_scales_f32 = e8m0_to_f32(w_scales)
    assert w_scales_f32.shape == w_scales.shape
    w_f32 = w_f32 * w_scales_f32
    return torch.bmm(x_f32, w_f32.transpose(1, 2)).to(dtype)


def run_torch(x, w, x_scales, w_scales, dtype):
    # One batch at a time: the f32 copies of the operands and scales are the
    # memory peak, and for B=5, N=K=16384 they do not fit on a 16 GiB card
    # when the whole batch is converted at once.
    B, M, N = x.shape[0], x.shape[1], w.shape[1]
    out = torch.empty((B, M, N), dtype=dtype, device=x.device)
    for b in range(B):
        out[b : b + 1] = _run_torch_one_batch(
            x[b : b + 1],
            w[b : b + 1],
            x_scales[b : b + 1],
            w_scales[b : b + 1],
            dtype,
        )
    return out


def _assert_close(torch_out, out):
    if arch_info.is_sw_emulated_fp4_avail():
        # Same tolerance as test_gemm_afp4wfp4.py on these archs: the emulated
        # dot_scaled result can differ from the reference by one ULP of the
        # output dtype after rounding.
        torch.testing.assert_close(
            torch_out, out, atol=1e-2, rtol=torch.finfo(torch_out.dtype).eps
        )
    else:
        torch.testing.assert_close(torch_out, out)


@pytest.mark.parametrize("B, M, N, K", get_shapes(k_mult=32, batch=[1, 2, 3, 5, 7, 8]))
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("layout", ["TN", "TT", "NN", "NT"])
def test_batched_gemm_afp4_wfp4(B: int, M: int, N: int, K: int, dtype, layout):
    if not arch_info.is_any_fp4_avail():
        pytest.skip("MXFP4 not supported on this architecture")

    # Software-emulated FP4 archs run this family only where it has a config.
    if arch_info.is_sw_emulated_fp4_avail() and not os.path.exists(
        os.path.join(
            resolve_config_dir("gemm", "BATCHED_GEMM-AFP4WFP4"), "DEFAULT.json"
        )
    ):
        pytest.skip(f"No BATCHED_GEMM-AFP4WFP4 config for {arch_info.get_arch()}.")

    torch.cuda.empty_cache()  # Helps avoid hangs in large tests

    x, w, x_scales, w_scales, out = generate_batched_gemm_afp4wfp4_inputs(
        B, M, N, K, dtype, layout=layout, output=True
    )

    torch_out = run_torch(x, w, x_scales, w_scales, dtype).to(dtype)
    assert torch_out.shape == (B, M, N)

    batched_gemm_afp4wfp4(x, w, x_scales, w_scales, dtype, out)

    _assert_close(torch_out, out)


def _scales_with_tail(scales: torch.Tensor, tail: int) -> torch.Tensor:
    """The same [B, rows, K // 32] scales, followed in memory by a full block of
    `tail` bytes, so a read past K // 32 sees a known value."""
    b, rows, groups = scales.shape
    pad = 512 // SCALE_GROUP_SIZE
    buf = torch.full((b, groups + pad, rows), tail, dtype=torch.uint8, device="cuda")
    buf[:, :groups, :] = scales.transpose(1, 2)
    return buf[:, :groups, :].transpose(1, 2)


@pytest.mark.parametrize("scale_tail", ["x", "w"])
@pytest.mark.parametrize("K", [2112, 2048])
def test_batched_gemm_afp4_wfp4_ragged_k_scales(K: int, scale_tail: str):
    """With K not a multiple of BLOCK_SIZE_K, the last K block must not read the
    scale bytes past K // 32: 0xFF there is the e8m0 NaN."""
    if not arch_info.is_any_fp4_avail():
        pytest.skip("MXFP4 not supported on this architecture")

    # Software-emulated FP4 archs run this family only where it has a config.
    if arch_info.is_sw_emulated_fp4_avail() and not os.path.exists(
        os.path.join(
            resolve_config_dir("gemm", "BATCHED_GEMM-AFP4WFP4"), "DEFAULT.json"
        )
    ):
        pytest.skip(f"No BATCHED_GEMM-AFP4WFP4 config for {arch_info.get_arch()}.")

    B, M, N, dtype = 2, 32, 64, torch.bfloat16
    x, w, x_scales, w_scales, out = generate_batched_gemm_afp4wfp4_inputs(
        B, M, N, K, dtype, layout="TN", output=True
    )
    torch_out = run_torch(x, w, x_scales, w_scales, dtype).to(dtype)
    if scale_tail == "x":
        x_scales = _scales_with_tail(x_scales, 255)
    else:
        w_scales = _scales_with_tail(w_scales, 255)
    # With the BLOCK_SIZE_K of 256 that the gfx950 and gfx1250 tables give for
    # M = 32, and 128 from the gfx1101 table, K = 2112 leaves a partial last
    # block and K = 2048 does not.
    batched_gemm_afp4wfp4(x, w, x_scales, w_scales, dtype, out)

    _assert_close(torch_out, out)
