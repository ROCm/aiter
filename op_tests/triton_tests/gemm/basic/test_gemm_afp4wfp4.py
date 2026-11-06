# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
import functools
import json
import importlib
import sys

import pytest
import torch
import triton

import aiter.ops.triton.gemm.basic.gemm_afp4wfp4 as gemm_afp4wfp4_module
from aiter.ops.shuffle import shuffle_scale, shuffle_weight
from aiter.ops.triton._triton_kernels.gemm.basic.gemm_afp4wfp4 import (
    _get_config as _get_afp4wfp4_config,
)
from aiter.ops.triton.gemm.basic import gemm_afp4wfp4 as gemm_afp4wfp4_module
from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import (
    gemm_afp4wfp4 as triton_gemm_afp4wfp4,
)
from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import (
    gemm_afp4wfp4_fake_tensor,
    gemm_afp4wfp4_preshuffle,
)
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.types import str_to_torch_dtype
from op_tests.triton_tests.gemm.gemm_shapes import get_shapes

DEVICE_ARCH = arch_info.get_arch()

# Mirrors the arch gate in gemm_afp4wfp4_(): archs with software-emulated FP4
# run only the unshuffled Triton path.
UNSHUFFLED_TRITON_ONLY = arch_info.is_sw_emulated_fp4_avail()

pytestmark = pytest.mark.skipif(
    not arch_info.is_any_fp4_avail(),
    reason="MXFP4 not supported on this architecture",
)


# Note this is specified by the HW and cannot be changed.
SCALE_GROUP_SIZE = 32


def generate_gemm_afp4wfp4_inputs(
    M,
    N,
    K,
    dtype,
    layout="TN",
    output=True,
    shuffle_weight_fg=False,
    shuffle_scales_fg=False,
):
    if shuffle_weight_fg:
        assert (
            shuffle_scales_fg
        ), "weight shuffling is only supported with scale shuffling"

    torch.manual_seed(5)
    if isinstance(dtype, str):
        dtype = str_to_torch_dtype[dtype]

    if layout[0] == "T":
        # 34 is two packed e2m1 values 0010 which is 1.0.
        x_low = torch.randint(0, 16, (M, K // 2), dtype=torch.uint8, device="cuda")
        x_high = torch.randint(0, 16, (M, K // 2), dtype=torch.uint8, device="cuda")
    else:
        x_low = torch.randint(0, 16, (K // 2, M), dtype=torch.uint8, device="cuda").T
        x_high = torch.randint(0, 16, (K // 2, M), dtype=torch.uint8, device="cuda").T

    if layout[1] == "N":
        w_low = torch.randint(0, 16, (N, K // 2), dtype=torch.uint8, device="cuda")
        w_high = torch.randint(0, 16, (N, K // 2), dtype=torch.uint8, device="cuda")
    else:
        w_low = torch.randint(0, 16, (K // 2, N), dtype=torch.uint8, device="cuda").T
        w_high = torch.randint(0, 16, (K // 2, N), dtype=torch.uint8, device="cuda").T

    x = x_high << 4 | x_low

    w = w_low | w_high << 4
    # Scale of 1.0 in e8m0, bias 127.
    M_pad = (M + 255) // 256 * 256
    x_scales = torch.randint(
        124, 128, (K // SCALE_GROUP_SIZE, M_pad), dtype=torch.uint8, device="cuda"
    )
    w_scales = torch.randint(
        124, 128, (K // SCALE_GROUP_SIZE, N), dtype=torch.uint8, device="cuda"
    )
    x_scales = x_scales.T
    w_scales = w_scales.T
    if shuffle_scales_fg:
        # Arch-independent aiter.ops.shuffle.shuffle_scale layout (shared with
        # the CK/asm GEMMs): 32-row stripes of 8 k-groups, returned flat as
        # (pad256(rows), pad8(K//32)). The kernels index one row per 32-row
        # stripe, so view it as (pad256(rows)//32, pad8(K//32)*32) -- taken off
        # the shuffled tensor's own shape, which is padded on both dims.
        # M < 32 stays un-shuffled (M, K//32) row-major.
        if M >= 32:
            xs = shuffle_scale(x_scales[:M])
            x_scales_shuffled = xs.view(-1, xs.shape[1] * 32)
        else:
            x_scales_shuffled = x_scales[:M].contiguous()
        ws = shuffle_scale(w_scales)
        w_scales_shuffled = ws.view(-1, ws.shape[1] * 32)
    else:
        x_scales_shuffled = x_scales[:M]
        w_scales_shuffled = w_scales

    if shuffle_weight_fg:
        # aiter.ops.shuffle.shuffle_weight (layout=(16, 16)) returns the (N, K)
        # shuffled weight, byte-identical on both arches; reshape to the
        # (N//16, K*16) layout the kernel consumes
        w_shuffed = shuffle_weight(w).reshape(w.shape[0] // 16, w.shape[1] * 16)
    else:
        w_shuffed = w

    y = None
    if output:
        y = torch.empty((M, N), dtype=dtype, device="cuda")
        out_dtype = (None,)
    else:
        out_dtype = dtype

    return (
        x,
        w,
        w_shuffed,
        x_scales[:M],
        w_scales,
        x_scales_shuffled,
        w_scales_shuffled,
        out_dtype,
        y,
    )


def mxfp4_to_f32(x):
    # 2 because we pack fp4 in uint8.
    x = x.repeat_interleave(2, dim=1)
    x[:, ::2] = x[:, ::2] & 0xF
    x[:, 1::2] = x[:, 1::2] >> 4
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


def run_torch(x, w, x_scales, w_scales, dtype):
    # First convert the x and w inputs to f32.
    x_f32 = mxfp4_to_f32(x)
    w_f32 = mxfp4_to_f32(w)
    # Next convert the e8m0 scales to f32.
    x_scales = x_scales.repeat_interleave(SCALE_GROUP_SIZE, dim=1).to(torch.float32)
    x_scales_f32 = e8m0_to_f32(x_scales)
    x_f32 = x_f32 * x_scales_f32
    w_scales = w_scales.repeat_interleave(SCALE_GROUP_SIZE, dim=1).to(torch.float32)
    w_scales_f32 = e8m0_to_f32(w_scales)
    w_f32 = w_f32 * w_scales_f32
    return torch.mm(x_f32, w_f32.T).to(dtype)


@pytest.mark.parametrize("M, N, K", get_shapes(k_mult=32))
@pytest.mark.parametrize("output", [True, False])
@pytest.mark.parametrize("shuffle_weight_scales", [True, False])
@pytest.mark.parametrize("skip_reduce", [True, False])
@pytest.mark.parametrize("impl", ["triton", "gluon"])
def test_gemm_afp4_wfp4(
    M: int,
    N: int,
    K: int,
    output,
    shuffle_weight_scales,
    skip_reduce,
    impl,
):
    if impl == "gluon" and not arch_info.is_gluon_avail():
        pytest.skip("Gluon implementation is not supported on this GPU.")
    dtype = torch.bfloat16
    # TODO(brunomazzotti): Fix gluon instr shape then enable gluon tests conditionally on 950
    if impl == "gluon":
        pytest.skip("Gluon tests temporarily disabled.")

    if impl == "gluon" and shuffle_weight_scales:
        pytest.skip("Gluon kernel does not have a preshuffled implementation.")

    if UNSHUFFLED_TRITON_ONLY and (impl != "triton" or shuffle_weight_scales):
        pytest.skip(f"Only the unshuffled Triton path is supported on {DEVICE_ARCH}.")

    if shuffle_weight_scales:
        if N % 32 > 0:
            pytest.skip(
                f"N = {N} is not divisible by 32, skip this test for preshuffled weight/scales tests"
            )
        elif K % 256 > 0:
            pytest.skip(
                f"K = {K} is not divisible by 256, skip this test for preshuffled weight/scales tests"
            )

    (
        x,
        w,
        w_triton,
        x_scales,
        w_scales,
        x_scales_triton,
        w_scales_triton,
        _out_dtype,
        y,
    ) = generate_gemm_afp4wfp4_inputs(
        M,
        N,
        K,
        dtype,
        layout="TN",
        output=output,
        shuffle_scales_fg=shuffle_weight_scales,
        shuffle_weight_fg=shuffle_weight_scales,
    )

    torch_out = run_torch(x, w, x_scales, w_scales, dtype).to(dtype)

    if shuffle_weight_scales:
        triton_out = gemm_afp4wfp4_preshuffle(
            x,
            w_triton,
            x_scales_triton,
            w_scales_triton,
            dtype,
            y,
            skip_reduce=skip_reduce,
        )
    else:
        if impl == "triton":
            fn = triton_gemm_afp4wfp4
        elif impl == "gluon":
            fn = functools.partial(triton_gemm_afp4wfp4, backend="gluon")
        else:
            raise ValueError(f"Unknown implementation: {impl}")
        triton_out = fn(
            x,
            w_triton,
            x_scales_triton,
            w_scales_triton,
            dtype,
            y,
            skip_reduce=skip_reduce,
        )

    if triton_out.dim() == 3:
        triton_out = triton_out.sum(dim=0).to(dtype)

    if UNSHUFFLED_TRITON_ONLY:
        # The emulated dot_scaled result can differ from the reference by one
        # ULP of the output dtype after rounding.
        triton.testing.assert_close(
            torch_out, triton_out, atol=1e-2, rtol=torch.finfo(dtype).eps
        )
    else:
        triton.testing.assert_close(torch_out, triton_out)


@pytest.mark.parametrize("M, N, K", [(1, 10240, 8192), (64, 8192, 28672)])
def test_gemm_afp4_wfp4_preshuffle_splitk(M: int, N: int, K: int):
    if UNSHUFFLED_TRITON_ONLY:
        pytest.skip(f"Preshuffled MXFP4 GEMM is not supported on {DEVICE_ARCH}.")
    dtype = torch.bfloat16
    (
        x,
        w,
        w_triton,
        x_scales,
        w_scales,
        x_scales_triton,
        w_scales_triton,
        _out_dtype,
        y,
    ) = generate_gemm_afp4wfp4_inputs(
        M,
        N,
        K,
        dtype,
        layout="TN",
        output=True,
        shuffle_scales_fg=True,
        shuffle_weight_fg=True,
    )

    # _get_config doubles K itself, so pass packed bytes as the wrapper does.
    config, _ = _get_afp4wfp4_config(M, N, K // 2, True, backend="triton")
    config = dict(config)
    config["NUM_KSPLIT"] = 4

    triton_out = gemm_afp4wfp4_preshuffle(
        x,
        w_triton,
        x_scales_triton,
        w_scales_triton,
        dtype,
        y,
        config=config,
    )

    torch_out = run_torch(x, w, x_scales, w_scales, dtype).to(dtype)

    triton.testing.assert_close(torch_out, triton_out)


@pytest.mark.parametrize("y_dtype", [None, torch.float32])
def test_gemm_afp4_wfp4_fake_tensor_bf16_splitk_output_dtype(y_dtype, monkeypatch):
    # Input: the fake only reads x.shape, w.shape and x.device, so plain CPU
    # uint8 tensors stand in for the packed FP4 operands and y, which it does
    # not use at all, is either absent (None) or a CPU float32 (M, N) tensor.
    # K is 8192 packed bytes (16384 elements) with BLOCK_SIZE_K 128, a
    # combination get_splitk() leaves at NUM_KSPLIT 4 (SPLITK_BLOCK_SIZE 4096),
    # and BLOCK_SIZE_K < 2 * K keeps split-K on.
    # Expected: the (NUM_KSPLIT, M, N) = (4, M, N) partial buffer in bf16 for
    # both y values, because BF16 split-K is on and skip_reduce=True returns
    # the partials.
    # Why: the real gemm_afp4wfp4_ allocates its partials with dtype when BF16
    # split-K is on, even when y is passed, and the fake has to report the same
    # dtype as the real op. It used to read y.dtype, so a float32 y together
    # with dtype bf16 came back float32, and y=None raised AttributeError on
    # y.dtype, i.e. on NoneType, before y was ever created.
    M, N, K_bytes = 64, 10240, 8192
    x = torch.empty((M, K_bytes), dtype=torch.uint8, device="cpu")
    w = torch.empty((N, K_bytes), dtype=torch.uint8, device="cpu")
    x_scales = torch.empty(
        (M, K_bytes // SCALE_GROUP_SIZE), dtype=torch.uint8, device="cpu"
    )
    w_scales = torch.empty(
        (N, K_bytes // SCALE_GROUP_SIZE), dtype=torch.uint8, device="cpu"
    )
    y = None
    if y_dtype is not None:
        y = torch.empty((M, N), dtype=y_dtype, device="cpu")
    config = {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 1,
        "NUM_KSPLIT": 4,
    }

    monkeypatch.setattr(gemm_afp4wfp4_module, "_USE_GEMM_SPLITK_BF16", True)

    y_pp = gemm_afp4wfp4_fake_tensor(
        x,
        w,
        x_scales,
        w_scales,
        dtype=torch.bfloat16,
        y=y,
        config=json.dumps(config),
        skip_reduce=True,
        backend="triton",
    )

    # The literal 4 also pins that get_splitk() did not lower NUM_KSPLIT.
    assert y_pp.shape == (4, M, N)
    assert y_pp.dtype == torch.bfloat16


@pytest.mark.parametrize(
    "skip_reduce, y_dtype", [(True, None), (False, None), (True, torch.float32)]
)
@pytest.mark.parametrize("M, N, K", [(1, 10240, 8192), (64, 8192, 28672)])
def test_gemm_afp4_wfp4_preshuffle_bf16_splitk_output_dtype(
    M: int, N: int, K: int, skip_reduce: bool, y_dtype: torch.dtype | None, monkeypatch
):
    if UNSHUFFLED_TRITON_ONLY:
        pytest.skip(f"Preshuffled MXFP4 GEMM is not supported on {DEVICE_ARCH}.")
    if DEVICE_ARCH in gemm_afp4wfp4_module._GLUON_PRESHUFFLE_ARCHS:
        # The gluon preshuffle kernel has no split-K at all, so it never
        # allocates the partial buffer whose dtype is under test here.
        pytest.skip(f"Split-K preshuffle is not launched on {DEVICE_ARCH}.")
    dtype = torch.bfloat16
    (
        x,
        w,
        w_triton,
        x_scales,
        w_scales,
        x_scales_triton,
        w_scales_triton,
        _out_dtype,
        _y,
    ) = generate_gemm_afp4wfp4_inputs(
        M,
        N,
        K,
        dtype,
        layout="TN",
        output=True,
        shuffle_scales_fg=True,
        shuffle_weight_fg=True,
    )

    # _get_config doubles K itself, so pass packed bytes as the wrapper does.
    config, _ = _get_afp4wfp4_config(M, N, K // 2, True, backend="triton")
    config = dict(config)
    config["NUM_KSPLIT"] = 4

    monkeypatch.setattr(gemm_afp4wfp4_module, "_USE_GEMM_SPLITK_BF16", True)

    y = None
    if y_dtype is not None:
        y = torch.empty((M, N), dtype=y_dtype, device=x.device)

    # Input: the same preshuffled split-K GEMM as the test above. y is either
    # absent (None), which the signature allows, or a pre-allocated CUDA
    # float32 (M, N) tensor.
    # Expected: skip_reduce=True returns the (NUM_KSPLIT, M, N) partials in
    # bf16 when y is None and in y's float32 when a float32 y is given;
    # skip_reduce=False, only paired with y=None, returns the reduced (M, N)
    # result, matching the torch reference.
    # Why: with BF16 split-K on and no y, the partial buffer allocation read
    # y.dtype, i.e. AttributeError on NoneType, for both skip_reduce values,
    # before the (M, N) output would have been allocated. With y given, the
    # partial buffer keeps y's float32 dtype, so that branch must not be
    # switched to dtype (bf16); with no y it is bf16.
    # gemm_afp4wfp4_preshuffle mutates the config dict it is given (it may
    # lower NUM_KSPLIT), so the final NUM_KSPLIT is read back from the same
    # dict, which is already a private copy made above so the cached config is
    # not changed.
    triton_out = gemm_afp4wfp4_preshuffle(
        x,
        w_triton,
        x_scales_triton,
        w_scales_triton,
        dtype,
        y,
        config=config,
        skip_reduce=skip_reduce,
    )

    if skip_reduce:
        num_ksplit = config["NUM_KSPLIT"]
        assert num_ksplit > 1
        assert triton_out.dim() == 3
        assert tuple(triton_out.shape) == (num_ksplit, M, N)
        assert triton_out.dtype == (y_dtype if y_dtype is not None else torch.bfloat16)
    else:
        torch_out = run_torch(x, w, x_scales, w_scales, dtype).to(dtype)
        # The split-K partials are stored in bf16, which has 8 significant
        # bits, so every partial carries up to half a spacing of rounding error
        # before the reduce adds them up. Relative to the partial itself that
        # is between 2**-9 and 2**-8 (worst case 2**-8). An element that comes
        # out of a cancellation between large partials is therefore far off in
        # relative terms while staying small, so the comparison needs an
        # absolute floor scaled to the size of the result rather than the tight
        # default atol.
        # Measured on MI350P (gfx950): torch's default bf16 tolerance (rtol
        # 1.6e-2, atol 1e-5) fails 6.6% and 6.8% of the elements at the two
        # shapes, and the largest absolute error is 4.0 and 16.0 against this
        # atol of 10.2 and 19.2. The rtol of 1e-2 is a little tighter than
        # bf16's default; the absolute floor carries the cancellation cases.
        atol = 0.05 * torch_out.abs().float().mean().item()
        triton.testing.assert_close(torch_out, triton_out, atol=atol, rtol=1e-2)


@pytest.mark.parametrize("M, N, K", get_shapes(k_mult=32))
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("layout", ["TN"])  # "NN", "NT"
@pytest.mark.parametrize("output", [True, False])
def test_gemm_mxfp4_preshuffled_gfx1250(
    M: int,
    N: int,
    K: int,
    dtype,
    layout,
    output,
):
    if DEVICE_ARCH not in ("gfx1250", "gfx1250-strict"):
        pytest.skip("Preshuffled gfx1250 kernel only supported on gfx1250")

    if N % 32 > 0:
        pytest.skip(
            f"N = {N} is not divisible by 32, skip this test for preshuffled weight/scales tests"
        )
    if K % 256 > 0:
        pytest.skip(
            f"K = {K} is not divisible by 256, skip this test for preshuffled weight/scales tests"
        )

    (
        x,
        w,
        w_preshuf,
        x_scales,
        w_scales,
        x_scales_shuffled,
        w_scales_shuffled,
        _out_dtype,
        y,
    ) = generate_gemm_afp4wfp4_inputs(
        M,
        N,
        K,
        dtype,
        layout=layout,
        output=output,
        shuffle_scales_fg=True,
        shuffle_weight_fg=True,
    )

    torch_out = run_torch(x, w, x_scales, w_scales, dtype).to(dtype)

    triton_out = gemm_afp4wfp4_preshuffle(
        x,
        w_preshuf,
        x_scales_shuffled,
        w_scales_shuffled,
        dtype,
        y if y is not None else torch.empty_like(torch_out),
    )

    triton.testing.assert_close(torch_out, triton_out)


# gfx950 Gluon ping-pong kernel (config kernel_type "compute_bound"). The shapes have
# partial M and N tiles, one K step and odd numbers of K steps.
PINGPONG_SHAPES = [
    (16, 256, 256),
    (128, 3072, 1536),
    (512, 3072, 1536),
    (256, 256, 512),
    (512, 768, 1024),
    (1024, 1024, 4096),
    (256, 256, 768),
    (256, 256, 1280),
    (272, 528, 1024),
    (48, 304, 2816),
]


class _LaunchCount:
    """Counts the launches of a Gluon kernel and runs the kernel."""

    def __init__(self, kernel):
        self.kernel = kernel
        self.count = 0

    def __getitem__(self, grid):
        self.count += 1
        return self.kernel[grid]


def _install_launch_counters(monkeypatch):
    from aiter.ops.triton._gluon_kernels.gfx950.gemm.basic import (
        gemm_afp4wfp4 as default_module,
    )

    launches = {
        "default": _LaunchCount(default_module._gemm_afp4wfp4_kernel),
        "pingpong": _LaunchCount(None),
    }
    monkeypatch.setattr(default_module, "_gemm_afp4wfp4_kernel", launches["default"])
    # Only a validated Triton build can import the ping-pong kernel module.
    if gemm_afp4wfp4_module._pingpong_compiler_ok():
        from aiter.ops.triton._gluon_kernels.gfx950.gemm.basic import (
            gemm_afp4wfp4_pingpong as pingpong_module,
        )

        launches["pingpong"].kernel = pingpong_module._gemm_afp4wfp4_pingpong_kernel
        monkeypatch.setattr(
            pingpong_module, "_gemm_afp4wfp4_pingpong_kernel", launches["pingpong"]
        )
    return launches


@pytest.fixture
def gluon_launches(monkeypatch):
    if DEVICE_ARCH != "gfx950":
        pytest.skip("The gfx950 Gluon kernels need gfx950.")
    return _install_launch_counters(monkeypatch)


def _skip_unless_pingpong():
    # The same check as the wrapper's dispatch: arch, Triton build and XCD count.
    reason = gemm_afp4wfp4_module._pingpong_env_unsupported()
    if reason is not None:
        pytest.skip(f"The ping-pong kernel cannot run here: {reason}.")


def _pingpong_inputs(M, N, K):
    x, w, _, x_scales, w_scales, _, _, _, _ = generate_gemm_afp4wfp4_inputs(
        M, N, K, torch.bfloat16, output=False
    )
    config, _ = _get_afp4wfp4_config(M, N, K // 2, backend="gluon")
    config["kernel_type"] = "compute_bound"
    return x, w, x_scales, w_scales, config


@pytest.mark.parametrize("M, N, K", PINGPONG_SHAPES)
def test_gemm_afp4wfp4_gluon_pingpong(M, N, K, gluon_launches):
    _skip_unless_pingpong()
    x, w, x_scales, w_scales, config = _pingpong_inputs(M, N, K)
    torch_out = run_torch(x, w, x_scales, w_scales, torch.bfloat16)

    # A NaN-filled y with a padded row stride: every element must be written in place.
    y_pad = torch.full((M, N + 16), float("nan"), dtype=torch.bfloat16, device="cuda")
    y = y_pad[:, :N]
    out = triton_gemm_afp4wfp4(
        x, w, x_scales, w_scales, torch.bfloat16, y, config=config, backend="gluon"
    )
    again = triton_gemm_afp4wfp4(
        x, w, x_scales, w_scales, torch.bfloat16, config=config, backend="gluon"
    )

    assert gluon_launches["pingpong"].count == 2, "the ping-pong kernel did not run"
    assert gluon_launches["default"].count == 0
    assert out.data_ptr() == y.data_ptr()
    assert not torch.isnan(out).any(), "output has unwritten elements"
    assert torch.isnan(y_pad[:, N:]).all(), "the kernel wrote outside y"
    torch.testing.assert_close(out, torch_out, atol=1e-2, rtol=0)
    assert torch.equal(out, again), "two runs differ"


@pytest.mark.parametrize(
    "M, N, K, case",
    [
        (256, 256, 288, "K % 256 != 0"),
        (304, 512, 512, "fp16 output"),
        (256, 256, 512, "row-major scales"),
        (300, 512, 512, "M % 16 != 0"),
    ],
)
def test_gemm_afp4wfp4_gluon_pingpong_fallback(M, N, K, case, gluon_launches):
    _skip_unless_pingpong()
    x, w, x_scales, w_scales, config = _pingpong_inputs(M, N, K)
    dtype = torch.float16 if case == "fp16 output" else torch.bfloat16
    if case == "row-major scales":
        x_scales = x_scales.contiguous()
    torch_out = run_torch(x, w, x_scales, w_scales, dtype)

    out = triton_gemm_afp4wfp4(
        x, w, x_scales, w_scales, dtype, config=config, backend="gluon"
    )

    assert gluon_launches["pingpong"].count == 0
    assert gluon_launches["default"].count == 1
    torch.testing.assert_close(out, torch_out, atol=1e-2, rtol=0)


def test_gemm_afp4wfp4_pingpong_selection(monkeypatch):
    _skip_unless_pingpong()
    M, N, K = 256, 256, 512
    x, w, x_scales, w_scales, config = _pingpong_inputs(M, N, K)

    def reason(**changes):
        args = {
            "x": x,
            "w": w,
            "x_scales": x_scales,
            "w_scales": w_scales,
            "y": None,
            "dtype": torch.bfloat16,
            "config": config,
        }
        args.update(changes)
        return gemm_afp4wfp4_module._pingpong_unsupported(**args)

    padded_x = torch.zeros((M, K // 2 + 16), dtype=torch.uint8, device="cuda")
    misaligned_x = torch.zeros(M * K // 2 + 16, dtype=torch.uint8, device="cuda")
    misaligned_x = misaligned_x[1 : 1 + M * K // 2].view(M, K // 2)

    assert reason() is None
    assert reason(dtype=torch.float16) == "output dtype or shape"
    assert (
        reason(x_scales=x_scales.contiguous()) == "scales not contiguous along M and N"
    )
    assert reason(x=padded_x[:, : K // 2]) == "x or w not contiguous"
    assert reason(x=misaligned_x) == "alignment"
    assert reason(config=dict(config, NUM_KSPLIT=2)) == "config"
    assert reason(config=dict(config, BLOCK_SIZE_M=128)) == "config"
    assert reason(config=dict(config, num_warps=4)) == "config"

    monkeypatch.setattr(gemm_afp4wfp4_module, "get_num_xcds", lambda default=8: 4)
    assert reason() == "partition mode"
    monkeypatch.setattr(gemm_afp4wfp4_module, "_pingpong_compiler_ok", lambda: False)
    assert reason() == "Triton build not validated"
    monkeypatch.setattr(arch_info, "get_arch", lambda: "gfx1250")
    assert reason() == "arch"


def test_gemm_afp4wfp4_gluon_default_unchanged(gluon_launches):
    if DEVICE_ARCH != "gfx950":
        pytest.skip("The gfx950 Gluon kernels need gfx950.")
    M, N, K = 256, 256, 512
    x, w, x_scales, w_scales, config = _pingpong_inputs(M, N, K)
    torch_out = run_torch(x, w, x_scales, w_scales, torch.bfloat16)

    # No kernel_type: the default Gluon kernel. kernel_type with backend="triton": Triton.
    gluon_out = triton_gemm_afp4wfp4(
        x, w, x_scales, w_scales, torch.bfloat16, backend="gluon"
    )
    triton_out = triton_gemm_afp4wfp4(
        x, w, x_scales, w_scales, torch.bfloat16, config=config, backend="triton"
    )

    assert gluon_launches["default"].count == 1
    assert gluon_launches["pingpong"].count == 0
    torch.testing.assert_close(gluon_out, torch_out, atol=1e-2, rtol=0)
    torch.testing.assert_close(triton_out, torch_out, atol=1e-2, rtol=0)


def test_gemm_afp4wfp4_gluon_pingpong_compile(gluon_launches):
    _skip_unless_pingpong()
    M, N, K = 256, 256, 512
    x, w, x_scales, w_scales, config = _pingpong_inputs(M, N, K)
    fn = functools.partial(
        triton_gemm_afp4wfp4, dtype=torch.bfloat16, config=config, backend="gluon"
    )

    # The wrapper serializes its config with json.dumps, which is a graph break, so the
    # test does not use fullgraph=True.
    eager = fn(x, w, x_scales, w_scales)
    compiled = torch.compile(fn)(x, w, x_scales, w_scales)

    assert gluon_launches["pingpong"].count == 2
    assert torch.equal(compiled, eager)


class _BlockImport:
    """Fails the import of one module, as on a Triton build without its Gluon APIs."""

    def __init__(self, name):
        self.name = name

    def find_spec(self, fullname, path=None, target=None):
        if fullname == self.name:
            raise ImportError(f"{fullname} is blocked by the test")


def test_gemm_afp4wfp4_gluon_unvalidated_triton_build(monkeypatch):
    # On a Triton build that is not validated, the launch counters and the
    # compute_bound dispatch must not import the ping-pong module.
    if DEVICE_ARCH != "gfx950":
        pytest.skip("The gfx950 Gluon kernels need gfx950.")
    name = "aiter.ops.triton._gluon_kernels.gfx950.gemm.basic.gemm_afp4wfp4_pingpong"
    package = importlib.import_module(name.rsplit(".", 1)[0])
    monkeypatch.setattr(gemm_afp4wfp4_module, "_pingpong_compiler_ok", lambda: False)
    monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.delattr(package, name.rsplit(".", 1)[1], raising=False)
    monkeypatch.setattr(sys, "meta_path", [_BlockImport(name), *sys.meta_path])
    launches = _install_launch_counters(monkeypatch)
    x, w, x_scales, w_scales, config = _pingpong_inputs(256, 256, 512)

    out = triton_gemm_afp4wfp4(
        x, w, x_scales, w_scales, torch.bfloat16, config=config, backend="gluon"
    )

    assert name not in sys.modules
    assert launches["default"].count == 1
    assert launches["pingpong"].count == 0
    torch.testing.assert_close(
        out, run_torch(x, w, x_scales, w_scales, torch.bfloat16), atol=1e-2, rtol=0
    )


def test_gemm_afp4wfp4_pingpong_unknown_xcd_count(monkeypatch, gluon_launches):
    _skip_unless_pingpong()

    def no_chip_info(default=8):  # device_info.get_num_xcds without chip_info
        if default is None:
            raise RuntimeError("chip_info cannot be imported")
        return default

    monkeypatch.setattr(gemm_afp4wfp4_module, "get_num_xcds", no_chip_info)
    with pytest.raises(pytest.skip.Exception):
        _skip_unless_pingpong()
    x, w, x_scales, w_scales, config = _pingpong_inputs(256, 256, 512)

    out = triton_gemm_afp4wfp4(
        x, w, x_scales, w_scales, torch.bfloat16, config=config, backend="gluon"
    )

    assert gluon_launches["pingpong"].count == 0
    assert gluon_launches["default"].count == 1
    torch.testing.assert_close(
        out, run_torch(x, w, x_scales, w_scales, torch.bfloat16), atol=1e-2, rtol=0
    )
