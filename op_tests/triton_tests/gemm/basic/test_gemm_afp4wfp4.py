# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
import functools
import json

import pytest
import torch
import triton

import aiter.ops.triton.gemm.basic.gemm_afp4wfp4 as gemm_afp4wfp4_module
from aiter.ops.shuffle import shuffle_mxfp8fp4_scale, shuffle_scale, shuffle_weight
from aiter.ops.triton._triton_kernels.gemm.basic.gemm_afp4wfp4 import (
    _get_config as _get_afp4wfp4_config,
)
from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import (
    gemm_afp4wfp4 as triton_gemm_afp4wfp4,
)
from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import (
    gemm_afp4wfp4_fake_tensor,
    gemm_afp4wfp4_preshuffle,
)
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.shuffle import shuffle_scale_gemm_128row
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
    scale_mode="n8k0",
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
        # scale_mode picks the gfx1250 layout: "n32k4" (shuffle_mxfp8fp4_scale,
        # 32-row stripes of 4 k-groups) or "128row" (shuffle_scale_gemm_128row).
        shuffle = {
            "n8k0": shuffle_scale,
            "n32k4": shuffle_mxfp8fp4_scale,
            "128row": shuffle_scale_gemm_128row,
        }[scale_mode]
        stripe_rows = 128 if scale_mode == "128row" else 32
        if M >= 32:
            xs = shuffle(x_scales[:M].contiguous())
            x_scales_shuffled = xs.reshape(-1, (K // SCALE_GROUP_SIZE) * stripe_rows)
        else:
            x_scales_shuffled = x_scales[:M].contiguous()
        ws = shuffle(w_scales.contiguous())
        w_scales_shuffled = ws.reshape(-1, (K // SCALE_GROUP_SIZE) * stripe_rows)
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


# Each case changes the tuned config in one tuning key of the gfx1250 Gluon kernel, plus
# the keys that the change needs (128row: num_warps 4 and 128x128 CTA tiles; split-K: 1 CTA).
_GFX1250_KEY_CASES = [
    {"TDM_FUSION": 0},
    {"REGISTER_STORE": 1},
    {"REGISTER_STORE": 2, "num_ctas": 1},
    {"SCALE_MODE": "n32k4"},
    {"SCALE_MODE": "128row", "num_warps": 4, "num_ctas": 1, "BLOCK_SIZE_N": 128},
    {"NUM_KSPLIT": 2, "num_ctas": 1},
    {"NUM_KSPLIT": 4, "num_ctas": 1, "REGISTER_STORE": 1},
    {"GROUP_SIZE_M": 4},
    {"B2B_WMMA": 1},
]


@pytest.mark.parametrize(
    "M, N, K", [(16, 1280, 2048), (256, 1280, 1536), (1000, 2048, 4096)]
)
@pytest.mark.parametrize("keys", _GFX1250_KEY_CASES, ids=lambda keys: str(keys))
def test_gemm_mxfp4_preshuffled_gfx1250_tuning_keys(M: int, N: int, K: int, keys: dict):
    if DEVICE_ARCH not in ("gfx1250", "gfx1250-strict"):
        pytest.skip("Preshuffled gfx1250 kernel only supported on gfx1250")
    if keys.get("SCALE_MODE") == "128row" and M < 32:
        pytest.skip("128row needs a 128-row CTA tile, so M >= 32")
    config, _ = _get_afp4wfp4_config(M, N, K // 2, True, backend="gluon")
    config = dict(config, **keys)
    if keys.get("SCALE_MODE") == "128row":
        config["BLOCK_SIZE_M"] = max(config["BLOCK_SIZE_M"], 128)
    if config["NUM_KSPLIT"] > 1:
        config["BLOCK_SIZE_K"] = 256
    dtype = torch.bfloat16
    x, w, w_preshuf, x_scales, w_scales, xs, ws, _, y = generate_gemm_afp4wfp4_inputs(
        M,
        N,
        K,
        dtype,
        shuffle_scales_fg=True,
        shuffle_weight_fg=True,
        scale_mode=config["SCALE_MODE"],
    )
    torch_out = run_torch(x, w, x_scales, w_scales, dtype).to(dtype)
    out = gemm_afp4wfp4_preshuffle(x, w_preshuf, xs, ws, dtype, y, config=config)
    torch.testing.assert_close(out, torch_out, atol=1e-2, rtol=1e-2)
