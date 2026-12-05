# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch
import torch.nn.functional as F
from triton import knobs

from aiter.ops.triton.gemm.basic.gemm_a16w16 import (
    _gluon_gfx950_unsupported_reason,
    _is_gluon_available,
    gemm_a16w16,
)
from aiter.ops.triton.gemm.basic.gemm_a16w16_atomic import gemm_a16w16_atomic
from op_tests.triton_tests.gemm.gemm_shapes import get_shapes
from op_tests.triton_tests.utils.test_common_utils import (
    assert_no_gpu_memory_fault,
    run_in_subprocess,
)
from op_tests.triton_tests.utils.types import str_to_torch_dtype


def is_gluon_supported():
    """gluon a16w16 kernels are only available on supported archs (gfx1250)."""
    return _is_gluon_available()


def _skip_unsupported_gluon(
    backend, kernel_type, M, N, K, layout="TN", activation=None
):
    """Skip gluon cases that no gluon kernel on this architecture covers."""
    if backend != "gluon":
        return
    from aiter.ops.triton.utils._triton.arch_info import get_arch

    if "gfx950" in (get_arch() or ""):
        # The gfx950 config selects the compute_bound kernel, for the TN layout only.
        if layout != "TN":
            pytest.skip("gfx950 gluon a16w16 supports the TN layout only")
        reason = _gluon_gfx950_unsupported_reason(M, N, K, activation=activation)
        if reason:
            pytest.skip(f"gfx950 gluon a16w16: {reason}")
        return
    if not is_gluon_supported():
        pytest.skip("Gluon not supported on this architecture")


def _skip_if_triton_on_gfx1250(backend):
    """gfx1250 only ships gluon-format a16w16 configs, so the triton backend has
    no usable config there; skip the triton backend on gfx1250."""
    if backend != "triton":
        return
    from aiter.ops.triton.utils._triton.arch_info import get_arch

    if "gfx1250" in (get_arch() or ""):
        pytest.skip("triton backend has no gfx1250 a16w16 config (gluon-only arch)")


def generate_gemm_a16w16_inputs(M, N, K, dtype, layout="TN", output=True, bias=False):
    torch.manual_seed(0)
    if isinstance(dtype, str):
        dtype = str_to_torch_dtype[dtype]

    # TN is default layout
    if layout[0] == "T":
        x = torch.randn((M, K), dtype=dtype, device="cuda")
    else:
        x = torch.randn((K, M), dtype=dtype, device="cuda").T

    if layout[1] == "T":
        weight = torch.randn((K, N), dtype=dtype, device="cuda").T
    else:
        weight = torch.randn((N, K), dtype=dtype, device="cuda")

    bias_tensor = None
    if bias:
        bias_tensor = torch.empty((N), dtype=dtype, device="cuda")

    y = None
    if output:
        y = torch.empty((M, N), dtype=dtype, device="cuda")
        out_dtype = (None,)
    else:
        out_dtype = dtype

    return x, weight, bias_tensor, out_dtype, y


# Test plain BF16 GEMMs - the most common types.
@pytest.mark.parametrize("M, N, K", get_shapes())
@pytest.mark.parametrize("backend", ["triton", "gluon"])
@pytest.mark.parametrize("kernel_type", ["bandwidth_bound", "compute_bound"])
def test_gemm_a16_w16(M: int, N: int, K: int, backend, kernel_type):
    if backend == "triton" and kernel_type != "bandwidth_bound":
        pytest.skip("kernel_type only applies to the gluon backend")
    _skip_unsupported_gluon(backend, kernel_type, M, N, K)
    _skip_if_triton_on_gfx1250(backend)

    x, w, _, _out_dtype, _y = generate_gemm_a16w16_inputs(
        M,
        N,
        K,
        dtype=torch.bfloat16,
        output=False,
    )

    torch_out = F.linear(x, w, bias=None)

    triton_out = gemm_a16w16(x, w, backend=backend, kernel_type=kernel_type)

    torch.testing.assert_close(triton_out, torch_out, atol=1e-1, rtol=1e-2)


# Output larger than 2**31 bytes (Wan2.2 FFN up-projection at 720p x 193 frames).
@pytest.mark.parametrize("M, N, K", [(90000, 13824, 5120)])
def test_gemm_a16_w16_large_output(M: int, N: int, K: int):
    if not is_gluon_supported():
        pytest.skip("Gluon not supported on this architecture")
    assert M * N * 2 > 2**31

    x, w, _, _, _ = generate_gemm_a16w16_inputs(
        M, N, K, dtype=torch.bfloat16, output=False
    )
    # NaN-fill so any row the kernel never writes fails the comparison.
    y = torch.full((M, N), float("nan"), dtype=torch.bfloat16, device="cuda")
    gemm_a16w16(x, w, y=y, backend="gluon")

    boundary_row = 2**31 // (N * 2)
    for rows in (
        slice(0, 1024),
        slice(boundary_row - 512, boundary_row + 512),
        slice(M - 1024, M),
    ):
        torch.testing.assert_close(y[rows], F.linear(x[rows], w), atol=1e-1, rtol=1e-2)


# A smaller set of shapes that tests fused activations, different dtypes
# and output tensor arg. We don't want the larger set above to test
# all these combinations.
@pytest.mark.parametrize("activation", ["gelu", "gelu_tanh", "silu"])
@pytest.mark.parametrize("M, N, K", get_shapes(max_size=8192 * 8192 * 8192))
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("output", [True, False])
@pytest.mark.parametrize("backend", ["triton", "gluon"])
@pytest.mark.parametrize("kernel_type", ["bandwidth_bound", "compute_bound"])
def test_gemm_a16_w16_activation(
    M: int, N: int, K: int, dtype, output, activation, backend, kernel_type
):
    if backend == "triton" and kernel_type != "bandwidth_bound":
        pytest.skip("kernel_type only applies to the gluon backend")
    _skip_unsupported_gluon(backend, kernel_type, M, N, K, activation=activation)
    _skip_if_triton_on_gfx1250(backend)

    x, w, _, out_dtype, y = generate_gemm_a16w16_inputs(
        M,
        N,
        K,
        dtype,
        output=output,
    )

    torch_out = F.linear(x, w, bias=None)
    if activation == "gelu":
        torch_out = F.gelu(torch_out)
    elif activation == "gelu_tanh":
        torch_out = F.gelu(torch_out, approximate="tanh")
    elif activation == "silu":
        torch_out = F.silu(torch_out)

    triton_out = gemm_a16w16(
        x,
        w,
        None,
        out_dtype,
        y,
        activation=activation,
        backend=backend,
        kernel_type=kernel_type,
    )

    torch.testing.assert_close(triton_out, torch_out, atol=1e-1, rtol=1e-2)


@pytest.mark.parametrize("M, N, K", get_shapes())
@pytest.mark.parametrize("layout", ["TT", "NN", "NT"])
@pytest.mark.parametrize("backend", ["triton", "gluon"])
@pytest.mark.parametrize("kernel_type", ["bandwidth_bound", "compute_bound"])
def test_gemm_a16_w16_layout(M: int, N: int, K: int, layout, backend, kernel_type):
    if backend == "triton" and kernel_type != "bandwidth_bound":
        pytest.skip("kernel_type only applies to the gluon backend")
    _skip_unsupported_gluon(backend, kernel_type, M, N, K, layout=layout)
    _skip_if_triton_on_gfx1250(backend)

    torch.cuda.empty_cache()  # Helps avoid hangs in large tests

    x, w, _, out_dtype, y = generate_gemm_a16w16_inputs(
        M, N, K, torch.bfloat16, layout=layout, output=False
    )

    torch_out = F.linear(x, w, bias=None)

    triton_out = gemm_a16w16(
        x, w, None, out_dtype, y, backend=backend, kernel_type=kernel_type
    )

    torch.testing.assert_close(triton_out, torch_out, atol=1e-1, rtol=1e-1)


@pytest.mark.parametrize("M, N, K", get_shapes())
@pytest.mark.parametrize("output", [True, False])
def test_gemm_a16_w16_atomic(M: int, N: int, K: int, output):
    torch.cuda.empty_cache()  # Helps avoid hangs in large tests

    x, w, _, _out_dtype, y = generate_gemm_a16w16_inputs(
        M, N, K, torch.bfloat16, output=output
    )

    torch_out = F.linear(x, w, bias=None)

    # Accumulation in bf16/fp16 leads to precision loss, cast y to fp32 to prevent that
    if output:
        y = y.to(torch.float32).zero_()
        triton_out = gemm_a16w16_atomic(x, w, torch.float32, y).to(torch.bfloat16)
    else:
        triton_out = gemm_a16w16_atomic(x, w, dtype=torch.float32).to(torch.bfloat16)

    torch.testing.assert_close(triton_out, torch_out, atol=1e-1, rtol=1e-1)


@pytest.mark.parametrize("M, N, K", get_shapes(max_size=8192 * 8192 * 8192))
@pytest.mark.parametrize("layout", ["TT", "NN", "NT"])
def test_gemm_a16_w16_atomic_layout(M: int, N: int, K: int, layout):
    torch.cuda.empty_cache()  # Helps avoid hangs in large tests

    x, w, _, _out_dtype, y = generate_gemm_a16w16_inputs(
        M, N, K, torch.bfloat16, layout=layout, output=True
    )

    torch_out = F.linear(x, w, bias=None)

    y = y.to(torch.float32).zero_()
    triton_out = gemm_a16w16_atomic(x, w, torch.float32, y).to(torch.bfloat16)

    torch.testing.assert_close(triton_out, torch_out, atol=1e-1, rtol=1e-1)


@pytest.mark.parametrize("M, N, K", get_shapes(max_size=8192 * 8192 * 8192))
@pytest.mark.parametrize("strided", [False, True])
def test_gemm_a16_w16_atomic_accumulate(M: int, N: int, K: int, strided):
    """accumulate=True adds X @ W^T into y in place, like torch.addmm_."""
    from aiter.ops.triton.utils._triton.arch_info import get_arch

    if N % 16 != 0 and get_arch() == "gfx942":
        pytest.skip(
            "On gfx942 the accumulate config for N % 16 != 0 needs more than 64 KB of LDS"
        )
    torch.cuda.empty_cache()

    x, w, _, _out_dtype, _y = generate_gemm_a16w16_inputs(
        M, N, K, torch.bfloat16, output=False
    )
    base = torch.randn((M, 2 * N if strided else N), dtype=torch.float32, device="cuda")
    y = base[:, :N]
    torch_out = torch.addmm(y, x.float(), w.float().T)

    triton_out = gemm_a16w16_atomic(x, w, torch.float32, y, accumulate=True)

    assert triton_out.data_ptr() == y.data_ptr()
    torch.testing.assert_close(triton_out, torch_out, atol=1e-1, rtol=1e-1)


@pytest.mark.parametrize("M, N, K", get_shapes())
@pytest.mark.parametrize("output", [True, False])
@pytest.mark.parametrize("layout", ["TN", "TT"])
@pytest.mark.parametrize("backend", ["triton", "gluon"])
def test_gemm_a16w16_persistent_output(M: int, N: int, K: int, layout, output, backend):
    if backend == "gluon" and not is_gluon_supported():
        pytest.skip("Gluon not supported on this architecture")
    torch.cuda.empty_cache()

    x, w, _, _out_dtype, y = generate_gemm_a16w16_inputs(
        M, N, K, torch.bfloat16, layout=layout, output=output
    )

    torch_out = F.linear(x, w, bias=None)

    if output:
        triton_out = gemm_a16w16(
            x, w, dtype=torch.bfloat16, y=y, backend=backend, persistent=True
        )
    else:
        triton_out = gemm_a16w16(
            x, w, dtype=torch.bfloat16, backend=backend, persistent=True
        )

    torch.testing.assert_close(triton_out, torch_out, atol=1e-1, rtol=1e-1)


def _check_80cu_tree():
    """The three wrappers that read GEMM-A16W16, with the configs of configs/gfx942/80cu/."""
    from aiter.ops.triton.gemm.fused.fused_gemm_a16w16_mul_add import (
        fused_gemm_a16w16_mul_add,
    )
    from aiter.ops.triton.gemm.fused.fused_gemm_a16w16_quant_x import (
        fused_gemm_a16w16_quant_x,
    )
    from aiter.ops.triton.utils.gemm_config_utils import (
        compute_splitk_params,
        get_gemm_config,
    )

    def padded(rows, cols, pad):
        # NaN in the padding shows a read past the row.
        t = torch.full(
            (rows, cols + pad), float("nan"), dtype=torch.bfloat16, device="cuda"
        )
        t[:, :cols].normal_()
        return t[:, :cols]

    launched = []
    knobs.runtime.launch_enter_hook.add(
        lambda metadata: launched.append(metadata.get()["name"])
    )
    default, load_b_nk = "_gemm_a16_w16_kernel", "_gemm_a16_w16_load_b_nk_kernel"

    def check(M, N, K, kernel, config=None):
        x, w = padded(M, K, 8), padded(N, K, 64)
        # NaN shows an element that is not written, or a write to the padding.
        y = torch.full(
            (M + 1, N + 8), float("nan"), dtype=torch.bfloat16, device="cuda"
        )
        launched.clear()
        gemm_a16w16(x, w, y=y[:M, :N], config=config)
        # Both kernels give the same result with the same tile, so check the name too.
        assert [name.split("_BLOCK_SIZE")[0] for name in launched] == [kernel]
        torch.testing.assert_close(
            y[:M, :N].float(), x.float() @ w.float().T, atol=1e-2, rtol=2**-8
        )
        assert y[M:].isnan().all() and y[:, N:].isnan().all()

    torch.manual_seed(0)
    # The LM head of Qwen3.8-Flash-Next on one of two TP ranks, whose tiles load B as [N, K]:
    # an M at and above each tile edge.
    N, K = 124160, 2560
    for M in (16, 17, 32, 33):
        assert get_gemm_config("GEMM-A16W16", M, N, K)[0]["LOAD_B_NK"], M
        check(M, N, K, load_b_nk)
    # DEFAULT.json has the key too, off, and the default kernel does not take it.
    assert get_gemm_config("GEMM-A16W16", 33, 1280, 768)[0]["LOAD_B_NK"] is False
    check(33, 1280, 768, default)
    # No shape with such a tile leaves partial tiles, so take the tile of the LM head.
    for M, n, k in ((20, 1280, 776), (20, 1290, 776)):
        config, _ = get_gemm_config("GEMM-A16W16", M, N, K)
        check(M, n, k, load_b_nk, compute_splitk_params(config, k))
    # The fused kernels read the same family and do not take LOAD_B_NK.
    x, w = padded(33, 768, 0), padded(1280, 768, 0) / 768**0.5
    ref = x.float() @ w.float().T
    out = fused_gemm_a16w16_mul_add(x, w, 2.0, 1.0)
    torch.testing.assert_close(out.float(), 2 * ref + 1, atol=1e-1, rtol=1e-2)
    out, _, _ = fused_gemm_a16w16_quant_x(x, w)
    torch.testing.assert_close(out.float(), ref, atol=1e-1, rtol=1e-2)


def test_gemm_a16w16_80cu_tree(monkeypatch):
    """No CI device has 80 CUs, so a child process selects the tree with CU_NUM."""
    from aiter.ops.triton.utils._triton.arch_info import get_arch

    if get_arch() != "gfx942":
        pytest.skip("only gfx942 has an 80cu tree of GEMM-A16W16")
    monkeypatch.setenv("CU_NUM", "80")
    result = run_in_subprocess(
        "from op_tests.triton_tests.gemm.basic.test_gemm_a16w16 import "
        "_check_80cu_tree; _check_80cu_tree()",
        timeout=900,
    )
    assert_no_gpu_memory_fault(result, "a tile of the 80-CU tree faulted")


# gfx1250 gluon compute_bound epilogues (REGISTER_STORE): 0 = LDS + TDM store, 1 = register store from the WMMA
# layout, 2 = coalesced register store.  Shapes cover the gpt-oss bucket edges (1024/1025, 2048/2049, 3072/3073) and
# M/N tails that a 256x256 or 128x128 tile leaves partial.
_STORE_CONFIG = {
    "BLOCK_M": 128,
    "BLOCK_N": 128,
    "BLOCK_K": 64,
    "NUM_BUFFERS": 4,
    "num_warps": 4,
    "waves_per_eu": 1,
    "kernel_type": "compute_bound",
}


@pytest.mark.parametrize(
    "M, N, K",
    [
        (1, 128, 2880),
        (97, 2880, 4096),
        (1025, 5120, 2880),
        (2049, 2560, 2880),
        (3073, 2880, 2048),
        (300, 200, 2880),
    ],
)
@pytest.mark.parametrize("register_store", [0, 1, 2])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias", [False, True])
def test_gemm_a16w16_gfx1250_register_store(M, N, K, register_store, dtype, bias):
    if not is_gluon_supported():
        pytest.skip("Gluon not supported on this architecture")
    torch.manual_seed(0)
    x = torch.randn((M, K), dtype=dtype, device="cuda")
    w = torch.randn((N, K), dtype=dtype, device="cuda") / K**0.5
    b = torch.randn((N,), dtype=dtype, device="cuda") if bias else None
    config = dict(_STORE_CONFIG, REGISTER_STORE=register_store)
    out = gemm_a16w16(x, w, bias=b, dtype=dtype, config=config, backend="gluon")
    torch.testing.assert_close(out, F.linear(x, w, bias=b), atol=1e-1, rtol=1e-2)


def test_gemm_a16w16_gfx1250_store_env_override(monkeypatch):
    """AITER_GFX1250_A16W16_STORE overrides the entry's REGISTER_STORE (A/B only) and rejects other values."""
    if not is_gluon_supported():
        pytest.skip("Gluon not supported on this architecture")
    torch.manual_seed(0)
    x = torch.randn((257, 2880), dtype=torch.bfloat16, device="cuda")
    w = torch.randn((640, 2880), dtype=torch.bfloat16, device="cuda") / 2880**0.5
    ref = F.linear(x, w)
    for mode in ("0", "1", "2"):
        monkeypatch.setenv("AITER_GFX1250_A16W16_STORE", mode)
        out = gemm_a16w16(
            x, w, config=dict(_STORE_CONFIG, REGISTER_STORE=0), backend="gluon"
        )
        torch.testing.assert_close(out, ref, atol=1e-1, rtol=1e-2)
    monkeypatch.setenv("AITER_GFX1250_A16W16_STORE", "3")
    with pytest.raises(ValueError):
        gemm_a16w16(x, w, config=dict(_STORE_CONFIG), backend="gluon")
    monkeypatch.delenv("AITER_GFX1250_A16W16_STORE")
    with pytest.raises(ValueError):
        gemm_a16w16(x, w, config=dict(_STORE_CONFIG, REGISTER_STORE=5), backend="gluon")


# The gpt-oss entries are tuned on a 96-CU DPX partition and live in configs/gfx1250/96cu/: a 96-CU device must pick
# them (not the 96cu DEFAULT's bandwidth_bound rows), and every bucket they select must compute the right result.
_GPTOSS_SHAPES = [
    (5120, 2880),  # TP1 QKV
    (2880, 4096),  # TP1 O
    (128, 2880),  # router
    (2560, 2880),  # TP2 QKV
    (2880, 2048),  # TP2 O
    (201088, 2880),  # LM head, TP1
    (100544, 2880),  # LM head, TP2 (partial last N tile)
]


@pytest.mark.parametrize(
    "N, K", _GPTOSS_SHAPES[:5]
)  # the LM heads are tuned for decode M only
def test_gemm_a16w16_gfx1250_gptoss_96cu_lookup(N, K, monkeypatch):
    """Read configs/gfx1250/96cu. The arch is pinned because this only reads
    JSON: on an MI35X runner get_arch() is gfx950 and the gluon default there
    does not exist."""
    from aiter.ops.triton.utils import gemm_config_utils
    from aiter.ops.triton.utils._triton import arch_info

    monkeypatch.setattr(arch_info, "get_arch", lambda: "gfx1250")
    # The loader cache key does not include the arch.
    gemm_config_utils._get_gemm_config_cached.cache_clear()
    try:
        for M in (4096, 8192, 16384, 32768):
            config, tuned = gemm_config_utils.get_gemm_config(
                "GEMM-A16W16", M, N, K, backend="gluon", cu_num=96
            )
            assert tuned and config["kernel_type"] == "compute_bound", (
                M,
                N,
                K,
                config,
            )
    finally:
        gemm_config_utils._get_gemm_config_cached.cache_clear()


@pytest.mark.parametrize("N, K", _GPTOSS_SHAPES)
@pytest.mark.parametrize("M", [1, 64, 128, 168, 256, 1000, 2049, 3073, 8192])
def test_gemm_a16w16_gfx1250_gptoss_tuned(M, N, K):
    if not is_gluon_supported():
        pytest.skip("Gluon not supported on this architecture")
    torch.manual_seed(0)
    x = torch.randn((M, K), dtype=torch.bfloat16, device="cuda")
    w = torch.randn((N, K), dtype=torch.bfloat16, device="cuda") / K**0.5
    torch.testing.assert_close(
        gemm_a16w16(x, w, backend="gluon"), F.linear(x, w), atol=1e-1, rtol=1e-2
    )


@pytest.mark.parametrize("layout", ["TT", "NT"])
def test_gemm_a16w16_router_layouts(layout):
    if not is_gluon_supported():
        pytest.skip("Gluon not supported on this architecture")

    M, N, K = 200, 128, 2880
    x, w, _, _, y = generate_gemm_a16w16_inputs(M, N, K, torch.bfloat16, layout=layout)
    y.fill_(float("nan"))

    gemm_a16w16(x, w, y=y, backend="gluon")

    torch.testing.assert_close(y, F.linear(x, w), atol=1e-1, rtol=1e-2)


def _gluon_ref(x, w, b):
    """fp32 reference in the input dtype, as the other a16w16-family tests build it
    (e.g. test_fused_gemm_a16w16_mul_add)."""
    return F.linear(x.float(), w.float(), None if b is None else b.float()).to(x.dtype)


# Large compute-bound shapes, and one shape for each M bucket of the gfx950 config.
@pytest.mark.parametrize(
    "M, N, K",
    [
        (4096, 4096, 8192),
        (8192, 8192, 8192),
        (4096, 8192, 4096),
        (64, 2048, 1024),
        (128, 2048, 1024),
        (256, 1024, 1024),
        (512, 2048, 1024),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("output", [True, False])
@pytest.mark.parametrize("bias", [False, True])
def test_gemm_a16_w16_gluon_compute_bound(M: int, N: int, K: int, dtype, output, bias):
    _skip_unsupported_gluon("gluon", "compute_bound", M, N, K)
    x, w, _, out_dtype, y = generate_gemm_a16w16_inputs(M, N, K, dtype, output=output)
    b = torch.randn((N,), dtype=dtype, device="cuda") if bias else None
    torch_out = _gluon_ref(x, w, b)
    out = gemm_a16w16(
        x, w, b, out_dtype, y, backend="gluon", kernel_type="compute_bound"
    )
    torch.testing.assert_close(out, torch_out, atol=1e-1, rtol=1e-2)


@pytest.mark.parametrize(
    "M, N, K",
    [
        (1000, 2048, 512),  # ragged M
        (512, 1016, 512),  # ragged N (a multiple of 8, not of any tile)
        (256, 256, 1032),  # ragged K, one tail chunk
        (256, 256, 1000),  # ragged K, two tail chunks, K not a multiple of 16
        (475, 1016, 1000),  # all three ragged
        (100, 72, 264),  # smaller than the tile
        (57, 19360, 4096),  # a production shape with a ragged M
    ],
)
@pytest.mark.parametrize("bias", [False, True])
def test_gemm_a16_w16_gluon_compute_bound_ragged(M, N, K, bias):
    """Ragged M, N and K give the right result. The output starts as NaN, so an
    element that the kernel does not write makes the test fail."""
    _skip_unsupported_gluon("gluon", "compute_bound", M, N, K)
    x, w, _, out_dtype, _ = generate_gemm_a16w16_inputs(
        M, N, K, torch.bfloat16, output=False
    )
    b = torch.randn((N,), dtype=torch.bfloat16, device="cuda") if bias else None
    y = torch.full((M, N), float("nan"), dtype=torch.bfloat16, device="cuda")
    torch_out = _gluon_ref(x, w, b)
    out = gemm_a16w16(
        x, w, b, out_dtype, y, backend="gluon", kernel_type="compute_bound"
    )
    assert not torch.isnan(out).any()
    torch.testing.assert_close(out, torch_out, atol=1e-1, rtol=1e-2)


# One M for each tile of the gfx950 config. Each K occurs only here, so that the
# kernel compiles again into the temporary Triton cache.
@pytest.mark.parametrize("M, K", [(64, 1288), (128, 1296), (256, 1304)])
def test_gemm_a16_w16_gluon_compute_bound_is_scheduled(M, K, monkeypatch, tmp_path):
    """The compiled kernel has the sched.barriers of the MFMA scheduler. A Triton
    that ignores schedule_hint passes the other tests, but is about 15% slower."""
    from aiter.ops.triton.utils._triton.arch_info import get_arch

    if "gfx950" not in (get_arch() or ""):
        pytest.skip("only the gfx950 kernel uses the MFMA scheduler")
    N = 1024
    _skip_unsupported_gluon("gluon", "compute_bound", M, N, K)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("AITER_MFMA_SCHED", raising=False)
    x, w, _, out_dtype, _ = generate_gemm_a16w16_inputs(
        M, N, K, torch.bfloat16, output=False
    )
    out = gemm_a16w16(x, w, None, out_dtype, None, backend="gluon")
    torch.testing.assert_close(out, _gluon_ref(x, w, None), atol=1e-1, rtol=1e-2)
    llir = list(tmp_path.rglob("*.llir"))
    amdgcn = list(tmp_path.rglob("*.amdgcn"))
    assert llir and amdgcn, f"the kernel did not compile into {tmp_path}"
    assert all("llvm.amdgcn.sched.barrier" in f.read_text() for f in llir)
    assert all("sched_barrier" in f.read_text() for f in amdgcn)


def test_gemm_a16_w16_gluon_strided_bias():
    """A bias view with a stride of 2 gives the right result."""
    from aiter.ops.triton.utils._triton.arch_info import get_arch

    if "gfx950" not in (get_arch() or ""):
        pytest.skip("this checks the gfx950 path")
    M, N, K = 256, 512, 512
    _skip_unsupported_gluon("gluon", "compute_bound", M, N, K)
    x, w, _, out_dtype, _ = generate_gemm_a16w16_inputs(
        M, N, K, torch.bfloat16, output=False
    )
    b = torch.randn((2 * N,), dtype=torch.bfloat16, device="cuda")[::2]
    out = gemm_a16w16(x, w, b, out_dtype, None, backend="gluon")
    torch.testing.assert_close(out, _gluon_ref(x, w, b), atol=1e-1, rtol=1e-2)


@pytest.mark.parametrize(
    "M, N, match", [(0, 256, "M must be at least 1"), (256, 252, "N must be")]
)
def test_gemm_a16_w16_gluon_bad_dim_message(M, N, match):
    """The error names the dimension that the kernel does not support."""
    from aiter.ops.triton.utils._triton.arch_info import get_arch

    if "gfx950" not in (get_arch() or ""):
        pytest.skip("this checks the gfx950 path")
    K = 256
    x = torch.randn((M, K), dtype=torch.bfloat16, device="cuda")
    w = torch.randn((N, K), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match=match):
        gemm_a16w16(x, w, backend="gluon")


@pytest.mark.parametrize("over", [False, True])
def test_gemm_a16_w16_gluon_tile_span_2gib(over):
    """The kernel uses 32-bit offsets in a tile. An x whose 256-row tile spans just
    under 2 GiB gives the right result, and just over 2 GiB the wrapper raises ValueError.
    """
    from aiter.ops.triton.utils._triton.arch_info import get_arch

    if "gfx950" not in (get_arch() or ""):
        pytest.skip("only the gfx950 kernel has this limit")
    M = N = K = 256
    _skip_unsupported_gluon("gluon", "compute_bound", M, N, K)
    # 255 row strides and one row of 256 BF16 elements: just under or over 2 GiB.
    row_stride = (2**30 - 256) // (M - 1) // 8 * 8 + (8 if over else 0)
    x = torch.empty_strided(
        (M, K), (row_stride, 1), dtype=torch.bfloat16, device="cuda"
    )
    x.copy_(torch.randn((M, K), dtype=torch.bfloat16, device="cuda"))
    w = torch.randn((N, K), dtype=torch.bfloat16, device="cuda")
    if over:
        with pytest.raises(ValueError, match="spans more than 2 GiB"):
            gemm_a16w16(x, w, None, torch.bfloat16, None, backend="gluon")
    else:
        out = gemm_a16w16(x, w, None, torch.bfloat16, None, backend="gluon")
        torch.testing.assert_close(out, _gluon_ref(x, w, None), atol=1e-1, rtol=1e-2)
