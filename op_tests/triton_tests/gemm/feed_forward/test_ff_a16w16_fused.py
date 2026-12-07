import itertools

import pytest
import torch
import triton

from aiter.ops.triton.gemm.feed_forward.ff_a16w16_fused_gated import (
    ff_a16w16_fused_gated,
)
from aiter.ops.triton.gemm.feed_forward.ff_a16w16_fused_ungated import (
    ff_a16w16_fused_ungated,
)
from op_tests.triton_tests.gemm.feed_forward.ff_test_utils import (
    ff_gated_test,
    ff_ungated_test,
    generate_ff_inputs,
)
from op_tests.triton_tests.gemm.gemm_shapes import get_shapes


@pytest.mark.parametrize("activation", ["silu_exp2", "gelu_tanh", "relu", None])
@pytest.mark.parametrize("batch, hidden_dim, intermediate_dim", get_shapes())
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("output", [True, False])
def test_ff_a16w16_fused_ungated(
    batch: int, hidden_dim: int, intermediate_dim: int, dtype, output, activation
):
    if (batch * intermediate_dim * hidden_dim) > 5000 * 5000 * 5000:
        pytest.skip(
            "Small differences in implementation between Triton & Torch activations accumulate to beyond test bounds w/large matrices."
        )
    torch.manual_seed(0)
    ff_ungated_test(
        ff_a16w16_fused_ungated,
        batch=batch,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        dtype=dtype,
        output=output,
        activation=activation,
        y_init="zeros",
    )


# gfx950's tuned gated configs for N=16384 (intermediate_dim=8192) at K=1280 and
# K=8192 use a 32x128x256 tile with num_stages=2 for M <= 64. That needs 168864 B
# of LDS (the limit is 163840), so these cases cannot launch.
_GATED_LDS_REASON = "gfx950 tuned gated config for N=16384, K=1280/8192 exceeds LDS"


def _gated_config_exceeds_lds(batch, hidden_dim, intermediate_dim):
    from aiter.ops.triton.utils._triton.arch_info import get_arch

    return (
        get_arch() == "gfx950"
        and batch <= 64
        and intermediate_dim == 8192
        and hidden_dim in (1280, 8192)
    )


@pytest.mark.parametrize("activation", ["silu_exp2", "gelu_tanh", "relu", None])
@pytest.mark.parametrize("batch, hidden_dim, intermediate_dim", get_shapes())
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("output", [True, False])
def test_ff_a16w16_fused_gated(
    batch: int, hidden_dim: int, intermediate_dim: int, dtype, output, activation
):
    if (batch * intermediate_dim * hidden_dim) > 5000 * 5000 * 5000:
        pytest.skip(
            "Small differences in implementation between Triton & Torch activations accumulate to beyond test bounds w/large matrices."
        )
    if _gated_config_exceeds_lds(batch, hidden_dim, intermediate_dim):
        pytest.skip(_GATED_LDS_REASON)
    torch.manual_seed(0)

    ff_gated_test(
        ff_a16w16_fused_gated,
        batch=batch,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        dtype=dtype,
        output=output,
        activation=activation,
        y_init="zeros",
    )


# gfx950 M<=8 launch regression (PR #5399). get_shapes() has only M=7 between M=3
# and M=16, so M=5-8 -- the only range that selects the DEFAULT M_LEQ_8 tile -- is
# barely compiled by CI otherwise. A DEFAULT M_LEQ_8 that exceeds LDS (the bug this PR fixes)
# raises OutOfResources at launch; these cases take the config=None default path
# at M=8 so that regression is caught. One shape resolves to a specialized gated
# config, one is untuned and falls back to DEFAULT; both gated and ungated run.
_M8_SHAPES = [
    (8, 8192, 8192),  # gated -> specialized N=16384,K=8192 ; ungated -> DEFAULT
    (8, 2048, 3072),  # untuned for both -> DEFAULT M_LEQ_8
]


# Retuned gfx950 buckets (M_LEQ_4, M_LEQ_8, M_LEQ_64) that get_x_vals() does not reach.
_RETUNED_GATED_SHAPES = [
    (4, 8192, 8192),  # N=16384,K=8192 M_LEQ_4
    (64, 8192, 8192),  # N=16384,K=8192 M_LEQ_64
]
_RETUNED_UNGATED_SHAPES = [
    (8, 1280, 16384),  # N=16384,K=1280 M_LEQ_8
    (64, 1280, 16384),  # N=16384,K=1280 M_LEQ_64
]


def _skip_unless_gfx950():
    from aiter.ops.triton.utils._triton.arch_info import get_arch

    if "gfx950" not in (get_arch() or ""):
        pytest.skip("FF-A16W16-fused configs are tuned for gfx950")


@pytest.mark.parametrize(
    "batch, hidden_dim, intermediate_dim", _M8_SHAPES + _RETUNED_GATED_SHAPES
)
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_ff_a16w16_fused_gated_m8_launch(batch, hidden_dim, intermediate_dim, dtype):
    _skip_unless_gfx950()
    if _gated_config_exceeds_lds(batch, hidden_dim, intermediate_dim):
        pytest.skip(_GATED_LDS_REASON)
    torch.manual_seed(0)
    ff_gated_test(
        ff_a16w16_fused_gated,
        batch=batch,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        dtype=dtype,
        output=True,
        activation="silu_exp2",
        y_init="zeros",
    )


@pytest.mark.parametrize(
    "batch, hidden_dim, intermediate_dim", _M8_SHAPES + _RETUNED_UNGATED_SHAPES
)
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_ff_a16w16_fused_ungated_m8_launch(batch, hidden_dim, intermediate_dim, dtype):
    _skip_unless_gfx950()
    torch.manual_seed(0)
    ff_ungated_test(
        ff_a16w16_fused_ungated,
        batch=batch,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        dtype=dtype,
        output=True,
        activation="silu_exp2",
        y_init="zeros",
    )


def _lds_bytes():
    # Shared memory (LDS) per workgroup of the current device, as Triton reports it.
    props = triton.runtime.driver.active.utils.get_device_properties(
        torch.cuda.current_device()
    )
    return props["max_shared_mem"]


# Explicit configs, so that the path a test takes does not depend on the tuned
# configs of the device. With one program along N (BLOCK_SIZE_N covers N) the
# kernel can store y. Otherwise a shape with N > 64 gets 2 to 16 programs along
# N, which add bf16 partial results to y with atomic adds; more of them would
# add more rounding than the tolerance allows at large N. N is
# 2 * intermediate_dim for the gated kernel. The kernel keeps a BLOCK_SIZE_K x
# BLOCK_SIZE_N tile of 16-bit weights in LDS, so BLOCK_SIZE_K is halved until
# the tile fits the device (64 KB on gfx942, 160 KB on gfx950).
def _ff_config(hidden_dim, intermediate_dim, one_program_n, gated=False):
    n = triton.next_power_of_2(intermediate_dim * (2 if gated else 1))
    block_n = max(16, n) if one_program_n else min(256, max(64, n // 16))
    block_k = max(16, min(128, triton.next_power_of_2(hidden_dim)))
    while block_k > 16 and block_k * block_n * 2 > _lds_bytes():
        block_k //= 2
    return {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": block_n,
        "BLOCK_SIZE_K": block_k,
        "GROUP_SIZE_M": 1,
        "num_warps": 4,
        "num_stages": 1,
        "waves_per_eu": 0,
        "matrix_instr_nonkdim": 16,
        "cache_modifier": ".cg",
    }


def _biases(bias, hidden_dim, intermediate_dim, dtype):
    b_up = b_down = None
    if bias in ("up", "both"):
        b_up = torch.randn(intermediate_dim, dtype=dtype, device="cuda")
    if bias in ("down", "both"):
        b_down = torch.randn(hidden_dim, dtype=dtype, device="cuda")
    return b_up, b_down


# Optional b_up / b_down of the ungated FF. (8, 32 -> 256) is the action FFN of a
# vision-language-action model and (16, 64 -> 512) a generic small FFN; with
# (3, 5 -> 2) (odd sizes) they run with one program along N. The other three
# have several programs along N: (17, 200 -> 384) has a ragged K tail,
# (7, 512 -> 1120) a ragged N tail and (64, 1024 -> 4096) four programs along M.
# With y given (output=True) every shape takes the atomic path; without it the
# one-program shapes take the store path.
_BIAS_SHAPES = [
    (8, 32, 256, True),
    (16, 64, 512, True),
    (3, 5, 2, True),
    (17, 200, 384, False),
    (7, 512, 1120, False),
    (64, 1024, 4096, False),
]
# (shape, dtype, output, activation, bias). The bias code does not depend on the
# activation or the dtype: one nonlinear activation and None, in bf16, on every
# shape; fp16 (with the erf GELU) and the store path on the two small shapes.
_BIAS_CASES = [
    (shape, torch.bfloat16, True, activation, bias)
    for shape, activation, bias in itertools.product(
        _BIAS_SHAPES, [None, "gelu_tanh"], ["up", "down", "both"]
    )
] + [
    (shape, dtype, output, activation, "both")
    for shape in _BIAS_SHAPES[:2]
    for dtype, output, activation in [
        (torch.float16, True, "gelu"),
        (torch.bfloat16, False, "gelu_tanh"),
    ]
]


@pytest.mark.parametrize("shape, dtype, output, activation, bias", _BIAS_CASES)
def test_ff_a16w16_fused_ungated_bias(shape, dtype, output, activation, bias):
    batch, hidden_dim, intermediate_dim, one_program_n = shape
    torch.manual_seed(0)
    b_up, b_down = _biases(bias, hidden_dim, intermediate_dim, dtype)
    ff_ungated_test(
        ff_a16w16_fused_ungated,
        batch=batch,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        dtype=dtype,
        output=output,
        activation=activation,
        y_init="zeros",
        b_up=b_up,
        b_down=b_down,
        config=_ff_config(hidden_dim, intermediate_dim, one_program_n),
    )


# fp32 biases with bf16 x: the kernel adds each bias in fp32, so the wrapper
# accepts the dtype of x or float32. Both bias flags, on a shape with one
# program along N without y (store path) and one with several (atomic adds).
@pytest.mark.parametrize(
    "shape, output", [((8, 32, 256, True), False), ((17, 200, 384, False), True)]
)
def test_ff_a16w16_fused_ungated_fp32_bias(shape, output):
    batch, hidden_dim, intermediate_dim, one_program_n = shape
    torch.manual_seed(0)
    b_up, b_down = _biases("both", hidden_dim, intermediate_dim, torch.float32)
    ff_ungated_test(
        ff_a16w16_fused_ungated,
        batch=batch,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        dtype=torch.bfloat16,
        output=output,
        activation="gelu_tanh",
        y_init="zeros",
        b_up=b_up,
        b_down=b_down,
        config=_ff_config(hidden_dim, intermediate_dim, one_program_n),
    )


# With y not given and one program along N, the kernel stores y instead of adding
# to a zero-filled y. Each element gets one partial product either way, so the
# two paths must give the same bits. The last shape has four programs along M.
@pytest.mark.parametrize(
    "batch, hidden_dim, intermediate_dim",
    [(8, 32, 256), (16, 64, 512), (1, 128, 512), (3, 5, 2), (64, 64, 512)],
)
@pytest.mark.parametrize("with_bias", [False, True])
def test_ff_a16w16_fused_ungated_store_matches_atomic(
    batch, hidden_dim, intermediate_dim, with_bias
):
    torch.manual_seed(0)
    dtype = torch.bfloat16
    x, w1, w2, out_dtype, _, y = generate_ff_inputs(
        batch, hidden_dim, intermediate_dim, dtype, output=True, y_init="zeros"
    )
    b_up, b_down = _biases(
        "both" if with_bias else None, hidden_dim, intermediate_dim, dtype
    )
    kwargs = {
        "activation": "gelu_tanh",
        "config": _ff_config(hidden_dim, intermediate_dim, one_program_n=True),
        "b_up": b_up,
        "b_down": b_down,
    }
    stored = ff_a16w16_fused_ungated(x, w1, w2, out_dtype, **kwargs)
    added = ff_a16w16_fused_ungated(x, w1, w2, out_dtype, y=y, **kwargs)
    assert torch.equal(stored, added)


# The same for the gated kernel, which has the store path as well.
@pytest.mark.parametrize(
    "batch, hidden_dim, intermediate_dim", [(8, 32, 128), (64, 64, 256)]
)
def test_ff_a16w16_fused_gated_store_matches_atomic(
    batch, hidden_dim, intermediate_dim
):
    torch.manual_seed(0)
    x, w1, w2, out_dtype, _, y = generate_ff_inputs(
        batch,
        hidden_dim,
        intermediate_dim,
        torch.bfloat16,
        gating=True,
        output=True,
        y_init="zeros",
    )
    kwargs = {
        "activation": "silu_exp2",
        "config": _ff_config(hidden_dim, intermediate_dim, True, gated=True),
    }
    stored = ff_a16w16_fused_gated(x, w1, w2, out_dtype, **kwargs)
    added = ff_a16w16_fused_gated(x, w1, w2, out_dtype, y=y, **kwargs)
    assert torch.equal(stored, added)


# A given y: accumulate=True (the default) adds the result to it,
# accumulate=False overwrites it, with stores (one program along N) or with
# atomic adds after a zero fill (several programs along N).
@pytest.mark.parametrize("one_program_n", [True, False])
@pytest.mark.parametrize("gated", [False, True])
def test_ff_a16w16_fused_y_accumulate(gated, one_program_n):
    torch.manual_seed(0)
    batch, hidden_dim, intermediate_dim = (16, 64, 256)
    fn = ff_a16w16_fused_gated if gated else ff_a16w16_fused_ungated
    x, w1, w2, out_dtype, _, _ = generate_ff_inputs(
        batch, hidden_dim, intermediate_dim, torch.bfloat16, gating=gated, output=False
    )
    kwargs = {
        "activation": "gelu_tanh",
        "config": _ff_config(hidden_dim, intermediate_dim, one_program_n, gated),
    }
    result = fn(x, w1, w2, out_dtype, **kwargs)
    y0 = torch.randn(batch, hidden_dim, dtype=torch.bfloat16, device="cuda")

    y = y0.clone()
    out = fn(x, w1, w2, out_dtype, y=y, accumulate=False, **kwargs)
    assert out is y
    if one_program_n:
        assert torch.equal(out, result)
    else:
        torch.testing.assert_close(out, result, atol=1e-2, rtol=1e-2)

    y = y0.clone()
    out = fn(x, w1, w2, out_dtype, y=y, **kwargs)
    assert out is y
    torch.testing.assert_close(out, y0 + result, atol=5e-2, rtol=5e-2)


# Small FFNs with their own gfx950 config file, keyed by the (N, K) of w_up:
# (N, K) = (intermediate_dim, hidden_dim) for the ungated kernel and
# (2 * intermediate_dim, hidden_dim) for the gated one, which reads the same
# FF-A16W16-fused files. Without y, the M_LEQ_64 entries with one program along
# N take the store path; N=512-K=128 has several programs along N. Elsewhere
# these shapes get DEFAULT.json, so the cases run on every arch.
_SMALL_FILE_KEYS = [(256, 32), (512, 64), (128, 32), (192, 48), (256, 64), (512, 128)]
_SMALL_FILE_CASES = [
    (gated, 16, k, n // 2 if gated else n, torch.bfloat16, False, "silu_exp2")
    for n, k in _SMALL_FILE_KEYS
    for gated in (False, True)
] + [(True, 64, 64, 256, torch.float16, True, "gelu")]


@pytest.mark.parametrize(
    "gated, batch, hidden_dim, intermediate_dim, dtype, output, activation",
    _SMALL_FILE_CASES,
)
def test_ff_a16w16_fused_small_ffn_config(
    gated, batch, hidden_dim, intermediate_dim, dtype, output, activation
):
    torch.manual_seed(0)
    (ff_gated_test if gated else ff_ungated_test)(
        ff_a16w16_fused_gated if gated else ff_a16w16_fused_ungated,
        batch=batch,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        dtype=dtype,
        output=output,
        activation=activation,
        y_init="zeros",
    )


# The asserts fire before any launch.
@pytest.mark.parametrize(
    "name, make_bias, match",
    [
        ("b_up", lambda d, k: torch.zeros(32, dtype=d, device="cuda"), "shape"),
        ("b_down", lambda d, k: torch.zeros(256, dtype=d, device="cuda"), "shape"),
        (
            "b_up",
            lambda d, k: torch.zeros(512, dtype=d, device="cuda")[::2],
            "contiguous",
        ),
        (
            "b_down",
            lambda d, k: torch.zeros(64, dtype=d, device="cuda")[::2],
            "contiguous",
        ),
        (
            "b_up",
            lambda d, k: torch.zeros(256, dtype=torch.float16, device="cuda"),
            "dtype",
        ),
        ("b_down", lambda d, k: torch.zeros(k, dtype=d, device="cpu"), "device"),
    ],
)
def test_ff_a16w16_fused_ungated_bias_rejects(name, make_bias, match):
    x, w1, w2, out_dtype, _, _ = generate_ff_inputs(
        8, 32, 256, torch.bfloat16, output=False
    )
    bias = make_bias(torch.bfloat16, 32)
    with pytest.raises(AssertionError, match=f"{name} must .*{match}"):
        ff_a16w16_fused_ungated(x, w1, w2, out_dtype, **{name: bias})


@pytest.mark.parametrize("with_config", [False, True])
def test_ff_a16w16_fused_ungated_rejects_empty_intermediate(with_config):
    # N = 0 would launch no program, so y (and b_down) would never be written.
    x = torch.randn(8, 32, dtype=torch.bfloat16, device="cuda")
    w = torch.empty(0, 32, dtype=torch.bfloat16, device="cuda")
    b_down = torch.randn(32, dtype=torch.bfloat16, device="cuda")
    config = _ff_config(32, 16, one_program_n=True) if with_config else None
    with pytest.raises(AssertionError, match="w_up must have at least one row"):
        ff_a16w16_fused_ungated(x, w, w, torch.bfloat16, config=config, b_down=b_down)
