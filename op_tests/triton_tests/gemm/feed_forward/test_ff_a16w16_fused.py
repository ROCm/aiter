import itertools

import pytest
import torch
import triton

from aiter.ops.triton._triton_kernels.gemm.feed_forward.ff_a16w16_fused_ungated import (
    _get_config,
)
from aiter.ops.triton.gemm.feed_forward._utils import (
    _ff_fused_output,
    _ff_fused_reduce,
)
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
    (512, 4096, 12288),  # N=12288,K=4096 M_LEQ_512
    (1024, 4096, 12288),  # N=12288,K=4096 M_LEQ_1024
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


def _programs_along_n(batch, n, k):
    # Programs along N with the config that the wrapper loads for (M, N, K) of
    # w_up. The tests below check that the shipped config gives the path they
    # cover: one program along N (y can be stored) or several (partial sums).
    config, _ = _get_config(batch, n, k)
    return triton.cdiv(n, config["BLOCK_SIZE_N"])


def _biases(bias, hidden_dim, intermediate_dim, dtype):
    b_up = b_down = None
    if bias in ("up", "both"):
        b_up = torch.randn(intermediate_dim, dtype=dtype, device="cuda")
    if bias in ("down", "both"):
        b_down = torch.randn(hidden_dim, dtype=dtype, device="cuda")
    return b_up, b_down


# Optional b_up / b_down of the ungated FF. With the shipped configs of gfx950
# and gfx942, the first three shapes have one program along N and the last
# three have several: (17, 200 -> 384) has a ragged K tail, (7, 512 -> 1120) a
# ragged N tail and (64, 1024 -> 4096) 16 programs along N. With y given
# (output=True) every shape takes the partial-sum path; without it the one-program
# shapes take the store path.
_BIAS_SHAPES = [
    (8, 32, 256, True),
    (16, 64, 256, True),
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
    programs = _programs_along_n(batch, intermediate_dim, hidden_dim)
    assert (programs == 1) == one_program_n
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
    )


# fp32 biases with bf16 x: the kernel adds each bias in fp32, so the wrapper
# accepts the dtype of x or float32. Both bias flags, on a shape with one
# program along N without y (store path) and one with several (partial sums).
@pytest.mark.parametrize(
    "shape, output", [((8, 32, 256, True), False), ((17, 200, 384, False), True)]
)
def test_ff_a16w16_fused_ungated_fp32_bias(shape, output):
    batch, hidden_dim, intermediate_dim, one_program_n = shape
    programs = _programs_along_n(batch, intermediate_dim, hidden_dim)
    assert (programs == 1) == one_program_n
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
    )


# With y not given and one program along N, the kernel stores y directly. Given
# y with accumulate, the kernel writes an fp32 partial and y is added to it.
# Each element gets one partial product either way, so the two paths must give
# the same bits. Every shape has one program along N with the shipped configs of
# gfx950 and gfx942; on gfx950 the last one has four programs along M.
@pytest.mark.parametrize(
    "batch, hidden_dim, intermediate_dim",
    [(8, 32, 256), (16, 64, 256), (1, 128, 256), (3, 5, 2), (64, 32, 128)],
)
@pytest.mark.parametrize("with_bias", [False, True])
def test_ff_a16w16_fused_ungated_store_matches_add(
    batch, hidden_dim, intermediate_dim, with_bias
):
    assert _programs_along_n(batch, intermediate_dim, hidden_dim) == 1
    torch.manual_seed(0)
    dtype = torch.bfloat16
    x, w1, w2, out_dtype, _, y = generate_ff_inputs(
        batch, hidden_dim, intermediate_dim, dtype, output=True, y_init="zeros"
    )
    b_up, b_down = _biases(
        "both" if with_bias else None, hidden_dim, intermediate_dim, dtype
    )
    kwargs = {"activation": "gelu_tanh", "b_up": b_up, "b_down": b_down}
    stored = ff_a16w16_fused_ungated(x, w1, w2, out_dtype, **kwargs)
    added = ff_a16w16_fused_ungated(x, w1, w2, out_dtype, y=y, **kwargs)
    assert torch.equal(stored, added)


# The same for the gated kernel, which has the store path as well. N of w_up is
# 2 * intermediate_dim.
@pytest.mark.parametrize(
    "batch, hidden_dim, intermediate_dim", [(8, 32, 128), (64, 64, 128)]
)
def test_ff_a16w16_fused_gated_store_matches_add(batch, hidden_dim, intermediate_dim):
    assert _programs_along_n(batch, 2 * intermediate_dim, hidden_dim) == 1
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
    stored = ff_a16w16_fused_gated(x, w1, w2, out_dtype, activation="silu_exp2")
    added = ff_a16w16_fused_gated(x, w1, w2, out_dtype, y=y, activation="silu_exp2")
    assert torch.equal(stored, added)


# A given y: accumulate=True (the default) adds the result to it,
# accumulate=False overwrites it, with stores (one program along N) or with
# the fixed-order sum of the partials (several programs along N).
@pytest.mark.parametrize(
    "gated, intermediate_dim, one_program_n",
    [(False, 256, True), (False, 1024, False), (True, 128, True), (True, 512, False)],
)
def test_ff_a16w16_fused_y_accumulate(gated, intermediate_dim, one_program_n):
    batch, hidden_dim = 16, 64
    n = intermediate_dim * (2 if gated else 1)
    assert (_programs_along_n(batch, n, hidden_dim) == 1) == one_program_n
    torch.manual_seed(0)
    fn = ff_a16w16_fused_gated if gated else ff_a16w16_fused_ungated
    x, w1, w2, out_dtype, _, _ = generate_ff_inputs(
        batch, hidden_dim, intermediate_dim, torch.bfloat16, gating=gated, output=False
    )
    result = fn(x, w1, w2, out_dtype, activation="gelu_tanh")
    y0 = torch.randn(batch, hidden_dim, dtype=torch.bfloat16, device="cuda")

    y = y0.clone()
    out = fn(x, w1, w2, out_dtype, y=y, accumulate=False, activation="gelu_tanh")
    assert out is y
    assert torch.equal(out, result)

    y = y0.clone()
    out = fn(x, w1, w2, out_dtype, y=y, activation="gelu_tanh")
    assert out is y
    torch.testing.assert_close(out, y0 + result, atol=5e-2, rtol=5e-2)


# _ff_fused_output and _ff_fused_reduce are host code: where the kernel writes
# (out, or fp32 partials per program along N) and how the partials are summed.
@pytest.mark.parametrize("n_programs", [1, 3])
@pytest.mark.parametrize(
    "given_y, accumulate", [(False, True), (True, True), (True, False)]
)
def test_ff_fused_output(given_y, accumulate, n_programs):
    shape, dtype, device = (3, 5), torch.bfloat16, torch.device("cuda", 0)
    y0 = torch.full(shape, 2.0, dtype=dtype, device=device) if given_y else None
    y_in = None if y0 is None else y0.clone()
    out, partials = _ff_fused_output(y_in, accumulate, n_programs, shape, dtype, device)
    if n_programs == 1 and not (given_y and accumulate):
        # One partial product per element: the kernel stores into out.
        assert partials is None
        assert out.shape == shape and out.dtype == dtype and out.device == device
        if given_y:
            assert out is y_in
            assert torch.equal(out, y0)
        return
    assert partials.shape == (n_programs, *shape)
    assert partials.dtype == dtype
    # Each program along N contributes 0.5 to every element.
    partials.fill_(0.5)
    result = _ff_fused_reduce(y_in, partials, accumulate)
    expected = torch.full(shape, 0.5 * n_programs, dtype=dtype, device=device)
    if given_y and accumulate:
        expected += y0
    if given_y:
        assert result is y_in
    assert result.dtype == dtype and result.device == device
    assert torch.equal(result, expected)


# The same inputs give the same bits on every call: the partials are summed in a
# fixed order, with no atomic adds.
@pytest.mark.parametrize(
    "fn, batch, hidden_dim, intermediate_dim",
    [
        (ff_a16w16_fused_ungated, 17, 200, 384),
        (ff_a16w16_fused_ungated, 64, 1024, 4096),
        (ff_a16w16_fused_ungated, 1795, 4096, 12288),
        (ff_a16w16_fused_gated, 64, 1024, 4096),
    ],
)
def test_ff_a16w16_fused_deterministic(fn, batch, hidden_dim, intermediate_dim):
    gated = fn is ff_a16w16_fused_gated
    torch.manual_seed(0)
    x, w1, w2, out_dtype, _, _ = generate_ff_inputs(
        batch,
        hidden_dim,
        intermediate_dim,
        torch.bfloat16,
        gating=gated,
        output=False,
    )
    first = fn(x, w1, w2, out_dtype, activation="gelu_tanh")
    for _ in range(3):
        assert torch.equal(fn(x, w1, w2, out_dtype, activation="gelu_tanh"), first)
    # With a given y (accumulate), the sum is added to it in the same way.
    y0 = torch.randn(batch, hidden_dim, dtype=torch.bfloat16, device="cuda")
    first_add = fn(x, w1, w2, out_dtype, y=y0.clone(), activation="gelu_tanh")
    for _ in range(3):
        y = y0.clone()
        out = fn(x, w1, w2, out_dtype, y=y, activation="gelu_tanh")
        assert torch.equal(out, first_add)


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


def test_ff_a16w16_fused_ungated_rejects_empty_intermediate():
    # N = 0 would launch no program, so y (and b_down) would never be written.
    x = torch.randn(8, 32, dtype=torch.bfloat16, device="cuda")
    w = torch.empty(0, 32, dtype=torch.bfloat16, device="cuda")
    b_down = torch.randn(32, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(AssertionError, match="w_up must have at least one row"):
        ff_a16w16_fused_ungated(x, w, w, torch.bfloat16, b_down=b_down)
