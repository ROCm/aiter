# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton.fusions.fused_sigmoid_mul import fused_sigmoid_mul

LOG2_E = 1.44269504089
_K3_TP8_WIDTH = 4096


def sigmoid_exp2_ref(t: torch.Tensor) -> torch.Tensor:
    """Match ``_sigmoid_exp2`` in Triton (exp2 form, computed in fp32)."""
    x = t.float()
    return 1.0 / (1.0 + torch.exp2(-(x * LOG2_E)))


def torch_sigmoid_mul_ref(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """fp32 product, rounded once -- what the kernel does."""
    return (x.float() * sigmoid_exp2_ref(gate)).to(x.dtype)


def generate_fused_sigmoid_mul_inputs(shape, dtype, device="cuda"):
    """(x, gate) for the given shape/dtype. Shared with the benchmark."""
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=dtype, device=device)
    gate = torch.randn(shape, dtype=dtype, device=device)
    return x, gate


@pytest.mark.parametrize(
    "shape",
    [
        (4, 64),
        (128, 256),
        (31, 500),
        (2, 16, 128),
        (1, 3, 7, 32),
        (1, _K3_TP8_WIDTH),
        (8192, 512),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("use_explicit_out", [False, True])
def test_fused_sigmoid_mul(shape, dtype, use_explicit_out):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    x, gate = generate_fused_sigmoid_mul_inputs(shape, dtype)
    ref = torch_sigmoid_mul_ref(x, gate)

    if use_explicit_out:
        out = torch.empty_like(x)
        ret = fused_sigmoid_mul(x, gate, out)
        assert ret is out
        torch.testing.assert_close(
            x, generate_fused_sigmoid_mul_inputs(shape, dtype)[0]
        )
    else:
        ret = fused_sigmoid_mul(x, gate)
        assert ret is x

    torch.testing.assert_close(ret, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "n_tokens",
    [1, 2, 4, 8, 16, 32, 64, 128, 1166, 8192],
    ids=lambda n: f"tokens{n}",
)
def test_fused_sigmoid_mul_k3_mla_gate_shapes(n_tokens):
    """MLA output gating at Kimi-K3 TP8 width, across decode and prefill."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    dtype = torch.bfloat16
    x, gate = generate_fused_sigmoid_mul_inputs((n_tokens, _K3_TP8_WIDTH), dtype)
    ref = torch_sigmoid_mul_ref(x, gate)
    torch.testing.assert_close(fused_sigmoid_mul(x, gate), ref, rtol=1e-2, atol=1e-2)


def test_fused_sigmoid_mul_matches_eager_within_dtype_noise():
    """Agreement with the eager form the fusion replaces."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    dtype = torch.bfloat16
    x, gate = generate_fused_sigmoid_mul_inputs((4096, 1024), dtype)
    eager = x * gate.sigmoid()
    torch.testing.assert_close(
        fused_sigmoid_mul(x.clone(), gate), eager, rtol=2e-2, atol=2e-2
    )


def test_fused_sigmoid_mul_empty():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    x = torch.empty(0, dtype=torch.bfloat16, device="cuda")
    gate = torch.empty(0, dtype=torch.bfloat16, device="cuda")
    assert fused_sigmoid_mul(x, gate).numel() == 0


# Kimi-K3 TP8 MLA output gate, per rank: 12 heads x v_head_dim 128.
_K3_GATE_WIDTH = 1536
# The gate is the last shard of the merged [q_a | kv_a | gate] GEMM output.
_K3_MERGED_ROW = 1536 + 576 + _K3_GATE_WIDTH
# attn_out kept at the 16 heads the ASM MLA kernels run at (16 x 128).
_K3_PADDED_ATTN_ROW = 2048


@pytest.mark.parametrize(
    "n_tokens", [1, 7, 56, 64, 1166, 7827], ids=lambda n: f"tokens{n}"
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("x_layout", ["contiguous", "padded_heads"])
@pytest.mark.parametrize("use_explicit_out", [False, True])
def test_fused_sigmoid_mul_row_strided(n_tokens, dtype, x_layout, use_explicit_out):
    """Row-strided 2-D views, as the K3 MLA gate passes them: the gate is a column
    slice of the merged GEMM output, attn_out optionally a slice of a padded buffer."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(0)
    merged = torch.randn(n_tokens, _K3_MERGED_ROW, dtype=dtype, device="cuda")
    gate = merged[:, _K3_MERGED_ROW - _K3_GATE_WIDTH :]
    if x_layout == "padded_heads":
        x_buf = torch.randn(n_tokens, _K3_PADDED_ATTN_ROW, dtype=dtype, device="cuda")
        x = x_buf[:, :_K3_GATE_WIDTH]
    else:
        x_buf = torch.randn(n_tokens, _K3_GATE_WIDTH, dtype=dtype, device="cuda")
        x = x_buf
    ref = torch_sigmoid_mul_ref(x, gate)
    merged_before, x_buf_before = merged.clone(), x_buf.clone()

    if use_explicit_out:
        out = torch.empty(n_tokens, _K3_GATE_WIDTH, dtype=dtype, device="cuda")
        ret = fused_sigmoid_mul(x, gate, out)
        assert ret is out
        assert torch.equal(x_buf, x_buf_before), "x must be left untouched"
    else:
        ret = fused_sigmoid_mul(x, gate)
        assert ret is x
        assert torch.equal(
            x_buf[:, _K3_GATE_WIDTH:], x_buf_before[:, _K3_GATE_WIDTH:]
        ), "in-place write must stay inside the x view"

    torch.testing.assert_close(ret, ref, rtol=1e-2, atol=1e-2)
    assert torch.equal(merged, merged_before), "the gate source must be untouched"


_MUSE_HEAD_DIM = 64
_MUSE_GATE_WIDTH = 32 * _MUSE_HEAD_DIM
# The gate is the last shard of a packed projection row.
_MUSE_PACKED_ROW = 4608
_MUSE_EPS = 1e-6


def _bf16_ulp(t: torch.Tensor) -> torch.Tensor:
    """Spacing of BF16 values at |t| (8 significant bits), in fp32."""
    _, exponent = torch.frexp(t.float().abs().clamp_min(2.0**-126))
    return torch.ldexp(torch.ones_like(t, dtype=torch.float32), exponent - 8)


def _grouped_rmsnorm_ref(x: torch.Tensor, group: int, eps: float) -> torch.Tensor:
    heads = x.reshape(-1, group).float()
    norm = heads * torch.rsqrt(heads.square().mean(-1, keepdim=True) + eps)
    return norm.to(x.dtype).view(x.shape)


def _assert_grouped_gate_close(actual, x, gate, group=_MUSE_HEAD_DIM, eps=_MUSE_EPS):
    """The kernel rounds the normalized value to BF16 before the product, as the
    eager two-step form does. Its rsqrt need not round the same way when the
    exact value sits on a BF16 midpoint, so allow one BF16 step in the
    normalized value (scaled by the gate) plus one in the product."""
    norm = _grouped_rmsnorm_ref(x, group, eps)
    sigmoid = gate.sigmoid()
    expected = norm * sigmoid
    bound = _bf16_ulp(norm) * sigmoid.float() + _bf16_ulp(expected)
    err = (actual.float() - expected.float()).abs()
    worst = (err - bound).argmax() if err.numel() else None
    assert err.numel() == 0 or bool((err <= bound).all()), (
        f"max excess {(err - bound).flatten()[worst].item():.3g} at flat index "
        f"{worst.item()}: actual {actual.flatten()[worst].item()}, "
        f"expected {expected.flatten()[worst].item()}"
    )


@pytest.mark.parametrize("tokens", [0, 1, 64, 129, 4099])
@pytest.mark.parametrize("packed_gate", [True, False])
def test_fused_sigmoid_mul_head_rmsnorm(tokens, packed_gate):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    dtype = torch.bfloat16
    width = _MUSE_GATE_WIDTH
    x, gate = generate_fused_sigmoid_mul_inputs((tokens, width), dtype)
    if packed_gate:
        gate = torch.randn(tokens, _MUSE_PACKED_ROW, dtype=dtype, device="cuda")[
            :, -width:
        ]
    norm = _grouped_rmsnorm_ref(x, _MUSE_HEAD_DIM, _MUSE_EPS)
    expected = norm * gate.sigmoid()

    fused = fused_sigmoid_mul(
        x,
        gate,
        torch.empty_like(x),
        rms_group_size=_MUSE_HEAD_DIM,
        rms_eps=_MUSE_EPS,
        round_sigmoid=True,
    )
    # In place: overwrites norm.
    separate_gate = fused_sigmoid_mul(norm, gate, round_sigmoid=True)

    _assert_grouped_gate_close(fused, x, gate)
    torch.testing.assert_close(separate_gate, expected, rtol=8e-3, atol=2e-3)


def test_fused_sigmoid_mul_head_rmsnorm_bf16_midpoint():
    """A group whose normalized value lands next to a BF16 midpoint
    (-2.3359375): the fused result may round to either neighbour."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    x, gate = generate_fused_sigmoid_mul_inputs((4099, 2048), torch.bfloat16)
    x = x[1337:1338, 512:576].contiguous()
    gate = gate[1337:1338, 512:576].contiguous()
    actual = fused_sigmoid_mul(
        x,
        gate,
        torch.empty_like(x),
        rms_group_size=_MUSE_HEAD_DIM,
        rms_eps=_MUSE_EPS,
        round_sigmoid=True,
    )
    _assert_grouped_gate_close(actual, x, gate)


def _gluon_tdm_call_counter(monkeypatch):
    """Count launches of the gfx1250 TDM kernel through the wrapper."""
    calls = []
    try:
        from aiter.ops.triton._gluon_kernels.gfx1250.fusions import (
            fused_sigmoid_mul as gluon_mod,
        )
    except ImportError:  # no Gluon in this Triton: the wrapper cannot pick TDM
        return calls

    kernel = gluon_mod._rms_sigmoid_mul_gfx1250

    class _Counting:
        def __getitem__(self, grid):
            calls.append(grid)
            return kernel[grid]

    monkeypatch.setattr(gluon_mod, "_rms_sigmoid_mul_gfx1250", _Counting())
    return calls


def _require_gfx1250():
    from aiter.ops.triton.fusions.fused_sigmoid_mul import _GLUON_SUPPORTED_ARCHS
    from aiter.ops.triton.utils._triton.arch_info import get_arch

    if not torch.cuda.is_available() or get_arch() not in _GLUON_SUPPORTED_ARCHS:
        pytest.skip("gfx1250 required")


def _tdm_min_rows() -> int:
    from aiter.ops.triton.utils.config_utils import (
        load_config_json,
        resolve_config_dir,
    )

    path = resolve_config_dir(
        "fusions", "FUSED_SIGMOID_MUL", backend="gluon", arch="gfx1250"
    )
    return load_config_json(f"{path}/DEFAULT.json", required=True)["MIN_ROWS"]


@pytest.mark.parametrize("path", ["triton", "tdm"])
def test_fused_sigmoid_mul_matches_two_launches_on_gfx1250(path, monkeypatch):
    """One launch against the AITER RMSNorm + gate pair it replaces, on both the
    small-batch Triton path and the TDM path (MIN_ROWS and above, odd tail)."""
    from aiter import rms_norm

    _require_gfx1250()
    calls = _gluon_tdm_call_counter(monkeypatch)
    rows = 64 if path == "triton" else _tdm_min_rows() + 3

    dtype = torch.bfloat16
    x, _ = generate_fused_sigmoid_mul_inputs((rows, _MUSE_GATE_WIDTH), dtype)
    gate = torch.randn(rows, _MUSE_PACKED_ROW, dtype=dtype, device="cuda")[
        :, -_MUSE_GATE_WIDTH:
    ]
    unit_weight = torch.ones(_MUSE_HEAD_DIM, dtype=dtype, device="cuda")
    norm = rms_norm(x.view(-1, _MUSE_HEAD_DIM), unit_weight, _MUSE_EPS).view_as(x)
    expected = fused_sigmoid_mul(norm, gate, round_sigmoid=True)
    actual = fused_sigmoid_mul(
        x,
        gate,
        torch.empty_like(x),
        rms_group_size=_MUSE_HEAD_DIM,
        rms_eps=_MUSE_EPS,
        round_sigmoid=True,
    )
    assert len(calls) == (path == "tdm"), f"TDM launches: {len(calls)}"
    torch.testing.assert_close(actual, expected, rtol=8e-3, atol=2e-3)


@pytest.mark.parametrize("tokens", [64, 4099], ids=lambda n: f"tokens{n}")
@pytest.mark.parametrize("x_layout", ["contiguous", "padded"])
@pytest.mark.parametrize("use_explicit_out", [False, True])
def test_fused_sigmoid_mul_head_rmsnorm_in_place_and_strided(
    tokens, x_layout, use_explicit_out, monkeypatch
):
    """The production call: gate a column slice of the packed projection, x
    optionally a slice of a padded buffer, and the result written back into x.
    Covers the Triton path and, on gfx1250 at 4099 rows, the TDM path."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from aiter.ops.triton.fusions.fused_sigmoid_mul import _GLUON_SUPPORTED_ARCHS
    from aiter.ops.triton.utils._triton.arch_info import get_arch

    calls = _gluon_tdm_call_counter(monkeypatch)
    dtype = torch.bfloat16
    width = _MUSE_GATE_WIDTH
    torch.manual_seed(0)
    packed = torch.randn(tokens, _MUSE_PACKED_ROW, dtype=dtype, device="cuda")
    gate = packed[:, -width:]
    x_buf = torch.randn(
        tokens, width + (512 if x_layout == "padded" else 0), dtype=dtype, device="cuda"
    )
    x = x_buf[:, :width]
    x_ref = x.clone()
    packed_before, x_buf_before = packed.clone(), x_buf.clone()

    if use_explicit_out:
        out_buf = torch.full((tokens, width + 256), 7.0, dtype=dtype, device="cuda")
        out = out_buf[:, :width]
        ret = fused_sigmoid_mul(
            x,
            gate,
            out,
            rms_group_size=_MUSE_HEAD_DIM,
            rms_eps=_MUSE_EPS,
            round_sigmoid=True,
        )
        assert ret is out
        assert torch.equal(x_buf, x_buf_before), "x must be left untouched"
        assert bool((out_buf[:, width:] == 7.0).all()), "out padding was written"
    else:
        ret = fused_sigmoid_mul(
            x,
            gate,
            rms_group_size=_MUSE_HEAD_DIM,
            rms_eps=_MUSE_EPS,
            round_sigmoid=True,
        )
        assert ret is x
        assert torch.equal(
            x_buf[:, width:], x_buf_before[:, width:]
        ), "in-place write must stay inside the x view"

    _assert_grouped_gate_close(ret, x_ref, gate)
    assert torch.equal(packed, packed_before), "the gate source must be untouched"
    expect_tdm = get_arch() in _GLUON_SUPPORTED_ARCHS and tokens >= _tdm_min_rows()
    assert len(calls) == expect_tdm, f"TDM launches: {len(calls)}"
