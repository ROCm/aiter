# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton.fusions.hc_mix_up import hc_mix_up
from aiter.ops.triton.utils._triton import arch_info


def _gluon_runtime_ok() -> bool:
    try:
        from aiter.ops.triton._gluon_kernels.gfx950.fusions import hc_mix_up as k
    except (ImportError, AttributeError):
        return False
    return k.GLUON_RUNTIME_OK


pytestmark = pytest.mark.skipif(
    arch_info.get_arch() != "gfx950", reason="hc_mix_up needs gfx950"
)

# (hc, hidden, rank): Qwen3.8-Flash-Next first. 96 hidden columns are three
# 32-column tiles, which do not divide over the XCDs.
_GEOMETRIES = [(4, 2560, 320), (4, 2048, 256), (2, 1280, 128), (4, 96, 96)]
# One row, a short tile, a full tile, a full tile and a short one, many tiles.
_ROWS = [1, 7, 128, 193, 4099]


def test_gluon_api_is_present():
    """CI on gfx950 has the Gluon CDNA4 API, so the other tests run there."""
    assert _gluon_runtime_ok()


def _operands(rows, hc, hidden, rank, dtype, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    act = torch.randn((rows, rank), generator=g, dtype=dtype, device="cuda")
    up_weight = 0.1 * torch.randn(
        (hc * hidden, rank), generator=g, dtype=dtype, device="cuda"
    )
    normed = torch.randn((rows, hc * hidden), generator=g, dtype=dtype, device="cuda")
    return act, up_weight, normed


def _reference(act, up_weight, normed, hc):
    """The two-launch path: an up GEMM stored in the operand dtype, then the
    gated mean in FP32."""
    up = (act.float() @ up_weight.float().T).to(act.dtype).float()
    rows = normed.shape[0]
    gated = torch.sigmoid(up).view(rows, hc, -1) * normed.float().view(rows, hc, -1)
    return gated.mean(dim=1).to(normed.dtype)


def _assert_close(got, want):
    # Only the GEMM accumulation order differs, so a rounded up value can
    # move by one unit in the last place.
    torch.testing.assert_close(got, want, rtol=1e-2, atol=8e-3)
    assert (got.float() - want.float()).abs().mean() < 1e-4


# The row counts on the first geometry in BF16, one row count on each other
# geometry (rank, two branches, the XCD fallback), and FP16.
_CASES = (
    [(rows, *_GEOMETRIES[0], torch.bfloat16) for rows in _ROWS]
    + [(193, *geometry, torch.bfloat16) for geometry in _GEOMETRIES[1:]]
    + [(193, *_GEOMETRIES[0], torch.float16)]
)


@pytest.mark.parametrize("rows, hc, hidden, rank, dtype", _CASES)
def test_hc_mix_up_matches_reference(rows, hc, hidden, rank, dtype):
    act, up_weight, normed = _operands(rows, hc, hidden, rank, dtype, seed=rows)
    _assert_close(
        hc_mix_up(act, up_weight, normed, hc), _reference(act, up_weight, normed, hc)
    )


def test_hc_mix_up_reads_strided_rows():
    hc, hidden, rank = _GEOMETRIES[0]
    act, up_weight, normed = _operands(300, hc, hidden, rank + 64, torch.bfloat16)
    act = act[:, 32 : 32 + rank]
    up_weight = up_weight[:, :rank].contiguous()
    wide = torch.randn((300, hc * hidden + 128), dtype=torch.bfloat16, device="cuda")
    normed = wide[:, 64 : 64 + hc * hidden]
    _assert_close(
        hc_mix_up(act, up_weight, normed, hc), _reference(act, up_weight, normed, hc)
    )


def test_hc_mix_up_row_strides_of_eight_elements():
    """Row strides that are multiples of 8 but not of 16 elements."""
    hc, hidden, rank = _GEOMETRIES[0]
    act, up_weight, normed = _operands(300, hc, hidden, rank + 8, torch.bfloat16)
    act = act[:, :rank]
    up_weight = up_weight[:, :rank].contiguous()
    wide = torch.randn((300, hc * hidden + 8), dtype=torch.bfloat16, device="cuda")
    normed = wide[:, : hc * hidden]
    out = torch.empty((300, hidden + 8), dtype=torch.bfloat16, device="cuda")
    got = hc_mix_up(act, up_weight, normed, hc, out=out[:, :hidden])
    _assert_close(got, _reference(act, up_weight, normed, hc))


def test_hc_mix_up_writes_rows_of_a_larger_buffer():
    hc, hidden, rank = _GEOMETRIES[0]
    act, up_weight, normed = _operands(300, hc, hidden, rank, torch.bfloat16, seed=1)
    full = torch.full((500, hidden), float("nan"), dtype=torch.bfloat16, device="cuda")
    out = full[100:400]
    got = hc_mix_up(act, up_weight, normed, hc, out=out)
    assert got.data_ptr() == out.data_ptr()
    assert full[:100].isnan().all() and full[400:].isnan().all()
    _assert_close(got, _reference(act, up_weight, normed, hc))


def test_hc_mix_up_takes_no_rows():
    hc, hidden, rank = _GEOMETRIES[0]
    act, up_weight, normed = _operands(0, hc, hidden, rank, torch.bfloat16)
    assert hc_mix_up(act, up_weight, normed, hc).shape == (0, hidden)


def test_hc_mix_up_row_offsets_above_the_int32_range():
    """act, normed and out have a row stride of 8.4M elements, so the third row
    tile of each starts past 2**31 elements."""
    hc, hidden, rank = _GEOMETRIES[3]
    rows, stride = 260, 8_400_000
    g = torch.Generator(device="cuda").manual_seed(5)
    inputs = torch.empty((rows, stride), dtype=torch.bfloat16, device="cuda")
    act = inputs[:, :rank]
    normed = inputs[:, 128 : 128 + hc * hidden]
    act.normal_(generator=g)
    normed.normal_(generator=g)
    up_weight = 0.1 * torch.randn(
        (hc * hidden, rank), generator=g, dtype=torch.bfloat16, device="cuda"
    )
    out = torch.empty((rows, stride), dtype=torch.bfloat16, device="cuda")
    got = hc_mix_up(act, up_weight, normed, hc, out=out[:, :hidden])
    _assert_close(got, _reference(act, up_weight, normed, hc))
