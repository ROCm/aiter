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
    arch_info.get_arch() != "gfx950" or not _gluon_runtime_ok(),
    reason="hc_mix_up needs gfx950 and the Gluon CDNA4 API",
)

# (hc, hidden, rank): Qwen3.8-Flash-Next first. 96 hidden columns are three
# 32-column tiles, which do not divide over the XCDs.
_GEOMETRIES = [(4, 2560, 320), (4, 2048, 256), (2, 1280, 128), (4, 96, 96)]
_ROWS = [1, 7, 128, 160, 193, 1024, 4099]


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


@pytest.mark.parametrize("rows", _ROWS)
@pytest.mark.parametrize("hc, hidden, rank", _GEOMETRIES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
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
    # normed has more than 2**31 elements, so the last row tiles start past
    # the 32-bit range.
    hc, hidden, rank = _GEOMETRIES[0]
    rows = 2**31 // (hc * hidden) + 300
    act, up_weight, _ = _operands(rows, hc, hidden, rank, torch.bfloat16)
    normed = torch.empty((rows, hc * hidden), dtype=torch.bfloat16, device="cuda")
    normed[:300].normal_()
    normed[-300:].normal_()
    got = hc_mix_up(act, up_weight, normed, hc)
    for part in (slice(0, 300), slice(rows - 300, rows)):
        _assert_close(got[part], _reference(act[part], up_weight, normed[part], hc))
