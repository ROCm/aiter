# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""One process launches one FlyDSL kernel on two GPUs in turn.

FlyDSL prints a failed launch and does not raise, so every case checks the
result. The convolution cases keep cuda:0 current while the tensors are on
either GPU: the launch must go to the tensors' GPU.
"""

import sys

import pytest
import torch

from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.flydsl.conv_kernels import (
    SUPPORTED_GFX,
    _ncdhw_to_ndhwc,
    flydsl_conv_implicit,
)
from aiter.ops.flydsl.herd_topk import herd_finalize_candidates
from aiter.test_common import checkAllclose

pytestmark = pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="requires two AMD GPUs"
)

GPUS = (1, 0, 1, 0)


def _synchronize():
    for gpu in (0, 1):
        torch.cuda.synchronize(gpu)


def test_herd_finalize():
    """HERD launches through `_run_compiled`, outside the AOT cache."""
    tokens, experts, topk = 64, 128, 4
    generator = torch.Generator().manual_seed(1250)
    # Every expert is on equally many rows, so each row drops its lowest weight.
    ids = (torch.arange(tokens)[:, None] + torch.arange(topk + 1) * 7) % tokens
    values = torch.rand(tokens, topk + 1, generator=generator)
    order = ids.argsort(1)
    want_ids, want = ids.gather(1, order), values.gather(1, order)
    keep = want != want.min(1, keepdim=True).values
    want_ids, want = want_ids[keep].view(tokens, topk), want[keep].view(tokens, topk)
    want = want / want.sum(1, keepdim=True)
    for gpu in GPUS:
        with torch.cuda.device(gpu):
            weights, kept = herd_finalize_candidates(
                values.cuda(), ids.int().cuda(), experts
            )
        assert torch.equal(kept.cpu().long(), want_ids), f"cuda:{gpu}"
        err = checkAllclose(want, weights.cpu(), rtol=1e-5, atol=1e-5)
        assert err == 0, f"cuda:{gpu}: {err:.2%} of the weights differ"


def test_conv_transpose_off_the_current_gpu():
    """The implicit convolution's NCDHW transpose, which every arch can run."""
    x = torch.randn(1, 64, 4, 32, 32, generator=torch.Generator().manual_seed(0))
    x = x.bfloat16()
    want = x.permute(0, 2, 3, 4, 1)
    torch.cuda.set_device(0)
    for gpu in GPUS:
        out = _ncdhw_to_ndhwc(x.to(f"cuda:{gpu}"), None)
        _synchronize()
        assert torch.equal(out.cpu(), want), f"cuda:{gpu}"
    assert torch.cuda.current_device() == 0


@pytest.mark.skipif(
    get_gfx().split(":", 1)[0] not in SUPPORTED_GFX,
    reason=f"the implicit convolution requires one of {list(SUPPORTED_GFX)}",
)
def test_conv_implicit_off_the_current_gpu():
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(1, 64, 4, 32, 32, generator=generator).bfloat16()
    weight = torch.randn(32, 64, 3, 3, 3, generator=generator).bfloat16() / 64
    bias = torch.randn(32, generator=generator).bfloat16()
    want = torch.nn.functional.conv3d(
        x.float(), weight.float(), bias.float(), padding=1
    )
    torch.cuda.set_device(0)
    for gpu in GPUS:
        on = [t.to(f"cuda:{gpu}") for t in (x, weight, bias)]
        out = flydsl_conv_implicit(*on, padding=1)
        _synchronize()
        assert out.device.index == gpu
        err = checkAllclose(want, out.cpu().float(), rtol=2e-2, atol=2e-2)
        assert err == 0, f"cuda:{gpu}: {err:.2%} of the outputs differ"
    assert torch.cuda.current_device() == 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
