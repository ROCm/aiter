# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
import pytest
import torch


@pytest.mark.parametrize("rows", [4096, 4097])
@pytest.mark.parametrize("with_bias", [True, False])
def test_mi308x_e384_top_six_dispatch(rows, with_bias):
    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip("requires an MI308X")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if props.gcnArchName.split(":")[0] != "gfx942" or props.multi_processor_count != 80:
        pytest.skip("requires an MI308X")

    from aiter.ops.topk import topk_gating

    # Six distinct scores at rotating expert indices. The correction bias
    # admits expert 0 even on rows where its uncorrected logit is low.
    row = torch.arange(rows, device="cuda")[:, None]
    selected = (row + torch.arange(6, device="cuda")) % 384
    logits = torch.full((rows, 384), -6, device="cuda", dtype=torch.bfloat16)
    values = torch.arange(8, 2, -1, device="cuda", dtype=logits.dtype)
    logits.scatter_(1, selected, values.expand(rows, -1))
    bias = None
    if with_bias:
        bias = torch.zeros(384, device="cuda", dtype=torch.float32)
        bias[0] = 6
    ids = torch.empty((rows, 6), device="cuda", dtype=torch.int32)
    weights = torch.empty_like(ids, dtype=torch.float32)

    def launch():
        topk_gating(weights, ids, logits, bias, True, 1.5, score_func="sqrtsoftplus")

    launch()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as prof:
        launch()
        torch.cuda.synchronize()
    kernels = [
        event.name
        for event in prof.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
        and "topk_gating_kernel" in event.name
    ]
    assert len(kernels) == 1, kernels
    name = (
        "topk_gating_kernel_opt_vwave<"
        if with_bias and rows == 4096
        else "topk_gating_kernel_opt<"
    )
    assert name in kernels[0], kernels

    scores = torch.nn.functional.softplus(logits.float()).sqrt()
    choice = (scores + bias if with_bias else scores).topk(6, dim=1).indices
    assert torch.equal(ids.long(), choice)
    expected = scores.gather(1, choice)
    expected = 1.5 * expected / expected.sum(1, keepdim=True)
    torch.testing.assert_close(weights, expected, rtol=2e-5, atol=1e-6)


if __name__ == "__main__":
    import sys

    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
