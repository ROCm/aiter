# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""develop=True ops launch on the current stream of their tensors' device.

The tensors are on cuda:1 with a side stream current there, while cuda:0 is
current, on its default stream or on a side stream. The op must run on cuda:1's
side stream: cuda:0's side stream fails on cuda:1 with "invalid resource
handle", and the null stream is not ordered after the pending copy, so the op
reads zeros without an error. The bridge picks the stream for every develop op;
silu_and_mul stands for those whose C++ entry guards to its input's device.
"""

import sys

import torch
import torch.nn.functional as F

import aiter


def check(call_kwargs: bool, side0_default: bool) -> bool:
    if side0_default:
        side0 = torch.cuda.default_stream(0)
    else:
        side0 = torch.cuda.Stream(device=0)
    side1 = torch.cuda.Stream(device=1)
    torch.cuda.set_stream(side1)
    torch.cuda.set_device(0)
    torch.cuda.set_stream(side0)
    assert torch.cuda.current_device() == 0
    assert torch.cuda.current_stream(0) == side0
    assert torch.cuda.current_stream(1) == side1

    src = torch.randn(64, 2 * 4096, dtype=torch.bfloat16, device="cuda:1")
    x = torch.zeros_like(src)
    out = torch.empty(64, 4096, dtype=torch.bfloat16, device="cuda:1")
    torch.cuda.synchronize(1)
    with torch.cuda.stream(side1):
        # Only a launch on side1 is ordered after this copy.
        torch.cuda._sleep(50_000_000)
        x.copy_(src)
    if call_kwargs:
        aiter.silu_and_mul(out=out, input=x)
    else:
        aiter.silu_and_mul(out, x)
    side1.synchronize()

    d = src.shape[-1] // 2
    ref = F.silu(src[:, :d].float()) * src[:, d:].float()
    ok = torch.allclose(out.float(), ref, atol=2e-2, rtol=2e-2)
    err = (out.float() - ref).abs().max().item()
    print(
        f"silu_and_mul kwargs={call_kwargs} cuda:0 default stream={side0_default}:",
        f"max abs err {err:.4f}",
        "ok" if ok else "FAIL",
    )
    return ok


def main() -> int:
    if torch.cuda.device_count() < 2:
        print("skipped: needs 2 GPUs")
        return 0
    # Load the module first, so no check relies on the first call's delay.
    x = torch.randn(64, 2 * 4096, dtype=torch.bfloat16, device="cuda:1")
    out = torch.empty(64, 4096, dtype=torch.bfloat16, device="cuda:1")
    aiter.silu_and_mul(out, x)
    torch.cuda.synchronize(1)
    # Default-stream cases first: the side-stream ones raise on a wrong stream.
    results = [
        check(call_kwargs, side0_default)
        for side0_default in (True, False)
        for call_kwargs in (False, True)
    ]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
