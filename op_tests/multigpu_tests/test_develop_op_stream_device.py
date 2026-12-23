# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""develop=True ops launch on the current stream of their tensors' device.

The tensors are on cuda:1 with a side stream current there, while cuda:0 is
current, on its default stream or on a side stream. The op must run on cuda:1's
side stream: cuda:0's side stream fails on cuda:1 with "invalid resource
handle", and the null stream is not ordered after the pending copy, so the op
reads zeros without an error. The bridge picks the stream for every develop op;
silu_and_mul stands for those whose C++ entry guards to its input's device, and
dynamic_per_token_scaled_quant (direct_eager) for compile_ops' cached path.
"""

import sys

import torch

import aiter


def silu_and_mul(x: torch.Tensor, call_kwargs: bool) -> tuple:
    out = torch.empty(64, 4096, dtype=torch.bfloat16, device=x.device)
    if call_kwargs:
        aiter.silu_and_mul(out=out, input=x)
    else:
        aiter.silu_and_mul(out, x)
    return (out,)


def per_token_quant(x: torch.Tensor, call_kwargs: bool) -> tuple:
    out = torch.empty_like(x, dtype=torch.int8)
    scales = torch.empty(x.shape[0], 1, dtype=torch.float32, device=x.device)
    if call_kwargs:
        aiter.dynamic_per_token_scaled_quant(out=out, input=x, scales=scales)
    else:
        aiter.dynamic_per_token_scaled_quant(out, x, scales)
    return out, scales


def check(op, call_kwargs: bool, side0_default: bool) -> bool:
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
    # The same op on settled data is the reference.
    torch.cuda.synchronize(1)
    ref = op(src, call_kwargs)
    torch.cuda.synchronize(1)
    with torch.cuda.stream(side1):
        # Only a launch on side1 is ordered after this copy.
        torch.cuda._sleep(50_000_000)
        x.copy_(src)
    out = op(x, call_kwargs)
    side1.synchronize()

    ok = all(torch.equal(a, b) for a, b in zip(out, ref))
    print(
        f"{op.__name__} kwargs={call_kwargs} cuda:0 default stream={side0_default}:",
        "ok" if ok else "FAIL",
    )
    return ok


def main() -> int:
    if torch.cuda.device_count() < 2:
        print("skipped: needs 2 GPUs")
        return 0
    # Load the modules first, so no check relies on the first call's delay.
    x = torch.randn(64, 2 * 4096, dtype=torch.bfloat16, device="cuda:1")
    ops = (silu_and_mul, per_token_quant)
    for op in ops:
        op(x, False)
    torch.cuda.synchronize(1)
    # Default-stream cases first: the side-stream ones raise on a wrong stream.
    results = [
        check(op, call_kwargs, side0_default)
        for side0_default in (True, False)
        for op in ops
        for call_kwargs in (False, True)
    ]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
