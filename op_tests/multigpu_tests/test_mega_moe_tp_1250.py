# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Manual gfx1250 MegaMoE shard and TP4 checks. Pass --tokens or --all-shapes.

python op_tests/multigpu_tests/test_mega_moe_tp_1250.py --tokens 8 64 256
torchrun --standalone --nproc-per-node=4 op_tests/multigpu_tests/test_mega_moe_tp_1250.py --all-shapes --mirror
"""

import argparse
import os

import torch
import torch.distributed as dist

HIDDEN, INTER, EXPERTS, TOPK = 6144, 768, 128, 4
TOKENS = (8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 256)


def _weights(experts, gen):
    opts = {"generator": gen, "device": gen.device}

    def stage(n, k):
        if experts == 1:
            w = torch.randn((1, n, k), **opts)
            w = (3 * w).to(torch.float8_e4m3fn)
        else:
            w = torch.randint(256, (experts, n, k // 2), dtype=torch.uint8, **opts)
        # Raw E8M0 bytes: block scales from 2^-7 to 2^-5.
        s = torch.randint(120, 123, (experts, n, k // 32), dtype=torch.uint8, **opts)
        return w, s

    return (*stage(2 * INTER, HIDDEN), *stage(HIDDEN, INTER))


def _pack(raw):
    from aiter.ops.shuffle import moe_shuffle_weight_scale

    w1, s1, w2, s2 = raw
    first = moe_shuffle_weight_scale(
        w1, s1, w1.size(0), is_guinterleave=True, gate_up=True, allow_relayout=False
    )
    second = moe_shuffle_weight_scale(w2, s2, w2.size(0), allow_relayout=False)
    return tuple(t.view(torch.uint8) for t in (*first, *second))


def _round_mx(x, fp8):
    """Round-trip activations with a power-of-two scale per 32 values."""
    blocks = x.float().reshape(-1, 32)
    amax = blocks.abs().amax(1, keepdim=True).clamp_min(1e-20)
    scale = (amax / (448 if fp8 else 6)).log2().ceil().exp2()
    if fp8:
        q = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    else:
        # The FP4 converter takes BF16 inputs. E2M1 spacing doubles at 2 and 4.
        q = blocks.bfloat16().float() / scale
        step = torch.where(q.abs() < 2, 0.5, torch.where(q.abs() < 4, 1.0, 2.0))
        q = ((q / step).round() * step).clamp(-6, 6)
    return (q * scale).view_as(x)


def _expert(x, raw, expert):
    from aiter.utility.fp4_utils import mxfp4_to_f32

    from aiter.ops.flydsl.moe_common import apply_gate_up

    w1, s1, w2, s2 = raw
    fp8 = w1.dtype == torch.float8_e4m3fn

    def linear(a, w, s):
        values = w[expert].float() if fp8 else mxfp4_to_f32(w[expert])
        scale = (s[expert].float() - 127).exp2()
        weight = (values.view(-1, 32) * scale.reshape(-1, 1)).view_as(values)
        return _round_mx(a, fp8) @ weight.T

    gate, up = linear(x, w1, s1).chunk(2, dim=1)
    hidden = apply_gate_up(gate, up, "swiglu", swiglu_limit=7.0)
    return linear(hidden, w2, s2).bfloat16()


def _reference(x, weights, ids, routed, shared):
    # Decode only one active expert at a time, in logical (unshuffled) order.
    slots = x.new_zeros((len(x), TOPK, HIDDEN))
    for expert in ids.unique().tolist():
        if not 0 <= expert < EXPERTS:
            continue
        rows, cols = torch.where(ids == expert)
        slots[rows, cols] = _expert(x[rows], routed, expert)
    routed_sum = (slots.float() * weights.unsqueeze(-1)).sum(1).bfloat16()
    ref = (2 * routed_sum + _expert(x, shared, 0)).float()
    dist.all_reduce(ref)
    return ref


def _run(layer, routed, shared, tokens, route):
    from aiter.test_common import checkAllclose, run_perftest

    gen = torch.Generator(device="cuda").manual_seed(tokens)
    x = (torch.randn((tokens, HIDDEN), generator=gen, device="cuda") * 0.5).bfloat16()
    scores = torch.randn((tokens, EXPERTS), generator=gen, device="cuda")
    if route == "skewed":
        scores[:, :-TOPK] = -torch.inf
    scores, ids = scores.topk(TOPK, dim=1)
    weights, ids = scores.softmax(1), ids.int()
    if route == "masked":
        ids[::2, 1] = ids[::2, 0]
        ids[1::2, 3] = -1
        ids[0] = EXPERTS
    for tensor in (x, weights, ids):
        dist.broadcast(tensor, src=0)
    ref = _reference(x, weights, ids, routed, shared)
    y, us = run_perftest(
        layer.forward_ar,
        x,
        weights,
        ids,
        num_rotate_args=1,
        num_warmup=5,
        num_iters=20,
        use_cuda_event=True,
    )
    assert y.shape == x.shape and y.dtype == torch.bfloat16
    atol = 0.1 * ref.square().mean().sqrt().item()
    miss = checkAllclose(ref, y.float(), rtol=0.1, atol=atol, printLog=False)
    rel_l2 = (y.float() - ref).norm() / ref.norm()
    errors = abs(layer.poll_errors())
    stats = torch.tensor([miss, rel_l2.item(), errors, us], device=x.device)
    dist.all_reduce(stats.nan_to_num_(nan=torch.inf), op=dist.ReduceOp.MAX)
    miss, rel_l2, errors, us = stats.tolist()
    msg = (
        f"TP{dist.get_world_size()} T={tokens} {route}: {miss=:.2%} "
        f"{rel_l2=:.4f} {errors=:g} eager={us:.2f} us"
    )
    assert errors == 0 and miss <= 0.01 and rel_l2 < 0.04, msg
    if dist.get_rank() == 0:
        print(msg, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sizes = parser.add_mutually_exclusive_group()
    sizes.add_argument("--tokens", type=int, nargs="+", choices=TOKENS)
    sizes.add_argument("--all-shapes", action="store_true")
    parser.add_argument(
        "--mirror", action="store_true", help="Opt into IOD weight replicas"
    )
    args = parser.parse_args()
    steps = TOKENS if args.all_shapes else args.tokens
    if not steps or not torch.cuda.is_available():
        print("Skipping: requires an explicit token selection and gfx1250")
        return
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world not in (1, 4):
        parser.error("Use one GPU or torchrun with four GPUs")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if get_gfx_runtime() != "gfx1250":
        print("Skipping: requires gfx1250")
        return
    from aiter.ops.flydsl.mega_moe_tp_1250 import MegaMoeTP1250

    init = {"store": dist.HashStore(), "rank": 0, "world_size": 1} if world == 1 else {}
    dist.init_process_group("nccl", device_id=device, **init)
    try:
        gen = torch.Generator(device=device).manual_seed(1000 + dist.get_rank())
        routed, shared = _weights(EXPERTS, gen), _weights(1, gen)
        layer = MegaMoeTP1250(_pack(routed), _pack(shared), mirror=args.mirror)
        for tokens in steps:
            for route in ("random", "skewed", "masked"):
                _run(layer, routed, shared, tokens, route)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
