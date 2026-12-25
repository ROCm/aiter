# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Manual single-kernel layer checks. Reference collectives are outside the launch.

python op_tests/multigpu_tests/test_mega_moe_tp_1250.py --tokens 8 64 256
torchrun --standalone --nproc-per-node=4 op_tests/multigpu_tests/test_mega_moe_tp_1250.py --all-shapes --profile --bench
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
    return ref.bfloat16()


def _profile(fn):
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        fn()
        torch.cuda.synchronize()
    names = [
        e.name
        for e in trace.events()
        if e.device_type == torch.autograd.DeviceType.CUDA
    ]
    traces = [None] * dist.get_world_size()
    dist.all_gather_object(traces, names)
    assert all(
        len(events) == 1 and "mega_moe_tp" in events[0] for events in traces
    ), traces


def _time_graph(fn, layer):
    # No reference, diagnostics, setup, or framework collectives inside capture.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(20):
            fn()
    graph.replay()
    layer.check_errors()
    times = []
    for _ in range(5):
        dist.barrier()
        torch.cuda.synchronize()
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / 20)
    layer.check_errors()
    samples = torch.tensor(times, device=layer.device)
    dist.all_reduce(samples, op=dist.ReduceOp.MAX)
    return samples.median().item()


def _error(actual, ref):
    actual, ref = actual.float(), ref.float()
    return (actual - ref).square().sum() / (
        actual.square().sum() + ref.square().sum()
    ).clamp_min(1e-30)


def _inputs(tokens, route, precomputed):
    gen = torch.Generator(device="cuda").manual_seed(31 * tokens)
    opts = {"generator": gen, "device": gen.device}
    # Binary fractions keep even the worst-case projection exactly summable
    # in FP32. This separates router mistakes from BLAS accumulation order.
    x = (torch.randint(-56, 57, (tokens, HIDDEN), **opts) / 64).bfloat16()
    if precomputed:
        scores = torch.randn((tokens, EXPERTS), **opts)
        if route == "skewed":
            scores[:, :-TOPK] = -torch.inf
        scores, ids = scores.topk(TOPK, dim=1)
        if route == "masked":
            ids[::2, 1] = ids[::2, 0]
            ids[1::2, 3] = -1
            ids[0] = EXPERTS
        if route == "empty":
            ids.fill_(-1)
        return x, scores.softmax(1), ids.int()
    gate = (torch.randint(-4, 5, (EXPERTS, HIDDEN), **opts) / 128).bfloat16()
    bias = torch.randn(EXPERTS, **opts) * 0.005
    if route == "skewed":
        bias[-TOPK:] += 2
    if route == "ties":
        gate.zero_()
        bias.zero_()
    residual = torch.randn(x.shape, **opts).bfloat16()
    norm = (torch.randn(HIDDEN, **opts) * 0.05).bfloat16()
    return x, gate, bias, residual, norm


def _check_layer(layer, inputs, result, route, routed, shared):
    x, gate, bias, residual, norm = inputs
    weights, ids = layer.routes(len(x))
    raw = (x.float() @ gate.float().T).bfloat16().float().sigmoid()
    biased = raw + bias
    selected = ids.long().clamp(0, EXPERTS - 1)
    keys = biased.gather(1, selected)
    best = biased.topk(TOPK, dim=1).values
    # Different tied winners are legal unless testing the explicit lane tie rule.
    bad_ids = (selected != ids).any() | (selected.sort(1).values.diff(dim=1) == 0).any()
    if route == "ties":
        bad_ids |= (selected != torch.arange(0, EXPERTS, 32, device=x.device)).any()
    values = raw.gather(1, selected)
    expected = values / values.sum(1, keepdim=True).clamp_min(1e-20)
    gate_err = torch.stack(
        [bad_ids.float(), (keys - best).abs().max(), (expected - weights).abs().max()]
    ).max()
    ref = _reference(x, expected, selected, routed, shared).float() + residual.float()
    normalized = (
        ref
        * torch.rsqrt(ref.square().mean(1, keepdim=True) + 1e-6)
        * (1 + norm.float())
    ).bfloat16()
    q, carry, scale = result
    assert q.shape == carry.shape == x.shape and scale.shape == (len(x), HIDDEN // 32)
    assert q.dtype == torch.float8_e4m3fn and carry.dtype == torch.bfloat16
    assert scale.dtype == getattr(torch, "float8_e8m0fnu", torch.uint8)
    factor = (
        (scale.float() - 127).exp2() if scale.dtype == torch.uint8 else scale.float()
    )
    decoded = (q.float().view(len(x), -1, 32) * factor.unsqueeze(-1)).view_as(x)
    return gate_err, _error(carry, ref.bfloat16()), _error(decoded, normalized)


def _capture(run, inputs, result):
    """Retain input storage and compare replay to a validated, non-aliased snapshot."""
    tensors = result if isinstance(result, tuple) else (result,)
    snapshot = [t.view(torch.uint8).clone() for t in tensors]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    return graph, inputs, tensors, snapshot


def _mixed_replay(layer, captures):
    # The bank is selected on device, not frozen by the host that captured
    # the graph. Alternate short and long rows, testing both epoch parities.
    bad = torch.zeros((), dtype=torch.int32, device=layer.device)
    order = []
    for i in range((len(captures) + 1) // 2):
        order.extend((i, len(captures) - 1 - i))
    for i in order + order[::-1]:
        graph, _, tensors, expected = captures[i]
        graph.replay()
        for actual, ref in zip(tensors, expected, strict=True):
            bad |= (actual.view(torch.uint8) != ref).any().int()
    layer.check_errors()
    dist.all_reduce(bad, op=dist.ReduceOp.MAX)
    assert bad.item() == 0, "a mixed-size replay changed the output bytes"


def _run(layer, routed, shared, tokens, route, args):
    inputs = _inputs(tokens, route, args.precomputed)
    for tensor in inputs:
        dist.broadcast(tensor, src=0)
    entry = layer.forward_ar if args.precomputed else layer.forward

    def run():
        return entry(*inputs)

    result = run()
    layer.check_errors()
    if args.precomputed:
        assert result.shape == inputs[0].shape and result.dtype == torch.bfloat16
        ref = _reference(*inputs, routed, shared)
        zero = ref.new_zeros((), dtype=torch.float32)
        errors = (zero, _error(result, ref), zero)
    else:
        errors = _check_layer(layer, inputs, result, route, routed, shared)
    stats = torch.stack(errors).nan_to_num_(nan=torch.inf)
    dist.all_reduce(stats, op=dist.ReduceOp.MAX)
    gate_err, activation_err, mx_err = stats.tolist()
    msg = f"TP{dist.get_world_size()} T={tokens} {route}: {gate_err=:.3g} {activation_err=:.3g} {mx_err=:.3g}"
    assert gate_err < 2e-6 and max(activation_err, mx_err) < 1e-3, msg
    capture = None
    if route == "random":
        capture = _capture(run, inputs, result)
        if args.profile:
            _profile(run)
            layer.check_errors()
            msg += " one launch/rank"
        if args.bench:
            msg += f" graph={_time_graph(run, layer):.3f} us"
    if dist.get_rank() == 0:
        print(msg, flush=True)
    return capture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sizes = parser.add_mutually_exclusive_group()
    sizes.add_argument("--tokens", type=int, nargs="+", choices=TOKENS)
    sizes.add_argument("--all-shapes", action="store_true")
    parser.add_argument(
        "--mirror", action="store_true", help="Opt into IOD weight replicas"
    )
    parser.add_argument(
        "--precomputed",
        action="store_true",
        help="Test the supplied top-4 BF16 endpoint",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Require exactly one GPU kernel per forward on every rank",
    )
    parser.add_argument(
        "--bench", action="store_true", help="Time graphs after checking correctness"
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
        try:
            layer.prepare(steps, precomputed=args.precomputed)
            cases = (
                ("random", "skewed", "masked", "empty")
                if args.precomputed
                else ("random", "skewed", "ties")
            )
            captures = []
            for tokens in steps:
                for route in cases:
                    capture = _run(layer, routed, shared, tokens, route, args)
                    if capture is not None:
                        captures.append(capture)
            _mixed_replay(layer, captures)
            captures.clear()
            capture = None
        finally:
            layer.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
