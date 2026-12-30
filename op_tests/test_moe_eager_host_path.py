# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""fused_moe's eager host path must not change what runs.

fused_moe_ is registered with torch_compile_guard(direct_eager=True), so a
plain eager call runs its body (the kernel plugin route) without the torch.ops
dispatch. The sweep runs each case both ways, "eager" and "op" (the direct call
switched off with calling_eager_bodies_directly), checks them bit for bit
against each other and within a row tolerance against the torch reference, and
times them. The checks before it cover the path a fused_moe call takes, the
bind that decides it and what its body receives, the profiler event,
torch.compile, CUDA graph capture, the Opus sort workspace size, and that the
calls that need it (the moev2 sort, the gfx942 block-scale pipelines' aux sort,
the NVFP4 fallback) ask for it once per shape.
op_tests/test_eager_direct.py covers the direct-call rule itself.

The MoE kernels add the top-k contributions with atomics, so two calls are not
bitwise equal in general. With one nonzero top-k weight per token (the others
exactly zero, and x + 0 == x) they are, and that is what the comparisons use.
"""

import argparse
import contextlib
import enum
import inspect
import itertools
import time
from types import SimpleNamespace
from unittest import mock

import pandas as pd
import torch

import aiter
import aiter.fused_moe as fm
from aiter import ActivationType, QuantType, dtypes
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.jit.utils.torch_guard import (
    calling_eager_bodies_directly,
    is_direct_call_event,
)
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import benchmark, run_perftest

SUPPORTED_GFX = ["gfx942", "gfx950"]
E, D, INTER, TOPK = 64, 2048, 512, 8
DEV = "cuda"


def _quant_weight(w, qt):
    if qt == QuantType.No:
        return w, None
    fp8 = dtypes.fp8
    if qt == QuantType.per_Token:
        scale = w.abs().amax(dim=-1, keepdim=True).float() / torch.finfo(fp8).max
        return (w / scale.to(w.dtype)).to(fp8), scale
    scale = w.abs().amax().float() / torch.finfo(fp8).max  # per_Tensor
    return (w / scale.to(w.dtype)).to(fp8), scale.view(1).repeat(w.shape[0])


_WEIGHTS = {}


def _weights(qt):
    """`(w1, w2, w1_scale, w2_scale)` as the kernels take them (shuffled), and
    the dequantized, unshuffled pair the torch reference takes."""
    if qt not in _WEIGHTS:
        g = torch.Generator(device=DEV).manual_seed(1)
        w1 = torch.randn(E, 2 * INTER, D, device=DEV, generator=g) * 0.05
        w2 = torch.randn(E, D, INTER, device=DEV, generator=g) * 0.05
        kernel, scales, ref = [], [], []
        for w in (w1.to(dtypes.bf16), w2.to(dtypes.bf16)):
            q, scale = _quant_weight(w, qt)
            ref.append(q.float() if scale is None else q.float() * scale.view(E, -1, 1))
            q = shuffle_weight(q, layout=(16, 16))
            q.is_shuffled = True
            kernel.append(q)
            scales.append(scale)
        _WEIGHTS[qt] = (*kernel, *scales), tuple(ref)
    return _WEIGHTS[qt]


def _routes(M, ep, seed):
    """Inputs with one nonzero weight per token (on a local expert under EP)."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    n_global = 2 * E if ep else E
    x = torch.randn(M, D, device=DEV, generator=g).to(dtypes.bf16)
    logits = torch.randn(M, n_global, device=DEV, generator=g)
    weights, ids = torch.topk(logits.softmax(-1), TOPK, dim=-1)
    ids = ids.to(dtypes.i32)
    mask = None
    local = torch.ones_like(ids, dtype=torch.bool)
    if ep:
        mask = torch.zeros(n_global, dtype=dtypes.i32, device=DEV)
        mask[:E] = 1
        local = ids < E
    first = torch.argmax(local.int(), dim=1)
    rows = torch.arange(M, device=DEV)
    keep = torch.zeros_like(weights)
    keep[rows, first] = weights[rows, first] * local[rows, first]
    return x, keep, ids, mask


def _call(qt, x, w, ids, mask, ntok=None, **kw):
    w1, w2, s1, s2 = _weights(qt)[0]
    if ntok is not None:
        ntok = torch.tensor([ntok], dtype=dtypes.i32, device=DEV)
    return fm.fused_moe(
        x,
        w1,
        w2,
        w,
        ids,
        expert_mask=mask,
        activation=ActivationType.Silu,
        quant_type=qt,
        w1_scale=s1,
        w2_scale=s2,
        num_local_tokens=ntok,
        **kw,
    )


def run_torch(qt, x, w, ids, mask):
    w1, w2 = _weights(qt)[1]
    return fm.torch_moe(x, w1, w2, w, ids, expert_mask=mask)


def _row_err(out, ref):
    """Largest per-row relative L2 error. A row the routing leaves empty must
    come out exactly zero (0/0 counts as 0, anything else over 0 as inf)."""
    out, ref = out.to(dtypes.fp32), ref.to(dtypes.fp32)
    if not torch.isfinite(out).all() or not torch.isfinite(ref).all():
        return float("inf")
    rel = (out - ref).norm(dim=-1) / ref.norm(dim=-1)
    zero_rows = (out == 0).all(dim=-1) & (ref == 0).all(dim=-1)
    rel = torch.where(zero_rows, 0.0, rel)
    return rel.nan_to_num(nan=float("inf"), posinf=float("inf")).max().item()


def test_row_err():
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        ref = torch.tensor([[0.0, 0.0], [1.0, -1.0]], dtype=dtype, device="cpu")
        assert _row_err(ref.clone(), ref) == 0.0
        assert _row_err(ref * 0.5, ref) == 0.5
        zeros = torch.zeros_like(ref)
        assert _row_err(zeros, zeros) == 0.0
        bad = ref.clone()
        bad[0, 0] = 1.0
        assert _row_err(bad, ref) == float("inf")
        for value in (float("nan"), float("inf"), -float("inf")):
            bad = ref.clone()
            bad[1, 0] = value
            assert _row_err(bad, ref) == float("inf")
            assert _row_err(ref, bad) == float("inf")
            assert _row_err(bad, bad) == float("inf")
        bad = torch.full_like(ref, float("nan"))
        assert _row_err(bad, ref) == float("inf")
        assert _row_err(ref, bad) == float("inf")


def _fused_moe_events(fn):
    """The profiler's `aiter::fused_moe_` events while `fn()` runs, as
    `is_direct_call_event` flags: a dispatched op is a dispatcher event (False),
    a direct call an event under the op's name marked direct_eager (True)."""
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True
    ) as p:
        fn()
        torch.cuda.synchronize()
    return [
        is_direct_call_event(e) for e in p.events() if e.name == "aiter::fused_moe_"
    ]


def _host_us(fn, iters=50):
    """Host time to issue one call; the GPU is not waited on in between."""
    fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    elapsed = time.perf_counter() - start
    torch.cuda.synchronize()
    return elapsed / iters * 1e6


@benchmark()
def test_fused_moe_host_path(quant_type, tokens, ep, pad):
    """`pad`: None calls without num_local_tokens; otherwise num_local_tokens
    is `tokens - pad`, and the `pad` rows past it are padding nobody writes."""
    x, w, ids, mask = _routes(tokens, ep, seed=tokens)
    ntok = None if pad is None else tokens - pad
    rows = tokens if ntok is None else ntok

    def run():
        return _call(quant_type, x, w, ids, mask, ntok)

    with calling_eager_bodies_directly(False):
        ref = run().clone()
    eager = run().clone()
    torch.cuda.synchronize()
    assert torch.equal(eager[:rows], ref[:rows])

    expected = run_torch(quant_type, x, w, ids, mask)[:rows]
    # The kernels round the activations to the weights' dtype before each GEMM
    # (fp8 e4m3 keeps 3 mantissa bits, bf16 7); the reference keeps them in
    # fp32. Single elements near zero move too much for a per-element bound,
    # so rows are compared: a zeroed or misrouted row is off by about 1.
    tol = 0.01 if quant_type == QuantType.No else 0.1
    # Routes the kernels compute (local, in the rows before num_local_tokens),
    # and the weights of the experts they touch.
    routes = ids[:rows] if mask is None else ids[:rows][ids[:rows] < E]
    w1 = _weights(quant_type)[0][0]
    flops = 2 * routes.numel() * 3 * INTER * D
    nbytes = routes.unique().numel() * 3 * INTER * D * w1.element_size()
    nbytes += 2 * rows * D * x.element_size()
    # Names instead of the enum's int and pandas' NaN in the table.
    ret = {"quant_type": str(quant_type), "pad": str(pad), "gfx": get_gfx_runtime()}
    for name in ("op", "eager"):
        with calling_eager_bodies_directly(name != "op"):
            out, us = run_perftest(run)
            host_us = _host_us(run)
        err = _row_err(out[:rows], expected)
        assert err < tol, f"{name}: row relative error {err:.4f} >= {tol}"
        ret[f"{name} us"] = us
        ret[f"{name} host us"] = host_us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


def test_plain_calls_run_the_body_under_one_profiler_event():
    """A plain eager fused_moe call runs fused_moe_'s body without the dispatch,
    profiled as one event under the op's name marked direct_eager; with the
    direct call off, or with a scalar the schema converts, it is one dispatched
    op."""
    qt = QuantType.per_Token
    inputs = _routes(300, True, seed=64)
    _call(qt, *inputs)
    assert _fused_moe_events(lambda: _call(qt, *inputs)) == [True]
    with calling_eager_bodies_directly(False):
        assert _fused_moe_events(lambda: _call(qt, *inputs)) == [False]
    converted = _fused_moe_events(lambda: _call(qt, *inputs, doweight_stage1=0))
    assert converted == [False]
    # The direct call still asks the kernel plugin providers first.
    assert fm.fused_moe_._eager_body.__aiter_plugin_op__.name == "fused_moe"


class _Tile(enum.IntEnum):
    M32 = 32


# fused_moe arguments the op's schema converts or rejects before the body sees
# them, with the type the body gets (None: the op raises).
_CONVERTED = (
    ({"post_gemm2_rms_eps": 1}, float),  # an int for a float
    ({"swiglu_limit": 7}, float),
    ({"block_size_M": _Tile.M32}, int),  # an IntEnum
    ({"block_size_M": True}, int),  # a bool for an int
    ({"doweight_stage1": 0}, bool),  # an int for a bool
    ({"gate_mode": fm.GateMode.SEPARATED}, str),  # a str enum
    ({"post_gemm2_rms_eps": torch.tensor(1e-5)}, float),  # a one-element tensor
    ({"hidden_pad": 0.0}, None),  # a float for an int
    ({"post_gemm2_rms_eps": torch.ones(2)}, None),  # a tensor of two elements
)


def _bound(*args, **kwargs):
    """fused_moe_'s parameters bound to a call as the dispatcher records them:
    every parameter in signature order, defaults filled in."""
    bound = inspect.signature(fm.fused_moe_).bind(*args, **kwargs)
    bound.apply_defaults()
    return bound.arguments


def test_direct_call_only_with_the_schema_scalar_types():
    """fused_moe_'s schema covers every parameter with a type a call can match,
    so the bind generated for it exists, and it runs a call with exact types
    directly, recording every parameter as the dispatcher does. It checks each
    parameter: a value of no schema type in any one place dispatches, and so do
    the scalars the schema converts and None for a tensor that is not
    optional."""
    bind = fm.fused_moe_._eager_args.bind
    assert bind is not None  # none if a scalar had no type to run directly
    x = torch.zeros(2, device=DEV)
    exact = {
        "hidden_states": x,
        "w1": x,
        "w2": x,
        "topk_weight": x,
        "topk_ids": x,
        "doweight_stage1": False,
        "block_size_M": -1,
        "dtype": torch.bfloat16,
        "swiglu_limit": 7.0,
        "gate_mode": "separated",
        "quant_type_a": None,
        "post_gemm2_rms_eps": 1e-6,
    }
    call = bind(**exact)
    assert call
    assert list(map(id, call[2])) == list(map(id, _bound(**exact).values()))
    for name in inspect.signature(fm.fused_moe_).parameters:
        assert bind(**(exact | {name: object()})) is False, name
    for kwargs in [k for k, _ in _CONVERTED] + [{"w1": None}]:
        assert bind(**(exact | kwargs)) is False, kwargs


def test_the_fused_moe_call_takes_the_generated_bind():
    """The bind generated for fused_moe_ runs the call fused_moe() makes (every
    argument by keyword, enums as their values) directly: it records every
    parameter in signature order, the very objects that call passed, and hands
    the body those values."""
    calls = []

    def record(*args, **kwargs):
        calls.append((args, kwargs))
        return kwargs["hidden_states"]

    inputs = _routes(300, True, seed=64)
    with mock.patch.object(fm, "fused_moe_", record):
        _call(QuantType.per_Token, *inputs)
    ((args, kwargs),) = calls
    call = fm.fused_moe_._eager_args.bind(*args, **kwargs)
    assert call, "the call fused_moe() makes dispatches"
    body_args, body_kwargs, values = call
    bound = _bound(*args, **kwargs)
    assert list(map(id, values)) == list(map(id, bound.values()))
    assert list(map(id, body_args)) == list(map(id, values[: len(body_args)]))
    names = list(bound)
    for name, value in body_kwargs.items():
        assert value is values[names.index(name)], name


def test_fused_moe_body_gets_the_schema_types():
    """What reaches fused_moe_'s body (its kernel plugin route, then
    _fused_moe_impl) is what the op's schema passes it."""
    seen = []

    def impl(**kwargs):
        seen.append(kwargs)
        return torch.empty_like(kwargs["hidden_states"])

    x, w, ids, _ = _routes(16, False, seed=71)
    w1, w2 = _weights(QuantType.No)[0][:2]
    with mock.patch.object(fm, "_fused_moe_impl", impl):
        for kwargs, arrives_as in _CONVERTED:
            seen.clear()
            if arrives_as is None:
                try:
                    fm.fused_moe(x, w1, w2, w, ids, **kwargs)
                except RuntimeError:
                    pass
                else:
                    raise AssertionError(f"the op accepted {kwargs}")
                assert not seen, kwargs
                continue
            fm.fused_moe(x, w1, w2, w, ids, **kwargs)
            ((name, _),) = kwargs.items()
            assert type(seen[0][name]) is arrives_as, (kwargs, seen[0][name])


def test_torch_compile_keeps_the_custom_op():
    qt = QuantType.per_Token
    x, w, ids, mask = _routes(300, True, seed=5)
    ref = _call(qt, x, w, ids, mask).clone()
    targets = []

    def recording_backend(gm, example_inputs):
        targets.extend(str(n.target) for n in gm.graph.nodes if n.op == "call_function")
        return gm.forward

    compiled = torch.compile(
        lambda x, w, ids, mask: _call(qt, x, w, ids, mask), backend=recording_backend
    )
    try:
        out = compiled(x, w, ids, mask)
    finally:
        torch._dynamo.reset()
    torch.cuda.synchronize()
    assert any("fused_moe_" in t for t in targets), targets
    assert torch.equal(out, ref)


def test_cuda_graph_capture_and_replay():
    qt = QuantType.per_Token
    x, w, ids, mask = _routes(300, True, seed=11)
    xs, ws, idss = x.clone(), w.clone(), ids.clone()
    ref = _call(qt, x, w, ids, mask).clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _call(qt, xs, ws, idss, mask)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _call(qt, xs, ws, idss, mask)
    # Eager calls between replays must not overwrite the graph's buffers.
    xo, wo, ido, _ = _routes(300, True, seed=12)
    for _ in range(3):
        graph.replay()
        _call(qt, xo, wo, ido, mask)
        _call(qt, xo[:100], wo[:100], ido[:100], mask)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, ref)


@contextlib.contextmanager
def _workspace_queries():
    """The calls of moe_sorting_opus_get_workspace_size under every name a
    caller can reach it by (the package, its module, the NVFP4 module's import),
    with nothing kept from earlier cases."""
    from aiter.ops import moe_nvfp4, moe_sorting_opus

    name = "moe_sorting_opus_get_workspace_size"
    real = getattr(moe_sorting_opus, name)
    calls = []

    def query(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    moe_sorting_opus._kept_workspace_bytes.cache_clear()
    try:
        with contextlib.ExitStack() as stack:
            for owner in (aiter, moe_sorting_opus, moe_nvfp4):
                stack.enter_context(mock.patch.object(owner, name, query))
            yield calls
    finally:
        moe_sorting_opus._kept_workspace_bytes.cache_clear()


def test_moe_sort_asks_the_workspace_size_once():
    """The moev2 Opus sort takes its workspace size from the memo: two identical
    sorts ask the query once."""
    from aiter.moev2.segments import sort as moev2_sort

    _, w, ids, _ = _routes(300, False, seed=81)
    with _workspace_queries() as calls:
        for _ in range(2):
            moev2_sort._moe_sorting_impl(
                ids, w, E, D, dtypes.bf16, 32, None, None, 0, use_opus=True
            )
    assert len(calls) == 1, calls


def test_gfx942_block_scale_sort_asks_the_workspace_size_once():
    """So does the call the gfx942 FlyDSL block-scale pipelines make:
    moe_sorting with the Opus aux output, here at a 32-row block."""
    _, w, ids, _ = _routes(300, False, seed=82)
    with _workspace_queries() as calls:
        for _ in range(2):
            fm.moe_sorting(
                ids,
                w,
                E,
                D,
                dtypes.bf16,
                32,
                None,
                None,
                0,
                accumulate=False,
                output_aux=fm.AUX_SORT_OPUS,
            )
    assert len(calls) == 1, calls


def test_nvfp4_fallback_sort_asks_the_workspace_size_once():
    """So does the NVFP4 MoE's fallback sort. Its kernel choice and GEMMs are
    stubbed, so the case runs on any arch; the sort itself runs."""
    from aiter.ops import moe_nvfp4

    x, w, ids, _ = _routes(300, False, seed=83)
    weights = SimpleNamespace(
        E=E, H=D, I=INTER, w13=x, s13=None, g13=None, w2=None, s2=None, g2=None
    )
    kernels = ({"m_tiles": 2}, {"reduce": False})
    with (
        mock.patch.object(moe_nvfp4, "_pick", lambda *_a, **_k: kernels),
        mock.patch.object(moe_nvfp4, "_gemm", lambda *_a, **_k: None),
        _workspace_queries() as calls,
    ):
        for _ in range(2):
            moe_nvfp4.moe_nvfp4(weights, x, ids, w, fallback=True)
    assert len(calls) == 1, calls


def test_one_token_fp8_block_scale_path():
    """gfx942: one token of the DeepSeek-V3/R1 TP8 shape runs the two prebuilt
    kernels, bit-stable, close to the default path and not biased toward zero;
    ids outside [0, E) and repeated experts add nothing. Two tokens do not."""
    if get_gfx_runtime() != "gfx942" or get_cu_num() != 304:
        return
    experts, dim, inter, topk = 12, 7168, 256, 9
    gen = torch.Generator(device=DEV).manual_seed(3)

    def weight(rows, cols):
        q = torch.randn(experts, rows, cols, device=DEV, generator=gen) * 16
        q = shuffle_weight(q.to(dtypes.fp8), layout=(16, 16)).contiguous()
        q.is_shuffled = True
        shape = (experts, rows // 128, cols // 128)
        return q, torch.rand(shape, device=DEV, generator=gen) * 1e-3 + 1e-3

    (w1, s1), (w2, s2) = weight(2 * inter, dim), weight(dim, inter)
    x = torch.randn(2, dim, device=DEV, generator=gen).to(dtypes.bf16)
    ids = torch.arange(topk, dtype=dtypes.i32, device=DEV).view(1, topk)
    w = torch.rand(1, topk, device=DEV, generator=gen) + 0.1
    name = "_fused_moe_fp8_blockscale_m1_direct"

    def run(taken, ids, w, enabled=True, **kwargs):
        with (
            mock.patch.object(fm, "_FP8_BS_M1_DIRECT_ENABLED", enabled),
            mock.patch.object(fm, name, side_effect=getattr(fm, name)) as direct,
        ):
            out = fm.fused_moe(
                x[: ids.shape[0]],
                w1,
                w2,
                w,
                ids,
                activation=ActivationType.Silu,
                quant_type=QuantType.per_1x128,
                w1_scale=s1,
                w2_scale=s2,
                **kwargs,
            )
        assert direct.call_count == taken, (direct.call_count, taken)
        return out

    out, ref = run(1, ids, w), run(0, ids, w, enabled=False)
    assert torch.equal(run(1, ids, w), out)
    err = _row_err(out, ref)
    assert err < 0.05, f"row relative error {err:.4f}"
    diff, sign = out.double() - ref.double(), ref.double().sign()
    bias = ((diff * sign).sum() / ref.double().abs().sum()).item()
    assert abs(bias) < 2e-3, f"rounding bias {bias:.2e}"
    run(0, ids.repeat(2, 1), w.repeat(2, 1))
    assert torch.equal(run(1, ids, w, moe_sorting_dispatch_policy=2), out)
    run(0, ids, w, moe_sorting_dispatch_policy=1)
    run(0, ids, w, quant_dtype_a=dtypes.fp8)
    run(0, ids, w, block_size_M=32)

    w[0, 5] = w[0, 4]
    odd, kept = ids.clone(), w.clone()
    odd[0, 1], odd[0, 3], odd[0, 5] = -1, experts + 5, odd[0, 4]
    kept[0, [1, 3, 5]] = 0
    assert torch.equal(run(1, odd, w), run(1, ids, kept)), "a dead route added"


def test_workspace_size_is_the_ops():
    dev = torch.cuda.current_device()
    for policy, tokens, (experts, topk) in itertools.product(
        (0, 1, 2), (1, 7, 64, 2112, 16384), ((64, 8), (257, 9), (514, 12))
    ):
        expected = aiter.moe_sorting_opus_get_workspace_size(
            tokens, experts, topk, policy, dev
        )
        for _ in range(2):  # asked, then kept
            size = aiter.moe_sorting_opus_workspace_bytes(
                tokens, experts, topk, policy, dev
            )
            assert size == expected


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "fused_moe eager host path: unsupported on %s; skipping",
            get_gfx_runtime(),
        )
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter, description=__doc__
    )
    parser.add_argument(
        "-q",
        "--quant",
        type=dtypes.str2Dtype,
        nargs="*",
        default=[QuantType.per_Token, QuantType.per_Tensor, QuantType.No],
        help="QuantType of the weights. e.g.: -q per_Token No",
    )
    parser.add_argument(
        "-t",
        "--tokens",
        type=int,
        nargs="*",
        default=[7, 300],
        help="Tokens per call.",
    )
    parser.add_argument(
        "-e",
        "--ep",
        type=dtypes.str2bool,
        nargs="*",
        default=[False, True],
        help="Expert parallel: half of the global experts are local.",
    )
    parser.add_argument(
        "-p",
        "--pad",
        type=lambda s: None if s.lower() == "none" else int(s),
        nargs="*",
        default=[None, 0, 3],
        help="Rows past num_local_tokens (none: no num_local_tokens).",
    )
    args = parser.parse_args()

    checks = [
        test_row_err,
        test_plain_calls_run_the_body_under_one_profiler_event,
        test_direct_call_only_with_the_schema_scalar_types,
        test_the_fused_moe_call_takes_the_generated_bind,
        test_fused_moe_body_gets_the_schema_types,
        test_torch_compile_keeps_the_custom_op,
        test_cuda_graph_capture_and_replay,
        test_one_token_fp8_block_scale_path,
        test_workspace_size_is_the_ops,
        test_moe_sort_asks_the_workspace_size_once,
        test_gfx942_block_scale_sort_asks_the_workspace_size_once,
        test_nvfp4_fallback_sort_asks_the_workspace_size_once,
    ]
    for check in checks:
        check()
        aiter.logger.info("fused_moe eager host path: %s passed", check.__name__)

    df = []
    for case in itertools.product(args.quant, args.tokens, args.ep, args.pad):
        quant_type, _, _, pad = case
        if quant_type == QuantType.per_Tensor and pad is not None:
            # per_tensor_quant_hip takes no num_rows (num_local_tokens).
            continue
        df.append(test_fused_moe_host_path(*case))
    df = pd.DataFrame(df)
    aiter.logger.info(
        "fused_moe eager host path summary (markdown):\n%s",
        df.to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
