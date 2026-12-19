# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""EP8 differential of the `mega_moe_v2` path against `MegaMoEV2`.

    python tests/moe_dispatch/mega_moe_v2_differential.py   # runs torchrun on 8 GPUs
    _MOEV2_MV2_CASES="fixed M=7|routed M=600 large" python tests/moe_dispatch/...  # some

The EP8 geometries of op_tests/multigpu_tests/test_mega_moe_v2.py (its fixtures).
Instances: DeepSeek-V4-Pro staged ones, fixed-slot (capacity 128), compact (1024) and
compact with a fused shared expert (49 local experts); a routed V4-Pro one (1024: the
small-input routes 256 and 512 and the large-input route); a routed V4.1-Flash one
(1024) for `shared_in`, with the op test's FP8 shared expert. Hook cases run each
forward with AITER_MOEV2=off twice and AITER_MOEV2=mega_moe_v2 once on every rank: v2
must run the call, make the same launches (the staged kernels, the quant, the combine,
the small- and large-input runtimes' calls and `shared_in`'s dense launch, with every
argument: tensors by address, shape, dtype and strides; and the current stream) and
return the same output (bitwise, or within the noise between the two legacy runs,
reported). Errors must match. Engine cases run `MegaMoEV2Template` through `MoeEngine`
for two layers against one routed instance driven as its callers drive it
(`bind_weights`, then `forward` with `max_tokens` = the bucket's padded count, the shared
route for a fused shared expert): the same route and the same outputs. Memory cases
check that `engine.memory()` is what `engine.prepare()` allocates, to the byte. EP + DP
cases run one engine through vLLM's DP steps (padded decode, uneven prefill, idle
ranks' dummy batches), captured forwards, a plan disagreement and the output's
lifetime.
"""

import contextlib
import dataclasses
import functools
import os
import pathlib
import re
import subprocess
import sys

_HERE = pathlib.Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
WORLD = 8
SEED = 123

# name: (instance, tokens (one count, or one per rank), variant, options). Variants:
# "forward", "prequant" (`forward_prequant` of the instance's own quant), "graph"
# (captured, poisoned, replayed), "engine" (tokens: the steps' counts), "memory" (an
# engine's memory() against what its prepare allocated; options: the template's
# arguments, "capacity" its max_tokens_per_rank), "disagree" (rank 1's template differs:
# every rank's prepare() raises PlanDisagreement before any instance is built),
# "lifetime" (a result written to out= survives the next forward; one without out= is
# the view the next forward overwrites). Engine options: "graph" (each forward captured
# and replayed, legacy's too), "staged" (a routed=False engine, against the staged
# instance). Hook and engine options: "max"
# (max_tokens: a count, or "agreed" for the largest rank's), "mask" (the last `mask` rows
# of each rank routed to -1, mask_invalid_slots=True), "full" (slice_output=False),
# "stream" (a side stream), "shared_in" (the V4.1-Flash shared expert), "env"
# (AITER_MEGA_SHARED_IN), "error" ("tokens": above the capacity; "dtype": fp32 tokens).
UNEVEN = (0, 1, 5, 128, 17, 64, 3, 100)
UNEVEN_COMPACT = (0, 1, 300, 1024, 17, 640, 3, 999)
UNEVEN_SMALL = (512, 190, 0, 256, 33, 5, 0, 459)
# vLLM's EP + DP steps on one engine: padded decode, uneven prefill, idle ranks' dummy
# batches (0 or 1 token) beside a busy rank or alone, and a rank at the capacity. On the
# routed engine every step above 512 rows takes the large-input route, so the routed
# steps also stay at or below it ("engine DP steps").
DP_STEPS = (
    64,
    (1000, 300, 0, 300, 280, 0, 310, 1),
    (100, 1, 0, 1, 0, 1, 0, 1),
    (1, 0, 0, 0, 1, 0, 0, 0),
    (0, 0, 0, 0, 0, 0, 0, 1024),
    128,
)
DP_STEPS_SMALL = (
    64,
    (500, 300, 0, 300, 280, 0, 310, 1),
    (100, 1, 0, 1, 0, 1, 0, 1),
    (1, 0, 0, 0, 1, 0, 0, 0),
    (0, 0, 0, 0, 0, 0, 0, 512),
    128,
)
CASES = {
    "fixed M=1": ("fixed", 1, "forward", {}),
    "fixed M=7": ("fixed", 7, "forward", {}),
    "fixed M=128": ("fixed", 128, "forward", {}),
    "fixed uneven, a zero-token rank": ("fixed", UNEVEN, "forward", {}),
    "fixed M=0 everywhere": ("fixed", 0, "forward", {}),
    "fixed M=33 masked tail": ("fixed", 33, "forward", {"mask": 5}),
    "fixed M=33 full output": ("fixed", 33, "forward", {"full": True}),
    "fixed M=33 side stream": ("fixed", 33, "forward", {"stream": True}),
    "fixed M=33 prequant": ("fixed", 33, "prequant", {}),
    "fixed M=16 graph": ("fixed", 16, "graph", {}),
    "fixed M=129 too many tokens": ("fixed", 129, "forward", {"error": "tokens"}),
    "fixed M=8 fp32 tokens": ("fixed", 8, "forward", {"error": "dtype"}),
    "compact M=1": ("compact", 1, "forward", {}),
    "compact M=200": ("compact", 200, "forward", {}),
    "compact M=1024": ("compact", 1024, "forward", {}),
    "compact uneven, a zero-token rank": ("compact", UNEVEN_COMPACT, "forward", {}),
    "compact M=300 masked tail": ("compact", 300, "forward", {"mask": 7}),
    "compact M=300 side stream": ("compact", 300, "forward", {"stream": True}),
    "compact M=300 prequant": ("compact", 300, "prequant", {}),
    "compact M=256 graph": ("compact", 256, "graph", {}),
    "shared M=100": ("shared", 100, "forward", {}),
    "routed M=7 staged (no max_tokens)": ("routed", 7, "forward", {}),
    "routed M=7 small 256": ("routed", 7, "forward", {"max": 7}),
    "routed uneven small": ("routed", UNEVEN, "forward", {"max": "agreed"}),
    "routed M=0 everywhere small": ("routed", 0, "forward", {"max": 1}),
    "routed M=300 small 512": ("routed", 300, "forward", {"max": 300}),
    "routed M=50 small masked tail": ("routed", 50, "forward", {"max": 64, "mask": 3}),
    "routed M=50 small side stream": (
        "routed",
        50,
        "forward",
        {"max": 64, "stream": True, "full": True},
    ),
    "routed M=600 large": ("routed", 600, "forward", {"max": 600}),
    "routed uneven large": ("routed", UNEVEN_COMPACT, "forward", {"max": "agreed"}),
    "routed M=600 large full output, side stream": (
        "routed",
        600,
        "forward",
        {"max": 1024, "full": True, "stream": True},
    ),
    "routed M=600 large prequant": ("routed", 600, "prequant", {"max": 600}),
    "routed M=100 prequant (large for a small max_tokens)": (
        "routed",
        100,
        "prequant",
        {"max": 100},
    ),
    "routed M=100 small graph": ("routed", 100, "graph", {"max": 128}),
    "routed M=700 large graph": ("routed", 700, "graph", {"max": 1024}),
    "routed M=7 max_tokens below the rows": ("routed", 7, "forward", {"max": 5}),
    "flash M=64 shared_in small": (
        "flash",
        64,
        "forward",
        {"max": 64, "shared_in": True},
    ),
    "flash uneven shared_in small": (
        "flash",
        UNEVEN_SMALL,
        "forward",
        {"max": "agreed", "shared_in": True},
    ),
    "flash M=600 shared_in large": (
        "flash",
        600,
        "forward",
        {"max": 1024, "shared_in": True},
    ),
    "flash M=600 shared_in large full output": (
        "flash",
        600,
        "forward",
        {"max": 1024, "shared_in": True, "full": True},
    ),
    "flash M=64 shared_in staged": ("flash", 64, "forward", {"shared_in": True}),
    "flash M=64 shared_in side stream": (
        "flash",
        64,
        "forward",
        {"max": 64, "shared_in": True, "stream": True},
    ),
    "flash M=64 shared_in AITER_MEGA_SHARED_IN=0": (
        "flash",
        64,
        "forward",
        {"max": 64, "shared_in": True, "env": "0"},
    ),
    "engine M=1, 100, 300": ("routed", (1, 100, 300), "engine", {}),
    "engine M=600, 1024": ("routed", (600, 1024), "engine", {}),
    "engine uneven": ("routed", (UNEVEN, UNEVEN_COMPACT), "engine", {}),
    "engine M=50 masked tail": ("routed", (50, 300), "engine", {"mask": 3}),
    "engine shared M=1, 100, 1000": ("shared", (1, 100, 1000), "engine", {}),
    "engine flash shared_in M=64, 300": (
        "flash",
        (64, 300),
        "engine",
        {"shared_in": True},
    ),
    "engine DP steps": ("routed", DP_STEPS_SMALL, "engine", {}),
    "engine DP steps with large-input steps": ("routed", DP_STEPS, "engine", {}),
    "engine staged DP steps": ("routed", DP_STEPS, "engine", {"staged": True}),
    "engine graph M=1, 16, 128": ("routed", (1, 16, 128), "engine", {"graph": True}),
    "engine graph M=256, 512": ("routed", (256, 512), "engine", {"graph": True}),
    "engine graph M=600, 1024 (large)": (
        "routed",
        (600, 1024),
        "engine",
        {"graph": True},
    ),
    "engine staged graph M=256, 1024": (
        "routed",
        (256, 1024),
        "engine",
        {"graph": True, "staged": True},
    ),
    "engine shared graph M=64": ("shared", (64,), "engine", {"graph": True}),
    "engine plan disagreement": ("routed", None, "disagree", {}),
    "engine output lifetime": ("routed", 100, "lifetime", {}),
    "memory routed 1024": ("routed", None, "memory", {"routed": True}),
    "memory staged 1024": ("routed", None, "memory", {}),
    "memory fixed-slot 128": (
        "routed",
        None,
        "memory",
        {"capacity": 128, "routed": True},
    ),
    "memory shared 1024": ("shared", None, "memory", {"routed": True}),
    "memory a4w4 routed 1024": (
        "routed",
        None,
        "memory",
        {"quant": "a4w4", "routed": True},
    ),
    "memory flash routed 1024": ("flash", None, "memory", {"routed": True}),
}


def _canon(value):
    """A launch argument as a comparable value (tensors by address and layout)."""
    import torch

    if isinstance(value, torch.Tensor):
        return (
            "T",
            value.data_ptr(),
            tuple(value.shape),
            str(value.dtype),
            value.stride(),
        )
    if isinstance(value, (list, tuple)):
        return tuple(_canon(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((k, _canon(v)) for k, v in value.items()))
    if isinstance(value, (int, float, str, bool, type(None))):
        return value
    if hasattr(value, "value"):
        return (type(value).__name__, _canon(value.value))
    if hasattr(value, "cuda_stream"):
        return ("stream", value.cuda_stream)
    return (type(value).__name__, id(value))


class _Recorder:
    def __init__(self):
        self.launches = None

    def wrap(self, name, fn):
        import torch

        def recorded(*args, **kwargs):
            if self.launches is not None:
                self.launches.append(
                    (
                        name,
                        _canon(args),
                        _canon(kwargs),
                        torch.cuda.current_stream().cuda_stream,
                    )
                )
            return fn(*args, **kwargs)

        return recorded


_LAUNCHERS = ("_s1_mega", "_s1_mega_bundle", "_s1_prepare", "_g2_run", "_g2_pair_run")
_RUNTIME_CALLS = ("forward", "forward_prequant", "shared_in_ready")


def _instrument(recorder, mega):
    for attr in _LAUNCHERS:
        setattr(mega, attr, recorder.wrap(attr, getattr(mega, attr)))
    op = mega.comb_op
    op.combine_no_stage1 = recorder.wrap("combine", op.combine_no_stage1)
    runtimes = [(f"small_m{m}", r) for m, r in zip(
        mega._bundle_plan.small_m_mtprs, mega._small_m_runtimes
    )]  # fmt: skip
    if mega._large_m is not None:
        runtimes.append(("large_m", mega._large_m))
    for label, runtime in runtimes:
        for attr in _RUNTIME_CALLS:
            if hasattr(runtime, attr):
                fn = getattr(runtime, attr)
                setattr(runtime, attr, recorder.wrap(f"{label}.{attr}", fn))


@dataclasses.dataclass
class _Session:
    t: object
    rank: int
    device: object
    recorder: _Recorder
    layers: dict
    instances: dict
    shared_in: object
    engines: dict = dataclasses.field(default_factory=dict)
    side_stream: object = None
    capture_stream: object = None  # one for every capture: launches name their stream
    graph_pool: object = None  # and one pool: launches name what a capture allocates
    pool_holder: object = None  # a graph that keeps the pool's memory between captures


# The layer each instance (and an engine's template) is built with; engine cases rebind
# the instances to it.
_FIRST_LAYER = {
    "fixed": "a",
    "compact": "a",
    "shared": "shared_a",
    "routed": "a",
    "flash": "flash_a",
}


def _net(t, instance):
    return t.NETWORKS["v41_flash" if instance == "flash" else "v4_pro"]


def _weights(t, net, local_experts, rank, seed, device):
    return t._quantize_weights(
        net["model_dim"], net["inter_dim"], local_experts, rank, seed, device
    )[:4]


def _session(t, rank, device):
    import torch

    from aiter.ops.flydsl.kernels.mega_moe import mega_moe_v2

    pro, flash = t.NETWORKS["v4_pro"], t.NETWORKS["v41_flash"]
    epr = pro["experts"] // WORLD
    recorder = _Recorder()
    mega_moe_v2.per_1x32_mx_quant = recorder.wrap(
        "quant", mega_moe_v2.per_1x32_mx_quant
    )
    layers = {
        "a": _weights(t, pro, epr, rank, SEED, device),
        "b": _weights(t, pro, epr, rank, SEED + 7, device),
        "shared_a": _weights(t, pro, epr + 1, rank, SEED + 11, device),
        "shared_b": _weights(t, pro, epr + 1, rank, SEED + 13, device),
        "flash_a": _weights(t, flash, epr, rank, SEED + 17, device),
        "flash_b": _weights(t, flash, epr, rank, SEED + 19, device),
    }

    def build(capacity, layer, net, shared=False, routed=False):
        w1, w1_scale, w2, w2_scale = layers[layer]
        args = {**net}
        if shared:
            args["experts"] = net["experts"] + WORLD
            args["topk"] = net["topk"] + 1
        mega = mega_moe_v2.MegaMoEV2(
            rank=rank,
            world_size=WORLD,
            quant="a8w4",
            w1=w1,
            w1_scale=w1_scale,
            w2=w2,
            w2_scale=w2_scale,
            max_tok_per_rank=capacity,
            routed=routed,
            **args,
        )
        _instrument(recorder, mega)
        return mega

    instances = {
        "fixed": build(128, "a", pro),
        "compact": build(1024, "a", pro),
        "shared": build(1024, "shared_a", pro, shared=True),
        "routed": build(1024, "a", pro, routed=True),
        "flash": build(1024, "flash_a", flash, routed=True),
    }
    assert instances["fixed"]._s1_fixed_slot
    assert not instances["compact"]._s1_fixed_slot
    for name in ("routed", "flash"):
        plan = instances[name]._bundle_plan
        assert plan.small_m_mtprs == (256, 512) and plan.large_m, (name, plan)
    session = _Session(
        t, rank, device, recorder, layers, instances, t._shared_in_expert(device, 5)
    )
    session.side_stream = torch.cuda.Stream()
    session.capture_stream = torch.cuda.Stream()
    session.graph_pool = torch.cuda.graph_pool_handle()
    session.pool_holder = torch.cuda.CUDAGraph()
    with torch.cuda.graph(
        session.pool_holder, pool=session.graph_pool, stream=session.capture_stream
    ):
        torch.zeros(1, device=device)
    return session


def _inputs(session, instance, tokens, seed=SEED):
    net = _net(session.t, instance)
    x, weights, ids = session.t._make_inputs(
        max(tokens, 1),
        net["model_dim"],
        net["experts"],
        net["topk"],
        session.rank,
        seed,
        session.device,
        force_fanout_boundary=False,
        inject_invalid_route=False,
        force_padding_boundary=False,
    )
    return (
        x[:tokens].contiguous(),
        weights[:tokens].contiguous(),
        ids[:tokens].contiguous(),
    )


def _local(tokens, rank):
    return tokens[rank] if isinstance(tokens, tuple) else tokens


def _agreed(tokens):
    return max(tokens) if isinstance(tokens, tuple) else tokens


def _shared_route_reference(weights, ids, rank, routed_per_rank):
    """vLLM's `append_shared_expert`, written out."""
    import torch

    shifted = torch.where(ids >= 0, ids + ids // routed_per_rank, ids)
    shared = rank * (routed_per_rank + 1) + routed_per_rank
    column = torch.full((ids.shape[0], 1), shared, dtype=ids.dtype, device=ids.device)
    ones = torch.ones((ids.shape[0], 1), dtype=torch.float32, device=ids.device)
    return (
        torch.cat([weights.float(), ones], dim=1).contiguous(),
        torch.cat([shifted, column], dim=1).contiguous(),
    )


def _shared_in(session, x):
    """The V4.1-Flash shared expert of `x`, its dense launch recorded."""
    shared = session.shared_in(x)
    shared._dense = session.recorder.wrap("dense", shared._dense)
    return shared


def _run(session, mode, fn, graph=False):
    """`(output clone or error string, launches, log lines)` of `fn` under
    AITER_MOEV2=`mode`. With `graph`, `fn` is warmed up, captured, and its output
    poisoned and replayed (the launches recorded are the capture's)."""
    import torch

    from moe_dispatch.differential import captured_logs, moev2_mode

    t = session.t
    recorder = session.recorder
    launches = []
    logs = []
    with moev2_mode(mode):
        try:
            if graph:
                fn()
                t._barrier()
            t._barrier()
            recorder.launches = launches
            with captured_logs() as logs:
                if graph:
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(
                        g, pool=session.graph_pool, stream=session.capture_stream
                    ):
                        out = fn()
                    recorder.launches = None
                    out.fill_(float("nan"))
                    torch.cuda.synchronize()
                    g.replay()
                else:
                    out = fn()
            torch.cuda.synchronize()
            # The copy goes to the host: a device copy kept alive would move the next
            # run's fresh allocations (the fixed-slot quant) and so its launch pointers.
            out = out.cpu()
        except torch.OutOfMemoryError:
            raise
        except Exception as exc:  # noqa: BLE001
            out = f"{type(exc).__name__}: {exc}"
        finally:
            recorder.launches = None
    t._barrier()
    return out, launches, logs


def _compare(name, ref, ref2, out):
    """None (bitwise), a note (within the legacy noise) or a problem (AssertionError)."""
    import torch

    from moe_dispatch.differential import _check_output

    if torch.equal(ref.view(torch.uint8), out.view(torch.uint8)):
        return None
    _check_output(name, ref, ref2, out)
    return "within legacy noise"


def _hook_case(session, name, instance, tokens, variant, opts):
    import torch

    mega = session.instances[instance]
    local = _local(tokens, session.rank)
    x, weights, ids = _inputs(session, instance, local)
    if instance == "shared":
        epr = _net(session.t, instance)["experts"] // WORLD
        weights, ids = _shared_route_reference(weights, ids, session.rank, epr)
    if opts.get("mask"):
        ids = ids.clone()
        ids[max(local - opts["mask"], 0) :] = -1
    if opts.get("error") == "tokens":
        x, weights, ids = _inputs(session, instance, mega.mtpr + 1)
    if opts.get("error") == "dtype":
        x = x.float()
    kwargs = {}
    if opts.get("mask"):
        kwargs["mask_invalid_slots"] = True
    if opts.get("full"):
        kwargs["slice_output"] = False
    if "max" in opts:
        kwargs["max_tokens"] = (
            _agreed(tokens) if opts["max"] == "agreed" else opts["max"]
        )
    if opts.get("shared_in"):
        kwargs["shared_in"] = _shared_in(session, x)
    side = session.side_stream if opts.get("stream") else None
    if side is not None:
        kwargs["stream"] = side
    if variant == "prequant":
        x_q, scales = mega.quantize(x)
        torch.cuda.synchronize()

        def call():
            return mega.forward_prequant(x_q, scales, weights, ids, **kwargs)

    else:

        def call():
            return mega.forward(x, weights, ids, **kwargs)

    def fn():
        if side is not None:
            side.wait_stream(torch.cuda.current_stream())
        return call()

    env = (
        session.t._env("AITER_MEGA_SHARED_IN", opts["env"])
        if "env" in opts
        else contextlib.nullcontext()
    )
    with env:
        return _compare_modes(session, name, fn, variant == "graph")


def _compare_modes(session, name, fn, graph):
    from aiter.moev2 import paths

    _run(session, "off", fn)  # warm-up: compiles happen here
    ref, legacy_launches, legacy_logs = _run(session, "off", fn, graph)
    ref2, _, _ = _run(session, "off", fn, graph)
    path = paths.registered()["mega_moe_v2"]
    calls = []

    def counted(call):
        calls.append(call)
        return path.run(call)

    paths._REGISTRY["mega_moe_v2"] = dataclasses.replace(path, run=counted)
    try:
        out, v2_launches, v2_logs = _run(session, "mega_moe_v2", fn, graph)
    finally:
        paths._REGISTRY["mega_moe_v2"] = path
        paths.reload()
    if legacy_logs != v2_logs:
        return f"{name}: log lines differ\n    legacy: {legacy_logs}\n    v2:     {v2_logs}"
    expected = 2 if graph else 1  # graph: warm-up and capture
    if len(calls) != expected:
        return f"{name}: v2 ran {len(calls)} times, expected {expected}"
    if isinstance(ref, str) or isinstance(out, str):
        if ref != out:
            return f"{name}: legacy {ref}; v2 {out}"
        return f"note: both raise {ref[:200]}"
    if not legacy_launches:
        return f"{name}: no launch recorded (the recorder misses legacy's launchers)"
    if legacy_launches != v2_launches:
        for i, (a, b) in enumerate(zip(legacy_launches, v2_launches)):
            if a != b:
                return f"{name}: launch {i} differs\n    legacy: {a}\n    v2:     {b}"
        return (
            f"{name}: {len(legacy_launches)} legacy launches, {len(v2_launches)} v2: "
            f"{[n for n, *_ in legacy_launches]} vs {[n for n, *_ in v2_launches]}"
        )
    try:
        note = _compare(name, ref, ref2, out)
    except AssertionError as exc:
        return str(exc)
    return f"note: {note}" if note else None


def _engine(session, instance, mask=None, routed=True):
    key = (instance, mask, routed)
    if key not in session.engines:
        engine = _new_engine(session, instance, mask_invalid_slots=mask, routed=routed)
        engine.capture()
        session.engines[key] = engine
    return session.engines[key]


def _new_engine(session, instance, capacity=1024, **template_args):
    """A prepared engine of `instance`'s geometry and first layer."""
    import torch.distributed as dist

    from aiter.moev2 import engine as eng
    from aiter.moev2.migration.mega_moe_v2 import MegaMoEV2Template
    from aiter.moev2.problem import ParallelSpec

    net = _net(session.t, instance)
    shared = instance == "shared"
    w1, w1_scale, w2, w2_scale = session.layers[_FIRST_LAYER[instance]]
    template = MegaMoEV2Template(
        eng.MoeWeights(w1, w2, w1_scale, w2_scale),
        world_size=WORLD,
        model_dim=net["model_dim"],
        inter_dim=net["inter_dim"],
        experts=net["experts"],
        topk=net["topk"],
        max_tokens_per_rank=capacity,
        swiglu_limit=net["swiglu_limit"],
        fuse_shared_expert=shared,
        **template_args,
    )
    parallel = ParallelSpec(
        mode="ep",
        world_size=WORLD,
        comm="a2a",
        backend="mega_moe_v2",
        max_tokens_per_rank=capacity,
        experts_per_rank=net["experts"] // WORLD + int(shared),
    )
    engine = eng.MoeEngine.create(
        template,
        max_tokens=capacity,
        capture_max_tokens=capacity,
        parallel=parallel,
        comm=dist.group.WORLD,
    )
    engine.prepare()
    return engine


@contextlib.contextmanager
def _allocations():
    """`{"device", "symmetric", "tensors"}` allocated inside the block: torch's
    requested bytes, and the bytes and count of MORI symmetric tensors."""
    import mori.shmem as ms
    import torch

    # The dispatch/combine op's heap and its module-level `mori_shmem_create_tensor`
    # (MegaMoE's shared buffers) both look the allocator up on `mori.shmem` when
    # they allocate, so this counts both.
    created = []
    create = ms.mori_shmem_create_tensor

    def counted(shape, dtype):
        tensor = create(shape, dtype)
        created.append(tensor.untyped_storage().nbytes())
        return tensor

    result = {}
    torch.cuda.synchronize()
    before = torch.cuda.memory_stats()["requested_bytes.all.current"]
    ms.mori_shmem_create_tensor = counted
    try:
        yield result
    finally:
        ms.mori_shmem_create_tensor = create
        torch.cuda.synchronize()
        after = torch.cuda.memory_stats()["requested_bytes.all.current"]
        result.update(
            device=after - before, symmetric=sum(created), tensors=len(created)
        )


def _memory_case(session, name, instance, opts):
    """What `engine.prepare()` allocated (torch's requested bytes; the bytes of every
    MORI symmetric tensor) against `engine.memory()`, to the byte."""
    with _allocations() as allocated:
        engine = _new_engine(session, instance, **opts)
    need = engine.memory()
    engine.release()
    if (need.device, need.symmetric) != (allocated["device"], allocated["symmetric"]):
        return (
            f"{name}: engine.memory() device={need.device} symmetric={need.symmetric}; "
            f"prepare allocated device={allocated['device']} "
            f"symmetric={allocated['symmetric']} ({allocated['tensors']} symmetric "
            "tensors)"
        )
    return f"note: device={need.device} symmetric={need.symmetric}"


def _disagree_case(session, name):
    import torch.distributed as dist

    from aiter.moev2 import engine as eng

    with _allocations() as allocated:
        try:
            mask = True if session.rank == 1 else None
            _new_engine(session, "routed", mask_invalid_slots=mask, routed=True)
            outcome = "prepared"
        except eng.PlanDisagreement as exc:
            outcome = f"PlanDisagreement: {exc}"
        except Exception as exc:  # noqa: BLE001
            outcome = f"{type(exc).__name__}: {exc}"
    outcomes = [None] * dist.get_world_size()
    dist.all_gather_object(outcomes, outcome)
    wrong = [
        f"rank {r}: {o[:200]}"
        for r, o in enumerate(outcomes)
        if not o.startswith("PlanDisagreement")
    ]
    if wrong:
        return f"{name}: " + "; ".join(wrong)
    if allocated["symmetric"]:
        return f"{name}: {allocated['symmetric']} symmetric bytes allocated"
    return f"note: {outcome[:160]}"


def _lifetime_case(session, name, tokens):
    import torch

    from aiter.moev2 import engine as eng

    try:
        engine = _engine(session, "routed")
    except Exception as exc:  # noqa: BLE001
        return f"{name}: engine: {type(exc).__name__}: {exc}"
    first = _inputs(session, "routed", tokens, seed=SEED)
    second = _inputs(session, "routed", tokens, seed=SEED + 1)
    w1, w1_scale, w2, w2_scale = session.layers["a"]
    weights = eng.MoeWeights(w1, w2, w1_scale, w2_scale)
    step = eng.StepInfo(max_tokens_across_ranks=tokens)
    model_dim = _net(session.t, "routed")["model_dim"]

    def forward(route, out=None):
        x, w, ids = route
        return engine.forward(x, ids, w, weights=weights, step=step, out=out)

    def fresh():
        return torch.empty(
            tokens, model_dim, dtype=torch.bfloat16, device=session.device
        )

    out = fresh()
    kept = forward(first, out=out)
    torch.cuda.synchronize()
    want = out.clone()
    view = forward(second)
    torch.cuda.synchronize()
    second_result = view.clone()
    again = forward(first)
    torch.cuda.synchronize()
    if kept is not out or not torch.equal(out, want):
        return f"{name}: the out= result changed at the next forward"
    if again.data_ptr() != view.data_ptr():
        return f"{name}: a result without out= is not the view the next forward writes"
    if torch.equal(second_result, want):
        return f"{name}: other inputs gave the same output"
    rewritten = view.cpu()
    noise = forward(first, out=fresh()).cpu()
    try:
        note = _compare(
            f"{name} (the view after the next forward)", want.cpu(), noise, rewritten
        )
    except AssertionError as exc:
        return str(exc)
    return f"note: {note}" if note else None


def _engine_case(session, name, instance, counts, opts):
    import torch

    from aiter.moev2 import engine as eng
    from aiter.moev2.routing import shared_route

    shared = instance == "shared"
    epr = _net(session.t, instance)["experts"] // WORLD
    mask = True if opts.get("mask") else None
    staged = bool(opts.get("staged"))
    try:
        engine = _engine(session, instance, mask, routed=not staged)
    except Exception as exc:  # noqa: BLE001
        return f"{name}: engine: {type(exc).__name__}: {exc}"
    ref_instance = session.instances["compact" if staged else instance]
    plans = dict(
        line.split(": ", 1) for line in engine.explain().replace(" (captured)", "").splitlines()
    )  # fmt: skip
    notes = []
    for i, count in enumerate(counts):
        local, agreed = _local(count, session.rank), _agreed(count)
        bucket = eng.bucket_of(agreed)
        max_tokens = engine.template.max_tokens(bucket)
        kind, capacity = ref_instance._route(local, max_tokens)
        plan = plans[f"bucket {bucket}"]
        if re.search(r"route=([^,)]+)", plan).group(1) != f"{kind}:{capacity}":
            return (
                f"{name}: bucket {bucket} plans {plan}; legacy takes {kind}:{capacity}"
            )
        x, weights, ids = _inputs(session, instance, local, seed=SEED + i)
        if opts.get("mask"):
            ids = ids.clone()
            ids[max(local - opts["mask"], 0) :] = -1
        if shared:
            got = shared_route.append_shared_expert(
                weights,
                ids,
                shared_expert_id=shared_route.shared_expert_id(session.rank, epr),
                routed_per_rank=epr,
            )
            want = _shared_route_reference(weights, ids, session.rank, epr)
            if not (torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])):
                return f"{name}: the shared route differs from vLLM's at M={local}"
        for layer in ("a", "b"):
            key = {"shared": f"shared_{layer}", "flash": f"flash_{layer}"}.get(
                instance, layer
            )
            layer_weights = session.layers[key]
            route = (x, weights, ids)
            side = (
                {"shared_in": _shared_in(session, x)} if opts.get("shared_in") else {}
            )
            legacy = functools.partial(
                _legacy_forward,
                ref_instance,
                layer_weights,
                route,
                (session.rank, epr) if shared else None,
                mask,
                max_tokens,
                side.get("shared_in"),
            )
            v2 = functools.partial(
                _engine_forward, engine, eng, layer_weights, route, agreed, side
            )
            graph = bool(opts.get("graph"))
            _run(session, "off", legacy)
            ref, _, _ = _run(session, "off", legacy, graph)
            ref2, _, _ = _run(session, "off", legacy, graph)
            out, _, _ = _run(session, "off", v2, graph)
            label = f"{name} layer {layer} M={local} (agreed {agreed})"
            if isinstance(ref, str) or isinstance(out, str):
                if ref != out:
                    return f"{label}: legacy {ref}; engine {out}"
                notes.append(f"both raise {ref[:120]}")
                continue
            try:
                note = _compare(label, ref, ref2, out)
            except AssertionError as exc:
                return str(exc)
            if note:
                notes.append(f"{label} {note}")
    return f"note: {'; '.join(notes)}" if notes else None


def _legacy_forward(mega, layer_weights, route, shared, mask, max_tokens, shared_in):
    """The instance as its callers drive it: the shared route (`shared`: rank and routed
    experts per rank, or None), the layer's weights bound, then the forward."""
    x, w, d = route
    if shared is not None:
        w, d = _shared_route_reference(w, d, *shared)
    mega.bind_weights(*layer_weights)
    return mega.forward(
        x.contiguous(),
        w,
        d,
        mask_invalid_slots=mask,
        max_tokens=max_tokens,
        shared_in=shared_in,
    )


def _engine_forward(engine, eng, layer_weights, route, agreed, side):
    x, weights, ids = route
    w1, w1_scale, w2, w2_scale = layer_weights
    return engine.forward(
        x,
        ids,
        weights,
        weights=eng.MoeWeights(w1, w2, w1_scale, w2_scale),
        step=eng.StepInfo(max_tokens_across_ranks=agreed),
        side_inputs=side,
    )


def run_case(session, name):
    """None, a note (starting with "note:") or a problem."""
    instance, tokens, variant, opts = CASES[name]
    if variant == "memory":
        return _memory_case(session, name, instance, opts)
    if variant == "disagree":
        return _disagree_case(session, name)
    if variant == "lifetime":
        return _lifetime_case(session, name, tokens)
    if variant == "engine":
        try:
            return _engine_case(session, name, instance, tokens, opts)
        finally:
            for key, mega in session.instances.items():
                mega.bind_weights(*session.layers[_FIRST_LAYER[key]])
    return _hook_case(session, name, instance, tokens, variant, opts)


def _is_note(problem):
    return problem.startswith("note:")


def _rank_main():
    sys.path.insert(0, str(_HERE.parent))
    sys.path.insert(0, str(_REPO))
    os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", "40G")
    import torch
    import torch.distributed as dist

    import op_tests.multigpu_tests.test_mega_moe_v2 as t

    rank, world, device = t._setup_dist()
    if world != WORLD:
        raise SystemExit(f"needs {WORLD} ranks, got {world}")
    if rank != 0:
        t.aiter.logger.setLevel("WARNING")
    problems = []
    selected = os.environ.get("_MOEV2_MV2_CASES")
    names = selected.split("|") if selected else list(CASES)
    try:
        session = _session(t, rank, device)
        for name in names:
            try:
                problem = run_case(session, name)
            except torch.OutOfMemoryError as exc:
                # The peers may wait in a collective this rank skipped: exit without
                # collective cleanup, so torchrun stops them.
                print(f"rank {rank}: {name}: {exc}", flush=True)
                os._exit(1)
            gathered = [None] * world
            dist.all_gather_object(gathered, problem)
            failed = [
                f"rank {r}: {p}"
                for r, p in enumerate(gathered)
                if p and not _is_note(p)
            ]
            notes = sorted({p for p in gathered if p and _is_note(p)})
            if rank == 0:
                note = (
                    f" ({len(notes)} distinct notes: {notes[0][:300]})"
                    if notes and not failed
                    else ""
                )
                print(f"{'FAIL' if failed else 'ok  '} {name}{note}", flush=True)
                for line in failed:
                    print("  " + line[:3000], flush=True)
            problems += failed
        for engine in session.engines.values():
            engine.release()
    finally:
        t._cleanup()
    if rank == 0:
        print(f"{len(problems)} problems", flush=True)
    return 1 if problems else 0


def main():
    if "LOCAL_RANK" in os.environ:
        return _rank_main()
    import torch

    if torch.cuda.device_count() < WORLD:
        print(
            f"mega_moe_v2 differential not run: needs {WORLD} GPUs, has "
            f"{torch.cuda.device_count()}"
        )
        return 1
    cmd = [
        "torchrun",
        "--standalone",
        f"--nproc_per_node={WORLD}",
        str(pathlib.Path(__file__).resolve()),
    ]
    return subprocess.run(cmd, cwd=_REPO, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
