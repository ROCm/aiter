# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The calls of ``tests/test_flydsl_strict_gate.py``, on the device, in a
process of its own (strict mode and empty caches from its first import)::

    flydsl_strict_gate_calls.py <out.json> [warm]

Representative callers (two GEMMs and a fused MoE, through their public
names) make a first call, then calls at a sweep of token counts. Counted in
this process, the one that launches: every FlyDSL trace, every FlyDSL
compile, every AOT build. A warmed-up call must make none (the replays do
it all, in their own processes). With ``warm`` the calls are first warmed
up before any is made (``call_warm_up.warm_up_calls``), as a server does
while it starts.
"""

import inspect
import json
import sys
import time
import zlib

import torch

import aiter
from aiter import ActivationType, QuantType, dtypes
from aiter.ops.flydsl import aot_cache, call_warm_up

EVENTS = []
SWEEP = [1, 2, 3, 7, 8, 16, 17, 31, 32, 33, 64, 100, 128, 255, 256, 257, 512]
SWEEP += [1000, 1024, 2048, 4096, 8192, 10000, 16384]


def _count(owner, attr, kind):
    raw = inspect.getattr_static(owner, attr)
    fn = raw.__func__ if isinstance(raw, (classmethod, staticmethod)) else raw

    def counted(*args, **kwargs):
        EVENTS.append(kind)
        return fn(*args, **kwargs)

    setattr(owner, attr, type(raw)(counted) if fn is not raw else counted)


def _generator(tag):
    return torch.Generator(device="cuda").manual_seed(zlib.crc32(tag.encode()))


def _fill(tag, tensor):
    """Data a kernel can run on: finite activations, weights and scales."""
    g = _generator(tag)
    if tensor.dtype in (torch.bfloat16, torch.float16, torch.float32):
        r = torch.randn(tensor.shape, generator=g, device="cuda")
        r = r.abs() * 0.01 + 0.005 if "scale" in tag else r * 0.05
        tensor.copy_(r.to(tensor.dtype))
        return tensor
    raw = tensor.view(torch.uint8)
    if "e8m0" in str(tensor.dtype) or "scale" in tag:
        r = torch.randint(118, 123, raw.shape, generator=g, device="cuda")
    elif "float8_e4m3" in str(tensor.dtype):
        r = torch.randint(0x18, 0x40, raw.shape, generator=g, device="cuda")
    else:
        r = torch.randint(0, 256, raw.shape, generator=g, device="cuda")
    raw.copy_(r.to(torch.uint8))
    return tensor


def _tensor(tag, *shape, dtype):
    return _fill(tag, torch.empty(shape, dtype=dtype, device="cuda"))


def gemm_a8w8_bpreshuffle(max_m, n=1536, k=7168):
    """Per-token fp8 activations on a preshuffled fp8 weight."""
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_bpreshuffle as gemm

    x, w = _tensor("x", max_m, k, dtype=dtypes.fp8), _tensor(
        "w", n, k, dtype=dtypes.fp8
    )
    xs = _tensor("x_scale", max_m, 1, dtype=dtypes.fp32)
    ws = _tensor("w_scale", n, 1, dtype=dtypes.fp32)
    return gemm, lambda m: ((x[:m], w, xs[:m], ws), dict(dtype=dtypes.bf16))


def gemm_a16w16(max_m, n=384, k=7168):
    """bf16 ``tgemm.mm`` on ``[1, M, K]`` activations."""
    from aiter.tuned_gemm import tgemm

    x = _tensor("x", max_m, k, dtype=dtypes.bf16)
    w = _tensor("w", n, k, dtype=dtypes.bf16)
    return tgemm.mm, lambda m: ((x[:m].view(1, m, k), w, None), {})


def fused_moe(max_m, model_dim=5120, inter_dim=640, expert=384, topk=6):
    """MXFP4 weights and activations, as a DeepSeek-V4.1 MoE layer."""
    from aiter.aot.flydsl import moe
    from aiter.fused_moe import fused_moe as call

    fp4 = "float4_e2m1fn_x2"
    job = {
        "gfx": aiter.jit.utils.chip_info.get_gfx_runtime(),
        "cu_num": str(aiter.jit.utils.chip_info.get_cu_num()),
        "m": max_m,
        "model_dim": str(model_dim),
        "inter_dim": str(inter_dim),
        "expert": str(expert),
        "topk": str(topk),
        "use_g1u1": "1",
        "q_type": "per_1x32",
        "dtype": "bfloat16",
        "q_dtype_a": fp4,
        "q_dtype_w": fp4,
        "kernelName1": "",
        "kernelName2": "",
        "local_tokens": False,
        "bias": "none",
        "shared_expert_id": "",
        "act_type": "Silu",
    }
    kw = moe._caller_inputs(job)
    for name, tensor in kw.items():
        if tensor is not None and name != "topk_ids":
            _fill(name, tensor)
    ids = torch.empty((max_m, topk), dtype=torch.int32, device="cuda")
    g = _generator("ids")
    for start in range(0, max_m, 8192):
        rows = min(8192, max_m - start)
        order = torch.rand((rows, expert), generator=g, device="cuda").argsort(dim=1)
        ids[start : start + rows] = order[:, :topk].to(torch.int32)
    kw["topk_ids"] = ids
    weight = torch.rand((max_m, topk), generator=_generator("tw"), device="cuda") + 0.1
    kw["topk_weight"].copy_(weight / weight.sum(dim=1, keepdim=True))
    kw.update(activation=ActivationType.Silu, quant_type=QuantType.per_1x32)

    def at(m):
        call_kw = dict(kw)
        for name in ("hidden_states", "topk_ids", "topk_weight"):
            call_kw[name] = kw[name][:m]
        return (), call_kw

    return call, at


CALLERS = {
    "gemm_a8w8_bpreshuffle": gemm_a8w8_bpreshuffle,
    "gemm_a16w16": gemm_a16w16,
    "fused_moe": fused_moe,
}


def main(out, warm):
    from flydsl.compiler import jit_function

    _count(jit_function.JitFunction, "_trace", "trace")
    _count(jit_function.MlirCompiler, "compile", "compile")
    _count(aot_cache.FlyDSLAotCache, "_build", "build")
    callers = {name: make(max(SWEEP)) for name, make in CALLERS.items()}
    torch.cuda.synchronize()
    report = {"warm": warm, "callers": {}}
    if warm:
        started = time.time()
        outcomes = call_warm_up.warm_up_calls(
            [(fn, *at(8)) for fn, at in callers.values()]
        )
        report["warm_up"] = [(s.entry, outcome) for s, outcome in outcomes]
        report["warm_up_s"] = time.time() - started
        report["warm_up_events"] = list(EVENTS)
    for name, (fn, at) in callers.items():
        del EVENTS[:]
        row = report["callers"][name] = {"errors": {}, "nonfinite": 0, "calls": 0}
        started = time.time()
        for m in [8, *SWEEP]:
            try:
                args, kwargs = at(m)
                result = fn(*args, **kwargs)
                torch.cuda.synchronize()
                row["nonfinite"] += int((~torch.isfinite(result.float())).sum())
                row["calls"] += 1
            except Exception as error:  # noqa: BLE001  reported, not raised
                row["errors"][m] = f"{type(error).__name__}: {str(error)[:300]}"
            if m == 8 and "first_s" not in row:
                row["first_s"] = time.time() - started
        row["events"] = list(EVENTS)
    report["violations"] = [
        (kernel, signature.describe()[:300])
        for kernel, signature in call_warm_up.violations()
    ]
    with open(out, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report)[:3000])


if __name__ == "__main__":
    main(sys.argv[1], "warm" in sys.argv[2:])
