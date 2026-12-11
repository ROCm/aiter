# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The callers of ``tests/test_flydsl_call_warm_up.py``'s regression cases,
on a gfx950 device of 256 CUs by default (``SIM_ARCH``, ``SIM_CU``), in a
``replay_env`` process (``COMPILE_ONLY``, the GPUs hidden)::

    flydsl_call_warm_up_cases.py capture <case> <m0> <sig.json>
        the call signature of the caller's call at m0 tokens
        (``call_warm_up.signatures_of``: nothing is launched)
    flydsl_call_warm_up_cases.py check <case> <out.json> [M ...]
        the caller's call at each M: its entries named (nothing built) and
        looked up in the cache directory

A case builds its caller's inputs afresh at every M (the weights as
``aot/flydsl/moe._caller_inputs`` prepares them), not from a signature.
"""

import json
import os
import sys

ARCH = os.environ.get("SIM_ARCH", "gfx950")
CU = int(os.environ.get("SIM_CU", "256"))
NAME = os.environ.get("SIM_NAME", "AMD Instinct MI355X")

import torch  # noqa: E402

from aiter import ActivationType, QuantType, dtypes  # noqa: E402
from aiter.aot.flydsl import moe  # noqa: E402
from aiter.aot.flydsl.dry_run import dry_run  # noqa: E402
from aiter.ops.flydsl import aot_cache  # noqa: E402

FP4 = "float4_e2m1fn_x2"
DEFAULT_MS = [
    *range(1, 33),
    48,
    63,
    64,
    65,
    96,
    100,
    127,
    128,
    129,
    200,
    255,
    256,
    257,
    300,
    511,
    512,
    1000,
    1024,
    2048,
    3000,
    4096,
    8192,
    10000,
    16384,
    20000,
    32767,
    32768,
    50000,
    65536,
    131071,
    131072,
    200000,
    300000,
    600000,
    1048576,
]


def moe_call(
    m,
    model_dim,
    inter_dim,
    expert,
    topk,
    q_dtype_a,
    *,
    act="Silu",
    gate="separated",
    bias="none",
    pads=(0, 0),
    q_dtype_w=FP4,
    q_type="per_1x32",
    ep=None,
    **extra,
):
    job = {
        "gfx": ARCH,
        "cu_num": str(CU),
        "m": m,
        "model_dim": str(model_dim),
        "inter_dim": str(inter_dim),
        "expert": str(expert),
        "topk": str(topk),
        "use_g1u1": "1",
        "q_type": q_type,
        "dtype": "bfloat16",
        "q_dtype_a": q_dtype_a,
        "q_dtype_w": q_dtype_w,
        "kernelName1": "",
        "kernelName2": "",
        "local_tokens": False,
        "bias": bias,
        "shared_expert_id": "",
        "act_type": act,
    }
    kw = moe._caller_inputs(job)
    kw.update(
        activation=getattr(ActivationType, act),
        quant_type=getattr(QuantType, q_type),
        hidden_pad=pads[0],
        intermediate_pad=pads[1],
        gate_mode=gate,
    )
    if ep is not None:
        # EP: a global expert space of ep * expert, this rank owns the first `expert`.
        mask = torch.zeros(ep * expert + 1, dtype=torch.int32, device="cuda")
        kw["expert_mask"] = mask
    kw.update(extra)
    return kw


def scenario(name, m):
    """(entry kind, kwargs) of the caller of ``name`` at ``m`` tokens."""
    from aiter.fused_moe import fused_moe

    if (
        name == "unsorted"
    ):  # #9360 _unsorted rows (DSV4.1 a4w4), no EP: M*topk > E falls back to sorted
        return fused_moe, moe_call(m, 5120, 640, 384, 6, FP4)
    if name == "unsorted_ep":  # the same rows behind an EP mask
        return fused_moe, moe_call(m, 5120, 640, 384, 6, FP4, ep=4)
    if (
        name == "swiglu_limit"
    ):  # a limit with no row of the limit table: the main row runs with it
        return fused_moe, moe_call(m, 5120, 640, 384, 6, FP4, swiglu_limit=7.25)
    if (
        name == "q7_swiglu"
    ):  # test_moe_2stage -q 7 -a Swiglu: fp8 act, bias, pads, interleaved
        return fused_moe, moe_call(
            m,
            6144,
            768,
            128,
            4,
            "float8_e4m3fn",
            act="Swiglu",
            gate="interleave",
            bias="both",
            pads=(192, 128),
        )
    if name == "dsv41_flash":  # DSV4.1 Flash routed a4w4 (the tuned shape itself)
        return fused_moe, moe_call(m, 5120, 640, 384, 6, FP4)
    if name == "staged_topk1":
        # fused_moe_prepare_stage2 on a tuned top-1 MXFP4 shape whose rows
        # below 128 tokens are 1-stage: the runtime refuses a staged call there.
        return staged_moe, moe_call(m, 4096, 512, 256, 1, FP4)
    if name == "staged_repeated":
        # ... and as a caller of per-slot outputs makes it: top-4 routes with
        # the config of the repeated input at top-1 (config_shape follows M).
        return staged_moe, moe_call(m, 4096, 512, 256, 4, FP4, config_shape=(4 * m, 1))
    if name.startswith("mega_"):
        return "mega", MEGA[name]
    if name.startswith("gemm_"):
        return gemm_call(name, m)
    raise KeyError(name)


def staged_moe(**kw):
    """A staged fused MoE: ``fused_moe_prepare_stage2``, then its stage 2."""
    from aiter.fused_moe import fused_moe_prepare_stage2, fused_moe_run_stage2

    return fused_moe_run_stage2(fused_moe_prepare_stage2(**kw))


def _empty(*shape, dtype):
    return torch.empty(shape, dtype=dtype, device="cuda")


def gemm_call(name, m):
    """(public GEMM entry, its arguments) of the caller ``name`` at ``m``
    rows, as a model's linear layer passes them."""
    from aiter.ops import gemm_op_a8w8 as a8w8

    kind, n, k = name.rsplit("_", 2)
    n, k = int(n), int(k)
    fp8, e8m0 = dtypes.fp8, dtypes.fp8_e8m0
    if kind == "gemm_a16w16":  # tgemm.mm on [M, K] bf16
        from aiter.tuned_gemm import tgemm

        return tgemm.mm, dict(
            inp=_empty(m, k, dtype=dtypes.bf16), weights=_empty(n, k, dtype=dtypes.bf16)
        )
    if kind == "gemm_a16w16_3d":  # ... on [1, M, K]
        from aiter.tuned_gemm import tgemm

        return tgemm.mm, dict(
            inp=_empty(1, m, k, dtype=dtypes.bf16),
            weights=_empty(n, k, dtype=dtypes.bf16),
        )
    if kind == "gemm_abpreshuffle":  # e8m0 block scales, A preshuffled in row pairs
        return a8w8.gemm_a8w8_blockscale_abpreshuffle, dict(
            XQ=_empty(m + (m & 1), k, dtype=fp8),
            WQ=_empty(n, k, dtype=fp8),
            x_scale=_empty(m, k // 128, dtype=e8m0),
            w_scale=_empty(n // 128, k // 128, dtype=e8m0),
        )
    if kind == "gemm_bpreshuffle":  # per-token fp8
        return a8w8.gemm_a8w8_bpreshuffle, dict(
            XQ=_empty(m, k, dtype=fp8),
            WQ=_empty(n, k, dtype=fp8),
            x_scale=_empty(m, 1, dtype=dtypes.fp32),
            w_scale=_empty(n, 1, dtype=dtypes.fp32),
        )
    if (
        kind == "gemm_mxscale"
    ):  # e8m0 32x32 weight blocks, 1x32 activation scales, a caller's buffer
        return a8w8.gemm_a8w8_blockscale_bpreshuffle, dict(
            XQ=_empty(m, k, dtype=fp8),
            WQ=_empty(n, k, dtype=fp8),
            x_scale=_empty(m, k // 32, dtype=e8m0),
            w_scale=_empty(n // 32, k // 32, dtype=e8m0),
            dtype=dtypes.bf16,
            out=_empty(m, n, dtype=dtypes.bf16),
        )
    if kind == "gemm_mxfp8":
        return a8w8.gemm_a8w8_mxfp8_bpreshuffle, dict(
            XQ=_empty(m, k, dtype=fp8),
            WQ=_empty(n, k, dtype=fp8),
            x_scale=_empty(m, k // 32, dtype=e8m0),
            w_scale=_empty(n, k // 32, dtype=e8m0),
        )
    if kind == "gemm_a4w4":  # MXFP4, the scales padded to whole blocks of rows
        from aiter.ops.gemm_op_a4w4 import gemm_a4w4

        block = 32 if ARCH.startswith("gfx1250") else 256

        def pad(rows):
            return -(-rows // block) * block

        return gemm_a4w4, dict(
            A=_empty(m, k // 2, dtype=dtypes.fp4x2),
            B=_empty(n, k // 2, dtype=dtypes.fp4x2),
            A_scale=_empty(pad(m), k // 32, dtype=e8m0),
            B_scale=_empty(n if block == 32 else pad(n), k // 32, dtype=e8m0),
        )
    raise KeyError(name)


MEGA = {
    # MiniMax-M3.1 EP4 production profile: bf16 combine wire.
    "mega_m31_bf16": dict(
        world_size=4,
        epr=32,
        topk=4,
        model_dim=6144,
        inter_dim=3072,
        mtpr=16384,
        quant="a8w4",
        swiglu_limit=7.0,
        act="swigluoai",
        combine_wire="bf16",
    ),
    "mega_m31_bf16_512": dict(
        world_size=4,
        epr=32,
        topk=4,
        model_dim=6144,
        inter_dim=3072,
        mtpr=512,
        quant="a8w4",
        swiglu_limit=7.0,
        act="swigluoai",
        combine_wire="bf16",
    ),
    "mega_v41_ep4": dict(
        world_size=4,
        epr=96,
        topk=6,
        model_dim=5120,
        inter_dim=2304,
        mtpr=8192,
        quant="a8w4",
        swiglu_limit=10.0,
        act="silu",
        combine_wire="auto",
    ),
    "mega_v4pro": dict(
        world_size=8,
        epr=48,
        topk=6,
        model_dim=7168,
        inter_dim=3072,
        mtpr=8192,
        quant="a8w4",
        swiglu_limit=10.0,
        act="silu",
        combine_wire="auto",
    ),
    "mega_k26": dict(
        world_size=8,
        epr=48,
        topk=8,
        model_dim=7168,
        inter_dim=2048,
        mtpr=8192,
        quant="a8w4",
        swiglu_limit=0.0,
        act="silu",
        combine_wire="auto",
    ),
}


def mega_arguments(profile, rank=0):
    from aiter.aot.flydsl import mega_moe

    job = {
        "experts_per_rank": profile["epr"],
        "model_dim": profile["model_dim"],
        "inter_dim": profile["inter_dim"],
    }
    device = torch.device("cuda", 0)
    return dict(
        rank=rank,
        world_size=profile["world_size"],
        model_dim=profile["model_dim"],
        inter_dim=profile["inter_dim"],
        experts=profile["epr"] * profile["world_size"],
        topk=profile["topk"],
        quant=profile["quant"],
        max_tok_per_rank=profile["mtpr"],
        swiglu_limit=profile["swiglu_limit"],
        act=profile["act"],
        combine_wire=profile["combine_wire"],
        routed=True,
        **mega_moe._weights(job, device),
    )


def mega_instance(profile, rank=0):
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

    return MegaMoEV2(**mega_arguments(profile, rank))


def mega_context():
    from aiter.aot.flydsl import mega_moe

    return mega_moe._fake_shmem(torch.device("cuda", 0))


def capture(name, m0, out):
    from aiter.ops.flydsl import call_warm_up

    # The device the case simulates (a replay process has none).
    call_warm_up._device_info = lambda: (("arch", ARCH), ("cu_num", CU), ("name", NAME))
    if name.startswith("mega_"):
        from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

        with dry_run(ARCH, CU, name=NAME), mega_context():
            calls = [(MegaMoEV2, (), mega_arguments(MEGA[name]))]
            signatures = call_warm_up.signatures_of(calls)
    else:
        with dry_run(
            ARCH, CU, name=NAME, python_ops=True
        ), moe._without_device_queries():
            fn, kw = scenario(name, m0)
            signatures = call_warm_up.signatures_of([(fn, (), kw)])
    assert signatures, "the call reaches no entry"
    sig = signatures[0]
    with open(out, "w") as f:
        json.dump(sig.to_json(), f)
    print("CAPTURED", sig.describe()[:3000])


def on_disk():
    root = aot_cache.cache_root()
    return {
        p.name.split("-")[0]
        for p in root.rglob("*.json")
        if p.with_suffix(".o").exists()
    }


def check(name, out, ms):
    from aiter.aot.flydsl import call_replay
    from aiter.aot.flydsl.replay import requested_kernels

    moe._load_host_helpers(ARCH, CU)
    have = on_disk()
    rows = []
    totals = {
        "calls": 0,
        "hit": 0,
        "miss": 0,
        "refused": 0,
        "error": 0,
        "missing_entries": 0,
    }
    for m in ms:
        verdict, info, missing = "hit", "", []
        try:
            with requested_kernels() as kernels, aot_cache.requested_entries() as entries:
                if name.startswith("mega_"):
                    kw = MEGA[name]
                    with dry_run(ARCH, CU, name=NAME), mega_context():
                        inst = mega_instance(kw, rank=1)
                        inst.preload_aot_bundles()
                        inst.quantize(
                            torch.empty(
                                (2, kw["model_dim"]),
                                dtype=torch.bfloat16,
                                device="cuda",
                            )
                        )
                else:
                    with dry_run(
                        ARCH, CU, name=NAME, python_ops=True
                    ), moe._without_device_queries():
                        fn, kw = scenario(name, m)
                        fn(**kw)
            missing = sorted(f"{n}:{d[:12]}" for n, d in entries if d not in have)
            if missing:
                verdict, info = "miss", " ".join(missing)
            info = info or f"{len(entries)} entries, {len(kernels)} JIT kernels"
        except Exception as e:  # noqa: BLE001
            # The runtime refuses this M (a kernel's row bound), or runs it
            # on another backend, which a dry run does not carry out; or
            # the dry run itself failed.
            failed = call_replay._verdict(e) == call_replay._FAILED
            verdict, info = (
                "error" if failed else "refused"
            ), f"{type(e).__name__}: {str(e)[:300]}"
        totals["calls"] += 1
        totals[verdict] += 1
        totals["missing_entries"] += len(missing)
        rows.append({"m": m, "verdict": verdict, "info": info})
        if name.startswith("mega_"):
            break  # an instance has no M
    json.dump(
        {"totals": totals, "rows": rows, "on_disk": len(have)}, open(out, "w"), indent=1
    )
    print("CHECK", name, json.dumps(totals), "on disk", len(have))
    for r in rows:
        if r["verdict"] != "hit":
            print("  ", r)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "capture":
        capture(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif cmd == "check":
        ms = [int(v) for v in sys.argv[4:]] or DEFAULT_MS
        if not sys.argv[4:] and sys.argv[2].startswith("gemm_"):
            # A GEMM picks its kernel by tile counts on some archs: also at
            # token counts no list of round ones holds.
            import random

            ms = sorted({*ms, *random.Random(0).sample(range(1, 70000), 300)})
        check(sys.argv[2], sys.argv[3], ms)
    else:
        raise SystemExit(cmd)
