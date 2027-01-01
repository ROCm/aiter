# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""GPU-event benchmark for the gfx1201 paged and dense forward kernels.

After installing the AITER wheel from this revision, run
`python3 op_tests/op_benchmarks/hip/bench_attention_fwd_gfx1201.py` on an idle
gfx1201. Prints milliseconds per call and HIP speedups. No profiler is needed.
Use --flydsl to also compare the optional dense FlyDSL backend.

To run correctness and dispatch tests instead of timing, from the repository root:
    python3 -m pytest -q op_tests/test_unified_attention.py::TestGfx1201PagedPrefill
    python3 -m pytest -q op_tests/test_mha.py::TestGfx1201DenseForward
Two visible GPUs are needed for the cross-device rejection cases.
"""

import argparse
import importlib.util
import json
import math
import statistics
import sys
import tempfile
from pathlib import Path

import torch

PAGED = {
    f"p-{qd}-{kv}-{prefix}-{sq}": (1, 80, 8, sq, prefix + sq, True, qd, kv)
    for qd, kv in [("bf16", "bf16"), ("bf16", "int8"), ("int8", "int8")]
    for prefix, sq in [(0, 10240), (5120, 5120), (0, 32768)]
}
DENSE = {
    f"d-{b}-{h}-{s}-{'c' if causal else 'n'}": (b, h, h, s, s, causal, "bf16", "bf16")
    for b, h, s in [(12, 5, 11776), (7, 40, 3600)]
    for causal in [True, False]
}
CASES = {**PAGED, **DENSE}


def build_case(name, use_flydsl):
    b, hq, hk, sq, sk, causal, qd, kv = CASES[name]
    device = "cuda"
    torch.manual_seed(0)

    def rand(shape, dtype):
        if dtype == "int8":
            return torch.randint(-32, 32, shape, dtype=torch.int8, device=device)
        return torch.randn(shape, dtype=torch.bfloat16, device=device)

    q = rand((b * sq, hq, 128), qd)
    if name in DENSE:
        from aiter.ops.flash_attn_fwd_gfx1201 import flash_attn_fwd_gfx1201
        from aiter.ops.triton.attention.mha_v3 import _flash_attn_forward

        q = q.view(b, sq, hq, 128)
        k = rand((b, hk, sk, 128), kv).transpose(1, 2)
        v = rand((b, hk, sk, 128), kv).transpose(1, 2)

        def fa3():
            return _flash_attn_forward(q, k, v, 128**-0.5, causal)

        steps = {
            "triton": fa3,
            "hip": lambda: flash_attn_fwd_gfx1201(q, k, v, causal=causal),
        }
        if use_flydsl:
            from aiter.ops.flydsl import flydsl_flash_attn_func

            steps["flydsl"] = lambda: (flydsl_flash_attn_func(q, k, v, causal), None)
        return steps, (q, k, v)

    from aiter.ops.paged_prefill_gfx1201 import paged_prefill_gfx1201
    from aiter.ops.triton.attention.unified_attention import unified_attention

    pages = math.ceil(sk / 512)
    k = rand((pages, hk, 512, 128), kv)
    v = rand((pages, hk, 512, 128), kv)
    ks, vs = (torch.ones(hk, 128, device=device) for _ in range(2))
    cu = torch.tensor([0, sq], dtype=torch.int32, device=device)
    lens = torch.tensor([sk], dtype=torch.int32, device=device)
    table = torch.arange(pages, dtype=torch.int32, device=device)[None]

    def dequant():
        qq = (q * 0.035).bfloat16() if qd == "int8" else q
        kk = (k * ks[None, :, None, :]).bfloat16() if kv == "int8" else k
        vv = (v * vs[None, :, None, :]).bfloat16() if kv == "int8" else v
        return qq, kk.transpose(1, 2), vv.transpose(1, 2)

    def triton():
        qq, kk, vv = dequant()
        out = torch.empty_like(qq)
        unified_attention(
            q=qq,
            k=kk,
            v=vv,
            out=out,
            cu_seqlens_q=cu,
            max_seqlen_q=sq,
            seqused_k=lens,
            max_seqlen_k=sk,
            softmax_scale=128**-0.5,
            causal=True,
            window_size=(-1, -1),
            block_table=table,
            softcap=0.0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
        )
        return out, None

    def hip():
        out = paged_prefill_gfx1201(
            q,
            k.transpose(1, 2),
            v.transpose(1, 2),
            cu,
            lens,
            table,
            q_scale=0.035 if qd == "int8" else None,
            k_scale=ks if kv == "int8" else None,
            v_scale=vs if kv == "int8" else None,
        )
        return out, None

    qq, kk, vv = dequant()
    return {"triton": triton, "hip": hip}, (
        qq.unsqueeze(0),
        kk.reshape(1, -1, hk, 128),
        vv.reshape(1, -1, hk, 128),
    )


def validate(name, steps, qkv):
    b, hq, hk, sq, sk, causal, qd, kv = CASES[name]
    q, k, v = qkv
    atol, rtol = (0.01, 0.01) if name in DENSE else (0.015, 0.01)
    if "int8" in (qd, kv):
        atol = rtol = 0.15
    outputs = {}
    for backend, step in steps.items():
        out, lse = step()
        assert out.shape == (q.shape if name in DENSE else q.shape[1:])
        assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()
        if name in DENSE and backend != "flydsl":
            assert lse is not None
            assert lse.shape == (b, hq, sq) and lse.dtype == torch.float32
            assert torch.isfinite(lse).all()
        outputs[backend] = out.view_as(q), lse
    stats = {key: torch.zeros(3, device=q.device) for key in outputs}
    cols = torch.arange(sk, device=q.device)
    for bi in range(b):
        for h in range(hq):
            kh, vh = (x[bi, :, h // (hq // hk)].float() for x in (k, v))
            for i in range(0, sq, 1024):
                sl = slice(i, min(i + 1024, sq))
                logits = (q[bi, sl, h].float() @ kh.T) * 128**-0.5
                if causal:
                    pos = torch.arange(i, sl.stop, device=q.device) + sk - sq
                    logits.masked_fill_(cols[None, :] > pos[:, None], -torch.inf)
                ref = (logits.softmax(-1) @ vh).bfloat16().float()
                ref_lse = logits.logsumexp(-1) if name in DENSE else None
                for backend, (out, lse) in outputs.items():
                    d = (out[bi, sl, h].float() - ref).abs()
                    st = stats[backend]
                    st[0] = torch.maximum(st[0], d.max())
                    st[1] += (d > atol + rtol * ref.abs()).sum()
                    if lse is not None:
                        st[2] = torch.maximum(
                            st[2], (lse[bi, h, sl] - ref_lse).abs().max()
                        )
    checks = {}
    for key, values in stats.items():
        max_abs, mismatches, lse_error = values.tolist()
        checks[key] = {"max_abs": max_abs, "mismatches": int(mismatches)}
        if outputs[key][1] is not None:
            checks[key]["max_lse_abs"] = lse_error
    return checks


def time_us(step, warmup, iters):
    for _ in range(warmup):
        step()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(iters):
        step()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / iters


def bench_case(name, args):
    steps, qkv = build_case(name, args.flydsl)
    checks = validate(name, steps, qkv)
    if any(
        v["mismatches"] or ("max_lse_abs" in v and not v["max_lse_abs"] <= 0.01)
        for v in checks.values()
    ):
        raise RuntimeError(f"{name}: reference check failed: {checks}")
    del qkv
    rounds = {b: [] for b in steps}
    for b in (*steps, *reversed(steps)):
        rounds[b].append(time_us(steps[b], args.warmup, args.iters))
    return {b: statistics.mean(times) for b, times in rounds.items()}, checks


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path, help="also save per-case event timings and reference checks"
    )
    p.add_argument("--case", choices=CASES, action="append")
    p.add_argument("--flydsl", action="store_true")
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--iters", type=int, default=100)
    args = p.parse_args()
    if args.warmup < 0 or args.iters < 1:
        p.error("warmup must be nonnegative and iters must be positive")
    cases = args.case or list(CASES)
    if (
        args.flydsl
        and any(c in DENSE for c in cases)
        and importlib.util.find_spec("flydsl") is None
    ):
        p.error(
            "--flydsl requires the optional flydsl package; omit the flag for HIP vs. Triton"
        )
    if not torch.version.hip or not torch.cuda.is_available():
        p.error("this benchmark requires a visible gfx1201 ROCm GPU")
    pkg = importlib.util.find_spec("aiter")
    if pkg is None:
        p.error(
            f"install the AITER wheel built from this revision into {sys.executable}"
        )
    from aiter.jit.utils.chip_info import get_gfx_runtime_for_device

    arch = get_gfx_runtime_for_device()
    if arch != "gfx1201":
        p.error(f"expected gfx1201, got {arch}")
    torch.set_float32_matmul_precision("highest")
    print(
        f"AITER: {pkg.origin}\n{torch.cuda.get_device_name()}: GPU event timing "
        f"({args.warmup} warmups, {args.iters} timed calls per round)",
        flush=True,
    )
    if args.out is not None:
        if any((args.out / c).exists() for c in cases):
            args.out = Path(tempfile.mkdtemp(prefix="run-", dir=args.out))
        print(f"Results: {args.out.resolve()}", flush=True)
    ratios = {}
    for name in cases:
        try:
            means, checks = bench_case(name, args)
        except ModuleNotFoundError as exc:
            if exc.name not in {
                "aiter.ops.flash_attn_fwd_gfx1201",
                "aiter.ops.paged_prefill_gfx1201",
            }:
                raise
            p.error(
                f"{pkg.origin} lacks {exc.name}; install the wheel built from this revision"
            )
        if args.out is not None:
            dest = args.out / name
            dest.mkdir(parents=True, exist_ok=False)
            (dest / "mean_us.json").write_text(json.dumps(means))
            (dest / "accuracy.json").write_text(json.dumps(checks))
        print(
            f"{name}: "
            + ", ".join(f"{b} {us / 1000:.2f} ms" for b, us in means.items()),
            flush=True,
        )
        family = "paged" if name in PAGED else "dense"
        for backend, us in means.items():
            if backend != "hip":
                ratios.setdefault((family, backend), []).append(us / means["hip"])
    for (family, backend), values in ratios.items():
        print(
            f"{family}: HIP vs {backend}: {statistics.geometric_mean(values):.3f}x geomean ({len(values)} cases)"
        )


if __name__ == "__main__":
    main()
