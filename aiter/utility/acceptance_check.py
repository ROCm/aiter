# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Run the acceptance rule on a GEMM output and on the must-catch faults.

Two commands. Both print one JSON object per line. The last line is a summary
with ``kernel_passed`` and ``faults_missed``.

    python -m aiter.utility.acceptance_check selftest
    python -m aiter.utility.acceptance_check flydsl NAME M N K

``selftest`` needs no GPU. It checks a correct fp32-partials kernel and each
fault on emulated data. ``flydsl`` runs a FlyDSL A16W16 kernel by its tuned name
on the GPU, with the terms that the kernel declares, and judges its output and
the same faults applied to that output. ``--scale element`` uses ``|A| @ |B|.T``
per element. The default is its tensor-wide maximum.

Exit code: 0 if the kernel passes and every fault is rejected. 1 if the kernel
is rejected, or if a kernel with ``bf16_roundings`` 0 lets a fault pass. 2 for
a bad kernel name. 3 for a kernel with no declared terms. 4 if a kernel with
``bf16_roundings`` above 0 passes and lets a fault pass. Code 4 is the limit of
the tolerated exception: the count is as large as the fault.

The must-catch faults. The list was fixed before any bound was chosen.

* ``zeroed row``: the row with the smallest norm of ``ref`` is set to 0.
* ``dropped K slice``: the product of the last 64 columns of K is missing.
* ``block x1.5``: the output columns of one N/64 block are multiplied by 1.5.
* ``scale 2%``: the whole output is multiplied by 1.02.
* ``bf16 accumulator over K``: the sum over K rounds to bf16 after every 64 columns.
* ``one element x1.1``: the element with the median ``|ref|`` is multiplied by 1.1.
"""

import argparse
import json
import sys

import torch

from aiter.utility.acceptance import (
    U_OUT,
    UnmeasuredAcceptanceTerms,
    Verdict,
    accept,
)

K_SLICE = 64
FAULT_NAMES = (
    "zeroed row",
    "dropped K slice",
    "block x1.5",
    "scale 2%",
    "bf16 accumulator over K",
    "one element x1.1",
)


def make_faults(a, b, ref, out) -> dict:
    """The must-catch faults, applied to ``out`` (a correct kernel output)."""
    m, n = out.shape
    k = a.shape[1]
    f32 = out.float()
    faults = {}

    o = out.clone()
    o[ref.norm(dim=1).argmin()] = 0
    faults["zeroed row"] = o

    part = a[:, k - K_SLICE :] @ b[:, k - K_SLICE :].T
    faults["dropped K slice"] = (f32 - part).to(out.dtype)

    width = max(n // 64, 1)
    o = f32.clone()
    o[:, 5 * width : 6 * width] *= 1.5
    faults["block x1.5"] = o.to(out.dtype)

    faults["scale 2%"] = (f32 * 1.02).to(out.dtype)

    acc = torch.zeros(m, n, device=out.device)
    for i in range(0, k, K_SLICE):
        acc = (acc + a[:, i : i + K_SLICE] @ b[:, i : i + K_SLICE].T).bfloat16().float()
    faults["bf16 accumulator over K"] = acc.to(out.dtype)

    mid = (ref.abs().flatten() - ref.abs().median()).abs().argmin()
    o = f32.flatten().clone()
    o[mid] *= 1.1
    faults["one element x1.1"] = o.reshape(m, n).to(out.dtype)
    return faults


def check_gemm(a, b, out, *, bf16_roundings=0, acc_floor=0.0, scale="max") -> list:
    """Judge ``out`` and the faults. ``a`` and ``b`` are float32, ``b`` is [N, K]."""
    u_out = U_OUT[out.dtype]
    ad, bd = a.double(), b.double()
    ref = (ad @ bd.T).float()
    mag = (ad.abs() @ bd.abs().T).float()
    scale_t = mag.max() if scale == "max" else mag
    kw = {
        "u_out": u_out,
        "depth": a.shape[1],
        "bf16_roundings": bf16_roundings,
        "acc_floor": acc_floor,
    }
    rows = []
    cases = [("kernel", out)] + list(make_faults(a, b, ref, out).items())
    for name, tensor in cases:
        v: Verdict = accept(tensor, ref, scale_t, **kw)
        rows.append({"case": name, "fault": name != "kernel", **v.to_dict()})
    return rows


def _emit(rows: list, extra: dict, bf16_roundings: int = 0) -> int:
    for r in rows:
        print(json.dumps({**extra, **r}))
    kernel_passed = rows[0]["passed"]
    missed = [r["case"] for r in rows if r["fault"] and r["passed"]]
    print(
        json.dumps(
            {
                **extra,
                "summary": True,
                "kernel_passed": kernel_passed,
                "faults_missed": missed,
                "bf16_roundings": bf16_roundings,
            }
        )
    )
    if not kernel_passed or (missed and bf16_roundings == 0):
        return 1
    return 4 if missed else 0


def selftest(args) -> int:
    code = 0
    for k in (1024, 8192, 28672):
        g = torch.Generator().manual_seed(1)
        a = torch.randn(64, k, generator=g).bfloat16().float()
        b = torch.randn(128, k, generator=g).bfloat16().float()
        out = (a.double() @ b.double().T).float().bfloat16()
        code |= _emit(
            check_gemm(a, b, out, scale=args.scale),
            {"mode": "selftest", "m": 64, "n": 128, "k": k},
        )
    return code


def flydsl(args) -> int:
    from aiter.ops.flydsl import gemm_kernels as gk
    from aiter.ops.flydsl.acceptance_terms import hgemm_bf16_roundings

    params = gk.get_flydsl_hgemm_kernel_params(args.name)
    if params is None:
        print(
            json.dumps({"error": "not a FlyDSL hgemm kernel name", "name": args.name})
        )
        return 2
    try:
        count = hgemm_bf16_roundings(params)
    except UnmeasuredAcceptanceTerms as e:
        print(
            json.dumps(
                {"error": "unmeasured", "kernel": e.kernel, "missing": e.missing}
            )
        )
        return 3
    policy = params["policy"]
    if policy in ("ft", "ht", "hti"):
        policy = "ht" if params["use_half_tile_interleaved"] else "ft"
    torch.manual_seed(0)
    a = torch.randn(args.m, args.k, device="cuda").bfloat16()
    b = torch.randn(args.n, args.k, device="cuda").bfloat16()
    out_dtype = torch.bfloat16 if params["out_dtype"] == "bf16" else torch.float32
    skinny = policy in (gk.SKINNY_POLICY, gk.RING_POLICY, gk.RING_SPLITK_POLICY)
    out = gk.flydsl_hgemm(
        a,
        b,
        block_m=params["block_m"],
        block_n=params["block_n"],
        block_k=params["block_k"],
        split_k=params["split_k"],
        m_waves=params["m_waves"],
        n_waves=params["n_waves"],
        k_waves=params["k_waves"],
        stages=params["stages"],
        group_m=params["group_m"],
        k_stagger=params["k_stagger"],
        b_non_temporal=params["b_non_temporal"],
        policy=policy,
        out_dtype=None if skinny else out_dtype,
    )
    torch.cuda.synchronize()
    rows = check_gemm(a.float(), b.float(), out, bf16_roundings=count, scale=args.scale)
    return _emit(
        rows,
        {"mode": "flydsl", "name": args.name, "m": args.m, "n": args.n, "k": args.k},
        count,
    )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("selftest")
    s.add_argument("--scale", choices=("max", "element"), default="max")
    s.set_defaults(fn=selftest)
    f = sub.add_parser("flydsl")
    f.add_argument("name")
    f.add_argument("m", type=int)
    f.add_argument("n", type=int)
    f.add_argument("k", type=int)
    f.add_argument("--scale", choices=("max", "element"), default="max")
    f.set_defaults(fn=flydsl)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
