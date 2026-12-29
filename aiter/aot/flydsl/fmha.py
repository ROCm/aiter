# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Replay dense, packed varlen and paged batch prefill through their FlyDSL
forward wrappers. The wrappers select the same tiles and split counts as at
runtime. The CLI uses fake tensors, warmup() preloads the current GPU worker.
"""

import argparse
import os
from functools import partial

from aiter.aot.flydsl import replay as _replay
from aiter.aot.flydsl.fmha_models import model_shapes, shape_from_lengths
from aiter.aot.flydsl.sources import WARM_UP_MODULES

LABEL = "FMHA"
DEFAULT_CSVS: list[str] = []
AOT_ARCHS = {"gfx942": 304, "gfx950": 256}
SHAPES_ENV = WARM_UP_MODULES["fmha"]["shapes_env"]
# Per-rank GQA examples, including the short-query split-KV cases on gfx942.
DEFAULT_SHAPES = (
    "dense:1:8:2:128:128:1:512",
    "dense:1:8:2:128:128:8:8",
    "dense:1:8:2:128:128:64:64",
    "dense:1:8:2:128:128:512:512",
    "dense:1:8:2:128:128:4096:4096",
    "varlen:1:8:2:64:64:1:512",
    "varlen:1:8:2:64:64:8:8",
    "varlen:1:8:2:64:64:512:512",
    "varlen:1:8:2:64:64:4096:4096",
    "prefill:1:8:2:128:128:1:128",
    "prefill:1:8:2:128:128:1:512",
    "prefill:1:8:2:128:128:1:4096",
    "prefill:32:8:2:128:128:1:4096",
    "prefill:1:8:2:128:128:8:512",
    "prefill:1:8:2:128:128:8:4097",
    "prefill:1:8:2:128:128:512:512",
    "prefill:1:8:2:128:128:4096:4096",
)
_FORMAT = "{dense,varlen,packed,prefill,vllm}:B:H:Hkv:D:Dv:Q:KV[:page_size]"
_SUITES = ("models", "examples", "deterministic", "all")


def parse_shape(spec: str) -> dict:
    op, *fields = spec.split(":")
    paged = op in ("prefill", "vllm")
    if (not paged and op not in ("dense", "varlen", "packed")) or not (
        len(fields) == 7 or (paged and len(fields) == 8)
    ):
        raise ValueError(f"expected {_FORMAT}, got {spec!r}")

    def lengths(x):
        return tuple(map(int, x.split(","))) if "," in x else int(x)

    return shape_from_lengths(
        op,
        *map(int, fields[:5]),
        lengths(fields[5]),
        lengths(fields[6]),
        int(fields[7]) if len(fields) == 8 else 1,
    )


def _shapes(shapes, dtype, causal, return_lse, suite=None):
    if isinstance(shapes, str):
        shapes = shapes.split()
    if suite is not None and (suite not in _SUITES or shapes):
        raise ValueError("choose shapes or a known suite")
    specs = shapes or (os.getenv(SHAPES_ENV, "").split() if not suite else [])
    if not specs and suite is None and dtype == "bf16" and causal and not return_lse:
        suite = "all"
    if suite in (None, "examples", "all"):
        for spec in dict.fromkeys(specs or DEFAULT_SHAPES):
            shape = parse_shape(spec)
            if dtype == "fp8" and shape["op"] != "prefill":
                if specs:
                    raise ValueError("fp8 replay requires prefill or vllm")
                continue
            yield dict(shape, dtype=dtype, causal=causal, return_lse=return_lse)
    if suite in ("models", "all"):
        yield from model_shapes()
    if suite in ("models", "deterministic", "all"):
        # North Mini Code TP1 cached-prefix prefill (#10060). The fixed
        # kernel takes both window bounds and sequence lengths at launch.
        shape = parse_shape("varlen:9:32:4:128:128:64:16384")
        for lse in (False, True):
            yield dict(
                shape,
                dtype="bf16",
                causal=True,
                window_size=(4095, 0),
                batch_invariant=True,
                return_lse=lse,
            )


def _jobs(shapes, arch, cu, expand):
    expanded = set()
    for shape in shapes:
        invariant = shape.get("batch_invariant", False)
        if invariant and arch != "gfx942":
            continue
        job = dict(shape, kernel_name=f"fmha_{shape['op']}", gfx=arch, cu_num=cu)
        yield job
        if expand and not invariant:
            # A suite may repeat the same layout for many different lengths.
            layout = frozenset(
                (key, value)
                for key, value in shape.items()
                if key not in ("batch", "q", "k", "total_q", "total_k", "pages")
            )
            if layout not in expanded:
                expanded.add(layout)
                yield from _expanded(job, cu)


def collect_jobs(_csv_paths: list[str], args: argparse.Namespace | None) -> list:
    shapes = list(
        _shapes(
            getattr(args, "shape", None),
            getattr(args, "dtype", "bf16"),
            not getattr(args, "non_causal", False),
            getattr(args, "return_lse", False),
            getattr(args, "suite", None),
        )
    )
    return [
        job
        for arch, cu in AOT_ARCHS.items()
        for job in _jobs(
            shapes,
            arch,
            getattr(args, "cu_num", None) or cu,
            getattr(args, "expand", False),
        )
    ]


def describe(job: dict) -> str:
    return (
        "{op} {dtype} B={batch} H={h}/{hk} D={d}/{dv} Q={q} KV={k} "
        "page={page} causal={causal} lse={return_lse}"
    ).format(**job) + (" deterministic" if job.get("batch_invariant") else "")


def prepare(jobs):
    """Name the objects before forking, so each key needs only one worker."""
    from .aot_cache import requested_entries
    from .dry_run import dry_run

    if len(jobs) < 2:
        return
    seen, unique = set(), []
    with dry_run(jobs[0]["gfx"], jobs[0]["cu_num"], python_ops=True):
        for job in jobs:
            with requested_entries() as entries:
                replay(job)
            if not entries or entries - seen:
                unique.append(job)
                seen.update(entries)
    print(f"[aiter] FMHA: {len(jobs)} workloads, {len(seen)} unique AOT entries")
    jobs[:] = unique


def replay(job: dict) -> None:
    import torch

    from aiter.ops.flydsl import fmha_kernels as fmha

    fp8 = job["dtype"] == "fp8"
    if fp8:
        dtype = torch.float8_e4m3fnuz if job["gfx"] == "gfx942" else torch.float8_e4m3fn
    else:
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[job["dtype"]]
    op, b, h, hk = job["op"], job["batch"], job["h"], job["hk"]
    d, dv, sq, sk, page = job["d"], job["dv"], job["q"], job["k"], job["page"]
    tq, tk = job.get("total_q", b * sq), job.get("total_k", b * sk)

    def empty(*shape, dtype=dtype):
        return torch.empty(shape, device="cuda", dtype=dtype)

    def indices(*dims):
        return empty(*dims, dtype=torch.int32)

    kwargs = {
        "softmax_scale": job.get("softmax_scale", d**-0.5),
        "causal": job["causal"],
        "return_lse": job["return_lse"],
    }
    if op == "dense":
        result = fmha.flydsl_mha_fwd(
            empty(b, sq, h, d),
            empty(b, sk, hk, d),
            empty(b, sk, hk, dv),
            dropout_p=0.0,
            **kwargs,
        )
    elif op == "varlen":
        cu_q = indices(b + 1)
        if job.get("packed"):
            q, k, v = empty(tq, h + 2 * hk, d).split((h, hk, hk), dim=1)
            cu_k = cu_q
        else:
            q, k, v = empty(tq, h, d), empty(tk, hk, d), empty(tk, hk, dv)
            cu_k = indices(b + 1)
        result = fmha.flydsl_mha_varlen_fwd(
            q,
            k,
            v,
            cu_q,
            cu_k,
            sq,
            sk,
            strict=True,
            window_size=job.get("window_size", (-1, -1, 0)),
            batch_invariant=job.get("batch_invariant", False),
            **kwargs,
        )
    else:
        columns = -(-sk // page)
        pages = job.get("pages", b * columns)
        pool = pages
        if job.get("big_pool"):
            pool += (1 << 32) // (page * hk * d * dtype.itemsize)
        layout = (pool, page, hk) if page > 1 else (pool, hk)
        if fp8:
            kwargs.update(
                {f"{x}_descale": empty(1, dtype=torch.float32) for x in "qkv"}
            )
        if job.get("vllm"):
            ptr = ids = None
            kwargs.update(block_table=indices(b, columns), seqlen_k=indices(b))
        else:
            ptr, ids = indices(b + 1), indices(pages)
            if page > 1:
                kwargs["kv_last_page_lens"] = indices(b)
        result = fmha.flydsl_mha_batch_prefill(
            empty(tq, h, d),
            empty(*layout, d),
            empty(*layout, dv),
            indices(b + 1),
            ptr,
            ids,
            sq,
            sk,
            **kwargs,
        )
        # None here means ASM on gfx950. Leave selection to the wrapper.
        if result is None and job.get("gfx") == "gfx950":
            return
    if result is None:
        raise ValueError(f"no FlyDSL launch for {describe(job)}")


def _points(op, heads, cus, limit):
    """Sample dispatch boundaries for self-attention and cross-attention."""
    lengths = (
        1,
        2,
        64,
        65,
        128,
        256,
        512,
        768,
        1024,
        1536,
        2048,
        4096,
        8192,
        16384,
        limit,
    )
    large = -(-cus // heads)
    for n in lengths:
        if n <= limit:
            yield 1, n, n
            if op == "dense" and n > 1:
                # Aligned self-attention and tails use different pipelines.
                yield 1, n - 1, n - 1
    if op == "prefill":
        # Cover both sides of the small-grid threshold even for Q=1.
        for q in (1, 8):
            for k in (256, 512, 1024, limit):
                yield 1, q, k
            yield large, q, limit
    elif op == "varlen":
        # Split-KV uses powers of two up to 16, with 32/64/128-key tiles.
        for q in (1, 8):
            for k in (256, 512, 1024, 2048, 4096, 8192):
                yield 1, q, k
            yield large, q, 1024
        for n in (128, 2048, 4096, limit):
            if 4 <= n <= limit:
                mixed = (n, n // 2, n // 4)
                yield 3, mixed, mixed
        # D80 and D128 buffer tile selection depends on total rows.
        yield 512 * cus // (2048 * heads) + 1, 2048, 2048
        # Register tile and max-reduction policy change independently.
        for q in (128, 768, 1536, 2048):
            for k in (512, limit):
                yield 1, q, k
    else:
        # Aligned KV, a tail and the long reduction with a short query.
        for q in (1, 2, 64, 256, 4096):
            for k in (512, 513, 1024, 1025, limit, max(1, limit - 1)):
                yield 1, q, k
        for k in (512, 513, limit, max(1, limit - 1)):
            yield 2 * large, 256, k


def variants(signature, arch, cu_num):
    """Extra inference calls in the replay process, after the exact call."""
    from .call_signature import remake

    args = dict(signature.args)
    op = signature.entry.removeprefix("fmha_")
    q, k, v = (args[name] for name in "qkv")
    # Keep unusual features on exact-call replay. Do not warm a different
    # mask, dtype or scale when an unsupported model variant misses.
    if any(
        args.get(name) is not None
        for name in (
            "bias",
            "alibi_slopes",
            "sink_ptr",
            "cu_seqlens_q_padded",
            "cu_seqlens_k_padded",
            "kv_block_descale",
        )
    ) or any(
        remake(args.get(name))
        for name in (
            "batch_invariant",
            "dropout_p",
            "logits_soft_cap",
            "sink_size",
            "return_attn_probs",
            "fp32_output",
            "signed_scores",
        )
    ):
        return
    if op == "dense":
        if args["cu_seqlens_q"] is not None or args["cu_seqlens_kv"] is not None:
            return
        window = (remake(args["window_size_left"]), remake(args["window_size_right"]))
    else:
        window = remake(args["window_size"])
    if window not in ((-1, -1), (-1, -1, 0)):
        return

    dtype = {"torch.bfloat16": "bf16", "torch.float16": "fp16"}.get(q.dtype)
    if dtype is None:
        if op != "prefill" or not q.dtype.startswith("torch.float8_e4m3"):
            return
        dtype = "fp8"
    if op == "prefill" and len(k.shape) not in (3, 4):
        return
    if op == "varlen" and args["block_table"] is not None:
        return
    h, d = q.shape[-2:]
    hk, dv = v.shape[-2:]
    page = k.shape[1] if op == "prefill" and len(k.shape) == 4 else 1
    big_pool = op == "prefill" and k.shape[0] * page * hk * d >= 2**31
    packed = op == "varlen" and q.strides[0] == (h + 2 * hk) * d and d == dv
    scale = remake(args["softmax_scale"])
    job = {
        "op": op,
        "h": h,
        "hk": hk,
        "d": d,
        "dv": dv,
        "page": page,
        "gfx": arch,
        "dtype": dtype,
        "causal": args["causal"],
        "return_lse": args["return_lse"],
        "softmax_scale": d**-0.5 if scale is None else scale,
        "packed": packed,
        "vllm": args.get("block_table") is not None,
        "big_pool": big_pool,
    }
    for shape in _expanded(job, cu_num, signature.max_m):
        yield partial(replay, shape)


def _expanded(job, cu_num, max_m=32768):
    limit = min(max_m, 32768)
    op = "packed" if job["packed"] else "vllm" if job["vllm"] else job["op"]
    for b, sq, sk in dict.fromkeys(_points(job["op"], job["h"], cu_num, limit)):
        if job["packed"] and sq != sk:
            continue
        shape = shape_from_lengths(
            op, b, job["h"], job["hk"], job["d"], job["dv"], sq, sk, job["page"]
        )
        if max(shape["q"], shape["k"]) <= limit:
            yield job | shape


def warmup(
    shapes=None,
    *,
    dtype="bf16",
    causal=True,
    return_lse=False,
    suite=None,
    expand=False,
):
    """Preload the current worker without allocating real Q/K/V or launching."""
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    from aiter.aot.flydsl.call_warm_up import not_a_launch
    from aiter.jit.utils.chip_info import get_cu_num_device, get_gfx_runtime
    from aiter.ops.flydsl.kernels.tensor_shim import preload_launches

    class AlignedInputs(torch.overrides.TorchFunctionMode):
        # The wrappers check alignment, including offsets of packed views.
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is torch.Tensor.data_ptr:
                return args[0].storage_offset() * args[0].element_size()
            return func(*args, **(kwargs or {}))

    arch = get_gfx_runtime()
    cu = get_cu_num_device(torch.cuda.current_device()) if expand else None
    jobs = _jobs(_shapes(shapes, dtype, causal, return_lse, suite), arch, cu, expand)
    with not_a_launch(), preload_launches(), FakeTensorMode(), AlignedInputs():
        for job in jobs:
            replay(job)


def configure(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--shape", action="append", metavar=_FORMAT, help="repeat per shape"
    )
    group.add_argument(
        "--suite",
        choices=_SUITES,
        help="model workloads, examples, gfx942 deterministic varlen only, or all (default)",
    )
    parser.add_argument(
        "--expand",
        action="store_true",
        help="also replay the inference length grid up to 32K",
    )
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp8"), default="bf16")
    parser.add_argument("--non-causal", action="store_true")
    parser.add_argument("--return-lse", action="store_true")


def main() -> None:
    _replay.main("aiter.aot.flydsl.fmha", "Prebuild FlyDSL attention forward kernels")


if __name__ == "__main__":
    main()
