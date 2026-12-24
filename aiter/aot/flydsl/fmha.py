# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Replay dense, packed varlen and paged batch prefill through their FlyDSL
forward wrappers. The wrappers select the same tiles and split counts as at
runtime. The CLI uses fake tensors, warmup() preloads the current GPU worker.
"""

import argparse
import os

from aiter.aot.flydsl import replay as _replay
from aiter.aot.flydsl.sources import WARM_UP_MODULES

LABEL = "FMHA"
DEFAULT_CSVS: list[str] = []
AOT_ARCHS = {"gfx942": 304, "gfx950": 256}
SHAPES_ENV = WARM_UP_MODULES["fmha"]["shapes_env"]
# Per-rank GQA examples, including the short-query split-KV cases on gfx942.
DEFAULT_SHAPES = (
    "dense:1:8:2:128:128:8:8",
    "dense:1:8:2:128:128:64:64",
    "dense:1:8:2:128:128:512:512",
    "dense:1:8:2:128:128:4096:4096",
    "varlen:1:8:2:64:64:8:8",
    "varlen:1:8:2:64:64:512:512",
    "varlen:1:8:2:64:64:4096:4096",
    "prefill:1:8:2:128:128:8:512",
    "prefill:1:8:2:128:128:8:4097",
    "prefill:1:8:2:128:128:512:512",
    "prefill:1:8:2:128:128:4096:4096",
)
_FORMAT = "{dense,varlen,prefill}:B:H:Hkv:D:Dv:Q:KV[:page_size]"


def parse_shape(spec: str) -> dict:
    op, *fields = spec.split(":")
    if op not in ("dense", "varlen", "prefill") or not (
        len(fields) == 7 or (op == "prefill" and len(fields) == 8)
    ):
        raise ValueError(f"expected {_FORMAT}, got {spec!r}")
    b, h, hk, d, dv, q, k, page = map(
        int, fields if len(fields) == 8 else fields + ["1"]
    )
    if min(b, h, hk, d, dv, q, k, page) < 1 or h % hk:
        raise ValueError(f"expected positive sizes and H divisible by Hkv: {spec}")
    return {
        "op": op,
        "batch": b,
        "h": h,
        "hk": hk,
        "d": d,
        "dv": dv,
        "q": q,
        "k": k,
        "page": page,
    }


def _shapes(shapes):
    if isinstance(shapes, str):
        shapes = shapes.split()
    specs = shapes or os.getenv(SHAPES_ENV, "").split() or DEFAULT_SHAPES
    return [parse_shape(spec) for spec in dict.fromkeys(specs)]


def collect_jobs(_csv_paths: list[str], args: argparse.Namespace | None) -> list:
    return [
        dict(
            kernel_name=f"fmha_{shape['op']}",
            gfx=arch,
            cu_num=getattr(args, "cu_num", None) or cu,
            dtype=getattr(args, "dtype", "bf16"),
            causal=not getattr(args, "non_causal", False),
            return_lse=getattr(args, "return_lse", False),
            **shape,
        )
        for shape in _shapes(getattr(args, "shape", None))
        for arch, cu in AOT_ARCHS.items()
    ]


def describe(job: dict) -> str:
    return (
        "{op} {dtype} B={batch} H={h}/{hk} D={d}/{dv} Q={q} KV={k} "
        "page={page} causal={causal} lse={return_lse}"
    ).format(**job)


def replay(job: dict) -> None:
    import torch

    from aiter.ops.flydsl import fmha_kernels as fmha

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[job["dtype"]]
    op, b, h, hk = job["op"], job["batch"], job["h"], job["hk"]
    d, dv, sq, sk, page = job["d"], job["dv"], job["q"], job["k"], job["page"]

    def empty(*shape, dtype=dtype):
        return torch.empty(shape, device="cuda", dtype=dtype)

    def indices(n):
        return empty(n, dtype=torch.int32)

    kwargs = {
        "softmax_scale": d**-0.5,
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
        result = fmha.flydsl_mha_varlen_fwd(
            empty(b * sq, h, d),
            empty(b * sk, hk, d),
            empty(b * sk, hk, dv),
            indices(b + 1),
            indices(b + 1),
            sq,
            sk,
            strict=True,
            **kwargs,
        )
    else:
        pages = b * ((sk + page - 1) // page)
        layout = (pages, page, hk) if page > 1 else (pages, hk)
        result = fmha.flydsl_mha_batch_prefill(
            empty(b * sq, h, d),
            empty(*layout, d),
            empty(*layout, dv),
            indices(b + 1),
            indices(b + 1),
            indices(pages),
            sq,
            sk,
            kv_last_page_lens=indices(b) if page > 1 else None,
            **kwargs,
        )
    if result is None:
        raise ValueError(f"no FlyDSL launch for {describe(job)}")


def warmup(shapes=None, *, dtype="bf16", causal=True, return_lse=False):
    """Preload on the current CUDA device before serving or graph capture.
    Uses temporary buffers for one shape at a time. No attention kernel runs.
    """
    from aiter.ops.flydsl.kernels.tensor_shim import preload_launches

    with preload_launches():
        for shape in _shapes(shapes):
            replay(dict(**shape, dtype=dtype, causal=causal, return_lse=return_lse))


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--shape", action="append", metavar=_FORMAT, help="repeat per shape"
    )
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--non-causal", action="store_true")
    parser.add_argument("--return-lse", action="store_true")


def main() -> None:
    _replay.main("aiter.aot.flydsl.fmha", "Prebuild FlyDSL attention forward kernels")


if __name__ == "__main__":
    main()
