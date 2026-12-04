# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The FlyDSL kernel of ``gemm_a16w16``: ``flydsl_hgemm`` and its policies.

One kernel whose instances are the names tuned GEMM files store in
``kernelName`` for ``libtype`` flydsl. A name carries the input and output
dtypes, the bias flag and the target arch as well as the tile, wave and
schedule knobs, so an instance is tied to the inputs it was named for.
"""

from __future__ import annotations

import contextlib
import functools
import types
from collections.abc import Iterator
from dataclasses import dataclass, fields
from typing import Any
from unittest import mock

import torch

import aiter.ops.flydsl.gemm_a16w16_policy as candidates
from aiter.catalog.ops.gemm_a16w16.api import (
    GemmA16W16_Input,
    GemmA16W16_Shape,
    b_is_preshuffled,
    gemm_a16w16_op,
)
from aiter.catalog.registry import DeviceInfo
from aiter.jit.utils.chip_info import get_lds_capacity_bytes
from aiter.ops.flydsl.gemm_kernels import (
    flydsl_hgemm,
    flydsl_hgemm_kernel_name,
    flydsl_hgemm_policy_runs_on,
    get_flydsl_hgemm_kernel_params,
)
from aiter.tuned_gemm import flydsl_gemm


@dataclass(frozen=True)
class FlyDslHgemmConfig:
    """A ``flydsl_hgemm`` kernel name, parsed.

    ``policy`` is ``ft`` or ``ht`` (the gfx950 or gfx1250 tile kernel, full or
    half tiles interleaved), ``sk`` (gfx950 skinny), ``bs`` (gfx950 band
    stream), or ``tdm``/``tdmi`` (gfx1250 TDM). The parser reads the legacy
    spellings ``hti``, ``tdma`` and ``tdmia`` as ``ht``, ``tdm`` and ``tdmi``.
    """

    names_identify_kernel = True

    dtype: str
    out_dtype: str
    has_bias: bool
    target_gfx: str
    policy: str
    block_m: int
    block_n: int
    block_k: int
    stages: int
    split_k: int
    m_waves: int
    n_waves: int
    k_waves: int
    group_m: int
    k_stagger: int = 0
    b_non_temporal: bool = False

    def to_str(self) -> str:
        config = {f.name: getattr(self, f.name) for f in fields(self)}
        config["use_half_tile_interleaved"] = self.policy == "ht"
        return flydsl_hgemm_kernel_name(
            dtype=self.dtype,
            out_dtype=self.out_dtype,
            config=config,
            has_bias=self.has_bias,
            target_gfx=self.target_gfx,
        )

    @classmethod
    def from_str(cls, name: str) -> FlyDslHgemmConfig:
        params = get_flydsl_hgemm_kernel_params(name)
        if params is None:
            raise ValueError(f"{name!r} is not a FlyDSL HGEMM kernel name")
        if params["use_half_tile_interleaved"]:
            params["policy"] = "ht"
        return cls(**{f.name: params[f.name] for f in fields(cls)})


_DTYPE_NAMES = {"torch.bfloat16": "bf16", "torch.float16": "fp16"}
_OUT_DTYPE_NAMES = {**_DTYPE_NAMES, "torch.float32": "fp32"}


def run_flydsl(x: GemmA16W16_Input, instance: FlyDslHgemmConfig) -> torch.Tensor:
    # What dispatch runs for a tuned row naming this kernel, bias and output
    # dtype handling included.
    n, k = x.B.shape
    result = flydsl_gemm(
        x.A.view(-1, k),
        x.B,
        0,
        x.bias,
        x.otype or x.A.dtype,
        bpreshuffle=b_is_preshuffled(x.B),
        config={"kernelName": instance.to_str()},
    )
    return result.view(*x.A.shape[:-1], n)


def flydsl_instances(
    shape: GemmA16W16_Shape, target: DeviceInfo
) -> Iterator[FlyDslHgemmConfig]:
    dtype = _DTYPE_NAMES.get(shape.dtype)
    out_dtype = _OUT_DTYPE_NAMES.get(shape.otype)
    if (
        dtype is None
        or out_dtype is None
        or shape.b_dtype != shape.dtype
        or shape.scaled
        or shape.output_scaled
        or not shape.a_rows_flatten
    ):
        return
    found = _tuning_candidates(
        shape.m, shape.n, shape.k, dtype, out_dtype, shape.bias, target
    )
    # Rarer policies first: the tests' evenly spaced sample of a long list
    # always takes its first instance, which then is not the common ft.
    for instance in sorted(found, key=lambda i: _POLICY_ORDER.index(i.policy)):
        if shape.b_preshuffled and not _reads_preshuffled_b(instance, shape):
            continue
        yield instance


_POLICY_ORDER = ("bs", "sk", "tdmi", "tdm", "ht", "ft")


def _reads_preshuffled_b(i: FlyDslHgemmConfig, shape: GemmA16W16_Shape) -> bool:
    """The (16, 16) bf16 shuffle is read on gfx950 by the skinny and the unsplit ft kernel."""
    if i.target_gfx != "gfx950" or i.dtype != "bf16" or shape.k % 32:
        return False
    if i.policy == "sk":
        return i.block_n % 16 == 0
    return i.policy == "ft" and i.split_k == i.k_waves == 1 and shape.n % 16 == 0


@functools.cache
def _tuning_candidates(
    m: int,
    n: int,
    k: int,
    dtype: str,
    out_dtype: str,
    has_bias: bool,
    target: DeviceInfo,
) -> tuple[FlyDslHgemmConfig, ...]:
    """The tuner's candidates for this GEMM on ``target``, as named instances."""
    torch_dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16}
    with _generator_sees(target):
        configs = candidates.get_flydsl_a16w16_configs(
            m,
            n,
            k,
            torch_dtypes[dtype],
            torch_dtypes.get(out_dtype, torch.float32),
            has_bias,
        )
    found = []
    for config in configs:
        policy = config.get("policy") or (
            "ht" if config["use_half_tile_interleaved"] else "ft"
        )
        if not flydsl_hgemm_policy_runs_on(policy, target.arch):
            continue
        instance = FlyDslHgemmConfig(
            dtype=dtype,
            out_dtype=out_dtype,
            has_bias=has_bias,
            target_gfx=target.arch,
            policy=policy,
            **{
                f.name: config[f.name]
                for f in fields(FlyDslHgemmConfig)
                if f.name in config and f.name != "policy"
            },
        )
        try:
            instance.to_str()
        except ValueError:
            continue
        found.append(instance)
    return tuple(found)


# The candidate generator reads the live device (its arch, CU count, threads
# per CU and LDS) instead of taking one, and available_instances answers for
# any device, on a machine with or without a GPU.
_THREADS_PER_CU = 2048
_WAVE_SIZE = {"gfx1250": 32, "gfx1250-strict": 32}


@contextlib.contextmanager
def _generator_sees(target: DeviceInfo) -> Iterator[None]:
    props = types.SimpleNamespace(
        multi_processor_count=target.cu_num,
        max_threads_per_multi_processor=_THREADS_PER_CU,
        warp_size=_WAVE_SIZE.get(target.arch, 64),
    )
    with (
        mock.patch.object(candidates, "get_gfx_runtime", lambda: target.arch),
        mock.patch.object(
            candidates,
            "get_lds_capacity_bytes",
            lambda gfx=None: get_lds_capacity_bytes(gfx or target.arch),
        ),
        mock.patch.object(candidates, "torch", _TorchOn(props)),
    ):
        yield


class _TorchOn:
    """``torch`` as the generator module sees it, with ``props`` as the current device."""

    def __init__(self, props: Any) -> None:
        self.cuda = types.SimpleNamespace(
            get_device_properties=lambda *_: props, current_device=lambda: 0
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(torch, name)


gemm_a16w16_op.register_kernel(
    flydsl_hgemm,
    run_flydsl,
    backend="flydsl",
    instance_type=FlyDslHgemmConfig,
    available_instances=flydsl_instances,
)
