# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""GEMM2 with local FP8 shared down tasks and optional EP synchronization."""

import functools

import flydsl.compiler as flyc

from aiter.aot.flydsl.aot_cache import FlyDSLAotCache
from aiter.aot.flydsl.aot_launch import bind_aot

from .mxfp4_preshuffle_gfx1250_tdm import launch_gemm_a8w4_tdm, make_gemm2_launcher
from .shared_expert_gfx1250 import build_shared_task, shared_occupancy_for_routed


def _combine_sync(*args):
    # Only EP scatter needs mori. Standalone AOT imports must work without it.
    from .mega_moe_gfx1250.combine import combine_sync

    combine_sync(*args)


launch_shared_gemm2 = make_gemm2_launcher(
    build_shared_task=build_shared_task,
    shared_occupancy_for_routed=shared_occupancy_for_routed,
    combine_sync=_combine_sync,
)
launch_shared_gemm2.compile_hints = dict(launch_gemm_a8w4_tdm.compile_hints)
bind_aot(launch_shared_gemm2, FlyDSLAotCache("shared_gemm2_gfx1250"), ())


@functools.cache
def launch_shared_gemm2_ep():
    """Like routed EP, the shared EP variant embeds a process-local handle."""
    exe = flyc.jit(launch_shared_gemm2.func)
    exe.compile_hints = dict(launch_shared_gemm2.compile_hints)
    return exe
