# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Opt-in gfx1250 TP4 decode, with replicated tokens and an implicit shared expert.

This interface takes pre-shuffled weights, unlike the gfx950 MegaMoeTP API.
Use one instance per layer and serialize its calls on one stream. Warm each
token bucket before graph capture. Captured graphs borrow the workspace and
weights; discard them before replacing the layer.
"""

from functools import cache

import torch
import torch.distributed as dist

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.aot.flydsl.call_warm_up import HOST_CONTEXT, replayed_instance
from aiter.jit.utils.chip_info import get_cu_num_device, get_gfx_runtime

from .kernels.mega_moe_tp_1250 import kernel, weights
from .kernels.mega_moe_tp_1250 import schedule as s
from .kernels.tensor_shim import (
    _preload_compiled,
    _run_compiled,
    current_stream_arg,
    ptr_arg,
)

__all__ = ["MegaMoeTP1250"]


def _check(t, device, dtype, shape, name):
    if (
        not isinstance(t, torch.Tensor)
        or t.device != device
        or t.dtype != dtype
        or tuple(t.shape) != shape
        or not t.is_contiguous()
        or t.data_ptr() % 16
    ):
        raise ValueError(
            f"{name}: expected contiguous, 16-byte aligned {dtype} {shape} on {device}"
        )


def _check_weights(group, device, shared):
    experts, pack = (1, 1) if shared else (s.EXPERTS, 2)
    h, i = s.HIDDEN, s.INTER
    shapes = (
        (experts, 2 * i, h // pack),
        (experts, 2 * i // 32, h),
        (experts, h, i // pack),
        (experts, h // 32, i),
    )
    for t, shape, name in zip(
        group, shapes, ("w1", "w1_scale", "w2", "w2_scale"), strict=True
    ):
        _check(t, device, torch.uint8, shape, name)


@cache
def _launcher(device_index, plan):
    # A compiled function belongs to its launch device. The plan fixes every
    # layout and dtype; only the count and pointers vary between invocations.
    return kernel.build(plan)


def _ptr(t):
    return ptr_arg(t, fx.Int32)


def _preload(layer):
    """Compile the finite plan set without allocating replicas or running a collective."""
    ptr = flyc.from_c_void_p(fx.Int32, 4096)
    stream = fx.Stream(None)
    plans = {s.plan(t, layer.mirror): t for t in s.TOKENS}
    for plan, t in plans.items():
        _preload_compiled(_launcher(layer.device.index, plan), *([ptr] * 22), t, stream)
    _preload_compiled(
        kernel.gather,
        *([ptr] * 5),
        s.MAX_TOKENS,
        stream,
        specialization_key=layer.device.index,
    )


@replayed_instance(
    "mega_moe_tp_1250",
    archs=("gfx1250",),
    normalize=(("group", None),),
    context=HOST_CONTEXT,
    load="aiter.ops.flydsl.mega_moe_tp_1250:_preload",
)
class MegaMoeTP1250:
    """Execute a 6144 x 768 TP shard, 128 routed MXFP4 experts and one MXFP8 expert.

    ``routed`` and ``shared`` are each (w1, w1_scale, w2, w2_scale).
    Use moe_shuffle_weight and moe_shuffle_scale with gate_up=True and
    is_guinterleave=True for w1 and its scale, then view all tensors as uint8.
    Keep the leading expert dimension, including for the single shared expert.

    The group contains four ranks (one rank is allowed for shard validation).
    ``mirror=True`` adds 1728 MiB of local weight replicas per rank plus
    alignment and tables. It requires immutable, versioned weights.
    """

    def __init__(self, routed, shared, *, mirror=False, group=None):
        self.routed, self.shared = tuple(routed), tuple(shared)
        if (
            len(self.routed) != 4
            or len(self.shared) != 4
            or not isinstance(self.routed[0], torch.Tensor)
        ):
            raise ValueError("expected two (w1, w1_scale, w2, w2_scale) groups")
        self.device = self.routed[0].device
        if (
            self.device.type != "cuda"
            or get_gfx_runtime() != "gfx1250"
            or get_cu_num_device(self.device.index) != s.NUM_CU
        ):
            raise ValueError("TP decode requires a full 256-CU gfx1250")
        self.group = group
        self.tp = dist.get_world_size(group) if dist.is_initialized() else 1
        if self.tp not in (1, 4) or (group is not None and not dist.is_initialized()):
            raise ValueError("expected a TP4 group or a single shard")
        _check_weights(self.routed, self.device, False)
        _check_weights(self.shared, self.device, True)
        self.mirror = bool(mirror)
        self._copies = {}
        if self.mirror and any(t.is_inference() for t in self.routed[::2]):
            raise ValueError("mirroring requires versioned weights")

        def empty(*shape, dtype=torch.uint8):
            return torch.empty(shape, device=self.device, dtype=dtype)

        def work(rows, pack):
            return (
                empty(rows, s.HIDDEN // pack),
                empty(rows, s.HIDDEN // 32),
                empty(rows, s.INTER // pack),
                empty(rows, s.INTER // 32),
            )

        self._work = work(s.ROWS, 2) + work(s.MAX_TOKENS, 1)
        self._output = empty(s.ROWS, s.HIDDEN, dtype=torch.bfloat16)
        self._rows = empty(s.MAX_TOKENS, s.TOPK, dtype=torch.int32)
        self._dense = empty(s.MAX_TOKENS, s.HIDDEN, dtype=torch.bfloat16)
        self._ctrl = torch.zeros(s.CONTROL_WORDS, dtype=torch.int32, device=self.device)
        self._warm = set()

    def _weight(self, tile):
        src = self.routed[0 if tile.up else 2]
        if not tile.mirror:
            return src
        if tile.up not in self._copies:
            self._copies[tile.up] = (src, src._version, weights.prepare(src, tile.up))
        original, version, value = self._copies[tile.up]
        if src is not original or src._version != version:
            raise RuntimeError(
                "weight changed; discard the captured graphs and rebuild this layer"
            )
        return value

    def forward_ar(self, x, weights, ids, *, finish_ar=None):
        """Map replicated [T, 6144] BF16 inputs and unscaled [T, 4] FP32 gates.

        ``ids`` is int32. Routes outside [0, 128) are dropped. The default
        result is BF16(sum(routed) * 2 + shared), all-reduced across the group.
        A fused consumer can replace gather and all-reduce via
        ``finish_ar(grouped_rows, row_indices, weights, shared_rows)``. It
        must handle -1 row indices and consume the views on the current stream
        before the next invocation. Only the routed contribution is scaled.
        """
        t = x.size(0)
        plan = s.plan(t, self.mirror)
        _check(x, self.device, torch.bfloat16, (t, s.HIDDEN), "x")
        _check(weights, self.device, torch.float32, (t, s.TOPK), "weights")
        _check(ids, self.device, torch.int32, (t, s.TOPK), "ids")
        if finish_ar is not None and not callable(finish_ar):
            raise TypeError("finish_ar must be a callable")
        with torch.cuda.device(self.device):
            key = (self.device.index, plan, finish_ar is None)
            if key not in self._warm and torch.cuda.is_current_stream_capturing():
                raise RuntimeError("warm this TP decode plan before capture")
            operands = (
                x,
                ids,
                self._weight(plan.up),
                self.routed[1],
                self._weight(plan.down),
                self.routed[3],
                *self.shared,
                *self._work,
                self._output,
                self._rows,
                self._dense,
                self._ctrl,
            )
            stream = current_stream_arg(self.device)
            _run_compiled(
                _launcher(self.device.index, plan), *map(_ptr, operands), t, stream
            )
            rows, shared = self._rows[:t], self._dense[:t]
            if finish_ar is not None:
                result = finish_ar(self._output, rows, weights, shared)
            else:
                result = torch.empty_like(x)
                _run_compiled(
                    kernel.gather,
                    *map(_ptr, (self._output, rows, weights, shared, result)),
                    t,
                    stream,
                    specialization_key=self.device.index,
                )
                if self.tp == 4:
                    dist.all_reduce(result, group=self.group)
            self._warm.add(key)
            return result

    def poll_errors(self):
        """Read the sticky timeout flag after a run, outside graph capture."""
        return int(self._ctrl[s.ERROR].item())
