# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Single-launch gfx1250 TP4 decode with an implicit shared expert.

This interface takes pre-shuffled weights, unlike the gfx950 MegaMoeTP API.
Call prepare() collectively outside capture. Use one instance per layer,
serialize its calls on one stream and consume its borrowed outputs before
the next call. Discard captured graphs before closing the layer.
"""

from functools import cache

import torch
import torch.distributed as dist

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.aot.flydsl.call_warm_up import HOST_CONTEXT, replayed_instance
from aiter.jit.utils.chip_info import get_cu_num_device, get_gfx_runtime
from flydsl.utils import env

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
def _launcher(device_index, plan, tp, full):
    # A compiled function belongs to its launch device. The plan fixes every
    # layout and dtype; only the count and pointers vary between invocations.
    return kernel.build(plan, tp, full)


def _ptr(t):
    return ptr_arg(t, fx.Int32)


def _compile(device, plan, tp, full, t):
    ptr = flyc.from_c_void_p(fx.Int32, 4096)
    _preload_compiled(
        _launcher(device.index, plan, tp, full),
        *([ptr] * kernel.POINTERS),
        0,
        t,
        fx.Stream(None),
    )


def _preload(layer):
    """AOT replay normalizes the group away. Build both ABIs without IPC."""
    plans = {s.plan(t, layer.mirror): t for t in s.TOKENS}
    for plan, t in plans.items():
        for tp in (1, 4):
            for full in (True, False):
                _compile(layer.device, plan, tp, full, t)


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

    The group contains four ranks on one host (one rank for shard validation).
    The same ranks must call prepare, forward and close in the same order.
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
        self.mirror = bool(mirror)
        if env.compile.compile_only:
            return  # Only _preload needs the replayed instance.
        _check_weights(self.routed, self.device, False)
        _check_weights(self.shared, self.device, True)
        self.rank = dist.get_rank(group) if self.tp == 4 else 0
        self._arena = None
        self._closed = False
        self._prepared = set()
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
        self._ids = empty(s.MAX_TOKENS, s.TOPK, dtype=torch.int32)
        self._weights = empty(s.MAX_TOKENS, s.TOPK, dtype=torch.float32)
        self._partials = empty(s.ROUTER_PARTIALS, dtype=torch.float32)
        self._y = empty(s.MAX_TOKENS, s.HIDDEN, dtype=torch.bfloat16)
        self._q = empty(s.MAX_TOKENS, s.HIDDEN, dtype=torch.float8_e4m3fn)
        # Older torch builds have no E8M0 dtype. Expose the same bytes
        # directly, without a post-kernel conversion or a different layout.
        e8m0 = getattr(torch, "float8_e8m0fnu", torch.uint8)
        self._scales = empty(s.MAX_TOKENS, s.HIDDEN // 32, dtype=e8m0)
        self._ctrl = torch.zeros(s.CONTROL_WORDS, dtype=torch.int32, device=self.device)
        self._warm = set()

        # Peer setup is collective and happens once. Never initialize a
        # process group, allocate a mailbox or launch a helper in forward.
        count = s.inbox_words(self.tp)
        if self.tp == 4:
            from .kernels.mega_moe_tp.mega_moe_tp import SymmetricArena

            with torch.cuda.device(self.device):
                self._arena = SymmetricArena(group=group, device=self.device)
                inbox = self._arena.reserve("tp_decode", (count,), torch.int32)
                self._arena.commit()
            bases = self._arena.base_ptrs
            addresses = [
                bases[(self.rank + p) % self.tp] + inbox.offset for p in range(4)
            ]
        else:
            self._local = torch.zeros(count, dtype=torch.int32, device=self.device)
            addresses = [self._local.data_ptr()] * 4
        self._peers = tuple(flyc.from_c_void_p(fx.Int32, addr) for addr in addresses)

    def _statuses(self, value):
        """Host-only rendezvous, used in setup and explicit diagnostics."""
        if self.tp == 1:
            return [value]
        results = [None] * self.tp
        dist.all_gather_object(results, value, group=self.group)
        return results

    def prepare(self, tokens=s.TOKENS, *, precomputed=False):
        """Collectively compile and prepare replicas, never inside a forward or graph."""
        if self._closed:
            raise RuntimeError("closed TP workspace")
        with torch.cuda.device(self.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("prepare outside graph capture")
            # A failed calibration or compilation must not leave peers waiting
            # in the first persistent launch. Commit readiness only on agreement.
            ready, steps, failure = set(), (), None
            try:
                steps = tuple(tokens)
                plans = {s.plan(t, self.mirror): t for t in steps}
                for plan, t in plans.items():
                    for tile in (plan.up, plan.down):
                        if tile.mirror and tile.up not in self._copies:
                            src = self.routed[0 if tile.up else 2]
                            self._copies[tile.up] = (
                                src,
                                src._version,
                                weights.prepare(src, tile.up),
                            )
                    key = plan, not precomputed
                    if key not in self._prepared:
                        _compile(self.device, plan, self.tp, not precomputed, t)
                        ready.add(key)
            except Exception as exc:
                if self.tp == 1:
                    raise
                failure = f"{type(exc).__name__}: {exc}"
            state = (steps, self.mirror, precomputed, failure)
            states = self._statuses(state)
            if failure or any(item != state for item in states):
                raise RuntimeError(f"TP preparation failed or ranks disagree: {states}")
            if self.tp == 4:
                torch.cuda.synchronize(self.device)
            self._prepared.update(ready)

    def _weight(self, tile):
        src = self.routed[0 if tile.up else 2]
        if not tile.mirror:
            return src
        original, version, value = self._copies[tile.up]
        if src is not original or src._version != version:
            raise RuntimeError(
                "weight changed; discard the captured graphs and rebuild this layer"
            )
        return value

    def forward(self, x, gate, bias, residual, norm):
        """Route and execute the entire layer in one launch per rank.

        Replicated BF16 x and residual are [T, 6144]. Gate is BF16 [128, 6144],
        bias is FP32 [128] and the Gemma norm offset is BF16 [6144].
        Returns borrowed (E4M3 output, BF16 residual, E8M0 scales).
        """
        t = x.size(0)
        _check(gate, self.device, torch.bfloat16, (s.EXPERTS, s.HIDDEN), "gate")
        _check(bias, self.device, torch.float32, (s.EXPERTS,), "bias")
        _check(residual, self.device, torch.bfloat16, (t, s.HIDDEN), "residual")
        _check(norm, self.device, torch.bfloat16, (s.HIDDEN,), "norm")
        self._launch(x, self._weights, self._ids, gate, bias, residual, norm, True)
        return self._q[:t], self._y[:t], self._scales[:t]

    __call__ = forward

    def forward_ar(self, x, weights, ids):
        """One-launch BF16 MoE + AR for callers that already have router outputs.

        Supply unscaled FP32 gates and int32 IDs [T, 4]. Invalid IDs are
        dropped. Only the routed contribution is scaled by two.
        """
        t = x.size(0)
        _check(weights, self.device, torch.float32, (t, s.TOPK), "weights")
        _check(ids, self.device, torch.int32, (t, s.TOPK), "ids")
        # These four pointers are dead in the precomputed specialization.
        self._launch(x, weights, ids, x, x, x, x, False)
        return self._y[:t]

    def _launch(self, x, weights, ids, gate, bias, residual, norm, full):
        if self._closed:
            raise RuntimeError("closed TP workspace")
        t = x.size(0)
        plan = s.plan(t, self.mirror)
        _check(x, self.device, torch.bfloat16, (t, s.HIDDEN), "x")
        key = plan, full
        if key not in self._prepared and (self.tp == 4 or plan.up.mirror):
            raise RuntimeError(
                f"call prepare([{t}], precomputed={not full}) on all ranks first"
            )
        with torch.cuda.device(self.device):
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
                weights,
                gate,
                bias,
                self._partials,
                residual,
                norm,
                self._y,
                self._q,
                self._scales,
            )
            _run_compiled(
                _launcher(self.device.index, plan, self.tp, full),
                *map(_ptr, operands),
                *self._peers,
                self.rank,
                t,
                current_stream_arg(self.device),
            )
            self._warm.add(key)

    def routes(self, tokens):
        """Borrow the gates and IDs written by the last full-layer launch."""
        s.plan(tokens, self.mirror)
        return self._weights[:tokens], self._ids[:tokens]

    def poll_errors(self):
        """Read this rank's sticky timeout bits, outside graph capture."""
        return int(self._ctrl[s.ERROR].item())

    def check_errors(self):
        """Collective diagnostic outside timing/capture. Discard the layer on timeout."""
        with torch.cuda.device(self.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("check_errors cannot run during capture")
            flags = self._statuses(self.poll_errors())
        if any(flags):
            self._closed = True
            raise RuntimeError(f"TP decode timed out; per-rank error bits: {flags}")

    def close(self):
        """Collectively retire the workspace after the last graph replay."""
        if self._arena is not None:
            with torch.cuda.device(self.device):
                self._arena.barrier()
                self._arena.close()
                self._arena = None
        self._closed = True
