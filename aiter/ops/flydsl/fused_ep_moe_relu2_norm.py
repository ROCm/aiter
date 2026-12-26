# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Fused expert-parallel MoE layer of a gate-only ReLU² MoE with a per-expert output RMSNorm (MXFP8 x MXFP4, H 8192,
I 4096, top 8, 2 / 4 / 8 ranks of one node, gfx950): MXFP8 quantize and dispatch of each token's row to the ranks that
own its experts, GEMM1 + ReLU² + MXFP8 requant, GEMM2, and a combine that normalizes each route row with its expert's
scale, weights it and sums a token's 8 slots in slot order (fp32, one bf16 rounding), in one persistent launch per rank
(``kernels/fused_ep_moe_relu2_norm.py``).

The host: the per-rank pool and control words mapped on every peer by HIP IPC, the token-count tier and the launch.

A call is a protocol between the ranks: each rank's launch waits for its peers' launches of the same call. So a rank
whose inputs are rejected still takes its part: it launches the same protocol as an idle rank (no tokens, the weights
of its last accepted call), so its peers' launches complete and the ranks stay in step, and then raises ValueError.
The accepted path has no host synchronization. Should a peer never launch at all (a crashed process), its peers'
waits can be capped with ``spin_timeout_s`` (off by default: a cap adds a clock read per poll to the waits).

A launch never needs all of its workgroups resident at once (the 512-workgroup tiers never are, and another kernel on
the device may hold CUs): the count tables alternate by call parity, so a workgroup that starts after its rank's items
reads its own call's counts, and a wait that lasts ``help_polls`` polls has its waiter do the local work it waits for
(a dispatch or count role whose workgroup is not resident, the items of a queue no resident workgroup pops) or hold
its GEMM2 item back; waits on another rank stay waits, that rank's resident workgroups doing its work the same way.
"""

import math
import struct
from dataclasses import dataclass

import torch
import torch.distributed as dist

from .comm_collectives_host_shared import _validate_ipc_process_group
from .ipc_heap import IpcHeap
from .kernels.fused_ep_moe_relu2_norm import (
    CTL_BYTES,
    HELP_POLLS,
    HELP_POLLS_MAX,
    LOC_WORDS,
    NE_MAX,
    PW,
    READY_STRIDE,
    TM,
    TOPK,
    E,
    H,
    compile_fused,
    max_blocks,
    pool_layout,
)
from .kernels.fused_ep_moe_relu2_norm import I as INTER
from .kernels.tensor_shim import _run_compiled

SUPPORTED_GFX = ("gfx950",)
_HIP_DEVICE_MALLOC_DEFAULT = 0x0  # hipExtMallocWithFlags: coarse-grained, as hipMalloc
_TICKS_PER_S = 100_000_000  # s_memrealtime: the 100 MHz constant clock
SPIN_TIMEOUT_MAX_S = (
    86_400.0  # spin_timeout_s: at most a day (the deadline is an i64 tick count)
)
MAX_TOKENS = TM
ND = 128  # dispatch workgroups per rank
# upper token bound -> (bm, GEMM1 K-waves, GEMM1 prefetch, GEMM1 16-column pairs per wave, GEMM1 ring stages,
# GEMM2 columns, GEMM2 prefetch, GEMM2 ring stages, cached weights for an expert with several blocks, waves per
# workgroup, persistent workgroups); the tiers up to 192 tokens are the source package's sweep on 8 x MI350X, the
# last tier's GEMM2 columns (512) measured at 1024 tokens per rank on 8 x MI355X
DISPATCH = (
    (2, (16, 4, 3, 2, 0, 256, 4, 0, False, 4, 256)),
    (8, (16, 4, 3, 4, 0, 256, 4, 0, False, 4, 256)),
    (48, (16, 4, 3, 2, 0, 256, 4, 0, False, 4, 512)),
    (160, (32, 1, 3, 4, 3, 256, 4, 3, True, 4, 256)),
    (192, (32, 1, 3, 4, 3, 256, 4, 3, True, 4, 512)),
    (MAX_TOKENS, (64, 1, 2, 4, 4, 512, 3, 6, True, 8, 256)),
)
# Cross-rank wire-protocol invariant: every producer rank's GEMM2 writes one square-sum partial per kernel.PW columns
# of a token's row into the owner's inbox, whatever its tier's tn2, and the owner's _reduce_tile reads H // PW of them;
# ranks with unequal token counts may pick different DISPATCH tiers, so every tn2 is a multiple of PW.
assert all(cfg[5] % PW == 0 for _, cfg in DISPATCH)


def fused_ep_moe_relu2_norm_supported() -> bool:
    """True on an arch the kernel is built for (the gfx950 scaled MFMA)."""
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return get_gfx_runtime() in SUPPORTED_GFX


def sized_tokens(m: int, rows_hint=None) -> int:
    """The token count the tiles are sized for: twice ``m`` up to 448 (the rank that owns hot experts receives more
    rows than its tokens' share), at least ``rows_hint``. Measured on 8 ranks (uniform / zipf / one rank's experts only):
    from 9 tokens the 32-row tier (bm 32, 160) is no slower than the 16-row one when routing is uniform and 25 % faster
    when it is not (T 16 hot 155 us against 206); from 49 tokens the 8-wave 64-row tier costs 3 % uniform and saves 6 %
    (zipf) and 25 % (hot)."""
    s = max(m, min(2 * m, 448), min(rows_hint or 0, MAX_TOKENS), 1)
    if m > 8:
        s = max(s, DISPATCH[3][0])
    if m > 48:
        s = max(s, DISPATCH[4][0] + 1)
    return s


def config_for(n_tokens: int):
    return next(cfg for bound, cfg in DISPATCH if n_tokens <= bound)


def _eps_bits(eps: float) -> int:
    return struct.unpack("<i", struct.pack("<f", eps))[0]


def _as_f32(v: float) -> float:
    """``v`` rounded to fp32 as the kernel reads it (nan when it does not fit)."""
    try:
        return struct.unpack("<f", struct.pack("<f", v))[0]
    except (OverflowError, struct.error, TypeError):
        return math.nan


@dataclass
class FusedEpMoeWeights:
    """One layer's local experts (32, or ``epr`` <= 63 with redundant experts) in the kernel layouts (a pure
    permutation of the checkpoint bytes)."""

    w1: torch.Tensor
    w1_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor

    @classmethod
    def from_row_major(cls, w1, w1_scale, w2, w2_scale) -> "FusedEpMoeWeights":
        """From row-major checkpoint layouts (uint8 views of the packed FP4 and e8m0 tensors: ``w1 [epr, 4096,
        4096]`` gate-only, ``w1_scale [epr, 4096, 256]``, ``w2 [epr, 8192, 2048]``, ``w2_scale [epr, 8192, 128]``);
        once, before graph capture. Same bytes as ``shuffle_weight_a16w4`` / ``shuffle_scale_a16w4`` with
        ``gate_up=False``."""
        from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

        n = w1.shape[0]
        want = {
            "w1": (w1, (n, INTER, H // 2)),
            "w1_scale": (w1_scale, (n, INTER, H // 32)),
            "w2": (w2, (n, H, INTER // 2)),
            "w2_scale": (w2_scale, (n, H, INTER // 32)),
        }
        if not 1 <= n <= NE_MAX:
            raise ValueError(f"FusedEpMoeWeights: 1..{NE_MAX} experts, got {n}")
        for name, (t, shape) in want.items():
            if tuple(t.shape) != shape or t.element_size() != 1:
                raise ValueError(
                    f"FusedEpMoeWeights: {name} must be 1-byte {list(shape)}, got {tuple(t.shape)} {t.dtype}"
                )
        u8 = torch.uint8
        return cls(
            shuffle_weight_a16w4(w1.view(u8), 16, False).view(u8).contiguous(),
            shuffle_scale_a16w4(w1_scale.view(u8).reshape(-1, H // 32), n, False)
            .view(u8)
            .contiguous(),
            shuffle_weight_a16w4(w2.view(u8), 16, False).view(u8).contiguous(),
            shuffle_scale_a16w4(w2_scale.view(u8).reshape(-1, INTER // 32), n, False)
            .view(u8)
            .contiguous(),
        )

    @classmethod
    def from_shuffled(cls, w1, w1_scale, w2, w2_scale) -> "FusedEpMoeWeights":
        """Tensors already in those layouts (AITER's MXFP4 MoE weights): uint8 views, no copy."""
        u8 = torch.uint8
        return cls(w1.view(u8), w1_scale.view(u8), w2.view(u8), w2_scale.view(u8))


class FusedEpMoeRelu2Norm:
    """One rank's pool, control words and scratch (a collective: every rank of ``group``, a gloo or mixed CPU/GPU
    group of one node, creates it, before graph capture). One per process serves every layer; two calls must not run
    concurrently on one device. Rank ``r`` owns the global experts ``epr * r`` .. ``epr * r + epr - 1``. ``close()``
    (a collective) frees the pool.

    ``spin_timeout_s`` (default 0: no limit, no clock read in the waits): how long a wait on another rank may last
    before the launch traps (``s_trap``; on ROCm the process then aborts with a GPU exception, nothing is catchable). It
    guards against a peer that never launches at all (a crashed process); the rejected-input path does not need it.
    A cap must exceed the worst launch skew between the ranks, compiles included: call ``warm_up`` first. Every rank
    passes the same value; 0 or 0.001 .. ``SPIN_TIMEOUT_MAX_S``.

    ``help_polls`` (default ``HELP_POLLS``, 1 .. ``HELP_POLLS_MAX``): how many polls a wait on this rank's own work
    lasts before its waiter does that work itself or holds its item back (forward progress when only part of the
    launch is resident). Output bits do not depend on it; a small value makes every fallback run (the op test uses
    1). Ranks may differ. Fixed for the instance's lifetime (read only via ``help_polls``).
    """

    @property
    def help_polls(self) -> int:
        return self._help_polls

    def __init__(
        self,
        rank: int,
        world: int,
        group,
        device: torch.device,
        epr: int = E,
        *,
        spin_timeout_s: float = 0.0,
        help_polls: int = HELP_POLLS,
    ):
        device = torch.device(device)
        if device.index is None:
            device = torch.device(device.type, torch.cuda.current_device())
        # backend (no NCCL-only group: the handle exchange is a CPU broadcast) and one node; every rank alike
        _validate_ipc_process_group(
            group,
            rank=dist.get_rank(group),
            world_size=dist.get_world_size(group),
            owner="FusedEpMoeRelu2Norm",
        )
        # Every argument check is on metadata every rank sees: each rank raises alike, before any rank allocates.
        meta = (
            rank,
            world,
            epr,
            dist.get_world_size(group),
            fused_ep_moe_relu2_norm_supported(),
            spin_timeout_s,
            help_polls,
        )
        seen = IpcHeap.gather_object_list_via_broadcast(group, meta)
        problems = []
        for r, (rk, wd, ne, gsize, arch_ok, cap_s, hp) in enumerate(seen):
            if wd not in (2, 4, 8) or not 1 <= ne <= NE_MAX:
                problems.append(
                    f"rank {r}: world must be 2, 4 or 8 and epr 1..{NE_MAX}, got {wd}, {ne}"
                )
            if (rk, wd, ne) != (r, gsize, seen[0][2]):
                problems.append(
                    f"rank {r}: (rank, world, epr) {(rk, wd, ne)} disagrees with the group (rank {r} of {gsize}) "
                    f"or with rank 0's epr {seen[0][2]}"
                )
            if not arch_ok:
                problems.append(
                    f"rank {r}: needs gfx950 (the MXFP8 x MXFP4 scaled MFMA)"
                )
            if not (
                isinstance(cap_s, (int, float))
                and (cap_s == 0 or 1e-3 <= cap_s <= SPIN_TIMEOUT_MAX_S)
            ):
                problems.append(
                    f"rank {r}: spin_timeout_s must be 0 or in [0.001, {SPIN_TIMEOUT_MAX_S}], got {cap_s!r}"
                )
            elif cap_s != seen[0][5]:
                problems.append(
                    f"rank {r}: spin_timeout_s {cap_s} differs from rank 0's {seen[0][5]}"
                )
            if not (
                isinstance(hp, int)
                and not isinstance(hp, bool)
                and 1 <= hp <= HELP_POLLS_MAX
            ):
                problems.append(
                    f"rank {r}: help_polls must be an int in [1, {HELP_POLLS_MAX}], got {hp!r}"
                )
        if problems:
            raise ValueError("FusedEpMoeRelu2Norm: " + "; ".join(problems))
        self.rank, self.world, self.device, self.epr, self.group = (
            rank,
            world,
            device,
            epr,
            group,
        )
        self.spin_cap = int(spin_timeout_s * _TICKS_PER_S)
        self._help_polls = help_polls  # read at compile time: fixed per instance
        self._w_ok = None  # the weights of the last accepted call: a rejected call's idle launch reads them
        self.layout = pool_layout(world, epr)
        with torch.cuda.device(device):
            # The pool: coarse-grained device memory, as the source kernel's hipMalloc, which these timings and its
            # tests measured. Peers write it only with system-scope write-through stores, each published by a flag
            # the reader polls before its first load of those rows in the launch; rows reused from an earlier launch
            # are covered by the op test's bitwise "run after other tokens on the same routes" check. The control
            # words the peers poll (flags, counters): uncached.
            self._ptr = IpcHeap.alloc(self.layout["total"], _HIP_DEVICE_MALLOC_DEFAULT)
            self._ctl_ptr = IpcHeap.alloc_uncached(CTL_BYTES)
            handles = (
                IpcHeap.get_mem_handle_bytes(self._ptr),
                IpcHeap.get_mem_handle_bytes(self._ctl_ptr),
            )
            peers = IpcHeap.gather_object_list_via_broadcast(group, handles)
            self._opened = []
            pools, ctls = [], []
            for r, (hp, hc) in enumerate(peers):
                if r == rank:
                    pools.append(self._ptr)
                    ctls.append(self._ctl_ptr)
                else:
                    pools.append(IpcHeap.open_mem_handle(hp))
                    ctls.append(IpcHeap.open_mem_handle(hc))
                    self._opened += pools[-1:] + ctls[-1:]
        self.pool_addrs = pools + [0] * (8 - world)
        self.ctl_addrs = ctls + [0] * (8 - world)
        self.loc = torch.zeros(LOC_WORDS, dtype=torch.int32, device=device)
        self.ready = torch.zeros(
            (max_blocks(world, 16, epr) + 1) * READY_STRIDE // 4,
            dtype=torch.int32,
            device=device,
        )
        rows = max_blocks(world, 128, epr) * 128
        self.q = torch.empty(rows * INTER, dtype=torch.uint8, device=device)
        self.s = torch.empty(rows * (INTER // 32), dtype=torch.uint8, device=device)
        self._out0 = torch.empty((1, H), dtype=torch.bfloat16, device=device)
        # a rejected call's idle launch (no tokens: nothing of these is read but the pointers)
        self._x0 = torch.zeros((1, H), dtype=torch.bfloat16, device=device)
        self._ids0 = torch.full((TOPK,), -1, dtype=torch.int32, device=device)
        self._tw0 = torch.zeros((TOPK,), dtype=torch.float32, device=device)
        self._rows = rows
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    def close(self) -> None:
        """A collective: once every rank's calls finished, unmap the peers' pools and free this rank's. A CUDA graph
        captured with this object must not be replayed after it; a call after it raises ValueError.
        """
        if self._ptr is None:
            return
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)
        with torch.cuda.device(self.device):
            for p in self._opened:
                IpcHeap.close_mem_handle(p)
            dist.barrier(group=self.group)
            IpcHeap.free_device_mem(self._ptr)
            IpcHeap.free_device_mem(self._ctl_ptr)
        self._ptr = self._ctl_ptr = None
        self._opened = []
        self._w_ok = None

    def warm_up(self, w: FusedEpMoeWeights, fp8_return: bool = False) -> None:
        """A collective before graph capture: runs every variant (token-count tier x MXFP8 / bf16 rows) once on batches
        nobody routes, so nothing compiles while serving; ``fp8_return`` as the calls will use it.
        """
        dev = self.device
        seen = {}
        for bound, cfg in DISPATCH:
            seen.setdefault(cfg, bound)
        scale = torch.zeros((self.epr * self.world, H), dtype=torch.float32, device=dev)
        ids = torch.full((1, TOPK), -1, dtype=torch.int32, device=dev)
        tw = torch.zeros((1, TOPK), dtype=torch.float32, device=dev)
        x_bf16 = torch.zeros((1, H), dtype=torch.bfloat16, device=dev)
        x_fp8 = torch.zeros((1, H), dtype=torch.float8_e4m3fn, device=dev)
        xs = torch.zeros((1, H // 32), dtype=torch.uint8, device=dev)
        for bound in seen.values():
            self(
                x_bf16,
                None,
                w,
                tw,
                ids,
                scale,
                1e-6,
                rows_hint=bound,
                fp8_return=fp8_return,
            )
            self(
                x_fp8,
                xs,
                w,
                tw,
                ids,
                scale,
                1e-6,
                rows_hint=bound,
                fp8_return=fp8_return,
            )
        torch.cuda.synchronize(dev)
        dist.barrier(group=self.group)

    def _check_call(
        self,
        x,
        x_scales,
        w,
        topk_weights,
        topk_ids,
        norm_scale,
        eps,
        out,
        rows_hint,
        fp8_return,
    ):
        """Host metadata only (graph-capture safe): what is wrong with the call, or None. Every tensor the kernel reads
        or writes by raw pointer must have the shape, dtype, layout and device it assumes.
        """
        dev, H32, I32 = self.device, H // 32, INTER // 32
        if self._ptr is None:
            return "closed"
        if not isinstance(x, torch.Tensor) or x.dim() != 2:
            return (
                f"x must be a 2-D tensor [m, {H}], got {getattr(x, 'shape', type(x))}"
            )
        m = x.shape[0]
        bad = []

        def need(ok, what):
            if not ok:
                bad.append(what)

        def on_dev(t, name):
            need(t.device == dev, f"{name} is on {t.device}, expected {dev}")

        need(m <= MAX_TOKENS, f"x has {m} tokens, at most {MAX_TOKENS}")
        need(
            x.shape[1] == H and x.is_contiguous(),
            f"x must be contiguous [m, {H}], got {tuple(x.shape)}",
        )
        need(
            x.dtype in (torch.bfloat16, torch.float8_e4m3fn),
            f"x must be bf16 or float8_e4m3fn, got {x.dtype}",
        )
        on_dev(x, "x")
        if x.dtype == torch.bfloat16:
            need(x_scales is None, "x_scales must be None for bf16 x")
        elif x_scales is None:
            need(False, "float8_e4m3fn x needs its e8m0 x_scales")
        else:
            need(
                x_scales.shape == (m, H32)
                and x_scales.element_size() == 1
                and x_scales.is_contiguous(),
                f"x_scales must be contiguous 1-byte [{m}, {H32}], got {tuple(x_scales.shape)} {x_scales.dtype}",
            )
            on_dev(x_scales, "x_scales")
        for t, name in ((topk_ids, "topk_ids"), (topk_weights, "topk_weights")):
            need(
                t.shape == (m, TOPK),
                f"{name} must be [{m}, {TOPK}], got {tuple(t.shape)}",
            )
            on_dev(t, name)
        need(
            topk_ids.dtype == torch.int32,
            f"topk_ids must be int32, got {topk_ids.dtype}",
        )
        need(
            topk_weights.is_floating_point(),
            f"topk_weights must be floating point, got {topk_weights.dtype}",
        )
        need(
            norm_scale.shape == (self.epr * self.world, H)
            and norm_scale.dtype == torch.float32,
            f"norm_scale must be float32 [{self.epr * self.world}, {H}], got {tuple(norm_scale.shape)} {norm_scale.dtype}",
        )
        on_dev(norm_scale, "norm_scale")
        # (bytes per expert, last dim): w1 and w2 (and their scales) hold as many bytes per expert, the last dim tells
        # them apart (row-major or shuffled: the shuffles keep it)
        layouts = (
            ("w1", INTER * (H // 2), H // 2),
            ("w1_scale", INTER * H32, H32),
            ("w2", H * (INTER // 2), INTER // 2),
            ("w2_scale", H * I32, I32),
        )
        for name, per_expert, last in layouts:
            t = getattr(w, name)
            need(
                t.numel() * t.element_size() == self.epr * per_expert
                and t.element_size() == 1
                and t.dim() >= 2
                and t.shape[-1] == last
                and t.is_contiguous(),
                f"weights.{name} must be contiguous 1-byte [..., {last}] holding {self.epr} experts "
                f"({self.epr * per_expert} bytes), got {tuple(t.shape)} {t.dtype}",
            )
            on_dev(t, f"weights.{name}")
        need(
            isinstance(eps, (int, float)) and 0 < _as_f32(eps) < math.inf,
            f"eps must be a float > 0 and finite in fp32, got {eps!r}",
        )
        need(
            isinstance(fp8_return, bool),
            f"fp8_return must be a bool, got {fp8_return!r}",
        )
        need(
            rows_hint is None
            or (isinstance(rows_hint, int) and 0 <= rows_hint <= MAX_TOKENS),
            f"rows_hint must be None or an int in [0, {MAX_TOKENS}], got {rows_hint!r}",
        )
        if out is not None:
            need(
                out.dtype == torch.bfloat16
                and out.shape in ((m, H), (max(m, 1), H))
                and out.is_contiguous(),
                f"out must be contiguous bf16 [{m}, {H}], got {tuple(out.shape)} {out.dtype}",
            )
            on_dev(out, "out")
        return "; ".join(bad) or None

    def __call__(
        self,
        x,
        x_scales,
        w: FusedEpMoeWeights,
        topk_weights,
        topk_ids,
        norm_scale,
        eps,
        out=None,
        rows_hint=None,
        fp8_return=False,
    ):
        """The routed experts of this rank's ``m`` tokens over the experts of every rank, each normalized with its
        expert's scale and route-weighted: bf16 ``[m, 8192]``. ``x``: bf16 ``[m, 8192]`` (quantized in the dispatch) or
        MXFP8 e4m3 with its e8m0 ``x_scales`` ``[m, 256]``; ``topk_ids`` ``[m, 8]`` int32 physical expert ids,
        rank-major (an id outside [0, epr * world) is not routed; the in-range ids of a token must be distinct:
        a source holds at most 1024 records per expert), ``topk_weights`` FP32; ``norm_scale`` FP32
        ``[epr * world, 8192]``: every physical expert's output norm scale. Every rank calls it once per layer, idle
        ranks with ``m`` = 0 included. ``rows_hint``: a token count the tiles are sized for at least. ``out``: bf16
        ``[m, 8192]`` to write. ``fp8_return``: the expert outputs travel back as MXFP8 rather than bf16 (half the
        return bytes); every rank of a call passes the same value.

        A malformed input raises ValueError on its rank after that rank launched its part of the call as an idle
        rank (see the module), so its peers return; the experts it owns then run on the weights of its last accepted
        call (or ``warm_up``'s), so the peers' outputs of that call are only right when those are this call's weights.
        A rank with no accepted call before cannot launch: its peers then wait (up to ``spin_timeout_s``).
        """
        try:
            err = self._check_call(
                x,
                x_scales,
                w,
                topk_weights,
                topk_ids,
                norm_scale,
                eps,
                out,
                rows_hint,
                fp8_return,
            )
        # any malformed argument: this rank still takes its part of the call
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
        if err is not None:
            self._launch_idle(fp8_return is True)
            raise ValueError(f"FusedEpMoeRelu2Norm: {err}")
        self._w_ok = w
        return self._launch(
            x,
            x_scales,
            w,
            topk_weights,
            topk_ids,
            norm_scale,
            eps,
            out,
            rows_hint,
            fp8_return,
        )

    def _launch_idle(self, fp8_return):
        """This rank's part of a rejected call: the protocol with no tokens, so the peers' launches complete."""
        if self._ptr is None or self._w_ok is None:
            return
        self._launch(
            self._x0[:0],
            None,
            self._w_ok,
            self._tw0[:0].view(0, TOPK),
            self._ids0[:0].view(0, TOPK),
            self._tw0,  # norm_scale: read only for this rank's tokens, of which there are none
            1e-6,
            self._out0[:0],
            None,
            fp8_return,
        )

    def _launch(
        self,
        x,
        x_scales,
        w,
        topk_weights,
        topk_ids,
        norm_scale,
        eps,
        out,
        rows_hint,
        fp8_return,
    ):
        m = x.shape[0]
        bm, kw, pf1, ni, nb1, tn2, pf2, nb2, hot, nwv, nw = config_for(
            sized_tokens(m, rows_hint)
        )
        quant_in = x.dtype == torch.bfloat16
        if out is None:
            out = torch.empty((m, H), dtype=torch.bfloat16, device=self.device)
        # the kernel takes a row of out even when it writes none
        dst = out if out.shape[0] else self._out0
        tid = topk_ids.contiguous().view(-1)
        tw = topk_weights.contiguous().float().view(-1)
        xs = x_scales.view(torch.uint8).view(-1) if x_scales is not None else tid
        fn = compile_fused(
            world=self.world,
            epr=self.epr,
            nd=ND,
            nw=nw,
            bm=bm,
            kw=kw,
            pf1=pf1,
            ni=ni,
            nb1=nb1,
            tn2=tn2,
            pf2=pf2,
            nb2=nb2,
            hot=hot,
            nwv=nwv,
            quant_in=quant_in,
            fp8_ret=fp8_return,
            spin_cap=self.spin_cap,
            help_polls=self._help_polls,
        )
        with torch.cuda.device(self.device):
            _run_compiled(
                fn,
                x.view(-1) if quant_in else x.view(torch.uint8).view(-1),
                xs,
                tid,
                tw,
                w.w1.view(-1),
                w.w1_scale.view(-1),
                self.q,
                self.s,
                w.w2.view(-1),
                w.w2_scale.view(-1),
                dst,
                norm_scale.contiguous().view(-1),
                self.loc,
                self.ready,
                self.rank,
                m,
                self._rows,
                _eps_bits(eps),
                *self.pool_addrs,
                *self.ctl_addrs,
                torch.cuda.current_stream(self.device),
                specialization_key=self.device.index,  # a compiled handle per device
            )
        return out[:m]
