# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Fused all-reduce + residual add + RMSNorm for gfx950 (TlLamport2RMSNorm):

    residual_out = all_reduce(x) + residual        (fp32 sum, rounded once)
    out          = RMSNorm(residual_out) * weight  (bf16, or static per-tensor fp8)

Two plain-Triton kernels (aiter/ops/triton/_triton_kernels/comms/fused/
all_reduce_add_rmsnorm.py):
  1. a Lamport all-reduce + residual add, the protocol of aiter's custom
     all-reduce (CAR): each rank pushes into the peers' uncached inboxes, the
     data is the arrival signal (inboxes start as 0xFFFF), 3 rotating buffers
     replace barriers. One-shot for few rows, two-shot (reduce-scatter push,
     then all-gather push) above. Wave split: a [NGPU, WS_BLK-word] tile, one
     wave per GPU.
  2. a local RMSNorm of residual_out, one program per row, with the static fp8
     quantization fused in.
All ranks get the same bits. HIP graphs need no buffer registration.

Usage:

    op = TlLamport2RMSNorm(rank, world, hidden=8192, max_rows=2048)
    op.register(gloo_group)                                   # collective
    out, residual_out = op(x, residual, weight, eps[, scale])
    op.close()                                                # collective

Requirements: bf16 input; hidden a power of 2 from 512 to 16384; 2, 4 or 8
ranks; residual and weight identical on all ranks, as in tensor parallelism
(two-shot mode adds the owner's residual before rounding once and sends the
result to every rank). TL2_CHECK_REPLICATED=1 checks this on every eager call
(debug only, slow).

Config: WS_BLK (words per wave row of the wave-split kernels) comes from
configs/gfx950/triton/fusions/all_reduce_add_rmsnorm/DEFAULT.json, or the
constructor's config argument. 64 was the fastest of 64 / 128 / 256 / 512 in
a sweep on 4x MI355X; benchmark with
op_tests/op_benchmarks/triton/bench_all_reduce_add_rmsnorm.py (--sweep).

Results (4x MI355X, H=8192, us/call, bf16): 5.62 / 15.47 / 79.26 / 293.68 at
1 / 64 / 512 / 2048 rows, vs aiter CAR + rmsnorm2d_fwd_with_add 6.32 / 15.67 /
82.04 / 307.96 and aiter's fused allreduce_rmsnorm 7.57 / 16.45 / 86.88 /
312.40. With fp8 output: 6.01 vs 8.00 (CAR + norm + quant) at 1 row.
8x MI355X, bf16: 6.04 / 12.34 / 48.21 / 165.97 at 1 / 64 / 512 / 2048 rows, vs
CAR + norm 6.53 / 12.66 / 49.73 / 170.65 and aiter fused 9.12 / 13.74 / 51.19 /
176.25. Tested on 2, 4 and 8 GPUs.

Pitfalls found on gfx950 (kept in the kernels): polls are ".cv" loads and
pushes / re-arms ".wt" stores, or a poll can read a stale cached line; poll
loads are unmasked (a tail mask miscompiled to irreducible control flow) with
a barrier per iteration; the tile size is fixed per mode (round counters and
inbox positions depend on it); Triton's AMD buffer-ops pass is off for these
kernels; the ranks are summed as a tree, so where values cancel the result can
differ from a rank-order sum by more than 1 ulp (all ranks still agree).
"""

import os

import torch
import torch.distributed as dist
import triton

from aiter.ops.triton._triton_kernels.comms.fused.all_reduce_add_rmsnorm import (
    ONE,
    TWO,
    _ar_kernel,
    _ar_ws2_kernel,
    _ar_ws_kernel,
    _norm_kernel,
)
from aiter.ops.triton.comms.ipc_buffers import ERROR_BYTES, IpcCommBuffers
from aiter.ops.triton.utils.config_utils import (
    load_config_json,
    resolve_config_dir,
    select_leq_config,
)

_CONFIG_NAME = "ALL_REDUCE_ADD_RMSNORM"


def _get_config(hidden: int) -> dict:
    config_dir = resolve_config_dir("fusions", _CONFIG_NAME, backend="triton")
    configs = load_config_json(f"{config_dir}/DEFAULT.json")
    return select_leq_config(configs, hidden)


def _no_buffer_ops():
    """Compile and launch with Triton's AMD buffer-ops pass off, for these
    kernels only. With it on (Triton 3.8 default), some masked inbox polls
    became buffer loads that never saw the peers' pushes: every rank but one
    waited forever (2026-11-16). Older Triton has no such knob."""
    import contextlib

    try:
        from triton import knobs

        amd = knobs.amd
        assert hasattr(amd, "use_buffer_ops")
    except (ImportError, AttributeError, AssertionError):  # Triton without the knob
        return contextlib.nullcontext()

    @contextlib.contextmanager
    def scope():
        with amd.scope():
            amd.use_buffer_ops = False
            yield

    return scope()


MAX_GPUS = 8


class _LamportInbox(IpcCommBuffers):
    """This rank's uncached Lamport inbox and the peers', from the shared
    IpcCommBuffers (the allocation, 2 MiB rounding and handle exchange of the
    comms/fused ops). The inbox starts after the error record, and is filled
    with 0xFF: the empty value of every Lamport slot. The kernels never time out,
    so the error record stays clear; they use no launch colours."""

    def __init__(self, group, nbytes):
        super().__init__(group, timeout_s=1.0)
        self._open(ERROR_BYTES + nbytes, blocks=1, fill=0xFF)

    def bases(self):
        """The inbox address of each rank, by rank (peers holds them in rank-
        relative order: this rank first)."""
        return [
            self.peers[(r - self.rank) % self.world] + ERROR_BYTES
            for r in range(self.world)
        ]


class TlLamport2RMSNorm:
    """out, residual_out = RMSNorm(all-reduce(x) + residual), bf16 in, bf16 or
    static-scale fp8 out, at most max_rows rows of hidden values (power of 2,
    512 to 16384). one_shot_max_rows / two_shot_max_rows pick the mode.

    residual and weight must be identical on all ranks, as in tensor
    parallelism (the residual stream is replicated). In two-shot mode the
    owner of each part adds its residual before rounding once, and the result
    goes to every rank; adding each rank's own residual afterwards would round
    twice. TL2_CHECK_REPLICATED=1 checks this on every eager call (slow:
    a gloo all-gather; debug only)."""

    # 256 words, 1 wave: best of the 2026-11-16 sweep (one wave also makes the
    # wait loop's reduction wave-local)
    def __init__(
        self,
        rank,
        nGPU,
        hidden,
        max_rows,
        blk_words=256,
        num_warps=1,
        one_shot_max_rows=4,
        two_shot_max_rows=None,
        device=None,
        config=None,
    ):
        """rank: position in the group (peer indexing only); device: this
        process's GPU, default the current device (e.g. device 4 for rank 0
        of a group on devices 4-7)."""
        assert (
            nGPU in (2, 4, 8) and hidden & (hidden - 1) == 0 and 512 <= hidden <= 16384
        )
        assert 0 <= rank < nGPU
        self.rank, self.nGPU, self.hidden, self.max_rows = rank, nGPU, hidden, max_rows
        if device is None:
            device = torch.cuda.current_device()
        dev = (
            torch.device("cuda", device)
            if isinstance(device, int)
            else torch.device(device)
        )
        assert dev.type == "cuda" and dev.index is not None, "device must name one GPU"
        self.words = hidden // 2
        self.blk, self.num_warps = blk_words, num_warps
        self.one_max = one_shot_max_rows
        self.two_max = max_rows if two_shot_max_rows is None else two_shot_max_rows
        max_words = max_rows * self.words
        # slot: words a source can write at most (one-shot: all; two-shot: a part)
        self.slot = triton.cdiv(max_words, blk_words) * blk_words
        # wave-split chunk: words per wave row, from DEFAULT.json or config
        self.config = _get_config(hidden) if config is None else dict(config)
        self.ws_blk = int(self.config["WS_BLK"])
        assert self.ws_blk in (64, 128, 256, 512), f"WS_BLK {self.ws_blk} not supported"
        self.max_programs = triton.cdiv(max_words, min(blk_words, self.ws_blk))
        self.wave_split = os.environ.get("TL2_WS", "1") == "1" and nGPU in (2, 4, 8)
        if self.wave_split:
            # one-shot region for one_max rows, two-shot regions for one part
            ws = self.ws_blk
            self.slot1 = triton.cdiv(min(self.one_max, max_rows) * self.words, ws) * ws
            self.slot2 = triton.cdiv(triton.cdiv(max_words, nGPU), ws) * ws
            self.base2 = 3 * nGPU * self.slot1
            words_total = 3 * nGPU * (self.slot1 + 2 * self.slot2)
        else:
            words_total = 9 * nGPU * self.slot
        self.inbox_bytes = words_total * 4
        self.device = dev
        self._inbox = None  # allocated by register(), which gets the group
        # One counter row per mode: a round of one mode must not advance the
        # other mode's buffers, which only that mode re-arms.
        # row 2: the wave-split one-shot kernel (its own program geometry)
        # rows 2 / 3: the wave-split one-shot / two-shot kernels
        self.cnt = torch.zeros((4, self.max_programs), dtype=torch.int32, device=dev)

        self._bases = None
        self.norm_warps = min(16, self.words // 256)
        # debug: TL2_MAXIT > 0 caps the polls and records missing values
        self.maxit = int(os.environ.get("TL2_MAXIT", "0"))
        self.dbg = torch.zeros(self.max_programs * 8, dtype=torch.int32, device=dev)

    def register(self, gloo_group):
        """Allocates the inbox of this rank and maps the peers'. Collective: all
        ranks of gloo_group (a CPU process group) must call it."""
        assert dist.get_rank(gloo_group) == self.rank, "rank != the group's rank"
        assert dist.get_world_size(gloo_group) == self.nGPU, "nGPU != group size"
        self._group = gloo_group
        with torch.cuda.device(self.device):
            self._inbox = _LamportInbox(gloo_group, self.inbox_bytes)
        b = self._inbox.bases()
        self._bases = b + [b[self.rank]] * (MAX_GPUS - len(b))

    def close(self):
        """Unmaps the peers' inboxes and frees this rank's. Collective."""
        if self._inbox is not None:
            self._inbox.close()
            self._inbox = None

    def precompile(self, quant_modes=(False, True), has_res=(True, False)):
        """Compile both kernels for every mode without running them. Call on
        all ranks before the first collective call (debug aid for compile skew)."""
        dev = self.cnt.device
        z = torch.zeros(self.words * 8, dtype=torch.int32, device=dev)
        with _no_buffer_ops():
            for mode in (ONE, TWO):
                for hr in has_res:
                    _ar_kernel.warmup(
                        z,
                        z,
                        z,
                        self.cnt[0],
                        16,
                        self.dbg,
                        *([1 << 40] * 8),
                        RANK=self.rank,
                        NGPU=self.nGPU,
                        SLOT=self.slot,
                        BLK=self.blk,
                        MODE=mode,
                        HAS_RES=hr,
                        MAXIT=self.maxit,
                        num_warps=self.num_warps,
                        grid=(1,),
                    )
            for q in quant_modes:
                _norm_kernel.warmup(
                    z,
                    z,
                    z.view(torch.int16) if q else z,
                    torch.ones(1, device=dev),
                    1e-6,
                    W=self.words,
                    QUANT=q,
                    FP8_MAX=448.0,
                    num_warps=self.norm_warps,
                    grid=(1,),
                )

    def mode(self, rows):
        if rows <= self.one_max or self.nGPU == 1:
            return ONE
        return TWO

    def __call__(self, x, residual, weight, eps, out_scale=None, parts=("ar", "norm")):
        rows, hidden = x.shape
        assert (
            x.dtype == torch.bfloat16
            and hidden == self.hidden
            and rows <= self.max_rows
        )
        assert (
            x.is_cuda and x.device == self.cnt.device
        ), "x must be on this rank's device"
        assert x.is_contiguous() and x.data_ptr() % 16 == 0
        # the kernels read residual and weight as packed contiguous bf16 with
        # no bounds or dtype checks of their own
        if residual is not None:
            assert residual.shape == x.shape and residual.dtype == x.dtype
            assert residual.device == x.device
            assert residual.is_contiguous() and residual.data_ptr() % 16 == 0
        assert weight.shape == (hidden,) and weight.dtype == x.dtype
        assert weight.device == x.device
        assert weight.is_contiguous() and weight.data_ptr() % 16 == 0
        quant = out_scale is not None
        if quant:
            assert out_scale.numel() == 1 and out_scale.dtype == torch.float32
            assert out_scale.device == x.device and out_scale.is_contiguous()
        out = torch.empty(
            x.shape, dtype=torch.float8_e4m3fn if quant else x.dtype, device=x.device
        )
        res_out = torch.empty_like(x)
        if rows == 0:
            return out, (res_out if residual is not None else None)
        if os.environ.get("TL2_CHECK_REPLICATED") == "1":
            self._check_replicated(residual, weight)
        nw = rows * self.words
        with _no_buffer_ops():
            self._launch(
                x,
                residual,
                weight,
                eps,
                out_scale,
                out,
                res_out,
                rows,
                nw,
                quant,
                parts,
            )
        return out, (res_out if residual is not None else None)

    def _check_replicated(self, residual, weight):
        """Raise if residual or weight differs between ranks (debug; eager only)."""
        if torch.cuda.is_current_stream_capturing():
            return
        for name, t in (("residual", residual), ("weight", weight)):
            if t is None:
                continue
            # bit-exact digest: sum of the 16-bit patterns, as int64
            mine = t.contiguous().view(torch.int16).to(torch.int64).sum().view(1).cpu()
            parts = [torch.empty_like(mine) for _ in range(self.nGPU)]
            dist.all_gather(parts, mine, group=self._group)
            if any(int(p) != int(parts[0]) for p in parts):
                raise ValueError(
                    f"{name} differs between ranks: TlLamport2RMSNorm needs it "
                    "identical on all ranks (two-shot mode adds the owner's)"
                )

    def _launch(
        self,
        x,
        residual,
        weight,
        eps,
        out_scale,
        out,
        res_out,
        rows,
        nw,
        quant,
        parts=("ar", "norm"),
    ):
        # parts: ("ar",) / ("norm",) run one kernel alone, for timing breakdowns
        iv = lambda t: t.view(torch.int32)
        mode = self.mode(rows)
        if mode == ONE:
            grid = triton.cdiv(nw, self.blk)
        else:
            part = triton.cdiv(triton.cdiv(nw, self.nGPU), self.blk) * self.blk
            grid = part // self.blk
        if "ar" in parts and mode == ONE and self.wave_split:
            _ar_ws_kernel[(triton.cdiv(nw, self.ws_blk),)](
                iv(x),
                iv(residual) if residual is not None else iv(x),
                iv(res_out),
                self.cnt[2],
                nw,
                *self._bases,
                RANK=self.rank,
                NGPU=self.nGPU,
                SLOT=self.slot1,
                BLK=self.ws_blk,
                HAS_RES=residual is not None,
                num_warps=self.nGPU,
            )
        elif "ar" in parts and mode == TWO and self.wave_split:
            part = triton.cdiv(triton.cdiv(nw, self.nGPU), self.ws_blk) * self.ws_blk
            _ar_ws2_kernel[(part // self.ws_blk,)](
                iv(x),
                iv(residual) if residual is not None else iv(x),
                iv(res_out),
                self.cnt[3],
                nw,
                *self._bases,
                RANK=self.rank,
                NGPU=self.nGPU,
                SLOT=self.slot2,
                BLK=self.ws_blk,
                HAS_RES=residual is not None,
                BASE=self.base2,
                num_warps=self.nGPU,
            )
        elif "ar" in parts:
            _ar_kernel[(grid,)](
                iv(x),
                iv(residual) if residual is not None else iv(x),
                iv(res_out),
                self.cnt[mode - 1],
                nw,
                self.dbg,
                *self._bases,
                RANK=self.rank,
                NGPU=self.nGPU,
                SLOT=self.slot,
                BLK=self.blk,
                MODE=mode,
                HAS_RES=residual is not None,
                MAXIT=self.maxit,
                num_warps=self.num_warps,
            )
        if "norm" in parts:
            _norm_kernel[(rows,)](
                iv(res_out),
                iv(weight),
                out.view(torch.int16) if quant else iv(out),
                out_scale if quant else self.cnt,
                eps,
                W=self.words,
                QUANT=quant,
                FP8_MAX=float(torch.finfo(torch.float8_e4m3fn).max),
                num_warps=self.norm_warps,
            )
