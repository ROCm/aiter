# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Triton all-reduce (sum) for gfx950: TritonAllReduce, a Lamport all-reduce after aiter's
custom all-reduce (CAR), in plain Triton. Kernels: _triton_kernels/comms/triton_ar.py.

    ar = TritonAllReduce(gloo_group, max_bytes=64 << 20)   # collective
    y = ar(x)                     # bf16 / fp16, numel % 8 == 0, 16-byte aligned
    y = ar(x, fp8=True)           # lossy fp8 all-gather above one_shot_bytes
    ar.close()                    # collective

One-shot up to one_shot_bytes (64 KB), two-shot above. HIP graphs need no buffer
registration: x is only read locally. All ranks get the same bits. The device is the
current device; the rank is the rank in the group.

Every wait in the kernels has a time limit (timeout_s). A wait that passes it writes
[1, rank, program, site] into the error record of every rank (see error()), and every
rank's waits then stop: a rank that dies makes the others fail fast instead of hang.
After an error the buffers hold partial data: call reset() on all ranks.

Results on 4x MI355X (gfx950), bf16, us per call: 3.6 / 13.2 / 556 at 8 KB / 1 MB /
64 MB, vs aiter CAR 3.75 / 12.9 / 558 and RCCL 12.1 / 32.9 / 597
(op_tests/op_benchmarks/triton/bench_triton_ar.py). The fp8 mode (fp16 input) is 513
vs 558 us at 64 MB.
On 8 GPUs: 3.6 / 10.4 / 320 us at 8 KB / 1 MB / 64 MB, vs CAR 3.7 / 10.6 / 304 and
RCCL 6.8 / 19.9 / 383. The fp8 mode does not pay off on 8 GPUs (423 us at 64 MB).

Validated with Triton 3.8.0 on gfx950, with 2, 4 and 8 GPUs.
"""

import contextlib

import torch
import triton

from aiter.ops.triton._triton_kernels.comms.triton_ar import (
    SLOT_ALIGN,
    _ar_one_shot,
    _ar_two_shot,
    _ar_two_shot_fp8,
)
from aiter.ops.triton.comms.ipc_buffers import ERROR_BYTES, IpcCommBuffers

MAX_GPUS = 8  # address arguments of the kernels
BLK1 = 64  # words (2 values each) per wave row, one-shot
BLK2 = 64  # two-shot. One tile size per mode: see the kernels
FP8_BLK = 64  # the fp8 kernel's tile size (128 values: one scale group)
SITES = {
    1: "one-shot",
    2: "two-shot reduce-scatter",
    3: "two-shot all-gather",
    4: "fp8 reduce-scatter",
    5: "fp8 all-gather data",
    6: "fp8 all-gather scales",
}


def _no_buffer_ops():
    """Compile and launch with Triton's AMD buffer-ops pass off, for these kernels only.
    With it on (the Triton 3.8 default), masked inbox polls became buffer loads that
    never saw the peers' pushes. Triton before 3.8 has neither the pass on by default nor
    the knob; from 3.8 a missing knob is an error, not a silent fallback."""
    try:
        from triton import knobs

        amd = knobs.amd
        has_knob = hasattr(amd, "use_buffer_ops")
    except (ImportError, AttributeError):
        has_knob = False
    if not has_knob:
        version = tuple(int(v) for v in triton.__version__.split(".")[:2])
        if version >= (3, 8):
            raise RuntimeError(
                f"Triton {triton.__version__}: triton.knobs.amd.use_buffer_ops is "
                "missing; TritonAllReduce needs AMD buffer ops off"
            )
        return contextlib.nullcontext()

    @contextlib.contextmanager
    def scope():
        with amd.scope():
            amd.use_buffer_ops = False
            yield

    return scope()


class TritonAllReduce(IpcCommBuffers):
    """
    Sum of x over the ranks of group, on gfx950, with 2, 4 or 8 ranks. The constructor,
    reset and close are collective.

    Args:
        group: The CPU (gloo) process group of the ranks.
        max_bytes (int): The largest x, in bytes.
        one_shot_bytes (int): The largest x of the one-shot kernel.
        fp8 (bool): Allocates the inboxes of the fp8 all-gather mode, ar(x, fp8=True).
        timeout_s (float): The time limit of each wait in the kernels.
    """

    def __init__(
        self,
        group,
        max_bytes=64 << 20,
        one_shot_bytes=64 << 10,
        fp8=False,
        timeout_s=60.0,
    ):
        super().__init__(group, timeout_s)
        assert self.world in (2, 4, 8), f"group size {self.world}: 2, 4 or 8 ranks"
        assert (
            max_bytes > 0 and one_shot_bytes > 0
        ), f"max_bytes {max_bytes} and one_shot_bytes {one_shot_bytes} must be > 0"
        self.max_bytes, self.one_shot_bytes, self.fp8 = max_bytes, one_shot_bytes, fp8
        nGPU = self.world
        max_words = triton.cdiv(max_bytes, 4)
        self.slot1 = (
            triton.cdiv(min(one_shot_bytes, max_bytes) // 4, SLOT_ALIGN) * SLOT_ALIGN
        )
        self.slot2 = triton.cdiv(triton.cdiv(max_words, nGPU), SLOT_ALIGN) * SLOT_ALIGN
        self.base2 = 3 * nGPU * self.slot1
        inbox_bytes = 3 * nGPU * (self.slot1 + 2 * self.slot2) * 4
        # fp8 mode: its own reduce-scatter region and counters (rounds must not mix
        # with the bf16 two-shot), then fp8 data + one scale word per 64-word tile
        self.qslot = self.slot2 // 2 + self.slot2 // 64
        self.base_f1 = inbox_bytes // 4
        self.base_q = self.base_f1 + 3 * nGPU * self.slot2
        if fp8:
            inbox_bytes += 3 * nGPU * (self.slot2 + self.qslot) * 4
        self.inbox_bytes = inbox_bytes
        n_prog = max(self.slot1 // BLK1, self.slot2 // min(BLK2, FP8_BLK))
        # round counters: one-shot, two-shot, fp8 two-shot
        self.cnt = torch.zeros((3, n_prog), dtype=torch.int32, device=self.device)
        # the inbox starts after the error record; 0xFF is the empty mark of a slot
        self._open(ERROR_BYTES + inbox_bytes, blocks=1, fill=0xFF)
        # inbox addresses by rank (peers is rank-relative: this rank first)
        b = [
            self.peers[(r - self.rank) % self.world] + ERROR_BYTES
            for r in range(self.world)
        ]
        self._bases = b + [b[self.rank]] * (MAX_GPUS - len(b))

    def _clear(self):
        """Clears the buffers, the error record and the round counters (the counters
        and the buffers must restart together)."""
        super()._clear()
        if hasattr(self, "cnt"):
            self.cnt.zero_()
            torch.cuda.synchronize(self.device)

    def error(self):
        """[0, 0, 0, 0], or [1, rank, program, site] after a wait timed out; see SITES.
        Synchronizes the device."""
        return super().error()

    def __call__(self, x, out=None, fp8=False):
        assert x.dtype in (
            torch.bfloat16,
            torch.float16,
        ), f"x dtype {x.dtype}: bf16 or fp16 only"
        assert x.is_contiguous(), "x must be contiguous"
        assert (
            x.is_cuda and x.device == self.device
        ), f"x is on {x.device}, the op on {self.device}"
        n = x.numel()
        nbytes = n * x.element_size()
        assert n % 8 == 0, f"x has {n} values: a multiple of 8 is needed"
        assert x.data_ptr() % 16 == 0, "x must be 16-byte aligned"
        assert (
            nbytes <= self.max_bytes
        ), f"x is {nbytes} bytes, more than max_bytes {self.max_bytes}"
        out = torch.empty_like(x) if out is None else out
        # out is written with x's size: a smaller or mismatched out would be written
        # past its end
        assert (
            out.shape == x.shape and out.dtype == x.dtype
        ), f"out is {tuple(out.shape)} {out.dtype}, x {tuple(x.shape)} {x.dtype}"
        assert out.device == x.device, f"out is on {out.device}, x on {x.device}"
        assert out.is_contiguous(), "out must be contiguous"
        assert out.data_ptr() % 16 == 0, "out must be 16-byte aligned"
        if n == 0:
            return out
        nw = n // 2
        # flat first: a contiguous (8, 3) tensor cannot be viewed as int32 directly
        xi, oi = x.view(-1).view(torch.int32), out.view(-1).view(torch.int32)
        bf16 = x.dtype == torch.bfloat16
        ticks = self.timeout_us * 100  # the kernels count 100 MHz ticks
        common = {
            "RANK": self.rank,
            "NGPU": self.world,
            "BF16": bf16,
            "num_warps": self.world,
        }
        with _no_buffer_ops():
            if fp8 and nbytes > self.one_shot_bytes:
                assert self.fp8, "ar(x, fp8=True) needs TritonAllReduce(..., fp8=True)"
                part = triton.cdiv(triton.cdiv(nw, self.world), FP8_BLK) * FP8_BLK
                _ar_two_shot_fp8[(part // FP8_BLK,)](
                    xi,
                    oi,
                    self.cnt[2],
                    nw,
                    ticks,
                    *self._bases,
                    SLOT=self.slot2,
                    QSLOT=self.qslot,
                    BASE=self.base_f1,
                    QBASE=self.base_q,
                    **common,
                )
            elif nbytes <= self.one_shot_bytes:
                _ar_one_shot[(triton.cdiv(nw, BLK1),)](
                    xi,
                    oi,
                    self.cnt[0],
                    nw,
                    ticks,
                    *self._bases,
                    SLOT=self.slot1,
                    BLK=BLK1,
                    **common,
                )
            else:
                part = triton.cdiv(triton.cdiv(nw, self.world), BLK2) * BLK2
                _ar_two_shot[(part // BLK2,)](
                    xi,
                    oi,
                    self.cnt[1],
                    nw,
                    ticks,
                    *self._bases,
                    SLOT=self.slot2,
                    BLK=BLK2,
                    BASE=self.base2,
                    **common,
                )
        return out
