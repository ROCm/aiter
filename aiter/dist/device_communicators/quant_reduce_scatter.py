"""
* Copyright (C) Advanced Micro Devices, Inc. All rights reserved.
*
* Licensed under the MIT License.

Two-rank first-dim reduce-scatter with a quantized peer half, for the MoE
combine under attention DP 2 + expert parallel 2: each rank holds its partial
of all 2R rows, [2R, H] bf16, and gets the sum of both ranks' partials for its
own R rows, [R, H] bf16 (rank r owns rows [r*R, (r+1)*R)).

Supported on gfx950 (MI350X/MI355X) only, where it was measured; construction
refuses any other GPU. The software fp6 codec the kernel compiles for other
targets is not a fast path: on an MI308X (gfx942) pair a review measured it
about 10x slower than AITER's bf16 custom reduce-scatter (21.86 vs 2.21 us at
R=108, H=5120; 93.85 vs 11.80 us at R=768), so it is not offered there.

At decode sizes (R in the tens to hundreds, H 5120) a bf16 reduce-scatter
between two GPUs is bound by their xGMI link, so only fewer bytes make it
faster. Each rank quantizes only the rows its peer owns, to FP6 (OCP e2m3,
RNE) with one bf16 scale a 64 values (amax / 7.5 rounded up), into its own IPC
staging buffer; the peer reads them, adds its own exact bf16 half in fp32 and
rounds once. That is 0.39x the bf16 bytes, in one kernel with one barrier of
the CustomAllreduce signal protocol (csrc/kernels/quant_reduce_scatter.cu).

Error: per output row, at most (2^-4 + 2^-8) of max(|a| + |b|) over the row,
the row-max-relative bound an e4m3 payload meets; small values lose more
precision than with e4m3 (e2m3 has 2 exponent bits). Not bitwise equal to a
bf16 reduce-scatter. The output of a row depends only on that row's partials,
and is the same run to run.

Stream order: every kernel on this CustomAllreduce's signals (its all-reduces
and this reduce-scatter) must run in one stream order on each rank, and both
ranks must make the same calls in the same order. The two staging slots are
reused on that assumption; a call on a side stream while another kernel on the
same signals runs on the compute stream can hang or read a slot being
rewritten.

    qrs = QuantReduceScatter(ca_comm, hidden=5120, max_rows=1024)
    Collective: both ranks construct it, with the same hidden, max_rows and
    hw_cvt (each rank reads the peer's staging buffer at its own layout).
    qrs.supports(inp, out) -> bool   whether the call can take this path
    qrs(inp, out)                    inp [2R, H] bf16 (not modified), out [R, H]
    It registers no buffers, so it needs no capture of its own: capture it in
    a CUDA graph like any kernel (for example inside graph_capture()).
"""

import torch

from ...jit.utils.chip_info import get_gfx_runtime_for_device
from ...ops.quant_reduce_scatter import two_rank_quant_reduce_scatter
from .custom_all_reduce import IPCBufferPool

_HIDDENS = (4096, 5120, 7168, 8192)
_ARCH = "gfx950"
_KEY = "quant_reduce_scatter"
_CODE_BYTES, _SCALE_BYTES = 768, 32  # per 1024 values


class QuantReduceScatter:
    """ca_comm: an enabled 2-rank aiter CustomAllreduce on the IPC buffer pool
    transport, on a gfx950 GPU. hidden, max_rows: the staging buffer holds
    max_rows rows of hidden values (a call with another hidden in
    4096/5120/7168/8192 fits when its rows x hidden do). hw_cvt: gfx950's
    hardware fp6 converts; False forces the software codec (the two codecs lay
    out the codes differently). One instance per CustomAllreduce: its staging
    buffer is that pool's entry "quant_reduce_scatter", freed with the pool.

    Construction is collective: both ranks must call it with the same hidden,
    max_rows and hw_cvt, because a rank reads the peer's staging buffer at its
    own layout. The ranks exchange them once, through the pool's key-value
    store, and both raise ValueError if they differ. It raises RuntimeError on
    both ranks, before allocating anything, when a GPU is not gfx950."""

    def __init__(
        self, ca_comm, hidden: int = 5120, max_rows: int = 1024, hw_cvt: bool = True
    ):
        if ca_comm is None or ca_comm.disabled:
            raise ValueError("QuantReduceScatter needs an enabled CustomAllreduce")
        if ca_comm.world_size != 2:
            raise ValueError(
                f"QuantReduceScatter is for 2 ranks, not {ca_comm.world_size}"
            )
        pool = ca_comm._pool
        if not isinstance(pool, IPCBufferPool):
            raise TypeError(
                "QuantReduceScatter needs the CustomAllreduce IPC buffer pool transport"
            )
        if _KEY in pool:
            raise ValueError("this CustomAllreduce already has a QuantReduceScatter")
        # Exchange what the ranks must agree on before any rank raises on its
        # own arguments, so a rank is never left waiting for a peer that raised.
        arch = get_gfx_runtime_for_device(ca_comm.device)
        mine = (arch, hidden, max_rows, hw_cvt)
        theirs = pool.all_gather_object(mine)[1 - ca_comm.rank]
        if mine[1:] != theirs[1:]:
            raise ValueError(
                "QuantReduceScatter must be constructed with the same hidden, "
                "max_rows and hw_cvt on both ranks; this rank has "
                f"hidden={hidden}, max_rows={max_rows}, hw_cvt={hw_cvt}, its peer "
                f"hidden={theirs[1]}, max_rows={theirs[2]}, hw_cvt={theirs[3]}"
            )
        if arch != _ARCH or theirs[0] != _ARCH:
            raise RuntimeError(
                f"QuantReduceScatter supports {_ARCH} only (this rank {arch}, its "
                f"peer {theirs[0]}); it was not measured elsewhere, where the "
                "software fp6 codec is much slower than a bf16 reduce-scatter"
            )
        if hidden not in _HIDDENS:
            raise ValueError(f"hidden must be one of {_HIDDENS}, not {hidden}")
        if max_rows < 1:
            raise ValueError(f"max_rows must be >= 1, not {max_rows}")
        self.ca = ca_comm
        self.max_rows = max_rows
        self.hw_cvt = hw_cvt
        self.max_units = max_rows * hidden // 1024
        self.scale_off = self.max_units * _CODE_BYTES
        self.slot_bytes = (
            (self.scale_off + self.max_units * _SCALE_BYTES + 255) // 256 * 256
        )
        # two slots; a 2 MiB multiple keeps the uncached allocation IPC-exportable
        size = (2 * self.slot_bytes + (2 << 20) - 1) // (2 << 20) * (2 << 20)
        pool.create(_KEY, size, uncached=True)
        ptrs = pool.open_peer_buffers(_KEY)
        self.self_buf = ptrs[ca_comm.rank]
        self.peer_buf = ptrs[1 - ca_comm.rank]
        self.codec = "fp6 e2m3, bf16 scale a 64 values" + (
            " (hardware converts where available)" if hw_cvt else " (software codec)"
        )

    def supports(self, inp: torch.Tensor, out: torch.Tensor) -> bool:
        if not (
            inp.device == self.ca.device
            and out.device == self.ca.device
            and inp.dtype == torch.bfloat16
            and out.dtype == torch.bfloat16
            and inp.dim() == 2
            and out.dim() == 2
            and inp.is_contiguous()
            and out.is_contiguous()
            and inp.shape[1] == out.shape[1]
            and inp.shape[1] in _HIDDENS
            and inp.shape[0] == 2 * out.shape[0]
            and 0 < out.shape[0] * inp.shape[1] // 1024 <= self.max_units
            and inp.data_ptr() % 16 == 0
            and out.data_ptr() % 16 == 0
        ):
            return False
        # the kernel reads inp while it writes out: they must not overlap
        i0, o0 = inp.data_ptr(), out.data_ptr()
        i1 = i0 + inp.numel() * inp.element_size()
        o1 = o0 + out.numel() * out.element_size()
        return o1 <= i0 or i1 <= o0

    def __call__(self, inp: torch.Tensor, out: torch.Tensor) -> None:
        two_rank_quant_reduce_scatter(
            self.ca._ptr,
            inp,
            out,
            self.self_buf,
            self.peer_buf,
            self.scale_off,
            self.slot_bytes,
            self.hw_cvt,
        )
