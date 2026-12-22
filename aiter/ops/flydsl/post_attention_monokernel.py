# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The post-attention monokernel: the self-attention output op under Ulysses parallelism.

After attention each rank holds the output of its local heads for every rank's tokens. One
call quantizes it to MXFP6 for the output projection, sends every peer its tokens' rows on
the copy engines and runs the projection as one persistent A6W6 GEMM, launched behind the
send, whose workgroups wait on the device for every peer's rows and start once they have all
landed (``compile_a6w6_host_4w(k_wait=W)``): the output all-to-all and the
projection's own quantize are gone. It returns the projection of this rank's tokens, bias included,
``[rows, out_features]`` BF16, or with a residual and a gate ``bf16(residual + gate *
projection)`` from the GEMM's epilogue.

Layout: the attention output, ``[W * rows, heads_local * 128]`` BF16 with rank p's tokens in
rows ``[p * rows, (p + 1) * rows)``, is quantized as one block (``quant_mxfp6_gemm``): W
chunks of ``rows / 256`` row blocks of ``heads_local + PADK`` tiles, chunk p holding rank p's
rows. Chunk p goes to rank p as K slice ``rank`` of its projection input, so slice c of a
rank's input holds rank c's heads, in the output all-to-all's head order (head
``c * heads_local + h``): the weight is the projection's own in the host's row order
(``host_weight_order``). The GEMM reads this rank's own slice where the quantize wrote it
(its ``self_delta``).

``gemm="a4w4"`` runs the projection on the A4W4 host instead, on MXFP4: the quantize
(``post_attention_monokernel_quant``) writes chunk p K-half-major, one plane per head, so
that it is slice ``rank`` of rank p's A as the consumer reads it (``compile_a4w4_host_4w(
a_half_major=True)``); the A6W6 layout's 128-wide K tiles align with the heads, the A4W4
host's 256-wide ones do not. Each code and scale is AITER's MXFP4 quantize's for its row,
so the result is the A4W4 host's on the output all-to-all's result quantized as the MXFP4
linear does. This rank's own chunk goes straight to its slice of the receive buffer.

Protocol: call n (from 1) runs on the caller's stream as the quantize into the source buffer
of n's parity; the send (``post_attention_monokernel_send``), which posts every peer its
chunk and then a copy of n into the peer's flag for this rank, on the peer's copy queue, and
returns; and the consumer GEMM, whose workgroups wait for every peer's flag to reach n. The
flags carry the call number, so nothing resets them.

Every buffer is double-buffered by call parity, and two calls of one parity are far enough
apart. A peer copies call n + 2's chunk into this rank's receive buffer of n's parity only
after its GEMM for n + 1, which waited for this rank's flag for n + 1, which this rank posts
after its GEMM for n. And this rank's quantize for n + 2 overwrites its source buffer of n's
parity only after its GEMM for n + 1, which waited for every peer's flag for n + 1, which
each peer posted after its GEMM for n had seen this rank's flag for n, which the engines
copied after the data of n: by then nothing reads the source of n, nor the call number word
the flags of n copied.

Memory: every buffer is in the session's MORI window, uncached where that can be checked (a
configuration known to make it cached is refused). The copy engines read memory, so in case
it is cached anyway a kernel writes every XCD's L2 back between the quantize and the send;
the peers' copies land in memory behind this rank's L2s, and the GEMM reads them only after
its system-scope acquire of their flags.
"""

import os
import warnings

import flydsl.expr as fx
import torch
import torch.distributed as dist

from aiter.jit.utils.chip_info import get_cdna4_num_xcds, get_cu_num, get_gfx_runtime

from .kernels.gemm_a6w6_4wave import (
    BLOCK_M,
    BLOCK_N,
    PADK,
    SCALE_TILE_BYTES,
    TILE_BYTES,
)
from .kernels.qk_prep import HEAD_DIM
from .kernels.tensor_shim import _run_compiled

_ALIGN = 4096


def _int32(n):
    """``n`` as the Int32 it wraps to."""
    return (n + 2**31) % 2**32 - 2**31


GEMMS = ("a6w6", "a4w4")


def post_attention_monokernel_unsupported(
    *, world_size, rows, heads_local, out_features, gemm="a6w6"
):
    """Why the post-attention monokernel cannot run this configuration, or None when it can.

    ``rows`` are the tokens per rank, ``heads_local`` the heads each rank attends,
    ``out_features`` the projection's width, ``gemm`` the host (``"a6w6"`` or ``"a4w4"``).
    Callers fall back to the unfused path on a reason.

    Precondition: the ``world_size`` ranks are on one node. This function cannot see the
    group; the constructor checks that every rank reaches every peer by load/store.
    """
    if get_gfx_runtime() != "gfx950":
        return f"needs gfx950, got {get_gfx_runtime()}"
    try:
        import mori.cco  # noqa: F401
    except ImportError:
        return "needs MORI with CCO"
    from ..communication import sdma_env_refusal

    refusal = sdma_env_refusal()
    if refusal is not None:
        return refusal
    if world_size not in (2, 4, 8):
        return f"world_size must be 2, 4 or 8, got {world_size}"
    if rows <= 0 or rows % BLOCK_M:
        return f"rows per rank must be a positive multiple of {BLOCK_M}, got {rows}"
    if heads_local <= 0:
        return f"heads_local must be positive, got {heads_local}"
    if out_features <= 0 or out_features % BLOCK_N:
        return (
            f"out_features must be a positive multiple of {BLOCK_N}, got {out_features}"
        )
    if gemm not in GEMMS:
        return f"gemm must be one of {GEMMS}, got {gemm!r}"
    if gemm == "a4w4":
        from .kernels.post_attention_monokernel_quant import mxfp4_chunk_sizes

        # The GEMM's A, the W chunks, past the 2 GiB its Int32 byte offsets reach.
        if max(mxfp4_chunk_sizes(rows, heads_local)) * world_size > 2**31:
            return "the GEMM's A is past the 2 GiB its Int32 byte offsets reach"
        return None
    from aiter.ops.gemm_op_a6w6 import mxfp6_gemm_pack_size

    # The GEMM's A, the attention output quantized as one block, past the 2 GiB its Int32
    # byte offsets reach.
    try:
        mxfp6_gemm_pack_size(world_size * rows, heads_local * HEAD_DIM)
    except ValueError as e:
        return f"the GEMM's A: {e}"
    return None


class PostAttentionMonokernel:
    """The post-attention monokernel on one rank of a Ulysses group, for one shape.

    Owns the MORI CCO communicator and window (``SdmaWindow``: the receive and the source
    buffers, one of each per call parity, the flags and the call number words), the send and
    the consumer GEMMs. Every rank of ``group`` constructs it with the same arguments and
    calls it in the same order on one stream; no rank may skip a call, as every peer's GEMM
    waits for its chunk. The group must be on one node.

    A call's GEMM spins on the peers' flags, which each peer's send posts before its own
    GEMM on its stream: unlike the pre-attention monokernel, a call needs no residency
    of its workgroups. A call cannot be captured in a CUDA graph: its number and parity
    advance on the host.

    ``rows``: tokens per rank, a multiple of 256. ``heads_local``: the heads each rank
    attends, 128 channels each. ``out_features``: the projection's width, a multiple of 256.
    ``gemm``: the host, ``"a6w6"`` (MXFP6) or ``"a4w4"`` (MXFP4).

    Debug: AITER_A2A_SPIN_TIMEOUT_ITERS=N (default 0, off), as for the Attention A2A ops,
    makes the GEMM's wait for a peer's flag trap after N polls instead of hanging.
    """

    def __init__(
        self, *, rank, world_size, rows, heads_local, out_features, group, gemm="a6w6"
    ):
        from ..communication import SdmaWindow
        from .kernels.gemm_a4w4_4wave_host import compile_a4w4_host_4w
        from .kernels.gemm_a6w6_4wave_host import compile_a6w6_host_4w
        from .kernels.post_attention_monokernel_quant import (
            compile_mxfp4_half_major_quant,
            mxfp4_chunk_sizes,
        )
        from .kernels.post_attention_monokernel_send import (
            compile_l2_writeback,
            compile_post_attention_send,
        )

        reason = post_attention_monokernel_unsupported(
            world_size=world_size,
            rows=rows,
            heads_local=heads_local,
            out_features=out_features,
            gemm=gemm,
        )
        if reason is not None:
            raise ValueError(f"post-attention monokernel: {reason}")
        if group is None or group.size() != world_size or dist.get_rank(group) != rank:
            raise ValueError(
                "group must be the Ulysses process group, with size world_size and this "
                "process at rank"
            )
        self.rank, self.world_size, self.rows = rank, world_size, rows
        self.heads_local, self.out_features, self.gemm = heads_local, out_features, gemm
        self.K = world_size * heads_local * HEAD_DIM
        self.device = torch.device("cuda", torch.cuda.current_device())
        workgroups, xcds = get_cu_num(), get_cdna4_num_xcds()
        config = (rows, heads_local, out_features, workgroups, xcds, gemm)
        configs = [None] * world_size
        dist.all_gather_object(configs, config, group=group)
        if any(c != configs[0] for c in configs):
            raise ValueError(
                f"ranks disagree on the post-attention monokernel configuration: {configs}"
            )

        blocks = rows // BLOCK_M
        row_tiles = heads_local + PADK
        if gemm == "a4w4":
            self.chunk, self.chunk_scale = mxfp4_chunk_sizes(rows, heads_local)
        else:
            self.chunk = blocks * row_tiles * TILE_BYTES
            self.chunk_scale = blocks * row_tiles * SCALE_TILE_BYTES
        self.codes = world_size * self.chunk
        scales = world_size * self.chunk_scale
        # The window: the receive buffers of parities 0 and 1, then the source buffers of
        # parities 0 and 1, each the codes and then the scales; the flags, one Int32 per
        # sender; the call number words, one per parity.
        parity_bytes = -(-(self.codes + scales) // _ALIGN) * _ALIGN
        source, flags = 2 * parity_bytes, 4 * parity_bytes
        values = flags + -(-4 * world_size // _ALIGN) * _ALIGN
        window_bytes = values + _ALIGN
        self.calls = 0
        self._stream = None
        self.sdma = None
        # A construction that fails from here on releases this rank's communicator
        # alone: the other ranks may be waiting in the barrier at the end.
        try:
            self.sdma = SdmaWindow(
                group=group,
                rank=rank,
                world_size=world_size,
                nbytes=window_bytes,
                owner="post-attention monokernel",
            )
            buffer = self.sdma.buffer
            # Tensors of their own: the GEMM addresses A and its scales from their starts.
            self._recv = [
                (
                    buffer(p * parity_bytes, self.codes),
                    buffer(p * parity_bytes + self.codes, scales),
                )
                for p in range(2)
            ]
            self._source = [
                (
                    buffer(source + p * parity_bytes, self.codes),
                    buffer(source + p * parity_bytes + self.codes, scales),
                )
                for p in range(2)
            ]
            self._flags = buffer(flags, 4 * world_size).view(torch.int32)
            # The GEMM's self_delta: from slice ``rank`` of a receive buffer to the source's of
            # the same parity, for the codes and the scales alike.
            self._self_delta = source
            self._writeback = compile_l2_writeback(xcds=xcds)
            self._send = compile_post_attention_send(
                rank=rank,
                world_size=world_size,
                chunk=self.chunk,
                chunk_scale=self.chunk_scale,
                recv=0,
                source=source,
                parity_bytes=parity_bytes,
                flags=flags,
                values=values,
            )
            consumer = {
                "K": self.K,
                "num_cu": workgroups,
                "bias": True,
                "k_wait": world_size,
                "spin_timeout_iters": int(
                    os.environ.get("AITER_A2A_SPIN_TIMEOUT_ITERS", "0")
                ),
            }
            if gemm == "a4w4":
                self._quant = compile_mxfp4_half_major_quant(
                    rank=rank,
                    world_size=world_size,
                    rows=rows,
                    heads_local=heads_local,
                )
                compile_host = compile_a4w4_host_4w
                consumer["a_half_major"] = True
            else:
                compile_host = compile_a6w6_host_4w
                consumer["a_tile_strides"] = (row_tiles, blocks * row_tiles)
                consumer["a_slice_tiles"] = heads_local
            self._gemms = {
                (False, False): compile_host(**consumer),
                (True, False): compile_host(**consumer, residual_gate=True),
                (True, True): compile_host(
                    **consumer, residual_gate=True, gate_ones=True
                ),
            }
            torch.cuda.synchronize()
            self.sdma.barrier()
        except BaseException:
            self._release()
            raise

    def __call__(self, attention, weight, weight_scale, bias, residual=None, gate=None):
        """One call: the projection of this rank's tokens, ``[rows, out_features]`` BF16.

        ``attention``: this rank's attention output for its local heads, every rank's tokens,
        contiguous BF16 of ``W * rows * heads_local * 128`` elements in ``[W * rows,
        heads_local, 128]`` order. ``weight`` and ``weight_scale``: the projection's rows in
        the host layout (``w[host_weight_order(out_features)]``), packed by
        ``quant_mxfp6_gemm``, or on the A4W4 host quantized by ``get_hip_quant(QuantType.
        per_1x32)(w, shuffle=True)`` with the codes then ``shuffle_weight(layout=(16, 16))``
        (the dtypes or their bytes). ``bias``: FP32 ``[out_features]``. With ``residual``
        (BF16 ``[rows, out_features]``, contiguous): ``bf16(residual + gate *
        projection)``, ``gate`` FP32 ``[out_features]`` or None for ones.
        """
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "post-attention monokernel: a call cannot be captured in a CUDA graph, as "
                "its number and receive parity advance on the host"
            )
        current = torch.cuda.current_stream()
        if self._stream is not None and current.cuda_stream != self._stream:
            raise RuntimeError(
                "post-attention monokernel: every call must be on the stream of the first, "
                "which orders a call's buffers against the calls two before and after it"
            )
        rows, n, width = self.rows, self.out_features, self.heads_local * HEAD_DIM
        if self.gemm == "a4w4":
            from aiter.utility import dtypes

            # The weight's MXFP4 codes and its shuffled scales (out_features a multiple
            # of 256 and K of 256 leave no padding).
            w_sizes = (n * self.K // 2, n * self.K // 32)
            w_dtypes = ((dtypes.fp4x2, torch.uint8), (dtypes.fp8_e8m0, torch.uint8))
        else:
            from aiter.ops.gemm_op_a6w6 import mxfp6_gemm_pack_size

            w_sizes = mxfp6_gemm_pack_size(n, self.K)
            w_dtypes = ((torch.uint8,), (torch.uint8,))
        operands = [
            ("attention", attention, (torch.bfloat16,), self.world_size * rows * width),
            ("weight", weight, w_dtypes[0], w_sizes[0]),
            ("weight_scale", weight_scale, w_dtypes[1], w_sizes[1]),
            ("bias", bias, (torch.float32,), n),
        ]
        if residual is not None:
            operands.append(("residual", residual, (torch.bfloat16,), rows * n))
            if gate is not None:
                operands.append(("gate", gate, (torch.float32,), n))
        elif gate is not None:
            raise ValueError("gate needs a residual")
        for name, tensor, allowed, numel in operands:
            if (
                tensor.dtype not in allowed
                or tensor.numel() != numel
                or not tensor.is_contiguous()
                or tensor.device != self.device
            ):
                raise ValueError(
                    f"{name} must be a contiguous {' or '.join(map(str, allowed))} "
                    f"tensor of {numel} elements on {self.device}"
                )
        self._stream = current.cuda_stream
        self.calls += 1
        call, parity = _int32(self.calls), self.calls & 1
        stream = fx.Stream(current)
        codes, scales = self._source[parity]
        if self.gemm == "a4w4":
            recv_codes, recv_scales = self._recv[parity]
            _run_compiled(
                self._quant,
                attention.data_ptr(),
                codes.data_ptr(),
                scales.data_ptr(),
                recv_codes.data_ptr(),
                recv_scales.data_ptr(),
                stream,
            )
        else:
            from aiter.ops.gemm_op_a6w6 import quant_mxfp6_gemm_hip_out

            quant_mxfp6_gemm_hip_out(
                attention.view(self.world_size * rows, width), codes, scales
            )
        _run_compiled(self._writeback, stream)
        _run_compiled(
            self._send, self.sdma.dev_comm.ptr, self.sdma.win.handle, call, stream
        )
        out = torch.empty((rows, n), dtype=torch.bfloat16, device=self.device)
        a, a_scale = self._recv[parity]
        runtime = {"flags": self._flags.data_ptr(), "target": call, "me": self.rank}
        if self.gemm == "a6w6":
            runtime["self_delta"] = self._self_delta
        if residual is not None:
            runtime["residual"] = residual.data_ptr()
            if gate is not None:
                runtime["gate"] = gate.data_ptr()
        gemm = self._gemms[
            (residual is not None, residual is not None and gate is None)
        ]
        _run_compiled(
            gemm,
            a,
            weight.view(torch.uint8).view(-1),
            out.view(-1),
            a_scale,
            weight_scale.view(torch.uint8).view(-1),
            bias,
            bias[:1],
            bias[:1],
            *gemm.slots(**runtime),
            rows,
            n,
            stream,
        )
        return out

    def close(self):
        """Collective: every rank calls it after its last call. The session is unusable
        after it; a second call does nothing. No copy is in flight by then: each one a send
        posts lands before a peer's GEMM of that call finishes, and the window is freed
        only after every rank's last GEMM has."""
        sdma = getattr(self, "sdma", None)
        if sdma is not None:
            sdma.close()

    def _release(self):
        """This rank's communicator and what it holds, without meeting the other ranks."""
        sdma = getattr(self, "sdma", None)
        if sdma is not None:
            sdma.release()

    def __del__(self):
        sdma = getattr(self, "sdma", None)
        if sdma is not None and sdma.comm is not None:
            warnings.warn(
                "PostAttentionMonokernel was not closed; its communicator, window and "
                "SDMA queues leak. Call close() on every rank.",
                ResourceWarning,
                stacklevel=2,
            )
