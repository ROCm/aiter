# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The post-attention monokernel: the self-attention output op under Ulysses parallelism.

After attention each rank holds the output of its local heads for every rank's tokens. One
call quantizes it for the output projection, to MXFP6 or INT8 (``gemm``), sends every peer
its tokens' rows on the copy engines and runs the projection as one persistent GEMM, launched
behind the send, whose workgroups wait on the device for every peer's rows and start once they
have all landed (``compile_a6w6_host_4w(k_wait=W)``, ``compile_int8_gemm_4w(k_wait=W)``): the
output all-to-all and the projection's own quantize are gone. It returns the projection of
this rank's tokens, bias included, ``[rows, out_features]`` BF16, or with a residual and a
gate ``bf16(residual + gate * projection)`` from the GEMM's epilogue.

Layout: the attention output, ``[W * rows, heads_local * 128]`` BF16 with rank p's tokens in
rows ``[p * rows, (p + 1) * rows)``, is quantized as one block (``quant_mxfp6_gemm``): W
chunks of ``rows / 256`` row blocks of ``heads_local + PADK`` tiles, chunk p holding rank p's
rows. Chunk p goes to rank p as K slice ``rank`` of its projection input, so slice c of a
rank's input holds rank c's heads, in the output all-to-all's head order (head
``c * heads_local + h``): the weight is the projection's own in the host's row order
(``host_weight_order``). The GEMM reads this rank's own slice where the quantize wrote it
(its ``self_delta``).

INT8 has one scale per row over all of K, which no rank sees before the exchange. Its
quantize is therefore two kernels around an exchange of the rows' largest magnitudes
(``kernels.post_attention_monokernel_int8``): each rank sends every peer its maxima of all the
rows, and the second kernel waits for the peers' on the device. A chunk is then ``[rows,
heads_local * 128]`` with no padding; the quantize writes this rank's own straight into its
slice of the receive buffer, and no scales are sent, as every rank makes those of its tokens.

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

The INT8 maxima have flags and call number words of their own and follow the same argument: a
rank writes and sends its maxima for n + 2 after its GEMM for n + 1, which waited for every
peer's flag for n + 1, which each peer posted after its quantize for n had seen this rank's
maxima for n and read them. No wait can deadlock: each is for sends that every rank posts
before it waits in the same call.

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
GEMMS = ("a6w6", "int8")


def _aligned(nbytes):
    return -(-nbytes // _ALIGN) * _ALIGN


def _int32(n):
    """``n`` as the Int32 it wraps to."""
    return (n + 2**31) % 2**32 - 2**31


def post_attention_monokernel_unsupported(
    *, world_size, rows, heads_local, out_features, gemm="a6w6"
):
    """Why the post-attention monokernel cannot run this configuration, or None when it can.

    ``rows`` are the tokens per rank, ``heads_local`` the heads each rank attends,
    ``out_features`` the projection's width, ``gemm`` its format, one of ``GEMMS``. Callers
    fall back to the unfused path on a reason.

    Precondition: the ``world_size`` ranks are on one node. This function cannot see the
    group; the constructor checks that every rank reaches every peer by load/store.
    """
    if gemm not in GEMMS:
        return f"gemm must be one of {GEMMS}, got {gemm!r}"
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
    if gemm == "int8":
        return _int8_unsupported(world_size, rows, heads_local, out_features)
    from aiter.ops.gemm_op_a6w6 import mxfp6_gemm_pack_size

    # The GEMM's A, the attention output quantized as one block, past the 2 GiB its Int32
    # byte offsets reach.
    try:
        mxfp6_gemm_pack_size(world_size * rows, heads_local * HEAD_DIM)
    except ValueError as e:
        return f"the GEMM's A: {e}"
    return None


def _int8_unsupported(world_size, rows, heads_local, out_features):
    from .gemm_a8w8_bpreshuffle_4wave import MAX_K

    k = world_size * heads_local * HEAD_DIM
    if k > MAX_K:
        return f"the INT8 GEMM's K must be at most {MAX_K}, got {k}"
    # The kernels address the BF16 attention output and the weight by Int32 byte offsets.
    if max(2 * rows, out_features) * k >= 2**31:
        return (
            f"the attention output ({rows} x {k} BF16) and the weight ({out_features} x {k} "
            "INT8) must each be under 2 GiB"
        )
    return None


class PostAttentionMonokernel:
    """The post-attention monokernel on one rank of a Ulysses group, for one shape.

    Owns the MORI CCO communicator and window (``SdmaWindow``: the receive and the source
    buffers, one of each per call parity, the flags and the call number words), the send and
    the consumer GEMMs. Every rank of ``group`` constructs it with the same arguments and
    calls it in the same order on one stream; no rank may skip a call, as every peer's GEMM
    waits for its chunk. The group must be on one node.

    A call's GEMM, and its INT8 quantize, spin on the peers' flags, which each peer's send
    posts before its own wait on its stream: unlike the pre-attention monokernel, a call needs
    no residency of its workgroups. A call cannot be captured in a CUDA graph: its number and
    parity advance on the host.

    ``rows``: tokens per rank, a multiple of 256. ``heads_local``: the heads each rank
    attends, 128 channels each. ``out_features``: the projection's width, a multiple of 256.
    ``gemm``: the projection's format, ``"a6w6"`` (MXFP6) or ``"int8"``.

    Debug: AITER_A2A_SPIN_TIMEOUT_ITERS=N (default 0, off), as for the Attention A2A ops,
    makes a wait for a peer's flag trap after N polls instead of hanging.
    """

    def __init__(
        self,
        *,
        rank,
        world_size,
        rows,
        heads_local,
        out_features,
        group,
        gemm="a6w6",
    ):
        from ..communication import SdmaWindow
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
        self.heads_local, self.out_features = heads_local, out_features
        self.gemm = gemm
        self.K = world_size * heads_local * HEAD_DIM
        self.device = torch.device("cuda", torch.cuda.current_device())
        workgroups, xcds = get_cu_num(), get_cdna4_num_xcds()
        config = (rows, heads_local, out_features, gemm, workgroups, xcds)
        configs = [None] * world_size
        dist.all_gather_object(configs, config, group=group)
        if any(c != configs[0] for c in configs):
            raise ValueError(
                f"ranks disagree on the post-attention monokernel configuration: {configs}"
            )

        int8 = gemm == "int8"
        blocks = rows // BLOCK_M
        row_tiles = heads_local + PADK
        if int8:
            self.chunk, self.chunk_scale = rows * heads_local * HEAD_DIM, 0
        else:
            self.chunk = blocks * row_tiles * TILE_BYTES
            self.chunk_scale = blocks * row_tiles * SCALE_TILE_BYTES
        self.codes = world_size * self.chunk
        scales = world_size * self.chunk_scale
        # The window: the receive buffers of parities 0 and 1, then the source buffers of
        # parities 0 and 1, each the codes and then the scales; the flags, one Int32 per
        # sender; the call number words, one per parity. INT8 adds the row maxima of parities
        # 0 and 1, FP32 [W, W * rows] with sender c's in row c, and their flags and words.
        parity_bytes = _aligned(self.codes + scales)
        source, flags = 2 * parity_bytes, 4 * parity_bytes
        values = flags + _aligned(4 * world_size)
        window_bytes = values + _ALIGN
        maxima, maxima_chunk = window_bytes, 4 * world_size * rows
        maxima_bytes = _aligned(world_size * maxima_chunk)
        maxima_flags = maxima + 2 * maxima_bytes
        maxima_values = maxima_flags + _aligned(4 * world_size)
        if int8:
            window_bytes = maxima_values + _ALIGN
        spin_timeout_iters = int(os.environ.get("AITER_A2A_SPIN_TIMEOUT_ITERS", "0"))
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
            def codes_and_scales(offset):
                codes = buffer(offset, self.codes)
                if int8:
                    # The row scales are made and read on this rank's stream alone.
                    return codes.view(torch.int8), row_scales
                return codes, buffer(offset + self.codes, scales)

            row_scales = torch.empty(rows if int8 else 0, device=self.device)
            self._recv = [codes_and_scales(p * parity_bytes) for p in range(2)]
            self._source = [
                codes_and_scales(source + p * parity_bytes) for p in range(2)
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
            if int8:
                from .kernels.post_attention_monokernel_int8 import (
                    compile_row_maxima,
                    compile_row_quantize,
                )

                shape = {
                    "world_size": world_size,
                    "rows": rows,
                    "heads_local": heads_local,
                }
                self._maxima = [
                    buffer(maxima + p * maxima_bytes, world_size * maxima_chunk)
                    for p in range(2)
                ]
                self._maxima_chunk = maxima_chunk
                self._maxima_flags = buffer(maxima_flags, 4 * world_size).view(
                    torch.int32
                )
                self._row_maxima = compile_row_maxima(**shape)
                self._send_maxima = compile_post_attention_send(
                    rank=rank,
                    world_size=world_size,
                    chunk=maxima_chunk,
                    chunk_scale=0,
                    recv=maxima,
                    source=maxima,
                    parity_bytes=maxima_bytes,
                    flags=maxima_flags,
                    values=maxima_values,
                    broadcast=True,
                )
                self._row_quantize = compile_row_quantize(
                    rank=rank,
                    num_cu=workgroups,
                    spin_timeout_iters=spin_timeout_iters,
                    **shape,
                )
            consumer = {
                "K": self.K,
                "num_cu": workgroups,
                "bias": True,
                "a_slice_tiles": heads_local,
                "k_wait": world_size,
                "spin_timeout_iters": spin_timeout_iters,
            }
            if int8:
                from .kernels.gemm_a8w8_int8_4wave import (
                    compile_int8_gemm_4w as compile_gemm,
                )
            else:
                from .kernels.gemm_a6w6_4wave_host import (
                    compile_a6w6_host_4w as compile_gemm,
                )

                consumer["a_tile_strides"] = (row_tiles, blocks * row_tiles)
            self._gemms = {
                (False, False): compile_gemm(**consumer),
                (True, False): compile_gemm(**consumer, residual_gate=True),
                (True, True): compile_gemm(
                    **consumer, residual_gate=True, gate_ones=True
                ),
            }
            torch.cuda.synchronize()
            self.sdma.barrier()
        except BaseException:
            self._release()
            raise

    def _quantize(self, attention, call, parity, stream):
        """This rank's attention output as the chunks of ``call`` that the send copies."""
        codes, scales = self._source[parity]
        if self.gemm == "a6w6":
            from aiter.ops.gemm_op_a6w6 import quant_mxfp6_gemm_hip_out

            quant_mxfp6_gemm_hip_out(
                attention.view(self.world_size * self.rows, -1), codes, scales
            )
            return
        x, maxima = attention.data_ptr(), self._maxima[parity].data_ptr()
        _run_compiled(
            self._row_maxima, x, maxima + self.rank * self._maxima_chunk, stream
        )
        _run_compiled(self._writeback, stream)
        _run_compiled(
            self._send_maxima,
            self.sdma.dev_comm.ptr,
            self.sdma.win.handle,
            call,
            stream,
        )
        _run_compiled(
            self._row_quantize,
            x,
            maxima,
            self._maxima_flags.data_ptr(),
            call,
            codes.data_ptr(),
            self._recv[parity][0].data_ptr(),
            scales.data_ptr(),
            stream,
        )

    def _weight_operands(self, weight, weight_scale, bias):
        """``(name, tensor, dtype, elements)`` of the projection's own operands."""
        n = self.out_features
        if self.gemm == "int8":
            if bias is not None:
                raise ValueError("an INT8 projection's bias goes behind its scales")
            return [
                ("weight", weight, torch.int8, n * self.K),
                ("weight_scale", weight_scale, torch.float32, 2 * n),
            ]
        from aiter.ops.gemm_op_a6w6 import mxfp6_gemm_pack_size

        sizes = mxfp6_gemm_pack_size(n, self.K)
        return [
            ("weight", weight, torch.uint8, sizes[0]),
            ("weight_scale", weight_scale, torch.uint8, sizes[1]),
            ("bias", bias, torch.float32, n),
        ]

    def __call__(self, attention, weight, weight_scale, bias, residual=None, gate=None):
        """One call: the projection of this rank's tokens, ``[rows, out_features]`` BF16.

        ``attention``: this rank's attention output for its local heads, every rank's tokens,
        contiguous BF16 of ``W * rows * heads_local * 128`` elements in ``[W * rows,
        heads_local, 128]`` order. ``weight`` and ``weight_scale``: the projection's rows in
        the host layout (``w[host_weight_order(out_features)]``), packed by
        ``quant_mxfp6_gemm``. ``bias``: FP32 ``[out_features]``. With ``residual`` (BF16
        ``[rows, out_features]``, contiguous): ``bf16(residual + gate * projection)``,
        ``gate`` FP32 ``[out_features]`` or None for ones.

        For ``gemm="int8"`` the projection's operands are ``int8_host_ops``' instead:
        ``weight`` INT8 in ``shuffle_weight(layout=(16, 16))``, ``weight_scale`` its
        ``columns``, FP32 ``[2 * out_features]``: the scales, then the bias; ``bias`` None.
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
        rows, n = self.rows, self.out_features
        operands = [
            ("attention", attention, torch.bfloat16, rows * self.K),
            *self._weight_operands(weight, weight_scale, bias),
        ]
        if residual is not None:
            operands.append(("residual", residual, torch.bfloat16, rows * n))
            if gate is not None:
                operands.append(("gate", gate, torch.float32, n))
        elif gate is not None:
            raise ValueError("gate needs a residual")
        for name, tensor, dtype, numel in operands:
            if (
                tensor.dtype != dtype
                or tensor.numel() != numel
                or not tensor.is_contiguous()
                or tensor.device != self.device
            ):
                raise ValueError(
                    f"{name} must be a contiguous {dtype} tensor of {numel} elements on "
                    f"{self.device}"
                )
        self._stream = current.cuda_stream
        self.calls += 1
        call, parity = _int32(self.calls), self.calls & 1
        stream = fx.Stream(current)
        self._quantize(attention, call, parity, stream)
        _run_compiled(self._writeback, stream)
        _run_compiled(
            self._send, self.sdma.dev_comm.ptr, self.sdma.win.handle, call, stream
        )
        out = torch.empty((rows, n), dtype=torch.bfloat16, device=self.device)
        a, a_scale = self._recv[parity]
        slots = {"flags": self._flags.data_ptr(), "target": call, "me": self.rank}
        columns = (weight_scale.view(-1),)
        if self.gemm == "a6w6":
            slots["self_delta"] = self._self_delta
            columns += (bias, bias[:1], bias[:1])
        if residual is not None:
            slots["residual"] = residual.data_ptr()
            if gate is not None:
                slots["gate"] = gate.data_ptr()
        gemm = self._gemms[
            (residual is not None, residual is not None and gate is None)
        ]
        _run_compiled(
            gemm,
            a,
            weight.view(-1),
            out.view(-1),
            a_scale,
            *columns,
            *gemm.slots(**slots),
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
