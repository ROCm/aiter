# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Runtime branches nest here and do not merge.
# ruff: noqa: SIM102

"""The post-attention monokernel's send: one workgroup that posts this rank's quantized
attention output to every peer on the copy engines and returns.

Thread p (p != rank) posts, on peer p's SDMA queue: chunk p's codes and then its scales,
from this rank's source buffer of the call's parity into slice ``rank`` of peer p's receive
buffer of that parity, and then a 4-byte copy of the call number into peer p's flag word for
this rank, which peer p's consumer GEMM waits for (``compile_a6w6_host_4w(k_wait=W)``). The
engine runs a queue in order, so the flag lands after the data. A MORI local signal counts
into the sender's own slots, so it cannot tell the peer. The MORI 1.2.5 release's remote
signal (``Sdma.put(remote_signal=True)``, an atomic on the peer's slot for this sender behind
the copy) could replace the flag copy and the call number words, but the 1.2.5 development
builds some images ship (1.2.5.dev7) do not have it. Nothing waits for the copies: the
stream goes on to the GEMM.

An INT8 session sends twice: every row's maxima over this rank's heads, the same to every
peer (``broadcast``), and then the codes, whose row scales each rank has made itself.

Every buffer is in the session's MORI window (``SdmaWindow``), uncached where that can be
checked (``sdma_env_refusal``). The copy engines read memory, not the L2s, so in case the
window is cached anyway, ``compile_l2_writeback``'s kernel writes every XCD's L2 back before
the send, as the pre-attention monokernel does before its puts, and the send releases its
call number word at system scope before it posts the copy that reads it.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr import const_expr

from .communication_ops_utils import _to_ptr_global
from .kernels_common import per_device_cache

THREADS = 64


@per_device_cache
def compile_post_attention_send(
    *,
    rank,
    world_size,
    chunk,
    chunk_scale,
    recv,
    source,
    parity_bytes,
    flags,
    values,
    broadcast=False,
):
    """Launcher ``(dev_comm, window, call, stream)`` of rank ``rank`` of ``world_size``.

    Each buffer holds the codes of ``world_size`` chunks of ``chunk`` bytes and then their
    scales, ``chunk_scale`` bytes each. Byte offsets in every rank's window: ``recv`` and
    ``source``, the receive and the source buffer of parity 0, parity 1's ``parity_bytes``
    further on; ``flags``, ``world_size`` Int32 words, one per sender; ``values``, two Int32
    words, one per parity. ``call``: the call number, Int32 (it may wrap); its parity picks
    the buffers and the value word.

    ``chunk_scale`` 0 sends codes alone. ``broadcast`` sends every peer chunk ``rank`` of the
    source, so ``source`` may be ``recv``, with this rank's chunk in its own slice."""
    if not 1 < world_size <= THREADS or not 0 <= rank < world_size:
        raise ValueError(f"rank {rank} of world_size {world_size}")
    codes = world_size * chunk

    def sent(peer, size):
        """Byte offset of the chunk, of ``size`` bytes, that ``peer`` gets."""
        return fx.Int64(rank * size) if broadcast else fx.Int64(peer) * size

    @flyc.kernel(
        name=f"post_attention_send_w{world_size}_r{rank}_c{chunk}_s{chunk_scale}"
        + ("_bc" if broadcast else ""),
        known_block_size=[THREADS, 1, 1],
    )
    def kernel(dc: fx.Int64, w: fx.Int64, call: fx.Int32):
        tid = fx.Int32(fx.thread_idx.x)
        odd = fx.Int64(call) & 1
        value = values + odd * 4
        # The call number the flags copy, for the engines to read once the data is in.
        if tid == fx.Int32(0):
            window = cco.Window(w)
            fx.generic_store(
                _to_ptr_global(window.lsa_ptr(rank, value), fx.Int32, 4), call
            )
            fx.memory_fence(
                ordering=fx.AtomicOrdering.Release,
                syncscope=fx.rocdl.SyncScope.OneAs,
            )
        fx.barrier()
        if tid < fx.Int32(world_size):
            if tid != fx.Int32(rank):
                peer = tid
                sdma = cco.DevComm(dc).sdma()
                parity = odd * parity_bytes
                sdma.put(
                    peer,
                    w,
                    parity + (recv + rank * chunk),
                    w,
                    parity + sent(peer, chunk) + source,
                    chunk,
                    0,
                    signal=False,
                )
                if const_expr(chunk_scale > 0):
                    sdma.put(
                        peer,
                        w,
                        parity + (recv + codes + rank * chunk_scale),
                        w,
                        parity + sent(peer, chunk_scale) + (source + codes),
                        chunk_scale,
                        0,
                        signal=False,
                    )
                sdma.put(peer, w, flags + rank * 4, w, value, 4, 0, signal=False)

    @flyc.jit
    def launch(dc: fx.Int64, w: fx.Int64, call: fx.Int32, stream: fx.Stream):
        kernel(dc, w, call).launch(grid=(1, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


@per_device_cache
def compile_l2_writeback(*, xcds):
    """Launcher ``(stream)`` of the Attention A2A path's L2 flush
    (``make_attention_a2a_flush_kernel``), one workgroup per XCD (the dispatcher deals a
    kernel's workgroups to the XCDs round robin): it writes back what the kernels before it
    left in the L2s, for the copy engines, which read memory."""
    from .attention_a2a_intranode_kernel import make_attention_a2a_flush_kernel

    flush = make_attention_a2a_flush_kernel()

    @flyc.jit
    def launch(stream: fx.Stream):
        flush().launch(grid=(xcds, 1, 1), block=(64, 1, 1), stream=stream)

    return launch
