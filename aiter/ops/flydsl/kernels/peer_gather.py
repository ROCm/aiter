"""Stream-ordered peer gather with reusable per-rank staging buffers."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

from . import communication_ops_utils as comm
from .buffer_ops import create_buffer_resource_from_addr
from .tensor_shim import buf_copy_load, buf_copy_store, buf_load_scalar, ptr_buf_tensor


@cache
def build_peer_gather(device, rank, world, rank_major=False):
    """Publish staged data, read it on every peer, then release the storage."""

    @flyc.kernel
    def stage_peer_input(data: fx.Tensor, peers: fx.Tensor, size: fx.Int32):
        index = fx.block_idx.x * 256 + fx.thread_idx.x
        if index < size:
            comm.store_i32_global(peers[rank] + 128 + fx.Int64(index) * 4, data[index])

    @flyc.kernel
    def peer_barrier(peers: fx.Tensor, epoch: fx.Tensor):
        lane = fx.thread_idx.x
        generation = epoch[0] + fx.Int64(1)
        if lane < world:
            comm.store_i64_global_system(peers[lane] + rank * 8, generation)
        fx.barrier()
        if lane < world:
            comm.spin_until_ge_i64(peers[rank] + fx.Int64(lane) * 8, generation)
            comm.fence_acquire(fx.rocdl.SyncScope.OneAs)
        fx.barrier()
        if lane == 0:
            epoch[0] = generation

    @flyc.kernel
    def gather_peer_rows(
        peers: fx.Tensor,
        output: fx.Tensor,
        size: fx.Int32,
        width: fx.Int32,
    ):
        index = fx.block_idx.x * 256 + fx.thread_idx.x
        source = fx.block_idx.y
        if index < size:
            if fx.const_expr(rank_major):
                target = source * size + index
            else:
                target = (index // width * world + source) * width + index % width
            output[target] = comm.load_i32_system(peers[source] + 128, index)

    @flyc.jit
    def launch(
        data: fx.Tensor,
        peers: fx.Tensor,
        epoch: fx.Tensor,
        output: fx.Tensor,
        size: fx.Int32,
        width: fx.Int32,
        stream: fx.Stream,
    ):
        blocks = (size + 255) // 256
        stage_peer_input(data, peers, size).launch(
            grid=(blocks, 1, 1), block=(256, 1, 1), stream=stream
        )
        peer_barrier(peers, epoch).launch(
            grid=(1, 1, 1), block=(32, 1, 1), stream=stream
        )
        gather_peer_rows(peers, output, size, width).launch(
            grid=(blocks, world, 1), block=(256, 1, 1), stream=stream
        )
        peer_barrier(peers, epoch).launch(
            grid=(1, 1, 1), block=(32, 1, 1), stream=stream
        )

    return launch


@cache
def _build_packet4_gather(
    device,
    rank,
    world,
    rank_major=False,
    max_bytes=8 * 1024 * 1024,
    blocks=0,
    threads=512,
    poll_limit=0,
    scalar_counter=False,
    width_static=0,
    packed_poll=False,
    full_wave=False,
):
    if blocks:
        raise ValueError("The scalar kernel uses one workgroup per tile")
    vector = 4
    tile = threads * vector
    header = 0
    # Raw cache24 selects gfx1250 SYS + RT. The existing cache17 path
    # remains faster for small inputs; full-wave timings select cache24.
    packet_cache = 24 if full_wave else comm.CACHE_SYSTEM

    @flyc.kernel(known_block_size=(threads, 1, 1))
    def gather_peer_rows(
        data: fx.Pointer,
        p0: fx.Int64,
        p1: fx.Int64,
        p2: fx.Int64,
        p3: fx.Int64,
        output: fx.Pointer,
        size: fx.Int32,
        width: fx.Int32,
    ):
        thread = fx.thread_idx.x
        peers = (p0, p1, p2, p3)
        own = peers[rank]
        counter_base = own + 3 * world * max_bytes
        counters = ptr_buf_tensor(counter_base, fx.Int32)
        chunk = fx.block_idx.x
        packet = fx.Int32(chunk) * threads + thread
        index = packet * vector
        wave = comm.wave_uniform_i32(packet // 32)
        if wave * (32 * vector) < size:
            if fx.const_expr(scalar_counter):
                # FlyDSL 0.5.5's vector buffer-copy atom cannot request an SGPR
                # destination. Use the shared scalar-load shim for the counter.
                turn = buf_load_scalar(
                    create_buffer_resource_from_addr(counter_base), wave, dwords=1
                )
            else:
                turn = comm.wave_uniform_i32(
                    buf_copy_load(
                        counters, wave, fx.Int32, cache_modifier=comm.CACHE_DEVICE
                    )
                )
            slot = turn * (world * max_bytes)
            rearm = (turn == fx.Int32(0)).select(fx.Int32(2), turn - fx.Int32(1)) * (
                world * max_bytes
            )
            active = index < size
            if fx.const_expr(full_wave):
                active = fx.Int32(1) == fx.Int32(1)
            if active:
                if fx.const_expr(full_wave):
                    # Bound the input descriptor: hardware zero-fills padding
                    # lanes. The wave-aligned inbox cap contains their packets.
                    input_buffer = ptr_buf_tensor(
                        data,
                        fx.Int32,
                        unit_elems=vector,
                        unit_stride=1,
                        num_records_bytes=size * 4,
                    )
                    raw = buf_copy_load(
                        input_buffer, index, fx.Int32, unit_elems=vector
                    )
                else:
                    raw = fx.add_offset(data, index).load(T.vec(vector, T.i32))
                # Only 0xffff differs from min(halfword, 0xfffe); its low
                # bit selects the sign bit to flip, matching HIP's 0x7fff codec.
                capped = fx.min(
                    raw.bitcast(fx.Uint16), fx.Vector.filled(8, 65534, fx.Uint16)
                ).bitcast(fx.Int32)
                values = raw ^ ((raw ^ capped) << 15)
                for peer in range_constexpr(world):
                    if fx.const_expr(peer != rank):
                        inbox = ptr_buf_tensor(
                            peers[peer] + header + slot + rank * max_bytes,
                            fx.Int32,
                            unit_elems=vector,
                            unit_stride=1,
                        )
                        buf_copy_store(
                            inbox,
                            index,
                            values,
                            fx.Int32,
                            unit_elems=vector,
                            cache_modifier=packet_cache,
                        )
                if fx.const_expr(rank_major):
                    base, step = index, size
                else:
                    width_packets = (
                        width_static // vector if width_static else width // vector
                    )
                    base = (
                        packet + (world - 1) * (packet // width_packets) * width_packets
                    ) * vector
                    step = width_static if width_static else width
                target = base + rank * step
                if index < size:
                    fx.add_offset(output, target).store(values)
                pending = fx.Int32(1)
                polls = fx.Int32(0)
                incoming = fx.Vector.filled(world * vector, 0, fx.Int32)
                while pending != fx.Int32(0):
                    # FlyDSL 0.5.5 has no typed compiler memory-clobber API.
                    # Match native's asm volatile("" ::: "memory") so
                    # peer reads remain inside every polling iteration.
                    llvm.inline_asm(None, [], "", "~{memory}", has_side_effects=True)
                    pending = fx.Int32(0)
                    loaded = []
                    for peer in range_constexpr(world):
                        if fx.const_expr(peer != rank):
                            inbox = ptr_buf_tensor(
                                own + header + slot + peer * max_bytes,
                                fx.Int32,
                                unit_elems=vector,
                                unit_stride=1,
                            )
                            values = buf_copy_load(
                                inbox,
                                index,
                                fx.Int32,
                                unit_elems=vector,
                                cache_modifier=packet_cache,
                            )
                            for item in range_constexpr(vector):
                                loaded.append(values[item])
                        else:
                            for item in range_constexpr(vector):
                                loaded.append(fx.Int32(0))
                    incoming = fx.Vector.from_elements(loaded, fx.Int32)
                    # No typed scheduling-fence API: retain native's ordering
                    # between peer loads and the dependent sentinel check.
                    fx.rocdl.sched_barrier(0)
                    if fx.const_expr(packed_poll):
                        # Keep each low/high halfword pair in its original dword and
                        # omit our own rank, whose incoming packet is a constant zero.
                        peaks = []
                        for peer in range_constexpr(world):
                            if fx.const_expr(peer != rank):
                                for item in range_constexpr(vector):
                                    peaks.append(
                                        fx.Vector.from_elements(
                                            [incoming[peer * vector + item]], fx.Int32
                                        ).bitcast(fx.Uint16)
                                    )
                        for level in range_constexpr((world * vector).bit_length()):
                            next_peaks = []
                            for item in range_constexpr(len(peaks) // 2):
                                next_peaks.append(
                                    fx.max(peaks[2 * item], peaks[2 * item + 1])
                                )
                            if fx.const_expr(len(peaks) % 2):
                                next_peaks.append(peaks[-1])
                            peaks = next_peaks
                        pending = (
                            fx.max(peaks[0][0], peaks[0][1]) == fx.Uint16(65535)
                        ).select(fx.Int32(1), fx.Int32(0))
                    else:
                        for peer in range_constexpr(world):
                            if fx.const_expr(peer != rank):
                                for item in range_constexpr(vector):
                                    value = incoming[peer * vector + item]
                                    low = (value & fx.Int32(65535)) == fx.Int32(65535)
                                    high = (value >> 16) == fx.Int32(-1)
                                    pending = pending | (low | high).select(
                                        fx.Int32(1), fx.Int32(0)
                                    )
                    if fx.const_expr(poll_limit > 0):
                        polls = polls + fx.Int32(1)
                        if polls >= fx.Int32(poll_limit):
                            comm._device_trap()
                if index < size:
                    for peer in range_constexpr(world):
                        if fx.const_expr(peer != rank):
                            values = incoming[peer * vector : (peer + 1) * vector]
                            target = base + peer * step
                            fx.add_offset(output, target).store(values)
            # Re-arm every lane of the active wave, including a partial
            # final wave, so a later larger shape cannot see stale payloads.
            # Re-converged wave values otherwise cause descriptor waterfalls.
            release_base = comm.wave_uniform_i64(own + header + rearm)
            sentinel = fx.Vector.filled(vector, -1, fx.Int32)
            for peer in range_constexpr(world):
                if fx.const_expr(peer != rank):
                    inbox = ptr_buf_tensor(
                        release_base + peer * max_bytes,
                        fx.Int32,
                        unit_elems=vector,
                        unit_stride=1,
                    )
                    buf_copy_store(
                        inbox,
                        index,
                        sentinel,
                        fx.Int32,
                        unit_elems=vector,
                        cache_modifier=packet_cache,
                    )
            if thread % 32 == 0:
                buf_copy_store(
                    counters,
                    wave,
                    (turn == fx.Int32(2)).select(fx.Int32(0), turn + fx.Int32(1)),
                    fx.Int32,
                    cache_modifier=comm.CACHE_DEVICE,
                )

    @flyc.jit
    def launch(
        data: fx.Pointer,
        p0: fx.Int64,
        p1: fx.Int64,
        p2: fx.Int64,
        p3: fx.Int64,
        output: fx.Pointer,
        size: fx.Int32,
        width: fx.Int32,
        stream: fx.Stream,
    ):
        gather_peer_rows(data, p0, p1, p2, p3, output, size, width).launch(
            grid=(
                (
                    fx.min((size + tile - 1) // tile, fx.Int32(blocks))
                    if blocks
                    else (size + tile - 1) // tile
                ),
                1,
                1,
            ),
            block=(threads, 1, 1),
            stream=stream,
        )

    launch._pointer_io = True
    launch._scalar_peers = True
    return launch


@cache
def _build_packet8_gather(
    device,
    rank,
    world,
    rank_major=False,
    max_bytes=8 * 1024 * 1024,
    threads=512,
    vector=8,
    width_static=0,
    scalar_counter=True,
    poll_limit=0,
):
    if vector not in (4, 8, 16):
        raise ValueError("Unsupported packet width")
    tile = threads * vector
    header = 0

    @flyc.kernel(known_block_size=(threads, 1, 1))
    def gather_peer_rows(
        data: fx.Pointer,
        p0: fx.Int64,
        p1: fx.Int64,
        p2: fx.Int64,
        p3: fx.Int64,
        output: fx.Pointer,
        size: fx.Int32,
        width: fx.Int32,
    ):
        thread = fx.thread_idx.x
        tid = fx.block_idx.x * threads + thread
        wave = comm.wave_uniform_i32(tid // 32)
        index = wave * (32 * vector) + (thread % 32) * 4
        peers = (p0, p1, p2, p3)
        own = peers[rank]
        counter_base = own + 3 * world * max_bytes
        counters = ptr_buf_tensor(counter_base, fx.Int32)
        if wave * (32 * vector) < size:
            if fx.const_expr(scalar_counter):
                # The shared scalar-load shim preserves an SGPR counter on 0.5.5.
                turn = buf_load_scalar(
                    create_buffer_resource_from_addr(counter_base), wave, dwords=1
                )
            else:
                turn = comm.wave_uniform_i32(
                    buf_copy_load(
                        counters, wave, fx.Int32, cache_modifier=comm.CACHE_DEVICE
                    )
                )
            slot = turn * (world * max_bytes)
            rearm = (turn == fx.Int32(0)).select(fx.Int32(2), turn - fx.Int32(1)) * (
                world * max_bytes
            )
            for part in range_constexpr(vector // 4):
                at = index + part * 128
                if at < size:
                    raw = fx.add_offset(data, at).load(T.vec(4, T.i32))
                    # Only 0xffff differs from min(halfword, 0xfffe); its low
                    # bit selects the sign bit to flip, matching HIP's 0x7fff codec.
                    capped = fx.min(
                        raw.bitcast(fx.Uint16), fx.Vector.filled(8, 65534, fx.Uint16)
                    ).bitcast(fx.Int32)
                    payload = raw ^ ((raw ^ capped) << 15)
                    for peer in range_constexpr(world):
                        if fx.const_expr(peer != rank):
                            inbox = ptr_buf_tensor(
                                peers[peer] + header + slot + rank * max_bytes,
                                fx.Int32,
                                unit_elems=4,
                                unit_stride=1,
                            )
                            buf_copy_store(
                                inbox,
                                at,
                                payload,
                                fx.Int32,
                                unit_elems=4,
                                cache_modifier=comm.CACHE_SYSTEM,
                            )
                    if fx.const_expr(rank_major):
                        base, step = at, size
                    else:
                        row_width = width_static if width_static else width
                        packet = at // 4
                        row_packets = row_width // 4
                        base = (
                            packet + (world - 1) * (packet // row_packets) * row_packets
                        ) * 4
                        step = row_width
                    fx.add_offset(output, base + rank * step).store(payload)
            pending = fx.Int32(1)
            polls = fx.Int32(0)
            incoming = fx.Vector.filled(world * vector, 0, fx.Int32)
            while pending != fx.Int32(0):
                # FlyDSL 0.5.5 has no typed compiler memory-clobber API.
                # Match native's asm volatile("" ::: "memory") so
                # peer reads remain inside every polling iteration.
                llvm.inline_asm(None, [], "", "~{memory}", has_side_effects=True)
                pending = fx.Int32(0)
                loaded = []
                for peer in range_constexpr(world):
                    for part in range_constexpr(vector // 4):
                        piece = fx.Vector.filled(4, 0, fx.Int32)
                        if fx.const_expr(peer != rank):
                            at_load = index + part * 128
                            if at_load < size:
                                inbox_load = ptr_buf_tensor(
                                    own + header + slot + peer * max_bytes,
                                    fx.Int32,
                                    unit_elems=4,
                                    unit_stride=1,
                                )
                                piece = buf_copy_load(
                                    inbox_load,
                                    at_load,
                                    fx.Int32,
                                    unit_elems=4,
                                    cache_modifier=comm.CACHE_SYSTEM,
                                )
                        for item in range_constexpr(4):
                            loaded.append(piece[item])
                incoming = fx.Vector.from_elements(loaded, fx.Int32)
                # No typed scheduling-fence API: retain native's ordering
                # between peer loads and the dependent sentinel check.
                fx.rocdl.sched_barrier(0)
                # Keep each low/high halfword pair in its original dword and
                # omit our own rank, whose incoming packet is a constant zero.
                peaks = []
                for peer in range_constexpr(world):
                    if fx.const_expr(peer != rank):
                        for item in range_constexpr(vector):
                            peaks.append(
                                fx.Vector.from_elements(
                                    [incoming[peer * vector + item]], fx.Int32
                                ).bitcast(fx.Uint16)
                            )
                for level in range_constexpr((world * vector).bit_length()):
                    next_peaks = []
                    for item in range_constexpr(len(peaks) // 2):
                        next_peaks.append(fx.max(peaks[2 * item], peaks[2 * item + 1]))
                    if fx.const_expr(len(peaks) % 2):
                        next_peaks.append(peaks[-1])
                    peaks = next_peaks
                pending = (fx.max(peaks[0][0], peaks[0][1]) == fx.Uint16(65535)).select(
                    fx.Int32(1), fx.Int32(0)
                )
                if fx.const_expr(poll_limit > 0):
                    polls = polls + fx.Int32(1)
                    if polls >= fx.Int32(poll_limit):
                        comm._device_trap()
            for part in range_constexpr(vector // 4):
                at_out = index + part * 128
                if at_out < size:
                    if fx.const_expr(rank_major):
                        base_out, step_out = at_out, size
                    else:
                        row_width_out = width_static if width_static else width
                        packet_out = at_out // 4
                        row_packets_out = row_width_out // 4
                        base_out = (
                            packet_out
                            + (world - 1)
                            * (packet_out // row_packets_out)
                            * row_packets_out
                        ) * 4
                        step_out = row_width_out
                    for peer in range_constexpr(world):
                        if fx.const_expr(peer != rank):
                            packet_out_values = incoming[
                                peer * vector
                                + part * 4 : peer * vector
                                + (part + 1) * 4
                            ]
                            fx.add_offset(output, base_out + peer * step_out).store(
                                packet_out_values
                            )
            # Re-converged wave values otherwise cause descriptor waterfalls.
            release_base = comm.wave_uniform_i64(own + header + rearm)
            sentinel = fx.Vector.filled(4, -1, fx.Int32)
            for peer in range_constexpr(world):
                if fx.const_expr(peer != rank):
                    inbox_rearm = ptr_buf_tensor(
                        release_base + peer * max_bytes,
                        fx.Int32,
                        unit_elems=4,
                        unit_stride=1,
                    )
                    for part in range_constexpr(vector // 4):
                        buf_copy_store(
                            inbox_rearm,
                            index + part * 128,
                            sentinel,
                            fx.Int32,
                            unit_elems=4,
                            cache_modifier=comm.CACHE_SYSTEM,
                        )
            if thread % 32 == 0:
                buf_copy_store(
                    counters,
                    wave,
                    (turn == fx.Int32(2)).select(fx.Int32(0), turn + fx.Int32(1)),
                    fx.Int32,
                    cache_modifier=comm.CACHE_DEVICE,
                )

    @flyc.jit
    def launch(
        data: fx.Pointer,
        p0: fx.Int64,
        p1: fx.Int64,
        p2: fx.Int64,
        p3: fx.Int64,
        output: fx.Pointer,
        size: fx.Int32,
        width: fx.Int32,
        stream: fx.Stream,
    ):
        gather_peer_rows(data, p0, p1, p2, p3, output, size, width).launch(
            grid=((size + tile - 1) // tile, 1, 1), block=(threads, 1, 1), stream=stream
        )

    launch._pointer_io = True
    launch._scalar_peers = True
    return launch


LAMPORT_PACKET_CAP = 8 * 1024 * 1024


def lamport_packet_region_bytes():
    """Page-aligned payload regions with wave counters after all three slots."""
    extent = 12 * LAMPORT_PACKET_CAP + LAMPORT_PACKET_CAP // (16 * 32) * 4
    alignment = 2 * 1024 * 1024
    return (extent + alignment - 1) // alignment * alignment


@cache
def build_lamport_peer_gather(
    device, rank, world, rank_major, size_static, width_static=0, poll_limit=0
):
    """Choose the validated EP4 geometry with separate 16B/32B packet states."""
    if world != 4:
        raise ValueError("The packet gather requires EP4")
    nbytes = size_static * 4
    if not rank_major and nbytes >= 6 * 1024 * 1024:
        exe = _build_packet8_gather(
            device,
            rank,
            world,
            rank_major=False,
            max_bytes=LAMPORT_PACKET_CAP,
            threads=512,
            vector=8,
            width_static=width_static,
            scalar_counter=True,
            poll_limit=poll_limit,
        )
        exe._lamport_region = 1
    else:
        threads = (
            128 if nbytes < 1536 * 1024 else (512 if nbytes < 3 * 1024 * 1024 else 1024)
        )
        exe = _build_packet4_gather(
            device,
            rank,
            world,
            rank_major=rank_major,
            max_bytes=LAMPORT_PACKET_CAP,
            threads=threads,
            scalar_counter=nbytes >= 1536 * 1024,
            width_static=width_static,
            packed_poll=nbytes >= 1536 * 1024,
            full_wave=not rank_major and nbytes >= 1536 * 1024,
            poll_limit=poll_limit,
        )
        exe._lamport_region = 0
    return exe


def preload_lamport_peer_gather(device, rank, peers, stream):
    """Compile every enabled geometry before ranks enter their first collective."""
    import torch

    from .tensor_shim import _preload_compiled, ptr_arg

    probe = torch.empty(8, dtype=torch.int32, device=device)
    # Every supported size selects one of these constexpr geometries. Last-dim
    # specialization is enabled only for the captured BF16/FP16 width 32320.
    for rank_major, width in ((True, 0), (False, 16160)):
        for nbytes in (16, 2 * 1024 * 1024, 4 * 1024 * 1024, 8 * 1024 * 1024):
            exe = build_lamport_peer_gather(
                device.index, rank, 4, rank_major, nbytes // 4, width
            )
            _preload_compiled(
                exe,
                ptr_arg(probe, fx.Int32),
                *peers[exe._lamport_region],
                ptr_arg(probe, fx.Int32),
                4,
                width,
                stream
            )
