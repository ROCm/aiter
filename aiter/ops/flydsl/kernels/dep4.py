# SPDX-License-Identifier: MIT
"""Physical page probe and graph-local queue calibration for gfx1250."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import numpy as np
import torch
from flydsl._mlir.dialects import llvm
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

from .communication_ops_utils import (
    load_i32_global_agent,
    store_i32_global_agent_release,
)
from .iod.device import launch_rotation
from .iod.probe import (
    _PAR,
    NGRAN,
    PROBERS,
    _drain_dirty_lines,
    _timed_load,
)
from .tensor_shim import _run_compiled, buf_copy_store, ptr_arg, ptr_buf_tensor


def physical_xcc():
    # No typed MSG_RTN_GET_HW_ID intrinsic. Preserve bit 19 to reject invalid IDs.
    hw = llvm.inline_asm(
        T.i32,
        [],
        "s_sendmsg_rtn_b32 $0, 0x87\ns_wait_kmcnt 0",
        "=s",
        has_side_effects=True,
    )
    return (fx.Int32(hw) >> 16) & 15


def read_phi(addr):
    # Scope WGP is not coherent with the preceding dispatch's VMEM store.
    # Request a device-scope scalar load instead of per-lane VMEM.
    return fx.Int32(
        llvm.inline_asm(
            T.i32,
            [addr.ir_value()],
            "s_load_b32 $0, $1, 0 scope:SCOPE_DEV\ns_wait_kmcnt 0",
            "=s,s,~{memory}",
            has_side_effects=True,
        )
    )


@flyc.jit
def latch_phi_once(slot: fx.Pointer, stream: fx.Stream):
    _ = launch_rotation, load_i32_global_agent, store_i32_global_agent_release

    @flyc.kernel(name="latch_phi_once", known_block_size=[32, 1, 1])
    def latch(slot: fx.Pointer):
        addr = fx.Int64(fx.ptrtoint(slot))
        # A stream can move to another hardware queue between replays.
        # Latch once per stream segment, never inside a multi-workgroup grid.
        live = launch_rotation() ^ 4
        if load_i32_global_agent(addr) != live:
            # Only one lane publishes after the uniform test.
            lane = fx.thread_idx.x
            if lane == 0:
                store_i32_global_agent_release(addr, live)

    latch(slot).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)


@flyc.jit
def _probe(
    base: fx.Int64,
    lat: fx.Pointer,
    windows: fx.Int32,
    line: fx.Int32,
    stream: fx.Stream,
):
    _ = physical_xcc, _timed_load, launch_rotation

    @flyc.kernel(name="dep4_probe_windows", known_block_size=[32, 1, 1])
    def probe(base: fx.Int64, lat: fx.Pointer, windows: fx.Int32, line: fx.Int32):
        bid = fx.block_idx.x
        if fx.thread_idx.x == 0:
            out = ptr_buf_tensor(lat, fx.Int32)
            offset = fx.Int64(line * PROBERS + bid) * 128
            for p in range(fx.Int32(0), windows, fx.Int32(1)):
                addr = base + (fx.Int64(p) << 18) + offset
                for g in range_constexpr(NGRAN):
                    ticks = _timed_load(addr + g * 16384)
                    buf_copy_store(out, (bid * windows + p) * NGRAN + g, ticks)
            # Compare the queue prediction with the observed domain on the
            # same dispatch. Each prober writes its own calibration pair.
            end = PROBERS * NGRAN * windows
            buf_copy_store(out, end + bid, physical_xcc())
            buf_copy_store(out, end + PROBERS + bid, launch_rotation() ^ 4)

    probe(base, lat, windows, line).launch(
        grid=(PROBERS, 1, 1), block=(32, 1, 1), stream=stream
    )


def domains_match(ids, rotation):
    """Within-domain permutations are immaterial; a domain mismatch is not."""
    bids = np.arange(PROBERS)
    return np.array_equal(np.sort(ids), bids) and np.array_equal(
        ids >> 2, ((bids + rotation) & 7) >> 2
    )


def probe_pages(buf):
    """Require six unanimous passes by all XCDs in every 256 KiB window."""
    windows = buf.nbytes >> 18
    lat = torch.empty(
        PROBERS * (windows * NGRAN + 2), dtype=torch.int32, device=buf.device
    )
    stream = fx.Stream(torch.cuda.current_stream(buf.device))
    _drain_dirty_lines(buf.device)
    phase = None
    for line in range(7):  # discard the cold-start dispatch
        _run_compiled(
            _probe,
            buf.data_ptr(),
            ptr_arg(lat),
            windows,
            line,
            stream,
            specialization_key=buf.device.index,
        )
        if not line:
            continue
        data = lat.cpu().numpy()
        ids, rotations = data[-2 * PROBERS :].reshape(2, PROBERS)
        if (rotations != rotations[0]).any() or not domains_match(ids, rotations[0]):
            return None
        t = data[: -2 * PROBERS].reshape(PROBERS, windows, NGRAN)
        diff = np.median(t[:, :, _PAR == 1], 2) - np.median(t[:, :, _PAR == 0], 2)
        # Undo bit 20, then require agreement across XCDs, windows and passes.
        votes = (ids[:, None] >> 2) ^ (diff < 0) ^ ((np.arange(windows) >> 2) & 1)
        votes = votes.reshape(PROBERS, -1, 8)
        if phase is None:
            phase = votes[0, :, 0].copy()
        if (diff == 0).any() or (votes != phase[None, :, None]).any():
            return None
    return phase


_ORIG_PROBE_PAGES = probe_pages


def read_i32_dev(slot):
    return read_phi(fx.Int64(fx.ptrtoint(slot)))


def read_phi_slot(slot):
    return read_i32_dev(slot) & 7


@flyc.jit
def refresh_phi(slot: fx.Pointer, stream: fx.Stream):
    _ = physical_xcc, load_i32_global_agent, store_i32_global_agent_release

    @flyc.kernel(name="refresh_phi", known_block_size=[32, 1, 1])
    def kernel(slot: fx.Pointer):
        addr = fx.Int64(fx.ptrtoint(slot))
        # Sample the physical workgroup-zero XCC, including firmware rotation.
        live = physical_xcc() & 7
        if load_i32_global_agent(addr) != live:
            # Only one lane publishes after the uniform test.
            lane = fx.thread_idx.x
            if lane == 0:
                store_i32_global_agent_release(addr, live)

    kernel(slot).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)
