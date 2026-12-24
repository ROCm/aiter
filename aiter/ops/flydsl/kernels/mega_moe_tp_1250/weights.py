# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Optional two-domain weight layout for TP decode. E8M0 scales stay in n32k4."""

from .schedule import EXPERTS, HIDDEN, INTER

PAGE = 2 << 20
GRANULE = 16 << 10


def geometry(up):
    # An N512 gate/up or N1024 down panel holds whole K128 stages. Each
    # 16 KiB granule of 16 contiguous N16 cells is followed by its twin.
    return (512, HIDDEN // 128, 2) if up else (1024, INTER // 128, 4)


def panel_count(up):
    n = 2 * INTER if up else HIDDEN
    return EXPERTS * (n // geometry(up)[0])


def payload_bytes(up):
    _, stages, pairs = geometry(up)
    return panel_count(up) * stages * pairs * 2 * GRANULE


def masks(phase, up):
    """One bit per K128 stage. Address bits 17 and 20 are common to all pairs."""
    import numpy as np

    _, steps, _ = geometry(up)
    count = panel_count(up)
    phase = np.asarray(phase)
    if phase.shape != (payload_bytes(up) // PAGE,) or not np.isin(phase, [0, 1]).all():
        raise ValueError("invalid IOD page phases")
    q = np.arange(count * steps, dtype=np.int64).reshape(count, steps)
    addr = q * (65536 if up else 131072)
    bit = (phase[addr // PAGE] ^ (addr >> 17) ^ (addr >> 20)) & 1
    return (bit << np.arange(steps)).sum(axis=1).astype(np.int64 if up else np.int32)


def place(src, dst, up):
    """Exchange the panel and K axes without changing a pre-shuffled N16 cell."""
    _, steps, pairs = geometry(up)
    original = src.view(-1, pairs, 16, steps, 1024).permute(0, 3, 1, 2, 4)
    dst.view(len(original), steps, pairs, 2, 16, 1024).copy_(original.unsqueeze(3))


def prepare(weight, up):
    """Calibrate only pages in the new allocation. Never called during replay."""
    import torch

    from ..iod.probe import probe_phase

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("prepare mirrored weights before graph capture")
    size = payload_bytes(up)
    if weight.dtype != torch.uint8 or weight.numel() * 2 != size:
        raise ValueError("expected packed MXFP4 weights")
    extra = panel_count(up) * (8 if up else 4)
    raw = torch.empty(size + extra + PAGE, dtype=torch.uint8, device=weight.device)
    buf = raw.narrow(0, -raw.data_ptr() % PAGE, size + extra)
    place(weight, buf[:size], up)
    phase, weak, agree, _ = probe_phase(buf[:size])
    if phase is None or weak > size // PAGE // 20 or agree.min() < 0.90:
        raise RuntimeError("unstable placement; disable IOD mirroring")
    buf[size:].copy_(torch.from_numpy(masks(phase, up)).view(torch.uint8))
    return buf


def box(up, joined):
    """Rows, bytes/row and byte stride of one wave's weight load."""
    if joined:
        return 2, 4096, 65536
    return (8, 1024, 1024) if up else (2, GRANULE, 2 * GRANULE)


def wave_base(up, joined, panel, wave):
    if joined:
        # An N256 tile takes half of an N512 panel, two K128 steps at once.
        return (panel >> 1) * 3145728 + (panel & 1) * 32768 + wave * 4096
    if up:
        return panel * 3145728 + (wave >> 1) * GRANULE + wave * 8192
    return panel * 786432 + wave * 65536


def stage_offset(up, joined, mask, step):
    k = step * 2 if joined else step
    return k * (65536 if up else 131072) + ((mask >> k) & 1) * GRANULE


def make_reader(tile, base, expert, column, wave):
    """One descriptor per wave. Reuse its atom while changing the K offset."""
    import flydsl.expr as fx

    from ..iod.device import launch_rotation

    up, joined = tile.up, tile.k == 256
    panel = fx.Int64(expert) * tile.columns + fx.Int64(column)
    unit = panel >> 1 if joined else panel
    # The launch ABI is a dword pointer. The trailer starts on a page
    # boundary, so it can carry a full 48-bit selector in one aligned load.
    dtype = fx.Int64 if up else fx.Int32
    ptr = fx.PointerType.get(dtype.ir_type, fx.AddressSpace.Global, dtype.width // 8)
    table = fx.inttoptr(ptr, fx.Int64(fx.ptrtoint(base)) + payload_bytes(up))
    # If a page changes domain we read the identical replica, not another expert.
    domain = ((fx.block_idx.x + launch_rotation()) >> 2) & 1
    mask = fx.Int64(fx.generic_load(table + unit)) ^ (fx.Int64(0) - fx.Int64(domain))
    owner = fx.Int64(wave % tile.owners)
    rows, width, stride = box(up, joined)
    src = base + wave_base(up, joined, panel, owner)
    view = fx.Tensor(fx.make_view(src, fx.make_layout((rows, width), (stride, 1))))
    # The replica selection is a byte displacement, not a regular tiled K walk.
    atom = fx.rocdl.make_tdm_atom(
        view,
        [None, None],
        strides=[stride, None],
        num_warps=1,
        cache_modifier=tile.hint,
    )

    def issue(dst, kt):
        target = fx.Tensor(
            fx.make_view(
                dst + owner * (rows * width),
                fx.make_layout((rows, width), (width, 1)),
            )
        )
        fx.copy(
            atom, view, target, imm_offset=stage_offset(up, joined, mask, fx.Int64(kt))
        )

    return issue
