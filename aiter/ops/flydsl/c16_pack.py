# SPDX-License-Identifier: MIT
"""C16 pair-major placement. Pack only before graph capture; never mutate source weights."""

import numpy as np
import torch

PAGE = 1 << 21
G = 1 << 14
SHAPES = ((180 * G, 4, 0), (90 * G, 3, 4), (184320, 2, 7), (102400, 2, 9))


def stage(t, i):
    x = t.view(torch.uint8)
    if i == 0:
        # [expert,n,outer,k,inner] -> [expert,n,k,outer,inner]
        return x.view(384, 9, 8, 40, 1024).transpose(2, 3).contiguous()
    if i == 1:
        x = x.view(384, 20, 16, 4608)
        full = x[..., :4096].view(384, 20, 16, 4, 1024).transpose(2, 3).reshape(384, -1)
        return torch.cat((full, x[..., 4096:].reshape(384, -1)), 1)
    nt, kt, outer = (9, 40, 4) if i == 2 else (20, 5, 8)
    return x.view(384, nt, outer, kt, 128).transpose(2, 3).contiguous()


def unpack_stage(x, i):
    if i == 1:
        x = x.view(384, -1)
        return torch.cat(
            (
                x[:, : 80 * G]
                .view(384, 20, 4, 16, 1024)
                .transpose(2, 3)
                .reshape(384, 20, 16, 4096),
                x[:, 80 * G :].view(384, 20, 16, 512),
            ),
            3,
        )
    nt, kt, nr, w = [(9, 40, 8, 1024), None, (9, 40, 4, 128), (20, 5, 8, 128)][i]
    return x.view(384, nt, kt, nr, w).transpose(2, 3).contiguous()


_XCC_PROBE_FN = None


def _get_xcc_probe():
    global _XCC_PROBE_FN
    if _XCC_PROBE_FN is not None:
        return _XCC_PROBE_FN
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import range_constexpr

    from .kernels.dep4 import physical_xcc
    from .kernels.iod.probe_loc1 import NGRAN, PROBERS, _timed_load
    from .kernels.tensor_shim import buf_copy_store, ptr_buf_tensor

    @flyc.jit
    def _launch_xcc_probe(
        base: fx.Int64,
        lat: fx.Pointer,
        npg: fx.Int32,
        line: fx.Int32,
        win0: fx.Int32,
        win1: fx.Int32,
        stream: fx.Stream,
    ):
        _ = physical_xcc

        @flyc.kernel(name="iod_xcc_probe", known_block_size=[32, 1, 1])
        def kernel(
            base: fx.Int64,
            lat: fx.Pointer,
            npg: fx.Int32,
            line: fx.Int32,
            win0: fx.Int32,
            win1: fx.Int32,
        ):
            bid = fx.block_idx.x
            tid = fx.thread_idx.x
            if tid == 0:
                out = ptr_buf_tensor(lat, fx.Int32)
                slot = (line * PROBERS + bid) & 127
                lo = fx.Int64(slot) * 128
                for p in range(fx.Int32(0), npg, fx.Int32(1)):
                    win = (p == 0).select(
                        win0, (p == npg - 1).select(win1, fx.Int32(0))
                    )
                    page = base + (fx.Int64(p) << 21) + fx.Int64(win) + lo
                    for g in range_constexpr(NGRAN):
                        t = _timed_load(page + g * 16384)
                        buf_copy_store(out, (bid * npg + p) * NGRAN + g, t)
                buf_copy_store(out, PROBERS * NGRAN * npg + bid, physical_xcc())

        kernel(base, lat, npg, line, win0, win1).launch(
            grid=(PROBERS, 1, 1), block=(32, 1, 1), stream=stream
        )

    _XCC_PROBE_FN = _launch_xcc_probe
    return _XCC_PROBE_FN


def _probe_moe_phase(buf: torch.Tensor, npass: int = 4, span=None):
    import flydsl.expr as fx

    from .kernels.iod.probe_loc1 import (
        _PAR,
        MAX_LAUNCHES,
        MIN_CLASS_AGREE,
        NGRAN,
        PROBERS,
        _drain_dirty_lines,
        probe_windows,
    )
    from .kernels.tensor_shim import _run_compiled, ptr_arg

    nbytes = buf.numel() * buf.element_size()
    lo, hi = span or (buf.data_ptr(), buf.data_ptr() + nbytes)
    wins = probe_windows(buf.data_ptr(), nbytes, lo, hi)
    assert wins is not None and nbytes > 0
    base, npg, win0, win1 = wins
    assert npass + 1 <= MAX_LAUNCHES
    dev = buf.device
    lat = torch.zeros(PROBERS * npg * NGRAN + PROBERS, dtype=torch.int32, device=dev)
    current = torch.cuda.current_stream(dev)
    _drain_dirty_lines(dev)
    stream = current
    est = []
    rotations = []
    probe_fn = _get_xcc_probe()
    for line in range(MAX_LAUNCHES):
        stream.wait_stream(current)
        _run_compiled(
            probe_fn,
            base,
            ptr_arg(lat),
            npg,
            line,
            win0,
            win1,
            fx.Stream(stream),
            specialization_key=dev.index,
        )
        current.wait_stream(stream)
        h = lat.cpu().numpy()
        t = h[: PROBERS * npg * NGRAN].reshape(PROBERS, npg, NGRAN)
        odd_fast = np.median(t[:, :, _PAR == 1], 2) < np.median(t[:, :, _PAR == 0], 2)
        xcc = h[-PROBERS:]
        rotations.append(xcc.tolist())
        if (
            (xcc < 0).any()
            or (xcc > 7).any()
            or min((xcc < 4).sum(), (xcc >= 4).sum()) < 2
        ):
            stream = torch.cuda.Stream(dev)
            continue
        if line == 0:
            continue
        est.append((xcc[:, None] >> 2) ^ odd_fast.astype(np.int64))
        if len(est) == npass:
            break
    if len(est) < npass:
        return None, npg, np.full(PROBERS, len(est) / npass), rotations
    est = np.stack(est)
    votes = est.sum((0, 1))
    n = npass * PROBERS
    phase = (2 * votes > n).astype(np.uint8)
    weak = int((np.abs(2 * votes - n) * 2 < n).sum())
    agree = (est == phase[None, None, :]).mean((0, 2))
    if agree.min() < MIN_CLASS_AGREE:
        return None, weak, agree, rotations
    return phase, weak, agree, rotations


def place(t, i, mode):
    step, width, shift = SHAPES[i]
    size = 384 * step
    assert t.is_contiguous() and t.nbytes == size and size % (2 * G) == 0
    raw = torch.empty(size + 2 * PAGE, device=t.device, dtype=torch.uint8)
    offset = (-raw.data_ptr()) % PAGE
    dst = raw[offset : offset + size]
    assert dst.data_ptr() % PAGE == 0
    dst.zero_()
    if mode >= 2:
        for count in (4, 8, 12):
            ph, weak, agree, ids = _probe_moe_phase(
                dst, count, (raw.data_ptr(), raw.data_ptr() + raw.nbytes)
            )
            if ph is not None and weak == 0 and agree.min() >= 0.9:
                break
        else:
            raise RuntimeError(
                f"Unverified allocation {i}: weak={weak} agreement={agree}"
            )
    else:
        ph = np.zeros((size + PAGE - 1) // PAGE, dtype=np.uint8)
    p = np.arange(192, dtype=np.int64)
    first = p * step // G // 64
    last = ((p + 1) * step - 1) // G // 64
    assert np.all(last - first < width) and last[-1] < len(ph)
    fields = np.zeros(192, dtype=np.int32)
    for k in range(width):
        fields |= np.where(
            first + k <= last, ph[np.minimum(first + k, last)], 0
        ).astype(np.int32) << (shift + k)
    # One ordered stream per domain, even for fractional scale granules.
    q = np.arange(size // (2 * G), dtype=np.int64)
    flip = (ph[q >> 6] ^ (q >> 2) ^ (q >> 5)) & 1 if mode >= 2 else np.zeros_like(q)
    dev = t.device
    y = stage(t, i).view(384, step)
    for d in range(2):
        expert = 2 * p + ((p & 1) ^ d)
        ids = torch.as_tensor(expert, device=dev)
        dest = torch.as_tensor(2 * q + (flip ^ d), device=dev)
        dst.view(-1, G).index_copy_(0, dest, y.index_select(0, ids).view(-1, G))
    # Independent inverse: decode actual granule halves, restore expert order and compare bytes.
    order = np.empty(384, dtype=np.int64)
    for e in range(384):
        order[e] = ((e ^ (e >> 1)) & 1) * 192 + e // 2
    inv = torch.as_tensor(np.concatenate((2 * q + flip, 2 * q + 1 - flip)), device=dev)
    y2 = (
        dst.view(-1, G)
        .index_select(0, inv)
        .view(384, -1)
        .index_select(0, torch.as_tensor(order, device=dev))
    )
    if not torch.equal(
        unpack_stage(y2, i).reshape(-1), t.view(torch.uint8).reshape(-1)
    ):
        raise RuntimeError(f"pack round trip failed for tensor {i}")
    return dst.view(t.dtype).view_as(t), fields.repeat(2)


def pack(w1, w2, s1, s2, mode):
    if mode not in (1, 2, 3) or torch.cuda.is_current_stream_capturing():
        raise ValueError("invalid placement context")
    if not torch.all(
        s2.view(torch.uint8).view(384, 160, 5, 32, 4)[:, :, -1, :, 2:] == 127
    ).item():
        raise ValueError("S2 tail must be 127")
    out = []
    phase = np.zeros(384, dtype=np.int32)
    for i, t in enumerate((w1, w2, s1, s2)):
        placed, bits = place(t, i, mode)
        out.append(placed)
        phase |= bits
    assert phase.max() < 2048 and len({x.data_ptr() for x in out}) == 4
    e = np.arange(384, dtype=np.int32)
    phase |= (((e ^ (e >> 1)) & 1) ^ (mode == 3)) << 11
    return (*out, torch.as_tensor(phase, device=w1.device))
