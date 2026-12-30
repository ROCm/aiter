# SPDX-License-Identifier: MIT
"""C16 attention: immutable, page-probed B storage and arm-local launch state."""

import numpy as np
import torch

PAGE, G = 1 << 21, 1 << 14
SHAPES = {
    "indexer.wq_b": (1, 4096, 1280),
    "wq_b": (1, 8192, 1280),
    "wo_a": (2, 1024, 4096),
    "wo_b": (1, 5120, 2048),
    "wqkv_a": (1, 1792, 5120),
}


def _stage_rows(w, role, tn, tk):
    """Native preshuffle -> [pair, owner, K stage, N/16, 16*TK] in LDS order."""
    b, n, k = SHAPES[role]
    rows = w.view(torch.uint8).view(b, n // 16, k * 16)
    return rows.view(-1, 2, tn // 16, -(-k // tk), tk * 16).transpose(2, 3)


def _pack(dst, w, role, tn, tk, phase):
    src = _stage_rows(w, role, tn, tk)
    if (
        dst.numel() != src.numel()
        or dst.dtype != torch.uint8
        or tn * tk not in (2 * G, 4 * G)
    ):
        raise ValueError("bad attention placement extent or grain count")
    mask = sum(int(bit) << i for i, bit in enumerate(phase))
    q = np.arange(dst.numel() // (2 * G), dtype=np.int64)
    flip = (phase[q >> 6] ^ (q >> 2) ^ (q >> 5)) & 1
    stages = flip.reshape(-1, tn * tk // G)
    if not np.all(stages == stages[:, :1]):
        raise RuntimeError("stage crosses an owner boundary")
    # Validate the inverse with the kernel's stage-base formula, including every
    # byte of the K tail. This also checks the scalar page mask independently.
    g = tn * tk // G
    base = q[::g]
    half = ((mask >> (base >> 6)) ^ (base >> 2) ^ (base >> 5)) & 1
    grains = dst.view(-1, G)
    for owner in (0, 1):
        perm = torch.as_tensor(2 * q + (flip ^ owner), device=w.device)
        grains.index_copy_(0, perm, src[:, owner].contiguous().view(-1, G))
        gather = 2 * q + np.repeat(half ^ owner, g)
        back = grains.index_select(0, torch.as_tensor(gather, device=w.device))
        if not torch.equal(back.view_as(src[:, owner]), src[:, owner]):
            raise RuntimeError(("C16 placement round trip", role, owner))
    return mask


def _probe_attn_phase(buf: torch.Tensor, npass: int = 6):
    """Return physical phase, weak pages, per-prober agreement, and fit stats."""
    import flydsl.expr as fx

    from .kernels.dep4 import _probe, domains_match
    from .kernels.iod.probe_loc1 import (
        _PAR,
        MAX_LAUNCHES,
        MIN_CLASS_AGREE,
        NGRAN,
        PROBERS,
        WIN,
        _drain_dirty_lines,
    )
    from .kernels.tensor_shim import _run_compiled, ptr_arg

    nbytes = buf.numel() * buf.element_size()
    if buf.data_ptr() % PAGE or nbytes % PAGE:
        raise ValueError("need full aligned pages")
    base, npg = buf.data_ptr(), nbytes // WIN
    assert npass + 1 <= MAX_LAUNCHES
    dev = buf.device
    lat = torch.zeros(PROBERS * (npg * NGRAN + 2), dtype=torch.int32, device=dev)
    stream = fx.Stream(torch.cuda.current_stream(dev))
    _drain_dirty_lines(dev)
    est = []
    grain_votes = np.zeros((npg, 16), dtype=np.int32)
    rotations = []
    for line in range(MAX_LAUNCHES):
        _run_compiled(
            _probe,
            base,
            ptr_arg(lat),
            npg,
            line,
            stream,
            specialization_key=dev.index,
        )
        h = lat.cpu().numpy()
        t = h[: PROBERS * npg * NGRAN].reshape(PROBERS, npg, NGRAN)
        odd_fast = np.median(t[:, :, _PAR == 1], 2) < np.median(t[:, :, _PAR == 0], 2)
        vx = h[-2 * PROBERS : -PROBERS].astype(np.int64)
        domains = vx >> 2
        if not domains_match(vx, vx[0]):
            continue
        rotations.append(int(domains.sum()))
        if len(rotations) == 1:
            continue
        est.append(domains[:, None] ^ odd_fast.astype(np.int64))
        threshold = np.median(t, axis=2, keepdims=True)
        grain_votes += np.sum((t > threshold) ^ domains[:, None, None], axis=0).astype(
            np.int32
        )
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
    grain_home = grain_votes * 2 > n
    fit = (grain_home == (phase[:, None] ^ _PAR)).mean(1)
    if fit.min() < 0.90:
        raise RuntimeError(("per-window granule fit", fit.min()))
    pages = phase.reshape(-1, 8) ^ np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.uint8)
    if np.any(pages != pages[:, :1]):
        raise RuntimeError("home phase differs across 256 KiB windows")
    return (
        pages[:, 0],
        weak,
        agree,
        {
            "min_window_fit": float(fit.min()),
            "granule_fit": float(fit.mean()),
            "passes": len(est),
        },
    )


class Bank:
    def __init__(self, role, w, rows, name, cfg):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("C16 placement during capture")
        self.role, self.rows, self.name = role, rows, name
        self.tile = tn, tk = cfg["tile_n"], cfg["tile_k"]
        self.source = w
        b, n, k = SHAPES[role]
        nt = n // tn
        if (
            tuple(w.shape) not in ((b * n, k), (b, n, k))
            or not w.is_contiguous()
            or w.dtype != torch.float8_e4m3fn
            or n % tn
            or tn % 32
            or tk % 128
            or nt % 8
            or k % tk
            or tn * tk not in (2 * G, 4 * G)
            or (cfg["split_k"], cfg["cluster_m"], cfg["cluster_n"]) != (1, 1, 1)
        ):
            raise ValueError(("invalid C16 weight or tile", role, w.shape, name))
        kp = -(-k // tk) * tk
        size = b * n * kp
        pages = -(-size // PAGE)
        if pages > 28:
            raise ValueError("page mask overlaps queue phase")
        raw = torch.empty((pages + 1) * PAGE - 1, dtype=torch.uint8, device=w.device)
        off = -raw.data_ptr() % PAGE
        dst = raw[off : off + pages * PAGE]
        dst.zero_()
        if dst.data_ptr() % PAGE or dst.data_ptr() == w.data_ptr():
            raise RuntimeError("invalid aligned allocation")
        for passes in (6, 10, 14):
            phase, weak, agree, stats = _probe_attn_phase(dst, passes)
            if phase is not None and not weak and np.all(agree >= 0.90):
                break
        else:
            raise RuntimeError(("unresolved C16 pages", role, weak, agree, stats))
        if (
            phase.shape != (pages,)
            or not np.isin(phase, [0, 1]).all()
            or stats["passes"] != passes
            or not stats["min_window_fit"] >= 0.90
        ):
            raise RuntimeError(("bad C16 page validation", role, phase, stats))
        self.backing = dst
        self.mask = _pack(dst[:size], w, role, tn, tk, phase)
        self.weight = dst[:size].view(w.dtype).view(b, n, kp)
