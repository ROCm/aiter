# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Mamba-2 SSD chunked scan (FlyDSL), forward and backward.

``mamba_chunk_scan_combined`` takes the arguments of ``mamba_ssm``'s function of
the same name, including variable-length batches (``cu_seqlens``), and is
differentiable.

Internally every batch is one flat run of whole chunks: each sequence starts a
new chunk, and a ragged sequence's last chunk is padded with ``dt = 0`` tokens,
which change neither the state nor any gradient. Tile configs are autotuned
per kernel from measured defaults; ``AITER_MAMBA2_AUTOTUNE=1`` tunes them once
per shape bucket instead.
"""

import functools
import itertools
import math
import os
from dataclasses import dataclass, replace

import flydsl.expr as fx
import torch
from flydsl.autotune import do_bench

from aiter import logger
from aiter.jit.utils.chip_info import (
    get_cu_num,
    get_gfx_runtime,
    get_lds_capacity_bytes,
)
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from .kernels.mamba2_ssd_kernels import (
    MAX_THREADS,
    TILE,
    WAVE,
    build_bwd_intra,
    build_bwd_state,
    build_chunk_cumsum,
    build_chunk_cumsum_staged,
    build_compute_out,
    build_fwd_pass_state,
    bwd_intra_lds_bytes,
    chunk_cumsum_staged_lds_bytes,
    chunk_cumsum_staged_supported,
    compute_out_lds_bytes,
    fwd_pass_state_lds_bytes,
    fwd_pass_state_supported,
)

# RDNA3 / RDNA3.5 and RDNA4: wave32 bf16 16x16x16 WMMA (see ``wmma_layout``).
SUPPORTED_GFX = [
    "gfx1100",
    "gfx1101",
    "gfx1102",
    "gfx1150",
    "gfx1151",
    "gfx1152",
    "gfx1200",
    "gfx1201",
]

_CUMSUM_BLOCK_H = 32
_TILE_REPEATS = (1, 2, 4)  # 16-wide WMMA tiles per wave along a dimension
_STATE_WAVES = (1, 2)  # pass_state waves per block, side by side on the state columns
_AUTOTUNE = os.environ.get("AITER_MAMBA2_AUTOTUNE", "0") == "1"
_tuned = {}

# Measured defaults (gfx1150, Mamba-2 checkpoint and synthetic shapes): each
# kernel takes the first valid entry, (rm, rn, ks, wn). Two waves sharing the x
# slab win the forward up to state 128 (every Mamba-2 checkpoint); one wide wave
# wins beyond. Autotuning only replaces a default that a candidate clearly beats.
_STATE_FWD_PREF = ((4, 2, 2, 2), (4, 4, 1, 1), (4, 2, 1, 1), (2, 2, 2, 1), (2, 2, 1, 1))
_STATE_FWD_WIDE_PREF = ((4, 4, 1, 1), (4, 2, 1, 1), (2, 2, 2, 1), (2, 2, 1, 1))
_STATE_BWD_PREF = ((4, 2, 1, 2), (4, 2, 1, 1), (2, 4, 1, 1), (2, 2, 2, 1), (2, 2, 1, 1))
_TUNE_ROUNDS = 3
_TUNE_MARGIN = 0.97  # a candidate must be 3% faster than the default


def _state_configs(P, N, L):
    lds = get_lds_capacity_bytes(get_gfx_runtime())
    for wn, rm, rn, ks in itertools.product(
        _STATE_WAVES, _TILE_REPEATS, _TILE_REPEATS, _TILE_REPEATS
    ):
        if P % (16 * rm) or N % (16 * rn * wn) or L % (16 * ks):
            continue
        if not fwd_pass_state_supported(rm, rn, ks, wn):
            continue
        if fwd_pass_state_lds_bytes(rm, rn, ks, wn) > lds:
            continue
        yield {"rm": rm, "rn": rn, "ks": ks, "wn": wn}


def _out_configs(P, N, L):
    # Plain grid, or persistent at 1-2 blocks per CU;
    # the state-tile K loop runs 4 tiles per trip or fully unrolled.
    lds = get_lds_capacity_bytes(get_gfx_runtime())
    nk = N // 16
    kus = sorted({nk} | ({4} if nk % 4 == 0 else set()))
    for rp, ku, (persistent, occupancy) in itertools.product(
        _TILE_REPEATS, kus, ((False, 0), (True, 1), (True, 2))
    ):
        if P % (16 * rp) or compute_out_lds_bytes(L, rp) > lds:
            continue
        yield {"rp": rp, "ku": ku, "persistent": persistent, "occupancy": occupancy}


def _cumsum_configs(num_heads, chunk_size):
    # The direct kernel comes last, so it stays the untuned default.
    lds = get_lds_capacity_bytes(get_gfx_runtime())
    if chunk_cumsum_staged_supported(
        num_heads, chunk_size, _CUMSUM_BLOCK_H
    ) and lds >= chunk_cumsum_staged_lds_bytes(num_heads, chunk_size, _CUMSUM_BLOCK_H):
        yield {"cumsum": "staged"}
    yield {"cumsum": "direct"}


def _first_preferred(configs, prefs):
    for rm, rn, ks, wn in prefs:
        cfg = {"rm": rm, "rn": rn, "ks": ks, "wn": wn}
        if cfg in configs:
            return cfg
    return configs[-1]


def _default_state(configs, backward, state_size):
    if backward:
        return _first_preferred(configs, _STATE_BWD_PREF)
    wide = state_size > 128
    return _first_preferred(configs, _STATE_FWD_WIDE_PREF if wide else _STATE_FWD_PREF)


def _default_out(configs, state_size):
    # Widest P tile, plain grid; unroll the state loop up to 16 tiles (more spills).
    nk = state_size // 16
    ku = nk if nk <= 16 else 4
    plain = [c for c in configs if not c["persistent"]]
    same_ku = [c for c in plain if c["ku"] == ku] or plain or configs
    return max(same_ku, key=lambda c: c["rp"])


def _default_cumsum(configs):
    return configs[0]  # staged when it is supported and fits, else direct


def default_config(head_size, state_size, chunk_size, num_heads=1):
    """The measured defaults for one shape (forward state walk)."""
    state = _default_state(
        list(_state_configs(head_size, state_size, chunk_size)), False, state_size
    )
    out = _default_out(
        list(_out_configs(head_size, state_size, chunk_size)), state_size
    )
    return {
        **state,
        **out,
        **_default_cumsum(list(_cumsum_configs(num_heads, chunk_size))),
    }


# Compiled handles are per device (``_run_compiled`` caches one per launcher),
# so every factory takes the device index as its first cache key.
@functools.cache
def _cumsum(device, H, L, staged=False):
    build = build_chunk_cumsum_staged if staged else build_chunk_cumsum
    return build(H, L, _CUMSUM_BLOCK_H)


@functools.cache
def _state(
    device,
    H,
    G,
    P,
    N,
    L,
    rm,
    rn,
    ks,
    backward=False,
    state_f32=False,
    wn=1,
    split=False,
):
    return build_fwd_pass_state(
        get_gfx_runtime(), H, G, P, N, L, rm, rn, ks, backward, state_f32, wn, split
    )


@functools.cache
def _bwd_state(device, H, G, P, N, L):
    return build_bwd_state(get_gfx_runtime(), H, G, P, N, L)


@functools.cache
def _bwd_intra(device, H, G, P, N, L):
    return build_bwd_intra(get_gfx_runtime(), H, G, P, N, L)


@functools.cache
def _out(device, H, G, P, N, L, rp, ku, persistent):
    return build_compute_out(get_gfx_runtime(), H, G, P, N, L, rp, ku, persistent)


def _tuning_key(x, b, num_seqs, *flags):
    """Shape bucket: varlen batches vary in length, so token and sequence counts
    are rounded up to powers of two."""

    def bucket(n):
        return 1 << max(n - 1, 0).bit_length()

    return (
        x.shape[1:],
        b.shape[1:],
        bucket(x.shape[0]),
        bucket(num_seqs),
        x.device,
        *flags,
    )


def _tuned_config(name, key, configs, launch, config, default):
    """An explicit ``config`` wins; else the measured ``default``, which
    autotuning (opt-in) replaces only with a clearly faster candidate."""
    if config is not None:
        return config
    if not _AUTOTUNE:
        return default
    if (name, key) not in _tuned:
        for cfg in configs:
            launch(cfg)  # compile outside the timed region
        # Interleaved rounds and a median: on a shared-memory iGPU, clocks and
        # cache state drift between back-to-back timings of single candidates.
        rounds = [
            [do_bench(lambda cfg=cfg: launch(cfg)) for cfg in configs]
            for _ in range(_TUNE_ROUNDS)
        ]
        ms = [
            sorted(r[i] for r in rounds)[_TUNE_ROUNDS // 2] for i in range(len(configs))
        ]
        best = min(range(len(configs)), key=ms.__getitem__)
        base = ms[configs.index(default)]
        pick = configs[best] if ms[best] < _TUNE_MARGIN * base else default
        logger.info(
            f"mamba2 {name}: {pick} ({min(ms[best], base) * 1e3:.1f} us; "
            f"default {base * 1e3:.1f} us, {len(configs)} configs)"
        )
        _tuned[name, key] = pick
    return _tuned[name, key]


_MAX_BUFFER_BYTES = 2**31
# compute_out runs one wave per 16 tokens of a chunk.
MAX_CHUNK_SIZE = MAX_THREADS // WAVE * TILE


@dataclass(frozen=True)
class _Layout:
    """Where each token sits in the padded flat chunk layout."""

    real_tokens: int  # cu_seqlens[-1]
    num_tokens: int  # padded: num_chunks * chunk_size
    seq_chunks: torch.Tensor  # int32 [S + 1], first chunk of each sequence
    dst: torch.Tensor | None  # padded position of each token; None if no padding


@functools.lru_cache(maxsize=64)
def _cached_packed_layout(cu, chunk_size, device):
    """cu: cu_seqlens as a tuple. Keyed by value, as callers may refill the tensor."""
    lens = [e - s for s, e in itertools.pairwise(cu)]
    if cu[0] != 0 or min(lens) < 0:
        raise ValueError("cu_seqlens must start at 0 and never decrease")
    chunks = [-(-n // chunk_size) for n in lens]
    offsets = [0, *itertools.accumulate(chunks)]
    dst = None
    if any(n % chunk_size for n in lens):
        lens_t = torch.tensor(lens, device=device)
        seq = torch.repeat_interleave(torch.arange(len(lens), device=device), lens_t)
        pos = torch.arange(cu[-1], device=device) - torch.tensor(cu, device=device)[seq]
        dst = torch.tensor(offsets, device=device)[seq] * chunk_size + pos
    seq_chunks = torch.tensor(offsets, dtype=torch.int32, device=device)
    return _Layout(cu[-1], offsets[-1] * chunk_size, seq_chunks, dst)


def _packed_layout(cu_seqlens, chunk_size):
    if torch.cuda.is_current_stream_capturing():  # .tolist() would sync
        raise RuntimeError(
            "mamba_chunk_scan_combined: packed sequences are not supported "
            "inside CUDA graph capture"
        )
    cu = tuple(cu_seqlens.tolist())  # one host sync per call
    return _cached_packed_layout(cu, chunk_size, cu_seqlens.device)


def _uniform_layout(batch, seqlen, chunk_size, device):
    """Equal-length rows. Not cached: built from device ops alone, so a CUDA graph
    records it like any intermediate instead of pointing into a cache."""
    per_seq = -(-seqlen // chunk_size)
    seq_chunks = torch.arange(batch + 1, dtype=torch.int32, device=device) * per_seq
    dst = None
    if seqlen % chunk_size:
        rows = torch.arange(batch, device=device)[:, None] * (per_seq * chunk_size)
        dst = (rows + torch.arange(seqlen, device=device)).flatten()
    return _Layout(batch * seqlen, batch * per_seq * chunk_size, seq_chunks, dst)


def _pad(t, layout):
    """[T, ...] -> [num_tokens, ...], zero padding."""
    if layout.dst is None:
        return t
    return t.new_zeros(layout.num_tokens, *t.shape[1:]).index_copy(0, layout.dst, t)


def _unpad(t, layout):
    return t if layout.dst is None else t.index_select(0, layout.dst)


def _check_buffers(
    num_tokens, num_heads, head_size, num_groups, state_size, num_chunks, num_seqs
):
    # Buffer descriptors use 32-bit byte offsets over the whole buffer.
    largest = max(
        num_tokens * num_heads * head_size * 2,
        num_tokens * num_groups * state_size * 2,
        num_heads * num_tokens * 4,
        # chunk and final states, fp32 in the backward
        num_heads * max(num_chunks, num_seqs) * head_size * state_size * 4,
    )
    if largest >= _MAX_BUFFER_BYTES:
        raise ValueError(
            f"a {largest}-byte buffer exceeds the {_MAX_BUFFER_BYTES}-byte limit of "
            "32-bit buffer offsets; split the batch"
        )


def _chunk_cumsum(a, dt, chunk_size, stream, config=None):
    """dt [T, H] f32 -> (decay [H, T] in log2 units, dt [H, T]).

    Two kernels give bitwise-identical results; the tuner keeps the faster one
    per shape. The LDS-staged one writes whole rows instead of scattered 4-byte
    stores, which avoids partial-line write-backs once the rows outgrow L2.
    """
    num_tokens, num_heads = dt.shape
    decay_ht = dt.new_empty(num_heads, num_tokens, dtype=torch.float32)
    dt_ht = torch.empty_like(decay_ht)

    def launch(cfg):
        _run_compiled(
            _cumsum(dt.device.index, num_heads, chunk_size, cfg["cumsum"] == "staged"),
            a,
            dt,
            decay_ht,
            dt_ht,
            num_tokens,
            num_tokens // chunk_size,
            1,
            stream,
        )

    configs = list(_cumsum_configs(num_heads, chunk_size))
    if config is not None:
        config = {"cumsum": config.get("cumsum", "direct")}
    key = _tuning_key(dt, a, 1, chunk_size)
    launch(
        _tuned_config(
            "chunk_cumsum", key, configs, launch, config, _default_cumsum(configs)
        )
    )
    return decay_ht, dt_ht


def _pass_state(
    x,
    b,
    dt_ht,
    decay_ht,
    init_state,
    layout,
    chunk_size,
    stream,
    config,
    backward=False,
    state_dtype=torch.bfloat16,
    split=False,
):
    """Walk each sequence's chunks; return the state entering every chunk and each
    sequence's final state. With ``backward`` (x, b, init_state = dout, c,
    dfinal_state) the walk runs in reverse and returns the state gradients."""
    num_tokens, num_heads, head_size = x.shape
    num_groups, state_size = b.shape[1], b.shape[2]
    num_chunks = num_tokens // chunk_size
    hiddens = x.new_empty(
        num_heads, num_chunks, head_size, state_size, dtype=state_dtype
    )
    # split: bf16 high / low pairs laid out as in build_fwd_pass_state; only the
    # backward walk also fills ``hiddens``.
    hiddens_t = hiddens
    if split and backward:
        hiddens_t = torch.empty_like(hiddens)
    final_state = torch.empty_like(init_state)
    num_seqs = init_state.shape[0]

    def launch(cfg):
        _run_compiled(
            _state(
                x.device.index,
                num_heads,
                num_groups,
                head_size,
                state_size,
                chunk_size,
                cfg["rm"],
                cfg["rn"],
                cfg["ks"],
                backward,
                state_dtype == torch.float32,
                cfg.get("wn", 1),
                split,
            ),
            x,
            b,
            decay_ht,
            dt_ht,
            init_state,
            hiddens,
            hiddens_t,
            final_state,
            layout.seq_chunks,
            num_tokens,
            num_seqs,
            stream,
        )

    configs = list(_state_configs(head_size, state_size, chunk_size))
    key = _tuning_key(x, b, num_seqs, chunk_size, backward, state_dtype)
    default = _default_state(configs, backward, state_size)
    launch(_tuned_config("pass_state", key, configs, launch, config, default))
    return (hiddens, hiddens_t, final_state) if split else (hiddens, final_state)


def _compute_out(x, b, c, d, dt_ht, decay_ht, hiddens, chunk_size, stream, config):
    num_tokens, num_heads, head_size = x.shape
    num_groups, state_size = b.shape[1], b.shape[2]
    out = torch.empty_like(x)
    num_chunks = num_tokens // chunk_size

    def launch(cfg):
        if cfg["persistent"]:
            num_programs = cfg["occupancy"] * get_cu_num()
        else:
            num_programs = num_chunks * num_heads * head_size // (16 * cfg["rp"])
        _run_compiled(
            _out(
                x.device.index,
                num_heads,
                num_groups,
                head_size,
                state_size,
                chunk_size,
                cfg["rp"],
                cfg["ku"],
                cfg["persistent"],
            ),
            x,
            b,
            c,
            d,
            decay_ht,
            dt_ht,
            hiddens,
            out,
            num_tokens,
            1,
            num_programs,
            stream,
        )

    configs = list(_out_configs(head_size, state_size, chunk_size))
    key = _tuning_key(x, b, 1, chunk_size)
    default = _default_out(configs, state_size)
    launch(_tuned_config("compute_out", key, configs, launch, config, default))
    return out


def _chunked(t, chunk_size):
    """[T, K, ...] -> contiguous [K, num_chunks, chunk_size, ...]."""
    T, K = t.shape[:2]
    return (
        t.reshape(T // chunk_size, chunk_size, K, *t.shape[2:])
        .movedim(2, 0)
        .contiguous()
    )


def _unchunked(t):
    """[K, num_chunks, chunk_size, ...] -> [T, K, ...]."""
    K, nc, L = t.shape[:3]
    return t.movedim(0, 2).reshape(nc * L, K, *t.shape[3:])


def _bmm_f32(a, b):
    """bf16 x bf16 -> fp32 batched matmul over leading dims: exact products, fp32
    sums, so as accurate as an fp32 matmul of the same values, on WMMA."""
    lead = a.shape[:-2]
    out = torch.bmm(
        a.reshape(-1, *a.shape[-2:]),
        b.reshape(-1, *b.shape[-2:]),
        out_dtype=torch.float32,
    )
    return out.view(*lead, *out.shape[-2:])


def _chunk_grads(x, a, b, c, d, dt_ht, decay_ht, hiddens, dout, dhiddens, L):
    """Per-chunk gradients from the chunk states and state gradients (fp32).

    Numerics: no small quantity is formed as a difference of large, separately
    rounded ones (the decay gradient's reverse cumsum is a direct suffix scan;
    ddt is accumulated without dt and never divided by it), and the decay
    gradient of the shift-invariant terms -- those depending only on d_t - d_s
    within a chunk -- is re-centred to sum to exactly zero, as the exact
    gradient does.

    B and C are shared by the heads of a group and their gradients are summed
    over them, so C B^T and the dB / dC matmuls run once per group, on the
    head-summed dcb. Shapes: [heads or groups, chunks, L, ...].
    """
    T, H, _ = x.shape
    G = b.shape[1]
    HPG, nc = H // G, T // L

    def per_head(t):  # [G, ...] -> [G, 1, ...], broadcast over a group's heads
        return t[:, None]

    def grouped(t):  # [H, ...] -> [G, HPG, ...]
        return t.view(G, HPG, *t.shape[1:])

    Xb, DOb = _chunked(x, L), _chunked(dout, L)  # bf16 [H, nc, L, P]
    Bb, Cb = _chunked(b, L), _chunked(c, L)  # bf16 [G, nc, L, N]
    X, DO, Bm, Cm = Xb.float(), DOb.float(), Bb.float(), Cb.float()
    DT = grouped(dt_ht.view(H, nc, L))
    dec = grouped(decay_ht.view(H, nc, L)) * math.log(2.0)  # log2 -> natural units
    gl = dec[..., -1]
    causal = torch.ones(L, L, dtype=torch.bool, device=x.device).tril()
    seg = torch.exp(  # mask before exp: the upper triangle would overflow
        torch.where(causal, dec[..., :, None] - dec[..., None, :], -torch.inf)
    )
    w_b = DT * torch.exp(gl[..., None] - dec)  # weight of B_s in the state update

    cb_raw = per_head(_bmm_f32(Cb, Bb.transpose(-1, -2)))  # exact: bf16 operands
    cb = cb_raw * seg
    hm = grouped(_bmm_f32(DOb, Xb.transpose(-1, -2)))  # dout_t . x_s, without dt
    dcb = hm * DT[..., None, :] * seg
    m = dcb * cb_raw
    hid, dhid = grouped(hiddens), grouped(dhiddens)
    Xg, DOg = grouped(X), grouped(DO)

    dx = DOg * d.view(G, HPG, 1, 1, 1) + DT[..., None] * (cb.transpose(-1, -2) @ DOg)
    dx = dx + (per_head(Bm) * w_b[..., None]) @ dhid.transpose(-1, -2)
    u = Xg @ dhid
    q = torch.exp(gl[..., None] - dec) * (u * per_head(Bm)).sum(-1)
    ddt = (cb * hm).sum(-2) + q
    dD = (DOg * Xg).sum((2, 3, 4))  # [G, HPG]

    v = DOg @ hid
    e_d = torch.exp(dec)[..., None]
    dcb_sum = dcb.sum(1)  # over the group's heads
    dc = (v * e_d).sum(1) + dcb_sum @ Bm
    db = dcb_sum.transpose(-1, -2) @ Cm + (u * w_b[..., None]).sum(1)

    dd = (v * per_head(Cm) * e_d).sum(-1)
    dd_shift = m.sum(-1) - m.sum(-2) - DT * q
    dd_shift[..., -1] += (DT * q).sum(-1)
    dd = dd + dd_shift - dd_shift.mean(-1, keepdim=True)
    dd[..., -1] += (dhid * hid).sum((-1, -2)) * torch.exp(gl)
    dd_rev = dd.flip(-1).cumsum(-1).flip(-1)  # suffix scan
    ddt = ddt + dd_rev * a.view(G, HPG, 1, 1)
    da = (DT * dd_rev).sum((2, 3)).reshape(H)

    def flat(t):  # [G, HPG, nc, L, ...] -> [T, H, ...]
        return _unchunked(t.reshape(H, *t.shape[2:]))

    return flat(dx), da, _unchunked(db), _unchunked(dc), dD.reshape(H), flat(ddt)


def _fused_grads(x, a, b, c, d, dt_ht, decay_ht, hid_t, dout, dhid, dhid_t, L, stream):
    """``_chunk_grads`` with everything per head in two FlyDSL kernels; only the
    group-level [L, L] products and the per-token decay gradient stay in torch."""
    T, H, P = x.shape
    G, N = b.shape[1:]
    nc, dev = T // L, x.device.index
    Bc, Cc = _chunked(b, L), _chunked(c, L)  # [G, nc, L, N]
    cb_t = _bmm_f32(Bc, Cc.transpose(-1, -2)).contiguous()  # [s, t]

    def f32(*shape):
        return dt_ht.new_empty(shape)

    db, dc, vc, hdot = (
        f32(T, G, N),
        f32(T, G, N),
        f32(N // TILE, H, T),
        f32(N // TILE, L // TILE, H, nc),
    )
    _run_compiled(
        _bwd_state(dev, H, G, P, N, L),
        x,
        dout,
        c,
        decay_ht,
        dt_ht,
        hid_t,
        dhid_t,
        db,
        dc,
        vc,
        hdot,
        T,
        nc,
        stream,
    )
    dx, dcb_t = torch.empty_like(x), torch.empty_like(cb_t)
    r, q, m_row, diag = (f32(H, T) for _ in range(4))
    _run_compiled(
        _bwd_intra(dev, H, G, P, N, L),
        x,
        dout,
        b,
        d,
        cb_t,
        decay_ht,
        dt_ht,
        dhid,
        dx,
        dcb_t,
        r,
        q,
        m_row,
        diag,
        T,
        nc,
        stream,
    )
    db = db + _unchunked(dcb_t @ Cc.float())
    dc = dc + _unchunked(dcb_t.transpose(-1, -2) @ Bc.float())

    r, q, m_row, vc = (t.view(H, nc, L) for t in (r, q, m_row, vc.sum(0)))
    DT = dt_ht.view(H, nc, L)
    shift = m_row - DT * (r + q)
    shift[..., -1] += (DT * q).sum(-1)
    dd = vc + shift - shift.mean(-1, keepdim=True)
    dd[..., -1] += hdot.sum((0, 1))
    dd = dd.flip(-1).cumsum(-1).flip(-1)  # suffix scan
    ddt = r + q + dd * a.view(H, 1, 1)
    da = (DT * dd).sum((1, 2))
    return dx, da, db, dc, diag.sum(1), _unchunked(ddt)


def _forward(x, dt, a, b, c, d, init_state, layout, chunk_size, config):
    with torch.cuda.device(x.device):
        stream = fx.Stream(torch.cuda.current_stream(x.device))
        decay_ht, dt_ht = _chunk_cumsum(a, dt, chunk_size, stream, config)
        hiddens, final_state = _pass_state(
            x, b, dt_ht, decay_ht, init_state, layout, chunk_size, stream, config
        )
        out = _compute_out(
            x, b, c, d, dt_ht, decay_ht, hiddens, chunk_size, stream, config
        )
    return out, final_state


# The backward's own chunk length. The chunked math is exact for any chunking and
# the backward recomputes the chunk states anyway, so it splits each forward chunk
# into sub-chunks: the per-chunk work over [L, L] tiles scales with T * L.
_BWD_CHUNK = 64


def _bwd_chunk(num_tokens, num_heads, head_size, state_size, chunk_size):
    """Smallest sub-chunk whose fp32 states stay within the buffer limit; the
    forward chunk itself always does (``_check_buffers``)."""
    chunk_state_bytes = num_heads * head_size * state_size * 4
    for sub in range(_BWD_CHUNK, chunk_size, _BWD_CHUNK):
        state_bytes = num_tokens // sub * chunk_state_bytes
        if chunk_size % sub == 0 and state_bytes < _MAX_BUFFER_BYTES:
            return sub
    return chunk_size


def _fused_fits(num_tokens, num_heads, head_size, num_groups, state_size, chunk_size):
    """Whether the fused kernels' LDS and fp32 buffers (dB / dC, the partial sums
    per 16 state columns, C B^T) fit; ``_check_buffers`` covers the others."""
    lds = get_lds_capacity_bytes(get_gfx_runtime())
    per_token = max(
        num_groups * state_size, num_heads * state_size // TILE, num_groups * chunk_size
    )
    return (
        bwd_intra_lds_bytes(head_size, chunk_size) <= lds
        and num_tokens * per_token * 4 < _MAX_BUFFER_BYTES
    )


def _backward(x, dt, a, b, c, d, init_state, dout, dfinal, layout, chunk_size, config):
    """Chunk states (fp32) and state gradients come from the pass_state kernel run
    both ways, the per-chunk gradients from two fused kernels (or torch, for
    shapes those do not fit)."""
    sub = _bwd_chunk(*x.shape, b.shape[2], chunk_size)
    if sub != chunk_size:  # sequences start on forward chunks
        layout = replace(layout, seq_chunks=layout.seq_chunks * (chunk_size // sub))
        chunk_size = sub
    with torch.cuda.device(x.device):
        stream = fx.Stream(torch.cuda.current_stream(x.device))
        decay_ht, dt_ht = _chunk_cumsum(a, dt, chunk_size, stream, config)
        fused = _fused_fits(*x.shape, *b.shape[1:], chunk_size)
        walk = (layout, chunk_size, stream, config)
        mode = {"state_dtype": torch.float32, "split": fused}
        *hid, _ = _pass_state(x, b, dt_ht, decay_ht, init_state, *walk, **mode)
        *dhid, dinit = _pass_state(
            dout, c, dt_ht, decay_ht, dfinal, *walk, backward=True, **mode
        )
        if fused:
            grads = _fused_grads(
                x, a, b, c, d, dt_ht, decay_ht, hid[1], dout, *dhid, chunk_size, stream
            )
        else:
            grads = _chunk_grads(
                x, a, b, c, d, dt_ht, decay_ht, *hid, dout, *dhid, chunk_size
            )
        dx, da, db, dc, dd, ddt = grads
    return dx.to(x.dtype), ddt, da, db.to(b.dtype), dc.to(c.dtype), dd, dinit


class _ChunkScan(torch.autograd.Function):
    """Scan over the padded flat layout: x [T, H, P], dt [T, H] f32, b / c [T, G, N],
    a / d [H] f32, init_state [S, H, P, N] f32 -> out, final_state [S, H, P, N]."""

    @staticmethod
    def forward(ctx, x, dt, a, b, c, d, init_state, layout, chunk_size, config):
        ctx.save_for_backward(x, dt, a, b, c, d, init_state)
        ctx.layout, ctx.chunk_size, ctx.config = layout, chunk_size, config
        if x.shape[0] == 0:  # no tokens: the states pass through
            return torch.empty_like(x), init_state.clone()
        return _forward(x, dt, a, b, c, d, init_state, layout, chunk_size, config)

    @staticmethod
    def backward(ctx, dout, dfinal):
        x, dt, a, b, c, d, init_state = ctx.saved_tensors
        dout = torch.zeros_like(x) if dout is None else dout.to(x.dtype).contiguous()
        dfinal = torch.zeros_like(init_state) if dfinal is None else dfinal.float()
        if x.shape[0] == 0:
            zeros = [torch.zeros_like(t) for t in (x, dt, a, b, c, d)]
            return (*zeros, dfinal, None, None, None)
        grads = _backward(
            x,
            dt,
            a,
            b,
            c,
            d,
            init_state,
            dout,
            dfinal.contiguous(),
            ctx.layout,
            ctx.chunk_size,
            ctx.config,
        )
        return (*grads, None, None, None)


def _cu_seqlens(x, cu_seqlens, seq_idx):
    """Packed sequences' cu_seqlens, or None for a batch of equal-length rows."""
    batch = x.shape[0]
    if cu_seqlens is None and seq_idx is None:
        return None
    if batch != 1:
        raise ValueError("packed sequences (cu_seqlens / seq_idx) need batch size 1")
    if cu_seqlens is None:
        if seq_idx.shape != x.shape[:2]:
            raise ValueError(f"seq_idx must have shape {tuple(x.shape[:2])}")
        # A sequence starts wherever the id changes; the ids need not count from 0.
        ids = seq_idx[0]
        starts = torch.nonzero(ids[1:] != ids[:-1])[:, 0] + 1
        cu_seqlens = torch.cat(
            [starts.new_zeros(1), starts, starts.new_full((1,), x.shape[1])]
        )
    if cu_seqlens.dim() != 1 or cu_seqlens.numel() < 2 or cu_seqlens.device != x.device:
        raise ValueError("cu_seqlens must be 1-D with >= 2 entries, on x's device")
    return cu_seqlens


def _check_inputs(x, dt, A, B, C, chunk_size, D, z, dt_bias, initial_states, num_seqs):
    gfx = get_gfx_runtime()
    if gfx not in SUPPORTED_GFX:
        raise RuntimeError(f"mamba2 FlyDSL kernels support {SUPPORTED_GFX}; got {gfx}")
    if x.dim() != 4 or B.dim() != 4:
        raise ValueError(f"x and B must be 4-D, got {x.dim()}-D and {B.dim()}-D")
    batch, seqlen, nheads, headdim = x.shape
    ngroups, dstate = B.shape[2], B.shape[3]
    expected = {
        "dt": (dt, (batch, seqlen, nheads)),
        "A": (A, (nheads,)),
        "B": (B, (batch, seqlen, ngroups, dstate)),
        "C": (C, (batch, seqlen, ngroups, dstate)),
        "z": (z, x.shape),
        "dt_bias": (dt_bias, (nheads,)),
        "initial_states": (initial_states, (num_seqs, nheads, headdim, dstate)),
    }
    if D is not None:
        expected["D"] = (D, (nheads,) if D.dim() == 1 else (nheads, headdim))
    for name, (t, shape) in expected.items():
        if t is None:
            continue
        if tuple(t.shape) != tuple(shape):
            raise ValueError(
                f"{name} must have shape {tuple(shape)}, got {tuple(t.shape)}"
            )
        if t.device != x.device:
            raise ValueError(f"{name} must be on x's device")
    if not 0 < chunk_size <= MAX_CHUNK_SIZE or chunk_size % 16:
        raise ValueError(
            f"chunk_size must be a multiple of 16 in [16, {MAX_CHUNK_SIZE}]"
        )
    if headdim % 16 or dstate % 16:
        raise ValueError("headdim and dstate must be multiples of 16")
    if nheads % ngroups:
        raise ValueError("nheads must be a multiple of ngroups")
    for name, t in (("x", x), ("B", B), ("C", C)):
        if t.dtype != torch.bfloat16:
            raise ValueError(f"{name} must be bf16, got {t.dtype}")


def mamba_chunk_scan_combined(
    x,
    dt,
    A,
    B,
    C,
    chunk_size,
    D=None,
    z=None,
    dt_bias=None,
    initial_states=None,
    seq_idx=None,
    cu_seqlens=None,
    dt_softplus=False,
    dt_limit=(0.0, float("inf")),
    return_final_states=False,
    return_varlen_states=False,
    config=None,
):
    """Mamba-2 SSD scan with ``mamba_ssm.ops.triton.ssd_combined``'s interface.

    x [b, l, h, p], dt [b, l, h], A [h], B / C [b, l, g, n] (x, B, C in bf16),
    D [h] or [h, p], z [b, l, h, p], dt_bias [h], initial_states [s, h, p, n]
    with s = b, or the number of sequences when packed. Packed sequences (b = 1)
    are given by ``cu_seqlens`` [s + 1] or ``seq_idx`` [1, l]; each starts from its
    own initial state. Returns ``out`` [b, l, h, p], plus the final state of each
    batch row (``return_final_states``) and of each packed sequence
    (``return_varlen_states``), in fp32.
    """
    batch, seqlen, nheads, headdim = x.shape
    cu = _cu_seqlens(x, cu_seqlens, seq_idx)
    num_seqs = batch if cu is None else cu.numel() - 1
    _check_inputs(x, dt, A, B, C, chunk_size, D, z, dt_bias, initial_states, num_seqs)
    if return_varlen_states and cu_seqlens is None and seq_idx is None:
        raise ValueError("return_varlen_states needs cu_seqlens or seq_idx")
    dstate = B.shape[3]

    dt = dt.float()
    if dt_bias is not None:
        dt = dt + dt_bias.float()
    if dt_softplus:
        dt = torch.nn.functional.softplus(dt)
    if tuple(dt_limit) != (0.0, float("inf")):
        dt = dt.clamp(*dt_limit)
    if initial_states is None:
        initial_states = x.new_zeros(
            num_seqs, nheads, headdim, dstate, dtype=torch.float32
        )
    d_head = (
        D.float().contiguous()
        if D is not None and D.dim() == 1
        else A.new_zeros(nheads).float()
    )

    if cu is None:
        layout = _uniform_layout(batch, seqlen, chunk_size, x.device)
    else:
        layout = _packed_layout(cu, chunk_size)
    if layout.real_tokens != batch * seqlen:
        raise ValueError(f"cu_seqlens must end at seqlen={seqlen}")
    num_tokens = batch * seqlen
    _check_buffers(
        layout.num_tokens,
        nheads,
        headdim,
        B.shape[2],
        dstate,
        layout.num_tokens // chunk_size,
        num_seqs,
    )
    if config is not None:
        config = {**default_config(headdim, dstate, chunk_size, nheads), **config}

    def flat(t):
        return _pad(t.reshape(num_tokens, *t.shape[2:]).contiguous(), layout)

    out, states = _ChunkScan.apply(
        flat(x),
        flat(dt),
        A.float().contiguous(),
        flat(B),
        flat(C),
        d_head,
        initial_states.float().contiguous(),
        layout,
        chunk_size,
        config,
    )
    out = _unpad(out, layout).reshape(x.shape)
    if D is not None and D.dim() == 2:
        out = out + (x * D.to(x.dtype)).to(out.dtype)
    if z is not None:
        out = out * torch.nn.functional.silu(z.to(out.dtype))
    results = [out]
    if return_final_states:
        results.append(
            states if cu_seqlens is None and seq_idx is None else states[-1:]
        )
    if return_varlen_states:
        results.append(states)
    return results[0] if len(results) == 1 else tuple(results)
