# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host side of the big-M path of MegaMoeTP.forward (occupancy-2 BM64 asymmetric D-band
compute + MORI SDMA comm engine: bigm_v2_frontend.py, bigm_v2_gemm.py, bigm_v2_kernel.py):
MegaMoeTPBigM (SDMA queues and hipIpc arena, buffers, plans, launches) and bf16 row gather
of the fused tail.
"""

from __future__ import annotations

import functools
import inspect
import os
import time

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
import torch.distributed as dist
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.utils import env as fenv

from aiter.jit.core import AITER_CONFIGS

from ....communication import SdmaComm, compile_signal_read
from ..communication_ops_utils import fence_acquire, fence_release
from ..kernels_common import ceildiv
from ..mega_moe.quant import per_1x32_mx_quant
from ..tensor_shim import (
    _preload_compiled,
    _run_compiled,
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)
from .bigm_v2_frontend import (
    AG_FLAG_BYTES,
    SORT_BLOCK_M,
    compile_bigm_v2_ag_ids_sdma,
    max_sorted_tiles,
)
from .bigm_v2_gemm import (
    DROP_OFF,
    MAX_LDS_OCC2,
    BigMV2LdsLayout,
    default_d_windows,
    hq_tile_bytes,
    hss_tile_bytes,
    s8_row_stride,
)
from .bigm_v2_kernel import (
    BIGM_V2_NQ,
    DEFAULT_PRODUCER_SLOTS,
    Q_XQ,
    Q_XS,
    BigMV2FusedCtrlLayout,
    compile_bigm_v2_kernel,
)
from .bigm_v2_sort import bigm_sort_launch, bigm_sort_workspace_groups
from .bigm_v2_wire import VALID_WIRE_FMTS, wire_row_bytes
from .common import (
    AUX_SYS,
    alive,
    before,
    device_key,
    g_add_agent,
    g_ld_sys,
    g_st_sys,
    i32,
    nearest,
    now,
    poll_sys_ge,
    tuned_rows,
    uni64,
    wait_vm,
)
from .mega_moe_tp_config import NCTA_MAX, PAD

__all__ = [
    "MegaMoeTPBigM",
    "bigm_ctrl_max_tiles",
    "bigm_fits",
    "bigm_p8_plan",
    "bigm_region_sizes",
]

const_expr = fx.const_expr


def _bigm_cached(launch, args):
    """Collective-free: compile launch(*args) without dispatching a kernel."""
    hints = getattr(launch, "compile_hints", None)
    if hints:
        with CompilationContext.compile_hints(hints):
            return _preload_compiled(launch, *args)
    return _preload_compiled(launch, *args)


def _kcopy(dst, src):
    """dst <- src by a shader kernel (avoids ROCr's SDMA copy queue contention on xGMI)."""
    torch.mul(src, 1, out=dst)


def _storage_overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether two tensors overlap in device storage bytes."""
    if a.numel() == 0 or b.numel() == 0 or a.device != b.device:
        return False
    a0 = a.data_ptr()
    a1 = (
        a0
        + (sum((s - 1) * st for s, st in zip(a.shape, a.stride()) if s > 0) + 1)
        * a.element_size()
    )
    b0 = b.data_ptr()
    b1 = (
        b0
        + (sum((s - 1) * st for s, st in zip(b.shape, b.stride()) if s > 0) + 1)
        * b.element_size()
    )
    return a0 < b1 and b0 < a1


def bigm_ctrl_max_tiles(n_tiles_max: int) -> int:
    """Coarse power-of-two bucket for ctrl HRDY capacity so distinct Tmax share cache."""
    n = max(int(n_tiles_max), 1)
    for b in (4096, 16384, 32768, 65536):
        if n <= b:
            return b
    return ceildiv(n, 4096) * 4096


def bigm_fits(
    H: int,
    I: int,
    a8: bool = False,
    h4: bool = False,
    *,
    comm_dtype: str = "fp8",
) -> bool:
    """Whether ``(H, I)`` fits BigM v2's occupancy-2 (<= 80 KiB) LDS and tile constraints."""
    if H < 512 or H % 256 != 0 or I < 128 or I % 128 != 0:
        return False
    if comm_dtype == "int4" and H % 512 != 0:
        return False
    wins = default_d_windows(H)
    if comm_dtype == "int4" and any(w % 512 != 0 for w in wins):
        return False
    a_dtype = "fp8" if a8 else "fp4"
    h_dtype = "fp4" if (not a8 or h4) else "fp8"
    try:
        lay = BigMV2LdsLayout(
            model_dim=H,
            inter_dim=I,
            max_d_win=max(wins),
            a_dtype=a_dtype,
            h_dtype=h_dtype,
        )
        return lay.total_bytes <= MAX_LDS_OCC2
    except ValueError:
        return False


@functools.cache
def bigm_p8_plan(
    H: int, T: int, K1: int, tp: int, *, p_dtype: str = "fp8"
) -> tuple[int, tuple[int, ...]]:
    """Bound full-row and per-window route-buffer offsets."""
    windows = default_d_windows(H)
    step = tp * PAD
    bytes_per_col = K1 * (2 if p_dtype == "bf16" else 1)
    # A BF16 row is wider than the quantized activation rows.
    row_limit = ((1 << 31) - 1) // (2 * H) // step * step
    if T > 0 and row_limit == 0:
        raise ValueError("MegaMoeTP big-M: row offsets cannot address one padded batch")
    T = min(T, row_limit)
    if T * bytes_per_col * max(windows) < DROP_OFF:
        return T, windows

    align = 512 if H % 512 == 0 else 256
    smallest_widest_window = ceildiv(H // align, len(windows)) * align
    token_limit = (DROP_OFF - 1) // (bytes_per_col * smallest_widest_window)
    T = min(T, token_limit // step * step)
    if T == 0:
        raise ValueError(
            "MegaMoeTP big-M: route offsets cannot address one padded batch"
        )

    max_cols = (DROP_OFF - 1) // (T * bytes_per_col) // align * align
    widths = [min(w, max_cols) for w in windows]
    remaining = H - sum(widths)
    for i, width in enumerate(widths):
        added = min(remaining, max_cols - width)
        widths[i] += added
        remaining -= added
    return T, tuple(widths)


def _resolve_wire_fmts(
    comm_dtype: str, ar_gather: str, ygather: bool
) -> tuple[str, str]:
    """Resolve ``(rs_fmt, ar_fmt)`` wire codecs in ``VALID_WIRE_FMTS``."""
    if comm_dtype == "bf16":
        return "bf16", "bf16"
    if comm_dtype == "int4":
        ar_f = "bf16" if (ygather and ar_gather == "bf16") else "int4"
        return "int4", ar_f
    if comm_dtype == "fp8":
        ar_f = "fp8" if ygather and ar_gather in ("auto", "fp8") else "bf16"
        return "fp8", ar_f
    raise ValueError(
        f"MegaMoeTP: unsupported comm_dtype={comm_dtype!r}, choose from {VALID_WIRE_FMTS}"
    )


def bigm_region_sizes(
    H: int,
    T: int,
    K1: int,
    tp: int,
    *,
    rs_fmt: str = "fp8",
    ar_fmt: str = "fp8",
    ygather: bool = False,
    a8: bool = False,
    windows: tuple[int, ...] | None = None,
) -> dict[str, int]:
    """SdmaComm arena region byte sizes reserved by MegaMoeTPBigM.__init__."""
    wins = default_d_windows(H) if windows is None else windows
    rs_tot_rb = sum(wire_row_bytes(w, rs_fmt) for w in wins)
    ar_tot_rb = sum(wire_row_bytes(w, ar_fmt) for w in wins) if ygather else 0
    m = T // tp
    return {
        "xq": T * (H if a8 else H // 2),
        "xs": T * (H // 32),
        "ids": T * K1 * 4,
        "tw": T * K1 * 4,
        "agf": AG_FLAG_BYTES,
        "rs_send": T * rs_tot_rb,
        "rs_recv0": T * rs_tot_rb,
        "rs_recv1": T * rs_tot_rb,
        "ar_send": m * ar_tot_rb if ygather else 1,
        "ar_recv0": T * ar_tot_rb if ygather else 1,
        "ar_recv1": T * ar_tot_rb if ygather else 1,
        "q": T * H if not ygather else 1,
        "qs": T * 4 if not ygather else 1,
        "brows": T * H * 2 if not ygather else 1,
        "bflag": 2 * tp * 64,
    }


@functools.cache
def _compile_gather_rows_kernel(
    H: int,
    tp: int,
    nb: int,
    c_err: int,
    c_gr_ent: int,
    c_gr_go: int,
    c_gr_ext: int,
    c_gr_rdy: int,
    c_gr_epb: int,
    dev: int,
):
    """Graph-capturable collective bf16 row gather over hipIpc-mapped arena buffers."""
    del dev
    NT = 256
    HV = H // 8

    @flyc.kernel(
        name=f"bigm_gather_rows_h{H}_tp{tp}_nb{nb}_e{c_err}",
        known_block_size=[NT, 1, 1],
    )
    def kernel(
        pbases: fx.Int64,
        brows_off: fx.Int64,
        bflag_off: fx.Int64,
        src: fx.Int64,
        ctrl: fx.Int64,
        rank: fx.Int32,
        m: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        bid = fx.Int32(gpu.block_id("x"))

        def ca(idx):
            return ctrl + fx.Int64(idx * i32(4))

        bases_buf = ptr_buf_tensor(pbases, elem=fx.Int64, n=tp)
        peer_bases = [uni64(bases_buf[i32(p)]) for p in range(tp)]

        own_base = peer_bases[0]
        for p in range_constexpr(1, tp):
            own_base = (rank == i32(p)).select(peer_bases[p], own_base)

        @flyc.jit
        def barrier_peers(cnt_slot, rdy_slot, flag_off, release, store_ep):
            if tid == i32(0):
                ep = g_ld_sys(ca(i32(c_gr_epb) + bid)) + i32(1)
                if g_add_agent(ca(i32(cnt_slot)), i32(1)) == i32(nb - 1):
                    g_st_sys(ca(i32(cnt_slot)), i32(0))
                    if const_expr(release):
                        fence_release(fx.rocdl.SyncScope.OneAs)
                    for p in range_constexpr(tp):
                        if i32(p) != rank:
                            g_st_sys(
                                peer_bases[p] + flag_off + fx.Int64(rank * i32(64)),
                                ep,
                            )
                    t0 = now()
                    bad = i32(0)
                    for p in range_constexpr(tp):
                        if i32(p) != rank:
                            addr = own_base + flag_off + fx.Int64(i32(p * 64))
                            cur = g_ld_sys(addr)
                            while before(cur, ep) & alive(t0):
                                rocdl.s_sleep(2)
                                cur = g_ld_sys(addr)
                            bad = bad | before(cur, ep).select(i32(1), i32(0))
                    if bad != i32(0):
                        g_st_sys(ca(i32(c_err)), i32(1))
                    g_st_sys(ca(i32(rdy_slot)), ep)
                else:
                    cur = poll_sys_ge(ca(i32(rdy_slot)), ep)
                    if before(cur, ep):
                        g_st_sys(ca(i32(c_err)), i32(1))
                if const_expr(store_ep):
                    g_st_sys(ca(i32(c_gr_epb) + bid), ep)
            gpu.barrier()

        barrier_peers(c_gr_ent, c_gr_go, bflag_off, False, False)

        total_vecs = m * i32(HV)
        src_buf = ptr_buf_tensor(
            src,
            elem=fx.Int32,
            unit_elems=4,
            num_records_bytes=fx.Int64(total_vecs) * fx.Int64(16),
        )
        dst_bytes = fx.Int64(m) * fx.Int64(tp) * fx.Int64(HV) * fx.Int64(16)
        dst_bufs = [
            ptr_buf_tensor(
                peer_bases[p] + brows_off,
                elem=fx.Int32,
                unit_elems=4,
                num_records_bytes=dst_bytes,
            )
            for p in range(tp)
        ]
        dst_base = rank * total_vecs
        for q_ in range(bid * i32(NT) + tid, total_vecs, i32(nb * NT)):
            q = i32(q_)
            v = buf_copy_load(src_buf, q, elem=fx.Int32, unit_elems=4)
            for p in range_constexpr(tp):
                buf_copy_store(
                    dst_bufs[p],
                    dst_base + q,
                    v,
                    elem=fx.Int32,
                    unit_elems=4,
                    cache_modifier=AUX_SYS,
                )
        wait_vm(0)
        gpu.barrier()

        barrier_peers(
            c_gr_ext,
            c_gr_rdy,
            bflag_off + fx.Int64(i32(tp * 64)),
            True,
            True,
        )
        fence_acquire(fx.rocdl.SyncScope.OneAs)

    @flyc.jit
    def launch(
        pbases: fx.Int64,
        brows_off: fx.Int64,
        bflag_off: fx.Int64,
        src: fx.Int64,
        ctrl: fx.Int64,
        rank: fx.Int32,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(pbases, brows_off, bflag_off, src, ctrl, rank, m).launch(
            grid=(nb, 1, 1), block=(NT, 1, 1), stream=stream
        )

    return launch


class MegaMoeTPBigM:
    """Host side of the occupancy-2 BM64 asymmetric D-band big-M dispatch."""

    FUSED_REGIONS = (
        "rs_send",
        "rs_recv0",
        "rs_recv1",
        "ar_send",
        "ar_recv0",
        "ar_recv1",
        "q",
        "qs",
    )

    def __init__(
        self,
        *,
        hidden,
        inter,
        experts,
        topk,
        max_tokens,
        eps,
        gemma,
        swiglu_limit,
        w1,
        w1_scale,
        w2,
        w2_scale,
        group=None,
        device=None,
        opts=None,
        act="swiglu",
        ygather=False,
        situ=(1.0, 1.0),
        shared=None,
        a8=False,
        h4=False,
        comm_dtype="fp8",
        ar_gather="auto",
        p_dtype="fp8",
    ):
        self.sh8 = shared is not None
        self.a8 = bool(a8)
        self.h4 = bool(a8 and h4)
        self.a_dtype = "fp8" if self.a8 else "fp4"
        self.h_dtype = "fp4" if (not self.a8 or self.h4) else "fp8"
        if p_dtype not in ("fp8", "bf16"):
            raise ValueError(f"MegaMoeTP big-M: invalid p_dtype={p_dtype!r}")
        self.p_dtype = p_dtype
        self.comm_dtype = str(comm_dtype)
        self.ar_gather = str(ar_gather)
        self.ygather = bool(ygather)
        self.rs_fmt, self.ar_fmt = _resolve_wire_fmts(
            self.comm_dtype, self.ar_gather, self.ygather
        )
        if self.rs_fmt not in VALID_WIRE_FMTS or self.ar_fmt not in VALID_WIRE_FMTS:
            raise ValueError(
                f"MegaMoeTP big-M: invalid wire formats rs={self.rs_fmt!r}, ar={self.ar_fmt!r}"
            )
        # Keep yg8 attribute for API/test parity (quantized AR 2nd hop)
        self.yg8 = self.ygather and self.ar_fmt != "bf16"
        self.H, self.I, self.E, self.K = (
            int(hidden),
            int(inter),
            int(experts),
            int(topk),
        )
        self.K1, self.NE = self.K + 1, self.E + 1
        self.tp = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.act = str(act)
        self.situ = (float(situ[0]), float(situ[1]))
        self.cfg = (float(eps), bool(gemma), float(swiglu_limit))
        self.opts = tuple(sorted(dict(opts or {}).items()))
        self._plans: dict[int, tuple] = {}
        if not bigm_fits(
            self.H, self.I, a8=self.a8, h4=self.h4, comm_dtype=self.rs_fmt
        ):
            raise ValueError(
                f"MegaMoeTP big-M: shape H={self.H}, I={self.I}, a8={self.a8}, "
                f"h4={self.h4}, comm_dtype={self.comm_dtype!r} does not fit"
            )

        H, I, K1, tp = self.H, self.I, self.K1, self.tp
        T, self.windows = bigm_p8_plan(H, int(max_tokens), K1, tp, p_dtype=p_dtype)
        self.Tmax = T
        self.w = (
            w1.view(torch.uint8),
            w1_scale.view(torch.uint8),
            w2.view(torch.uint8),
            w2_scale.view(torch.uint8),
        )
        self.wsh = tuple(t.view(torch.uint8) for t in shared) if self.sh8 else None

        sizes = bigm_region_sizes(
            H,
            T,
            K1,
            tp,
            rs_fmt=self.rs_fmt,
            ar_fmt=self.ar_fmt,
            ygather=self.ygather,
            a8=self.a8,
            windows=self.windows,
        )
        sd = self.sd = SdmaComm(group=group, num_queues=BIGM_V2_NQ, device=device)
        for r_, nbytes in sizes.items():
            sd.reserve(r_, nbytes)
        sd.commit()
        dev = self.device = sd.storage.device

        self.cu = int(torch.cuda.get_device_properties(dev).multi_processor_count)
        if self.cu > NCTA_MAX:
            raise ValueError(f"MegaMoeTP big-M: at most {NCTA_MAX} CUs, got {self.cu}")
        self.grid = 2 * self.cu  # 2 CTAs x 4 waves/CU = 512 on 256 CUs
        self._gr_nb = min(self.cu, 64)

        self.offs = torch.tensor(
            [sd.offset(r_) for r_ in self.FUSED_REGIONS], dtype=torch.int64, device=dev
        )
        self._off_xq = sd.offset("xq")
        self._off_xs = sd.offset("xs")
        self._off_ids = sd.offset("ids")
        self._off_tw = sd.offset("tw")
        self._off_agf = sd.offset("agf")
        self._brows_off = sd.offset("brows")
        self._bflag_off = sd.offset("bflag")

        m = T // tp
        bf = torch.bfloat16
        self._brows_out = (
            sd.storage[self._brows_off : self._brows_off + T * H * 2]
            .view(bf)
            .view(T, H)
            if not self.ygather
            else None
        )

        # Output / partial buffers (pre-allocate _ar_out so AR graph capture with out=x never cold-allocs!)
        self.normed = torch.empty((m, H), dtype=bf, device=dev)
        self.resout = torch.empty((m, H), dtype=bf, device=dev)
        self.ybuf = torch.empty((m, H), dtype=bf, device=dev)
        self.ss_part = torch.empty(
            (m * len(self.windows),), dtype=torch.float32, device=dev
        )
        self._ar_out = (
            torch.empty((T, H), dtype=bf, device=dev) if self.ygather else None
        )
        self._ar_pad = (
            torch.empty((T, H), dtype=bf, device=dev) if self.ygather else None
        )

        # The sorter rebuilds the active histogram and totals on every launch.
        self.n_tiles_max = max_sorted_tiles(T, self.NE, K1)
        self.ctrl_max_tiles = bigm_ctrl_max_tiles(self.n_tiles_max)
        work_groups = bigm_sort_workspace_groups(T * K1)
        self.sort_scratch = torch.empty(
            (work_groups, self.NE), dtype=torch.int32, device=dev
        )
        self.sort_totals = torch.empty(
            self.NE,
            dtype=torch.int32,
            device=dev,
        )
        self.sorted_ids = torch.empty(
            self.n_tiles_max * SORT_BLOCK_M, dtype=torch.int32, device=dev
        )
        self.sorted_weights = torch.empty(
            self.n_tiles_max * SORT_BLOCK_M, dtype=torch.float32, device=dev
        )
        self.sorted_expert_ids = torch.empty(
            self.n_tiles_max, dtype=torch.int32, device=dev
        )
        self.num_valid_ids = torch.zeros(2, dtype=torch.int32, device=dev)

        # Intermediate H and windowed GEMM2 route payloads and scales.
        self.h_q = torch.empty(
            self.n_tiles_max * hq_tile_bytes(I, self.h_dtype),
            dtype=torch.uint8,
            device=dev,
        )
        self.h_ss = torch.empty(
            self.n_tiles_max * hss_tile_bytes(I),
            dtype=torch.uint8,
            device=dev,
        )
        p_elem_bytes = 2 if p_dtype == "bf16" else 1
        self.p8_wins = tuple(
            torch.empty(T * K1 * d_w * p_elem_bytes, dtype=torch.uint8, device=dev)
            for d_w in self.windows
        )
        self.s8_wins = (
            tuple(
                torch.empty(T * K1 * s8_row_stride(d_w), dtype=torch.uint8, device=dev)
                for d_w in self.windows
            )
            if p_dtype == "fp8"
            else ()
        )
        self.p8_ptrs = torch.tensor(
            [t.data_ptr() for t in self.p8_wins], dtype=torch.int64, device=dev
        )
        self.s8_ptrs = torch.tensor(
            [t.data_ptr() for t in self.s8_wins] or [0] * len(self.windows),
            dtype=torch.int64,
            device=dev,
        )

        # 2-page device-cleared control buffer + persistent tail
        self.ctrl_layout = BigMV2FusedCtrlLayout(
            num_windows=len(self.windows),
            max_tiles=self.ctrl_max_tiles,
            grid=self.grid,
        )
        self.ctrl = torch.zeros(
            self.ctrl_layout.total_words, dtype=torch.int32, device=dev
        )

        # Padding buffers for non-PAD-aligned local row counts
        self._pads = (
            torch.zeros((m, H), dtype=bf, device=dev),
            torch.zeros((m, K1), dtype=torch.float32, device=dev),
            torch.full((m, K1), -1, dtype=torch.int32, device=dev),
            torch.zeros((m, H), dtype=bf, device=dev),
            torch.empty((T, H), dtype=torch.uint8, device=dev),
            torch.empty((T,), dtype=torch.float32, device=dev),
        )
        self._ready: set = set()
        # Kept for callers that inspect chunks_t (empty dict; BigM v2 uses single-batch D-windows)
        self.chunks_t: dict[int, torch.Tensor] = {}

    def _dev_idx(self) -> int:
        if self.device.index is not None:
            return int(self.device.index)
        if self.sd.storage.device.index is not None:
            return int(self.sd.storage.device.index)
        return int(torch.cuda.current_device())

    def gather_rows(self, rows, local=False):
        """Collective: every rank's rows [m, H] bf16 -> [tp * m, H] (rank r's at r * m)."""
        if self._brows_out is None:
            raise ValueError(
                "MegaMoeTP big-M: gather_rows is only supported in ag_rs mode"
            )
        if rows.dim() != 2:
            raise ValueError(
                f"MegaMoeTP big-M: gather_rows needs 2D [m, {self.H}] rows; got "
                f"{tuple(rows.shape)}"
            )
        m, H = rows.shape
        T = m * self.tp
        if (
            T > self.Tmax
            or rows.dtype != torch.bfloat16
            or H != self.H
            or rows.device != self.sd.storage.device
        ):
            raise ValueError(
                f"MegaMoeTP big-M: gather_rows needs bf16 [m, {self.H}] rows on "
                f"{self.sd.storage.device}, m * tp <= {self.Tmax}; got {rows.dtype} "
                f"{tuple(rows.shape)} on {rows.device}"
            )
        if m == 0:
            return self._brows_out[:0]
        with torch.cuda.device(self.device):
            src = rows.contiguous()
            arena = self.sd.storage
            src_lo = src.data_ptr()
            src_hi = src_lo + src.numel() * src.element_size()
            arena_lo = arena.data_ptr()
            arena_hi = arena_lo + arena.nbytes
            if (
                src.untyped_storage().data_ptr() == arena.untyped_storage().data_ptr()
                or (src_lo < arena_hi and arena_lo < src_hi)
                or (not local and src_lo % 16 != 0)
            ):
                src = src.clone()
            if local:
                lo, hi = self.rank * m, (self.rank + 1) * m
                _kcopy(self._brows_out[lo:hi], src)
                return self._brows_out[:T]
            cl = self.ctrl_layout
            launch = _compile_gather_rows_kernel(
                self.H,
                self.tp,
                self._gr_nb,
                cl.c_err,
                cl.c_gr_ent,
                cl.c_gr_go,
                cl.c_gr_ext,
                cl.c_gr_rdy,
                cl.c_gr_epb,
                self._dev_idx(),
            )
            args = (
                self.sd.bases.data_ptr(),
                self._brows_off,
                self._bflag_off,
                src.data_ptr(),
                self.ctrl.data_ptr(),
                self.rank,
                m,
                torch.cuda.current_stream(self.device),
            )
            self._run(
                launch,
                args,
                "MegaMoeTP big-M: gather_rows not prepared before CUDA graph "
                "capture; call prepare(local_tokens, tail_bf16=True) (or run it "
                "eagerly) first",
            )
        return self._brows_out[:T]

    def poll_errors(self) -> int:
        """Nonzero if a wait on a peer inside the kernel gave up since the last clear."""
        return int(self.ctrl[self.ctrl_layout.c_err].item())

    def clear_errors(self) -> None:
        self.ctrl[self.ctrl_layout.c_err].zero_()

    def error_flag(self):
        """Sticky watchdog word as a 1-element device tensor (no host sync)."""
        c_err = self.ctrl_layout.c_err
        return self.ctrl[c_err : c_err + 1]

    def reset(self) -> None:
        """Collective: re-base per-(peer, queue) SDMA signal bases and clear control state."""
        with torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.sd.group)
            time.sleep(0.2)
            got = torch.zeros(
                self.tp * BIGM_V2_NQ, dtype=torch.int32, device=self.device
            )
            _run_compiled(
                compile_signal_read(self.tp, BIGM_V2_NQ),
                self.sd.dev_comm.ptr,
                got.data_ptr(),
                torch.cuda.current_stream(self.device),
                specialization_key=self._dev_idx(),
            )
            self.sd.consumed[0].copy_(got)
            self.sd.consumed[1].copy_(got)
            self.ctrl.zero_()
            self.sd.view("agf", (AG_FLAG_BYTES // 4,), torch.int32).zero_()
            self.sd.view("bflag", (self.tp * 32,), torch.int32).zero_()
            torch.cuda.synchronize(self.device)
        dist.barrier(group=self.sd.group)

    def close(self) -> None:
        """Collective: free the SDMA queues and the arena (unusable afterwards)."""
        self.sd.close()

    def _plan(self, T: int):
        """Return ``(windows, opts_tuple)`` for global batch ``T``."""
        p = self._plans.get(T)
        if p is None:
            o = dict(self.opts)
            # Default producer slot split: 44/64 for k<=8 (more comm slots), 48/64 for k>=12
            default_ps = 48 if self.K1 >= 12 else DEFAULT_PRODUCER_SLOTS
            key = {
                **device_key(self.device),
                "model_dim": self.H,
                "inter_dim": self.I,
                "experts": self.NE,
                "topk": self.K1,
                "tp": self.tp,
            }
            path = AITER_CONFIGS.AITER_CONFIG_MEGA_MOE_TP_BIGM_FILE
            mode = "ar" if self.ygather else "ag_rs"
            tu = None
            for cand_mode in (
                f"{mode}_{self.rs_fmt}" if self.rs_fmt != "fp8" else None,
                f"{mode}_a8" if self.a8 else None,
                mode,
                "",
            ):
                if cand_mode is None:
                    continue
                tu = nearest(
                    tuned_rows(path, {**key, "mode": cand_mode}, "tokens"),
                    T,
                    clamp=True,
                )
                if tu is not None:
                    break
            env_ps = os.environ.get("AITER_BIGM_PSLOTS")
            if env_ps and "AITER_BIGM_PSLOTS" not in o:
                o["AITER_BIGM_PSLOTS"] = str(int(env_ps))
            if tu is not None:
                for kv in tu.get("opts", "").split(";"):
                    if kv and "=" in kv:
                        k_, v_ = kv.split("=", 1)
                        if k_ == "AITER_BIGM_PSLOTS" and k_ not in o:
                            o[k_] = v_
            if "AITER_BIGM_PSLOTS" not in o:
                o["AITER_BIGM_PSLOTS"] = str(default_ps)
            p = self._plans[T] = (self.windows, tuple(sorted(o.items())))
        return p

    def _producer_slots(self, T: int) -> int:
        opts = dict(self._plan(T)[1])
        return int(opts.get("AITER_BIGM_PSLOTS", DEFAULT_PRODUCER_SLOTS))

    def set_weights(self, w1, w1_scale, w2, w2_scale, shared=None):
        """Switch to another layer's weights of the same shape."""
        if (shared is not None) != self.sh8:
            raise ValueError(
                "MegaMoeTP big-M: the shared expert's MXFP8 weights, iff built so"
            )
        self.w = (
            w1.view(torch.uint8),
            w1_scale.view(torch.uint8),
            w2.view(torch.uint8),
            w2_scale.view(torch.uint8),
        )
        self.wsh = tuple(t.view(torch.uint8) for t in shared) if self.sh8 else None

    def prepare_chunks(self, local_tokens):
        """Pre-populate batch plans outside CUDA graph capture."""
        for mp in sorted({-(-int(m) // PAD) * PAD for m in local_tokens}):
            if 0 < mp * self.tp <= self.Tmax:
                self._plan(mp * self.tp)

    def _run(self, launch, args, msg=None):
        if launch not in self._ready or getattr(launch, "_cf", None) is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    msg
                    or "MegaMoeTP big-M: kernel not prepared before CUDA graph "
                    "capture; call prepare(local_tokens) (or run it eagerly) first"
                )
            _bigm_cached(launch, args)
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.sd.group)
            self._ready.add(launch)
        _run_compiled(launch, *args)

    def _ag_sdma_launch(self, tailq: int):
        del tailq
        return compile_bigm_v2_ag_ids_sdma(
            model_dim=self.H,
            topk=self.K1,
            tp=self.tp,
            a_dtype=self.a_dtype,
            q_xq=Q_XQ,
            q_xs=Q_XS,
            dev=self._dev_idx(),
        )

    def _io_launch(
        self, m: int, tailq: int, xl: bool = False, *, trace_enabled: bool = False
    ):
        T = m * self.tp
        eps, gemma, lim = self.cfg
        launch, _, _ = compile_bigm_v2_kernel(
            model_dim=self.H,
            inter_dim=self.I,
            num_experts=self.NE,
            topk=self.K1,
            tp=self.tp,
            windows=self.windows,
            a_dtype=self.a_dtype,
            h_dtype=self.h_dtype,
            p_dtype=self.p_dtype,
            rs_fmt=self.rs_fmt,
            ar_fmt=self.ar_fmt,
            act=self.act,
            swiglu_limit=lim,
            situ_beta=self.situ[0],
            situ_linear_beta=self.situ[1],
            tailq=tailq,
            eps=eps,
            gemma=gemma,
            sh8=self.sh8,
            input_ag=not xl,
            producer_slots=self._producer_slots(T),
            max_tiles=self.ctrl_max_tiles,
            grid=self.grid,
            dev=self._dev_idx(),
            trace_enabled=trace_enabled,
        )
        return launch

    def _sort_launch(self, T: int):
        return bigm_sort_launch(T, self.NE, self.K1, self._dev_idx())

    def io_rows_per_kernel(self, lo: int, hi: int) -> list[int]:
        """One local row count per distinct fused and sorter launcher pair."""
        reps = {}
        for m in range(-(-max(lo, 1) // PAD) * PAD, -(-hi // PAD) * PAD + 1, PAD):
            sort_launch, _ = self._sort_launch(m * self.tp)
            reps.setdefault((self._io_launch(m, 0), sort_launch), m)
        return sorted(reps.values())

    def precompile(self, rows, tailq: int, xl: bool = False) -> None:
        """Collective: precompile front-end and fused kernels into the disk cache."""
        if not fenv.runtime.enable_cache:
            return
        trace_enabled = bool(int(os.environ.get("AITER_BIGM_V2_TRACE_PTR", "0")))
        with torch.cuda.device(self.device):
            strm = torch.cuda.current_stream(self.device)
            if not xl:
                ag_l = self._ag_sdma_launch(tailq)
                if ag_l not in self._ready:
                    n = len(inspect.signature(ag_l.func).parameters)
                    _bigm_cached(ag_l, (0,) * (n - 1) + (strm,))
            mine = [m for i, m in enumerate(rows) if i % self.tp == self.rank]
            for m in mine:
                launch = self._io_launch(m, tailq, xl=xl, trace_enabled=trace_enabled)
                if launch in self._ready:
                    continue
                n = len(inspect.signature(launch.func).parameters)
                _bigm_cached(launch, (0,) * (n - 1) + (strm,))
        dist.barrier(group=self.sd.group)

    @staticmethod
    def tailq(tail, local, gather=False) -> int:
        return 3 if gather else 0 if not tail else 2 if local else 1

    def moe(
        self,
        x,
        topk_weights,
        topk_ids,
        out=None,
        tail=None,
        local=False,
        gather=False,
        full=None,
    ):
        """Run big-M MoE forward (ag_rs or ar) with optional fused tail."""
        if gather and not (self.ygather and tail is None):
            raise ValueError("MegaMoeTP big-M: gather needs ygather and no tail")
        m = x.shape[0]
        if (
            x.dtype != torch.bfloat16
            or tuple(x.shape) != (m, self.H)
            or not x.is_contiguous()
            or tuple(topk_ids.shape) != (m, self.K1)
            or tuple(topk_weights.shape) != (m, self.K1)
            or topk_ids.dtype != torch.int32
            or topk_weights.dtype != torch.float32
            or not (topk_ids.is_contiguous() and topk_weights.is_contiguous())
        ):
            raise ValueError(
                f"MegaMoeTP big-M: need contiguous bf16 x [m, {self.H}], int32 topk_ids / "
                f"f32 topk_weights [m, {self.K1}]; got {x.dtype} {tuple(x.shape)}, "
                f"{topk_ids.dtype} {tuple(topk_ids.shape)}, {topk_weights.dtype} "
                f"{tuple(topk_weights.shape)}"
            )
        mp = -(-m // PAD) * PAD
        if mp * self.tp > self.Tmax:
            raise ValueError(
                f"MegaMoeTP big-M: {m} local tokens (padded {mp}) exceed "
                f"{self.Tmax // self.tp}"
            )
        tail_y = out
        if tail is not None:
            res_in, res_out, norm_w = tail
            if out is not None and _storage_overlaps(out, res_out):
                raise ValueError(
                    "MegaMoeTP big-M: out and tail res_out must be disjoint"
                )
            if _storage_overlaps(res_out, norm_w) or (
                out is not None and _storage_overlaps(out, norm_w)
            ):
                raise ValueError(
                    "MegaMoeTP big-M: outputs must be disjoint from norm_w"
                )
            if mp != m or out is None:
                for scratch in (self.normed[:mp], self.resout[:mp]):
                    if all(
                        not _storage_overlaps(scratch, t)
                        for t in (out, res_out, norm_w)
                        if t is not None
                    ):
                        tail_y = scratch
                        break
                else:
                    raise ValueError("MegaMoeTP big-M: overlapping tail buffers")
        if mp == m:
            if gather:
                # The fused epilogue still reads replicated route masks as it writes out.
                overlaps_input = out is not None and (
                    _storage_overlaps(out, x)
                    or (
                        full is not None
                        and (
                            _storage_overlaps(out, full[0])
                            or _storage_overlaps(out, full[2])
                        )
                    )
                )
                if out is not None and not overlaps_input:
                    return self._moe(
                        x, topk_weights, topk_ids, out, None, local, gather, full
                    )
                # Uses pre-allocated self._ar_out[:T] (graph-capture safe even when out aliases x!)
                ya = self._moe(
                    x, topk_weights, topk_ids, None, None, local, gather, full
                )
                if out is not None:
                    _kcopy(out, ya)
                    return out
                return ya
            if tail is not None:
                # Each exact in-place update loads its own element first.
                # Shifted views can cross lanes or CTAs.
                if _storage_overlaps(tail_y, res_in) or (
                    res_out.data_ptr() != res_in.data_ptr()
                    and _storage_overlaps(res_out, res_in)
                ):
                    rp = self._pads[3][:m]
                    _kcopy(rp, res_in)
                    tail = (rp, res_out, norm_w)
                return self._moe(x, topk_weights, topk_ids, tail_y, tail, local)
            if out is not None and _storage_overlaps(out, x):
                ya = self._moe(x, topk_weights, topk_ids, None, None, local)
                _kcopy(out, ya)
                return out
            return self._moe(x, topk_weights, topk_ids, out, tail, local)

        # Pad local rows m -> mp (multiple of 64) using pre-allocated _pads buffers
        xp, twp, idp, rp, qc, qsc = self._pads
        xp[m:mp].zero_()
        twp[m:mp].zero_()
        idp[m:mp].fill_(-1)
        if tail is not None:
            rp[m:mp].zero_()
        xp, twp, idp, rp = xp[:mp], twp[:mp], idp[:mp], rp[:mp]
        qc, qsc = qc[: self.tp * m], qsc[: self.tp * m]
        xp[:m].copy_(x)
        twp[:m].copy_(topk_weights)
        idp[:m].copy_(topk_ids)
        if tail is not None:
            res_in, res_out, norm_w = tail
            rp[:m].copy_(res_in)
            y, q, qs = self._moe(xp, twp, idp, tail_y, (rp, rp, norm_w), local)
            res_out.copy_(rp[:m])
            src = [self.rank] if local else range(self.tp)
            for r in src:
                qc[r * m : (r + 1) * m].copy_(q[r * mp : r * mp + m])
                qsc[r * m : (r + 1) * m].copy_(qs[r * mp : r * mp + m])
            q, qs = qc, qsc
        elif gather:
            ya = self._moe(
                xp, twp, idp, self._ar_pad[: self.tp * mp], None, local, gather
            )
            if out is None:
                out = self._ar_out[: self.tp * m]
            for r in range(self.tp):
                _kcopy(out[r * m : (r + 1) * m], ya[r * mp : r * mp + m])
            return out
        else:
            y = self._moe(xp, twp, idp, None, None, local)
        y = y[:m]
        if out is not None:
            y = out.copy_(y)
        return y if tail is None else (y, q, qs)

    def _moe(
        self, x, topk_weights, topk_ids, out, tail, local, gather=False, full=None
    ):
        """Run front-end (ag_quant + sort) and persistent occ=2 fused kernel for PAD-aligned m."""
        m = x.shape[0]
        T = m * self.tp
        w1, w1s, w2, w2s = self.w
        if gather:
            y = self._ar_out[:T] if out is None else out
        else:
            y = self.normed[:m] if out is None else out
        if tail is not None:
            res_in, res_out, norm_w = tail
        else:
            res_in, res_out, norm_w = x, self.resout, x
        tq = self.tailq(tail is not None, local, gather)
        xl = full is not None and tq == 3

        with torch.cuda.device(self.device):
            strm = torch.cuda.current_stream(self.device)
            # Sample the debug address at dispatch. A captured graph retains
            # that address, so its trace buffer must stay alive through replay.
            trace_ptr = int(os.environ.get("AITER_BIGM_V2_TRACE_PTR", "0"))
            fused_launch = self._io_launch(m, tq, xl, trace_enabled=bool(trace_ptr))

            xq_dt = torch.float8_e4m3fn if self.a8 else torch.uint8
            xq_cols = self.H if self.a8 else (self.H // 2)
            xq_all = self.sd.view("xq", (T, xq_cols), xq_dt)
            xs_all = self.sd.view("xs", (T, self.H // 32), torch.uint8)

            if xl:
                x_src, tw_src, ids_src = full
                if x_src.data_ptr() % 16:
                    aligned = self._ar_pad[:T]
                    _kcopy(aligned, x_src)
                    x_src = aligned
                per_1x32_mx_quant(
                    x_src,
                    self.a_dtype,
                    stream=strm.cuda_stream,
                    out=(xq_all, xs_all),
                )
                ids_t = ids_src
                tw_t = tw_src
            else:
                x_src, tw_src, ids_src = x, topk_weights, topk_ids
                if x_src.data_ptr() % 16:
                    aligned = self._pads[0][:m]
                    _kcopy(aligned, x_src)
                    x_src = aligned
                lo, hi = self.rank * m, (self.rank + 1) * m
                # 1a. Fast local 1x32 MX quantization into own arena slice
                per_1x32_mx_quant(
                    x_src,
                    self.a_dtype,
                    stream=strm.cuda_stream,
                    out=(xq_all[lo:hi], xs_all[lo:hi]),
                )
                # 1b. Launch MORI SDMA puts for x_q/x_scale (overlaps sort!) + P2P scatter ids/tw
                cl = self.ctrl_layout
                ag_launch = self._ag_sdma_launch(tq)
                self._run(
                    ag_launch,
                    (
                        self.sd.bases.data_ptr(),
                        self.sd.base,
                        self.sd.dev_comm.ptr,
                        self._off_xq,
                        self._off_xs,
                        self._off_ids,
                        self._off_tw,
                        self._off_agf,
                        ids_src.data_ptr(),
                        tw_src.data_ptr(),
                        self.ctrl.data_ptr() + cl.c_ag_ctrl * 4,
                        self.ctrl.data_ptr() + cl.c_err * 4,
                        self.rank,
                        m,
                        strm,
                    ),
                )
                ids_t = self.sd.view("ids", (T, self.K1), torch.int32)
                tw_t = self.sd.view("tw", (T, self.K1), torch.float32)

            sort_launch, groups = self._sort_launch(T)
            self._run(
                sort_launch,
                (
                    ids_t.data_ptr(),
                    tw_t.data_ptr(),
                    self.sort_scratch.data_ptr(),
                    self.sort_totals.data_ptr(),
                    self.sorted_ids.data_ptr(),
                    self.sorted_weights.data_ptr(),
                    self.sorted_expert_ids.data_ptr(),
                    self.num_valid_ids.data_ptr(),
                    T,
                    groups,
                    strm,
                ),
            )

            # 3. Persistent 512x256 occ=2 asymmetric D-band compute + MORI SDMA comm
            self._run(
                fused_launch,
                (
                    self.sd.base + self._off_xq,
                    self.sd.base + self._off_xs,
                    w1.data_ptr(),
                    w1s.data_ptr(),
                    w2.data_ptr(),
                    w2s.data_ptr(),
                    *((t.data_ptr() for t in self.wsh) if self.sh8 else (0, 0, 0, 0)),
                    ids_t.data_ptr(),
                    self.sorted_ids.data_ptr(),
                    self.sorted_weights.data_ptr(),
                    self.sorted_expert_ids.data_ptr(),
                    self.num_valid_ids.data_ptr(),
                    self.h_q.data_ptr(),
                    self.h_ss.data_ptr(),
                    self.p8_ptrs.data_ptr(),
                    self.s8_ptrs.data_ptr(),
                    self.ybuf.data_ptr(),
                    y.data_ptr(),
                    res_in.data_ptr(),
                    res_out.data_ptr(),
                    norm_w.data_ptr(),
                    self.ss_part.data_ptr(),
                    self.sd.base,
                    self.sd.bases.data_ptr(),
                    self.sd.dev_comm.ptr,
                    self.sd.consumed.data_ptr(),
                    self.offs.data_ptr(),
                    self.ctrl.data_ptr(),
                    self.rank,
                    m,
                    trace_ptr,
                    strm,
                ),
            )

        if gather:
            return y
        if tail is None:
            return y
        q = self.sd.view("q", (T, self.H), torch.uint8)
        qs = self.sd.view("qs", (T,), torch.float32)
        return y, q, qs
