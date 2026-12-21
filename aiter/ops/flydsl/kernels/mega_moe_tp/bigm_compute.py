# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host side of the big-M path of MegaMoeTP.forward (the kernel: compile_bigm_kernel in
mega_moe_tp_kernel.py): MegaMoeTPBigM (the SDMA queues and hipIpc arena, buffers, per-batch
plans, launches), the bf16 row gather of the fused tail.
"""

import functools
import inspect
import os
import time

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
import torch.distributed as dist
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.utils import env as fenv

from aiter.jit.core import AITER_CONFIGS

from ....communication import SdmaComm, compile_signal_read
from ..communication_ops_utils import fence_acquire, fence_release
from ..tensor_shim import (
    _preload_compiled,
    _run_compiled,
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)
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
from .gemm import bigm_lds
from .mega_moe_tp import LDS_LIMIT
from .mega_moe_tp_config import (
    BIGM_CTRL_INTS,
    BIGM_CTRL_TOTAL,
    C_BIGM_GR_ENT,
    C_BIGM_GR_EPB,
    C_BIGM_GR_EXT,
    C_BIGM_GR_GO,
    C_BIGM_GR_RDY,
    C_ERR,
    CMAX,
    NCTA_MAX,
    NQ,
    PAD,
    UNIT_ROWS,
    UQ,
    i8_row_bytes,
    unit_cap,
)
from .mega_moe_tp_kernel import compile_bigm_kernel

__all__ = ["MegaMoeTPBigM", "bigm_fits", "bigm_nab", "bigm_region_sizes", "bigm_uslots"]

const_expr = fx.const_expr


def _bigm_cached(launch, args):
    """Collective-free: compile launch(*args) without dispatching a kernel. FlyDSL's disk cache
    (keyed on the traced IR and the linked SDMA bitcode) makes this a load in a warm process.
    """
    return _preload_compiled(launch, *args)


def _kcopy(dst, src):
    """dst <- src by a shader kernel (dst: a peer's memory). Not copy_: a contiguous copy_ is a
    hipMemcpyAsync, which ROCm runs on the SDMA engine of that xGMI link -- the engines the
    big-M kernel's MORI queues use; ROCr's own queue there slows every later big-M put.
    """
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


@functools.cache
def _compile_gather_rows_kernel(H: int, tp: int, nb: int, dev: int):
    """Graph-capturable collective bf16 row gather over hipIpc-mapped arena buffers."""
    NT = 256
    HV = H // 8

    @flyc.kernel(
        name=f"bigm_gather_rows_h{H}_tp{tp}_nb{nb}", known_block_size=[NT, 1, 1]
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
                ep = g_ld_sys(ca(i32(C_BIGM_GR_EPB) + bid)) + i32(1)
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
                                # FlyDSL has no typed sleep API; emits s_sleep in ISA.
                                rocdl.s_sleep(2)
                                cur = g_ld_sys(addr)
                            bad = bad | before(cur, ep).select(i32(1), i32(0))
                    if bad != i32(0):
                        g_st_sys(ca(i32(C_ERR)), i32(1))
                    g_st_sys(ca(i32(rdy_slot)), ep)
                else:
                    cur = poll_sys_ge(ca(i32(rdy_slot)), ep)
                    if before(cur, ep):
                        g_st_sys(ca(i32(C_ERR)), i32(1))
                if const_expr(store_ep):
                    g_st_sys(ca(i32(C_BIGM_GR_EPB) + bid), ep)
            gpu.barrier()

        # Entry barrier: ensure every peer entered epoch ep before overwriting brows.
        barrier_peers(C_BIGM_GR_ENT, C_BIGM_GR_GO, bflag_off, False, False)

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

        # Exit barrier: ensure this rank's stores are visible and all peers' rows landed.
        barrier_peers(
            C_BIGM_GR_EXT,
            C_BIGM_GR_RDY,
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


def bigm_nab(
    H: int, I: int, a8: bool = False, h4: bool = False
) -> tuple[int, int] | None:
    """Unit row count and A ring depth (dividing the GEMM1 chunk count) whose LDS
    (+ the kernel's persistent scratch, < 2 KiB; the plan scratch may reuse the unit's)
    fits a CU: 4, else the deepest (below 4 nothing is in flight at the chunk wait);
    None if no (RG, NAB) fits LDS_LIMIT.
    """
    kch = H // (128 if a8 else 256)
    for rg in (UNIT_ROWS, UNIT_ROWS // 2):
        for n in (4, 7, 6, 5, 3, 2):
            if (
                kch % n == 0
                and bigm_lds(rg, n, I, a8=a8, h4=h4)["BYTES"] + 2048 <= LDS_LIMIT
            ):
                return rg, n
    return None


def bigm_fits(H: int, I: int, a8: bool = False, h4: bool = False) -> bool:
    """Whether (H, I) fits BigM's LDS budget."""
    return bigm_nab(H, I, a8=a8, h4=h4) is not None


def bigm_region_sizes(
    H: int, T: int, K1: int, tp: int, *, rb: int, ygather: bool, a8: bool
) -> dict[str, int]:
    """SdmaComm arena region byte sizes reserved by MegaMoeTPBigM.__init__."""
    return {
        "xq": T * (H if a8 else H // 2),
        "xs": T * H // 32,
        "ids": T * K1 * 4,
        "tw": T * K1 * 4,
        "eq": T * rb,
        "erecv": T * rb,
        "q": T * H * (2 if ygather else 1),
        "qs": T * 4,
        "brows": T * H * 2,
        "bflag": 2 * tp * 64,
    }


def bigm_uslots(tp: int, m: int, K1: int, NE: int, rg: int) -> int:
    """Initial unit-slot table capacity allocated by MegaMoeTPBigM.__init__."""
    return 2 * (-(-tp * m * K1 // rg) // 8) + CMAX * (-(-NE // 8) + UQ + 2)


class MegaMoeTPBigM:
    """Host side of the big-M dispatch: the SDMA queues and arena (same regions on every
    rank), scratch buffers and the launch.
    moe(x [m, H], topk_weights / topk_ids [m, K1], out, tail) (MegaMoeTP.forward, ag_rs)
    -> y [m, H], with tail = (res_in, res_out, norm_w) (y, q [T, H] fp8, scales [T]).
    Per batch the chunk plan and options come from the tuned csv, else defaults.
    """

    REGIONS = ("xq", "xs", "ids", "tw", "eq", "erecv", "q", "qs")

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
        comm_int8=False,
    ):
        """shared: the shared expert's (index experts) MXFP8 (w1, w1_scale, w2, w2_scale)
        (mega_moe_tp.shuffle_weight_mega_fp8 + e8m0_shuffle); w1 / w2 then the routed ones
        only (experts). a8: activations as MXFP8; h4: MXFP4 intermediate with a8=True.
        """
        self.sh8 = shared is not None
        self.a8 = bool(a8)
        self.h4 = bool(a8 and h4)
        self.comm_int8 = bool(comm_int8)
        self.H, self.I, self.E, self.K = hidden, inter, experts, topk
        self.K1, self.NE = topk + 1, experts + 1
        self.tp = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.Tmax = max_tokens
        self.act = act  # the units' activation ("swiglu", "silu", "situv2")
        self.situ = (float(situ[0]), float(situ[1]))  # (situv2) beta, linear beta
        self.ygather = bool(ygather)  # moe(gather=True): the "q" region holds bf16 rows
        self._plans = {}
        self.cfg = (float(eps), bool(gemma), float(swiglu_limit))
        opts = dict(opts or {})
        if ygather and os.environ.get("AITER_BIGM_YDC", "1") == "1":
            # (ar, bf16 y rows) the kernel's YD items copy every rank's gathered y rows into
            # the caller's output (no copy after the launch)
            opts["AITER_BIGM_YDC"] = "1"
        self.opts = tuple(sorted(opts.items()))  # tuned AITER_BIGM_* options
        self.w = (
            w1.view(torch.uint8),
            w1_scale.view(torch.uint8),
            w2.view(torch.uint8),
            w2_scale.view(torch.uint8),
        )
        self.wsh = tuple(t.view(torch.uint8) for t in shared) if self.sh8 else None
        H, T, K1, tp = hidden, max_tokens, self.K1, self.tp
        # the E (reduce-scatter) rows: int8 + scales, or bf16 (AITER_BIGM_EB, comm_dtype bf16)
        RB = 2 * H if dict(self.opts).get("AITER_BIGM_EB") == "1" else i8_row_bytes(H)
        # the kernel's 32-bit offsets into these regions (the route rows: per chunk, _chunks)
        for what, n in (
            ("X rows", T * (H if self.a8 else H // 2)),
            ("E rows", T * RB),
            ("y gather rows", T * H * 2),
        ):
            if n >= 1 << 31:
                raise ValueError(
                    f"MegaMoeTP big-M: {what} of {T} tokens exceed 32-bit offsets"
                )
        sizes = bigm_region_sizes(H, T, K1, tp, rb=RB, ygather=self.ygather, a8=self.a8)
        # (ar, YG8: the y gather as int8 rows) every rank's dequantized rows land here
        self.yg8 = self.ygather and dict(self.opts).get("AITER_BIGM_YG8") == "1"
        self.ydc = (
            self.ygather
            and not self.yg8
            and dict(self.opts).get("AITER_BIGM_YDC") == "1"
        )
        sd = self.sd = SdmaComm(group=group, num_queues=NQ, device=device)
        # (sd.device: the resolved one -- device may be None)
        self.ygout = (
            torch.empty((T, H), dtype=torch.bfloat16, device=sd.device)
            if self.yg8
            else None
        )
        self._ygb = None
        for r_, nbytes in sizes.items():
            sd.reserve(r_, nbytes)
        sd.commit()
        dev = self.device = sd.storage.device
        self.offs = torch.tensor(
            [sd.offset(r_) for r_ in self.REGIONS], dtype=torch.int64, device=dev
        )
        self._brows_off = sd.offset("brows")
        self._bflag_off = sd.offset("bflag")
        m = T // tp
        bf = torch.bfloat16
        self._brows_out = (
            sd.storage[self._brows_off : self._brows_off + T * H * 2]
            .view(bf)
            .view(T, H)
        )
        self.normed = torch.empty((m, H), dtype=bf, device=dev)
        self.resout = torch.empty((m, H), dtype=bf, device=dev)
        self.ybuf = torch.empty((m, H), dtype=bf, device=dev)
        # route rows / lists of every chunk packed (chunk k from route tp * o_k * K1)
        self.routes = torch.empty(T * K1 * H, dtype=bf, device=dev)
        self.lrix = torch.empty(T * K1, dtype=torch.int32, device=dev)
        self.lwt = torch.empty(T * K1, dtype=torch.float32, device=dev)
        self.cu = int(torch.cuda.get_device_properties(dev).multi_processor_count)
        if self.cu > NCTA_MAX:
            raise ValueError(
                f"MegaMoeTP big-M: at most {NCTA_MAX} CUs (ctrl layout), got {self.cu}"
            )
        self._gr_nb = min(self.cu, 64)
        self.rg, self.nab = self._nab()
        # unit slots of every chunk ([C][8][ucap of the batch]); _chunks grows it if a plan
        # needs more
        self.uslots = bigm_uslots(tp, m, K1, self.NE, self.rg)
        self.utab = torch.zeros(8 * self.uslots * 4, dtype=torch.int32, device=dev)
        self.ctrl = torch.zeros(BIGM_CTRL_TOTAL, dtype=torch.int32, device=dev)
        self.chunks_t = {}
        # moe()'s padding buffers (m not a multiple of PAD), the largest padded size
        self._pads = (
            torch.zeros((m, H), dtype=bf, device=dev),
            torch.zeros((m, K1), dtype=torch.float32, device=dev),
            torch.full((m, K1), -1, dtype=torch.int32, device=dev),
            torch.zeros((m, H), dtype=bf, device=dev),
            torch.empty((T, H), dtype=torch.uint8, device=dev),
            torch.empty((T,), dtype=torch.float32, device=dev),
        )
        self._ready = set()

    def _nab(self):
        nab = bigm_nab(self.H, self.I, a8=self.a8, h4=self.h4)
        if nab is None:
            raise ValueError(
                f"MegaMoeTP big-M: no A ring depth fits hidden {self.H} / inter {self.I}"
            )
        return nab

    def _dev_idx(self) -> int:
        if self.device.index is not None:
            return int(self.device.index)
        if self.sd.storage.device.index is not None:
            return int(self.sd.storage.device.index)
        return int(torch.cuda.current_device())

    def gather_rows(self, rows, local=False):
        """Collective: every rank's rows [m, H] bf16 -> [tp * m, H] (rank r's at r * m), a
        view of the arena valid until the next call. local: this rank's rows only (placed
        at rank * m; no peer writes). Graph-capturable: uses device-resident monotonic
        epoch barriers and direct shader stores over hipIpc-mapped buffers."""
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
            launch = _compile_gather_rows_kernel(
                self.H, self.tp, self._gr_nb, self._dev_idx()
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
        return int(self.ctrl[C_ERR].item())

    def clear_errors(self) -> None:
        # (the watchdog word only: persistent epoch words after it stay untouched)
        self.ctrl[C_ERR].zero_()

    def error_flag(self):
        """The sticky watchdog word as a 1-element device tensor (no sync): 1 if a wait gave
        up since the last clear."""
        return self.ctrl[C_ERR : C_ERR + 1]

    def reset(self) -> None:
        """Collective: re-base the per-(peer, queue) signal bases on the received signals and
        clear the watchdog word -- after a wait gave up the bases may be out of step with the
        peers' puts (every later wait on that queue would time out)."""
        with torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.sd.group)
            time.sleep(0.2)  # the puts of the peers' finished launches land
            got = torch.zeros(self.tp * NQ, dtype=torch.int32, device=self.device)
            _run_compiled(
                compile_signal_read(self.tp, NQ),
                self.sd.dev_comm.ptr,
                got.data_ptr(),
                torch.cuda.current_stream(self.device),
                specialization_key=self._dev_idx(),
            )
            self.sd.consumed[0].copy_(got)
            self.sd.consumed[1].copy_(got)
            self.ctrl.zero_()
            # (ctrl holds the persistent epoch counts too: they restart, so qs and bflag flags
            # from earlier launches must go as well)
            self.sd.view("qs", (self.Tmax,), torch.int32).zero_()
            self.sd.view("bflag", (self.tp * 32,), torch.int32).zero_()
            torch.cuda.synchronize(self.device)
        dist.barrier(group=self.sd.group)

    def close(self) -> None:
        """Collective: free the SDMA queues and the arena (unusable afterwards)."""
        self.sd.close()

    def _plan(self, T):
        """(chunk weights, AITER_BIGM_* options) of a batch of T tokens (T / tp a multiple
        of PAD): the tuned csv's, else the defaults; at most one chunk per PAD local rows
        """
        p = self._plans.get(T)
        if p is None:
            o = dict(self.opts)
            key = {
                **device_key(self.device),
                "model_dim": self.H,
                "inter_dim": self.I,
                "experts": self.NE,
                "topk": self.K1,
                "tp": self.tp,
            }
            path = AITER_CONFIGS.AITER_CONFIG_MEGA_MOE_TP_BIGM_FILE
            # rows of this comm mode (column "mode": ar / ag_rs), else the mode-less ones
            mode = "ar" if self.ygather else "ag_rs"
            tu = None
            # comm_dtype "bf16" (bf16 RS / y gather: twice the wire bytes) / "int8" (int8 RS
            # and y gather): their own rows (mode "<mode>_bf16" / "<mode>_int8") first
            sfx = (
                "_bf16"
                if o.get("AITER_BIGM_EB") == "1"
                else "_int8" if self.comm_int8 else ""
            )
            if sfx:
                tu = nearest(
                    tuned_rows(path, {**key, "mode": mode + sfx}, "tokens"),
                    T,
                    clamp=True,
                )
            if tu is None and self.a8 and not sfx:
                # (a8 activations: prefer dedicated <mode>_a8 tuned rows before <mode>)
                tu = nearest(
                    tuned_rows(path, {**key, "mode": mode + "_a8"}, "tokens"),
                    T,
                    clamp=True,
                )
            if tu is None and self.sh8 and not sfx:
                # (the MXFP8 shared expert: its own rows, mode "<mode>_sh8", first)
                tu = nearest(
                    tuned_rows(path, {**key, "mode": mode + "_sh8"}, "tokens"),
                    T,
                    clamp=True,
                )
            if tu is None:
                tu = nearest(
                    tuned_rows(path, {**key, "mode": mode}, "tokens"), T, clamp=True
                )
            if tu is None:
                tu = nearest(
                    tuned_rows(path, {**key, "mode": ""}, "tokens"), T, clamp=True
                )
            if tu is not None:
                w = [int(x) for x in tu["chunks"].split(",")]
                opts = (kv.split("=", 1) for kv in tu.get("opts", "").split(";") if kv)
                o = {**dict(opts), **o}
                # (the options the host sized / picked its buffers by -- the reduce-scatter
                # row format, the y gather's format and destination -- are the host's alone:
                # a tuned row cannot switch them under it)
                host = dict(self.opts)
                for k in ("AITER_BIGM_EB", "AITER_BIGM_YG8", "AITER_BIGM_YDC"):
                    if k in host:
                        o[k] = host[k]
                    else:
                        o.pop(k, None)
            else:
                w = [1, 1] if T <= 16384 else [1, 2, 2, 1]
            if not 0 < len(w) <= CMAX or min(w) <= 0:
                raise ValueError(f"MegaMoeTP big-M: bad chunk weights {w} (T={T})")
            n = max(1, T // self.tp // PAD)
            if len(w) > n:  # few rows: fewer chunks (the largest weights)
                w = sorted(w, reverse=True)[:n]
            p = self._plans[T] = (tuple(w), tuple(sorted(o.items())))
        return p

    def _split(self, m):
        w = self._plan(m * self.tp)[0]
        tot = sum(w)
        # multiples of 64 rows (moe() pads m to PAD): whole input row items (ZX) in every head
        # sub-block (AITER_BIGM_NSBA <= 4)
        g = PAD
        sizes = [max(g, (m * x // tot) // g * g) for x in w]
        sizes[w.index(max(w))] += m - sum(sizes)
        if m % g or sum(sizes) != m or min(sizes) <= 0 or any(x % g for x in sizes):
            raise RuntimeError(f"MegaMoeTP big-M: cannot split {m} rows by {w}")
        return sizes

    def _chunks(self, T):
        m = T // self.tp
        sizes = tuple(self._split(m))
        c = self.chunks_t.get(T)
        if c is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "MegaMoeTP big-M: batch size not prepared before CUDA graph "
                    "capture; call prepare(local_tokens) (or run it eagerly) first"
                )
            # the kernel's 32-bit (unsigned buffer) offsets of a chunk's route rows (rows * H
            # bf16; R8: the scales' offset is halved signed: 2 GiB)
            lim = 1 << (
                31 if dict(self._plan(T)[1]).get("AITER_BIGM_R8") == "1" else 32
            )
            if self.tp * max(sizes) * self.K1 * self.H * 2 >= lim:
                raise ValueError(
                    f"MegaMoeTP big-M: chunks {sizes} of {T} tokens: a chunk's route rows "
                    "exceed 32-bit offsets (more chunks: the tuned csv)"
                )
            need = len(sizes) * self._ucap(T)
            if need > self.uslots:
                self.uslots = need
                self.utab = torch.zeros(
                    8 * need * 4, dtype=torch.int32, device=self.device
                )
            os_ = [sum(sizes[:i]) for i in range(len(sizes))]
            c = self.chunks_t[T] = torch.tensor(
                [[o, s] for o, s in zip(os_, sizes)],
                dtype=torch.int32,
                device=self.device,
            )
        return c

    def set_weights(self, w1, w1_scale, w2, w2_scale, shared=None):
        """the next launches use another layer's weights of the same shape"""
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
        """Pre-populate chunk metadata and size utab outside CUDA graph capture."""
        for mp in sorted({-(-int(m) // PAD) * PAD for m in local_tokens}):
            if 0 < mp * self.tp <= self.Tmax:
                self._chunks(mp * self.tp)

    def _ucap(self, T):
        return unit_cap(
            self.tp,
            max(self._split(T // self.tp)),
            self.K1,
            self.NE,
            self.rg,
        )

    def _run(self, launch, args, msg=None):
        if launch not in self._ready or getattr(launch, "_cf", None) is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    msg
                    or "MegaMoeTP big-M: kernel not prepared before CUDA graph "
                    "capture; call prepare(local_tokens) (or run it eagerly) first"
                )
            # compile (or load) on every rank first: the kernel's waits on peers have a 2 s
            # watchdog, a launch must not start while a peer is still compiling
            _bigm_cached(launch, args)
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.sd.group)
            self._ready.add(launch)
        _run_compiled(launch, *args)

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
        """The MoE of every rank's tokens (ag_rs): x [m, H] bf16 (this rank's rows, global
        rows rank * m + i), topk_weights f32 / topk_ids int32 [m, K1] (the shared expert E in
        any column; ids outside [0, experts] are no route) -> y [m, H] bf16 = this rank's rows of
        sum_r MoE_r(every row); tail = (res_in, res_out, norm_w): also res_out = y + res_in and
        the (Gemma)RMSNorm of res_out as FP8 rows (+ f32 scales) of every rank -> (y, q [T, H]
        fp8 (uint8), scales [T]); local: only this rank's q rows (rank * m ..) are written.
        gather (ygather, no tail): y of every rank's rows -> [tp * m, H] (rank r's at r * m; out,
        else a view of the arena valid until the next launch), gathered inside the kernel;
        copies out of the arena by shader kernels (_kcopy).
        Any m: the kernel runs on m rounded up to a multiple of 64 (PAD; the extra rows are zero,
        with no routes), its results cut back to m rows."""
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
        if mp == m:
            if gather:
                # full: (x, topk_weights, topk_ids) of the replicated batch [tp * m] (ar):
                # every rank quantizes every row itself, no input / routing gather.
                # Direct write to out is only safe when out does not alias x / full[0]
                # (multi-chunk launches write chunk 0 output before quantizing chunk 1 input).
                aliases_x = out is not None and (
                    _storage_overlaps(out, x)
                    or (full is not None and _storage_overlaps(out, full[0]))
                )
                if (
                    out is not None
                    and not aliases_x
                    and (self.yg8 or (self.ydc and full is not None))
                ):
                    return self._moe(
                        x, topk_weights, topk_ids, out, None, local, gather, full
                    )
                ya = self._moe(
                    x, topk_weights, topk_ids, None, None, local, gather, full
                )
                if out is not None:
                    _kcopy(out, ya)
                return ya if out is None else out
            if out is not None and tail is None and _storage_overlaps(out, x):
                ya = self._moe(x, topk_weights, topk_ids, None, None, local)
                _kcopy(out, ya)
                return out
            return self._moe(x, topk_weights, topk_ids, out, tail, local)
        # one set of padded buffers (allocated at init, the largest padded size), sliced to mp:
        # rows m..mp of x / tw / ids / res must be zero / no route on every eager or captured launch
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
            y, q, qs = self._moe(xp, twp, idp, None, (rp, rp, norm_w), local)
            res_out.copy_(rp[:m])
            # q / scales as [rank][m] rows (the kernel's are [rank][mp])
            src = [self.rank] if local else range(self.tp)
            for r in src:
                qc[r * m : (r + 1) * m].copy_(q[r * mp : r * mp + m])
                qsc[r * m : (r + 1) * m].copy_(qs[r * mp : r * mp + m])
            q, qs = qc, qsc
        elif gather:
            ya = self._moe(xp, twp, idp, None, None, local, gather)
            if out is None:
                out = torch.empty(
                    (self.tp * m, self.H), dtype=ya.dtype, device=ya.device
                )
            for r in range(self.tp):
                _kcopy(out[r * m : (r + 1) * m], ya[r * mp : r * mp + m])
            return out
        else:
            y = self._moe(xp, twp, idp, None, None, local)
        y = y[:m]
        if out is not None:
            y = out.copy_(y)
        return y if tail is None else (y, q, qs)

    @staticmethod
    def tailq(tail, local, gather=False):
        """the kernel variant (compile_bigm_kernel's tailq) of a moe() call"""
        return 3 if gather else 0 if not tail else 2 if local else 1

    def _io_launch(self, m, tailq, xl=False):
        """the kernel of m (a multiple of PAD) local rows (xl: from the replicated batch)"""
        T = m * self.tp
        eps, gemma, lim = self.cfg
        w_, opts = self._plan(T)
        order = 4 if self.tp * max(self._split(m)) >= 8192 else 3
        return compile_bigm_kernel(
            self.H,
            self.I,
            self.E,
            self.K,
            self.tp,
            len(w_),
            eps,
            gemma,
            lim,
            NAB=self.nab,
            order=order,
            opts=opts,
            tailq=tailq,
            act=self.act,
            situ_beta=self.situ[0],
            situ_linear_beta=self.situ[1],
            xl=xl,
            sh8=self.sh8,
            a8=self.a8,
            h4=self.h4,
            rg=self.rg,
            dev=self._dev_idx(),
        )

    def io_rows_per_kernel(self, lo, hi):
        """One local row count per distinct kernel (whatever the tail) among the batches of
        lo .. hi local rows (padded to PAD as moe() does): warming these up compiles every big-M
        kernel such batches can launch."""
        reps = {}
        for m in range(-(-max(lo, 1) // PAD) * PAD, -(-hi // PAD) * PAD + 1, PAD):
            reps.setdefault(self._io_launch(m, 0), m)
        return sorted(reps.values())

    def precompile(self, rows, tailq, xl=False):
        """Collective: the kernels of these local row counts (tailq: 0 - 3 as moe()) into
        the disk cache, split over the ranks -- rank r compiles every tp-th -- so a cold cache
        costs about one compile, not one per kernel; the moe() warm-ups then load them. No-op
        without a disk cache."""
        if not fenv.runtime.enable_cache:
            return
        mine = [m for i, m in enumerate(rows) if i % self.tp == self.rank]
        with torch.cuda.device(self.device):
            for m in mine:
                launch = self._io_launch(m, tailq, xl=xl)
                if launch in self._ready:
                    continue
                # (compile only: the argument values do not matter, their types are the launch's)
                n = len(inspect.signature(launch.func).parameters)
                _bigm_cached(
                    launch,
                    (0,) * (n - 1) + (torch.cuda.current_stream(self.device),),
                )
        dist.barrier(group=self.sd.group)

    def ygout_bf16(self, T):
        """(YDC, no caller output) an internal [T, H] bf16 output"""
        if getattr(self, "_ygb", None) is None or self._ygb.shape[0] < T:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "MegaMoeTP big-M: internal ar output buffer not prepared before "
                    "CUDA graph capture; pass out= or run eagerly first"
                )
            self._ygb = torch.empty(
                (T, self.H), dtype=torch.bfloat16, device=self.device
            )
        return self._ygb[:T]

    def _moe(
        self, x, topk_weights, topk_ids, out, tail, local, gather=False, full=None
    ):
        """moe() of m (a multiple of PAD) rows"""
        m = x.shape[0]
        T = m * self.tp
        w1, w1s, w2, w2s = self.w
        y = self.normed[:m] if out is None else out
        if gather and self.yg8:
            y = self.ygout[:T] if out is None else out
        if tail is not None:
            res_in, res_out, norm_w = tail
        else:
            res_in, res_out, norm_w = x, self.resout, x
        tq = self.tailq(tail is not None, local, gather)
        xl = full is not None and tq == 3
        # (YDC: compiled into the replicated-batch kernels only) the YD items write every
        # rank's rows to the caller's [T, H] output
        ydc = gather and self.ydc and xl
        with torch.cuda.device(self.device):
            if ydc:
                y = out if out is not None else self.ygout_bf16(T)
            launch = self._io_launch(m, tq, xl)
            if xl:  # (the kernel reads rank r's rows at r * m)
                x, topk_weights, topk_ids = full
            chunks = self._chunks(T)  # (first: it may grow the unit table)
            self.ctrl[:BIGM_CTRL_INTS].zero_()
            self._run(
                launch,
                (
                    self.sd.base,
                    self.sd.bases.data_ptr(),
                    self.sd.dev_comm.ptr,
                    self.sd.consumed.data_ptr(),
                    self.offs.data_ptr(),
                    x.data_ptr(),
                    topk_ids.data_ptr(),
                    topk_weights.data_ptr(),
                    norm_w.data_ptr(),
                    res_in.data_ptr(),
                    y.data_ptr(),
                    res_out.data_ptr(),
                    self.ybuf.data_ptr(),
                    self.routes.data_ptr(),
                    self.lrix.data_ptr(),
                    self.lwt.data_ptr(),
                    self.utab.data_ptr(),
                    w1.data_ptr(),
                    w1s.data_ptr(),
                    w2.data_ptr(),
                    w2s.data_ptr(),
                    *((t.data_ptr() for t in self.wsh) if self.sh8 else (0, 0, 0, 0)),
                    self.ctrl.data_ptr(),
                    chunks.data_ptr(),
                    self.rank,
                    m,
                    self._ucap(T),
                    self.cu,
                    torch.cuda.current_stream(self.device),
                ),
            )
        if gather:
            if self.yg8 or ydc:
                return y
            return self.sd.view("q", (T, self.H), torch.bfloat16)
        if tail is None:
            return y
        q = self.sd.view("q", (T, self.H), torch.uint8)
        qs = self.sd.view("qs", (T,), torch.float32)
        return y, q, qs
