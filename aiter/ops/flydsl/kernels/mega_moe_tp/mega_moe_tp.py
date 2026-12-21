# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host side of the single-kernel TP MegaMoE (launch configs, buffers, launches)."""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import os
from dataclasses import dataclass

import torch
import torch.distributed as dist

from aiter import logger
from aiter.jit.core import AITER_CONFIGS

from ...ipc_heap import IpcHeap as _Ipc
from ..kernels_common import ceildiv
from ..tensor_shim import _run_compiled, preload_launches
from .common import device_key, nearest, tuned_rows
from .mega_moe_tp_config import (
    CTRL_ERR,
    CTRL_INTS,
    DYN_MAX,
    ERR_CHUNK,
    ERR_COMM,
    ERR_FLAG,
    ERR_META,
    ERR_YAG,
    FLAG_INTS,
    KCS,
    MAX_TP,
    NCHLB_MAX,
    NCTA_MAX,
    NMETA_CAP,
    NSK,
    SM_MT_MAX,
    SM_PART_BYTES,
    TN_MAX,
    UL_MAX,
    gemm2_chunk_groups,
    gemm2_group_step,
    mega_moe_tp_consts,
    mega_moe_tp_shape_supported,
)
from .mega_moe_tp_kernel import compile_mega_moe_tp
from .smallm import QC as SM_QC

__all__ = [
    "LaunchCfg",
    "MegaMoeTPEngine",
    "mega_moe_tp_shape_supported",
]

LDS_LIMIT = 160 * 1024
LB_PF_MAX = 1024
AG8_MIN = 512
AR2_MIN = 64
# (small-M, no tuned row) the persistent grid for <= 8 / 16 / 32 tokens (0: every CU)
SMNC = (224, 232, 240)
# global tokens from which the small-M kernel runs
SM_MIN = 1
COMM_MODES = ("ag_rs", "ar")
_ERR_NAMES = (
    (ERR_FLAG, "flag"),
    (ERR_META, "routing"),
    (ERR_CHUNK, "input chunk"),
    (ERR_COMM, "reduce"),
    (ERR_YAG, "output gather"),
)


@dataclass(frozen=True)
class LaunchCfg:
    """One kernel variant: row tile 16 * mt; ll / llr: LL reduce-scatter packets / LL
    route rows too; npp: GEMM1 column blocks per A pass; ag8: MXFP8 all-reduce second
    hop; lb: large-batch schedule (pf: GEMM2 prefetch, lp: forced GEMM1 inter pieces);
    tn: fused tail (1: FP8 rows, 2: + bf16 rows)."""

    mt: int
    ll: bool = False
    llr: bool = False
    npp: int = 1
    ag8: bool = False
    lb: bool = False
    tn: int = 0
    pf: bool = False
    lp: int = 0
    q: int = 0  # LB GEMM2 output split (0: the engine's lb_q)
    sm: bool = False  # small-M schedule (smallm.py)
    nsk: int = 0  # (small-M) the B ring's k-steps per wave (0: NSK)
    ar2: bool = False  # ar, LL route rows: two-shot all-reduce (else one-shot)
    nc: int = 0  # (small-M, few tokens) persistent CTAs of the launch (0: all)
    # (small-M a16) GEMM1's intermediate straight to xg: its LDS takes the half blocks
    xd: bool = False
    # (small-M ar) every rank quantizes all rows itself (no activation all-gather)
    alq: bool = False


# --- intra-node symmetric memory (hipIpc, via ipc_heap) ---------------

_ALIGN = 256
# a peer allocation maps once per process (arenas can share one): handle -> [ptr, refs]
_OPEN: dict[bytes, list] = {}


def _allocation_base(ptr: int) -> int:
    hip = _Ipc._load_hip()
    hip.hipMemGetAddressRange.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
    ]
    base, size = ctypes.c_void_p(), ctypes.c_size_t()
    err = hip.hipMemGetAddressRange(
        ctypes.byref(base), ctypes.byref(size), ctypes.c_void_p(ptr)
    )
    _Ipc._hip_check(err, what="hipMemGetAddressRange")
    return int(base.value or 0)


def _ipc_open(handle: bytes) -> int:
    ent = _OPEN.get(handle)
    if ent is None:
        ent = _OPEN[handle] = [_Ipc.open_mem_handle(handle), 0]
    ent[1] += 1
    return ent[0]


def _ipc_close(handle: bytes) -> None:
    ent = _OPEN[handle]
    ent[1] -= 1
    if ent[1] == 0:
        del _OPEN[handle]
        _Ipc.close_mem_handle(ent[0])


@contextlib.contextmanager
def _no_expandable_segments():
    # hipIpcGetMemHandle cannot export expandable-segment (VMM) memory
    conf = os.environ.get("PYTORCH_HIP_ALLOC_CONF") or os.environ.get(
        "PYTORCH_CUDA_ALLOC_CONF", ""
    )
    on = "expandable_segments:true" in conf.replace(" ", "").lower()
    if on:
        torch.cuda.memory._set_allocator_settings("expandable_segments:False")
    try:
        yield
    finally:
        if on:
            torch.cuda.memory._set_allocator_settings("expandable_segments:True")


@dataclass
class _Slice:
    offset: int
    nbytes: int
    shape: tuple
    dtype: torch.dtype
    local: torch.Tensor | None = None


class SymmetricArena:
    """A same-layout device arena (torch caching-allocator memory) on every rank of
    ``group``, mapped into all peers with hipIpc. The exported handle covers the
    allocator segment holding the arena (peers address it by its offset in it).
    Destruction is not collective: synchronize every rank before dropping an instance.
    In containers on the host network ROCm 7.1 needs HSA_ENABLE_IPC_MODE_LEGACY=1."""

    def __init__(self, *, group=None, device: torch.device | None = None):
        self.group = group
        self.device = device or torch.device("cuda", torch.cuda.current_device())
        self.rank = dist.get_rank(group=group)
        self.world_size = dist.get_world_size(group=group)
        self._slices: dict[str, _Slice] = {}
        self._cursor = 0
        self._storage: torch.Tensor | None = None
        self._base_ptrs: tuple[int, ...] = ()
        self._opened: list[bytes] = []

    def reserve(self, name: str, shape, dtype: torch.dtype) -> _Slice:
        """Carve out a named region. Must run in the same order on every rank."""
        if self._storage is not None or name in self._slices:
            raise RuntimeError(f"cannot reserve {name!r}")
        shape = tuple(int(s) for s in shape)
        offset = ceildiv(self._cursor, _ALIGN) * _ALIGN
        nbytes = torch.Size(shape).numel() * torch.empty((), dtype=dtype).element_size()
        self._cursor = offset + nbytes
        self._slices[name] = _Slice(offset, nbytes, shape, dtype)
        return self._slices[name]

    def commit(self) -> SymmetricArena:
        """Collective: allocate and map every rank's arena (raises on every rank if any
        rank fails)."""
        total = ceildiv(self._cursor, _ALIGN) * _ALIGN
        with _no_expandable_segments():
            self._storage = torch.zeros(total, dtype=torch.uint8, device=self.device)
        base_ptr = int(self._storage.data_ptr())
        for s in self._slices.values():
            s.local = self._storage[s.offset : s.offset + s.nbytes].view(s.dtype)
            s.local = s.local.view(s.shape)
        try:
            with torch.cuda.device(self.device):
                handle = _Ipc.get_mem_handle_bytes(base_ptr)
                payload = (handle, base_ptr - _allocation_base(base_ptr), total)
            err = ""
        except RuntimeError as exc:
            payload, err = None, str(exc)
        torch.cuda.synchronize(self.device)
        gathered: list = [None] * self.world_size
        dist.all_gather_object(gathered, (payload, err), group=self.group)
        bad = {r: e for r, (_, e) in enumerate(gathered) if e}
        if not bad and any(p[2] != total for p, _ in gathered):
            bad = {r: f"{p[2]} B, not {total} B" for r, (p, _) in enumerate(gathered)}
        ptrs, err = [], ""
        if not bad:
            try:
                with torch.cuda.device(self.device):
                    for r, ((handle, off, _), _) in enumerate(gathered):
                        if r == self.rank:
                            ptrs.append(base_ptr)
                        else:
                            ptrs.append(_ipc_open(handle) + off)
                            self._opened.append(handle)
            except RuntimeError as exc:
                err = str(exc)
            opened: list = [None] * self.world_size
            dist.all_gather_object(opened, err, group=self.group)
            bad = {r: e for r, e in enumerate(opened) if e}
        if bad:
            self.close()
            raise RuntimeError(f"SymmetricArena: mapping failed on ranks {bad}")
        self._base_ptrs = tuple(ptrs)
        dist.barrier(group=self.group)
        return self

    def close(self) -> None:
        """Unmap the peers' arenas (no kernel may use them any more)."""
        if self._opened:
            torch.cuda.synchronize(self.device)
            for handle in self._opened:
                _ipc_close(handle)
            self._opened = []
            self._base_ptrs = ()

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001, S110 (interpreter teardown)
            pass

    def barrier(self) -> None:
        """Collective; also waits for this device, so a barrier implemented as a GPU
        kernel (NCCL) never runs next to the next (persistent) launch."""
        dist.barrier(group=self.group)
        torch.cuda.synchronize(self.device)

    @property
    def storage(self) -> torch.Tensor:
        return self._storage

    @property
    def base_ptrs(self) -> tuple[int, ...]:
        return self._base_ptrs


class MegaMoeTPLDSError(ValueError):
    """max_local_tokens does not fit in LDS (retry with a smaller one)."""


# the tuned launch-config fields of a batch (configs/mega_moe_tp_tuned.csv)
_TUNED_FIELDS = ("mt", "npp", "q", "pf", "lp", "ll", "llr")
# the small-M tuned launch fields (aiter/configs/mega_moe_tp_sm_tuned.csv)
_SM_TUNED_FIELDS = ("mt", "nc", "ar2", "nsk", "xd", "sm")


def _mt_table(spec) -> tuple[int, list[tuple[int, int]]]:
    *rows, last = [x.strip() for x in str(spec).split(",") if x.strip()]
    table = sorted(tuple(int(v) for v in r.split(":")) for r in rows)
    return int(last), table


class MegaMoeTPEngine:
    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        model_dim: int,
        inter_dim: int,
        experts: int,
        topk: int,
        max_local_tokens: int,
        w1: torch.Tensor,
        w1_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        activation: str = "silu",
        situ_beta: float = 1.0,
        situ_linear_beta: float = 1.0,
        swiglu_limit: float | None = None,
        comm_mode: str = "ag_rs",
        comm_dtype: str = "bf16",
        ar_gather: str = "auto",
        schedule: str = "dynamic",
        act_dtype: str = "fp4",
        lb: dict | None = None,
        tail_eps: float = 1e-6,
        tail_gemma: bool = True,
        group=None,
        device: torch.device | None = None,
        fit_max_local: bool = False,
        shared: tuple | None = None,
    ):
        """fit_max_local: max_local_tokens is an upper bound, lowered to the largest count
        the kernel takes (its tables, 32-bit offsets, LDS; see capacity) instead of
        raising. shared: (w1, w1_scale, w2, w2_scale) of the shared expert (the last one,
        experts - 1) as MXFP8 (shuffle_weight_mega_fp8 + e8m0_shuffle); w1 / w2 then hold
        the routed experts (experts - 1 of them) only."""
        self.sh8 = shared is not None
        if not mega_moe_tp_shape_supported(model_dim, inter_dim, world_size):
            raise ValueError(
                f"fused TP MegaMoE does not tile h{model_dim} i{inter_dim} tp{world_size}"
            )
        if comm_mode not in COMM_MODES:
            raise ValueError(f"unknown comm_mode {comm_mode!r}")
        if comm_dtype not in ("fp8", "bf16"):
            raise ValueError(f"unknown comm_dtype {comm_dtype!r}")
        self.comm_bf16 = comm_dtype == "bf16"
        if ar_gather not in ("bf16", "fp8", "auto"):
            raise ValueError(f"unknown ar_gather {ar_gather!r}")
        self.ag_fp8 = ar_gather == "fp8"
        # (auto: the ar second hop as MXFP8 rows from AG8_MIN tokens -- not with bf16 comm,
        # whose collectives stay lossless)
        self.ag_auto = AG8_MIN if ar_gather == "auto" and comm_dtype != "bf16" else 0
        if not 1 <= topk <= experts or max_local_tokens < 1:
            raise ValueError(
                f"need 1 <= topk ({topk}) <= experts ({experts}), max_local_tokens >= 1"
            )
        self.mode = comm_mode
        self.check = os.environ.get("AITER_MEGAMOE_TP_CHECK", "0") == "1"
        # small-M schedule (fp8 comm, fp4 activations) from SM_MIN global tokens (ag_rs / ar)
        # up to the dynamic schedule's limit; AITER_MEGAMOE_TP_SMALLM: 0 off, "all" every
        # dynamic-schedule batch
        sm_env = os.environ.get("AITER_MEGAMOE_TP_SMALLM", "1")
        self.sm_min = DYN_MAX + 1 if sm_env == "0" else SM_MIN
        if schedule != "dynamic":
            raise ValueError(f'unknown schedule {schedule!r} (only "dynamic")')
        if act_dtype not in ("fp4", "fp8", "bf16"):
            raise ValueError(f"unknown act_dtype {act_dtype!r}")
        # bf16 (a16w4): two MXFP8 terms per activation (a8 storage, twice)
        self.a16 = act_dtype == "bf16"
        self.a8 = act_dtype == "fp8" or self.a16
        self.apl = 2 if self.a16 else 1
        # planes of the routes / recv buffers: RAW (small-M a16 or bf16 comm) keeps its flags
        # in a second one
        self.rawp = 2 if self.a16 or self.comm_bf16 else 1
        # small-M schedule with bf16 comm (RAW bf16 rows + flags); 0: the dynamic one
        self.sm_b16 = os.environ.get("AITER_MEGAMOE_TP_SM_BF16", "1") == "1"
        lb = {k: v for k, v in (lb or {}).items() if v is not None}
        # the LB fields set explicitly: they take precedence over the tuned configs
        self._lb_set = frozenset(lb)
        # above DYN_MAX tokens always the LB schedule (fp8 activations: never)
        lb_min = int(lb.get("min", 256))
        lb_min = lb_min if 0 < lb_min <= DYN_MAX else DYN_MAX + 1
        self.lb_min = 0 if self.a8 else lb_min
        self.lb_mt, self.lb_mt_table = _mt_table(lb.get("mt", 5))
        self.lb_mt_small = int(lb.get("mt_small", 3))
        self.lb_small_max = int(lb.get("small_max", 512))
        self.lb_npp = int(lb.get("npp", 2))
        lb_q = int(lb.get("q", 3))
        nck = mega_moe_tp_consts(model_dim, inter_dim, 1, 1)["NCK"]
        gpc = gemm2_chunk_groups(model_dim, inter_dim)
        step = gemm2_group_step(model_dim, inter_dim)
        valid = [d for d in range(1, nck + 1) if nck % d == 0 and d * gpc % step == 0]
        self.lb_q = max((d for d in valid if d <= lb_q), default=min(valid))
        self._lb_q_valid = valid
        self.ar = comm_mode == "ar"
        self.rank, self.tp = int(rank), int(world_size)
        self.H, self.I, self.E, self.K = model_dim, inter_dim, experts, topk
        self.mmax = int(max_local_tokens)
        device = torch.device(device if device is not None else "cuda")
        if device.index is None:
            device = torch.device(device.type, torch.cuda.current_device())
        self.device = device
        self.activation = activation
        self.situ = (float(situ_beta), float(situ_linear_beta))
        if swiglu_limit is None:
            swiglu_limit = 7.0 if activation == "swiglu" else float("inf")
        self.swiglu_limit = float(swiglu_limit)
        self._bind_weights(w1, w1_scale, w2, w2_scale, shared)

        props = torch.cuda.get_device_properties(self.device)
        self.n_cta = int(props.multi_processor_count)
        if self.n_cta > NCTA_MAX:
            raise ValueError(f"at most {NCTA_MAX} CTAs (flag layout)")
        self.gfx = getattr(props, "gcnArchName", "").split(":")[0]
        if self.gfx != "gfx950":
            raise ValueError(f"fused TP MegaMoE needs gfx950, not {self.gfx}")
        if fit_max_local:
            self.mmax = self.capacity(self.mmax)
        self.agr = max(1, ceildiv(self.mmax, self.n_cta))
        self._check_limits()
        if not self._fits(self.mmax):
            ok = self.mmax
            while ok > 1 and not self._fits(ok):
                ok -= max(1, ok // 64)
            raise MegaMoeTPLDSError(
                f"max_local_tokens={self.mmax} does not fit in LDS for h{model_dim} "
                f"i{inter_dim} e{experts} k{topk} tp{world_size}: at most {ok}"
            )

        tot = self.mmax * self.tp
        H, K = model_dim, topk
        arena = SymmetricArena(group=group, device=self.device)
        self._x = arena.reserve(
            "x", (tot, (H if self.a8 else H // 2) * self.apl), torch.uint8
        )
        self._xs = arena.reserve("xs", (tot, H // 32 * self.apl), torch.uint8)
        self._ids = arena.reserve("ids", (2, tot, 4 * K), torch.int32)
        self._w = arena.reserve("w", (2, tot, K), torch.float32)
        rrows = self.tp * (tot if self.ar else self.mmax)
        # after the rows: (a16) the LL packets' lo plane, else (RAW, bf16 comm) only the
        # partial rows' flags (an int per row and RS column chunk)
        if self.a16:
            rlo = rrows * (self.rawp - 1)
        else:
            rlo = ceildiv(rrows * nck * 4, H * 2) * (self.rawp - 1)
        self._recv = arena.reserve("recv", (rrows + rlo, H), torch.bfloat16)
        self._flag = arena.reserve("flag", (FLAG_INTS,), torch.int32)
        self._yall = arena.reserve(
            "yall", (tot, H) if self.ar else (1,), torch.bfloat16
        )
        tn_ok = comm_mode == "ag_rs"
        self._qall = arena.reserve(
            "qall", (tot * H * 3,) if tn_ok else (1,), torch.uint8
        )
        self._sall = arena.reserve("sall", (tot,) if tn_ok else (1,), torch.float32)
        # the fused tail's norm (compiled in; part of the launcher key)
        self.tn_eps = float(tail_eps)
        self.tn_gemma = bool(tail_gemma)
        # tail q/scales (bf16: + rows) of own rows only, at their [T, H] position; the other
        # ranks' rows are not written (no peer stores / waits). Default: an SP caller (ATOM)
        # consumes its own rows only; False: every rank's rows (the caller needs them all)
        self.tn_local = True
        arena.commit()
        self.arena = arena
        self.ctrl = torch.zeros(CTRL_INTS, dtype=torch.int32, device=self.device)
        # (the second plane: only small-M batches use it, at the batch's region size)
        self.routes = torch.zeros(
            (tot * topk + min(tot, DYN_MAX) * topk * (self.rawp - 1) + 1, H),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.y = torch.empty(
            (tot if self.ar else self.mmax, H), dtype=torch.bfloat16, device=self.device
        )

        self.dyn_max = min(tot, DYN_MAX)
        # partial rows of the GEMM2 pieces past the first (dynamic schedule)
        extra = (inter_dim // 128 - 1) * self.dyn_max * topk
        if extra * H * 2 >= 1 << 31:
            raise ValueError("split-expert partial rows exceed 32-bit buffer offsets")
        self.proutes = torch.zeros(
            (extra * self.apl + 1, H), dtype=torch.bfloat16, device=self.device
        )
        # (+ the small-M split-K GEMM1 partial sums)
        self.xg = torch.empty(
            tot
            * topk
            * (
                ((inter_dim if self.a8 else inter_dim // 2) + inter_dim // 32)
                * self.apl
                + 8
            )
            + SM_PART_BYTES,
            dtype=torch.uint8,
            device=self.device,
        )
        self._cfgs: dict = {}
        self._smt: dict = {}  # _sm_tuned per batch
        self._smg: dict = {}  # _sm_geo per batch
        self._tail_cfgs: dict = {}
        self._launchers: dict = {}
        self._armed: set = set()
        self._warm_counts = range(1, self.mmax + 1)
        self._args = (None, None)

    def capacity(self, upto: int) -> int:
        """The largest local token count <= upto the kernel takes (0: none)."""

        def ok(m):
            return not self._limit_errors(m) and self._fits(m)

        if ok(upto):
            return upto
        lo, hi = 0, upto  # ok(lo) or lo == 0; not ok(hi)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if ok(mid) else (lo, mid)
        return lo

    def _check_limits(self) -> None:
        """The kernel's fixed-size tables and 32-bit offsets, checked up front."""
        bad = self._limit_errors(self.mmax)
        if bad:
            raise ValueError(
                f"MegaMoeTP h{self.H} i{self.I} e{self.E} k{self.K} tp{self.tp} "
                f"max_local_tokens={self.mmax}: need " + ", ".join(bad)
            )

    def _limit_errors(self, mmax: int) -> list:
        tot, H, K = mmax * self.tp, self.H, self.K
        agr = max(1, ceildiv(mmax, self.n_cta))
        bad = []
        rmax = (4 if self.a8 else 8) // self.apl
        if agr > rmax:
            bad.append(f"max_local_tokens <= {rmax * self.n_cta}")
        if not self.ar and ceildiv(mmax * K, 256) > min(NMETA_CAP, self.n_cta):
            bad.append(f"max_local_tokens * topk <= {256 * min(NMETA_CAP, self.n_cta)}")
        if self.lb_min and self.lb_min <= tot and self.I // 128 >= 2:
            mts = [self.lb_mt, *(n for _, n in self.lb_mt_table)]
            if self.lb_small_max >= self.lb_min:
                mts.append(self.lb_mt_small)
            mt = min(self._fit_mt(t, lb=True, mmax=mmax) for t in mts)
            if self.E + ceildiv(tot * K, 16 * mt) + 1 > NCHLB_MAX:
                bad.append(f"LB row chunks <= {NCHLB_MAX} (larger LB row tiles)")
        for what, n in (
            ("route rows", (tot + min(tot, DYN_MAX) * (self.rawp - 1)) * K * 2 * H),
            ("gathered rows", self.tp * tot * H * 2 * self.rawp),
            ("tail rows", tot * H * 3),
            (
                "intermediate rows",
                tot
                * K
                * (
                    ((self.I if self.a8 else self.I // 2) + self.I // 32) * self.apl + 8
                ),
            ),
        ):
            if n >= 1 << 31:
                bad.append(f"{what} within 32-bit offsets")
        return bad

    def _bind_weights(self, w1, w1_scale, w2, w2_scale, shared=None) -> None:
        w = tuple(t.view(torch.uint8) for t in (w1, w1_scale, w2, w2_scale))
        H, I = self.H, self.I
        E = self.E - 1 if self.sh8 else self.E  # (sh8: the routed experts' MXFP4)
        need = [
            ("w1", w[0], E * 2 * I * H // 2),
            ("w1_scale", w[1], E * 2 * I * H // 32),
            ("w2", w[2], E * H * I // 2),
            ("w2_scale", w[3], E * H * I // 32),
        ]
        if (shared is not None) != self.sh8:
            raise ValueError(
                "shared: the MXFP8 shared expert's weights, iff built with them"
            )
        if self.sh8:
            sh = tuple(t.view(torch.uint8) for t in shared)
            need += [
                ("shared w1", sh[0], 2 * I * H),
                ("shared w1_scale", sh[1], 2 * I * H // 32),
                ("shared w2", sh[2], H * I),
                ("shared w2_scale", sh[3], H * I // 32),
            ]
        for name, t, n in need:
            if t.device != self.device or not t.is_contiguous() or t.numel() < n:
                raise ValueError(
                    f"{name}: need a contiguous tensor of >= {n} bytes on {self.device}"
                )
        self.w1, self.w1s, self.w2, self.w2s = w
        self.wsh = sh if self.sh8 else None

    def set_weights(self, w1, w1_scale, w2, w2_scale, shared=None) -> None:
        self._bind_weights(w1, w1_scale, w2, w2_scale, shared)
        self._args = (None, None)

    def _chunks(self, mt: int, mmax: int = 0, lb: bool = False) -> tuple[int, int]:
        rch = 16 * mt
        tot = (mmax or self.mmax) * self.tp
        if not lb:
            tot = min(tot, DYN_MAX)
        return rch, self.E + ceildiv(tot * self.K, rch) + 1

    def _consts(
        self,
        mt: int,
        nab: int = 4,
        mmax: int = 0,
        lb: bool = False,
        sm: bool = False,
        nsk: int = 0,
        xd: bool = False,
    ) -> dict:
        """sm: the small-M kernel (+ the plan's route list)"""
        mmax = mmax or self.mmax
        return mega_moe_tp_consts(
            self.H,
            self.I,
            mt,
            mmax * self.tp,
            max(1, ceildiv(mmax, self.n_cta)),
            self.E,
            nab,
            self._chunks(mt, mmax, lb)[1],
            self.a8,
            lb,
            rl=min(mmax * self.tp, DYN_MAX) * self.K if sm else 0,
            a16=self.a16,
            nsk=nsk or NSK,
            xd=sm and self.a16 and xd,
        )

    def _nab(
        self,
        mt: int,
        mmax: int = 0,
        lb: bool = False,
        sm: bool = False,
        nsk: int = 0,
        xd: bool = False,
    ) -> int:
        if lb:
            return 3
        c = self._consts(mt, 4, mmax, sm=sm, nsk=nsk, xd=xd)
        return 4 if c["LDS_BYTES"] <= LDS_LIMIT else 3

    def _lds(
        self,
        mt: int,
        mmax: int = 0,
        lb: bool = False,
        sm: bool = False,
        nsk: int = 0,
        xd: bool = False,
    ) -> int:
        nab = self._nab(mt, mmax, lb, sm, nsk, xd)
        return self._consts(mt, nab, mmax, lb, sm, nsk, xd)["LDS_BYTES"]

    def _fits(self, mmax: int) -> bool:
        # the smallest row tile of each schedule these batches can take fits in LDS
        lb = bool(self.lb_min) and mmax * self.tp >= self.lb_min
        return self._lds(1, mmax) <= LDS_LIMIT and (
            not lb or self._lds(1, mmax, lb=True) <= LDS_LIMIT
        )

    def _na_l(self, mt: int) -> int:
        """the VMEM loads of one A chunk (mega_moe_tp_consts NA_L)"""
        rg = 16 * mt
        acb = KCS * (128 if self.a8 else 64) * self.apl
        return rg * acb // 1024 + ceildiv(rg, 64) * KCS * self.apl

    def _fit_mt(
        self,
        mt: int,
        lb: bool = False,
        mmax: int = 0,
        sm: bool = False,
        nsk: int = 0,
        xd: bool = False,
    ) -> int:
        mt = max(1, min(6, int(mt)))
        while mt > 1 and (
            # (the A loader's vmcnt window: a chunk's loads x the chunks in flight)
            self._na_l(mt) * 3 > 63
            or self._lds(mt, mmax, lb=lb, sm=sm, nsk=nsk, xd=xd) > LDS_LIMIT
        ):
            mt -= 1
        return mt

    def _fit_npp(self, npp: int) -> int:
        ok = npp >= 1 and 4 % (2 * npp) == 0 and (self.H // 128 * npp) % 4 == 0
        return npp if ok else 1

    def _tuned(self, lb: bool, tot: int) -> dict:
        """The tuned fields of the batch's row (same schedule), else of the nearest tuned
        batch above it (common.nearest), else {} (the defaults)."""
        key = {
            **device_key(self.device),
            "model_dim": self.H,
            "inter_dim": self.I,
            "experts": self.E,
            "topk": self.K,
            "tp": self.tp,
            "comm_mode": self.mode,
            "act": "bf16" if self.a16 else "fp8" if self.a8 else "fp4",
            "lb": int(lb),
        }
        path = AITER_CONFIGS.AITER_CONFIG_MEGA_MOE_TP_FILE
        row = None
        if self.sh8:
            # (the MXFP8 shared expert: its own rows, comm_mode "<mode>_sh8", first)
            row = nearest(
                tuned_rows(path, {**key, "comm_mode": self.mode + "_sh8"}, "tot"), tot
            )
        if row is None:
            row = nearest(tuned_rows(path, key, "tot"), tot)
        if row is None:
            return {}
        return {k: int(row[k]) for k in _TUNED_FIELDS if row.get(k, "") != ""}

    def _lb_mt_ok(self, mt: int) -> int:
        # LB row chunks of the largest batch fit the kernel's table: grow the tile if not
        tot = self.mmax * self.tp
        while mt < 6 and self.E + ceildiv(tot * self.K, 16 * mt) + 1 > NCHLB_MAX:
            mt += 1
        return mt

    def _sm_tuned(self, tot: int) -> dict:
        """(small-M) the tuned launch fields (mt, nc, ar2, nsk, xd; sm 0: the dynamic
        schedule) of the batch, else of the nearest tuned one above it (the largest beyond
        them; AITER_CONFIG_MEGA_MOE_TP_SM), else {}
        (the defaults)"""
        tu = self._smt.get(tot)
        if tu is None:
            tu = self._smt[tot] = self._sm_tuned_row(tot)
        return tu

    def _sm_tuned_row(self, tot: int) -> dict:
        key = {
            **device_key(self.device),
            "model_dim": self.H,
            "inter_dim": self.I,
            "experts": self.E,
            "topk": self.K,
            "tp": self.tp,
            "comm_mode": self.mode,
            "act": "bf16" if self.a16 else "fp8" if self.a8 else "fp4",
        }
        path = AITER_CONFIGS.AITER_CONFIG_MEGA_MOE_TP_SM_FILE
        row = None
        if self.comm_bf16:
            # (bf16 comm: the RAW bf16 rows, twice the fp8 LL bytes) its own rows first
            row = nearest(
                tuned_rows(path, {**key, "comm_mode": self.mode + "_bf16"}, "tot"),
                tot,
                clamp=True,
            )
        if row is None:
            row = nearest(tuned_rows(path, key, "tot"), tot, clamp=True)
        if row is None:
            return {}
        return {k: int(row[k]) for k in _SM_TUNED_FIELDS if row.get(k, "") != ""}

    def _sm_nsk0(self, tot: int) -> int:
        # (a16: 2 below 64 tokens, its LDS then takes the half blocks; 0: NSK)
        nsk = self._sm_tuned(tot).get("nsk")
        if nsk is None:
            nsk = 2 if self.a16 and tot < 64 else 0
        if self.sh8 and 0 < nsk < 4:
            # (the MXFP8 shared expert's loaders take the ring's slots in pairs: a ring of
            # 2 would leave them one slot)
            nsk = 0
        return 0 if nsk == NSK else nsk

    def _sm_xd0(self, tot: int) -> bool:
        # (a16: measured faster up to 64 tokens, its half blocks; slower from 128)
        xd = self._sm_tuned(tot).get("xd")
        return self.a16 and bool(tot <= 64 if xd is None else xd)

    def _sm_geo(self, tot: int):
        """(small-M) the kernel geometry (mt, nsk, xd) of a batch whose LDS fits: the tuned /
        default one, else (a16: the two terms' A buffers) with the intermediate straight to
        xg and / or a B ring of 2; None: no small-M kernel of this engine fits"""
        if tot not in self._smg:
            mt = self._sm_tuned(tot).get("mt")
            if mt is None:
                mt = 1 if tot <= 32 else 2 if tot <= 128 else 3
            mt = min(mt, SM_MT_MAX)  # (the split-K partial slots of xg, SM_PART_BYTES)
            nsk, xd = self._sm_nsk0(tot), self._sm_xd0(tot)
            cands = [(nsk, xd)]
            if self.a16:
                cands.append((nsk, True))
                if not self.sh8:  # (its loaders take the ring's slots in pairs)
                    cands += [(2, xd), (2, True)]
            geo = None
            for nsk_, xd_ in dict.fromkeys(cands):
                mt_ = self._fit_mt(mt, sm=True, nsk=nsk_, xd=xd_)
                if self._lds(mt_, sm=True, nsk=nsk_, xd=xd_) <= LDS_LIMIT:
                    geo = (mt_, nsk_, xd_)
                    break
            self._smg[tot] = geo
        return self._smg[tot]

    def _sm_mt(self, tot: int) -> int:
        return self._sm_geo(tot)[0]

    def _sm_nsk(self, tot: int) -> int:
        return self._sm_geo(tot)[1]

    def _sm_xd(self, tot: int) -> bool:
        return self._sm_geo(tot)[2]

    def sm_ok(self, m: int) -> bool:
        """a small-M kernel runs m local tokens (its LDS and unit lists fit)"""
        tot = m * self.tp
        return 0 < m <= self.mmax and tot <= self.dyn_max and self._sm_fits(tot)

    def _sm_nc(self, tot: int) -> int:
        # few tokens: a smaller persistent grid (measured faster: the HBM stays saturated
        # and the per-launch sync / all-gather counting has fewer participants); 0: all CUs
        nc = self._sm_tuned(tot).get("nc")
        if nc is None:
            n = SMNC
            nc = n[0] if tot <= 8 else n[1] if tot <= 16 else n[2] if tot <= 32 else 0
        return 0 if nc <= 0 or nc >= self.n_cta else nc

    def _sm_alq(self, tot: int) -> bool:
        # (ar small-M) every rank quantizes all its replicated rows locally: no input
        # all-gather over xGMI. AITER_MEGAMOE_TP_ALQ: 1 on, 0 off, else a16 from 64 tokens
        # (measured: a16 from 64 tokens 3-8 us faster; fewer tokens ~1 us slower)
        if not self.ar or tot > self.agr * (self._sm_nc(tot) or self.n_cta):
            return False
        env = os.environ.get("AITER_MEGAMOE_TP_ALQ", "")
        if env in ("0", "1"):
            return env == "1"
        return self.a16 and tot >= 64

    def _sm_ar2(self, tot: int) -> bool:
        if not self.ar:
            return False
        tu = self._sm_tuned(tot)
        if "ar2" in tu:
            return bool(tu["ar2"])
        return tot >= AR2_MIN

    def _sm_fits(self, tot: int) -> bool:
        # small-M: every CTA's G1 unit records fit its unit list (UL_MAX). The row chunks
        # of tot tokens: at most one partial chunk per routed expert plus the full ones;
        # q = blocks // CTAs: from SM_QC on q contiguous blocks per CTA, one record per
        # row chunk they span (+ the remainder block), else rounds (q + 1 records). And
        # the kernel's LDS (_sm_geo: the smallest row tile's too, e.g. many routes' lists)
        if self._sm_geo(tot) is None:
            return False
        routes = tot * self.K
        nch = min(self.E, routes) + ceildiv(routes, 16 * self._sm_mt(tot)) + 1
        ks2 = self.I // 128
        q = nch * ks2 // (self._sm_nc(tot) or self.n_cta)
        n = (q + ks2 - 1) // ks2 + 2 if q >= SM_QC else q + 1
        return n <= UL_MAX

    def _lb_ok(self, tot: int) -> bool:
        return bool(self.lb_min) and tot >= self.lb_min

    def config(self, m: int) -> LaunchCfg:
        cfg = self._cfgs.get(m)
        if cfg is None:
            tot = m * self.tp
            fp8 = not self.comm_bf16
            # (the MXFP8 shared expert / bf16 activations: only small-M runs them, whatever
            # AITER_MEGAMOE_TP_SMALLM / _SM_BF16, lb_min or a tuned row's sm 0 say)
            only = self.sh8 or self.a16
            sm = (
                tot <= self.dyn_max
                and self._sm_fits(tot)
                and (
                    only
                    or (
                        tot >= self.sm_min
                        # (an explicit lb_min keeps its batches on the LB schedule)
                        and not ("min" in self._lb_set and self._lb_ok(tot))
                        and (fp8 or self.sm_b16)
                        # (a tuned batch measured faster on the dynamic schedule: sm 0)
                        and bool(self._sm_tuned(tot).get("sm", 1))
                    )
                )
            )
            if sm:
                cfg = LaunchCfg(
                    self._sm_mt(tot),
                    ll=True,
                    llr=True,
                    sm=True,
                    # the one-shot all-reduce sends tp x the RS bytes: xGMI bound from
                    # AR2_MIN tokens on
                    ar2=self._sm_ar2(tot),
                    nc=self._sm_nc(tot),
                    nsk=self._sm_nsk(tot),
                    xd=self._sm_xd(tot),
                    alq=self._sm_alq(tot),
                )
                # (two-shot all-reduce: CTA b waits for the y flags of local row b; a grid
                # smaller than the local rows would leave rows unwaited: every CU then)
                if cfg.ar2 and m > (cfg.nc or self.n_cta):
                    cfg = dataclasses.replace(cfg, nc=0, ar2=m <= self.n_cta)
                # (ar small-M: every row quantized by this rank's CTAs, agr rows each)
                assert not cfg.alq or tot <= self.agr * (cfg.nc or self.n_cta)
            elif self.sh8 and not self._lb_ok(tot):
                # (the MXFP8 shared expert's loaders: small-M, LB and big-M)
                raise ValueError(
                    f"MXFP8 shared expert: {tot} tokens are beyond the small-M schedule "
                    f"(<= {DYN_MAX} tokens); larger batches run the big-M kernel "
                    "(MegaMoeTP with bigm_min_tokens unset or <= the small-M limit)"
                )
            elif self.a16:
                raise ValueError(
                    f'act_dtype="bf16": {tot} tokens are beyond the small-M schedule '
                    f"(<= {DYN_MAX} tokens, its kernel within the LDS)"
                )
            elif self._lb_ok(tot):
                cfg = self._lb_config(tot)
            elif tot <= self.dyn_max:
                tu = self._tuned(False, tot)
                cfg = LaunchCfg(
                    self._fit_mt(
                        tu.get("mt", 1 if tot <= 32 else 2 if tot <= 64 else 3)
                    ),
                    # LL packets carry FP8 rows only (the tuned rows are fp8-comm tunings)
                    ll=fp8 and bool(tu.get("ll", tot <= 256)),
                    llr=fp8 and bool(tu.get("llr", tot <= 128)),
                    ag8=self.ar and bool(self.ag_auto) and tot >= self.ag_auto,
                )
            else:
                raise ValueError(
                    f'act_dtype="fp8": {tot} tokens are beyond the dynamic schedule'
                )
            self._cfgs[m] = cfg
        return cfg

    def tail_config(self, m: int) -> LaunchCfg:
        """The launch config of a fused-tail forward (the tail runs on the LB schedule: a
        small-M batch the LB schedule takes runs it there)"""
        cfg = self.config(m)
        # (not the MXFP8 shared expert: the LB schedule has no W8 loaders -> tail_ok False)
        if cfg.sm and self._lb_ok(m * self.tp) and not self.sh8:
            cfg = self._tail_cfgs.get(m)
            if cfg is None:
                cfg = self._tail_cfgs[m] = self._lb_config(m * self.tp)
        return cfg

    def _lb_config(self, tot: int) -> LaunchCfg:
        tu = self._tuned(True, tot)
        small = tot <= self.lb_small_max
        # an explicit config field, else the tuned one, else the default
        if ("mt_small" if small else "mt") in self._lb_set:
            tu.pop("mt", None)
        if "npp" in self._lb_set and not small:
            tu.pop("npp", None)
        if "q" in self._lb_set:
            tu.pop("q", None)
        mt = next((n for t, n in self.lb_mt_table if tot <= t), self.lb_mt)
        lp = tu.get("lp", 0 if tot <= LB_PF_MAX else 3)
        q = tu.get("q", 0)
        return LaunchCfg(
            self._fit_mt(
                self._lb_mt_ok(tu.get("mt", self.lb_mt_small if small else mt)),
                lb=True,
            ),
            npp=self._fit_npp(tu.get("npp", 2 if small else self.lb_npp)),
            ag8=self.ar and bool(self.ag_auto) and tot >= self.ag_auto,
            lb=True,
            # (the MXFP8 shared expert's GEMM2 has no cross-unit prefetch)
            pf=not self.sh8 and bool(tu.get("pf", tot <= LB_PF_MAX)),
            lp=lp if self.I // 128 % max(lp, 1) == 0 else 0,
            q=q if q in self._lb_q_valid else 0,
        )

    def _arll(self, cfg: LaunchCfg) -> bool:
        return self.ar and cfg.ll and cfg.llr and not cfg.ar2

    def _ag8(self, cfg: LaunchCfg) -> bool:
        return self.ar and (self.ag_fp8 or cfg.ag8) and not self._arll(cfg)

    def _key(self, cfg: LaunchCfg):
        return (cfg, self.tn_eps, self.tn_gemma, self.tn_local) if cfg.tn else cfg

    def _launcher(self, cfg: LaunchCfg):
        fn = self._launchers.get(self._key(cfg))
        if fn is None:
            rch, nch = self._chunks(cfg.mt, lb=cfg.lb)
            fn = compile_mega_moe_tp(
                H=self.H,
                I=self.I,
                TOPK=self.K,
                MT=cfg.mt,
                TMAX=self.mmax * self.tp,
                E=self.E,
                act=self.activation,
                situ_beta=self.situ[0],
                situ_linear_beta=self.situ[1],
                swiglu_limit=self.swiglu_limit,
                route_fp8=cfg.ll and cfg.llr,
                agr=self.agr,
                tp=self.tp,
                ar=self.ar,
                nab=self._nab(cfg.mt, lb=cfg.lb, sm=cfg.sm, nsk=cfg.nsk, xd=cfg.xd),
                npp=cfg.npp,
                ll_rs=cfg.ll,
                ll_route=cfg.ll and cfg.llr,
                comm_bf16=self.comm_bf16,
                ag8=self._ag8(cfg),
                rch=rch,
                nch=nch,
                a8=self.a8,
                a16=self.a16,
                lb=cfg.lb,
                lbq=(cfg.q or self.lb_q) if cfg.lb else 1,
                tn=cfg.tn,
                tn_eps=self.tn_eps,
                tn_gemma=self.tn_gemma,
                tn_local=self.tn_local,
                lbpf=cfg.pf,
                lbp=cfg.lp,
                sm=cfg.sm,
                ar2=cfg.ar2,
                nsk=cfg.nsk,
                xd=cfg.xd,
                alq=cfg.alq,
                sh8=self.sh8,
            )
            self._launchers[self._key(cfg)] = fn
        return fn

    def _local_tokens(
        self, x, topk_weights, topk_ids, limit: int = 0, uneven: bool = False
    ) -> int:
        """forward's input checks -> its local token count (limit: the largest, default
        max_local_tokens; uneven: ar batches need not be a multiple of tp, their local
        count rounded up)"""
        rows = int(x.shape[0]) if x.dim() == 2 else -1
        for name, t in (
            ("x", x),
            ("topk_weights", topk_weights),
            ("topk_ids", topk_ids),
        ):
            if t.device != self.device:
                raise ValueError(f"{name} is on {t.device}, the layer on {self.device}")
        if x.dim() != 2 or x.shape[1] != self.H or x.dtype != torch.bfloat16:
            raise ValueError(
                f"x: need bf16 [tokens, {self.H}], got {x.dtype} {tuple(x.shape)}"
            )
        want = (rows, self.K)
        if tuple(topk_ids.shape) != want or tuple(topk_weights.shape) != want:
            raise ValueError(
                f"topk_ids / topk_weights: need {list(want)}, got "
                f"{list(topk_ids.shape)} / {list(topk_weights.shape)}"
            )
        if topk_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"topk_ids: need int32 (or int64), got {topk_ids.dtype}")
        if not topk_weights.is_floating_point():
            raise ValueError(f"topk_weights: need float32, got {topk_weights.dtype}")
        m = rows
        if self.ar:
            if m % self.tp and not uneven:
                raise ValueError(
                    f"{self.mode}: {m} tokens are not a multiple of tp={self.tp}"
                )
            m = ceildiv(m, self.tp)
        limit = limit or self.mmax
        if m > limit:
            raise ValueError(f"{m} local tokens exceed max_local_tokens {limit}")
        if (
            self.check
            and dist.is_initialized()
            and not torch.cuda.is_current_stream_capturing()
        ):
            self._check_replicas(m, x, topk_weights, topk_ids)
        return m

    def _check_replicas(self, m, x, topk_weights, topk_ids) -> None:
        if self.ar:
            fp = [
                float(t.double().sum())
                for t in (x, topk_weights, topk_ids, (x.float() * x.float()).sum(1))
            ]
        else:
            fp = []
        got = [None] * self.tp
        dist.all_gather_object(got, (m, fp), group=self.arena.group)
        if len({g[0] for g in got}) > 1:
            raise ValueError(
                f"{self.mode}: local token counts differ across ranks: "
                f"{[g[0] for g in got]}"
            )
        if self.ar and any(g[1] != fp for g in got):
            raise ValueError(
                f"{self.mode}: x / topk_ids / topk_weights must be the same on every "
                "rank (replicated input)"
            )

    def prepare(
        self, local_tokens, tail: bool = False, tail_bf16: bool = False, warmup=True
    ) -> None:
        """Collective: compile and arm the launch configs of these local token counts
        (and their fused-tail variants), then (warmup) run each once eagerly and check
        every rank's watchdog: on a timeout reset() and retry once, else raise."""
        runs = []
        for m in sorted({int(m) for m in local_tokens if 0 < m <= self.mmax}):
            cfg = self.config(m)
            self._arm(cfg, m)
            runs.append((m, 0))
            if self.tail_ok(m):
                for on, tn in ((tail, 1), (tail_bf16, 2)):
                    if on:
                        self._arm(dataclasses.replace(self.tail_config(m), tn=tn), m)
                        runs.append((m, tn))
        if not warmup:
            return
        from aiter.aot.flydsl.call_warm_up import _enabled

        if _enabled():
            self._arm_all(tail, tail_bf16)
        for attempt in range(2):
            for m, tn in runs:
                self._warmup(m, tn)
            torch.cuda.synchronize(self.device)
            errs = [None] * self.tp
            dist.all_gather_object(errs, self.poll_errors(), group=self.arena.group)
            if not any(errs):
                return
            self.reset()
        raise RuntimeError(f"MegaMoeTP.prepare: warmup launches timed out ({errs})")

    def _arm_all(self, tail, tail_bf16):
        # A distinct tuned row can lie strictly between two captured counts.
        # Pick one local count per key. Only the requested counts execute
        # warm-up forwards or participate in watchdog validation.
        representatives = {}
        for m in self._warm_counts:
            try:
                cfg = self.config(m)
            except ValueError:
                # Capacity can include unservable counts (e.g. bf16 beyond
                # small-M). Explicit prepare requests are checked above.
                continue
            representatives.setdefault(cfg, m)
            if (tail or tail_bf16) and self.tail_ok(m):
                for on, tn in ((tail, 1), (tail_bf16, 2)):
                    if on:
                        cfg = dataclasses.replace(self.tail_config(m), tn=tn)
                        representatives.setdefault(cfg, m)
        pending = [
            (cfg, m)
            for cfg, m in representatives.items()
            if self._key(cfg) not in self._armed
        ]
        from aiter.aot.flydsl import call_warm_up

        # Optional configs: compile them all, then one collective that every
        # rank reaches whether or not a compile failed. A config is armed
        # only where it compiled on every rank, so a later lazy _arm (one
        # barrier each) stays symmetric; a failed one compiles at first use.
        failed = []
        for index, (cfg, m) in enumerate(pending):
            try:
                self._compile(cfg, m)
            except Exception:  # noqa: BLE001  logged; first use retries it
                failed.append(index)
                if call_warm_up._first("mega_moe_tp_arm", self._key(cfg)):
                    logger.warning(
                        f"MegaMoeTP: preloading launch config {cfg} failed; "
                        "it compiles at first use",
                        exc_info=True,
                    )
        torch.cuda.synchronize(self.device)
        got = [None] * self.tp
        dist.all_gather_object(got, failed, group=self.arena.group)
        bad = {index for ranks in got for index in ranks}
        if bad and call_warm_up.strict():
            raise RuntimeError(
                f"MegaMoeTP: {len(bad)} launch config(s) failed to preload "
                f"under {call_warm_up.STRICT_ENV}=1"
            )
        for index, (cfg, _) in enumerate(pending):
            if index not in bad:
                self._armed.add(self._key(cfg))

    def _warmup(self, m: int, tn: int = 0) -> None:
        rows = m * self.tp if self.ar else m
        dev = self.device
        x = torch.zeros((rows, self.H), dtype=torch.bfloat16, device=dev)
        ids = torch.arange(rows * self.K, dtype=torch.int32, device=dev) % self.E
        w = torch.full((rows, self.K), 1.0 / self.K, device=dev)
        tail = None
        if tn:
            res = torch.zeros((m, self.H), dtype=torch.bfloat16, device=dev)
            nw = torch.zeros(self.H, dtype=torch.bfloat16, device=dev)
            tail = (res, res, nw)
        self.forward(x, w, ids.view(rows, self.K), tail=tail, bf16=tn == 2)

    def tail_ok(self, m: int) -> bool:
        return (
            self.mode == "ag_rs"
            and 0 < m <= min(TN_MAX, self.mmax)
            and self.tail_config(m).lb
        )

    def _arm(self, cfg: LaunchCfg, m: int = 0) -> None:
        if self._key(cfg) in self._armed:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"MegaMoeTP: launch config {cfg} first used inside CUDA graph "
                "capture; call prepare(local_tokens) (or run it eagerly) first"
            )
        self._compile(cfg, m)
        torch.cuda.synchronize(self.device)
        self.arena.barrier()
        self._armed.add(self._key(cfg))

    def _compile(self, cfg: LaunchCfg, m: int = 0) -> None:
        """Compile ``cfg``'s launcher on this rank (no launch, no collective)."""
        fn = self._launcher(cfg)
        m = m or next(m for m, c in self._cfgs.items() if c == cfg)
        args = self._launch_args(m, cfg, self.y, None, None, None)
        with preload_launches():
            _run_compiled(fn, *args, torch.cuda.current_stream())

    def _launch_args(self, m, cfg, y, x, ids, tw, tail=None):
        peers = [int(b) for b in self.arena.base_ptrs] + [0] * (MAX_TP - self.tp)

        def ptr(t):
            return 0 if t is None else t.data_ptr()

        return (
            self.w1.data_ptr(),
            self.w1s.data_ptr(),
            self.w2.data_ptr(),
            self.w2s.data_ptr(),
            *((t.data_ptr() for t in self.wsh) if self.sh8 else (0, 0, 0, 0)),
            ptr(x),
            ptr(ids),
            ptr(tw),
            y.data_ptr(),
            self.routes.data_ptr(),
            self.proutes.data_ptr(),
            self.ctrl.data_ptr(),
            *peers,
            self._x.offset,
            self._xs.offset,
            self._ids.offset,
            self._w.offset,
            self._recv.offset,
            self._flag.offset,
            self._yall.offset,
            self.rank,
            self.tp,
            m,
            self.mmax,
            self.xg.data_ptr(),
            *(ptr(t) for t in (tail or (None, None, None))),
            self._qall.offset,
            self._sall.offset,
            cfg.nc or self.n_cta,
        )

    def _check_out(self, out, rows: int) -> None:
        if out is not None and (
            tuple(out.shape) != (rows, self.H)
            or out.dtype != torch.bfloat16
            or out.device != self.device
            or not out.is_contiguous()
        ):
            raise ValueError(f"out: need a contiguous bf16 [{rows}, {self.H}]")

    def _check_tail(self, tail, m: int) -> None:
        res_in, res_out, nw = tail
        for t, shp in ((res_in, (m, self.H)), (res_out, (m, self.H)), (nw, (self.H,))):
            if (
                tuple(t.shape) != shp
                or t.dtype != torch.bfloat16
                or t.device != self.device
                or not t.is_contiguous()
            ):
                raise ValueError(f"tail: need contiguous bf16 {shp} on {self.device}")

    def forward(
        self,
        x_local: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        out: torch.Tensor | None = None,
        tail=None,
        bf16: bool = False,
    ):
        m = self._local_tokens(x_local, topk_weights, topk_ids)
        rows = m * self.tp if self.ar else m
        self._check_out(out, rows)
        if m == 0:
            return x_local.new_empty((0, self.H)) if out is None else out
        x = x_local.contiguous()
        ids = topk_ids.to(torch.int32).contiguous()
        tw = topk_weights.to(torch.float32).contiguous()
        cfg = self.config(m)
        if tail is not None:
            if not self.tail_ok(m):
                raise ValueError(
                    "tail: ag_rs, the LB schedule, at most TN_MAX local tokens"
                    + (
                        " (no fused tail with the MXFP8 shared expert)"
                        if self.sh8
                        else ""
                    )
                )
            self._check_tail(tail, m)
            cfg = dataclasses.replace(self.tail_config(m), tn=2 if bf16 else 1)
        local_y = not self.ar or self._arll(cfg) or self._ag8(cfg)
        y = out if out is not None and local_y else self.y
        tptr = tuple(t.data_ptr() for t in tail) if tail is not None else ()
        key = (m, x.data_ptr(), ids.data_ptr(), tw.data_ptr(), y.data_ptr(), cfg, tptr)
        if self._args[0] != key:
            args = self._launch_args(m, cfg, y, x, ids, tw, tail)
            self._args = (key, (args, x, ids, tw))
        self._arm(cfg, m)
        _run_compiled(
            self._launcher(cfg), *self._args[1][0], torch.cuda.current_stream()
        )
        if self.check and not torch.cuda.is_current_stream_capturing():
            self.check_errors()
        if not local_y:
            y = self._yall.local[:rows]
            return y if out is None else out.copy_(y)
        y = y[:rows] if out is None else out
        if tail is not None:
            T_ = m * self.tp
            qall = self._qall.local
            q = qall[: T_ * self.H].view(T_, self.H)
            if bf16:
                b0 = self.mmax * self.tp * self.H
                b = (
                    qall[b0 : b0 + 2 * T_ * self.H]
                    .view(torch.bfloat16)
                    .view(T_, self.H)
                )
                return y, q, self._sall.local[:T_], b
            return y, q, self._sall.local[:T_]
        return y

    __call__ = forward

    def clear_errors(self) -> None:
        self.ctrl[CTRL_ERR] = 0

    def poll_errors(self) -> int:
        return int(self.ctrl[CTRL_ERR].item())

    def error_flag(self) -> torch.Tensor:
        """The sticky watchdog bits as a 1-element device tensor (no sync)."""
        return self.ctrl[CTRL_ERR : CTRL_ERR + 1]

    def check_errors(self) -> None:
        err = self.poll_errors()
        if err:
            self.clear_errors()
            what = [n for b, n in _ERR_NAMES if err & b]
            raise RuntimeError(
                f"MegaMoeTP rank {self.rank}: a wait inside the kernel timed out "
                f"({'|'.join(what)}); the output is invalid. Ranks out of step "
                "(different call counts or local token counts) need reset()."
            )

    def reset(self) -> None:
        torch.cuda.synchronize(self.device)
        self.arena.barrier()
        self.arena.storage.zero_()
        self.ctrl.zero_()
        self.routes.zero_()
        self.proutes.zero_()
        torch.cuda.synchronize(self.device)
        self.arena.barrier()
