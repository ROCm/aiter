# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host side: compiled launchers (one per builder, device and key), MORI symmetric
buffers, and ``ExtendRuntime``, the main path or the hybrid path of one rank.
"""

import functools
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from ..tensor_shim import _run_compiled, current_stream_arg
from . import comm
from .mega import OOB_OFFSET, mega_grid

# Producer workgroups of the mega kernel and the units GEMM2 lags GEMM1 by. On
# DeepSeek-V4-Flash (8x MI300X, cold weights, large_M) 32 producers are 3-5% faster at
# 512 tokens per rank and 2-4% slower at 8192 and all-to-one; lag 1 or 3 is within 1.5%
# of 2.
PRODUCERS, LAG = 16, 2
# The hybrid path, by the GPU's CUs: an expert's tail (past its full 256s) of more than
# tail_min rows runs as one large_M task, a shorter one as main tasks; tail_min of an
# expert below 256 rows, of one past them. MI308X (EP4): with the main tasks' row
# variants every 16 rows, main tasks are the cheaper split up to 192 rows: experts of
# 168 / 192 rows (DeepSeek-V4-Flash, uniform routing) run 6.6% / 2.5% faster than as
# one large_M task, DeepSeek-V4.1-Flash's of 192 rows 1.4-1.9% (both ABBA, 4 runs);
# the extend steps of DeepSeek-V4.1-Flash (random-token routing) and -V4-Flash
# (uniform) 0.6-0.8% faster on average than with 160, and 128 / 224 slower than 192
# (single runs). MI300X's tail_min past 256 rows (128) runs DeepSeek-V4-Flash's
# experts of about 384 rows 3% slower here (single runs). MI300X (EP4
# DeepSeek-V4-Flash, every expert at the same rows): a large_M task costs about 5.9 +
# 4.1 rows / 128 us of the GPU, a main task 9.0 at 128 rows; past full 256s, a tail of
# 144 / 160 rows runs 10% slower than large_M as two main tasks, 1.5% as one large_M
# task, while an expert of 144 / 160 rows runs 2-4% faster as two main tasks.
HYBRID_TAIL_MIN = {80: (192, 192), 304: (160, 128)}
# The GPUs (CUs) whose hybrid main tasks cache W from big_tokens on, as the main path's
# do. MI300X (EP4 DeepSeek-V4-Flash, 384 rows per expert: a large_M and a main task
# each): the main task's uncached W reads go to memory again (the L2's read requests to
# memory 7.0e7, large_M's 3.8e7, cached 6.2e7); 3.6% slower than large_M, cached 1.2%.
# MI308X (EP4 DeepSeek-V4.1-Flash, ABBA): cached, every expert at 288 / 320 / 384 rows
# runs 2-3% faster, but the recorded distributions do not gain (7 extend steps:
# LongBench-v2 +0.2%, random-token +0.6%), so not there.
HYBRID_CACHE_W = (304,)
KINDS = ("main", "hybrid")


@functools.cache
def launcher(builder, device, **key):
    """``builder(**key)``, one per device: a compiled launcher runs on one device."""
    return builder(**key)


@functools.lru_cache(maxsize=4096)
def _pointer(address):
    """The fx.Pointer launch argument of a device address: about 1 us to build (a call
    passes about 50), so built once per address."""
    return flyc.from_c_void_p(fx.Int32, address)


def launch(fn, *args, pointers=False):
    """Launch ``fn`` on the current stream; a tensor goes in as its address (``pointers``:
    as an ``fx.Pointer``), None as 0."""

    def arg(a):
        if isinstance(a, torch.Tensor):
            return _pointer(a.data_ptr()) if pointers else a.data_ptr()
        return 0 if a is None else a

    _run_compiled(fn, *map(arg, args), current_stream_arg())


def launch_named(fn, values):
    """Launch ``fn`` with its ``arg_names`` looked up in ``values`` (tensors as
    pointers)."""
    launch(fn, *[values[n] for n in fn.arg_names], pointers=True)


def symmetric(shape, dtype):
    """A zeroed tensor in the MORI symmetric heap (collective)."""
    from mori.shmem import mori_shmem_create_tensor

    t = mori_shmem_create_tensor(shape, dtype)
    t.zero_()
    return t


def peer_table(t, rank, world_size):
    """int64 [world_size]: every rank's address of the symmetric tensor ``t``."""
    import mori.shmem as ms

    return torch.tensor(
        [ms.shmem_ptr_p2p(t.data_ptr(), rank, p) for p in range(world_size)],
        dtype=torch.int64,
        device=t.device,
    )


def barrier_all():
    """Every rank's symmetric allocations done (before their peer tables are read)."""
    import mori.shmem as ms

    torch.cuda.synchronize()
    ms.shmem_barrier_all()


@dataclass(frozen=True)
class Layer:
    """One rank's MoE layer: ``mtpr`` max_tok_per_rank, ``swiglu_limit`` 0 for none,
    ``cus`` / ``xcds`` the GPU's; ``a1_token``: x quantized with one scale per token
    (else per 1x128); ``fp8w``: fp8 W with f32 per-channel scales (else a8w4's fd2);
    ``post_norm``: GEMM2 stores route rows, which ``post_norm.py`` combines."""

    rank: int
    world_size: int
    model_dim: int
    inter_dim: int
    experts: int
    topk: int
    mtpr: int
    swiglu_limit: float
    cus: int
    xcds: int
    a1_token: bool = False
    fp8w: bool = False
    post_norm: bool = False

    @property
    def e_local(self):
        return self.experts // self.world_size

    @property
    def x_groups(self):
        """x scales per token."""
        return 1 if self.a1_token else self.model_dim // 128

    @property
    def token_shift(self):
        """Bits of a token of this rank (max_tok_per_rank up to a power of two)."""
        return max((self.mtpr - 1).bit_length(), 1)


class RowBuffers:
    """The extend paths' big buffers, shared by an instance's main and hybrid paths (a
    call runs one path, between a count exchange and a finish barrier all ranks enter):
    in the MORI heap the receive rows (fp8 x, scales, down ids, route weights) and the
    bf16 output; in device memory fp8 x, GEMM1's fp8 output and its scales;
    ``x_groups``: x scales per row; ``route_rows``: bf16 route rows [route_rows, H] in
    the MORI heap (the post-GEMM2 RMSNorm's; 0: none). Collective.
    """

    def __init__(self, rows, tokens, model_dim, inter_dim, x_groups, route_rows=0):
        H, I = model_dim, inter_dim
        self.rows, self.tokens, self.groups = rows, tokens, I // 128
        self.x_groups = x_groups
        self.recv_a = symmetric((rows, H), torch.uint8)
        self.recv_scale = symmetric((rows, x_groups), torch.float32)
        self.down_ids = symmetric((rows,), torch.int32)
        self.recv_w = symmetric((rows,), torch.float32)
        self.out = symmetric((tokens, H), torch.bfloat16)
        self.route_rows = None
        if route_rows:
            self.route_rows = symmetric((route_rows, H), torch.bfloat16)
        dev = self.out.device
        self.x8 = torch.empty((tokens, H), dtype=torch.uint8, device=dev)
        self.xs = torch.empty((tokens, x_groups), dtype=torch.float32, device=dev)
        self.a2 = torch.empty((rows, I), dtype=torch.uint8, device=dev)
        self.a2_scale = torch.empty(rows * self.groups, dtype=torch.float32, device=dev)

    def take(self, rows, tokens):
        """Views of the first ``rows`` receive rows and ``tokens`` output rows."""
        if rows > self.rows or tokens > self.tokens:
            raise ValueError(
                f"{rows} receive rows / {tokens} tokens: the shared buffers hold "
                f"{self.rows} / {self.tokens}"
            )
        return {
            "recv_a": self.recv_a[:rows],
            "recv_scale": self.recv_scale[:rows],
            "down_ids": self.down_ids[:rows],
            "recv_w": self.recv_w[:rows],
            "out": self.out[:tokens],
            "route_rows": self.route_rows,
            "x8": self.x8[:tokens],
            "xs": self.xs[:tokens],
            "a2": self.a2[:rows],
            "a2_scale": self.a2_scale[: rows * self.groups].view(rows, self.groups),
        }


class ExtendRuntime:
    """The main path or the hybrid path (``kind``, one of KINDS) of one rank: quant,
    prep, plan, the mega kernel and finish per call on the current stream; ``rows``: a
    ``RowBuffers`` shared with the other path. Construction is collective."""

    @staticmethod
    def block_m(kind):
        from .main import BLOCK_M

        assert kind in KINDS, kind
        return BLOCK_M

    @staticmethod
    def check_capacity(layer, kind):
        """-> the worst-case receive rows (every route to this rank, plus a partial
        block per expert); refuses rows past send_info's row field or routes past the
        plan."""
        bm = ExtendRuntime.block_m(kind)
        tcap = 1 << layer.token_shift
        rows = layer.world_size * tcap * layer.topk + layer.e_local * bm
        s_cap = -(-rows // bm) * bm
        bits = comm.row_bits(layer.experts, wide=True)
        if s_cap > 1 << bits:
            raise ValueError(
                f"max_tok_per_rank={layer.mtpr}: the worst-case receive buffer of "
                f"{s_cap} rows exceeds send_info's {bits}-bit row field"
            )
        slice_routes = comm.PLAN_THREADS * comm.SLICE_PER_THREAD
        if tcap * layer.topk > PRODUCERS * 8 * slice_routes:
            raise ValueError(
                f"max_tok_per_rank={layer.mtpr}: too many routes per plan slice"
            )
        return s_cap

    def __init__(self, layer, kind, rows):
        L, H, I = layer, layer.model_dim, layer.inter_dim
        self.layer, self.kind = L, kind
        hybrid = kind == "hybrid"
        bm = self.block_m(kind)
        self.tcap = tcap = 1 << L.token_shift
        self.s_cap = S = self.check_capacity(L, kind)
        self.nblk = S // bm
        # a hybrid task list entry: first block * 2 + large below the local expert
        assert not hybrid or 2 * self.nblk <= 1 << comm.TASK_EXPERT_SHIFT, self.nblk
        # Rows or a2 past one descriptor's i32 offsets or send_info's row field: the
        # kernels address them per block and the plan packs wide rows.
        self.wide = S > 1 << comm.ROW_BITS or S * max(H, I) >= OOB_OFFSET
        o = comm.layout(L.e_local, L.world_size)
        assert rows.x_groups == L.x_groups, (rows.x_groups, L.x_groups)
        shared = rows.take(S, tcap)
        self.ws = symmetric((o["ARRIVED"] + self.nblk,), torch.int32)
        barrier_all()
        self.out, self.x8, self.xs = shared["out"], shared["x8"], shared["xs"]
        self.route_rows = shared["route_rows"]
        assert not L.post_norm or self.route_rows.shape[0] >= tcap * L.topk
        peers = {n: shared[n] for n in ("recv_a", "recv_scale", "down_ids", "recv_w")}
        # GEMM2 writes to out, or with post_norm to the route rows
        dst = self.route_rows if L.post_norm else self.out
        tab = {
            n: peer_table(t, L.rank, L.world_size)
            for n, t in {**peers, "ws": self.ws, "out": dst}.items()
        }
        dev = self.ws.device

        def zeros(n):
            return torch.zeros(n, dtype=torch.int32, device=dev)

        routes = tcap * L.topk
        # the kernels' arguments of every call, by name
        self.args = {
            "pRecvA": peers["recv_a"],
            "pRecvScale": peers["recv_scale"],
            "pDownIds": peers["down_ids"],
            "pRecvW": peers["recv_w"],
            "pA2": shared["a2"],
            "pA2Scale": shared["a2_scale"],
            "pOutTable": tab["out"],
            "pPeerA": tab["recv_a"],
            "pPeerScale": tab["recv_scale"],
            "pPeerIds": tab["down_ids"],
            "pPeerW": tab["recv_w"],
            "pPeerWs": tab["ws"],
            "pWs": self.ws,
            # hybrid: also the queues' task ends and the task list
            "pSched": zeros(comm.SCHED_EXPECTED + (4 if hybrid else 3) * self.nblk),
            "pNumValid": zeros(1),
            "pExpertIds": zeros(self.nblk),
            "pGuIds": zeros(S),
            "pSendRoute": zeros(routes),
            "pSendInfo": zeros(routes),
            "pRouteIdx": zeros(routes),
            "pPlan": zeros(o["PLAN_TASK_INTS" if hybrid else "PLAN_INTS"]),
            "pCalls": zeros(1),
            "me": L.rank,
            "num_blocks": self.nblk,
            "s_cap": S,
            "num_slices": PRODUCERS * 8,
            # the hybrid path's prep: main tasks only (per call)
            "main_only": 0,
        }
        if hybrid:
            # the large tasks' A scales, transposed block by block from recv_scale (per
            # token: read from recv_scale, unused), and their a2 scales [I/128, rows],
            # beside the main tasks' [rows, I/128] in pA2Scale
            scale_t = torch.empty(
                (1,) if L.a1_token else (H // 128, S), dtype=torch.float32, device=dev
            )
            self.args["pRecvScaleT"] = scale_t
            a2s_t = torch.empty((I // 128, S), dtype=torch.float32, device=dev)
            self.args["pA2ScaleT"] = a2s_t
        d, npes, e_local = dev.index, L.world_size, L.e_local
        ep = {"E_LOCAL": e_local, "NPES": npes}
        tasks = {"tail_min": HYBRID_TAIL_MIN[L.cus]} if hybrid else {}
        self.quant_k = launcher(comm.mega_quant_kernel, d, H=H, per_token=L.a1_token)
        self.prep_k = launcher(comm.compile_ep_prep, d, **ep, block_m=bm, **tasks)
        self.plan_k = launcher(
            comm.compile_ep_plan,
            d,
            **ep,
            block_m=bm,
            wide=self.wide,
            **({"tasks": True} if hybrid else {}),
        )
        self.finish_k = launcher(comm.mega_finish_kernel, d, **ep)
        key = {
            "H": H,
            "I": I,
            "topk": L.topk,
            "e_local": e_local,
            "token_shift": L.token_shift,
            "producers": PRODUCERS,
            "lag": LAG,
            "xcds": L.xcds,
            "npes": npes,
            "swiglu_limit": float(L.swiglu_limit),
            "wide": self.wide,
            "a1_token": L.a1_token,
            "fp8w": L.fp8w,
            "route_out": L.post_norm,
        }
        if hybrid:
            from . import hybrid as engine
        else:
            from . import main as engine
        self.mega_k = self.mega_big_k = launcher(engine.build_kernel, d, **key)
        # main (and the hybrid path's main tasks on HYBRID_CACHE_W): from BLOCK_M *
        # E_LOCAL / 8 tokens (an expert's rows span several blocks, which re-read its W)
        # cache gemm1's W, and gemm2's with cache modifier 1.
        self.big_tokens = bm * e_local // 8
        if kind == "main" or (hybrid and L.cus in HYBRID_CACHE_W):
            self.mega_big_k = launcher(engine.build_kernel, d, **key, bcm1=0, bcm2=1)
        # persistent: about one workgroup per CU
        self.grid = min(L.cus, mega_grid(H, I, S, bm, PRODUCERS))

    def forward(self, x, ids, wts, W, x_scale=None, main_only=False, norm=None):
        """x bf16 [T, H] (or fp8 with ``x_scale``, [T, x_groups]), ids int32 / wts f32
        [T, topk] -> bf16 [T, H], a view of the output buffer (valid until the next
        call); ``main_only``: the hybrid path runs main tasks only; ``norm``: the
        post-GEMM2 RMSNorm's (weight, eps, zero_centered), with ``post_norm``."""
        L, T, H = self.layer, x.shape[0], self.layer.model_dim
        quant = x_scale is None
        if quant:
            x8, xs = self.x8[:T], self.xs[:T]
        else:
            x8, xs = x.contiguous().view(torch.uint8), x_scale.contiguous()
        out = self.out[:T]
        # out zeroed: peers add into it only after this rank's prep signalled
        if T:
            # a wave per (token, 512 columns), or per token
            waves = T if L.a1_token else T * (H // 512)
            src = x.contiguous() if quant else None
            launch(self.quant_k, src, x8, xs, out, T, int(quant), -(-waves // 4))
        routes = T * L.topk
        a = {**self.args, "pTopkIds": ids, "num_routes": routes}
        a["main_only"] = int(main_only)
        launch_named(self.prep_k, a)
        launch_named(self.plan_k, a)
        call = {
            "pX": x8,
            "pXScale": xs,
            "pTopkW": wts,
            "pW1": W["w1"],
            "pW1Scale": W["w1_scale"],
            "pW1Exp": W["w1_exp"],
            "pW2": W["w2"],
            "pW2Scale": W["w2_scale"],
            "pW2Exp": W["w2_exp"],
            "num_tokens": T,
            "i32_grid": self.grid,
        }
        launch_named(self.mega_big_k if T >= self.big_tokens else self.mega_k, a | call)
        launch(self.finish_k, a["pWs"], a["pPeerWs"], a["pCalls"], L.rank)
        if L.post_norm:
            from .post_norm import post_norm_combine

            gain, eps, zero_centered = norm
            post_norm_combine(
                self.route_rows, wts, ids, gain, eps, zero_centered, L.experts, out
            )
        return out
