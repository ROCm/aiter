# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# fmt: off

from __future__ import annotations

import dataclasses
import functools
import math

import torch
import torch.distributed as dist

from aiter import ActivationType
from aiter.jit.utils.chip_info import get_gfx_runtime

from .kernels.mega_moe_tp_gfx942 import (
    common,
    decode,
    entry,
    host,
    plan,
    prefill,
    stream,
    xfer,
)
from .kernels.mega_moe_tp_gfx942.common import CHB, CHB_S, Spec, device_premises
from .kernels.mega_moe_tp_gfx942.plan import Decode, Prefill, R, Stream, Table
from .kernels.mega_moe_tp_gfx942.weights import (
    SHARED_NAMES,
    convert_experts,
    prepare_moe_a8w4_ptpc_weight,
    scratch_pool,
    shared_stream_w2,
    unshuffle_codes,
    unshuffle_experts,
    w2_k_order,
    whole_shared,
)
from .kernels.moe_gemm_2stage.gfx9_fp8.common import _TORCH_TO_FX
from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg
from .mega_moe_tp import MegaMoeTPConfig

__all__ = ["MegaMoeTPConfig", "MegaMoeTPGfx942", "mega_moe_tp_gfx942_supported"]

COMM_MODES = ("ar", "ag_rs")
ACTIVATIONS = {ActivationType.Silu: "swiglu"}
WAIT_S = 10.0
FIRST_WAIT_S = 300.0
_TIMER_HZ = 100e6
SHARED_GEMM_CHUNK_BYTES = 40960 * 5120
HSPLIT_G128 = True
_MAX_BYTES = 1 << 31
_PAGE = 4096
_K512_TILES = ((0, (16, 64, 512)), (65, (32, 64, 512)), (257, (64, 128, 512)), (513, (64, 128, 256)),
               (1024, (128, 192, 128)))
SHARED_GEMM = {
    (4608, 5120): _K512_TILES,
    (5120, 2304): ((0, (64, 128, 128)), (1024, (128, 128, 128))),
    (6144, 7168): _K512_TILES,
    (7168, 3072): _K512_TILES,
}


@dataclasses.dataclass(frozen=True)
class ModelLayer:
    name: str
    world: int
    hidden: int
    experts: int
    topk: int
    inter: int
    shared: bool
    modes: tuple
    xcds: int = common.XCDS
    act: str = "swiglu"
    ar: Table | None = None
    ag_rs: Table | None = None

    def __post_init__(self):
        plan.check(self)

    @property
    def shape(self):
        return (self.world, self.hidden, self.experts, self.topk, self.inter, self.shared)


MODELS = (
    ModelLayer("DeepSeek-V4.1-Flash TP4", 4, 5120, 384, 6, 576, True, ("ar", "ag_rs"), xcds=8, ar=Table((
        (1, Decode(pre=True)),
        (16, Decode()),
        (R(1), Stream(16, (4, 2, 4))),
        (136, Stream(32, (4, 4, 4))),
        (256, Stream(32, (4, 2, 4))),
        (R(13), Stream(32, (4, 2, 4), rxcd=4)),
        (R(44), Stream(64, (8, 2, 8), rxcd=4)),
    ), graph_hi=9, chunks=True), ag_rs=Table((
        (4, Decode()),
        (R(1), Stream(16, (4, 2, 4))),
        (64, Stream(32, (4, 2, 4))),
        (R(25), Stream(32, (4, 2, 4), rxcd=4)),
        (R(40), Stream(64, (8, 2, 8), rxcd=4, head=1)),
        (R(66), Stream(64, (8, 2, 8), rxcd=4, head=1, split=1)),
        (4096, Prefill(2, ((256, 4), (256, 1)), wgs=64)),
        (None, Prefill(4, ((256, 4), (256, 1)), wgs=64)),
    ))),
    ModelLayer("DeepSeek-V4.1-Flash MTP TP4", 4, 5120, 128, 3, 576, True, ("ar", "ag_rs"), ar=Table((
        (1, Decode(pre=True)),
        (12, Decode()),
        (R(1), Stream(16, (4, 2, 4))),
        (R(2), Stream(32, (4, 2, 4))),
        (R(13), Stream(32, (4, 2, 4), rxcd=4)),
        (R(96), Stream(64, (8, 2, 8), rxcd=4)),
    ), chunks=True), ag_rs=Table((
        (4, Decode()),
        (R(4), Stream(16, (4, 2, 4))),
        (64, Stream(32, (4, 2, 4))),
        (R(20), Stream(32, (4, 2, 4), rxcd=4)),
        (R(54), Stream(64, (8, 2, 8), rxcd=4, head=1)),
        (R(90), Stream(64, (8, 2, 8), rxcd=4, head=1, split=1)),
        (1536, Prefill(2, ((256, 4), (256, 1)), wgs=64)),
        (None, Prefill(4, ((256, 4), (256, 1)), wgs=64)),
    ))),
    ModelLayer("DeepSeek-V4-Pro TP8", 8, 7168, 384, 6, 384, True, ("ar", "ag_rs"), xcds=8, ar=Table((
        (2, Decode(pre=True)),
        (12, Decode()),
        (136, Stream(16, (4, 2, 4), rxcd=4)),
        (R(13), Stream(32, (4, 2, 4), rxcd=2)),
        (R(44), Stream(64, (4, 2, 4), rxcd=4)),
    ), graph_hi=9, chunks=True), ag_rs=Table((
        (2, Decode()),
        (32, Stream(16, (4, 2, 4))),
        (R(25), Stream(32, (4, 2, 4), rxcd=4)),
        (640, Stream(64, (4, 2, 4), rxcd=4, head=1)),
        (1152, Prefill(2, ((256, 3), (128, 1)))),
        (None, Prefill(4, ((256, 3), (128, 1)))),
    ))),
)
MODELS_MI308X = (
    ModelLayer("DeepSeek-V4.1-Flash TP4", 4, 5120, 384, 6, 576, True, ("ar", "ag_rs"), ar=Table((
        (4, Decode()),
        (R(10), Stream(16, (4, 2, 4), sh2=True)),
        (R(29), Stream(32, (4, 2, 4))),
        (R(44), Stream(64, (8, 2, 8), rxcd=4)),
    ), graph_hi=2, chunks=True), ag_rs=Table((
        (1, Decode(eu=4)),
        (64, Stream(16, (4, 2, 4))),
        (R(9), Stream(16, (4, 2, 4), head=1)),
        (R(27), Stream(32, (4, 2, 4), head=1)),
        (R(70), Stream(64, (8, 2, 8), rxcd=4, head=1, split=1)),
        (R(125), Prefill(2, ((256, 4), (256, 1)), wgs=64, merged=False)),
        (None, Prefill(4, ((256, 4), (256, 1)), wgs=64, merged=False)),
    ))),
    ModelLayer("DeepSeek-V4.1-Flash MTP TP4", 4, 5120, 128, 3, 576, True, ("ar", "ag_rs"), ar=Table((
        (1, Decode(pre=True, jb=2)),
        (4, Decode(jb=2)),
        (136, Stream(16, (4, 2, 4))),
        (R(6), Stream(16, (4, 2, 4), rxcd=4, sh2=True)),
        (R(32), Stream(32, (4, 2, 4))),
        (R(96), Stream(64, (8, 2, 8), rxcd=4)),
    ), chunks=True), ag_rs=Table((
        (1, Decode(jb=2)),
        (R(6), Stream(16, (4, 2, 4))),
        (R(25), Stream(32, (4, 2, 4), rxcd=4, head=1)),
        (R(70), Stream(64, (8, 2, 8), rxcd=4, head=1)),
        (R(125), Prefill(2, ((256, 4), (256, 1)), wgs=64, merged=False)),
        (None, Prefill(4, ((256, 4), (256, 1)), wgs=64, merged=False)),
    ))),
    ModelLayer("DeepSeek-V4-Pro TP8", 8, 7168, 384, 6, 384, True, ("ar", "ag_rs"), ar=Table((
        (1, Decode(pre=True)),
        (4, Decode()),
        (64, Stream(16, (4, 2, 4))),
        (136, Stream(16, (4, 2, 4), rxcd=4)),
        (R(13), Stream(32, (4, 2, 4), rxcd=2)),
        (R(44), Stream(64, (4, 2, 4), rxcd=4)),
    ), graph_hi=3, chunks=True), ag_rs=Table((
        (2, Decode()),
        (32, Stream(16, (4, 2, 4))),
        (R(25), Stream(32, (4, 2, 4), rxcd=4)),
        (576, Stream(64, (4, 2, 8), rxcd=4, head=1, split=1)),
        (R(125), Prefill(2, ((256, 3), (128, 1)), merged=False)),
        (None, Prefill(4, ((256, 3), (128, 1)), merged=False)),
    ))),
)


@dataclasses.dataclass(frozen=True)
class DeviceConfig:
    models: tuple
    sdma_engines: tuple = ()
    shared_xcd: bool = True
    down_short: bool = False


DEVICES = {80: DeviceConfig(MODELS_MI308X, sdma_engines=(2, 4, 6), shared_xcd=False, down_short=True)}


def device_config(cus: int) -> DeviceConfig:
    """The model layers (``MODELS`` rows: shapes, hooks, tables) and launch settings of a gfx942 with ``cus`` CUs."""
    return DEVICES.get(cus) or DeviceConfig(MODELS)


def mega_moe_tp_gfx942_supported(gfx: str | None = None) -> bool:
    """Whether this device (or ``gfx``) is a gfx942, the one ``MegaMoeTPGfx942`` runs on."""
    return (get_gfx_runtime() if gfx is None else gfx) == "gfx942"


def _model_of(cfg, shared, models):
    shape = (cfg.world_size, cfg.model_dim, cfg.experts, cfg.topk, cfg.inter_dim, shared)
    act = ACTIVATIONS[cfg.activation]
    for model in models:
        if model.shape == shape and model.act == act and cfg.comm_mode in model.modes:
            return model
    listed = "; ".join(f"{m.name} {m.shape} -> {' / '.join(m.modes)}, {m.act}" for m in models)
    raise ValueError(
        f"MegaMoeTPGfx942: unsupported layer world_size={cfg.world_size}, model_dim={cfg.model_dim}, "
        f"experts={cfg.experts}, topk={cfg.topk}, inter_dim={cfg.inter_dim}, shared expert={shared}, "
        f"comm_mode={cfg.comm_mode!r}, activation {act}; supported model layers: name (world_size, model_dim, experts, "
        f"topk, inter_dim, shared expert) -> comm modes, activation: {listed}"
    )


def _check_config(cfg):
    if cfg.comm_mode not in COMM_MODES:
        raise ValueError(f"MegaMoeTPGfx942: unknown comm_mode {cfg.comm_mode!r} (one of {COMM_MODES})")
    if cfg.activation not in ACTIVATIONS:
        known = " / ".join(a.name for a in ACTIVATIONS)
        raise ValueError(f"MegaMoeTPGfx942: unsupported activation {cfg.activation} (only {known})")
    gfx950 = {"schedule": "dynamic", "act_dtype": "fp4"} | dict.fromkeys(
        ("lb_min", "lb_mt", "lb_mt_small", "lb_small_max", "lb_npp", "lb_q", "bigm_min_tokens", "beta", "linear_beta"))
    for field, default in gfx950.items():
        if getattr(cfg, field) != default:
            raise ValueError(
                f"MegaMoeTPGfx942: {field}={getattr(cfg, field)!r} is a gfx950 MegaMoeTP option (leave {default!r})")
    if cfg.comm_dtype not in ("fp8", "bf16"):
        raise ValueError(f"MegaMoeTPGfx942: unknown comm_dtype {cfg.comm_dtype!r}")
    if cfg.ar_gather not in ("auto", "bf16"):
        raise ValueError(f"MegaMoeTPGfx942: ar_gather={cfg.ar_gather!r} (the all-reduce is BF16: 'auto' or 'bf16')")
    if cfg.max_local_tokens < 1:
        raise ValueError(f"MegaMoeTPGfx942: max_local_tokens {cfg.max_local_tokens} < 1")
    limit = cfg.swiglu_limit
    if limit is None or limit == math.inf:
        return 0.0
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError(f"MegaMoeTPGfx942: swiglu_limit must be > 0 and finite, or None / inf, got {limit!r}")
    return float(limit)


def _check_weight(name, w, shape):
    if w.dtype not in (torch.float4_e2m1fn_x2, torch.uint8):
        raise TypeError(f"MegaMoeTPGfx942: {name} must be float4_e2m1fn_x2 or uint8, got {w.dtype}")
    if tuple(w.shape) != shape:
        raise ValueError(f"MegaMoeTPGfx942: {name} must have shape {shape}, got {tuple(w.shape)}")


def _check_scale(s, experts, rows, groups):
    sm, sn = -(-experts * rows // 256) * 256, -(-groups // 8) * 8
    if s.dim() != 2 or tuple(s.shape) != (sm, sn):
        raise ValueError(f"expected an e8m0_shuffle'd scale of shape ({sm}, {sn}), got {tuple(s.shape)}")


def _group_ranks(group):
    return dist.get_process_group_ranks(dist.group.WORLD if group is None else group)


@functools.cache
def _kernel(compile_fn, device, *args, **kw):
    return compile_fn(*args, **kw)


@functools.cache
def _cu_count(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


@functools.cache
def _side_stream(device):
    return torch.cuda.Stream(device=device)


def _prep_routes(t):
    n = t.numel() * t.element_size()
    end, pad = t.data_ptr() + n, -n % 16
    if (end - 1) // _PAGE == (end + pad - 1) // _PAGE:
        return t
    buf = t.new_empty(t.numel() + pad // t.element_size())
    return buf[: t.numel()].view(t.shape).copy_(t)


def _sort_sizes(M, cols, E, bm, fused):
    n_sort = entry.stream_prep_sizes(M, cols, E, bm)[0]
    _, rows, blocks = entry.stream_prep_sizes(M, cols - 1, E, bm)
    lead = -(-M // bm) if fused else 0
    return n_sort, rows + lead * bm, blocks + lead


def _sort_bufs(rows, blocks, dev):
    i32 = torch.int32
    return (torch.empty((rows,), dtype=i32, device=dev), torch.empty((rows,), dtype=torch.float32, device=dev),
            torch.empty((blocks,), dtype=i32, device=dev), torch.empty((2,), dtype=i32, device=dev))


def _shared_chunk(M, hidden):
    from .gemm_kernels import PRESHUFFLE_M_MAX

    return min(PRESHUFFLE_M_MAX, -(-M // max(1, -(-M // max(1, SHARED_GEMM_CHUNK_BYTES // hidden)))))


def _shared_gemm(xq, wq, x_scale, w_scale, out, chunk=None):
    from .gemm_kernels import PRESHUFFLE_M_MAX, flydsl_preshuffle_gemm_a8

    M, K = xq.shape
    chunk = chunk or PRESHUFFLE_M_MAX
    if M > chunk:
        for r in range(0, M, chunk):
            _shared_gemm(xq[r : r + chunk], wq, x_scale[r : r + chunk], w_scale, out[r : r + chunk])
        return
    tiles = next(c for m, c in reversed(SHARED_GEMM[wq.shape[0], K]) if M >= m)
    flydsl_preshuffle_gemm_a8(xq, wq, x_scale, w_scale, out, *tiles)


class _SharedLocal:
    def __init__(self, layer, c, x, ids, tw):
        self.layer, self.c, self.x, self.ids, self.tw = layer, c, x, ids, tw
        self.current = torch.cuda.current_stream(layer.device)
        self.side = _side_stream(layer.device)
        self.ready = torch.cuda.Event()
        self.ready.record(self.current)
        self.routes = self.down_args = self.xq = None

    def quantized(self, xq, xs):
        self.xq = (xq, xs)
        self.ready.record(self.current)

    def launch(self, M):
        layer, c, (w1, s1, w2, _) = self.layer, self.c, self.layer._shared_full
        (m, H), cols, dev = self.x.shape, self.ids.shape[1], self.x.device
        E = layer.cfg.experts
        rows = entry.stream_prep_sizes(M, cols - 1, E, 64)[1]
        self.routes = torch.empty((rows + m, H), dtype=torch.bfloat16, device=dev)
        loc = torch.empty((M, cols), dtype=torch.int32, device=dev)
        self.side.wait_event(self.ready)
        layer._path.append(c.take("local_fork").label)
        with torch.cuda.stream(self.side):
            loc[:, -1].fill_(-1)
            xq, xs = self.xq
            gate_up = torch.empty((m, w1.shape[0]), dtype=torch.bfloat16, device=dev)
            _shared_gemm(xq, w1, xs.view(m, 1), s1, gate_up, _shared_chunk(m, H))
            layer._path.append(c.take("local_gateup").label)
            kp = w2.shape[1]
            mq = torch.empty((m, kp), dtype=torch.float8_e4m3fnuz, device=dev)
            ms = torch.empty((m, 1), dtype=torch.float32, device=dev)
            mid = _kernel(common.compile_shared_mid, dev.index, I=w1.shape[0] // 2, KP=kp, COLS=cols, E=E,
                          SWIGLU_LIMIT=layer._limit, ACT=layer._model.act)
            args = (gate_up, self.ids, self.tw, mq, ms, loc[layer.cfg.rank * m :], m, rows)
            layer._launch(c.take("local_mid").label, mid, *args)
        self.down_args = (mq, ms, rows)
        for t in (self.x, self.ids, self.tw):
            t.record_stream(self.side)
        return loc

    def down(self):
        (mq, ms, rows), (_, _, w2, s2), c = self.down_args, self.layer._shared_full, self.c
        done = torch.cuda.Event()
        done.record(self.current)
        self.side.wait_event(done)
        self.layer._path.append(c.take("local_after").label)
        with torch.cuda.stream(self.side):
            _shared_gemm(mq, w2, ms, s2, self.routes[rows:])
        self.layer._path.append(c.take("local_down").label)

    def join(self):
        self.current.wait_stream(self.side)
        self.layer._path.append(self.c.take("local_join").label)


class MegaMoeTPGfx942:
    """One rank of a tensor-parallel A8W4 MoE layer of ``MODELS`` on gfx942 with ``MegaMoeTP``'s interface; the
    constructor, ``forward``, ``prepare``, ``set_weights``, ``reset`` and ``close`` are collectives.

    A rank computes 1 / world of every expert's intermediate columns in Gate/Up; the ranks exchange these, and its
    Down reads the whole intermediate row for 1 / world of the output columns. ``comm_mode`` "ar": every rank passes
    the same rows and gets the whole output, bitwise the same on every rank. "ag_rs" (data-parallel attention): every
    rank passes its own rows and gets their output; as many rows on every rank (not checked: pad with rows routed to
    -1, their output is 0).

    Run a batch size before capturing it in a CUDA graph (``prepare``). A kernel's wait for another rank gives up after
    WAIT_S seconds (FIRST_WAIT_S on a batch size's first call) and sets a sticky error on this rank: its outputs are
    invalid, ``check_errors`` raises, and every rank calls ``reset``. The layer needs the GPUs to itself, without a CU
    mask: kernels wait for workgroups of their own dispatch."""

    def __init__(self, cfg: MegaMoeTPConfig, *, w1: torch.Tensor | None = None, w1_scale: torch.Tensor | None = None,
                 w2: torch.Tensor | None = None, w2_scale: torch.Tensor | None = None,
                 shared_w1: torch.Tensor | None = None, shared_w1_scale: torch.Tensor | None = None,
                 shared_w2: torch.Tensor | None = None, shared_w2_scale: torch.Tensor | None = None, group=None,
                 device: torch.device | None = None, cpu_group=None, w2h_only: bool = False,
                 weights_from: MegaMoeTPGfx942 | None = None):
        """This rank's layer of ``cfg`` on the given weights (as ``set_weights``) or, given none, on those of the open
        instance ``weights_from`` of the same layer, group and device; ``w2h_only`` is accepted and ignored."""
        if not mega_moe_tp_gfx942_supported():
            raise ValueError("MegaMoeTPGfx942: needs gfx942")
        self._limit = _check_config(cfg)
        shared = (shared_w1, shared_w1_scale, shared_w2, shared_w2_scale)
        routed = (w1, w1_scale, w2, w2_scale)
        if weights_from is not None:
            if any(t is not None for t in routed + shared):
                raise ValueError("MegaMoeTPGfx942: weights_from reads another instance's weights: pass no weights")
            if not isinstance(weights_from, MegaMoeTPGfx942) or weights_from._weights is None:
                raise ValueError("MegaMoeTPGfx942: weights_from must be an open MegaMoeTPGfx942 (not closed)")
        elif any(t is None for t in routed):
            raise TypeError("MegaMoeTPGfx942: w1, w1_scale, w2 and w2_scale are required (or weights_from)")
        device = torch.device(device if device is not None else "cuda")
        if device.index is None:
            device = torch.device(device.type, torch.cuda.current_device())
        models = device_config(_cu_count(device)).models
        self._model = _model_of(cfg, weights_from is not None or any(t is not None for t in shared), models)
        rank, world = dist.get_rank(group=group), dist.get_world_size(group=group)
        if (cfg.rank, cfg.world_size) != (rank, world):
            raise ValueError(f"MegaMoeTPGfx942: cfg rank / world_size {cfg.rank} / {cfg.world_size} do not match the "
                             f"group ({rank} / {world})")
        inbox = entry.ag_inbox_bytes(cfg.model_dim, world * cfg.max_local_tokens)
        if cfg.comm_mode == "ag_rs" and inbox >= _MAX_BYTES:
            most = (_MAX_BYTES - 1) // entry.ag_inbox_bytes(cfg.model_dim, world)
            raise ValueError(
                f"MegaMoeTPGfx942: max_local_tokens {cfg.max_local_tokens} takes the ag_rs entry's inbox ({world} x "
                f"max_local_tokens rows of {cfg.model_dim} + {entry.AG_META} bytes) past 32-bit byte offsets "
                f"(at most {most})"
            )
        self.cfg, self.device = cfg, device
        self._exec = Executor(self)
        if cfg.comm_mode == "ag_rs" and not self._hsplit_ok():
            raise ValueError(
                f"MegaMoeTPGfx942: max_local_tokens {cfg.max_local_tokens} takes the H-split's route sums (the Down "
                f"output's rows of model_dim / world_size) past 32-bit byte offsets ({self._model.name})"
            )
        if weights_from is not None:
            self._check_lender(weights_from, group)
        self._weights = self._comm = self._shared_full = self._shared_rows = None
        self._w2 = self._hsplit_rows = self._sw2s = self._sw2d = None
        self.last_path: tuple[str, ...] = ()
        self._path, self._plans, self._seen, self._graph_tier = [], {}, set(), False
        t = getattr(self._model, cfg.comm_mode)
        self._window = (0, 0) if t.graph_hi is None else (t.graph_hi, plan.tier_end(self._model, cfg.comm_mode, Decode))
        if weights_from is not None:
            self._borrow(weights_from)
        else:
            self.set_weights(w1=w1, w1_scale=w1_scale, w2=w2, w2_scale=w2_scale, **dict(zip(SHARED_NAMES, shared)))
        self._comm_key, self._ws = (id(group), id(cpu_group), device.index), None
        self._comm = host.acquire(self._comm_key, lambda: host.Comm(group, cpu_group, device))
        try:
            self._ws_key = (self._comm_key, cfg.model_dim, cfg.max_local_tokens * world)
            engines = self._exec.sdma_engines
            self._ws = host.acquire(self._ws_key, lambda: host.Workspace(self._comm, rank, world, *self._ws_key[1:],
                                                                         engines))
            if cfg.comm_mode == "ag_rs":
                self._ws.add_entry()
            self._exec.workspace()
            if self._shared_rows is not None:
                self._gather_shared()
            if self._hsplit_rows is not None:
                self._hsplit_weights()
        except Exception:
            self.close()
            raise
        self._err = torch.zeros(1, dtype=torch.int32, device=device)

    def set_weights(self, *, w1: torch.Tensor, w1_scale: torch.Tensor, w2: torch.Tensor, w2_scale: torch.Tensor,
                    shared_w1: torch.Tensor | None = None, shared_w1_scale: torch.Tensor | None = None,
                    shared_w2: torch.Tensor | None = None, shared_w2_scale: torch.Tensor | None = None) -> None:
        """Run the next forwards on another set of this rank's weights, converted here once: the routed experts' MXFP4
        in the ``MegaMoeTP`` layout with ``e8m0_shuffle``'d scales and the FP8 shared expert."""
        E, H, inter = self.cfg.experts, self.cfg.model_dim, self.cfg.inter_dim
        _check_weight("w1", w1, (E, 2 * inter, H // 2))
        _check_weight("w2", w2, (E, H, inter // 2))
        shared = (shared_w1, shared_w1_scale, shared_w2, shared_w2_scale)
        if all(t is None for t in shared):
            raise ValueError(
                "MegaMoeTPGfx942: the layer was constructed with a shared expert (routing width topk + 1); set_weights "
                "must keep that"
            )
        named = [("w1", w1), ("w1_scale", w1_scale), ("w2", w2), ("w2_scale", w2_scale)]
        named += [(n, t) for n, t in zip(SHARED_NAMES, shared) if isinstance(t, torch.Tensor)]
        for name, t in named:
            if t.device != self.device:
                raise ValueError(f"MegaMoeTPGfx942: {name} is on {t.device}, expected {self.device}")
        _check_scale(w1_scale, E, 2 * inter, H // 32)
        _check_scale(w2_scale, E, H, inter // 32)
        with torch.no_grad():
            self._weights = self._shared_full = self._shared_rows = None
            self._w2 = self._hsplit_rows = self._sw2s = self._sw2d = None
            self._weights, rows = prepare_moe_a8w4_ptpc_weight(w1, w1_scale, w2_scale, shared)
            if self._holds()["_shared_full"]:
                self._shared_rows = rows
            self._hsplit_rows = (w2, w2_scale)
        if self._comm is not None:
            if self._shared_rows is not None:
                self._gather_shared()
            self._hsplit_weights()

    def _holds(self):
        cfg, ex = self.cfg, self._exec
        ag_rs = cfg.comm_mode == "ag_rs"
        end = plan.tier_end(self._model, cfg.comm_mode, Decode) if ag_rs else 0
        sw2s = ex.streams and (not ag_rs or cfg.world_size * cfg.max_local_tokens > end)
        return {"_shared_full": ag_rs, "_sw2s": sw2s, "_w2": True, "_sw2d": ex.decodes}

    def _check_lender(self, other, group):
        keys = ("world_size", "rank", "model_dim", "inter_dim", "experts", "topk")
        mine, theirs = (tuple(getattr(c, k) for k in keys) for c in (self.cfg, other.cfg))
        if mine != theirs:
            raise ValueError(f"MegaMoeTPGfx942: weights_from is another layer: {keys} {mine}, weights_from's {theirs}")
        if other._comm is None or _group_ranks(group) != _group_ranks(other._comm.group):
            raise ValueError(
                f"MegaMoeTPGfx942: weights_from runs on another process group (ranks {_group_ranks(group)} here)")
        if self.device != other.device:
            raise ValueError(f"MegaMoeTPGfx942: weights_from is on {other.device}, this layer on {self.device}")

    def _borrow(self, other):
        holds = self._holds()
        lacks = [name for name, on in holds.items() if on and getattr(other, name) is None]
        if lacks:
            raise ValueError(
                f"MegaMoeTPGfx942: weights_from ({other.cfg.comm_mode}, max_local_tokens "
                f"{other.cfg.max_local_tokens}) holds no {', '.join(lacks)}, which batches of this layer "
                f"({self.cfg.comm_mode}, max_local_tokens {self.cfg.max_local_tokens}) read"
            )
        self._weights = other._weights
        for name, on in holds.items():
            setattr(self, name, getattr(other, name) if on else None)

    def _hsplit_ok(self):
        cfg, world = self.cfg, self.cfg.world_size
        ip = -(-cfg.inter_dim // 64) * 64
        most = (_MAX_BYTES - 1) // max(cfg.topk * ip * 4, cfg.model_dim * 2) // world
        rows = entry.stream_prep_sizes(min(cfg.max_local_tokens, most) * world, cfg.topk, cfg.experts, 64)[1]
        return rows * (cfg.model_dim // world) * 2 < _MAX_BYTES

    def _hsplit_weights(self):
        (w2, s2), self._hsplit_rows = self._hsplit_rows, None
        cfg, group = self.cfg, self._comm.group
        world, H, E, k2 = cfg.world_size, cfg.model_dim, cfg.experts, cfg.inter_dim // 2
        hn = H // world
        with torch.no_grad():
            self._w2 = None
            holds = self._holds()
            ar = holds["_sw2s"] and cfg.comm_mode == "ar"
            if holds["_sw2d"] or ar:
                rows = []
                for t in (self._weights.shared_w2.view(torch.uint8), self._weights.shared_w2_scale):
                    send = t.reshape(H, -1).contiguous()
                    recv = torch.empty_like(send)
                    dist.all_to_all_single(recv, send, group=group)
                    rows.append(recv.view(world, hn, -1))
                    del send
                if holds["_sw2d"]:
                    self._sw2d = (rows[0].view(torch.float8_e4m3fnuz), rows[1].view(world, hn))
                if ar:
                    plain = unshuffle_experts(rows[0], 0, world, hn, rows[0].shape[2])[:, :, : cfg.inter_dim]
                    plain = plain.view(torch.float8_e4m3fnuz)
                    self._sw2s = (torch.cat([shared_stream_w2(plain[p].contiguous()) for p in range(world)]),
                                  rows[1].reshape(-1).float().contiguous())
                    del plain
                del rows
            self._weights = dataclasses.replace(self._weights, shared_w2=None, shared_w2_scale=None)
            order = torch.tensor(w2_k_order(world, cfg.inter_dim), device=self.device)

            def load(a, b):
                got = []
                for t in (unshuffle_experts(w2, a, b, H, k2), unshuffle_codes(s2, a, b, H, k2 // 16)):
                    send = torch.cat([t[:, p * hn : (p + 1) * hn].reshape(-1) for p in range(world)])
                    recv = torch.empty_like(send)
                    dist.all_to_all_single(recv, send, group=group)
                    got.append(torch.cat(list(recv.view(world, b - a, hn, -1)), dim=2))
                return [t.view(b - a, hn, order.numel(), -1)[:, :, order].reshape(b - a, hn, -1) for t in got]

            self._w2 = convert_experts(load, E, hn, world * k2, self.device, scratch_pool(self.device))

    def _gather_shared(self):
        world, group = self.cfg.world_size, self._comm.group
        rows, self._shared_rows, parts = self._shared_rows, None, []
        with torch.no_grad():
            for t in rows:
                src = t.contiguous().view(torch.uint8).reshape(-1)
                every = src.new_empty(world * src.numel())
                dist.all_gather_into_tensor(every, src, group=group)
                parts.append([r.view(t.dtype).view(t.shape) for r in every.chunk(world)])
            self._shared_full = whole_shared(list(zip(*parts)))
            if self._holds()["_sw2s"]:
                hn = self.cfg.model_dim // world
                own = slice(self.cfg.rank * hn, (self.cfg.rank + 1) * hn)
                self._sw2s = (torch.cat([shared_stream_w2(q[own].contiguous()) for q in parts[2]]),
                              torch.cat([t.float().reshape(-1)[own] for t in parts[3]]).contiguous())

    def forward(self, x_local: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor,
                out: torch.Tensor | None = None, tail=None, bf16: bool = False) -> torch.Tensor:
        """ar: ``x_local`` [M, H] BF16 and its routing [M, topk + 1], the same on every rank -> the whole output [M, H];
        ag_rs: this rank's M_r rows and their routing -> their output [M_r, H]; written into ``out`` when given."""
        cfg = self.cfg
        m = self._check_args(x_local, topk_weights, topk_ids, out, tail)
        if m == 0:
            self.last_path = ()
            return torch.empty_like(x_local) if out is None else out
        self._path = []
        ids = topk_ids.to(torch.int32).contiguous()
        tw = topk_weights.to(torch.float32).contiguous()
        ar = cfg.comm_mode == "ar"
        M = m if ar else cfg.world_size * m
        c = plan.Cursor(self._plan(M))
        res = torch.empty_like(x_local) if out is None else out
        dst = res if not ar or res.data_ptr() % 4 == 0 else torch.empty_like(res)
        self._exec.run(c, x_local, tw, ids, dst)
        assert c.done(), c.plan
        if dst is not res:
            res.copy_(dst)
            self._path.append("output_copy")
        self._seen.add(M)
        self.last_path = tuple(self._path)
        return res

    __call__ = forward

    def _check_args(self, x, tw, ids, out, tail):
        cfg, dev, H = self.cfg, self.device, self.cfg.model_dim
        if tail is not None:
            raise ValueError("MegaMoeTPGfx942: no fused tail (gfx950 ag_rs only)")
        if x.dim() != 2 or x.shape[1] != H or x.dtype != torch.bfloat16 or not x.is_contiguous():
            raise ValueError(
                f"MegaMoeTPGfx942: x must be a contiguous bfloat16 [M, {H}] tensor, got {x.dtype} {tuple(x.shape)}")
        m, width = x.shape[0], cfg.topk + 1
        if tuple(ids.shape) != (m, width) or tuple(tw.shape) != (m, width):
            raise ValueError(
                f"MegaMoeTPGfx942: topk_ids / topk_weights must be [{m}, {width}] (topk routed columns, then the "
                f"shared expert's), got {tuple(ids.shape)} / {tuple(tw.shape)}"
            )
        if ids.dtype not in (torch.int32, torch.int64) or not tw.is_floating_point():
            raise TypeError(f"MegaMoeTPGfx942: topk_ids must be int32 / int64 and topk_weights floating, got "
                            f"{ids.dtype} / {tw.dtype}")
        for name, t in (("x", x), ("topk_weights", tw), ("topk_ids", ids), ("out", out)):
            if t is not None and t.device != dev:
                raise ValueError(f"MegaMoeTPGfx942: {name} is on {t.device}, the layer on {dev}")
        world = cfg.world_size
        M = m * world if cfg.comm_mode == "ag_rs" else m
        if -(-M // world) > cfg.max_local_tokens:
            raise ValueError(
                f"MegaMoeTPGfx942: {M} rows exceed max_local_tokens {cfg.max_local_tokens} x world_size {world}")
        if out is not None and (out.dtype != torch.bfloat16 or tuple(out.shape) != (m, H) or not out.is_contiguous()):
            raise ValueError(f"MegaMoeTPGfx942: out must be a contiguous bfloat16 [{m}, {H}] tensor")
        if max(M * cfg.topk * cfg.inter_dim * 4, M * H * 2) >= _MAX_BYTES:
            raise ValueError(
                f"MegaMoeTPGfx942: M={M} is too large: M * topk * I_padded * 4 and M * H * 2 must be below 2**31")
        return m

    def _limit_of(self, M):
        return max(1, math.ceil((WAIT_S if M in self._seen else FIRST_WAIT_S) * _TIMER_HZ / common.LIMIT_TICKS))

    def _launch(self, name, kernel, *args):
        args = (ptr_arg(a, _TORCH_TO_FX.get(a.dtype)) if isinstance(a, torch.Tensor) else a for a in args)
        _run_compiled(kernel, *args, current_stream_arg(self.device))
        self._path.append(name)

    def _q_sync(self, blocks, attr="_qsyncs"):
        held = self.__dict__.setdefault(attr, [])
        words = blocks * stream.QSYNC_WORDS
        if not held or held[-1].numel() < words:
            n = max(words, 2 * held[-1].numel()) if held else words
            held.append(torch.zeros((n,), dtype=torch.int32, device=self.device))
        return held[-1]

    def _plan(self, M):
        lo, hi = self._window
        graph = lo < M <= hi and (self._graph_tier or torch.cuda.is_current_stream_capturing())
        p = self._plans.get((M, graph))
        if p is None:
            mlt = self.cfg.max_local_tokens
            p = self._plans[M, graph] = plan.plan(self._model, self.cfg.comm_mode, M, graph=graph, mlt=mlt)
        return p

    def _balanced_batch(self, start, m):
        cfg, dev = self.cfg, self.device
        x = torch.zeros((m, cfg.model_dim), dtype=torch.bfloat16, device=dev)
        ids = torch.arange(start, start + m, device=dev)[:, None] * cfg.topk + torch.arange(cfg.topk, device=dev)
        ids = torch.cat([ids % cfg.experts, torch.full_like(ids[:, :1], cfg.experts)], dim=1)
        tw = torch.full((m, cfg.topk), 1.0 / cfg.topk, dtype=torch.float32, device=dev)
        tw = torch.cat([tw, torch.ones_like(tw[:, :1])], dim=1)
        return x, tw, ids.to(torch.int32)

    def prepare(self, local_tokens, tail: bool = False, tail_bf16: bool = False, warmup: bool = True) -> None:
        """Before serving or CUDA graph capture: compile and run once every kernel of the batches of these local token
        counts (on both tiers where capture changes the plan); RuntimeError when the warm-up times out twice."""
        if tail or tail_bf16:
            raise ValueError("MegaMoeTPGfx942: no fused tail (gfx950 ag_rs only)")
        if not warmup:
            return
        cfg, tp = self.cfg, self.cfg.world_size
        ts = [local_tokens] if isinstance(local_tokens, int) else list(local_tokens)
        if cfg.comm_mode == "ag_rs":
            batches = [(cfg.rank * t, t) for t in sorted({t for t in ts if t > 0})]
        else:
            batches = [(0, m) for m in sorted({m for t in ts for m in range((t - 1) * tp + 1, t * tp + 1) if m > 0})]
        lo, hi = self._window
        graph = [(s, m) for s, m in batches if lo < m <= hi]
        for _ in range(2):
            for start, m in batches:
                self.forward(*self._balanced_batch(start, m))
            self._graph_tier = True
            try:
                for start, m in graph:
                    self.forward(*self._balanced_batch(start, m))
            finally:
                self._graph_tier = False
            torch.cuda.synchronize(self.device)
            errs = [None] * tp
            dist.all_gather_object(errs, self.poll_errors(), group=self._comm.cpu_group)
            if not any(errs):
                return
            self.reset()
        raise RuntimeError(f"MegaMoeTPGfx942.prepare: warmup launches timed out (error bits per rank: {errs})")

    @property
    def max_local_tokens(self) -> int:
        """The most rows per rank of a forward (ar: ceil(M / world_size), ag_rs: M_r)."""
        return self.cfg.max_local_tokens

    def tail_ok(self, local_tokens: int) -> bool:
        """Whether forward(tail=...) runs for this local token count: never (no fused tail)."""
        return False

    def error_flag(self) -> torch.Tensor:
        """The sticky watchdog bits as a device tensor (no sync): nonzero once a wait on a peer gave up."""
        return self._err

    def poll_errors(self) -> int:
        """``error_flag()`` on the host (synchronizes)."""
        return int(self._err.item())

    def check_errors(self) -> None:
        """Raise RuntimeError (and clear the bits) if a wait gave up since the last check."""
        bits = self.poll_errors()
        if bits:
            self.clear_errors()
            raise RuntimeError(
                f"MegaMoeTPGfx942: a wait on a peer gave up (error bits {bits:#x}): outputs since the last check "
                "are invalid; reset() (collective) before the next forward"
            )

    def clear_errors(self) -> None:
        """Clear this instance's error bits."""
        self._err.zero_()

    def reset(self) -> None:
        """Restart the cross-rank state of the workspace's instances (after a timeout); clear the error bits."""
        if self._ws is not None:
            self._ws.reset()
        self.clear_errors()

    def close(self) -> None:
        """Release the weights and this instance's share of the workspace and communicator."""
        self._weights = self._shared_full = self._shared_rows = None
        self._w2 = self._sw2s = self._sw2d = None
        if self._ws is not None:
            host.release(self._ws_key)
            self._ws = None
        if self._comm is not None:
            host.release(self._comm_key)
            self._comm = None


class Executor:
    def __init__(self, layer):
        self.layer, cfg, model = layer, layer.cfg, layer._model
        cus, xcds = _cu_count(layer.device), model.xcds
        dev = device_config(cus)
        self.sdma_engines, self.gateup = dev.sdma_engines, {} if dev.shared_xcd else {"SXCD": False}
        self.down_short = dev.down_short
        unmet = [premise for ok, premise in device_premises(cus, xcds) if not ok]
        if unmet:
            raise ValueError(f"MegaMoeTPGfx942: {model.name} on {cus} CUs / {xcds} XCDs: {'; '.join(unmet)}")
        self.spec = Spec(W=cfg.world_size, H=cfg.model_dim, I=cfg.inter_dim, E=cfg.experts, TOPK=cfg.topk,
                         ACT=model.act, LIMIT=layer._limit, CUS=cus, XCDS=xcds)
        rows = [row for _, row in getattr(model, cfg.comm_mode).rows]
        self.decodes = any(isinstance(row, Decode) for row in rows)
        self.streams = any(isinstance(row, Stream) for row in rows)
        self.stream_end = plan.tier_end(model, cfg.comm_mode, Stream)
        mine = (cfg.world_size, cfg.model_dim, True)
        self.mates = [m for m in dev.models if (m.world, m.hidden, "ag_rs" in m.modes) == mine]
        M = cfg.max_local_tokens * cfg.world_size
        self.midag_rows = max(entry.stream_prep_sizes(M, m.topk, m.experts, 64)[1] for m in self.mates)
        self._dh = self._de = self._har = None

    def workspace(self):
        L, sp = self.layer, self.spec
        ar = L.cfg.comm_mode == "ar"
        if self.decodes and ar:
            self._dh = L._ws.add_dhsplit("ar", sp.COLS, sp.I)
        elif self.decodes:
            self._dh, self._de = L._ws.add_decode_entry(sp.COLS, sp.I)
        if self.streams and ar:
            tokens = min(L.cfg.max_local_tokens * sp.W, self.stream_end)
            units = tokens * (sp.HN // xfer.cat_unit_cols(sp.HN))
            self._har = L._ws.add_stream_ar(sp.COLS, sp.I, tokens * sp.COLS, sp.AROWB, units)

    def run(self, c, x, tw, ids, home):
        ar = c.plan.tier == "stream" and self.layer.cfg.comm_mode == "ar"
        getattr(self, f"_{c.plan.tier}{'_ar' * ar}")(c, x, tw, ids, home)

    def _kernel(self, compile_fn, *args, **kw):
        return _kernel(compile_fn, self.layer.device.index, *args, **kw)

    def _decode(self, c, x, tw, ids, home):
        L, sp, dh, e = self.layer, self.spec, self._dh, self._de
        w, m, ar = L._weights, x.shape[0], L.cfg.comm_mode == "ar"
        M = m if ar else sp.W * m
        assert L._sw2d[0].shape[2] == decode.shared_kp(sp.I), (L._sw2d[0].shape, sp.I)
        st = c.take("decode")
        kernel = self._kernel(decode.compile_decode, sp, **({"MODE": "ar"} if ar else {}), **dict(st.kw))
        w1 = (w.w1, w.w1_delta, w.w1_scale, w.shared_w1, w.shared_w1_scale)
        sync = (dh.land, dh.ltab, dh.xtab, L._err, L.cfg.rank, L._limit_of(M), dh.gpar, dh.dpar)
        ent = () if ar else (e.etab, e.ecnt, e.pcnt, m)
        L._launch(st.label, kernel, x, ids, tw, *w1, *L._w2, *L._sw2d, home, M, *sync, *ent)
        L._path.append(c.take("mark").label)

    def _stream(self, c, x_local, tw, ids, home):
        L, sp = self.layer, self.spec
        cfg, ws, w, dev = L.cfg, L._ws, L._weights, L.device
        world, rank, hn, cols = sp.W, cfg.rank, sp.HN, sp.COLS
        m = x_local.shape[0]
        M = world * m
        limit = L._limit_of(M)
        st = c.take("entry_sort")
        kw = dict(st.kw)
        bm, head = kw["BM"], kw["HEAD"]
        xq, xs, ido, two = ws.entry_views(M, cols)
        n_sort, rows, blocks = _sort_sizes(M, cols, sp.E, bm, True)
        sort = _sort_bufs(rows, blocks, dev)
        loc = torch.empty((M, cols), dtype=torch.int32, device=dev)
        cs = torch.empty((blocks + 1,), dtype=torch.int32, device=dev)
        ws.add_xag()
        ws.add_gcnt(xfer.CH_MAX + self.midag_rows // xfer.ROWS)
        tokens = cfg.max_local_tokens * world
        cap = min(tokens, self.stream_end) * cols
        ws.add_hland(max(min(tokens, plan.tier_end(mate, "ag_rs", Stream)) * (mate.topk + 1)
                         * plan.model_spec(mate).SROWB for mate in self.mates))
        chunks = -(-blocks // CHB_S)
        assert M * cols <= cap and chunks <= xfer.CH_MAX, (M, cap, chunks)
        grid = entry.ag_grid(m, kw["WGS"])
        shared_wgs = -(-(-(-M // bm) * bm) // 256)
        assert grid <= entry.AG_SORT_NWG and n_sort + shared_wgs < entry.AG_SORT_GEN, (grid, n_sort, M)
        ent = self._kernel(entry.compile_entry_sort, sp, BM=bm, HEAD=head)
        args = (ido, two, xq, *sort, loc, xq, xs, home, M, n_sort, rows, x_local, ids, tw, ws.qtab, ws.qepoch, L._err)
        L._launch(st.label, ent, *args, m, rank, limit, grid, cs, ws.gcnt, chunks)
        land = ws.hland.view(-1)[rank * cap * sp.SROWB :]
        st = c.take("gateup_s")
        gu = self._kernel(stream.compile_gateup_s, sp, BM=bm, **dict(st.kw), **self.gateup)
        args = (xq, w.w1, w.w1_delta, land, sort[0], sort[2], sort[3], w.w1_scale, xs, M, w.shared_w1_s,
                w.shared_w1_scale)
        qsync = L._q_sync(blocks * sp.NF, "_qsyncs_g")
        ag = () if head is None else (ws.qtab, ws.qepoch, L._err, m, rank, limit)
        send = (ws.gsdma.desc, ws.htab, ws.gepoch, rank, cap)
        L._launch(st.label, gu, *args, *ag, ws.gcnt, qsync, L._err, limit, cs, *send, blocks)
        st = c.take("down_s")
        down = self._kernel(stream.compile_down_s, sp, BM=bm, **dict(st.kw))
        routes = torch.empty((blocks * bm, hn), dtype=torch.bfloat16, device=dev)
        w2 = L._w2
        args = (ws.hland, w2[0], w2[1], routes, *sort, w2[2], M, ws.gflags, ws.gepoch, L._err, rank,
                cap * sp.SROWB, limit, cs, *L._sw2s, blocks)
        L._launch(st.label, down, *args)
        ws.add_push(cfg.max_local_tokens * hn * 2)
        wgs, stride = 4 * sp.CUS, ws.gpush.shape[1]
        if "NG" in dict(st.kw):
            groups = self._stream_split(c, st, args, routes, loc, M, m, bm, wgs, stride)
        else:
            stage = ws.gstage[: M * hn].view(M, hn)
            rs = self._kernel(xfer.compile_route_sum, N=hn, TOPK=cols, COLS=cols, WGS=wgs, WORLD=world, TW=False)
            L._launch(c.take("route_sum").label, rs, routes, loc, routes, stage, M, rank)
            push = self._kernel(xfer.compile_push, sp, GROUP=0)
            L._launch(c.take("push").label, push, ws.gsdma.desc, stage, ws.gptab, ws.gepoch, rank, m * hn * 2,
                      stride, 0)
            groups = ((0, hn, xfer.push_flag(world, 0)),)
        y = self._kernel(xfer.compile_y, WORLD=world, NP=hn, STRIDE=stride, GROUPS=groups, TOPK=cols, COLS=cols,
                         TW=False, SH=False, WGS=wgs)
        args = (ws.gpush, home, home, ws.gflags, ws.gepoch, L._err, routes, loc, routes, M, rank, limit)
        L._launch(c.take("y").label, y, *args)

    def _stream_split(self, c, st, args, routes, loc, M, m, bm, wgs, stride):
        """The Down of the column groups one launch each, each followed by its route_sum and push: a group's SDMA push
        runs while the next group's Down computes, so only the last (narrow) group's push is left before y."""
        L, sp = self.layer, self.spec
        ws, rank, world, hn, cols = L._ws, L.cfg.rank, sp.W, sp.HN, sp.COLS
        landed = []
        while True:
            kw = dict(st.kw)
            gcols = hn // stream.down_groups(sp, kw["DOWN_H"])
            col0, ncols, gi = kw["G0"] * gcols, kw["NG"] * gcols, len(landed)
            if gi:
                L._launch(st.label, self._kernel(stream.compile_down_s, sp, BM=bm, **kw), *args)
            stage = ws.gstage[M * col0 : M * (col0 + ncols)].view(M, ncols)
            rs = self._kernel(xfer.compile_route_sum, N=ncols, TOPK=cols, COLS=cols, WGS=wgs, WORLD=world, PITCH=hn,
                              COL0=col0, TW=False)
            L._launch(c.take("route_sum").label, rs, routes, loc, routes, stage, M, rank)
            push = self._kernel(xfer.compile_push, sp, GROUP=gi)
            L._launch(c.take("push").label, push, ws.gsdma.desc, stage, ws.gptab, ws.gepoch, rank, m * ncols * 2,
                      stride, m * col0 * 2)
            landed.append((col0, ncols, xfer.push_flag(world, gi)))
            if c.next != "down_s":
                return tuple(landed)
            st = c.take("down_s")

    def _stream_ar(self, c, x_all, tw_all, ids_all, out_all):
        L, sp, har = self.layer, self.spec, self._har
        w, dev, rank, cols = L._weights, L.device, L.cfg.rank, sp.COLS
        limit, slot, par = L._limit_of(x_all.shape[0]), har.land.shape[2], har.lpar
        while c.next == "chunk":
            part = slice(*dict(c.take("chunk").kw)["rows"])
            x, out = x_all[part], out_all[part]
            ids, tw = _prep_routes(ids_all[part]), _prep_routes(tw_all[part])
            M = x.shape[0]
            st = c.take("prep")
            bm = dict(st.kw)["BM"]
            n_sort, rows, blocks = _sort_sizes(M, cols, sp.E, bm, True)
            sort = _sort_bufs(rows, blocks, dev)
            loc = torch.empty((M, cols), dtype=torch.int32, device=dev)
            xq = torch.empty((M, sp.H), dtype=torch.float8_e4m3fnuz, device=dev)
            xs = torch.empty((M,), dtype=torch.float32, device=dev)
            prep = self._kernel(entry.compile_stream_prep, H=sp.H, TOPK=cols, E=sp.E, BM=bm)
            L._launch(st.label, prep, ids, tw, x, *sort, loc, xq, xs, out, M, n_sort, rows)
            st = c.take("gateup_s")
            gu = self._kernel(stream.compile_gateup_s, sp, BM=bm, MODE="ar", **dict(st.kw), **self.gateup)
            qsync = L._q_sync(blocks)
            args = (xq, w.w1, w.w1_delta, har.land[0, rank], sort[0], sort[2], sort[3], w.w1_scale, xs, M,
                    w.shared_w1_s, w.shared_w1_scale)
            L._launch(st.label, gu, *args, qsync, qsync, L._err, limit, har.ptab, par, sp.W * slot, blocks)
            st = c.take("down_s")
            down = self._kernel(stream.compile_down_s, sp, BM=bm, MODE="ar", **dict(st.kw))
            routes = torch.empty((blocks * bm, sp.HN), dtype=torch.bfloat16, device=dev)
            w2 = L._w2
            args = (har.land, w2[0], w2[1], routes, *sort, w2[2], M, par, par, L._err, rank, slot, limit, sort[2])
            L._launch(st.label, down, *args, *L._sw2s, blocks)
            cat = self._kernel(xfer.compile_cat_lamport, WORLD=sp.W, NP=sp.HN, COLS=cols, UNITS=har.upar.numel(),
                               ROWB=sp.AROWB)
            sync = (har.xtab, har.upar, L._err, M, rank, limit, har.land, par, slot)
            L._launch(c.take("cat").label, cat, loc, routes, out, *sync)

    def _entry(self, c, x, tw, ids, local):
        L, sp = self.layer, self.spec
        ws, rank, m, width = L._ws, L.cfg.rank, x.shape[0], ids.shape[1]
        M = sp.W * m
        xq, xs, ido, two = ws.entry_views(M, width)
        own = slice(rank * m, (rank + 1) * m)
        q, s = xq[own], xs[own]
        L._launch(c.take("own_quant").label, self._kernel(common.compile_row_quant_fp8, sp.H), x, q, s, m)
        local.quantized(q, s)
        ws.add_midag(self.midag_rows, prefill.land_row_bytes(sp.I))
        ws.add_xorder(max(mate.experts for mate in self.mates))
        perm, limit = ws.xperm[:m], L._limit_of(M)
        order = self._kernel(xfer.compile_x_order, WORLD=sp.W, TOPK=sp.TOPK, COLS=width, E=sp.E)
        L._launch(c.take("x_order").label, order, ids, perm, ws.xtab, rank, m)
        src = ws.xstage[:m]
        torch.index_select(q.view(torch.int64), 0, perm, out=src.view(torch.int64))
        send = self._kernel(xfer.compile_x_send, sp)
        L._launch(c.take("x_send").label, send, ws.gsdma.desc, src, ws.qtab, ws.gtab, ws.gepoch, L._err, rank, m, limit)
        st = c.take("quant_ag")
        grid = entry.ag_grid(m, dict(st.kw)["WGS"])
        ag = entry.compile_quant_ag(WORLD=sp.W, H=sp.H, WIDTH=width)
        L._launch(st.label, ag, x, ids, tw, xq, xs, ido, two, ws.qtab, ws.qepoch, L._err, m, rank, limit, grid)
        return xq, xs, ido, two

    def _prefill(self, c, x_local, tw, ids, home):
        L, sp = self.layer, self.spec
        cfg, ws, w, dev = L.cfg, L._ws, L._weights, L.device
        world, rank, hn, cols = sp.W, cfg.rank, sp.HN, sp.COLS
        m = x_local.shape[0]
        M = world * m
        limit = L._limit_of(M)
        local = _SharedLocal(L, c, x_local, ids, tw)
        xq, xs, ido, two = self._entry(c, x_local, tw, ids, local)
        loc = local.launch(M)
        counts, st = c.take("prep_count"), c.take("prep")
        n_sort, rows, blocks = _sort_sizes(M, cols, sp.E, 64, False)
        sort = _sort_bufs(rows, blocks, dev)
        es = 256 * -(-sp.E // 256)
        if getattr(L, "_sort_cnt", None) is None or L._sort_cnt.numel() < n_sort * es:
            L._sort_cnt = torch.empty((entry._PREP_SORT_WGS * es,), dtype=torch.int32, device=dev)
        kw = {"H": sp.H, "TOPK": cols, "E": sp.E, "BM": 64}
        args = (ido, two, xq, *sort, loc, L._sort_cnt, xs, home, M, n_sort, rows)
        L._launch(counts.label, self._kernel(entry.compile_stream_prep, **kw, SPLIT=1), *args)
        L._launch(st.label, self._kernel(entry.compile_stream_prep, **kw, SPLIT=2), *args)
        routes = local.routes
        assert ws.growb == sp.ROWB and ws.grows % 64 == 0, (ws.growb, sp.ROWB, ws.grows)
        assert xfer.chunks_max(ws.grows, CHB) <= xfer.CH_MAX, ws.grows
        send = self._kernel(xfer.compile_send, sp)
        L._launch(c.take("send").label, send, ws.gsdma.desc, sort[3], ws.gcnt, ws.gtab, ws.gepoch, L._err, rank,
                  ws.grows, limit)
        land = ws.gland.view(-1)[rank * ws.grows * sp.ROWB :]
        if getattr(L, "_gu_tick", None) is None:
            L._gu_tick = torch.zeros((2 * prefill.TICK_WORDS,), dtype=torch.int32, device=dev)
        gu = (xq, w.w1, w.w1_delta, land, ws.gcnt, sort[0], sort[2], sort[3], w.w1_scale, xs, L._gu_tick, ws.xrow,
              ws.xneed, ws.gflags, ws.gepoch, L._err, M, rank, limit)
        if c.next == "gateup_lm":
            L._launch(c.take("gateup_lm").label, self._kernel(prefill.compile_gateup_lm, sp), *gu)
        tiles = torch.empty((blocks,), dtype=torch.int32, device=dev)
        st = c.take("lm_tiles")
        P = dict(st.kw)["P"]
        short = P == 4 and self.down_short
        n_tiles = torch.empty((2 if short else 1,), dtype=torch.int32, device=dev)
        split = {"SPLIT": True} if short else {}
        L._launch(st.label, self._kernel(prefill.compile_lm_tiles, E=sp.E, P=P, **split), sort[2], sort[3], tiles,
                  n_tiles)
        local.down()
        cout = routes[:rows].view(-1)[: rows * hn].view(rows, hn)
        w2, sync = L._w2, (ws.gflags, ws.gepoch, L._err)
        ws.add_push(cfg.max_local_tokens * hn * 2)
        stride, groups, landed = ws.gpush.shape[1], c.plan.row.groups, []
        beside, last = groups[-2][0] != groups[-1][0] and not c.plan.row.merged, len(groups) - 1
        while c.next in ("merged_lm", "down_lm"):
            st = c.take(c.next)
            kw = dict(st.kw)
            gi, col0, ncols = len(landed), kw["CB0"] * kw["CB"], kw["NCB"] * kw["CB"]
            if short and kw["CB"] == 256:
                kw["SHORT"] = True
            if st.role == "merged_lm":
                lm = self._kernel(prefill.compile_merged_lm, sp, P=P, **kw)
                L._launch(st.label, lm, *gu, ws.gland, w2[0], w2[1], cout, w2[2], tiles, n_tiles, ws.grows)
            else:
                lm = self._kernel(prefill.compile_down_lm, sp, P=P, **kw)
                args = (ws.gland, w2[0], w2[1], cout, sort[0], sort[2], w2[2], tiles, n_tiles, *sync, M, rank, ws.grows)
                L._launch(st.label, lm, *args, limit)
            stage = ws.gstage[M * col0 : M * (col0 + ncols)].view(M, ncols)
            rs = self._kernel(xfer.compile_route_sum, N=ncols, TOPK=sp.TOPK, COLS=cols, WGS=4 * sp.CUS,
                              WORLD=world, PITCH=hn, COL0=col0)
            push = self._kernel(xfer.compile_push, sp, GROUP=gi)
            side = beside and gi < last
            if side:
                done = torch.cuda.Event()
                done.record(local.current)
                local.side.wait_event(done)
            elif beside:
                local.current.wait_stream(local.side)
            with torch.cuda.stream(local.side if side else local.current):
                L._launch(c.take("route_sum").label, rs, cout, loc, two, stage, M, rank)
                L._launch(c.take("push").label, push, ws.gsdma.desc, stage, ws.gptab, ws.gepoch, rank,
                          m * ncols * 2, stride, m * col0 * 2)
            landed.append((col0, ncols, xfer.push_flag(world, gi)))
        y = self._kernel(xfer.compile_y, WORLD=world, NP=hn, STRIDE=stride, GROUPS=tuple(landed), TOPK=sp.TOPK,
                         COLS=cols, WGS=4 * sp.CUS)
        local.join()
        args = (ws.gpush, routes[rows : rows + m], home, ws.gflags, ws.gepoch, L._err, cout, loc, two, M, rank, limit)
        L._launch(c.take("y").label, y, *args)
        L._path.append(c.take("mark").label)
