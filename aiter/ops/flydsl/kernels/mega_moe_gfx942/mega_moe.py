# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MegaMoEGfx942: the EP4 / EP8 a8w4 / a8w8_ptpc MegaMoE layer for gfx942 (MI300X /
MI325X, MI308X), shaped like MegaMoEV2. main (``main.py``) and the hybrid path
(``hybrid.py``: main tasks and large_M's 256-row tasks, ``large_m/``) run quant, prep,
plan, the persistent mega kernel (``mega.py``) and finish per call, on shared row
buffers; small_M (``small_m.py``) one kernel per decode-sized call, which needs the
whole GPU. ``forward(..., counts=)`` takes the path ``route_policy`` (``routes.py``)
picks for every rank's rows. Every rank builds the same instances in the same order and
makes the same calls; a rank can receive every route, so none is dropped.

Buffers: the main path at max_tok_per_rank 2048 / 4096 / 8192 / 16384 (EP8, top-6; EP4
about half, top-8 about 4/3) takes 0.42 / 0.82 / 1.63 / 3.24 GiB of the MORI heap plus
0.21 / 0.41 / 0.81 / 1.62 GiB of device memory; the hybrid path shares them and adds
0.02 / 0.04 / 0.07 / 0.15 GiB of device memory (its transposed scales); small_M 0.18 GiB
of the MORI heap at 128 tokens per rank. A capacity the kernels cannot address is
refused before any allocation. Numerics: x is quantized to FP8 per 1x128
(``x_quant="per_1x128"``) or per token (``"per_token"``: one scale per row, faster;
values more than about 2^15 below their row's amax, not their 128-column group's, fall
into FP8's subnormals); per 1x128 the GEMM accumulators rescale by the ratio of
consecutive 128-K group scales (a row's x scales must not drop by more than about 2^99
along K), except in large_M's tasks, which add each group's sum times its scale and
apply W's per-channel scale after the K loop (their running sums along K must stay
below 2^123 times the W channel's largest scale). GEMM1's output is quantized per
1x128; every FP8 quantizer scales by max(amax, 2^-117) / 240.

``quant="a8w8_ptpc"`` (main and hybrid paths, no small_M) takes fp8 experts in aiter's
(16, 16) preshuffle with f32 per-output-channel scales (vLLM's PTPC FP8 MoE), which the
GEMM epilogues apply.
"""

import dataclasses
import warnings
import weakref
from contextlib import nullcontext

import torch

from . import weights as _weights
from .protocol import BUFFER_BYTES_MAX, EP_SIZES, layer_takes
from .routes import HYBRID, MAIN, ROUTES, SMALL_M, RoutePolicy, policy_for

# gfx942 GPUs, CUs -> XCDs (the grids and the 8 per-XCD task queues follow them)
_XCDS = {304: 8, 80: 4}
# x's (GEMM1 activation's) FP8 quantization, as aiter's QuantType per_1x128 / per_Token
X_QUANTS = ("per_1x128", "per_token")
# a8w4: mxfp4 experts (fd2 W); a8w8_ptpc: fp8 experts, f32 per-channel scales
QUANTS = ("a8w4", "a8w8_ptpc")


def device_cus():
    """The current device's CUs (which the grids get; not CU_NUM, which may name another
    GPU to pick tuned configs)."""
    return torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count


def eligible(
    *, world_size, model_dim, inter_dim, experts, topk, quant="a8w4", act="silu"
):
    """Whether this build runs the layer: gfx942 with 304 or 80 CUs, EP4 / EP8, a8w4
    or a8w8_ptpc silu, the MoE layer of DeepSeek-V4-Flash, MiMo-V2.6-Flash,
    DeepSeek-V4.1-Flash or Muse Spark (``protocol.layer_takes``; up to half as many
    redundant experts, world_size dividing the sum), a rank's w1 below 2 GiB (i32 W
    offsets)."""
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if world_size not in EP_SIZES or experts % world_size or quant not in QUANTS:
        return False
    # a8w4: two fp4 values a byte
    w1_bytes = experts // world_size * 2 * inter_dim * model_dim
    w1_bytes //= 2 if quant == "a8w4" else 1
    return (
        get_gfx_runtime() == "gfx942"
        and device_cus() in _XCDS
        and layer_takes(model_dim, inter_dim, experts, topk)
        and w1_bytes < BUFFER_BYTES_MAX
        and act == "silu"
    )


def _mtype_local():
    """amdgpu's MTYPE of local VRAM (0: RW, the default), None where unreadable."""
    try:
        with open("/sys/module/amdgpu/parameters/mtype_local") as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def _on(stream):
    """A call's stream context: ``stream`` None (the current stream), a torch stream,
    an fx.Stream or a raw handle, as MegaMoEV2 takes them."""
    if stream is None:
        return nullcontext()
    from ..tensor_shim import torch_stream

    return torch.cuda.stream(torch_stream(stream))


def _bound(name, key):
    """MegaMoEV2's bound-weight attribute ``name``, read-only here: assigning it would
    not rebind the layer, ``bind_weights`` does."""

    def refuse(self, value):
        raise AttributeError(
            f"{name}: MegaMoEGfx942 binds weights with bind_weights(w1, w1_scale, w2, "
            "w2_scale)"
        )

    return property(lambda self: self._W[key], refuse)


class MegaMoEGfx942:
    """One rank's EP4 / EP8 a8w4 / a8w8_ptpc MoE layer (construction is collective); a call runs on
    the current stream (or ``stream``) of the layer's device. Calls on one instance, on
    every path, must be ordered on one stream: a call's flags carry an epoch that only
    the previous call's last kernel advances (batches that overlap need their own
    instances). main and the hybrid path add every rank's rows into the output with
    BF16 atomics in no fixed order, so their output is not bitwise reproducible from
    run to run; small_M sums a token's rows in slot order and is. It holds the main path,
    the hybrid path (``hybrid.py``; not with ``large_m_enabled=False``, which also
    turns ``route_policy.hybrid`` off; None: built) and small_M up
    to max(``small_m_mtprs``) tokens per rank (none by default). ``route`` picks
    small_M, the hybrid path where ``route_policy.hybrid``, and the main path where the
    counts or max_tokens make ``route_policy.hybrid_main_only`` (a hybrid call there
    runs main tasks only). These picks need the counts: a call without counts or
    max_tokens runs the hybrid path with every large_M task its split takes (main where
    the policy has no hybrid), never small_M. ``x_quant``: x's FP8 scales, "per_1x128"
    (one per 128 columns) or "per_token" (one per row, every path;
    ``forward_prequant`` then takes scales [T, 1]). ``check_route`` (debugging) has
    every call compare the ranks' paths first. The waits across XCDs invalidate only
    the L1: they need local VRAM mapped MTYPE_RW (amdgpu.mtype_local=0, the default),
    whose L2 lines probes keep coherent.

    ``post_gemm2_rmsnorm`` (main and hybrid paths, no small_M): a call returns
    sum_k w_k * rms_norm(g * y_k), each route's GEMM2 row y_k scaled by the bf16
    ``post_gemm2_rms_weight`` g the call passes (1 + g with
    ``post_gemm2_rms_zero_centered``) and normalized before the weighted sum, as
    MegaMoEV2's (Muse Spark's post-expert norm). The route rows take Tcap * topk * H *
    2 bytes more of the MORI heap.
    """

    # MegaMoEV2's bound weights (callers that assign them get an error, not a no-op)
    _s1_w1 = _bound("_s1_w1", "w1")
    _s1_w1_scale = _bound("_s1_w1_scale", "w1_scale")
    w2 = _bound("w2", "w2")
    w2_scale = _bound("w2_scale", "w2_scale")

    def __init__(
        self,
        *,
        rank,
        world_size,
        model_dim,
        inter_dim,
        experts,
        topk,
        w1,
        w1_scale,
        w2,
        w2_scale,
        max_tok_per_rank,
        quant="a8w4",
        act="silu",
        swiglu_limit=0.0,
        small_m_mtprs=(),
        large_m_enabled=None,
        route_policy=None,
        check_route=False,
        x_quant="per_1x128",
        post_gemm2_rmsnorm=False,
        post_gemm2_rms_zero_centered=False,
    ):
        if not eligible(
            world_size=world_size,
            model_dim=model_dim,
            inter_dim=inter_dim,
            experts=experts,
            topk=topk,
            quant=quant,
            act=act,
        ):
            raise ValueError(
                "MegaMoEGfx942 runs gfx942 (304 or 80 CUs), EP4 or EP8, a8w4 or "
                "a8w8_ptpc silu, H 4096, I 2048, 256 experts, top-6 or top-8, H 5120, "
                "I 2304, 384 experts, top-6, or H 4096, I 4096, 256 experts, top-8 "
                "(plus up to half as many redundant experts), a "
                "rank's w1 below 2 GiB; got "
                f"world_size={world_size} "
                f"model_dim={model_dim} inter_dim={inter_dim} experts={experts} "
                f"topk={topk} quant={quant} act={act}"
            )
        if max_tok_per_rank <= 0:
            raise ValueError(f"max_tok_per_rank={max_tok_per_rank} must be positive")
        if swiglu_limit < 0:
            raise ValueError(f"swiglu_limit={swiglu_limit} must be non-negative")
        if route_policy is not None and not isinstance(route_policy, RoutePolicy):
            raise TypeError(f"route_policy {route_policy!r}: expected a RoutePolicy")
        if x_quant not in X_QUANTS:
            raise ValueError(f"x_quant={x_quant!r}: expected one of {X_QUANTS}")
        mtype = _mtype_local()
        if mtype not in (None, 0):
            warnings.warn(
                f"amdgpu.mtype_local={mtype}: MegaMoEGfx942's waits across XCDs need "
                "local VRAM mapped MTYPE_RW (amdgpu.mtype_local=0, the default)",
                RuntimeWarning,
                stacklevel=2,
            )
        large_on = large_m_enabled is None or bool(large_m_enabled)

        self._cus = device_cus()
        self._xcds = _XCDS[self._cus]
        self.rank, self.world_size = int(rank), int(world_size)
        self.model_dim, self.inter_dim = int(model_dim), int(inter_dim)
        self.experts, self.topk = int(experts), int(topk)
        self.mtpr = int(max_tok_per_rank)
        self.x_quant = x_quant
        self.quant = quant
        self._post_norm = bool(post_gemm2_rmsnorm)
        self._post_norm_zero_centered = bool(post_gemm2_rms_zero_centered)
        policy = route_policy or policy_for(
            cus=self._cus,
            world_size=self.world_size,
            model_dim=self.model_dim,
            inter_dim=self.inter_dim,
            experts=self.experts,
            topk=self.topk,
        )
        if not large_on:
            policy = dataclasses.replace(policy, hybrid=False)
        self.route_policy = policy
        self.dev = torch.device("cuda", torch.cuda.current_device())
        self._check_routes = bool(check_route)
        from .host import ExtendRuntime, Layer, RowBuffers

        # As MegaMoEV2: a limit of 0 means no clamp.
        layer = Layer(
            self.rank,
            self.world_size,
            self.model_dim,
            self.inter_dim,
            self.experts,
            self.topk,
            self.mtpr,
            float(swiglu_limit),
            self._cus,
            self._xcds,
            x_quant == "per_token",
            quant == "a8w8_ptpc",
            self._post_norm,
        )
        self._no_route = torch.full((), -1, dtype=torch.int32, device=self.dev)
        self._weights = {}
        self._W = self._weight_dict(w1, w1_scale, w2, w2_scale)
        small_mtpr = max((int(m) for m in small_m_mtprs), default=0)
        if small_mtpr < 0:
            raise ValueError(f"small_m_mtprs={small_m_mtprs}: expected sizes >= 0")
        if small_mtpr and quant != "a8w4":
            raise ValueError(f"small_M runs a8w4 only (quant={quant!r})")
        if small_mtpr and self._post_norm:
            raise ValueError("small_M has no post_gemm2_rmsnorm")
        rows = self._check_capacities(layer, small_mtpr)
        tokens = 1 << layer.token_shift
        shared = RowBuffers(
            rows,
            tokens,
            self.model_dim,
            self.inter_dim,
            layer.x_groups,
            tokens * self.topk if self._post_norm else 0,
        )
        self._main = ExtendRuntime(layer, "main", shared)
        self._hybrid = None
        if large_on:
            self._hybrid = ExtendRuntime(layer, "hybrid", shared)
        self._small, self._small_mtpr = None, small_mtpr
        if small_mtpr:
            from .small_m import SmallMRuntime

            self._small = SmallMRuntime(layer, self.world_size * small_mtpr)

    def _check_capacities(self, layer, small_mtpr):
        """Refuse a capacity the kernels cannot address before the first collective
        allocation -> the receive rows the extend paths need."""
        from .host import ExtendRuntime

        rows = ExtendRuntime.check_capacity(layer, "main")
        if small_mtpr:
            from .small_m import SmallMRuntime

            SmallMRuntime.check_capacity(layer, self.world_size * small_mtpr)
        return rows

    # ---- weights ---------------------------------------------------------------

    @staticmethod
    def prepare_weights(w1, w1_scale, w2, w2_scale, *, quant="a8w4"):
        """One layer's local experts in aiter's a16w4 preshuffle (w1 with gate_up=False)
        -> ``(w1, w1_scale, w2, w2_scale)`` in the kernels' fd2 form, once per layer;
        ``quant="a8w8_ptpc"``: fp8 experts in aiter's (16, 16) preshuffle with f32
        per-channel scales, checked and taken as they are (the scales flattened)."""
        if quant == "a8w8_ptpc":
            return _weights.prepare_weights_ptpc(w1, w1_scale, w2, w2_scale)
        if quant != "a8w4":
            raise ValueError(f"quant={quant!r}: expected one of {QUANTS}")
        return _weights.prepare_weights(w1, w1_scale, w2, w2_scale)

    def _weight_dict(self, w1, w1_scale, w2, w2_scale):
        """The kernels' weight arguments. The four tensors are checked the first time
        they are bound (by object and address); the cache holds no reference to them,
        and the entries of freed tensors go at the next miss."""
        ts = (w1, w1_scale, w2, w2_scale)
        key = tuple((id(t), t.data_ptr()) for t in ts)
        hit = self._weights.get(key)
        if hit is None or any(r() is not t for r, t in zip(hit[0], ts)):
            # a freed tensor's id and address can come back with another tensor
            self._weights = {
                k: v
                for k, v in self._weights.items()
                if all(r() is not None for r in v[0])
            }
            self._check_weights(*ts)
            # a8w8_ptpc: the per-channel factors pW1Exp / pW2Exp are the f32 scales
            # themselves, taken from the call: held here, they would keep the entry's
            # keys alive
            exps = None
            if self.quant == "a8w4":
                exps = (
                    _weights.tail_exp(w1, w1_scale),
                    _weights.tail_exp(w2, w2_scale),
                )
            hit = (tuple(weakref.ref(t) for t in ts), exps)
            self._weights[key] = hit
        exps = hit[1] or (w1_scale, w2_scale)
        return {
            "w1": w1,
            "w1_scale": w1_scale,
            "w1_exp": exps[0],
            "w2": w2,
            "w2_scale": w2_scale,
            "w2_exp": exps[1],
        }

    def _check_weights(self, w1, w1_scale, w2, w2_scale):
        """``prepare_weights``' output for this rank's experts, contiguous on its
        device."""
        E, H, I = self.experts // self.world_size, self.model_dim, self.inter_dim
        if self.quant != "a8w4":
            want = (
                ("w1", w1, (E, 2 * I, H), torch.float8_e4m3fnuz),
                ("w1_scale", w1_scale, (E * 2 * I,), torch.float32),
                ("w2", w2, (E, H, I), torch.float8_e4m3fnuz),
                ("w2_scale", w2_scale, (E * H,), torch.float32),
            )
            for name, t, shape, dtype in want:
                if tuple(t.shape) != shape or t.dtype != dtype or not t.is_contiguous():
                    raise ValueError(
                        f"{name} {t.dtype} {tuple(t.shape)}: expected contiguous "
                        f"{dtype} {shape} (prepare_weights(..., quant={self.quant!r}) "
                        "output)"
                    )
                if t.device != self.dev:
                    raise ValueError(
                        f"{name} is on {t.device}, the layer on {self.dev}"
                    )
            return
        want = (
            ("w1", w1, (E, 2 * I, H // 2)),
            ("w1_scale", w1_scale, (E * 2 * I * (H // 32 + 4),)),
            ("w2", w2, (E, H, I // 2)),
            ("w2_scale", w2_scale, (E * H * (I // 32 + 4),)),
        )
        for name, t, shape in want:
            ok = t.dim() == len(shape) and tuple(t.shape) == shape
            if len(shape) == 1:
                ok = t.numel() == shape[0]
            if not ok or t.element_size() != 1 or not t.is_contiguous():
                raise ValueError(
                    f"{name} {t.dtype} {tuple(t.shape)}: expected contiguous bytes "
                    f"{shape} (prepare_weights output)"
                )
            if t.device != self.dev:
                raise ValueError(f"{name} is on {t.device}, the layer on {self.dev}")

    def bind_weights(self, w1, w1_scale, w2, w2_scale):
        self._W = self._weight_dict(w1, w1_scale, w2, w2_scale)

    def bind_layer(self, layer_slot, w1, w1_scale, w2, w2_scale):
        self.bind_weights(w1, w1_scale, w2, w2_scale)

    def select_layer_state(self, layer_slot):
        """No per-layer protocol state on gfx942."""

    def preload_aot_bundles(self):
        """No AOT bundles yet: the kernels compile on the first call."""

    # ---- paths -------------------------------------------------------------------

    @property
    def small_m_mtpr(self):
        """Largest per-rank token count ``forward_small_m`` accepts (0: off)."""
        return self._small_mtpr

    @property
    def large_m_available(self):
        """Whether the hybrid path, which runs large_M's tasks, is built
        (``large_m_enabled``), as MegaMoEV2's large-input route."""
        return self._hybrid is not None

    def route(self, counts=None, *, max_tokens=None, prequant=False):
        """The path (``routes.SMALL_M``, ``MAIN`` or ``HYBRID``)
        ``forward`` (with ``prequant``: ``forward_prequant``, no small_M) runs a call
        on: ``route_policy``'s pick for ``counts``, every EP rank's rows (the same list
        on every rank), or for ``max_tokens`` on every rank (MegaMoEV2's form); neither:
        the hybrid path where the policy takes it (no small_M or main-only pick, which
        need the rows), else main.
        """
        if counts is None and max_tokens is None:
            return HYBRID if self.route_policy.hybrid else MAIN
        if counts is not None and max_tokens is not None:
            raise ValueError("pass counts or max_tokens, not both")
        if counts is None:
            counts = (int(max_tokens),) * self.world_size
        counts = self._counts(counts)
        small = 0 if prequant or self._small is None else self._small_mtpr
        return self.route_policy.pick(counts, small_rows=small)

    def _counts(self, counts):
        counts = [int(c) for c in counts]
        if len(counts) != self.world_size or min(counts) < 0 or max(counts) > self.mtpr:
            raise ValueError(
                f"counts {counts}: one row count per EP rank ({self.world_size}), each "
                f"in [0, {self.mtpr}] (max_tok_per_rank)"
            )
        return counts

    def _pick(self, rows, counts, max_tokens, route, prequant):
        """-> (path, rows of the busiest rank or None) of a call with ``rows`` rows on
        this rank; refuses a path the instance does not hold."""
        if route is None:
            route = self.route(counts, max_tokens=max_tokens, prequant=prequant)
        elif route not in ROUTES:
            raise ValueError(f"route={route!r}: one of {ROUTES}")
        busiest = None
        if counts is not None:
            busiest = max(max(c, 1) for c in self._counts(counts))
        elif max_tokens is not None:
            busiest = max(int(max_tokens), 1)
        if busiest is not None and rows > busiest:
            raise ValueError(
                f"this rank passes {rows} rows, the counts say at most {busiest}"
            )
        if route == SMALL_M and (prequant or self._small is None):
            raise ValueError(
                "small_M is off (small_m_mtprs)"
                if self._small is None
                else "forward_prequant has no small_M"
            )
        if route == HYBRID and self._hybrid is None:
            raise ValueError("the hybrid path is not built (large_m_enabled=False)")
        if self._check_routes:
            self._check_route(route)
        return route, busiest

    def _check_route(self, route):
        """``check_route=True``: the ranks' paths compared over torch.distributed's
        default group (outside graph capture), so that differing counts raise."""
        import torch.distributed as dist

        if (
            not dist.is_initialized()
            or dist.get_world_size() != self.world_size
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        i = ROUTES.index(route)
        t = torch.tensor([i, -i], dtype=torch.int32, device=self.dev)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        if int(t[0]) != -int(t[1]):
            raise RuntimeError(
                f"the EP ranks pick paths {ROUTES[-int(t[1])]} to {ROUTES[int(t[0])]}: "
                "their counts differ"
            )

    # ---- calls -------------------------------------------------------------------

    def _routes(self, x, topk_ids, wts):
        """The routes as int32 ids (out-of-range ids -1) and f32 weights."""
        # The kernels launch on the current device's stream with raw pointers.
        if torch.cuda.current_device() != self.dev.index:
            raise ValueError(
                f"the current device is cuda:{torch.cuda.current_device()}, the layer "
                f"is on {self.dev}"
            )
        T = x.shape[0]
        for name, t in (("x", x), ("topk_ids", topk_ids), ("wts", wts)):
            if t.device != self.dev:
                raise ValueError(f"{name} is on {t.device}, the layer on {self.dev}")
        if (
            x.dim() != 2
            or x.shape[1] != self.model_dim
            or any(tuple(t.shape) != (T, self.topk) for t in (topk_ids, wts))
        ):
            raise ValueError(
                f"x {tuple(x.shape)}, topk_ids {tuple(topk_ids.shape)}, wts "
                f"{tuple(wts.shape)}: expected [T, {self.model_dim}], "
                f"[T, {self.topk}], [T, {self.topk}]"
            )
        # Out-of-range ids are no routes, as in MegaMoEV2 (sglang marks padding rows with
        # id == experts); the kernels skip negative ids only. Wider ids are clamped
        # first: narrowing would turn +-2^32 into expert 0.
        if topk_ids.dtype != torch.int32:
            topk_ids = topk_ids.clamp(-1, self.experts).to(torch.int32)
        ids = torch.where(topk_ids < self.experts, topk_ids, self._no_route)
        return ids.contiguous(), wts.to(torch.float32).contiguous()

    def forward(
        self,
        x_bf16,
        wts,
        topk_ids,
        *,
        counts=None,
        max_tokens=None,
        route=None,
        stream=None,
        slice_output=True,
        mask_invalid_slots=None,
        post_gemm2_rms_weight=None,
        post_gemm2_rms_eps=1e-6,
    ):
        """x bf16 [T, H], wts f32 [T, topk], topk_ids int32 (or int64) [T, topk] -> bf16
        [T, H], a view of a buffer the next call overwrites, on ``route`` or the path
        ``route(counts, max_tokens=)`` picks. Invalid ids are always skipped and the
        output always sliced (``mask_invalid_slots`` / ``slice_output``: no effect).
        ``post_gemm2_rms_weight``: bf16 [H], with ``post_gemm2_rmsnorm`` (the class
        docstring)."""
        T = int(x_bf16.shape[0])
        norm = self._norm(post_gemm2_rms_weight, post_gemm2_rms_eps)
        if T > self.mtpr:
            raise ValueError(f"{T} rows: at most max_tok_per_rank={self.mtpr}")
        if x_bf16.dtype != torch.bfloat16:
            raise TypeError(f"x is {x_bf16.dtype}, forward takes bfloat16")
        route, busiest = self._pick(T, counts, max_tokens, route, prequant=False)
        if route == SMALL_M:
            need = self._small_mtpr if busiest is None else busiest
            return self.forward_small_m(
                x_bf16, wts, topk_ids, max_tokens=need, stream=stream
            )
        with _on(stream):
            ids, w = self._routes(x_bf16, topk_ids, wts)
            main_only = self._main_only(route, counts, max_tokens)
            return self._extend(route).forward(
                x_bf16, ids, w, self._W, main_only=main_only, norm=norm
            )

    __call__ = forward

    def _norm(self, weight, eps):
        """The post-GEMM2 RMSNorm's (weight, eps, zero_centered) of a call (None:
        none); refuses a weight without post_gemm2_rmsnorm and none with it."""
        if not self._post_norm:
            if weight is not None:
                raise ValueError(
                    "post_gemm2_rms_weight: the layer has no post_gemm2_rmsnorm"
                )
            return None
        H = self.model_dim
        if (
            weight is None
            or tuple(weight.shape) != (H,)
            or weight.dtype != torch.bfloat16
            or weight.device != self.dev
        ):
            raise ValueError(
                f"post_gemm2_rmsnorm: expected a bf16 [{H}] post_gemm2_rms_weight on "
                f"{self.dev}"
            )
        return weight.contiguous(), float(eps), self._post_norm_zero_centered

    def _extend(self, route):
        """The ExtendRuntime of a path other than small_M."""
        return self._hybrid if route == HYBRID else self._main

    def _main_only(self, route, counts, max_tokens):
        """Whether a call on ``route`` with ``counts`` (or ``max_tokens`` on every rank)
        runs main tasks only (the hybrid path, ``route_policy.hybrid_main_only``)."""
        if route != HYBRID or (counts is None and max_tokens is None):
            return False
        if counts is None:
            counts = (int(max_tokens),) * self.world_size
        return self.route_policy.hybrid_main_only(self._counts(counts))

    def forward_prequant(
        self,
        x_q,
        scales,
        wts,
        topk_ids,
        *,
        counts=None,
        max_tokens=None,
        route=None,
        stream=None,
        slice_output=True,
        mask_invalid_slots=None,
        post_gemm2_rms_weight=None,
        post_gemm2_rms_eps=1e-6,
    ):
        """``forward`` on x already quantized (x_q float8_e4m3fnuz [T, H], ``scales``
        f32 [T, H / 128] per 1x128, or [T, 1] with ``x_quant="per_token"``), on the main
        path or the hybrid path (slice_output, mask_invalid_slots: no effect)."""
        T, H = x_q.shape
        norm = self._norm(post_gemm2_rms_weight, post_gemm2_rms_eps)
        if T > self.mtpr:
            raise ValueError(f"{T} rows: at most max_tok_per_rank={self.mtpr}")
        shape = (T, 1 if self.x_quant == "per_token" else H // 128)
        if x_q.dtype != torch.float8_e4m3fnuz or scales.dtype != torch.float32:
            raise TypeError(
                f"x_q {x_q.dtype} / scales {scales.dtype}: expected "
                "float8_e4m3fnuz / float32"
            )
        if tuple(scales.shape) != shape or scales.device != self.dev:
            raise ValueError(
                f"scales {tuple(scales.shape)} on {scales.device}: expected "
                f"{shape} on {self.dev}"
            )
        route, _ = self._pick(T, counts, max_tokens, route, prequant=True)
        with _on(stream):
            ids, w = self._routes(x_q, topk_ids, wts)
            main_only = self._main_only(route, counts, max_tokens)
            return self._extend(route).forward(
                x_q, ids, w, self._W, scales, main_only=main_only, norm=norm
            )

    def forward_small_m(
        self, x_bf16, wts, topk_ids, *, max_tokens, stream=None, slice_output=True
    ):
        """MegaMoEV2's small-input call; ``max_tokens``: the most rows on any rank (the
        same on every rank), which on MI308X also picks the kernel variant. Its kernel
        spins on its peers and needs every CU: its whole grid must be resident at once,
        so nothing may run on another stream (or under a CU mask) meanwhile."""
        if self._small is None:
            raise RuntimeError("the small-input path is off (small_m_mtprs)")
        if x_bf16.dtype != torch.bfloat16:
            raise TypeError(f"x is {x_bf16.dtype}, forward_small_m takes bfloat16")
        need = int(max_tokens)
        if need < int(x_bf16.shape[0]) or need > self._small_mtpr:
            raise ValueError(
                f"max_tokens={need}: this rank has {int(x_bf16.shape[0])} rows, the "
                f"small-input path takes at most {self._small_mtpr}"
            )
        with _on(stream):
            ids, w = self._routes(x_bf16, topk_ids, wts)
            return self._small.forward(x_bf16, ids, w, self._W, max_tokens=need)
