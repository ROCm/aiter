# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MegaMoEGfx942: the EP4 / EP8 a8w4 / a8w8 MegaMoE layer for gfx942 (MI300X / MI325X,
MI308X), shaped like MegaMoEV2, with its three paths:

- main (``forward`` / ``forward_prequant`` while large_M is off; ``main.py``, ``comm.py``):
  five kernels per call. ``comm.py`` quantizes x, exchanges the route counts and plans
  every route's destination row; ``main.py`` is one persistent kernel that writes each
  route's row into its destination, runs gemm1 / gemm2 on 128-row blocks as the rows
  arrive (W streamed into VGPRs) and adds every route into its source rank's output (BF16
  atomics); ``comm.py`` then waits until all ranks' adds are done. Its tasks only wait for
  work that is already running, so it needs no co-residency.
- small_M (``forward_small_m``; ``small_m.py``): one kernel per call for decode-sized
  batches. Every local expert owns fixed slots, so a route takes its row with one atomic
  (no count exchange, no plan), and the combine sums each token's rows in slot order. It
  spins on its peers inside the kernel, so it needs the whole GPU: nothing may run on
  another stream at the same time. a8w8 has no small kernel: its small_M runs the main
  path at the small-input capacity.
- large_M (``forward`` / ``forward_prequant`` once enabled; ``large_m/``): the LDS mega
  kernel, GEMM tiles of 256 rows with A and W staged through LDS (a8w4's MXFP4 decoded to
  FP8 by the W loaders) that skip the MFMAs of a block's padding rows; faster than the
  main path from about 1000 tokens per rank. No co-residency needed.

The main path and large_M: an instance with large_M builds the main path too, on the
same receive rows, output rows and GEMM1 output (``host.RowBuffers``: their calls never
overlap, and every call is fenced by the ranks' count exchange and finish barrier), and
``set_large_m_enabled`` picks the one ``forward`` / ``forward_prequant`` run, as on
MegaMoEV2. The main path then adds only its own small buffers (x quantized, the route
tables and its workspace). Without large_M an instance builds the main path alone.
``x_quant="per_token"`` runs every call on the main path.

Picking the path: given the rows of every EP rank (``forward(..., counts=)``, the same
list on every rank), an instance runs each call on the path its ``route_policy``
(``routes.py``, measured per device and layer) takes for those rows: small_M for
decode-sized calls, the main path while the busiest rank and all ranks together pass few
enough rows, large_M above. ``route()`` tells the path beforehand (a caller that runs
work next to the layer must know whether small_M, which needs the whole GPU, runs).
Without the counts a call runs the instance's path, as ``set_large_m_enabled`` sets it.

Layers (``eligible``): DeepSeek-V4-Flash's (H 4096, I 2048, 256 experts, top-6),
MiMo-V2.6-Flash's (the same with top-8) and DeepSeek-V4.1-Flash's (H 5120, I 2304, 384
experts, top-6), on every path, over 8 or 4 EP ranks (EP4: twice the local experts, 96
on DeepSeek-V4.1-Flash; a8w8 only where a rank's fp8 w1 stays below 2 GiB, which
DeepSeek-V4.1-Flash's EP4 does not). ``experts`` may count redundant copies of experts
as well (sglang's ``--ep-num-redundant-experts``, up to half the layer's experts, a
multiple of world_size in all): the kernels see experts per rank only, and the caller
routes each token to one copy.

Every rank builds the same instances in the same order (after MORI shmem is
initialized) and makes the same calls in the same order, as with MegaMoEV2. Each rank
receives at most every route of every rank (world_size x max_tok_per_rank x topk rows
plus one partial block per expert), so no route is dropped. The main path's buffers at
max_tok_per_rank 2048 / 4096 / 8192 / 16384 (EP8; EP4 about half): 0.42 / 0.82 / 1.63 /
3.24 GiB of the MORI symmetric heap (``MORI_SHMEM_HEAP_SIZE``) plus 0.21 / 0.41 / 0.81 /
1.62 GiB of device memory (top-6; top-8 takes about 4/3 of it); the largest is 16384
(the plan kernels' slices). From 2 GiB of receive rows on (EP8: past 8192 at top-6 and
4096 at top-8; EP4: past 8192 at top-8) the kernels address them and a2 from a 64-bit
base per block, as their i32 offsets cannot (the kernels' wide variants, built only for
such capacities).
large_M takes about the same (with the main path next to it, the larger of the two:
large_M pads each expert to 256 rows, the main path to 128), small_M at 128 tokens per
rank 0.18 GiB of the heap; its
fixed slots (world_size x small-input tokens per rank, per local expert: the same rows
for EP4 and EP8) stay below 2 GiB up to 2040 tokens per rank (1088 on
DeepSeek-V4.1-Flash's layer). A capacity past these is refused before any symmetric
allocation.

Weights: the standard aiter a16w4 preshuffle (``shuffle_weight_a16w4(w, 16, False)``,
``shuffle_scale_a16w4``), converted once per layer by ``prepare_weights`` into the fd2
form; the per-channel exponents ride at the tail of each scale tensor, so a layer is
still ``(w1, w1_scale, w2, w2_scale)``. ``quant="a8w8"`` takes fp8 experts with f32
128x128 block scales instead, in aiter's fp8 MoE preshuffle
``shuffle_weight(w, (16, 16))``, as they are (``prepare_weights(..., quant="a8w8")``
checks them and zeroes the W of zero-scale blocks in place).

Scale span: the main path and small_M keep each GEMM accumulator in units of the current
128-K group's scale and rescale it by the ratio of consecutive scales (the registers hold
one accumulator per output, not one per group). In those units it stays below 2^28, so
along K a row's scales (x's per 1x128 scales, for a8w8 times W's block scales) must not
fall more than about 2^99 below an earlier group's, or the accumulator overflows to inf.
``prepare_weights`` refuses a8w8 block scales that span more than 2^60 along K.
Activations after RMSNorm, and the gemm1 outputs (silu(gate) * up) that gemm2 rescales
the same way, are far inside this; ``forward_prequant`` callers must keep ``x_scale``
so. large_M scales each K block's partial products before adding them: no such bound.

FP8 quantization in these kernels (x on the main path and small_M, the gemm1 output on
every path): scale max(amax, 2^-117) / 240 per group. Below the floor, 240 / amax would
overflow FP32 (2^-120.1) and amax / 240 be subnormal; a group under it still gets
normal FP8 for its largest values. large_M's ``forward`` quantizes x with aiter's
per_1x128 quant, which floors amax at 1e-10 instead.
"""

from contextlib import nullcontext

import torch

from . import weights as _weights
from .protocol import BUFFER_BYTES_MAX, EP_SIZES, layer_takes
from .routes import LARGE_M, MAIN, ROUTES, SMALL_M, RoutePolicy, policy_for

# The gfx942 GPUs this build runs, CUs -> XCDs: MI300X / MI325X (8 XCDs of 38 CUs) and
# MI308X (4 XCDs of 20 CUs). The kernels size their persistent grids by the CUs and map
# their 8 per-XCD task queues onto the XCDs (atomic._home_queue).
_XCDS = {304: 8, 80: 4}


def device_cus():
    """The current device's CUs (``multi_processor_count``, which the grids get), not
    ``chip_info.get_cu_num()``: CU_NUM, set to pick tuned configs, may name another
    GPU, and the XCD count and the route policy must be the device's own."""
    return torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count


# a8w4: mxfp4 experts (fd2 W); a8w8: fp8 experts with 128x128 block scales (W in the
# (16, 16) preshuffle)
_WQ = {"a8w4": "fp4", "a8w8": "fp8"}


def eligible(
    *, world_size, model_dim, inter_dim, experts, topk, quant="a8w4", act="silu"
):
    """Whether this build runs the layer: gfx942 with 304 CUs (MI300X / MI325X) or 80
    (MI308X), EP4 or EP8 and the MoE layer of DeepSeek-V4-Flash (H 4096, I 2048, 256
    experts, top-6), MiMo-V2.6-Flash (the same with top-8) or DeepSeek-V4.1-Flash (H 5120,
    I 2304, 384 experts, top-6), a8w4 or a8w8 with a rank's w1 below 2 GiB (the GEMM
    cores address W with i32 offsets; a8w8's fp8 w1 is twice a8w4's). ``experts`` may
    add redundant copies of experts, up to half the layer's own count, as long as
    world_size divides the sum."""
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if world_size not in EP_SIZES or experts % world_size or quant not in _WQ:
        return False
    w1_bytes = experts // world_size * 2 * inter_dim * model_dim
    if quant == "a8w4":
        w1_bytes //= 2  # two fp4 values a byte
    return (
        get_gfx_runtime() == "gfx942"
        and device_cus() in _XCDS
        and layer_takes(model_dim, inter_dim, experts, topk)
        and w1_bytes < BUFFER_BYTES_MAX
        and act == "silu"
    )


def _on(stream):
    return torch.cuda.stream(stream) if stream is not None else nullcontext()


class MegaMoEGfx942:
    """One rank's EP4 / EP8 a8w4 / a8w8 MoE layer. Construction is collective: every rank
    builds the same instances in the same order after MORI shmem is initialized.
    A call runs on the current stream (or ``stream``) of the layer's device: a call made
    while another device is current is refused.

    ``small_m_enabled`` builds small_M, which takes up to max(``small_m_mtprs``)
    tokens per rank. ``large_m_enabled`` builds large_M next to the main path, on the
    same receive rows, output rows and GEMM1 output. Both are off by default.
    ``forward(..., counts=)`` runs each call on the path ``route_policy`` (default:
    ``routes.policy_for`` this device and layer) picks for every rank's rows; a call
    without them runs large_M, or the main path after ``set_large_m_enabled(False)``.
    ``check_route`` (debugging) has every call compare the ranks' paths first
    (``_check_route``)."""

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
        small_m_mtprs=(128,),
        small_m_enabled=False,
        large_m_enabled=False,
        x_quant="per_1x128",
        route_policy=None,
        check_route=False,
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
                "MegaMoEGfx942 runs gfx942 (304 or 80 CUs), EP4 or EP8, a8w4 or a8w8 "
                "silu, H 4096, I 2048, 256 experts, top-6 or top-8, or H 5120, I 2304, "
                "384 experts, top-6 (plus up to half as many redundant experts), a "
                "rank's w1 below 2 GiB; got "
                f"world_size={world_size} "
                f"model_dim={model_dim} inter_dim={inter_dim} experts={experts} "
                f"topk={topk} quant={quant} act={act}"
            )
        if max_tok_per_rank <= 0:
            raise ValueError(f"max_tok_per_rank={max_tok_per_rank} must be positive")
        if x_quant not in ("per_1x128", "per_token"):
            raise ValueError(f"x_quant={x_quant!r}: 'per_1x128' or 'per_token'")
        if swiglu_limit < 0:
            raise ValueError(f"swiglu_limit={swiglu_limit} must be non-negative")
        if route_policy is not None and not isinstance(route_policy, RoutePolicy):
            raise TypeError(f"route_policy {route_policy!r}: expected a RoutePolicy")
        from .protocol import qx_of

        self._cus = device_cus()
        self._xcds = _XCDS[self._cus]
        self.rank, self.world_size = int(rank), int(world_size)
        self.model_dim, self.inter_dim = int(model_dim), int(inter_dim)
        self.experts, self.topk = int(experts), int(topk)
        self.mtpr = int(max_tok_per_rank)
        self.quant = quant
        self.route_policy = route_policy or policy_for(
            cus=self._cus,
            world_size=self.world_size,
            model_dim=self.model_dim,
            inter_dim=self.inter_dim,
            experts=self.experts,
            topk=self.topk,
            quant=quant,
        )
        self.dev = torch.device("cuda", torch.cuda.current_device())
        self._check_routes = bool(check_route)
        limit = float(swiglu_limit)
        # As MegaMoEV2: a limit of 0 means no clamp.
        self._act = "silu_clamped" if limit > 0 else "silu"
        # The kernels' activation scalars, aiter act.situ_params order (beta, 1 / beta,
        # linear_beta, 1 / linear_beta, swiglu_limit): silu_clamped reads the limit.
        self._situ = (1.0, 1.0, 1.0, 1.0, limit if limit > 0 else float("inf"))
        self._x_quant, self._qx = x_quant, qx_of(x_quant)
        self._no_route = torch.full((), -1, dtype=torch.int32, device=self.dev)
        self._weights = {}
        self._W = self._weight_dict(w1, w1_scale, w2, w2_scale)
        if quant != "a8w4" and x_quant != "per_1x128":
            raise ValueError("a8w8 quantizes x per 1x128 (x_quant='per_1x128')")
        # large_M quantizes x per 1x128 only.
        large_on = bool(large_m_enabled) and x_quant == "per_1x128"
        small_mtpr = max(int(m) for m in small_m_mtprs) if small_m_enabled else 0
        rows = self._check_capacities(large_on, small_mtpr)
        self._large, shared = None, None
        if large_on:
            from .host import RowBuffers
            from .large_m.host import LargeMRuntime

            tokens = 1 << max((self.mtpr - 1).bit_length(), 1)
            shared = RowBuffers(rows, tokens, model_dim, inter_dim)
            self._large = LargeMRuntime(
                rank=rank,
                world_size=world_size,
                model_dim=model_dim,
                inter_dim=inter_dim,
                experts=experts,
                topk=topk,
                max_tok_per_rank=self.mtpr,
                xcds=self._xcds,
                swiglu_limit=limit,
                wq=_WQ[quant],
                w1=w1,
                w1_scale=w1_scale,
                w2=w2,
                w2_scale=w2_scale,
                rows=shared,
            )
        # the path of calls without counts; set_large_m_enabled's last choice, if any
        self._large_on, self._large_choice = self._large is not None, None
        # next to large_M on its buffers, else on its own
        self._main = self._main_runtime(self.mtpr, shared)
        self._small, self._small_mtpr = None, small_mtpr
        if small_m_enabled:
            if quant == "a8w4":
                from .small_m import SmallMRuntime

                self._small = SmallMRuntime(
                    rank=self.rank,
                    world_size=self.world_size,
                    model_dim=self.model_dim,
                    inter_dim=self.inter_dim,
                    experts=self.experts,
                    topk=self.topk,
                    tmax=self.world_size * self._small_mtpr,
                    act=self._act,
                    x_quant=x_quant,
                    num_cu=self._cus,
                    xcds=self._xcds,
                )
            else:
                # The small kernel streams fd2 MXFP4 W only.
                self._small = self._main_runtime(self._small_mtpr)

    def _check_capacities(self, large_on, small_mtpr):
        """Refuse a capacity whose buffers the kernels cannot address before the first
        collective allocation: every rank raises, and none keeps symmetric buffers.
        -> the receive rows the extend paths need (with large_M, the larger of its and
        the main path's)."""
        shape = {
            "world_size": self.world_size,
            "model_dim": self.model_dim,
            "experts": self.experts,
            "topk": self.topk,
        }
        from .main import MainRuntime

        rows = MainRuntime.check_capacity(**shape, mtpr=self.mtpr)
        if large_on:
            from .large_m.host import LargeMRuntime

            rows = max(
                rows, LargeMRuntime.check_capacity(**shape, max_tok_per_rank=self.mtpr)
            )
        if not small_mtpr:
            return rows
        if self.quant == "a8w4":
            from .small_m import SmallMRuntime

            SmallMRuntime.check_capacity(
                **shape, inter_dim=self.inter_dim, tmax=self.world_size * small_mtpr
            )
        else:
            MainRuntime.check_capacity(**shape, mtpr=small_mtpr)
        return rows

    def _main_runtime(self, mtpr, rows=None):
        from .main import MainRuntime

        return MainRuntime(
            rank=self.rank,
            world_size=self.world_size,
            model_dim=self.model_dim,
            inter_dim=self.inter_dim,
            experts=self.experts,
            topk=self.topk,
            mtpr=mtpr,
            wq=_WQ[self.quant],
            act=self._act,
            qx=self._qx,
            xcds=self._xcds,
            rows=rows,
        )

    # ---- weights ---------------------------------------------------------------

    @staticmethod
    def prepare_weights(w1, w1_scale, w2, w2_scale, *, quant="a8w4"):
        """One layer's local experts -> ``(w1, w1_scale, w2, w2_scale)`` as the kernels
        read them. a8w4: the standard aiter a16w4 preshuffle (w1 shuffled with
        gate_up=False) -> fd2; a8w8: fp8 in aiter's (16, 16) preshuffle with f32 128x128
        block scales, read as they are (the W of zero-scale blocks zeroed in place, their
        returned scales nonzero). Load time, once per layer."""
        if quant == "a8w8":
            return _weights.prepare_weights_a8w8(w1, w1_scale, w2, w2_scale)
        if quant != "a8w4":
            raise ValueError(f"quant={quant!r}: 'a8w4' or 'a8w8'")
        return _weights.prepare_weights(w1, w1_scale, w2, w2_scale)

    def _weight_dict(self, w1, w1_scale, w2, w2_scale):
        key = (w1.data_ptr(), w1_scale.data_ptr(), w2.data_ptr(), w2_scale.data_ptr())
        W = self._weights.get(key)
        if W is None:
            self._check_weights(w1, w1_scale, w2, w2_scale)
            fp8 = self.quant == "a8w8"
            W = {
                "w1": w1,
                "w1_scale": w1_scale,
                # a8w8 has no per-channel exponents: the kernel does not read them
                "w1_exp": w1_scale if fp8 else _weights.tail_exp(w1, w1_scale),
                "w2": w2,
                "w2_scale": w2_scale,
                "w2_exp": w2_scale if fp8 else _weights.tail_exp(w2, w2_scale),
            }
            self._weights[key] = W
        return W

    def _check_weights(self, w1, w1_scale, w2, w2_scale):
        """The kernels read the weights through raw pointers: ``prepare_weights``'
        output for this rank's experts, contiguous on the layer's device."""
        E, H, I = self.experts // self.world_size, self.model_dim, self.inter_dim
        if self.quant == "a8w8":
            want = (
                ("w1", w1, (E, 2 * I, H), torch.float8_e4m3fnuz),
                ("w1_scale", w1_scale, (E, 2 * I // 128, H // 128), torch.float32),
                ("w2", w2, (E, H, I), torch.float8_e4m3fnuz),
                ("w2_scale", w2_scale, (E, H // 128, I // 128), torch.float32),
            )
            for name, t, shape, dtype in want:
                if tuple(t.shape) != shape or t.dtype != dtype or not t.is_contiguous():
                    raise ValueError(
                        f"{name} {t.dtype} {tuple(t.shape)}: expected contiguous "
                        f"{dtype} {shape} (prepare_weights(..., quant='a8w8') output)"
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
        if self._large is not None:
            self._large.bind_weights(w1, w1_scale, w2, w2_scale)

    def bind_layer(self, layer_slot, w1, w1_scale, w2, w2_scale):
        self.bind_weights(w1, w1_scale, w2, w2_scale)

    def select_layer_state(self, layer_slot):
        """No per-layer protocol state on gfx942."""

    def preload_aot_bundles(self):
        """No AOT bundles yet: the kernels compile on the first call."""

    # ---- small / large paths -----------------------------------------------------

    @property
    def small_m_mtpr(self):
        """Largest per-rank token count ``forward_small_m`` accepts: 0 when the path is
        off."""
        return self._small_mtpr

    @property
    def large_m_available(self):
        return self._large is not None

    def set_large_m_enabled(self, enabled):
        """MegaMoEV2's switch between large_M and the main path for the next
        ``forward`` / ``forward_prequant`` calls without counts; False also keeps
        large_M out of ``route``'s picks. Every rank must make the same choice. An
        instance built with large_M holds both (on the same buffers); one built without
        it holds the main path only."""
        if enabled and self._large is None:
            raise RuntimeError(
                "the large-input path is not built (large_m_enabled, "
                "x_quant='per_1x128')"
            )
        self._large_on = self._large_choice = bool(enabled)

    def route(self, counts=None, *, max_tokens=None, prequant=False):
        """The path ``forward`` (with ``prequant``: ``forward_prequant``, which has no
        small_M) runs a call on: ``routes.SMALL_M``, ``MAIN`` or ``LARGE_M``.
        ``counts``: the rows every EP rank passes in the call (graph padding included),
        the same list on every rank, so that every rank takes the same path;
        ``route_policy`` picks it. ``max_tokens`` instead: the busiest rank's rows only
        (as MegaMoEV2 takes them), every rank counted as passing as many. Neither: the
        instance's path, large_M unless ``set_large_m_enabled(False)``. small_M takes
        only calls within its capacity, large_M only once built and not turned off."""
        if counts is None and max_tokens is None:
            return LARGE_M if self._large_on else MAIN
        if counts is not None and max_tokens is not None:
            raise ValueError("pass counts or max_tokens, not both")
        if counts is None:
            counts = (int(max_tokens),) * self.world_size
        counts = self._counts(counts)
        small = 0 if prequant or self._small is None else self._small_mtpr
        large = self._large is not None and self._large_choice is not False
        return self.route_policy.pick(counts, small_rows=small, large=large)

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
                "small_M is off (small_m_enabled)"
                if self._small is None
                else "forward_prequant has no small_M"
            )
        if route == LARGE_M and self._large is None:
            raise ValueError("large_M is not built (large_m_enabled)")
        if self._check_routes:
            self._check_route(route)
        return route, busiest

    def _check_route(self, route):
        """``check_route=True`` (debugging): the ranks' paths compared over
        torch.distributed's default group, when it spans the EP ranks and outside graph
        capture, so that ranks given different counts raise instead of hanging."""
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

    def _routes(self, x, topk_ids, wts, main=None):
        """The routes as int32 ids (out-of-range ids -1) and f32 weights: padded to the
        main kernel's top-k in ``main``'s buffers, else as they are."""
        # The kernels take raw pointers and launch on the current device's stream: the
        # current device and every input must be this layer's.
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
        if main is None:
            ids = torch.where(topk_ids < self.experts, topk_ids, self._no_route)
            return ids.contiguous(), wts.to(torch.float32).contiguous()
        # Padded to the main kernel's top-k in place: the extra slots of these buffers
        # stay -1 / 0 (no route) from its constructor on.
        if T > main.tcap:
            raise ValueError(f"{T} rows: at most {main.tcap} (max_tok_per_rank)")
        ids, w = main.ids_pad[:T], main.wts_pad[:T]
        torch.where(
            topk_ids < self.experts, topk_ids, self._no_route, out=ids[:, : self.topk]
        )
        w[:, : self.topk].copy_(wts)
        return ids, w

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
    ):
        """x bf16 [T, H], wts f32 [T, topk], topk_ids int32 (or int64) [T, topk]. Returns
        bf16 [T, H], a view of an internal buffer that the next call overwrites. The
        path: ``route``, else the one ``route(counts, max_tokens=)`` picks (every EP
        rank's rows, the same on every rank). Invalid ids are always skipped, so
        ``mask_invalid_slots`` has no effect; the output is always sliced to T rows."""
        T = int(x_bf16.shape[0])
        if T > self.mtpr:
            raise ValueError(f"{T} rows: at most max_tok_per_rank={self.mtpr}")
        route, busiest = self._pick(T, counts, max_tokens, route, prequant=False)
        if route == SMALL_M:
            need = self._small_mtpr if busiest is None else busiest
            return self.forward_small_m(
                x_bf16, wts, topk_ids, max_tokens=need, stream=stream
            )
        with _on(stream):
            if route == LARGE_M:
                ids, w = self._routes(x_bf16, topk_ids, wts)
                return self._large.forward(x_bf16, w, ids)
            ids, w = self._routes(x_bf16, topk_ids, wts, self._main)
            return self._main.forward(x_bf16, ids, w, self._W, self._situ)

    __call__ = forward

    def forward_prequant(
        self,
        x_q,
        x_scale,
        wts,
        topk_ids,
        *,
        counts=None,
        max_tokens=None,
        route=None,
        stream=None,
        slice_output=True,
    ):
        """``forward`` on x already quantized as this instance's ``x_quant``: x_q
        float8_e4m3fnuz [T, H] and x_scale f32 [T, H / 128] ("per_1x128") or [T]
        ("per_token"), on the main path or large_M. A row's per_1x128 scales must stay
        within the span the module docstring gives (about 2^99 below an earlier group's
        at most). As ``forward``, the output is always sliced to T rows
        (``slice_output`` has no effect)."""
        T, H = x_q.shape
        if T > self.mtpr:
            raise ValueError(f"{T} rows: at most max_tok_per_rank={self.mtpr}")
        shape = (T, H // 128) if self._qx else (T,)
        if x_q.dtype != torch.float8_e4m3fnuz or x_scale.dtype != torch.float32:
            raise TypeError(
                f"x_q {x_q.dtype} / x_scale {x_scale.dtype}: expected "
                "float8_e4m3fnuz / float32"
            )
        if tuple(x_scale.shape) != shape or x_scale.device != self.dev:
            raise ValueError(
                f"x_scale {tuple(x_scale.shape)} on {x_scale.device}: expected "
                f"{shape} on {self.dev}"
            )
        route, _ = self._pick(T, counts, max_tokens, route, prequant=True)
        with _on(stream):
            if route == LARGE_M:
                ids, w = self._routes(x_q, topk_ids, wts)
                return self._large.forward_prequant(x_q, x_scale, w, ids)
            ids, w = self._routes(x_q, topk_ids, wts, self._main)
            return self._main.forward(x_q, ids, w, self._W, self._situ, x_scale)

    def forward_small_m(
        self, x_bf16, wts, topk_ids, *, max_tokens, stream=None, slice_output=True
    ):
        """MegaMoEV2's small-input call: the small kernel (a8w4), the main path at the
        small-input capacity (a8w8). ``max_tokens``: the most rows of this call on any
        EP rank, the same on every rank; on MI308X (80 CUs) it also picks the small
        kernel's variant (``small_m.SMALL_KEY_CU80_TINY`` up to
        ``small_m.SMALL_TINY_ROWS`` rows). As ``forward``, the output is always sliced
        to this rank's rows (``slice_output`` has no effect)."""
        if self._small is None:
            raise RuntimeError("the small-input path is off (small_m_enabled)")
        if x_bf16.dtype != torch.bfloat16:
            raise TypeError(f"x is {x_bf16.dtype}, forward_small_m takes bfloat16")
        need = int(max_tokens)
        if need < int(x_bf16.shape[0]) or need > self._small_mtpr:
            raise ValueError(
                f"max_tokens={need}: this rank has {int(x_bf16.shape[0])} rows, the "
                f"small-input path takes at most {self._small_mtpr}"
            )
        # The main kernel takes the routes padded to its top-k, the small one as they are.
        pad = self._small if self.quant == "a8w8" else None
        with _on(stream):
            ids, w = self._routes(x_bf16, topk_ids, wts, pad)
            if self.quant == "a8w4":
                return self._small.forward(
                    x_bf16, ids, w, self._W, self._situ, max_tokens=need
                )
            return self._small.forward(x_bf16, ids, w, self._W, self._situ)
