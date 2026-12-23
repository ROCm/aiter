# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Tensor-parallel MoE layer as one kernel (MegaMoE TP), gfx950.

Experts are replicated over the TP group and ``inter_dim`` is sharded; one launch
runs the collectives around GEMM1 + activation + GEMM2 of this rank's inter slice.
``comm_mode``: ``"ag_rs"`` (sequence-parallel in/out) or ``"ar"`` (replicated in,
all-reduced out). Weights are MXFP4 (``shuffle_weight(16, 16)`` + ``e8m0_shuffle``).

Contract:

* ``forward`` is a collective: every rank calls it the same number of times, in the
  same order, with the same local token count (and, ar, the same input and routing).
  Layers of one shape may share an instance (``set_weights``): their forwards form one
  collective sequence.
* ``prepare(local_tokens)`` before CUDA graph capture: it compiles every launch config,
  runs each once and checks every rank's watchdog (reset + retry on a timeout).
* The kernel is persistent (one CTA per CU, CTAs and ranks spin on each other): it
  needs the whole GPU. Do not run it concurrently with other kernels (other streams,
  other processes, CU-masked / partitioned GPUs).
* A wait that times out (2 s) sets a sticky bit and the launch's output is invalid.
  ``error_flag()`` is that bit as a device tensor (copy it asynchronously, e.g. every N
  steps); ``check_errors()`` synchronizes and raises; ``reset()`` (collective) restarts
  the cross-rank state, which a timed-out launch leaves inconsistent.
* The returned tensors (``out=None``, ar outputs, the fused tail's rows) are views of
  internal buffers, valid until the next forward of this instance; pass ``out=`` to keep
  the output.
* Launch epochs are int32, compared wrap-safe; a flag slot unused for 2**31 launches can
  read stale: ``reset()`` at least that often for very long-lived instances.
* The symmetric memory uses hipIpc handles; in containers on the host network ROCm 7.1
  needs ``HSA_ENABLE_IPC_MODE_LEGACY=1``.

Large batches (fp4 or fp8 activations, from ``bigm_min_tokens`` global tokens; default:
the batches the small-batch engine cannot hold, e.g. beyond 2048 local tokens on 256 CUs
for fp4 or 256 global tokens for fp8; 0 disables) run the big-M kernel (chunked, SDMA,
per-batch tuned configs from configs/mega_moe_tp_bigm_tuned.csv) behind the same
``forward``; it needs MORI v1.2.5+ with SDMA (importable, or its install directory in
``AITER_MORI_PATH``). ``max_local_tokens`` must then cover the largest batch (e.g. 8192
for 32768 tokens on tp4); the small-batch engine holds the batches below the threshold.
``prepare()`` sets the big-M path up (a collective: SDMA queues, buffers, kernel compiles
and warm-ups) so big-M batches are CUDA-graph capturable as well.
``launch_config()`` is None for a big-M batch (``bigm_plan()``: its chunks and options);
``error_flag()`` carries ``ERR_BIGM`` for a big-M timeout; ``close()`` frees the IPC memory
and the SDMA queues. In the ar mode each rank runs its 1 / tp of the replicated rows through
it (ag_rs) and the kernel gathers every rank's output rows (no fused tail there).
Set ``p_dtype="bf16"`` to round weighted big-M routes to BF16 before summing in FP32.
``comm_dtype="bf16"`` separately selects BF16 for the output collectives.

Schedules (planned in the kernel from the routing): up to 256 global tokens the dynamic
one, from ``lb_min`` (default 256) global tokens up the large-batch (LB) one; its row tile
is 16 * ``lb_mt`` rows (``"T1:N1,...,N"``: up to Ti tokens Ni), 16 * ``lb_mt_small`` up to
``lb_small_max`` tokens; ``lb_npp`` GEMM1 column blocks per A pass; ``lb_q`` output column
chunks per GEMM2 unit. Fields set explicitly take precedence; unset ones use the per-batch
tuned configs (configs/mega_moe_tp_tuned.csv, ``AITER_CONFIG_MEGA_MOE_TP``; inside its tuned
range), else the defaults (lb_min 256, lb_mt 5, lb_npp 2, lb_q 3).

Small-M (fp8 or bf16 comm, any activation format, up to 256 global tokens; the only small
schedule of bf16 activations and of the MXFP8 shared expert): the small-M kernel
(kernels/mega_moe_tp/smallm.py) splits GEMM1 (inter blocks, evenly over the CTAs, the
intermediate exported) from GEMM2 (output column shares over the full inter dim: contiguous
w2 rows, one partial row per route) and evens the bytes per CTA. Its per-batch launch
configs (row tile, CTAs, ar two-shot all-reduce) come from configs/mega_moe_tp_sm_tuned.csv
(``AITER_CONFIG_MEGA_MOE_TP_SM``); ar batches from 64 tokens all-reduce in two shots
(reduce-scatter, then the owners' rows to every rank). Batches from an explicit lb_min on
stay on the LB schedule. A fused-tail forward of a small-M batch the LB schedule takes runs
it there (as before; its y then differs in rounding from the plain forward's).

The MXFP8 shared expert (w1_shared ...): small-M up to 256 global tokens, the LB schedule
above (one GEMM1 column block per A pass, no GEMM2 prefetch), the big-M kernel from its
threshold; no fused tail on the small engine. bigm_min_tokens unset: big-M from the
smallest batch the big-M table has a tuned row of for the shape and mode (else the batches
the small engine cannot hold).
act_dtype "bf16" (a16w4) is small-M only (<= 256 global tokens); "auto" runs it
below min(a16_max_tokens, 257) global tokens and a4w4 above.

Environment switches:
  AITER_MEGAMOE_TP_SMALLM=0     fp4 / fp8 activations without a shared expert: the dynamic
                                schedule instead of small-M (ignored by the formats only
                                small-M runs)
  AITER_MEGAMOE_TP_SM_BF16=0    the same, for bf16 comm only
  AITER_MEGAMOE_TP_ALQ=0|1      (ar small-M) every rank quantizes all rows itself
  AITER_MEGAMOE_TP_CHECK=1      host checks of the collective contract + errors per forward
  AITER_CONFIG_MEGA_MOE_TP[_SM|_BIGM|_CHAIN]  tuned tables (aiter.jit.core AITER_CONFIGS:
                                read once per process, "a.csv:b.csv" merges)
  AITER_BIGM_YDC=0              (ar big-M, bf16 y rows) copy the gathered rows to out after
                                the launch instead of inside the kernel
  AITER_BIGM_YQ                 (big-M tail) the q gather variant (default 2)
  AITER_MEGAMOE_TP_TRACE_PTR / AITER_BIGM_V2_TRACE_PTR  (debug) phase timestamps into a
                                device buffer at this address
BigM reads the trace address at dispatch. Change tracing mode (zero or nonzero)
across all ranks together, before preparing or warming that mode. Trace buffers
must outlive their in-flight launches and any captured graphs that replay them.
The other AITER_BIGM_* names are the big-M tuned rows' options (the csv's opts column), not
environment switches.

Decode-size steps without the persistent kernel (``MegaMoeTP.small_weights`` / ``small_ok`` /
``forward_small``, static: no instance, no collective): 8-128 rows of the E128 top-4, H6144 /
I768 shape with MXFP4 routed experts and an MXFP8 shared expert (MiniMax-M3.1 at TP4) can run
a chain of five ordinary launches instead (kernels/mega_moe_tp/chain.py): router GEMM, top-4
(+ input quant), routed GEMM1 and GEMM2 with the shared expert folded into each, the slot +
shared sum. Its per-row-count launch configs (expert tiles, router launch) come from
configs/mega_moe_tp_chain_tuned.csv (``AITER_CONFIG_MEGA_MOE_TP_CHAIN``); a device or row
count without a tuned row is not served. It takes the layer's bf16 rows and this rank's
weight slices and returns this rank's
partial output: there is no all-reduce inside, so the caller's next fused all-reduce (+ norm)
sums the ranks. It leaves the GPU to other kernels and is CUDA-graph capturable.

On the small engine, ``comm_dtype="int4"`` uses MXFP8 wire. With BF16 comm,
``ar_gather="fp8"`` applies to the two-shot all-reduce only (AR from 64 tokens).
The legacy ``comm_dtype="int8"`` is rejected. Choose ``"fp8"``, ``"bf16"``, or ``"int4"``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from aiter import ActivationType
from aiter.jit.core import AITER_CONFIGS
from aiter.moev2 import paths as moev2_paths

from .kernels.mega_moe_tp import chain as _chain
from .kernels.mega_moe_tp.bigm_compute import (
    MegaMoeTPBigM,
    _kcopy,
    _resolve_wire_fmts,
    bigm_fits,
    bigm_p8_plan,
)
from .kernels.mega_moe_tp.common import device_key, tuned_rows
from .kernels.mega_moe_tp.mega_moe_tp import (
    COMM_MODES,
    LaunchCfg,
    MegaMoeTPEngine,
    MegaMoeTPLDSError,
)
from .kernels.mega_moe_tp.mega_moe_tp_config import DYN_MAX, PAD

# MegaMoeTP.error_flag(): a big-M wait timed out (the small engine's bits are below it)
ERR_BIGM = 32

__all__ = [
    "COMM_MODES",
    "ERR_BIGM",
    "MegaMoeTP",
    "MegaMoeTPConfig",
    "MegaMoeTPLDSError",
    "mega_moe_tp_supported",
    "shuffle_weight_mega_fp8",
]

_ACTS = (ActivationType.Silu, ActivationType.Swiglu, ActivationType.Situv2)


def shuffle_weight_mega_fp8(w: torch.Tensor) -> torch.Tensor:
    """An MXFP8 (e4m3) weight [N, K] (N % 16 == 0, K % 128 == 0) in the order the fused
    kernel's MXFP8 B loaders take: [N / 16][K / 128][half][lane][16 B], lane = 16 q + r
    holding row r's K bytes 64 half + 16 q .. + 16 of the k-step (the fp8 MFMA operand: a
    lane's 8 dwords are K 16 q .. + 16 and 64 + 16 q .. + 16). The scales:
    fp4_utils.e8m0_shuffle of [N, K / 32], as MXFP4's."""
    N, K = w.shape[-2:]
    if N % 16 or K % 128:
        raise ValueError(
            f"shuffle_weight_mega_fp8: need N % 16 == 0, K % 128 == 0: {N} {K}"
        )
    u = w.reshape(-1, N, K).view(torch.uint8).view(-1, N // 16, 16, K // 128, 2, 4, 16)
    return u.permute(0, 1, 3, 4, 5, 2, 6).contiguous().view(w.shape).view(w.dtype)


def _shared(*tensors):
    """the shared expert's four MXFP8 tensors (w1, w1_scale, w2, w2_scale), or None"""
    if any(t is not None for t in tensors) and any(t is None for t in tensors):
        raise ValueError("MegaMoeTP: the shared expert's four MXFP8 tensors, or none")
    return None if tensors[0] is None else tensors


def mega_moe_tp_supported(gfx: str | None = None) -> bool:
    """Whether this device has the kernel (gfx950)."""
    if gfx is None:
        from aiter.jit.utils.chip_info import get_gfx

        gfx = get_gfx()
    return gfx == "gfx950"


@dataclass(frozen=True)
class MegaMoeTPConfig:
    rank: int
    world_size: int
    model_dim: int
    inter_dim: int
    experts: int
    topk: int
    # The largest batch of one forward, in local tokens (ag_rs: this rank's rows; ar: the
    # replicated rows / world_size): set it to the caller's largest step, e.g. a scheduler's
    # max_num_batched_tokens / world_size; larger batches must be split by the caller. It
    # does not change the speed of smaller batches; it sizes the buffers: beyond what the
    # small-batch engine holds (2048 local tokens on 256 CUs) the big-M path is set up, e.g.
    # M3 tp4 ~0.5 GiB per rank at 1024, ~0.8 at 2048, ~2.8 at 4096, ~4.8 at 8192.
    max_local_tokens: int
    activation: ActivationType = ActivationType.Silu
    beta: float | None = None
    linear_beta: float | None = None
    swiglu_limit: float | None = None
    comm_mode: str = "ag_rs"
    # "bf16" (default), "fp8" (MXFP8 wire), or "int4" (INT4 wire for big-M).
    comm_dtype: str = "bf16"
    ar_gather: str = "auto"
    schedule: str = "dynamic"
    # "fp4" (a4w4), "fp8", "bf16" (a16w4: two MXFP8 terms, the small-M schedule only), or
    # "auto": a16w4 for the batches below a16_max_tokens global tokens (as aiter fused_moe's
    # decode: bf16 activations), a4w4 for the rest (and the big-M path)
    act_dtype: str = "fp4"
    a16_max_tokens: int = 256
    lb_min: int | None = None
    lb_mt: int | str | None = None
    lb_mt_small: int | None = None
    lb_small_max: int | None = None
    lb_npp: int | None = None
    lb_q: int | None = None
    # the fused tail's norm: GemmaRMSNorm (scale 1 + w) or RMSNorm (w), and its eps
    tail_eps: float = 1e-6
    tail_gemma: bool = True
    # global tokens from which forward runs the big-M kernel (None: the batches the small
    # engine cannot hold, i.e. (its capacity + 1) * world_size; 0: never)
    bigm_min_tokens: int | None = None
    # Allow max_local_tokens to be lowered to the capacity reported by the layer.
    fit_max_local: bool = False
    # optional GEMM1->GEMM2 intermediate format for big-M ("auto"/None: match act_dtype;
    # "fp4" with act_dtype="fp8" quantizes the intermediate to MXFP4 for 16-cycle GEMM2)
    h_dtype: str = "auto"
    # BigM GEMM2 route storage before the FP32 top-k sum, independent of comm_dtype.
    p_dtype: str = "fp8"


class MegaMoeTP:
    """One fused TP MoE layer (see the module docstring)."""

    def __init__(
        self,
        cfg: MegaMoeTPConfig,
        *,
        w1: torch.Tensor,
        w1_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        group=None,
        device: torch.device | None = None,
        w1_shared: torch.Tensor | None = None,
        w1_shared_scale: torch.Tensor | None = None,
        w2_shared: torch.Tensor | None = None,
        w2_shared_scale: torch.Tensor | None = None,
    ):
        """w1_shared ... : the shared expert (the last one, cfg.experts - 1) as MXFP8
        (shuffle_weight_mega_fp8 + e8m0_shuffle) while the routed ones (w1 / w2: experts - 1
        of them) are MXFP4; else every expert is MXFP4 in w1 / w2."""
        shared = _shared(w1_shared, w1_shared_scale, w2_shared, w2_shared_scale)
        self.shared = shared
        if cfg.activation not in _ACTS:
            raise ValueError(f"MegaMoeTP: unsupported activation {cfg.activation}")
        if not mega_moe_tp_supported():
            raise ValueError("MegaMoeTP: needs gfx950")
        act = cfg.activation.name.lower()
        if cfg.comm_mode not in COMM_MODES:
            raise ValueError(f"MegaMoeTP: unknown comm_mode {cfg.comm_mode!r}")
        rs_fmt, _ = _resolve_wire_fmts(
            cfg.comm_dtype, cfg.ar_gather, cfg.comm_mode == "ar"
        )
        if cfg.h_dtype not in ("auto", None, "fp4", "fp8"):
            raise ValueError(f"MegaMoeTP: unknown h_dtype {cfg.h_dtype!r}")
        if cfg.h_dtype == "fp8" and cfg.act_dtype != "fp8":
            raise ValueError(
                f"MegaMoeTP: h_dtype='fp8' requires act_dtype='fp8', got {cfg.act_dtype!r}"
            )
        if cfg.p_dtype not in ("fp8", "bf16"):
            raise ValueError(
                f"MegaMoeTP: p_dtype must be fp8 or bf16, got {cfg.p_dtype!r}"
            )
        h4 = cfg.act_dtype == "fp8" and cfg.h_dtype == "fp4"
        situ = act == "situv2"
        self.cfg = cfg
        bmin = cfg.bigm_min_tokens
        if bmin is not None and bmin < 0:
            raise ValueError(f"MegaMoeTP: bigm_min_tokens {bmin} < 0")
        # the shapes the big-M kernel takes: H >= 512 & H % 256 == 0 (H % 512 for int4),
        # < 2048 experts, topk <= 64, inter % 128 == 0
        big_ok = (
            cfg.act_dtype in ("fp4", "fp8", "auto")
            and cfg.model_dim >= 512
            and cfg.model_dim % 256 == 0
            and 0 < cfg.experts <= 2048
            and 1 <= cfg.topk <= 64
            and cfg.inter_dim >= 128
            and cfg.inter_dim % 128 == 0
            and bigm_fits(
                cfg.model_dim,
                cfg.inter_dim,
                cfg.act_dtype == "fp8",
                h4=h4,
                comm_dtype=rs_fmt,
            )
        )
        self._bigm_max_local_tokens = cfg.max_local_tokens
        if big_ok and bmin != 0:
            padded = -(-cfg.max_local_tokens // PAD) * PAD * cfg.world_size
            capacity, _ = bigm_p8_plan(
                cfg.model_dim, padded, cfg.topk, cfg.world_size, p_dtype=cfg.p_dtype
            )
            self._bigm_max_local_tokens = min(
                cfg.max_local_tokens, capacity // cfg.world_size
            )
        fp8_small_cap = DYN_MAX // cfg.world_size if cfg.act_dtype == "fp8" else 0
        min_bigm_m = min(PAD, fp8_small_cap + 1) if cfg.act_dtype == "fp8" else PAD
        # local tokens from which forward runs the big-M kernel (0: never; set below for
        # the default threshold, from the small engine's capacity)
        self.bigm_m = -(-bmin // cfg.world_size) if bmin and big_ok else 0
        if self.bigm_m and self.bigm_m < min_bigm_m:
            raise ValueError(
                f"MegaMoeTP: bigm_min_tokens {bmin} < {min_bigm_m * cfg.world_size} "
                f"(the big-M kernel runs at least {min_bigm_m} local rows)"
            )
        if self.bigm_m and cfg.act_dtype == "fp8":
            # On fp8, the small engine has no LB schedule and stops at DYN_MAX global tokens.
            self.bigm_m = min(self.bigm_m, fp8_small_cap + 1)
        # (ar with the MXFP8 second hop -- ar_gather "auto", quantized comm -- : the LB
        # schedule measured faster than big-M up to what the small engine holds, e.g. M3.1
        # tp4 8192 tokens 1498 vs 1549 us)
        ag8 = (
            cfg.comm_mode == "ar"
            and cfg.ar_gather == "auto"
            and cfg.comm_dtype != "bf16"
        )
        if bmin is None and big_ok:
            if cfg.act_dtype == "fp8":
                # On fp8, the small engine has no LB schedule and stops at DYN_MAX global tokens.
                self.bigm_m = fp8_small_cap + 1
            elif not ag8:
                # (default threshold) the smallest batch the big-M table holds a tuned row of,
                # for this shape and mode: tuned there because big-M measured faster from it on
                # (else, below: the batches the small engine cannot hold)
                t0 = self._bigm_tuned_min(device)
                if t0 and -(-t0 // cfg.world_size) >= PAD:
                    self.bigm_m = -(-t0 // cfg.world_size)
        self._pads: dict = {}  # _ar_pad buffers per batch size
        self._bigm = None
        self._bigm_args = {
            "w1": w1,
            "w1_scale": w1_scale,
            "w2": w2,
            "w2_scale": w2_scale,
            "group": group,
            "device": device,
        }
        small_max = cfg.max_local_tokens
        if self.bigm_m and cfg.max_local_tokens >= self.bigm_m:
            small_max = self.bigm_m - 1
        # the small engine holds what it can, big-M takes the rest (an explicit
        # bigm_min_tokens above the small engine's capacity: lowered to it, below)
        fit = (big_ok and bmin != 0) or cfg.fit_max_local
        kw = {
            "rank": cfg.rank,
            "world_size": cfg.world_size,
            "model_dim": cfg.model_dim,
            "inter_dim": cfg.inter_dim,
            "experts": cfg.experts,
            "topk": cfg.topk,
            "max_local_tokens": small_max,
            "w1": w1,
            "w1_scale": w1_scale,
            "w2": w2,
            "w2_scale": w2_scale,
            "activation": act,
            "situ_beta": cfg.beta if situ and cfg.beta is not None else 1.0,
            "situ_linear_beta": (
                cfg.linear_beta if situ and cfg.linear_beta is not None else 1.0
            ),
            "swiglu_limit": cfg.swiglu_limit,
            "comm_mode": cfg.comm_mode,
            "comm_dtype": "fp8" if cfg.comm_dtype == "int4" else cfg.comm_dtype,
            "ar_gather": cfg.ar_gather,
            "schedule": cfg.schedule,
            "act_dtype": "fp4" if cfg.act_dtype == "auto" else cfg.act_dtype,
            "lb": {
                "min": cfg.lb_min,
                "mt": cfg.lb_mt,
                "mt_small": cfg.lb_mt_small,
                "small_max": cfg.lb_small_max,
                "npp": cfg.lb_npp,
                "q": cfg.lb_q,
            },
            "tail_eps": cfg.tail_eps,
            "tail_gemma": cfg.tail_gemma,
            "group": group,
            "device": device,
            "fit_max_local": fit,
            "shared": shared,
        }
        self.engine = MegaMoeTPEngine(**kw)
        if big_ok and bmin != 0 and self.engine.mmax < small_max:
            lim = self.engine.mmax + 1
            self.bigm_m = min(self.bigm_m, lim) if self.bigm_m else lim
        if (
            not cfg.fit_max_local
            and self._big(cfg.max_local_tokens)
            and self._bigm_max_local_tokens < cfg.max_local_tokens
        ):
            self.engine.arena.close()
            raise ValueError(
                f"MegaMoeTP: max_local_tokens={cfg.max_local_tokens} exceeds "
                f"big-M capacity {self._bigm_max_local_tokens}; "
                "set fit_max_local=True to allow a lower capacity"
            )
        # (act_dtype "auto") the a16w4 small engine of the batches below a16_max_tokens
        # global tokens (its own buffers / arena: an engine's activation format is fixed)
        self.engine16 = None
        self.a16_local = 0  # local token counts below this run engine16
        if cfg.act_dtype == "auto":
            # (a16w4 is small-M only: at most DYN_MAX global tokens, whatever a16_max_tokens)
            self.a16_local = min(
                -(-cfg.a16_max_tokens // cfg.world_size), DYN_MAX // cfg.world_size + 1
            )
            m16 = min(small_max, self.a16_local - 1)
            if m16 >= 1:
                self.engine16 = MegaMoeTPEngine(
                    **{
                        **kw,
                        "max_local_tokens": m16,
                        "act_dtype": "bf16",
                        "fit_max_local": True,
                    }
                )
                # (what it runs -- its capacity, small-M kernels that fit: the batches from
                # the first it does not on run a4w4)
                e16 = self.engine16
                self.a16_local = min(
                    self.a16_local,
                    next(
                        (m for m in range(1, e16.mmax + 1) if not e16.sm_ok(m)),
                        e16.mmax + 1,
                    ),
                )
            else:
                self.a16_local = 0

    def _ar_pad(self, x, tw, ids):
        """(ar, a batch that is not a multiple of tp) the batch in buffers padded to one
        (kept per batch size: the pad rows written once, the launch arguments stable)"""
        M, tp = x.shape[0], self.cfg.world_size
        key = (M, tw.dtype, ids.dtype)
        buf = self._pads.get(key)
        if buf is None:
            n = tp - M % tp
            buf = self._pads[key] = (
                x.new_zeros((M + n, x.shape[1])),
                tw.new_zeros((M + n, *tw.shape[1:])),
                ids.new_full((M + n, *ids.shape[1:]), -1),
            )
        for dst, src in zip(buf, (x, tw, ids)):
            dst[:M].copy_(src)
        return buf

    def _bigm_tuned_min(self, device) -> int:
        """the smallest tuned batch (global tokens) of this shape and comm mode in the big-M
        table (0: none)"""
        cfg = self.cfg
        key = {
            **device_key(device),
            "model_dim": cfg.model_dim,
            "inter_dim": cfg.inter_dim,
            "experts": cfg.experts,
            "topk": cfg.topk,
            "tp": cfg.world_size,
        }
        path = AITER_CONFIGS.AITER_CONFIG_MEGA_MOE_TP_BIGM_FILE
        for mode in (cfg.comm_mode, ""):
            rows = tuned_rows(path, {**key, "mode": mode}, "tokens")
            if rows:
                return min(rows)
        return 0

    def _eng(self, local_tokens: int):
        """the small engine of this local token count (act_dtype "auto": a16w4 below
        a16_max_tokens global tokens)"""
        if self.engine16 is not None and local_tokens < self.a16_local:
            return self.engine16
        return self.engine

    def _engines(self):
        return [self.engine] + ([self.engine16] if self.engine16 is not None else [])

    def forward(
        self,
        x_local: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        out: torch.Tensor | None = None,
        tail=None,
        bf16: bool = False,
    ):
        """ag_rs: x [m, H] (own tokens); ar: x [M, H] replicated. tail (ag_rs, see
        tail_ok): (res_in, res_out, norm_w) -> also res_out = y + res_in and the FP8 rows
        (+ fp32 scales; bf16: + the bf16 rows) of the norm of res_out: returns (y, q,
        scale[, rows]), each [tp * m, ...] with rank r's rows at r * m. engine.tn_local
        (default True): only this rank's rows are written (the others are undefined);
        False: every rank's."""
        res = self._moev2(x_local, topk_weights, topk_ids, out, tail, bf16)
        if res is not None:
            return res
        if self._big(self._local(x_local.shape[0])):
            # the small engine's input checks (up to max_local_tokens), then the big-M
            # kernel's input types (int32 ids, f32 weights, contiguous; no-ops if so)
            self.engine._local_tokens(
                x_local,
                topk_weights,
                topk_ids,
                limit=self.max_local_tokens,
                uneven=True,
            )
            self.engine._check_out(out, x_local.shape[0])
            if tail is not None:
                self.engine._check_tail(tail, x_local.shape[0])
            x_local = x_local.contiguous()
            topk_weights = topk_weights.to(torch.float32).contiguous()
            topk_ids = topk_ids.to(torch.int32).contiguous()
            if self.cfg.comm_mode == "ar":
                return self._bigm_ar(x_local, topk_weights, topk_ids, out, tail)
            local = bool(self.engine.tn_local)
            res = self.bigm().moe(
                x_local, topk_weights, topk_ids, out=out, tail=tail, local=local
            )
            if tail is not None and bf16:
                res = (*res, self._bigm_rows(tail[1], tail[2], local))
            return res
        eng = self._eng(self._local(x_local.shape[0]))
        M, tp = x_local.shape[0], self.cfg.world_size
        if self.cfg.comm_mode == "ar" and M % tp and x_local.dim() == 2:
            # (ar: the replicated batch in equal parts per rank) the rows up to a multiple
            # of tp: zero, no route; their outputs dropped
            x, tw, ids = self._ar_pad(x_local, topk_weights, topk_ids)
            eng._check_out(out, M)
            y = eng(x, tw, ids)[:M]
            return y if out is None else out.copy_(y)
        return eng(x_local, topk_weights, topk_ids, out, tail=tail, bf16=bf16)

    def _moev2(self, x_local, topk_weights, topk_ids, out, tail, bf16):
        """The output of the moev2 path that claims this call, or None to run here."""
        if not moev2_paths.any_active():
            return None
        call = {
            "mtp": self,
            "x": x_local,
            "topk_weights": topk_weights,
            "topk_ids": topk_ids,
            "out": out,
            "tail": tail,
            "bf16": bf16,
        }
        v2_path = moev2_paths.route_to_v2(call, "mega_tp")
        if v2_path is None:
            return None
        res = v2_path.run(call)
        return None if res is moev2_paths.DECLINED else res

    def _local(self, rows: int) -> int:
        """local tokens of a forward of these input rows (ar: replicated, rows / tp per rank)"""
        tp = self.cfg.world_size
        return -(-rows // tp) if self.cfg.comm_mode == "ar" else rows

    def _bigm_ar(self, x, topk_weights, topk_ids, out, tail):
        """ar on the big-M kernel: this rank's rows of the replicated batch (ag_rs), every
        rank's y gathered inside the kernel -> y [M, H] (out, else a workspace view)"""
        if tail is not None:
            raise ValueError("MegaMoeTP: no fused tail in the ar mode's big-M path")
        M, H = x.shape
        tp, r = self.cfg.world_size, self.cfg.rank
        m = -(-M // tp)
        lo, hi = min(r * m, M), min((r + 1) * m, M)
        xs, tw, ids = x[lo:hi], topk_weights[lo:hi], topk_ids[lo:hi]
        if hi - lo < m:  # the last ranks' rows of an uneven batch: zero / no route
            n = hi - lo
            xs = torch.cat([xs, x.new_zeros((m - n, H))])
            tw = torch.cat([tw, tw.new_zeros((m - n, tw.shape[1]))])
            ids = torch.cat([ids, ids.new_full((m - n, ids.shape[1]), -1)])
        xs, tw, ids = xs.contiguous(), tw.contiguous(), ids.contiguous()
        if M == tp * m:
            full = (x.contiguous(), topk_weights.contiguous(), topk_ids.contiguous())
            return self.bigm().moe(xs, tw, ids, out=out, gather=True, full=full)
        ya = self.bigm().moe(xs, tw, ids, gather=True)[:M]
        if out is None:
            return ya
        _kcopy(out, ya)
        return out

    def _bigm_rows(self, res_out, norm_w, local):
        """the big-M tail's bf16 rows [tp * m, H]: (Gemma)RMSNorm of res_out at this rank's
        position, the other ranks' rows too unless local (the kernel writes the FP8 rows
        only), exchanged through the big-M arena (device copies over xGMI; the caller's group
        may be a CPU group)."""
        r = res_out.to(torch.float32, copy=True)  # (scaled in place below)
        w = norm_w.float() + 1.0 if self.engine.tn_gemma else norm_w.float()
        inv = torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + float(self.engine.tn_eps))
        rows = r.mul_(inv).mul_(w).to(torch.bfloat16)
        return self.bigm().gather_rows(rows, local=local)

    def _big(self, local_tokens: int) -> bool:
        return bool(self.bigm_m) and local_tokens >= self.bigm_m

    def bigm(self):
        """The big-M kernel's host object (collective on first use: its SDMA queues, arena).
        prepare() creates it (and compiles its kernels) when big batches are reachable.
        """
        if self._bigm is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "MegaMoeTP: the big-M path first used inside CUDA graph capture; "
                    "call prepare(local_tokens) (or run it eagerly) first"
                )

            cfg, a = self.cfg, self._bigm_args
            self._bigm = MegaMoeTPBigM(
                hidden=cfg.model_dim,
                inter=cfg.inter_dim,
                experts=cfg.experts - 1,  # bigm counts the last expert apart (shared)
                topk=cfg.topk - 1,
                # (the big-M kernel runs on local rows padded to a multiple of PAD)
                max_tokens=-(-cfg.max_local_tokens // PAD) * PAD * cfg.world_size,
                eps=self.engine.tn_eps,
                gemma=self.engine.tn_gemma,
                swiglu_limit=self.engine.swiglu_limit,
                w1=a["w1"],
                w1_scale=a["w1_scale"],
                w2=a["w2"],
                w2_scale=a["w2_scale"],
                group=a["group"],
                device=a["device"],
                act=cfg.activation.name.lower(),
                ygather=cfg.comm_mode == "ar",
                shared=self.shared,
                a8=cfg.act_dtype == "fp8",
                h4=cfg.act_dtype == "fp8" and cfg.h_dtype == "fp4",
                p_dtype=cfg.p_dtype,
                comm_dtype=cfg.comm_dtype,
                ar_gather=cfg.ar_gather,
                situ=(
                    cfg.beta if cfg.beta is not None else 1.0,
                    cfg.linear_beta if cfg.linear_beta is not None else 1.0,
                ),
            )
        return self._bigm

    __call__ = forward

    def set_weights(
        self,
        *,
        w1: torch.Tensor,
        w1_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        w1_shared: torch.Tensor | None = None,
        w1_shared_scale: torch.Tensor | None = None,
        w2_shared: torch.Tensor | None = None,
        w2_shared_scale: torch.Tensor | None = None,
    ) -> None:
        """Run the next forwards on another layer's weights of the same shape (and the same
        shared expert format)."""
        shared = _shared(w1_shared, w1_shared_scale, w2_shared, w2_shared_scale)
        for eng in self._engines():
            eng.set_weights(w1, w1_scale, w2, w2_scale, shared)
        self.shared = shared
        self._bigm_args.update(w1=w1, w1_scale=w1_scale, w2=w2, w2_scale=w2_scale)
        if self._bigm is not None:
            self._bigm.set_weights(w1, w1_scale, w2, w2_scale, shared=shared)

    def prepare(
        self,
        local_tokens,
        tail: bool = False,
        tail_bf16: bool = False,
        warmup: bool = True,
    ) -> None:
        """Collective: compile, arm and (warmup) run once and check the launch configs
        of these local token counts (tail / tail_bf16: their fused-tail variants). When the
        big-M path is reachable (max_local_tokens >= bigm_m) it is set up (SDMA queues, arena)
        and (warmup) every big-M kernel a batch up to max_local_tokens can launch is compiled
        (or loaded from the disk cache) and run once: always the plain variant and, with
        tail / tail_bf16, its fused-tail variant too. Then no big-M batch compiles while
        serving (a compile stalls every rank) or inside CUDA graph capture.
        """
        ts = [local_tokens] if isinstance(local_tokens, int) else list(local_tokens)
        hi = self.cfg.max_local_tokens
        if self._big(hi):
            hi = self.max_local_tokens
        bad = [t for t in ts if int(t) > hi]
        if bad:
            raise ValueError(
                f"MegaMoeTP.prepare: local_tokens {bad} exceed "
                f"max_local_tokens={hi}"
            )
        ar = self.cfg.comm_mode == "ar"
        btail = (tail or tail_bf16) and not ar  # (the ar big-M path has no tail)
        small = [t for t in ts if not self._big(t)]
        for eng in self._engines():
            mine = [t for t in small if self._eng(t) is eng]
            if mine:
                eng.prepare(mine, tail, tail_bf16, warmup)
        if not self._big(hi):
            return
        b = self.bigm()
        if not warmup:
            return
        rows = b.io_rows_per_kernel(self.bigm_m, hi)
        all_mps = range(
            -(-max(self.bigm_m, 1) // PAD) * PAD, -(-hi // PAD) * PAD + 1, PAD
        )
        b.prepare_chunks(all_mps)
        for use_tail in (False, True) if btail else (False,):
            b.precompile(rows, b.tailq(use_tail, self.engine.tn_local, ar))
        if ar:
            xl_rows = [m for m in rows if m <= hi]
            if xl_rows:
                b.precompile(
                    xl_rows, b.tailq(False, self.engine.tn_local, True), xl=True
                )
        cfg, dev = self.cfg, b.device

        def _warmup_inputs(m_rows: int):
            x = torch.zeros((m_rows, cfg.model_dim), dtype=torch.bfloat16, device=dev)
            # balanced routing: token i's slot j to expert (i (topk - 1) + j) % (experts - 1),
            # the shared expert (experts - 1) last
            r = torch.arange(m_rows, device=dev)[:, None] * (
                cfg.topk - 1
            ) + torch.arange(cfg.topk - 1, device=dev)
            ids = torch.cat(
                [
                    r % (cfg.experts - 1),
                    torch.full((m_rows, 1), cfg.experts - 1, device=dev),
                ],
                1,
            )
            ids = ids.to(torch.int32).contiguous()
            tw = torch.full(
                (m_rows, cfg.topk), 1.0 / cfg.topk, dtype=torch.float32, device=dev
            )
            return x, tw, ids

        for m_rep in rows:
            m_loc = min(m_rep, hi)
            m = m_loc * cfg.world_size if ar else m_loc  # (ar: the replicated batch)
            x, tw, ids = _warmup_inputs(m)
            self.forward(x, tw, ids)
            if ar and m_loc % PAD == 0:
                if cfg.world_size > 1 or m_loc > self.bigm_m:
                    self.forward(x[:-1], tw[:-1], ids[:-1])
                elif hi > m_loc:
                    self.forward(*_warmup_inputs(m_loc + 1))
            if btail:
                res = torch.zeros(
                    (m_loc, cfg.model_dim), dtype=torch.bfloat16, device=dev
                )
                self.forward(x, tw, ids, tail=(res, res, x[0]), bf16=tail_bf16)
            torch.cuda.synchronize(dev)

    @property
    def max_local_tokens(self) -> int:
        return (
            self._bigm_max_local_tokens
            if self._big(self.cfg.max_local_tokens)
            else self.engine.mmax
        )

    def tail_ok(self, local_tokens: int) -> bool:
        """forward(tail=...) runs for this local token count."""
        if self._big(local_tokens):
            return self.cfg.comm_mode == "ag_rs"
        return self._eng(local_tokens).tail_ok(local_tokens)

    def launch_config(self, local_tokens: int) -> LaunchCfg | None:
        """The small engine's launch config of this local token count; None: the batch
        runs the big-M kernel (see bigm_plan)."""
        if self._big(local_tokens):
            return None
        return self._eng(local_tokens).config(local_tokens)

    def bigm_plan(self, local_tokens: int):
        """The big-M kernel's plan of this local token count: ((chunk weights),
        ((AITER_BIGM_* option, value), ...)); None: the small engine runs it."""
        if not self._big(local_tokens):
            return None
        m = -(-local_tokens // PAD) * PAD
        return self.bigm()._plan(m * self.cfg.world_size)

    def error_flag(self) -> torch.Tensor:
        """Sticky watchdog bits (nonzero: a launch timed out) as a device tensor (no
        sync): the small engine's, | ERR_BIGM for a big-M one."""
        e = self.engine.error_flag()
        if self.engine16 is not None:
            e = e | self.engine16.error_flag()
        if self._bigm is None:
            return e
        return e | (self._bigm.error_flag().ne(0).to(e.dtype) * ERR_BIGM)

    def poll_errors(self) -> int:
        """Nonzero if a wait inside the kernel gave up (a peer never arrived)."""
        e = self.engine.poll_errors()
        if not e and self.engine16 is not None:
            e = self.engine16.poll_errors()
        if not e and self._bigm is not None:
            e = self._bigm.poll_errors()
        return e

    def check_errors(self) -> None:
        """Raise RuntimeError (and clear) if a wait gave up since the last check."""
        if self._bigm is not None and self._bigm.poll_errors():
            self._bigm.clear_errors()
            raise RuntimeError(
                "MegaMoeTP: a big-M wait on a peer gave up (results invalid)"
            )
        for eng in self._engines():
            eng.check_errors()

    def clear_errors(self) -> None:
        for eng in self._engines():
            eng.clear_errors()
        if self._bigm is not None:
            self._bigm.clear_errors()

    def reset(self) -> None:
        """Collective: restart the cross-rank state (after a timeout / desync)."""
        for eng in self._engines():
            eng.reset()
        if self._bigm is not None:
            self._bigm.reset()

    def close(self) -> None:
        """Collective: release the IPC memory and the MORI SDMA queues (the instance is
        unusable afterwards)."""
        if self._bigm is not None:
            self._bigm.close()
            self._bigm = None
        for eng in self._engines():
            eng.arena.close()

    # ---- decode-size chain (no instance, no collective): see the module docstring

    @staticmethod
    def small_weights(
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
        router_weight,
        router_bias,
    ) -> dict | None:
        """The per-layer operands of ``forward_small``, built once at weight loading from
        the shared expert's row-major MXFP8 tensors (gate_up [2I, H] E4M3FN + E8M0 scale
        [2I, H / 32], down [H, I] + [H, I / 32]) and the router gate [128, 6144] / bias
        [128]; None where the chain is not available (not gfx950 or no tuned rows, another
        shape). See ``chain.small_weights``."""
        return _chain.small_weights(
            shared_w1,
            shared_w1_scale,
            shared_w2,
            shared_w2_scale,
            router_weight,
            router_bias,
        )

    @staticmethod
    def small_ok(rows: int) -> bool:
        """``forward_small`` serves this row count here (8-128 rows, gfx950, a tuned row)."""
        return _chain.small_ok(rows)

    @staticmethod
    def forward_small(
        x,
        w1,
        w1_scale,
        w2,
        w2_scale,
        small,
        routed_scaling_factor=2.0,
        num_valid_rows=None,
    ) -> torch.Tensor:
        """Router + routed experts + shared expert of bf16 ``x`` [rows, 6144] (8-128 rows)
        as a chain of five launches: ``w1`` / ``w2`` the routed MXFP4 weights
        (``shuffle_weight(16, 16)``) with their ``shuffle_scale`` scales, ``small`` from
        ``small_weights``. Returns this rank's partial bf16 [rows, 6144] (not all-reduced);
        rows from ``num_valid_rows`` on are zeros. ValueError outside the contract. See
        ``chain.forward_small``."""
        return _chain.forward_small(
            x,
            w1,
            w1_scale,
            w2,
            w2_scale,
            small,
            routed_scaling_factor,
            num_valid_rows,
        )
