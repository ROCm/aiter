# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Segments `mega_moe_tp.small` and `mega_moe_tp.bigm`: `MegaMoeTP` (gfx950, TP), the
whole layer from the TP gather to the reduce in one launch, with the fused tail where
legacy fuses it.

The kernels stay in `aiter.ops.flydsl.kernels.mega_moe_tp`. Both segments wrap one
`MegaMoeTP` instance (`adopt`), which the caller builds and closes: `small` is its
small-batch engine (`MegaMoeTPEngine`, graph-capturable), `bigm` its big-M kernel
(`MegaMoeTPBigM`, chunked over SDMA, capturable after `prepare()` though `MegaMoeTPTemplate`
still keeps `graph_capturable=False` for BigM buckets, set up on first use or by the
instance's `prepare`). A call runs the one legacy's switch picks (`serves`: the
instance's `_big` of the call's local tokens). Structure: `comm_mode` (ag_rs or ar),
`comm_dtype` (the wire, fp8 is lossy) and the capacity (`capacity`: the small engine's
local tokens; big-M from `threshold` up to the instance's `max_local_tokens`). The two
tuned CSVs stay the kernels' own tables.

The instance has one watchdog and one cross-rank state: the small segment, which every
engine has (bucket 1 is below the switch), reports `health()` (legacy's
`poll_errors()`, a sync, with `check_errors`' reasons) and runs `reset()` (legacy's
`reset()`, collective) for both kernels; the big-M segment has neither. Neither frees the instance (`release`,
`abort`): the caller's `close()` does.

`workspace_bytes()` is the instance's memory the segment runs on, though the caller
allocated it: small, its engine's arena (`symmetric`) and buffers (`device`), read off
the instance; big-M, what its constructor allocates (computed from the config; zero
when big batches are unreachable). `symmetric` here is torch memory (IPC-mapped), not
a MORI heap. Not counted: MORI's SDMA queues, the unit table growing for a tuned plan
with more chunks, big-M's chunk table per batch size, the small engine's converted
inputs of its last call (kept), the ar padding buffers per uneven batch size (kept),
per-call temporaries.
"""

import torch

from aiter import dtypes

from ..dispatch.buf import CALL_INPUT, Buf
from ..dispatch.ops import Op
from ..problem import FrozenMap, ScaleSpec
from .base import RUNTIME_CLAMPS, Cap, MemoryNeed, Params, Segment
from .mxfp4 import mxfp4


def _engine_module():
    from aiter.ops.flydsl.kernels.mega_moe_tp import mega_moe_tp

    return mega_moe_tp


_LOSSY = FrozenMap({"comm_dtype": frozenset({"fp8"})})


def _group_ranks(group) -> list:
    """The global ranks of `group` (a process group or a `GroupCoordinator`; None: the
    default group), in group-rank order."""
    import torch.distributed as dist

    group = getattr(group, "cpu_group", group)
    return dist.get_process_group_ranks(dist.group.WORLD if group is None else group)


class _MegaMoeTPSegment(Segment):
    covers = (Op.COMM_IN, Op.COMM_OUT)
    stateful = True
    output_lifetime = "until_next_forward"
    lossy_values = _LOSSY
    default_lossy = _LOSSY

    def __init__(self, mtp):
        self.mtp = mtp

    @classmethod
    def adopt(cls, mtp):
        return cls(mtp)

    def reads(self, p):
        return (CALL_INPUT,)

    def produces(self, p, params):
        return Buf("out", ScaleSpec(dtypes.bf16))

    def build(self, p, params):
        return self

    def serves(self, rows: int) -> bool:
        """Whether legacy's switch runs a call of `rows` input rows on the big-M
        kernel (`rows`: ag_rs, this rank's; ar, the replicated batch)."""
        mtp = self.mtp
        return mtp._big(mtp._local(rows))


class MegaMoeTPSmall(_MegaMoeTPSegment):
    """The instance's small-batch engine; also the instance's health and reset (see the
    module docstring)."""

    name = "mega_moe_tp.small"
    capabilities = (
        Cap(
            arch=frozenset({"gfx950"}),
            w1=frozenset({mxfp4()}),
            w2=frozenset({mxfp4()}),
            out_dtype=frozenset({dtypes.bf16}),
            activation=frozenset({"silu", "swiglu", "situv2"}),
            shared=True,
            parallel=True,
            tail=True,
            clamps=RUNTIME_CLAMPS,
        ),
    )
    structure_params = frozenset({"comm_mode", "comm_dtype", "capacity"})

    def params(self) -> Params:
        cfg = self.mtp.cfg
        return Params(
            comm_mode=cfg.comm_mode,
            comm_dtype=cfg.comm_dtype,
            capacity=self.mtp.engine.mmax,
        )

    def workspace_bytes(self) -> MemoryNeed:
        """Every small engine's (`act_dtype="auto"`: also the a16w4 one)."""
        engines = self.mtp._engines()
        return MemoryNeed(
            device=sum(
                t.nbytes
                for e in engines
                for t in (e.ctrl, e.routes, e.y, e.proutes, e.xg)
            ),
            symmetric=sum(e.arena.storage.nbytes for e in engines),
        )

    def check_context(self, ctx) -> None:
        cfg = self.mtp.cfg
        if (ctx.rank, ctx.world_size) != (cfg.rank, cfg.world_size):
            raise ValueError(
                f"the instance is rank {cfg.rank} of {cfg.world_size}; the engine's "
                f"group has rank {ctx.rank} of {ctx.world_size}"
            )
        if ctx.world_size == 1:
            return
        # The instance waits on the peers its arena was mapped with.
        peers = _group_ranks(self.mtp.engine.arena.group)
        group = _group_ranks(ctx.process_group or ctx.comm)
        if peers != group:
            raise ValueError(
                f"the instance's group is global ranks {peers}, the engine's {group}: "
                "the instance runs on its own group, so the engine needs that group"
            )

    def forward(self, x, topk_weights, topk_ids, out, tail, bf16):
        """Legacy's small-engine statements of `MegaMoeTP.forward`: the engine of the
        local count (`_eng`), an ar batch that is not a multiple of tp padded to one."""
        mtp = self.mtp
        eng = mtp._eng(mtp._local(x.shape[0]))
        M, tp = x.shape[0], mtp.cfg.world_size
        if mtp.cfg.comm_mode == "ar" and M % tp and x.dim() == 2:
            x, tw, ids = mtp._ar_pad(x, topk_weights, topk_ids)
            eng._check_out(out, M)
            y = eng(x, tw, ids)[:M]
            return y if out is None else out.copy_(y)
        return eng(x, topk_weights, topk_ids, out, tail=tail, bf16=bf16)

    def health(self) -> str | None:
        """Legacy's `poll_errors()` (a sync) of the small engines and the big-M kernel;
        each flagged kernel's reason is the one `check_errors()` raises with."""
        mtp = self.mtp
        reasons = []
        if mtp._bigm is not None and mtp._bigm.poll_errors():
            reasons.append(
                "MegaMoeTP: a big-M wait on a peer gave up (results invalid)"
            )
        for engine in mtp._engines():
            err = engine.poll_errors()
            if err:
                names = [n for b, n in _engine_module()._ERR_NAMES if err & b]
                reasons.append(
                    f"MegaMoeTP rank {engine.rank}: a wait inside the kernel timed out "
                    f"({'|'.join(names)}); the output is invalid. Ranks out of step "
                    "(different call counts or local token counts) need reset()."
                )
        return "; ".join(reasons) or None

    def reset(self) -> None:
        """Legacy's `reset()` (collective): the small engine's and the big-M kernel's."""
        self.mtp.reset()


class MegaMoeTPBigM(_MegaMoeTPSegment):
    """The instance's big-M kernel: legacy's big-M branch of `MegaMoeTP.forward`, step
    for step (`check`, `inputs`, then `ar` or `ag_rs`)."""

    name = "mega_moe_tp.bigm"
    capabilities = (
        Cap(
            arch=frozenset({"gfx950"}),
            w1=frozenset({mxfp4()}),
            w2=frozenset({mxfp4()}),
            out_dtype=frozenset({dtypes.bf16}),
            activation=frozenset({"silu", "swiglu", "situv2"}),
            shared=True,
            parallel=True,
            tail=True,
            clamps=RUNTIME_CLAMPS,
        ),
    )
    structure_params = frozenset({"comm_mode", "comm_dtype", "threshold", "capacity"})

    def params(self) -> Params:
        cfg = self.mtp.cfg
        return Params(
            comm_mode=cfg.comm_mode,
            comm_dtype=cfg.comm_dtype,
            threshold=self.mtp.bigm_m,
            capacity=cfg.max_local_tokens,
        )

    def workspace_bytes(self) -> MemoryNeed:
        mtp = self.mtp
        if not mtp._big(mtp.cfg.max_local_tokens):
            return MemoryNeed()
        return bigm_need(mtp.cfg)

    def check(self, x, topk_weights, topk_ids, out, tail) -> None:
        """The small engine's input checks up to `max_local_tokens` (ar batches need
        not be a multiple of tp), of `out` and of the tail."""
        engine = self.mtp.engine
        engine._local_tokens(
            x,
            topk_weights,
            topk_ids,
            limit=self.mtp.cfg.max_local_tokens,
            uneven=True,
        )
        engine._check_out(out, x.shape[0])
        if tail is not None:
            engine._check_tail(tail, x.shape[0])

    def inputs(self, x, topk_weights, topk_ids) -> tuple:
        """The kernel's input types: contiguous rows, f32 weights, int32 ids."""
        return (
            x.contiguous(),
            topk_weights.to(torch.float32).contiguous(),
            topk_ids.to(torch.int32).contiguous(),
        )

    def ar(self, x, topk_weights, topk_ids, out, tail):
        """ar: this rank's rows of the replicated batch, every rank's output gathered
        in the kernel (raises with a tail)."""
        return self.mtp._bigm_ar(x, topk_weights, topk_ids, out, tail)

    def ag_rs(self, x, topk_weights, topk_ids, out, tail, bf16):
        """ag_rs: the big-M kernel on this rank's rows, with the fused tail (bf16: and
        the tail's bf16 rows)."""
        mtp = self.mtp
        local = bool(mtp.engine.tn_local)
        res = mtp.bigm().moe(x, topk_weights, topk_ids, out=out, tail=tail, local=local)
        if tail is not None and bf16:
            res = (*res, mtp._bigm_rows(tail[1], tail[2], local))
        return res


def bigm_need(cfg) -> MemoryNeed:
    """The bytes `MegaMoeTPBigM(...)` allocates for this `MegaMoeTPConfig`, as
    `MegaMoeTP.bigm()` builds it: its `SdmaComm` arena (`symmetric`) and the device
    buffers of its constructor and `SdmaComm.commit`."""
    from aiter.ops.flydsl.kernels.mega_moe_tp import bigm_compute as bc
    from aiter.ops.flydsl.kernels.mega_moe_tp import mega_moe_tp_config as c

    tp, H, I, K1, NE = (
        cfg.world_size,
        cfg.model_dim,
        cfg.inter_dim,
        cfg.topk,
        cfg.experts,
    )
    T = -(-cfg.max_local_tokens // c.PAD) * c.PAD * tp
    # the reduce-scatter rows: bf16 with comm_dtype "bf16" (AITER_BIGM_EB), else int8
    RB = 2 * H if cfg.comm_dtype == "bf16" else c.i8_row_bytes(H)
    ar = cfg.comm_mode == "ar"
    a8 = cfg.act_dtype == "fp8"
    h4 = a8 and cfg.h_dtype == "fp4"
    regions = bc.bigm_region_sizes(H, T, K1, tp, rb=RB, ygather=ar, a8=a8).values()
    align = _engine_module()._ALIGN
    cursor = 0
    for n in regions:
        cursor = -(-cursor // align) * align + max(n, 1)
    m = T // tp
    nab = bc.bigm_nab(H, I, a8=a8, h4=h4)
    if nab is None:
        raise ValueError(
            f"MegaMoeTP big-M: no A ring depth fits hidden {H} / inter {I}"
        )
    rg, _ = nab
    uslots = bc.bigm_uslots(tp, m, K1, NE, rg)
    device = (
        tp * 8  # bases
        + 2 * tp * c.NQ * 4  # consumed
        + 8 * 8  # offs
        + 3 * m * H * 2  # normed, resout, ybuf
        + T * K1 * (H * 2 + 4 + 4)  # routes, lrix, lwt
        + 8 * uslots * 4 * 4  # utab
        + c.BIGM_CTRL_TOTAL * 4  # ctrl
        + m * H * 2
        + m * K1 * 4
        + m * K1 * 4
        + m * H * 2
        + T * H
        + T * 4  # pads
        # (ar, 8-bit y gather: AITER_BIGM_YG8) the dequantized gathered y rows
        + (
            T * H * 2
            if ar
            and (
                cfg.comm_dtype == "int8"
                or (cfg.comm_dtype == "fp8" and cfg.ar_gather in ("auto", "fp8"))
            )
            else 0
        )
    )
    return MemoryNeed(device=device, symmetric=-(-cursor // align) * align)
