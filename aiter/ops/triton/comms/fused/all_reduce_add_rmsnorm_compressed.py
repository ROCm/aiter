# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Fused all-reduce + residual add + RMSNorm with an fp8-compressed all-gather, for
gfx950 (TlLamport2QRMSNorm): TlLamport2RMSNorm whose two-shot all-reduce, for calls
of at least Q_MIN_ROWS rows, sends phase 2 (the all-gather of the reduced parts) as
fp8 e4m3fn with one fp32 scale (amax / 448) per 128 values, the open_fp8_quant scheme
of aiter's custom all-reduce. Phase 1 (the reduce-scatter) stays bf16: each part is
summed exactly in fp32, rounded once, then quantized once. Phase 2 moves half the
bytes, the all-reduce ~0.75x. Kernel: aiter/ops/triton/_triton_kernels/comms/fused/
all_reduce_add_rmsnorm_compressed.py; the RMSNorm is TlLamport2RMSNorm's.

residual_out of compressed calls is lossy: one fp8 rounding per value (at most 1/16
relative, plus the group scale). The owner of a part writes the dequantized values
too, so all ranks still get the same bits. Smaller calls, and every call on 2 GPUs,
run TlLamport2RMSNorm unchanged.

Usage:

    op = TlLamport2QRMSNorm(rank, world, hidden=8192, max_rows=2048)
    op.register(gloo_group)                                   # collective
    out, residual_out = op(x, residual, weight, eps[, scale])
    op.close()                                                # collective

Config: Q_MIN_ROWS (and TlLamport2RMSNorm's WS_BLK), by group size, come from
configs/gfx950/triton/fusions/all_reduce_add_rmsnorm_compressed/DEFAULT.json, or
the constructor's config argument: 1024 at 4 GPUs, 4096 at 8. Benchmark with
op_tests/op_benchmarks/triton/bench_all_reduce_add_rmsnorm_compressed.py, which
times every row count compressed (Q_MIN_ROWS 1) against the exact op.

Every wait of the compressed kernel has a time limit (timeout_s). A wait that passes
it writes [1, rank, program, site] into the error record of every rank (see error()
and SITES); reset() clears the inbox and the round counters afterwards.

Results (MI355X, H=8192, bf16, Triton 3.8, us/call, compressed vs exact):
  4 GPUs: 512 rows 87.50 vs 79.48, 1024 146.80 vs 151.60 (-3.2%), 2048 278.55 vs
          294.73 (-5.5%), 4096 521.05 vs 587.80 (-11.4%).
  8 GPUs: 1024 rows 104.56 vs 91.96, 2048 170.82 vs 172.13 (tie), 4096 321.64 vs
          333.99 (-3.7%), 8192 576.63 vs 656.60 (-12.2%).
Below the crossover the kernel is slower: one program runs 8 chunks in sequence,
so few rows leave too few programs (~53 us at 64 rows, 4 GPUs). The bounded polls
cost nothing measurable (A/B against unbounded polls).
"""

import torch
import triton

from aiter.ops.triton._triton_kernels.comms.fused.all_reduce_add_rmsnorm import TWO
from aiter.ops.triton._triton_kernels.comms.fused.all_reduce_add_rmsnorm_compressed import (
    QBLK,
    SUB,
    _ar_ws2q_kernel,
)
from aiter.ops.triton.comms.fused.all_reduce_add_rmsnorm import (
    MAX_GPUS,
    TlLamport2RMSNorm,
    _LamportInbox,
)
from aiter.ops.triton.utils.config_utils import (
    load_config_json,
    resolve_config_dir,
    select_leq_config,
)

_CONFIG_NAME = "ALL_REDUCE_ADD_RMSNORM_COMPRESSED"
SITES = {
    1: "reduce-scatter",
    2: "fp8 all-gather scales",
    3: "fp8 all-gather data",
}


def _get_config(world: int) -> dict:
    """The config of a group size: the crossover moves with it (see Results)."""
    config_dir = resolve_config_dir("fusions", _CONFIG_NAME, backend="triton")
    configs = load_config_json(f"{config_dir}/DEFAULT.json")
    return select_leq_config(configs, world, prefix="WORLD_LEQ_")


class TlLamport2QRMSNorm(TlLamport2RMSNorm):
    """TlLamport2RMSNorm; two-shot calls of >= Q_MIN_ROWS rows use the fp8-compressed
    all-gather. The arguments, the input validation and the replicated-residual
    contract are those of TlLamport2RMSNorm; config also takes Q_MIN_ROWS. timeout_s:
    the time limit of each wait of the compressed kernel."""

    def __init__(self, rank, nGPU, hidden, max_rows, config=None, timeout_s=60.0, **kw):
        config = _get_config(nGPU) if config is None else dict(config)
        super().__init__(rank, nGPU, hidden, max_rows, config=config, **kw)
        self.q_min = int(config["Q_MIN_ROWS"])
        assert self.q_min >= 1, f"Q_MIN_ROWS {self.q_min} must be >= 1"
        self.ticks = max(1, int(timeout_s * 1e8))  # the kernel counts 100 MHz ticks
        assert self.ticks < 2**63, "timeout_s is too large"
        # 4 or 8 GPUs only: with 2 GPUs the compressed kernel deadlocks (not yet
        # root-caused, 2026-12-07), so every call takes the exact path and no
        # compression inbox exists
        self.q_enabled = nGPU >= 4
        self._qinbox = None
        self._qbases = None
        if not self.q_enabled:
            return
        part = triton.cdiv(max_rows * self.words, nGPU)
        unit = QBLK * SUB
        self.qslot1 = triton.cdiv(part, unit) * unit  # phase-1 words per source
        self.qslot2 = self.qslot1 // 2 + self.qslot1 // 64  # fp8 data + scales
        self.qinbox_bytes = 3 * nGPU * (self.qslot1 + self.qslot2) * 4
        self.qcnt = torch.zeros(
            self.qslot1 // unit, dtype=torch.int32, device=self.device
        )

    def register(self, gloo_group):
        """Allocates the inboxes of this rank and maps the peers'. Collective."""
        super().register(gloo_group)
        if not self.q_enabled:
            return
        with torch.cuda.device(self.device):
            self._qinbox = _LamportInbox(gloo_group, self.qinbox_bytes)
        b = self._qinbox.bases()
        self._qbases = b + [b[self.rank]] * (MAX_GPUS - len(b))

    def close(self):
        """Unmaps the peers' inboxes and frees this rank's. Collective."""
        if self._qinbox is not None:
            self._qinbox.close()
            self._qinbox = None
        super().close()

    def error(self):
        """[0, 0, 0, 0], or [1, rank, program, site] after a wait of the compressed
        kernel timed out; see SITES. Synchronizes the device."""
        if self._qinbox is None:
            return [0, 0, 0, 0]
        return self._qinbox.error()

    def reset(self):
        """Clears the compression inbox, its error record and round counters, after a
        wait timed out. Collective, with no launch in flight."""
        if self._qinbox is None:
            return
        self._qinbox.reset()
        self.qcnt.zero_()
        torch.cuda.synchronize(self.device)

    def compressed(self, rows):
        return self.q_enabled and self.mode(rows) == TWO and rows >= self.q_min

    def _launch(
        self,
        x,
        residual,
        weight,
        eps,
        out_scale,
        out,
        res_out,
        rows,
        nw,
        quant,
        parts=("ar", "norm"),
    ):
        if "ar" in parts and self.compressed(rows):
            iv = lambda t: t.view(torch.int32)
            unit = QBLK * SUB
            part = triton.cdiv(triton.cdiv(nw, self.nGPU), unit) * unit
            _ar_ws2q_kernel[(part // unit,)](
                iv(x),
                iv(residual) if residual is not None else iv(x),
                iv(res_out),
                self.qcnt,
                nw,
                part,
                self.ticks,
                *self._qbases,
                RANK=self.rank,
                NGPU=self.nGPU,
                SLOT=self.qslot1,
                QSLOT=self.qslot2,
                HAS_RES=residual is not None,
                SUB=SUB,
                num_warps=self.nGPU,
            )
            parts = tuple(p for p in parts if p != "ar")
            if not parts:
                return
        super()._launch(
            x, residual, weight, eps, out_scale, out, res_out, rows, nw, quant, parts
        )
