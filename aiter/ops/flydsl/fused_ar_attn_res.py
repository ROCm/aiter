# SPDX-License-Identifier: MIT
"""Host side of the fused decode all-reduce + AttnRes read. Kernel and algorithm: kernels/comm/fused_ar_attn_res.py."""

import os

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.allreduce_policy import resolve_link
from aiter.ops.flydsl.comm_collectives_host_shared import (
    _StEngine,
    preload_launcher,
    resolve_inbox_flags,
)
from aiter.ops.flydsl.kernels.comm.fused_ar_attn_res import (
    build,
)


def geometry(num_tokens):
    """(workgroups per row, waves per workgroup). The same at every token count, so a row's sums run in the same
    order and its output does not depend on the batch size.
    """
    return 8, 2


# Largest batch the fused kernel serves: above it the caller's all-reduce + read is faster (kernel level, TP8).
FUSED_MAX_TOKENS = 8
MAX_NVB = 8


class _FusedRows:
    """The fused kernel for one batch size M: one IPC inbox (a collective to create), a compiled launch and an
    epoch-tagged scratch per nvb."""

    def __init__(
        self,
        *,
        group,
        device,
        rank,
        world_size,
        hidden,
        num_tokens,
        inbox_memory,
        link,
        eps,
    ):
        self.rank, self.world_size, self.hidden, self.M = (
            int(rank),
            int(world_size),
            int(hidden),
            int(num_tokens),
        )
        self.device = device
        self.nwg, self.nwaves = geometry(self.M)
        self.inbox_flags, self.resolved = resolve_inbox_flags(
            inbox_memory, world_size, resolve_link(link)
        )
        spec = self._build(MAX_NVB, eps)
        self._eng = _StEngine(
            spec=spec,
            group=group,
            rank=self.rank,
            world_size=self.world_size,
            inbox_flags=self.inbox_flags,
        )
        self._by_key = {(MAX_NVB, eps): self._prepare(spec, MAX_NVB)}

    def _build(self, nvb, eps):
        return build(
            self.hidden,
            nvb,
            self.nwg,
            self.nwaves,
            self.M,
            self.world_size,
            self.rank,
            self.resolved,
            *eps,
        )

    def _prepare(self, spec, nvb):
        n = nvb + 1
        gpart = torch.zeros(
            2 * self.M * self.nwg * (n * (n // 2 + 2)),
            dtype=torch.int64,
            device=self.device,
        )
        return [
            spec["launch"],
            gpart,
            None,
        ]  # launch, scratch, compiled handle (set at the first call)

    def _entry(self, nvb, eps):
        if (entry := self._by_key.get((nvb, eps))) is None:
            entry = self._by_key[(nvb, eps)] = self._prepare(self._build(nvb, eps), nvb)
        return entry

    def _args(self, gpart, inp, residual, bank, s0, s1, cw, ow, out2):
        return (
            s0,
            s1,
            inp,
            residual,
            bank,
            cw,
            gpart.data_ptr(),
            out2,
            ow,
            gpart.data_ptr(),
            int(self._eng._gpu_peer_ptrs),
            int(self._eng._colors),
            self.rank,
            fx.Stream(torch.cuda.current_stream().cuda_stream),
        )

    def compile_only(self, nvb, eps):
        """Compile the launch for (nvb, eps) and load it, without launching: local, so a rank whose compile fails
        can tell its peers before any of them waits in the kernel. The launch takes only addresses, scalars and
        the stream, so the binary is the one every later call runs."""
        launch, gpart, compiled = self._entry(nvb, eps)
        if compiled is None:
            p = gpart.data_ptr()
            with torch.cuda.device(self.device):
                preload_launcher(launch, *self._args(gpart, p, p, p, 0, 0, p, p, p))

    def run(self, inp, residual, bank, nvb, cw, ow, out2, eps):
        if (entry := self._by_key.get((nvb, eps))) is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"FlyQuickAllReduceAttnResDecode: M={self.M} nvb={nvb} eps={eps} was not warmed up before graph capture"
                )
            entry = self._entry(nvb, eps)
        launch, gpart, compiled = entry
        args = self._args(
            gpart,
            inp.data_ptr(),
            residual.data_ptr(),
            bank.data_ptr(),
            bank.stride(0),
            bank.stride(1),
            cw.data_ptr(),
            ow.data_ptr(),
            out2.data_ptr(),
        )
        if compiled is None:
            # compile once and keep the handle: calling the @flyc.jit launch re-traces it, ~35 ms of host time per
            # call outside a CUDA graph; the handle takes only addresses, scalars and the stream, as here
            entry[2] = flyc.compile(
                launch, *args
            )  # builds (or finds) and runs this first call
        else:
            compiled(*args)

    def close(self):
        self._eng.close()


class FlyQuickAllReduceAttnResDecode:
    """The decode all-reduce of a TP group followed by the attention-residual read, as one call.

    ``__call__(inp, residual, bank, nvb, cw, ow)`` takes this rank's partial ``inp`` [M, H] bf16, the running
    residual [M, H] bf16, the blocks ``bank`` [M, NB, H] bf16 (rows ``0..nvb`` valid), and the fp32 [H] score
    weight ``cw`` (score projection times score-norm weight) and output-norm weight ``ow``. It returns
    ``(out, prefix)``: the normed read and the new residual ``residual + all_reduce(inp)``.

    It runs the fused kernel up to ``FUSED_MAX_TOKENS`` tokens (and H % 512 == 0, 1 <= nvb <= 8, gfx950);
    elsewhere it returns None and the caller runs its own all-reduce and read. ``fuses()`` gives the same answer
    without a call. The first fused call at a new M sets up that M's IPC inbox, a collective: every rank must make
    it, outside graph capture (a warm-up pass does).
    """

    def __init__(
        self,
        *,
        group,
        device,
        rank,
        world_size,
        hidden,
        inbox_memory="uncached",
        link=None,
        max_fused_tokens=FUSED_MAX_TOKENS,
    ):
        self.group, self.device, self.rank, self.world_size = (
            group,
            device,
            int(rank),
            int(world_size),
        )
        self.hidden = int(hidden)
        self.inbox_memory, self.link = inbox_memory, link
        if not 0 <= int(max_fused_tokens) <= FUSED_MAX_TOKENS:
            # a row's workgroups wait on each other, so the grid (8 per token) must stay small enough to be resident
            raise ValueError(
                f"FlyQuickAllReduceAttnResDecode: max_fused_tokens must be in [0, {FUSED_MAX_TOKENS}], got {max_fused_tokens}"
            )
        self.max_fused_tokens = int(max_fused_tokens)
        # the fused kernel uses gfx950-only instructions (permlane swaps, 16x16x32 bf16 MFMA)
        self._fused_arch = get_gfx_runtime() == "gfx950"
        self._rows = {}

    def rows(self, m, eps=(1e-6, 1e-6)):
        """The fused kernel's state for batch size m, set up on first use: an IPC inbox with every peer, a
        collective that votes a failure onto every rank."""
        if (rows := self._rows.get(m)) is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"FlyQuickAllReduceAttnResDecode: M={m} was not warmed up before graph capture"
                )
            rows = self._rows[m] = _FusedRows(
                group=self.group,
                device=self.device,
                rank=self.rank,
                world_size=self.world_size,
                hidden=self.hidden,
                num_tokens=m,
                inbox_memory=self.inbox_memory,
                link=self.link,
                eps=tuple(float(e) for e in eps),
            )
        return rows

    def compile_only(self, m, nvb, eps=(1e-6, 1e-6)):
        """Compile and load the launch of (m, nvb, eps) without launching it (rows(m) first)."""
        self._rows[m].compile_only(nvb, tuple(float(e) for e in eps))

    def zeros(self, m, nvb):
        """The inputs of warm(m, nvb): inp / residual, bank and the weights, all zeros."""
        h = self.hidden
        z = torch.zeros((m, h), dtype=torch.bfloat16, device=self.device)
        bank = torch.zeros((m, nvb, h), dtype=torch.bfloat16, device=self.device)
        w = torch.zeros(h, dtype=torch.float32, device=self.device)
        return z, bank, w

    def warm(self, m, nvb, eps=(1e-6, 1e-6), zeros=None):
        """One call on zeros at (m, nvb, eps), after compile_only on every rank: keeps the launch handle, so later
        calls (inside a graph capture too) only launch. A collective, like every call.
        """
        z, bank, w = self.zeros(m, nvb) if zeros is None else zeros
        self(z, z, bank, nvb, w, w, *eps)

    def fuses(self, num_tokens, nvb):
        """Whether a call with these shapes runs the fused kernel (the same answer on every rank)."""
        return (
            self._fused_arch
            and 1 <= num_tokens <= self.max_fused_tokens
            and 1 <= nvb <= MAX_NVB
            and self.hidden % 512 == 0
        )

    def __call__(self, inp, residual, bank, nvb, cw, ow, score_eps=1e-6, out_eps=1e-6):
        m = inp.shape[0]
        if not self.fuses(m, nvb):
            # the caller's own all-reduce + read is faster here
            return None
        self._check(inp, residual, bank, nvb, cw, ow)
        # EXPERIMENT (branch attn_res_oneshot_epilogue only): the same read as an epilogue of the one-shot all-reduce
        if os.environ.get("AITER_AR_ATTN_RES_ONESHOT", "0") == "1" and float(
            score_eps
        ) == float(out_eps):
            if getattr(self, "_oneshot", None) is None:
                from aiter.ops.flydsl.one_shot_attn_res_proto import OneShotAttnResProto

                self._oneshot = OneShotAttnResProto(
                    group=self.group,
                    device=self.device,
                    rank=self.rank,
                    world_size=self.world_size,
                    hidden=self.hidden,
                )
            return self._oneshot(inp, residual, bank, nvb, cw, ow, score_eps)
        rows = self.rows(m, (score_eps, out_eps))
        out2 = torch.empty((2, m, self.hidden), dtype=inp.dtype, device=inp.device)
        rows.run(
            inp, residual, bank, nvb, cw, ow, out2, (float(score_eps), float(out_eps))
        )
        return out2[0], out2[1]

    def _check(self, inp, residual, bank, nvb, cw, ow):
        """Host-only metadata checks (graph-safe): the kernel takes raw pointers, so a wrong dtype, layout or
        device would read garbage without an error."""
        m, h = inp.shape[0], self.hidden
        bf16, f32 = torch.bfloat16, torch.float32
        for name, t, dtype, shape in (
            ("inp", inp, bf16, (m, h)),
            ("residual", residual, bf16, (m, h)),
            ("cw", cw, f32, (h,)),
            ("ow", ow, f32, (h,)),
        ):
            if t.dtype != dtype or tuple(t.shape) != shape or not t.is_contiguous():
                raise ValueError(
                    f"FlyQuickAllReduceAttnResDecode: {name} must be a contiguous {dtype} tensor of shape {shape}, "
                    f"got {t.dtype} {tuple(t.shape)} contiguous={t.is_contiguous()}"
                )
            if t.device != inp.device:
                raise ValueError(
                    f"FlyQuickAllReduceAttnResDecode: {name} is on {t.device}, inp on {inp.device}"
                )
        if (
            bank.dtype != bf16
            or bank.dim() != 3
            or bank.shape[0] < m
            or bank.shape[1] < nvb
            or bank.shape[2] != h
            or bank.stride(2) != 1
            or bank.device != inp.device
        ):
            raise ValueError(
                f"FlyQuickAllReduceAttnResDecode: bank must be bf16 [>= {m}, >= {nvb}, {h}] with unit stride on H and on "
                f"{inp.device}, got {bank.dtype} {tuple(bank.shape)} strides {bank.stride()} on {bank.device}"
            )

    def close(self):
        for rows in self._rows.values():
            rows.close()
        self._rows.clear()
