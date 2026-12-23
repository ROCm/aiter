# SPDX-License-Identifier: MIT
"""Host side of the fused prefill all-reduce + AttnRes read: the IPC buffers and the launches. Kernels: kernels/comm/two_stage_allreduce.py (transport) and two_stage_allreduce_attn_res_prefill.py (row epilogue)."""

import flydsl.compiler as flyc
import torch

from aiter.ops.flydsl.graph_inputs import GraphInputTable
from aiter.ops.flydsl.kernels.comm.fused_attn_res_layout import FLAG_WORDS
from aiter.ops.flydsl.kernels.comm.transport import WORLD
from aiter.ops.flydsl.kernels.comm.two_stage_allreduce_attn_res_prefill import (
    build,
    compile_hints,
)
from aiter.ops.flydsl.kernels.tensor_shim import current_stream_arg

#: Knobs that drop the system-scope release / acquire around the flags: correct only when the data heap is uncached
#: (its stores bypass L2); on finegrained memory the peers read stale data (wrong output, 5 of 5 calls at 1024-4000
#: tokens in review).
LIGHT_SYNC_KNOBS = ("lsync", "cpq_l")


def check_light_sync(knobs, data_mem, *, owner):
    """Raise if *knobs* turn on light sync on a data heap that is not uncached."""
    on = [k for k in LIGHT_SYNC_KNOBS if int((knobs or {}).get(k, 0))]
    if on and data_mem != "uncached":
        raise ValueError(
            f"{owner}: knobs {on} drop the system release / acquire around the flags, which is correct only "
            f"on the uncached data heap, got data_mem={data_mem!r}; use data_mem 'uncached' or turn them off"
        )


class FlyAllReduceAttnResPrefill:
    """Fused prefill all-reduce + AttnRes read on the exact two-stage transport.

    Outside a graph capture the input is copied into this rank's registered buffer (in the kernel with the cpq
    knob, else by the host). A call recorded inside ``capture()`` (every rank, the same captures in the same order)
    instead reads every rank's input in place: its kernel takes a row of the graph input table, filled with the
    ranks' input addresses when the capture ends, and runs without the copy (``graph_knobs``).

    Construction is a collective: the IPC buffers (registered input, tmp, flags) on symmetric heaps, one set per
    (group, max size). Flag layout: kernels/comm/fused_attn_res_layout.py.
    """

    def __init__(
        self, group, device, rank, max_numel, world=WORLD, data_mem="finegrained"
    ):
        from aiter.ops.flydsl.communication_ops_host_utils import IpcSymmetricHeap

        self.group = group
        self.data_mem = data_mem
        self.rank = int(rank)
        self.device = device
        self.max_numel = int(max_numel)
        self.world = int(world)
        if not 2 <= self.world <= WORLD:
            raise ValueError(
                f"FlyAllReduceAttnResPrefill: world size 2..{WORLD} (the flag layout has TP8 slots), got {self.world}"
            )
        if data_mem not in ("uncached", "finegrained"):
            raise ValueError(
                f"FlyAllReduceAttnResPrefill: data_mem must be 'uncached' or 'finegrained', got {data_mem!r}"
            )

        def heap(memory):
            return IpcSymmetricHeap(
                rank=rank,
                world_size=self.world,
                device=device,
                group=group,
                memory=memory,
            )

        self.heap_data = heap(data_mem)
        self.heap_flag = heap("uncached")
        self._heaps = [self.heap_data, self.heap_flag]
        self._launch = {}
        # An allocation that fails on one rank (an OOM) is passed into every heap's publish, which every rank
        # joins: the failure is voted and raised on all of them instead of leaving the peers waiting in it.
        error = None
        try:
            self.inbuf = self.heap_data.create_tensor((self.max_numel,), torch.bfloat16)
            self.tmp = self.heap_data.create_tensor(
                (self.max_numel // self.world + 64,), torch.bfloat16
            )
            self.flags = self.heap_flag.create_tensor((FLAG_WORDS,), torch.int32)
            self.flags.zero_()
            # the graph input table (local), here so a failure is voted with the heaps' publish
            self._graph = GraphInputTable(self.group, self.rank, self.world, device)
            torch.cuda.synchronize(device)
        except Exception as exc:  # noqa: BLE001
            error = exc
        try:
            for h in self._heaps:
                h.publish(error=error)
        except Exception:
            # every rank raised at the same publish, so closing (a collective) is safe on all of them
            self.close()
            raise
        self.in_tab = self.heap_data.p2p_table(self.inbuf)
        self.tmp_tab = self.heap_data.p2p_table(self.tmp)
        self.flag_tab = self.heap_flag.p2p_table(self.flags)

    def capture(self):
        """Around a graph capture on every rank: registers the captured calls' inputs when it exits."""
        return self._graph.capture()

    @staticmethod
    def graph_knobs(knobs):
        """The knobs of the in-place launch a captured call runs: no copy-in."""
        return {k: v for k, v in (knobs or {}).items() if k not in ("cpq", "cpq_l")}

    def reads_in_place(self, m):
        """Whether a call of m tokens made now reads the ranks' inputs in place (inside capture(), on a stream
        capture, M a multiple of the world size: the kernel reads whole padded parts, and a registered input has
        no padding rows)."""
        return (
            self._graph.capturing
            and torch.cuda.is_current_stream_capturing()
            and m % self.world == 0
            and not self._graph.full()
        )

    def close(self):
        if getattr(self, "_graph", None) is not None:
            self._graph.close()
        for h in self._heaps:
            h.close()

    def _launch_for(self, H, nvb, nwg, nwaves, kn, wpe, eps, out_eps):
        """(key, launch builder state) of one launch: one build per (H, nvb, launch); the token count M is a
        launch argument, so a new prompt length does not build again (the kernel reads only base addresses and
        the strides passed in)."""
        check_light_sync(kn, self.data_mem, owner="FlyAllReduceAttnResPrefill")
        slots = self.__dict__.setdefault("_gslot", {})
        if int(nwg) not in slots:
            if len(slots) >= 64:
                raise ValueError(
                    "FlyAllReduceAttnResPrefill: grid-barrier slots exhausted (64 geometries)"
                )
            # In first-call order, so two ranks could number interleaved geometries differently; harmless, a
            # slot only indexes this rank's own flag heap.
            slots[int(nwg)] = len(slots)
        gb = slots[int(nwg)]
        key = (
            "fused",
            H,
            nvb,
            int(nwg),
            int(nwaves),
            tuple(sorted(kn.items())),
            int(wpe),
            float(eps),
            float(out_eps),
        )
        return key, gb

    def _args(self, inp, prefix, bank, cw, ow, out, pout, in_tab=None):
        return (
            self.in_tab if in_tab is None else in_tab,
            self.tmp_tab,
            self.flag_tab,
            prefix,
            bank,
            cw,
            ow,
            out,
            pout,
            bank.stride(0),
            bank.stride(1),
            inp.shape[0],
            inp,
            out,  # unused workspace argument
            current_stream_arg(inp.device),
        )

    def _zeros(self, H, nvb):
        """inp, prefix, bank, cw, ow, out, pout of a call on zeros: WORLD tokens, the smallest M."""
        m, dev, bf16 = self.world, self.device, torch.bfloat16
        z = [torch.zeros((m, H), dtype=bf16, device=dev) for _ in range(4)]
        bank = torch.zeros((m, nvb, H), dtype=bf16, device=dev)
        w = [torch.zeros(H, dtype=torch.float32, device=dev) for _ in range(2)]
        return z[0], z[1], bank, w[0], w[1], z[2], z[3]

    @staticmethod
    def _knobs(knobs):
        return {
            k: int(v) for k, v in {"ps_round": 1, **(knobs or {})}.items() if int(v)
        }

    def compile_only(
        self, H, nvb, nwg, nwaves, eps=1e-6, out_eps=1e-6, knobs=None, wpe=0
    ):
        """Compile and load one launch without running it: local, so a rank whose compile fails can tell its
        peers before any of them waits in the kernel. Compiled for the arguments of warm(), whose call then finds
        it and keeps the handle every later call runs."""
        kn = self._knobs(knobs)
        key, gb = self._launch_for(H, nvb, nwg, nwaves, kn, wpe, eps, out_eps)
        if key in self._launch:
            return
        launch = self.__dict__.setdefault("_built", {}).get(key)
        if launch is None:
            launch = self._built[key] = build(
                H, nvb, nwg, nwaves, self.rank, eps, out_eps, self.world, kn, gb
            )
        with compile_hints(wpe), torch.cuda.device(self.device):
            self._load_checked(launch, self._args(*self._zeros(H, nvb)), nwg)

    def _load_checked(self, launch, args, nwg):
        """Compile and load *launch* without running it, and raise unless its nwg workgroups fit on the GPU at
        once: every workgroup waits for all the others at the grid barrier, so a grid that cannot be resident
        hangs (nwg 640 and 768 at nvb 3, gfx950, 256 CUs: 2 workgroups of 4 waves per CU fit).
        """
        from aiter.ops.flydsl.comm_collectives_host_shared import (
            check_resident_grid,
            load_launcher,
        )

        cu_count = torch.cuda.get_device_properties(self.device).multi_processor_count
        check_resident_grid(
            launch,
            load_launcher(launch, *args),
            grid=int(nwg),
            cu_count=int(cu_count),
            owner="FlyAllReduceAttnResPrefill",
            fix="lower nwg (or nwaves) in the prefill launch config",
        )

    def warm(
        self,
        H,
        nvb,
        nwg,
        nwaves,
        eps=1e-6,
        out_eps=1e-6,
        knobs=None,
        wpe=0,
        zeros=None,
    ):
        """One call on zeros (_zeros(H, nvb) unless given), after compile_only on every rank; a collective, like
        every call."""
        inp, prefix, bank, cw, ow, out, pout = (
            self._zeros(H, nvb) if zeros is None else zeros
        )
        self.fused(
            inp, prefix, bank, cw, ow, out, pout, nwg, nwaves, eps, out_eps, knobs, wpe
        )

    def fused(
        self,
        inp,
        prefix,
        bank,
        cw,
        ow,
        out,
        pout,
        nwg,
        nwaves,
        eps=1e-6,
        out_eps=1e-6,
        knobs=None,
        wpe=0,
    ):
        """bank: [M, nvb, H] view (even row / block strides, unit stride on H). One grid-barrier slot per NWG, so geometries
        can be interleaved (inside CUDA graphs too); no counter the kernel waits on breaks when it wraps.

        ps_round is on unless knobs sets it to 0: without it the read scores the unrounded fp32 prefix + S and
        about 11% of out is off by one rounding.
        """
        self._check(inp, prefix, bank, cw, ow, out, pout)
        H = inp.shape[1]
        n = inp.numel()
        kn = self._knobs(knobs)
        in_tab = self.in_tab
        if self.reads_in_place(inp.shape[0]):
            kn = self.graph_knobs(kn)
            in_tab = self._graph.row(inp)
        elif not kn.get("cpq"):  # cpq copies the input in the kernel
            self.inbuf[:n].copy_(inp.view(-1))
        key, gb = self._launch_for(H, bank.shape[1], nwg, nwaves, kn, wpe, eps, out_eps)
        args = self._args(inp, prefix, bank, cw, ow, out, pout, in_tab)
        if (cf := self._launch.get(key)) is None:
            launch = self.__dict__.setdefault("_built", {}).get(key)
            if launch is None:
                launch = self._built[key] = build(
                    H,
                    bank.shape[1],
                    nwg,
                    nwaves,
                    self.rank,
                    eps,
                    out_eps,
                    self.world,
                    kn,
                    gb,
                )
            with compile_hints(wpe):
                # a launch not compiled by compile_only: check its grid fits before it can hang
                self._load_checked(launch, args, nwg)
                # compiles (or finds the compile_only binary) and runs this first call; later calls only launch
                self._launch[key] = flyc.compile(launch, *args)
        else:
            cf(*args)
        return out, pout

    def _check(self, inp, prefix, bank, cw, ow, out, pout):
        """Host-only checks: the kernel takes raw pointers, so a wrong dtype, layout or size would read or write
        out of place without an error."""
        if inp.dim() != 2:
            raise ValueError(
                f"FlyAllReduceAttnResPrefill: inp must be [M, H], got {tuple(inp.shape)}"
            )
        m, h = inp.shape
        # the rows are split over the ranks as M padded up to a multiple of the world size: the input buffer holds those
        mp = -(-m // self.world) * self.world
        if h % 512 or mp * h > self.max_numel:
            raise ValueError(
                f"FlyAllReduceAttnResPrefill: H % 512 == 0 and M (padded to a multiple of {self.world}) * H <= "
                f"{self.max_numel} needed, got M={m} H={h}"
            )
        bf16, f32 = torch.bfloat16, torch.float32
        for name, t, dtype, shape in (
            ("inp", inp, bf16, (m, h)),
            ("prefix", prefix, bf16, (m, h)),
            ("out", out, bf16, (m, h)),
            ("pout", pout, bf16, (m, h)),
            ("cw", cw, f32, (h,)),
            ("ow", ow, f32, (h,)),
        ):
            if t.dtype != dtype or tuple(t.shape) != shape or not t.is_contiguous():
                raise ValueError(
                    f"FlyAllReduceAttnResPrefill: {name} must be a contiguous {dtype} tensor of shape {shape}, "
                    f"got {t.dtype} {tuple(t.shape)} contiguous={t.is_contiguous()}"
                )
            if t.device != inp.device:
                raise ValueError(
                    f"FlyAllReduceAttnResPrefill: {name} is on {t.device}, inp on {inp.device}"
                )
        if (
            bank.dtype != bf16
            or bank.dim() != 3
            or bank.shape[0] < m
            or bank.shape[2] != h
            or bank.stride(2) != 1
            or bank.stride(0) % 2
            or bank.stride(1) % 2
            or bank.device != inp.device
        ):
            raise ValueError(
                f"FlyAllReduceAttnResPrefill: bank must be a bf16 [>= {m}, nvb, {h}] view with unit stride on H and even strides "
                f"on {inp.device}, got {bank.dtype} {tuple(bank.shape)} strides {bank.stride()} on {bank.device}"
            )
