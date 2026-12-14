# SPDX-License-Identifier: MIT
"""Host side of the fused prefill all-reduce + AttnRes read. Kernel and algorithm: kernels/comm/fused_ar_attn_res_prefill.py."""

import flydsl.compiler as flyc
import torch

from aiter.ops.flydsl.ar_2stage import FlyAR2Stage
from aiter.ops.flydsl.kernels.comm.fused_ar_attn_res_prefill import (
    build,
    compile_hints,
)
from aiter.ops.flydsl.kernels.tensor_shim import current_stream_arg


class FusedARAttnRes(FlyAR2Stage):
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
        sched=0,
        salt=0,
    ):
        """bank: [M, nvb, H] view (any row / block stride). One grid-barrier counter slot per NWG, so geometries
        can be interleaved (inside CUDA graphs too) without ever resetting a counter.

        ps_round is on unless knobs sets it to 0: without it the read scores the unrounded fp32 prefix + S, and at
        TP8 M 1024 nvb 8 (256 x 2) 11.2% of out is not correctly rounded (max error 0.036) against 0.018% (0.0156).
        """
        M, H = inp.shape
        n = inp.numel()
        assert n <= self.max_numel and M % self.world == 0
        kn = {k: int(v) for k, v in {"ps_round": 1, **(knobs or {})}.items() if int(v)}
        if kn.get("cpq") or kn.get("cpin"):
            pass  # in-kernel copy-in
        elif kn.get("cpown"):
            # only the other owners' rows: the peers' reduce-scatter never reads this rank's own rows here
            own = n // self.world
            lo, hi = self.rank * own, (self.rank + 1) * own
            if lo:
                self.inbuf[:lo].copy_(inp.view(-1)[:lo])
            if hi < n:
                self.inbuf[hi:n].copy_(inp.view(-1)[hi:n])
        else:
            self.inbuf[:n].copy_(inp.view(-1))
        # own=2/4 draw from their own slot space (their counters live in OWN_SLOTS-sized regions)
        slots = self.__dict__.setdefault(
            "_gslot_own" if int(kn.get("own", 0)) in (2, 4) else "_gslot", {}
        )
        # own=2's counters count arrivals of rs_wgs / helper workgroups: a slot per (nwg, rs_wgs)
        own_ = int(kn.get("own", 0))
        # (own 3 / 4 keep an epoch in SCNT instead of an arrival count: a slot of their own too)
        # counters advance by a fixed amount per call of the slot only if every call of it adds the same: rs_wgs
        # (reduce-scatter arrivals), nwg - rs_wgs (helpers), and for gs the per-chunk copier arrivals (chunks depend on
        # M and gs) and gsd's grab counter (items + rs_wgs per call); a slot that mixes them would wait forever
        gs_ = int(kn.get("gs", 0))
        rsd_ = int(kn.get("rsd", 0))
        # nwaves too: it sets the threads per source rank, hence the gs chunk count and the gsd / rsd item counts
        # (a 224x4 config sharing the slot of 224x8 computed a negative item from the 8-wave grab counter and wrote
        # out of bounds: runs/1130_050320_exact_crash52_d18)
        skey = (
            (
                f"own{own_}",
                int(nwg),
                int(nwaves),
                int(kn.get("rs_wgs", 0)) or int(nwg),
                gs_,
                int(M) if ((gs_ or rsd_) and not kn.get("pm")) else 0,
                int(kn.get("gsd", 0)),
                rsd_,
                int(kn.get("ovl", 0)),
                int(kn.get("pm", 0)),
            )
            if own_ >= 2
            else int(nwg)
        )
        if skey not in slots:
            assert len(slots) < (
                256 if int(kn.get("own", 0)) in (2, 4) else 64
            ), "grid-barrier slots exhausted"
            slots[skey] = len(slots)
        gb = slots[skey]
        key = (
            "fused",
            M,
            H,
            bank.shape[1],
            int(nwg),
            int(nwaves),
            tuple(sorted(kn.items())),
            int(wpe),
            int(sched),
            int(salt),
            float(eps),
            float(out_eps),
        )
        ws = out
        if kn.get("bpre"):
            # bpre workspace: [M, H] fp32 bank mix + [M, 2] fp32 (max, sum); grown, never shrunk
            need = M * H + 2 * M
            if kn.get("ws_uc"):
                # uncached device memory (local only, never exported): stores bypass L2
                if getattr(self, "_ws_uc", None) is None or self._ws_uc.numel() < need:
                    self._ws_uc = self.heap_flag.create_tensor((need,), torch.float32)
                ws = self._ws_uc
            else:
                if getattr(self, "_ws", None) is None or self._ws.numel() < need:
                    self._ws = torch.empty(need, dtype=torch.float32, device=inp.device)
                ws = self._ws
        args = (
            self.in_tab,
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
            inp,
            ws,
            current_stream_arg(inp.device),
        )
        if (cf := self._launch.get(key)) is None:
            with compile_hints(wpe, sched):
                self._launch[key] = flyc.compile(
                    build(
                        M,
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
                        salt,
                    ),
                    *args,
                )
        else:
            cf(*args)
        return out, pout
