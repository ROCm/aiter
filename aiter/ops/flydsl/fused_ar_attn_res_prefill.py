# SPDX-License-Identifier: MIT
"""Host side of the fused prefill all-reduce + AttnRes read. Kernel and algorithm: kernels/comm/fused_ar_attn_res_prefill.py."""

import flydsl.compiler as flyc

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
        if not kn.get("cpq"):  # cpq copies the input in the kernel
            self.inbuf[:n].copy_(inp.view(-1))
        slots = self.__dict__.setdefault("_gslot", {})
        if int(nwg) not in slots:
            assert len(slots) < 64, "grid-barrier slots exhausted"
            slots[int(nwg)] = len(slots)
        gb = slots[int(nwg)]
        key = (
            "fused",
            M,
            H,
            bank.shape[1],
            int(nwg),
            int(nwaves),
            tuple(sorted(kn.items())),
            int(wpe),
            float(eps),
            float(out_eps),
        )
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
            out,  # unused workspace argument
            current_stream_arg(inp.device),
        )
        if (cf := self._launch.get(key)) is None:
            with compile_hints(wpe):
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
                    ),
                    *args,
                )
        else:
            cf(*args)
        return out, pout
