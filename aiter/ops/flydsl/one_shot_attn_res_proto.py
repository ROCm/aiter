# SPDX-License-Identifier: MIT
"""RESEARCH PROTOTYPE (branch attn_res_oneshot_epilogue_SILOTIGER-1277, not for merge): host side of the decode
AttnRes read as an epilogue of the one-shot all-reduce (kernels/comm/one_shot_allreduce_attn_res.py).

FlyQuickAllReduceAttnResDecode routes its fused calls here when AITER_AR_ATTN_RES_ONESHOT=1, so an end-to-end run
can compare the two kernels behind the same call. Geometry: split 7, block 128, one tile per workgroup.
"""

import torch

SPLIT, BLOCK, MAX_TOKENS = 7, 128, 64


class OneShotAttnResProto:
    def __init__(self, *, group, device, rank, world_size, hidden):
        self.group, self.device, self.rank, self.world = (
            group,
            device,
            int(rank),
            int(world_size),
        )
        self.hidden = int(hidden)
        self._eng = {}
        self._prm = {}

    def _engine(self, nvb):
        if (e := self._eng.get(nvb)) is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"OneShotAttnResProto: nvb={nvb} was not warmed up before graph capture"
                )
            from aiter.ops.flydsl.comm_collectives_host_shared import (
                _StEngine,
                resolve_inbox_flags,
            )
            from aiter.ops.flydsl.kernels.comm.one_shot_allreduce import (
                make_one_shot_allreduce_kernel,
            )

            flags, inbox = resolve_inbox_flags("auto", self.world)
            spec = make_one_shot_allreduce_kernel(
                world_size=self.world,
                atoms=1,
                grid=MAX_TOKENS * SPLIT,
                inbox_memory=inbox,
                fanout="peer",
                rank=self.rank,
                block=BLOCK,
                fusion="attn_res",
                hidden=self.hidden,
                split=SPLIT,
                nvb=nvb,
            )
            with torch.cuda.device(self.device):
                e = self._eng[nvb] = _StEngine(
                    spec=spec,
                    group=self.group,
                    rank=self.rank,
                    world_size=self.world,
                    inbox_flags=flags,
                )
        return e

    def _param_block(self, cw, ow, bank):
        """[cw, ow, unused, bank stride t, bank stride b]: stable per layer, so written outside capture and reused."""
        key = (cw.data_ptr(), ow.data_ptr(), bank.stride(0), bank.stride(1))
        if (p := self._prm.get(key)) is None:
            p = torch.tensor([key[0], key[1], 0, key[2], key[3]], dtype=torch.int64)
            if torch.cuda.is_current_stream_capturing():
                # a new layer seen first inside the capture: fill on the device (captured, so it replays too)
                d = torch.empty(5, dtype=torch.int64, device=self.device)
                for i, v in enumerate(p.tolist()):
                    d[i].fill_(v)
                p = d
            else:
                p = p.to(self.device)
            self._prm[key] = p
        return p

    def __call__(self, inp, residual, bank, nvb, cw, ow, eps):
        from flydsl.expr.typing import Float32, Int32, Int64, Stream

        from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

        m = inp.shape[0]
        if (m, nvb) not in self._prm:
            self._prm[(m, nvb)] = None
            import logging

            logging.getLogger("aiter").warning(
                f"[ONESHOT_EPI] one-shot AttnRes epilogue M={m} nvb={nvb} "
                f"capturing={torch.cuda.is_current_stream_capturing()}"
            )
        eng = self._engine(nvb)
        prm = self._param_block(cw, ow, bank)
        out2 = torch.empty((2, m, self.hidden), dtype=inp.dtype, device=inp.device)
        tiles = m * SPLIT
        _run_compiled(
            eng.launch,
            Int32(self.rank),
            Int64(m * self.hidden * 2),
            Int32(tiles),
            Int64(inp.data_ptr()),
            Int64(out2.data_ptr()),
            Int64(int(eng._gpu_peer_ptrs)),
            Int64(int(eng._colors)),
            Int32(tiles),
            Int64(residual.data_ptr()),
            Int64(bank.data_ptr()),
            Int64(prm.data_ptr()),
            Float32(float(eps)),
            Int64(int(eng._xchg)),
            Stream(torch.cuda.current_stream()),
        )
        return out2[0], out2[1]
