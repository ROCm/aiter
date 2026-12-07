# Prototype host facade for the AttnRes mesh epilogue (SILOTIGER-1277/1278,
# night 2026-10-24).
#
# It is a scratch-side subclass rather than a tree class on purpose: the
# epilogue reuses the fused mesh launcher's existing signature (bank in
# ``q_ptr``, ``cw`` in ``q_scale_ptr``, score eps in ``w_bias``), so no
# production facade would be honest about the argument names yet. Everything
# else -- ladder, IPC engines, grid, rung selection -- is inherited unchanged
# from FlyQuickAllReduceRMSNorm, which is the point: the measurement runs in
# the same configuration N9/N13/N15 measured RMSNorm in.
import torch

from aiter.ops.flydsl.kernels.comm.quick_allreduce_fusions import (
    quick_reduce_row_block_at,
)
from aiter.ops.flydsl.quick_allreduce import (
    FlyQuickAllReduceRMSNorm,
    _StEngine,
)


class FlyQuickAllReduceAttnRes(FlyQuickAllReduceRMSNorm):
    """``FlyQuickAllReduceRMSNorm`` with the AttnRes epilogue bolted on."""

    def __init__(
        self,
        *,
        nvb,
        bank_nb=None,
        write_bank=True,
        out_norm=True,
        reread=None,
        epi_kw=None,
        **kw,
    ):
        self._attn_res = {
            "nvb": int(nvb),
            "bank_nb": None if bank_nb is None else int(bank_nb),
            "write_bank": bool(write_bank),
            "out_norm": bool(out_norm),
            "reread": None if reread is None else bool(reread),
        }
        # Extra MeshAttnResEpilogue build knobs (tune driver, round 4), e.g.
        # pf_rs / pf_ag; absent = the epilogue's defaults.
        self._attn_res.update(epi_kw or {})
        self.nvb = int(nvb)
        self.bank_nb = self._attn_res["bank_nb"] or self.nvb + 1
        super().__init__(**kw)

    _SCHED = {  # noqa: RUF012
        1: "max-ilp",
        2: "max-memory-clause",
        3: "iterative-ilp",
        4: "iterative-minreg",
        5: "iterative-maxocc",
    }

    # ``lopt`` bit -> (cl::opt, value)
    _LOPT = {  # noqa: RUF012
        1: ("amdgpu-use-amdgpu-trackers", True),
        2: ("amdgpu-disable-unclustered-high-rp-reschedule", True),
        4: ("amdgpu-disable-clustered-low-occupancy-reschedule", True),
        8: ("misched-cluster", False),
        16: ("misched-regpressure", False),
        32: ("misched-postra", True),
        64: ("enable-misched", False),
    }

    @staticmethod
    def _compile_hints(spec):
        # The base class's waves-per-EU floor, plus the epilogue's LLVM
        # scheduler knobs (``sched`` / ``sbias`` / ``mclause``, round 4c) as
        # scoped cl::opts; none set = exactly the base class's hints.
        from flydsl.compiler.kernel_function import CompilationContext

        hints = {"waves_per_eu": -(-(spec["block"] // 64) // 4)}
        llvm = {}
        if int(spec.get("sched") or 0):
            llvm["amdgpu-sched-strategy"] = FlyQuickAllReduceAttnRes._SCHED[
                int(spec["sched"])
            ]
        if spec.get("sbias") is not None:
            llvm["amdgpu-schedule-metric-bias"] = int(spec["sbias"])
        if int(spec.get("mclause") or 0):
            llvm["amdgpu-max-memory-clause"] = int(spec["mclause"])
        for bit, (opt, val) in FlyQuickAllReduceAttnRes._LOPT.items():
            if int(spec.get("lopt") or 0) & bit:
                llvm[opt] = val
        if spec.get("relax"):
            llvm["amdgpu-schedule-relaxed-occupancy"] = True
        if llvm:
            hints["llvm_options"] = llvm
        return CompilationContext.compile_hints(hints)

    def _grid_x(self, num_tiles, super_tile, grid):
        # ``helpers`` = k: k + 1 blocks per tile when the whole pair grid fits the
        # compiled grid (every block resident); the kernel reads the doubled
        # launch as helper mode. Otherwise the plain launch.
        if int(self._attn_res.get("help_pair") or 0) and super_tile == 1 and grid >= 2:
            # ``help_pair``: a main and a helper per tile slot, mains loop
            return 2 * max(1, min(num_tiles, grid // 2))
        hb = int(self._attn_res.get("help_bal") or 0)
        if hb and super_tile == 1:
            # ``help_bal`` = 10*G + S: one helper per S mains when that fits
            n_help = -(-num_tiles // (hb % 10))
            if num_tiles + n_help <= grid:
                return num_tiles + n_help
        k = int(self._attn_res.get("helpers") or 0)
        if k and super_tile == 1 and (k + 1) * num_tiles <= grid:
            return (k + 1) * num_tiles
        return super()._grid_x(num_tiles, super_tile, grid)

    def _build_hidden(self, hidden: int, mxfp4: bool = False) -> None:
        hidden = int(hidden)
        if mxfp4:
            raise ValueError("no MXFP4 AttnRes build")
        # N48: a padded geometry is legal now. ``_geom_for`` falls to the padded
        # set when a pinned ``block`` leaves the width no native option, which
        # is how N47 reaches the padded build through shipped code.
        block, _apr, h_pad = self._geom_for(hidden)
        _rungs, by_cap = self._ladder(hidden)
        for (st, low_latency), rung_cap in by_cap.items():
            if low_latency:
                continue  # no low-latency AttnRes build
            key = (hidden, st, False, False)
            if key in self._by_cfg:
                continue
            spec = self._algo.build(
                world_size=self.world_size,
                rank=self.rank,
                super_tile=st,
                grid=self._grid_for(st, rung_cap, block, False),
                inbox_memory=self.inbox_memory,
                rs_codec=self.rs_codec,
                ag_codec=self.ag_codec,
                fusion="attn_res",
                hidden=hidden,
                block=block,
                h_pad=h_pad if h_pad != hidden else None,
                attn_res=self._attn_res,
            )
            if spec["lds_bytes"] > self._lds_capacity:
                raise ValueError(
                    f"AttnRes mesh at hidden={hidden} needs {spec['lds_bytes']} B "
                    f"of LDS over {self.arch}'s {self._lds_capacity} B"
                )
            with torch.cuda.device(self._device_index):
                self._by_cfg[key] = (
                    _StEngine(
                        spec=spec,
                        group=self.group,
                        rank=self.rank,
                        world_size=self.world_size,
                        inbox_flags=self._inbox_flags,
                    ),
                    spec,
                )

    def allreduce_attn_res(
        self,
        inp,
        prefix_in,
        bank,
        cw,
        ow,
        eps,
        score_eps,
        *,
        out=None,
        prefix_out=None,
        stream=None,
    ):
        """One fused call.

        ``inp`` (M, H) bf16 -- the local partial to all-reduce.
        ``prefix_in`` (M, H) bf16, ``bank`` (M, bank_nb, H) bf16,
        ``cw`` (H,) fp32, ``ow`` (H,) bf16.
        Returns ``(out, prefix_out)``.
        """
        hidden = int(inp.shape[-1])
        out = torch.empty_like(inp) if out is None else out
        prefix_out = torch.empty_like(inp) if prefix_out is None else prefix_out
        live_bytes = int(inp.numel()) * 2
        # An unpadded build reads the bank through one buffer descriptor of
        # live_bytes * bank_nb bytes; its 32-bit record count caps that window
        # below 4 GiB (a padded build rebases a descriptor per row instead).
        if live_bytes * self.bank_nb >= 1 << 32:
            raise ValueError(
                f"bank of {live_bytes * self.bank_nb} bytes exceeds the 4 GiB window "
                "of one buffer descriptor"
            )
        num_tiles = max(1, -(-live_bytes // self._tile_bytes(hidden)))
        eng, spec = self._by_cfg[self._pick_cfg(hidden, live_bytes, num_tiles, False)]
        ptrs = tuple(int(t.data_ptr()) for t in (inp, out, prefix_in, prefix_out, ow))
        args = self._launch_args(
            eng,
            spec,
            ptrs,
            eps,
            stream,
            live_bytes=live_bytes,
            num_tiles=num_tiles,
            # w_bias carries the score epsilon on this build.
            gemma_norm=False,
            mxfp4_ptrs=(int(bank.data_ptr()), int(cw.data_ptr())),
        )
        args = list(args)
        # w_bias slot: fourth from the end (w_bias, q_ptr, q_scale_ptr, stream).
        # Indexed from the end because main's kernel-arg peers (#7093) put
        # WORLD peer pointers where one table pointer was.
        args[-4] = type(args[-4])(float(score_eps))
        self._launch_eng(eng, spec, tuple(args))
        return out, prefix_out


def geom(hidden, world_size):
    return quick_reduce_row_block_at(hidden, world_size, None)


def ref_attn_res(
    ar,
    prefix_in,
    bank,
    cw,
    ow,
    eps,
    score_eps,
    nvb,
    out_norm=True,
    chunk=512,
    dtype=torch.float64,
):
    """fp64 reference, following ``one_shot_allreduce_attn_res``'s doc.

    fp64 and **no matmul**: an fp32 ``r @ cw`` was the first reference here and
    it put 0.025 % of the outputs 2 bf16 ulp away from the kernel, because a
    7168-term dot of mixed-sign terms cancels by ~70x and ROCm is free to run
    that matmul at reduced precision. Written as an explicit fp64 sum the gate
    closes. Chunked over tokens so the fp64 copies stay small.
    """
    prefix = (ar.to(torch.bfloat16).float() + prefix_in.float()).to(torch.bfloat16)
    cw64, ow64 = cw.to(dtype), ow.to(dtype)
    outs = []
    for lo in range(0, ar.shape[0], chunk):
        hi = min(lo + chunk, ar.shape[0])
        rows = [bank[lo:hi, j, :].to(dtype) for j in range(nvb)]
        rows.append(prefix[lo:hi].to(dtype))
        scores = torch.stack(
            [
                (r * cw64).sum(-1) / torch.sqrt((r * r).mean(-1) + score_eps)
                for r in rows
            ],
            -1,
        )
        w = torch.softmax(scores, -1)
        mix = sum(rows[j] * w[:, j : j + 1] for j in range(nvb + 1))
        if out_norm:
            o = mix * torch.rsqrt((mix * mix).mean(-1, keepdim=True) + eps) * ow64
        else:
            o = mix
        outs.append(o.to(torch.bfloat16))
        del rows, scores, w, mix, o
    return torch.cat(outs), prefix
