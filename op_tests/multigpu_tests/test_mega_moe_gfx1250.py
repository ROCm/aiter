# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoEGfx1250 behaviour on gfx1250: what a change to its dispatch/combine
wiring must keep.

    python3 test_mega_moe_gfx1250.py [--world N]

Spawns one rank per GPU (4 by default, 2 is the minimum). Anywhere else -- not
gfx1250, fewer than two GPUs, no mori -- it prints why and exits 0, since CI's
MULTIGPU job runs every file in this directory on its gfx950 runners.

Covered, on the fp4 and fp8 dispatch wires (a4w4 and a8w4) plus a bf16 wire:
  * every dispatch/combine pairing against the fp32 reference, and a captured
    graph's replay against the eager result, bit for bit; the fp8 wire runs
    with AITER_FORCE_A8W4=0, since the wire picks the GEMM's A operand;
  * pairings MegaMoE cannot run fail before the symmetric arena is allocated,
    and a failure after it frees what was built;
  * mori's combine reads fused_moe's rows in place (zero-copy staging);
  * close() releases the plans before the window and the window before its memory;
  * the members ATOM's Triton path reaches (_dispatch, _combine, _arena, _config);
  * the deprecated keyword constructor builds what from_recipe builds, and
    required_vmm_bytes covers exactly what the arena allocates;
  * a caller's a1_scale on a quantizing dispatch wire is refused;
  * on the compact dispatch, m_tile() is the tile the step actually used;
  * M3.1 decode routing inside its launch gives the bits of the two launches.
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
import traceback
import warnings

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# The weights, routings, fp32 reference and its tolerances are the bench's.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HIDDEN, INTER, TOPK, TOKENS = 7168, 1024, 8, 32
EXPERTS_PER_RANK = 8
# The quant key a dispatch wire runs as; bf16 has the GEMM quantize to fp4.
QUANT_KEY = {"bf16": "a4w4_mxfp4", "fp4": "a4w4_mxfp4", "fp8": "a8w4_mxfp4"}
# (label, dispatch, combine, dispatch_wire, the step's combine wire)
PAIRINGS = (
    ("mori+fused bf16", "mori", "fused_scatter", "bf16", "bf16"),
    ("mori+fused", "mori", "fused_scatter", "fp4", "bf16"),
    ("mori+fused fp4", "mori", "fused_scatter", "fp4", "fp4"),
    ("mori+fused fp8 combine", "mori", "fused_scatter", "fp4", "fp8"),
    ("mori+fused fp8", "mori", "fused_scatter", "fp8", "bf16"),
    ("mori+mori bf16", "mori", "mori", "bf16", "bf16"),
    ("mori+mori", "mori", "mori", "fp4", "bf16"),
    ("mori+mori fp4", "mori", "mori", "fp4", "fp4"),
    ("mori+mori fp8", "mori", "mori", "fp8", "bf16"),
    ("compact+fused", "compact", "fused_scatter", "fp4", "bf16"),
    ("compact+fused fp4", "compact", "fused_scatter", "fp4", "fp4"),
    ("compact+fused fp8", "compact", "fused_scatter", "fp8", "fp8"),
)
# The combine wires in the legacy combine_quant spelling.
LEGACY_QUANT = {"bf16": "none", "fp8": "mxfp8", "fp4": "mxfp4"}
# Rejected configurations and the message each must raise with: recipe fields,
# or the keyword constructor's flags.
REJECTED = (
    ("recipe", {"dispatch": "compact", "combine": "mori"}, "combine=mori does not"),
    (
        "recipe",
        {"dispatch": "compact", "dispatch_wire": "bf16"},
        "dispatch=compact carries an fp8 or fp4 dispatch_wire",
    ),
    (
        "recipe",
        {"combine": "mori", "combine_wires": ("bf16", "fp8")},
        "combine=mori offers the ('bf16', 'fp4') wires",
    ),
    ("legacy", {"dispatch_backend": "flydsl"}, "does not match"),
)


def _fields(dispatch, combine, wire, step_wire):
    """The recipe fields a pairing names."""
    wires = ("bf16",) if step_wire == "bf16" else ("bf16", step_wire)
    return {
        "dispatch": dispatch,
        "combine": combine,
        "dispatch_wire": wire,
        "combine_wires": wires,
    }


class _Checks:
    """Rank-local checks raised on every rank together, so a rank that fails
    one does not leave its peers inside a collective."""

    def __init__(self, label):
        self.label, self.failed = label, []

    def __call__(self, ok, what):
        if not ok:
            self.failed.append(what)

    def settle(self):
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, self.failed)
        self.failed = []
        bad = {rank: failed for rank, failed in enumerate(gathered) if failed}
        if bad:
            raise AssertionError(f"{self.label}: {bad}")


def _skip_reason() -> str | None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return "needs two or more GPUs"
    from aiter.jit.utils.chip_info import get_gfx

    if get_gfx() != "gfx1250":
        return f"MegaMoEGfx1250 is gfx1250-only, this is {get_gfx()}"
    try:
        import mori.cco  # noqa: F401
        from mori.ops.dispatch_combine_v2 import ep_plans  # noqa: F401
    except (ImportError, OSError) as error:
        return f"needs mori with cco and dispatch_combine_v2 ({error})"
    return None


class _LoggedClose:
    """Wraps a cco handle so close() is recorded in ``log`` before it runs."""

    def __init__(self, inner, name, log):
        self._inner, self._name, self._log = inner, name, log

    def __getattr__(self, attr):
        return getattr(self._inner, attr)

    def close(self):
        self._log.append(self._name)
        self._inner.close()


class _CountingCommunicator:
    """Forwards to the real communicator, counting alloc_mem and logging closes."""

    def __init__(self, inner):
        self._inner = inner
        self.allocs = 0
        self.alloc_bytes = []
        self.close_log = []

    def __getattr__(self, attr):
        return getattr(self._inner, attr)

    def alloc_mem(self, nbytes):
        self.allocs += 1
        self.alloc_bytes.append(nbytes)
        return _LoggedClose(self._inner.alloc_mem(nbytes), "memory", self.close_log)

    def register_window(self, ptr, nbytes):
        return _LoggedClose(
            self._inner.register_window(ptr, nbytes), "window", self.close_log
        )


class _Ctx:
    def __init__(self, rank, world, comm, device):
        import bench_mega_moe as B

        self.B = B
        self.rank, self.world, self.comm, self.device = rank, world, comm, device
        self.experts = EXPERTS_PER_RANK * world
        # The expert-GEMM fields are the same for every quant key.
        self.spec = B.resolve_spec(QUANT_KEY["fp4"])
        w1, w2, _, _ = B.make_shared_weights(
            self.experts, HIDDEN, INTER, torch.bfloat16, device
        )
        lo, hi = rank * EXPERTS_PER_RANK, (rank + 1) * EXPERTS_PER_RANK
        q1, s1, q2, s2 = B.raw_quant_weights(
            w1[lo:hi].contiguous(), w2[lo:hi].contiguous()
        )
        self.weights = {
            key: B.shuffle_group(q1, s1, q2, s2, B.resolve_spec(key), EXPERTS_PER_RANK)
            for key in set(QUANT_KEY.values())
        }
        self.ids, self.wts = B.make_routings(
            1, TOKENS, self.experts, TOPK, device, seed=11
        )[0]
        gen = torch.Generator().manual_seed(500 + rank)
        x = torch.randn(TOKENS, HIDDEN, generator=gen).to(torch.bfloat16)
        self.x = x.to(device)
        ref = B.RefModel(w1, w2, None, None, self.spec, device)
        self.ref = (self.x.float() + ref.layer(self.x.float(), self.ids, self.wts)).to(
            torch.bfloat16
        )

    def recipe(self, **fields):
        from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import (
            ExpertComputeConfig,
            MegaMoERecipe,
        )

        compute = ExpertComputeConfig(
            activation=self.spec["activation"],
            gate_mode=self.spec["gate_mode"],
            quant_type=self.spec["aiter_qtype"],
        )
        return MegaMoERecipe(
            **{**_fields("mori", "fused_scatter", "fp4", "bf16"), **fields},
            compute=compute,
        )

    def geometry(self):
        from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import MegaMoEGeometry

        return MegaMoEGeometry(
            rank=self.rank,
            world_size=self.world,
            model_dim=HIDDEN,
            inter_dim=INTER,
            experts=self.experts,
            topk=TOPK,
            max_tokens_per_rank=TOKENS,
        )

    def build(self, communicator=None, **fields):
        from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import MegaMoEGfx1250

        return MegaMoEGfx1250.from_recipe(
            self.recipe(**fields),
            self.geometry(),
            communicator=self.comm if communicator is None else communicator,
        )

    def build_legacy(self, communicator=None, **overrides):
        """The deprecated keyword constructor; its warning is the caller's to
        check."""
        from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import MegaMoEGfx1250

        kw = {
            "communicator": self.comm if communicator is None else communicator,
            "rank": self.rank,
            "world_size": self.world,
            "model_dim": HIDDEN,
            "inter_dim": INTER,
            "experts": self.experts,
            "topk": TOPK,
            "max_tokens_per_rank": TOKENS,
            "activation": self.spec["activation"],
            "gate_mode": self.spec["gate_mode"].value,
            "quant_type": self.spec["aiter_qtype"],
            "dispatch_wire": "fp4",
            "stage1_fused": False,
            "stage2_fused": True,
            "combine_quant": "none",
        }
        kw.update(overrides)
        return MegaMoEGfx1250(**kw)

    def layer(self, mega, combine_wire=None, **step):
        w1, w2, w1s, w2s = self.weights[QUANT_KEY[mega.recipe.dispatch_wire]]
        y = mega(
            self.B._rmsnorm(self.x),
            self.wts,
            self.ids,
            w1=w1,
            w2=w2,
            w1_scale=w1s,
            w2_scale=w2s,
            combine_wire=combine_wire,
            **step,
        )
        return self.x + y


def _check_pairings(ctx):
    """Each pairing against the reference, then a graph replay against eager."""
    for label, *pairing in PAIRINGS:
        wire, step_cq = pairing[2], pairing[-1]
        check = _Checks(label)
        mega = ctx.build(**_fields(*pairing))
        try:
            out = ctx.layer(mega, step_cq).clone()
            torch.cuda.synchronize()
            diff = ctx.B._calc_diff(out, ctx.ref)
            tol = ctx.B.default_logits_tol(QUANT_KEY[wire], LEGACY_QUANT[step_cq], 1)
            check(diff <= tol, f"diff {diff:.5f} > tol {tol:.5f}")
            check.settle()

            ctx.comm.barrier()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                ctx.layer(mega, step_cq)
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            ctx.comm.barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = ctx.layer(mega, step_cq)
            graph.replay()
            torch.cuda.synchronize()
            check(torch.equal(captured, out), "graph replay != eager")
            check.settle()
            del graph
        finally:
            torch.cuda.synchronize()
            ctx.comm.barrier()
            mega.close()
            ctx.comm.barrier()


def _check_rejected_before_alloc(ctx):
    check = _Checks("rejected before alloc")
    for entry, overrides, message in REJECTED:
        counting = _CountingCommunicator(ctx.comm)
        build = ctx.build if entry == "recipe" else ctx.build_legacy
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                build(communicator=counting, **overrides).close()
        except ValueError as error:
            check(message in str(error), f"{overrides}: {error}")
        else:
            check(False, f"{overrides} was accepted")
        check(counting.allocs == 0, f"{overrides}: allocated before failing")
        check.settle()


def _check_unwind(ctx):
    """A failure after the arena is allocated releases the arena and the plans."""
    from mori.ops.dispatch_combine_v2 import ep_plans

    counting = _CountingCommunicator(ctx.comm)
    original = ep_plans.EpCombinePlan.bind

    def bind(self, **kwargs):
        raise RuntimeError("injected bind failure")

    ep_plans.EpCombinePlan.bind = bind
    try:
        ctx.build(communicator=counting, combine="mori").close()
    except RuntimeError as error:
        assert "injected" in str(error), error
    else:
        raise AssertionError("the injected failure did not surface")
    finally:
        ep_plans.EpCombinePlan.bind = original
        ctx.comm.barrier()
    log = counting.close_log
    assert counting.allocs == 1, counting.allocs
    assert log == ["window", "memory"], log


def _check_zero_copy(ctx):
    """With mori's combine, fused_moe writes its rows straight into comb_inp."""
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import mega_moe as mm

    mega = ctx.build(combine="mori")
    seen = {}
    real = mm.fused_moe

    def spy(*args, **kwargs):
        seen["output"] = kwargs.get("output")
        out = real(*args, **kwargs)
        seen["returned"] = out
        return out

    mm.fused_moe = spy
    try:
        ctx.layer(mega)
        torch.cuda.synchronize()
        staging = mega._arena.local_ptr("comb_inp")
        assert seen["output"] is not None
        assert seen["output"].data_ptr() == staging
        assert seen["returned"].data_ptr() == staging
    finally:
        mm.fused_moe = real
        ctx.comm.barrier()
        mega.close()
        ctx.comm.barrier()


def _check_close_order(ctx):
    from mori.ops.dispatch_combine_v2 import ep_plans

    counting = _CountingCommunicator(ctx.comm)
    log = counting.close_log
    patched = {}
    for cls in (ep_plans.EpDispatchPlan, ep_plans.EpCombinePlan):
        original = cls.close

        def close(self, _original=original, _name=cls.__name__):
            if getattr(self, "_handle", None) is not None:
                log.append(_name)
            _original(self)

        patched[cls] = original
        cls.close = close
    try:
        mega = ctx.build(communicator=counting, combine="mori")
        ctx.layer(mega)
        torch.cuda.synchronize()
        ctx.comm.barrier()
        mega.close()
        mega.close()  # a second close is a no-op
        ctx.comm.barrier()
    finally:
        for cls, original in patched.items():
            cls.close = original
    assert log.count("window") == 1 and log.count("memory") == 1, log
    window = log.index("window")
    assert all(i < window for i, n in enumerate(log) if n.startswith("Ep")), log
    assert window < log.index("memory"), log


def _check_atom_surface(ctx):
    """ATOM's Triton experts drive dispatch and combine themselves."""
    mega = ctx.build()
    check = _Checks("ATOM surface")
    try:
        mega._atom_per_rank_size = 1  # ATOM stamps its own attributes on
        cfg = mega._config
        check(
            (cfg.rank, cfg.world_size, cfg.hidden_dim) == (ctx.rank, ctx.world, HIDDEN),
            "rank, world_size, hidden_dim",
        )
        check(
            (cfg.max_tokens_per_rank, cfg.topk) == (TOKENS, TOPK),
            "max_tokens_per_rank, topk",
        )
        check(cfg.stage1_fused is False and cfg.stage2_fused is True, "stage flags")
        check(cfg.dispatch_wire == "fp4" and cfg.is_quant_dispatch_wire, "wire")
        check(cfg.dispatch_backend == "mori", "dispatch_backend")
        check(
            cfg.combine_slot_stride_bytes == 1 << (HIDDEN * 2 - 1).bit_length(),
            "combine_slot_stride_bytes",
        )
        check(mega._arena.local_ptr("comb_inp") > 0, "_arena")
        check.settle()
        recv_x, recv_w, recv_ids, total, routing = mega._dispatch(
            ctx.B._rmsnorm(ctx.x), ctx.wts, ctx.ids
        )
        check(recv_x.shape == (ctx.world * TOKENS, HIDDEN // 2), "recv_x")
        check(
            recv_w.shape == recv_ids.shape == (ctx.world * TOKENS, TOPK),
            "recv_w, recv_ids",
        )
        check(total.shape == (1,) and routing.token_count == TOKENS, "routing")
        scales = mega._recv_dispatch_scales()
        check(scales is not None and scales.shape[0] == ctx.world * TOKENS, "scales")
        check.settle()
        out = mega._combine(routing)
        torch.cuda.synchronize()
        check(out.shape == (TOKENS, HIDDEN) and out.dtype == torch.bfloat16, "combine")
        check(mega.max_tokens_per_rank == TOKENS and mega.topk == TOPK, "facade")
        check.settle()
    finally:
        torch.cuda.synchronize()
        ctx.comm.barrier()
        mega.close()
        ctx.comm.barrier()


def _check_keyword_constructor(ctx):
    """The deprecated keyword constructor builds the recipe its flags name, and
    runs bit for bit as from_recipe does; combine_quant= steps as combine_wire=."""
    for label, dispatch, combine, wire, step_wire in PAIRINGS:
        cq = LEGACY_QUANT[step_wire]
        check = _Checks(label)
        outs = []
        for entry in ("legacy", "recipe"):
            if entry == "legacy":
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", DeprecationWarning)
                    mega = ctx.build_legacy(
                        stage1_fused=dispatch == "compact",
                        stage2_fused=combine == "fused_scatter",
                        dispatch_wire=wire,
                        combine_quant=cq,
                    )
                check(
                    any(issubclass(w.category, DeprecationWarning) for w in caught),
                    "no DeprecationWarning",
                )
                check(
                    mega.recipe
                    == ctx.recipe(**_fields(dispatch, combine, wire, step_wire)),
                    f"built {mega.recipe}",
                )
                step = {"combine_quant": None if cq == "none" else cq}
            else:
                mega = ctx.build(**_fields(dispatch, combine, wire, step_wire))
                step = {"combine_wire": step_wire}
            try:
                check.settle()
                outs.append(ctx.layer(mega, **step).clone())
                torch.cuda.synchronize()
            finally:
                ctx.comm.barrier()
                mega.close()
                ctx.comm.barrier()
        check(torch.equal(outs[0], outs[1]), "keyword != from_recipe")
        check.settle()


def _check_a1_scale_refused(ctx):
    """The fp4 wire makes its own scales; a caller's would be dropped."""
    mega = ctx.build()
    try:
        ctx.layer(mega, a1_scale=torch.ones(1, device=ctx.device))
    except ValueError as error:
        assert "a1_scale is produced by the quantizing dispatch wire" in str(error)
    else:
        raise AssertionError("a1_scale was accepted")
    finally:
        ctx.comm.barrier()
        mega.close()
        ctx.comm.barrier()


def _check_m_tile(ctx):
    """m_tile() against the tile the step actually used.

    Checked against the compact dispatch's own resolved step (``_step.align_m``,
    read off the instance right after forward()): the mori dispatch does not keep
    the GEMM's resolved tile anywhere on the instance (it is resolved deep inside
    fused_moe's grouped-GEMM CSV lookup, per call, not stored), so its pairings are
    skipped here -- covered instead on CPU by tests/test_mega_moe_gfx1250_recipe.py's
    test_mori_m_tile_matches_the_gemm_forward_runs, which runs the real
    _compute -> fused_moe -> grouped GEMM path.
    """
    for label, *pairing in PAIRINGS:
        if pairing[0] != "compact":
            continue
        step_cq = pairing[-1]
        check = _Checks(label)
        mega = ctx.build(**_fields(*pairing))
        try:
            ctx.layer(mega, step_cq)
            torch.cuda.synchronize()
            step_align_m = mega._ep._dispatch._step.align_m
            check(
                mega.m_tile() == step_align_m,
                f"m_tile()={mega.m_tile()} != step.align_m={step_align_m}",
            )
            check.settle()
        finally:
            ctx.comm.barrier()
            mega.close()
            ctx.comm.barrier()


def _check_vmm_bound(ctx):
    """required_vmm_bytes is the arena's allocation as cco rounds it."""
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import MegaMoEGfx1250

    granularity = 2 << 20
    for label, *pairing in PAIRINGS:
        check = _Checks(label)
        counting = _CountingCommunicator(ctx.comm)
        mega = ctx.build(communicator=counting, **_fields(*pairing))
        try:
            (allocated,) = counting.alloc_bytes
            need = MegaMoEGfx1250.required_vmm_bytes(mega.recipe, mega.geometry)
            rounded = -(-allocated // granularity) * granularity
            check(need == rounded, f"{need} != {rounded} ({allocated})")
            bound = MegaMoEGfx1250.required_vmm_bytes(
                world_size=ctx.world,
                hidden_dim=HIDDEN,
                max_tokens_per_rank=TOKENS,
                experts=ctx.experts,
                topk=TOPK,
                stage1_fused=pairing[0] == "compact",
            )
            check(bound >= need, f"keyword bound {bound} < {need}")
        finally:
            ctx.comm.barrier()
            mega.close()
            ctx.comm.barrier()
        check.settle()


def _check_m31_variants(ctx):
    """Check collective receive bounds without allocating full M3.1 weights."""
    from unittest.mock import patch

    from aiter import ActivationType
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import config as mk
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import shared as sh
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.recipe import (
        MegaMoEConfig,
        MegaMoEGeometry,
        MegaMoERecipe,
    )

    check = _Checks("M3.1 receive bounds")
    recipe = MegaMoERecipe.from_legacy(
        stage1_fused=True,
        stage2_fused=True,
        dispatch_wire="fp4",
        combine_quant="none",
        activation=ActivationType.Swiglu,
        swiglu_limit=7.0,
    )

    def config(world, limit, experts=128):
        geo = MegaMoEGeometry(ctx.rank % world, world, 6144, 3072, experts, 4, limit)
        return MegaMoEConfig(recipe, geo)

    with patch.dict(os.environ, AITER_MEGAKERNEL="1", AITER_MOE_LOC="0"):
        for world in (2, 4):
            for limit in (8191, 8192, 16384, 16385):
                cfg = config(world, limit)
                variants = mk.compact_variants(cfg)
                lo = mk.slots_recv_cap(cfg)
                for start, end, _, _ in variants:
                    check(start == lo < end, f"discontinuous EP{world} interval {lo}")
                    lo = end
                end = world * limit if limit <= 16384 else world * 8192 - 1
                check(lo == end, f"EP{world} limit {limit}: {lo} != {end}")
                if limit == 16384:
                    _, hi, tile, ctas = variants[-1]
                    check(tile.get("m31_prefill"), f"EP{world} missed large tile")
                    check(mk.stream_reason(cfg, tile, ctas) is None, "STREAM")
                    check(tile.get("m31_wide"), f"EP{world} missing XCC schedule")
                    check(tile["g2_early"] == 4, f"EP{world} early GEMM2")
                    check(
                        not variants[0][2].get("m31_wide"),
                        "small steps keep the original queue",
                    )
                    rows = mk.compact_caps(cfg, hi, tile["tile_m"])
                    check(rows >= 4 * hi, f"EP{world} all routes to one rank")
            other = config(world, 16384, experts=256)
            check(mk.compact_variants(other)[-1][1] < world * 8192, "other recipe")
            check(
                not any(t.get("m31_decode") for _, _, t in mk.slots_variants(other)),
                "wrong decode geometry",
            )
        variants = mk.slots_variants(config(8, 16384))
        check(len(variants) == 4, "EP8 decode interval count")
        for n, m in ((44, 16), (45, 32), (48, 32), (92, 32), (93, 64), (120, 64)):
            (t,) = [t for lo, hi, t in variants if lo < n * 8 <= hi]
            check(t["tile_m"] == m and t.get("m31_decode"), f"EP8 at {n}")
            check((t["tile_n2"], t["tile_k2"]) == (256, 256), "EP8 GEMM2")
            check(t["tile_k"] == (512 if m < 64 else 256), f"EP8 GEMM1 at {n}")
            check(t.get("arrival"), f"EP8 reduce on arrival at {n}")
        check(not variants[-1][2].get("m31_decode"), "EP8 above 120")
        variants = mk.slots_variants(config(16, 16384))
        for n, m in ((8, 16), (10, 16), (11, 32), (24, 32), (46, 32), (47, 64)):
            (t,) = [t for lo, hi, t in variants if lo < n * 16 <= hi]
            check(t["tile_m"] == m, f"EP16 at {n}")
            narrow = (t["tile_k"], t["tile_n2"]) == (512, 256)
            check(narrow == (m < 64), f"EP16 GEMM tiles at {n}")
            check(t.get("arrival"), f"EP16 reduce on arrival at {n}")
        # Each kernel's rows, one set per launch parity, follow the last's.
        for world in (8, 16):
            cfg = config(world, 16384)
            end = 0
            for (cap, first), (_, hi, t) in zip(
                mk.slots_arrival_layout(cfg), mk.slots_variants(cfg)
            ):
                check(cap >= hi and cap % t["tile_m"] == 0, f"EP{world} slots to {hi}")
                check(first == end, f"EP{world} first row to {hi}")
                end = first + 2 * (128 // world) * cap
            regions = mk.slots_regions(cfg)
            check(regions["slots_rowmap"] == end * 8, f"EP{world} slots region")
            check(
                regions["slots_comb"]
                == mk.slots_recv_cap(cfg) * 4 * cfg.combine_slot_stride_for(0),
                f"EP{world} combine region",
            )
        with patch(
            "aiter.ops.flydsl.kernels.mega_moe_gfx1250.s1f_ctl.iod_placement_reason",
            return_value="placed",
        ):
            check(
                mk.slots_arrival_layout(config(8, 16384)) is not None
                and "slots_comb" in mk.slots_regions(config(8, 16384)),
                "EP8 with placed weights reduces on arrival",
            )
            check(
                mk.slots_arrival_layout(config(16, 16384)) is None,
                "EP16 with placed weights keeps the gated reduce",
            )
        variants = mk.slots_variants(config(16, 16384, experts=256))
        check(
            all(t["tile_k"] == 256 for _, _, t in variants)
            and variants[0][1] == 13 * 256 // 4,
            "EP16 tiles need the M3.1 recipe",
        )
        # A receive bound of 8 * 120 can be concentrated on one rank.
        # The direct shared schedule must cover both projections, even
        # when the local tile changes at 64 or 256 tokens.
        for tokens in (1, 32, 33, 64, 65, 92, 93, 120, 128, 129, 256, 257, 480, 960):
            tile = sh.shared_tile(6144, 3072, tokens, 16, m31_decode=True)
            ctas, direct = sh.shared_set(
                6144, 3072, 8, tokens, 1, tile, m31_decode=True
            )
            items = -(-tokens // tile[0]) * (6144 // tile[1])
            if tokens <= 128:
                check(tile[0] >= tokens, "shared weights should be read once")
                want = 96 if tokens <= 64 else 48 if tokens <= 92 else 24
                check(ctas == want, "shared CTA count")
            if direct:
                check(ctas >= items, f"missing shared tiles at {tokens}")
                check(ctas % sh.NXCC == 0, "partial shared CTA group")
            else:
                check(items > sh.SH_CTAS, f"unnecessary claims at {tokens}")
        check(
            not sh.shared_set(6144, 3072, 8, 64, 2, tile, m31_decode=True)[1],
            "paired schedule needs exactly one shared expert",
        )
    with patch.dict(os.environ, AITER_MEGAKERNEL="1", AITER_MOE_LOC="1"):
        check(
            all(t["tile_k"] == 256 for _, _, t in mk.slots_variants(config(16, 16384))),
            "placed EP16 weights need their own W1 layout",
        )
        for world in (2, 4):
            cfg = config(world, 16384)
            variants = mk.compact_variants(cfg)
            check(mk.compact_reason(cfg) is None, f"EP{world} IOD reader")
            check(variants[-1][1] == 16384 * world, f"EP{world} IOD receive cap")
            for _, _, tile, _ in variants:
                check(mk._reads_placed(tile, cfg), f"EP{world} incompatible tile")
        cfg = config(8, 16384)
        variants = mk.slots_variants(cfg)
        check(len(variants) == 3, "placed EP8 intervals")
        prev = -1
        for (lo, hi, t), (stop, m) in zip(variants, ((44, 16), (108, 32), (128, 64))):
            check((lo, hi) == (prev, stop * 8), f"IOD EP8 interval at {stop}")
            prev = hi
            check(t.get("m31_decode") and t["tile_m"] == m, f"IOD EP8 at {stop}")
            check((t["tile_n2"], t["tile_k2"]) == (256, 256), "IOD W2 reader")
            check(mk._reads_placed(t, cfg), "IOD M3.1 tile incompatible")
        check(prev == mk.slots_recv_cap(cfg), "IOD EP8 slots cap")
        for tokens in (64, 65, 92, 93, 99, 108, 109, 120, 128):
            tile = sh.shared_tile(6144, 3072, tokens, 16, m31_decode=True, m31_iod=True)
            ctas, direct = sh.shared_set(
                6144, 3072, 8, tokens, 1, tile, m31_decode=True
            )
            check(direct and tile[0] >= tokens, f"IOD shared coverage at {tokens}")
            want = 96 if tokens <= 64 else 48 if tokens <= 108 else 24
            check(ctas == want, f"IOD CTAs at {tokens}")
            check(ctas * tile[1] == 6144, f"IOD shared columns at {tokens}")
        check(not mk.compact_variants(config(8, 128)), "decode-only compact allocation")
        for limit in (129, 256, 8191, 8192, 16384):
            cfg = config(8, limit)
            check(mk.compact_reason(cfg) is None, "IOD EP8 compact rejected")
            ((lo, hi, tile, ctas),) = mk.compact_variants(cfg)
            check((lo, hi) == (8 * 128, cfg.max_recv), "gap above IOD EP8 slots")
            check(mk.stream_reason(cfg, tile, ctas) is None, "IOD EP8 STREAM")
            check(mk._reads_placed(tile, cfg), "incompatible IOD EP8 compact tile")
            check(tile.get("m31_prefill"), "IOD EP8 scale capacity")
            check(not tile.get("m31_wide") and not tile["g2_early"], "EP2/4 tuning")
            rows = mk.compact_caps(cfg, hi, tile["tile_m"])
            check(rows >= hi * 4, "IOD EP8 all routes to one rank")
            check(rows * mk.wire_row(cfg) < 1 << 31, "IOD EP8 wire offsets")
        check(
            mk.compact_reason(config(8, 16385)) is not None,
            "unexpected extension past 16K",
        )
        for limit in (1, 44, 45, 92, 93, 99, 108, 109, 120, 121, 127, 128):
            cfg = config(8, limit)
            steps = mk.slots_variants(cfg)
            check(steps[-1][1] == limit * 8, f"IOD EP8 cap {limit}")
            check(steps[-1][2].get("m31_decode"), f"IOD decode at cap {limit}")
            if limit > 44:
                expected = 32 if limit <= 108 else 64
                check(steps[-1][2]["tile_m"] == expected, f"IOD tile at cap {limit}")
            check(
                all(mk._reads_placed(t, cfg) for _, _, t in steps),
                f"IOD EP8 reader at cap {limit}",
            )
    for mode in ("2", "3"):
        with patch.dict(os.environ, AITER_MEGAKERNEL="1", AITER_MOE_LOC=mode):
            cfg = config(8, 16384)
            check(not mk._m31_decode(cfg), f"unexpected decode mode {mode}")
            check(
                mk.slots_variants(cfg)
                == [(-1, mk.slots_recv_cap(cfg), mk.slots_tile(cfg))],
                f"unchanged IOD mode {mode}",
            )
    check.settle()


def _check_m31_workspace(ctx):
    """Exercise the slots allocations without a peer arena or model weights."""
    from unittest.mock import Mock, patch

    from aiter import ActivationType
    from aiter.ops.flydsl.grouped_moe_gfx1250 import get_wmma_m_rep
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import (
        CompactMegaSet,
        SlotsMegaSet,
    )
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.recipe import (
        MegaMoEConfig,
        MegaMoEGeometry,
        MegaMoERecipe,
    )

    check = _Checks("M3.1 slots workspace")
    recipe = MegaMoERecipe.from_legacy(
        stage1_fused=True,
        stage2_fused=True,
        dispatch_wire="fp4",
        combine_quant="none",
        activation=ActivationType.Swiglu,
        swiglu_limit=7.0,
    )
    geo = MegaMoEGeometry(ctx.rank % 8, 8, 6144, 3072, 128, 4, 128)
    cfg = MegaMoEConfig(recipe, geo)
    with patch.dict(os.environ, AITER_MEGAKERNEL="1", AITER_MOE_LOC="1"):
        slots = SlotsMegaSet(cfg, Mock(), ctx.device)
        other = SlotsMegaSet(cfg, Mock(), ctx.device)
        variants = slots.variants
        for name in ("a2", "a2_scale"):
            ptrs = {getattr(v, name).data_ptr() for v in variants}
            check(len(ptrs) == 1, f"duplicate {name}")
            check(getattr(other, name).data_ptr() not in ptrs, f"cross-instance {name}")
        check(len(variants) == 3, "IOD decode workspace variants")
        check(len({v.ctl.data_ptr() for v in variants}) == 3, "shared local controls")
        check(len({v.regions[2] for v in variants}) == 3, "shared peer controls")
        for v in variants:
            t = v.tile
            rep = get_wmma_m_rep(t["tile_m"], t["tile_n2"], 1, 4, "gemm2")
            check(v.a2.shape == (v.rows, 1536), "wrong FP4 capacity")
            check(v.a2_scale.shape == (v.rows // rep, 96 * rep), "wrong scale view")
        geo = MegaMoEGeometry(ctx.rank % 8, 8, 6144, 3072, 128, 4, 256)
        compact = CompactMegaSet(MegaMoEConfig(recipe, geo), Mock(), ctx.device)
        mk = compact.for_bound(None)
        check(compact.for_bound(8 * 128) is None, "unexpected compact decode")
        check(compact.for_bound(8 * 128 + 1) is mk, "compact lower bound")
        check(mk.a2 is mk.a2_scale is mk.route is None, "eager compact buffers")
        mk._ensure_stream_workspace()
        check(mk.a2.shape == (mk.rows, 1536), "compact FP4 capacity")
        check(mk.a2_scale.numel() == mk.rows * 96, "compact scale capacity")
        check(mk.route.numel() == mk._route_words, "compact route capacity")
        scratch = mk.a2, mk.a2_scale, mk.route
        mk._ensure_stream_workspace()
        check(
            all(a is b for a, b in zip(scratch, (mk.a2, mk.a2_scale, mk.route))),
            "changed compact buffers",
        )
    check.settle()


def _check_m31_router(ctx):
    """M3.1 decode that routes inside its launch against the same step behind
    flydsl_moe_router_topk: the output, the weights and the ids, bit for bit."""
    from unittest.mock import patch

    from aiter import ActivationType
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import (
        MegaMoEGeometry,
        MegaMoEGfx1250,
        MegaMoERecipe,
    )
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import config as mk
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import host
    from aiter.ops.flydsl.moe_front_gfx1250 import (
        flydsl_moe_router_topk,
        router_split_k,
    )

    if ctx.world not in (4, 8):
        return
    # EP8's 16 experts a rank, on four ranks too: the router's outputs past
    # the simulated experts never win.
    hidden, inter, per, topk = 6144, 3072, 16, 4
    experts = per * ctx.world
    check = _Checks("M3.1 in-kernel router")
    recipe = MegaMoERecipe.from_legacy(
        stage1_fused=True,
        stage2_fused=True,
        dispatch_wire="fp4",
        combine_quant="none",
        activation=ActivationType.Swiglu,
        swiglu_limit=7.0,
    )
    geo = MegaMoEGeometry(ctx.rank, ctx.world, hidden, inter, experts, topk, 128)
    gen = torch.Generator(device=ctx.device).manual_seed(900 + ctx.rank)

    def bf16(shape, scale, g=gen):
        x = torch.randn(shape, generator=g, device=ctx.device)
        return (x * scale).to(torch.bfloat16)

    q1, s1, q2, s2 = ctx.B.raw_quant_weights(
        bf16((per, 2 * inter, hidden), 0.05), bf16((per, hidden, inter), 0.05)
    )
    spec = ctx.B.resolve_spec("a4w4_mxfp4", "swiglu", 4.0, 25.0)
    w1, w2, w1s, w2s = ctx.B.shuffle_group(
        q1, s1, q2, s2, spec, per, allow_relayout=False
    )
    shared = torch.Generator(device=ctx.device).manual_seed(7)
    weight = bf16((128, hidden), hidden**-0.5, shared)
    bias = torch.randn(128, generator=shared, device=ctx.device) * 0.1
    bias[experts:] = float("-inf")
    decode = {
        (hidden, inter, ctx.world): mk.by_shape(mk.SLOTS_TILE_STEPS, hidden, inter, 8)
    }
    with (
        patch.dict(os.environ, AITER_MEGAKERNEL="1", AITER_MOE_LOC="0"),
        patch.dict(mk.SLOTS_TILE_STEPS, decode),
        patch.object(mk, "_m31_decode", lambda config: True),
        patch.object(host, "ROUTER_EXPERTS", experts),
    ):
        mega = MegaMoEGfx1250.from_recipe(recipe, geo, communicator=ctx.comm)
        try:
            # A partial tile after a full one, and a rank without tokens: the
            # sums a launch leaves behind must not reach the next one.
            for step, tokens in enumerate((16, 24, 40, 9, 80, 96, 33, 16)):
                bound = tokens * ctx.world
                kernel = mega._ep.megakernel_for(bound)
                # Past 80 tokens per rank the caller's router runs first.
                check(
                    kernel.serves_router(tokens, bound) == (tokens <= 80),
                    f"{tokens} tokens: wrong router",
                )
                n = tokens
                if step == ctx.rank + 1:
                    n = step % 2  # an idle rank: no rows, or one
                # The last rows are padding in every other step.
                count = None
                if step % 2:
                    count = torch.tensor(
                        [n - 3 if n > 3 else n], dtype=torch.int32, device=ctx.device
                    )
                for turn in range(3):
                    x = bf16((n, hidden), 1.0)
                    if n and turn == 2:
                        x[n - 1, 5] = float("nan")
                    want_w = torch.zeros((n, topk), device=ctx.device)
                    want_i = torch.zeros(
                        (n, topk), dtype=torch.int32, device=ctx.device
                    )
                    if n:
                        flydsl_moe_router_topk(
                            x,
                            weight,
                            bias,
                            topk,
                            router_split_k(max(n, 8), 128, hidden, x.dtype, x.dtype),
                            num_valid_rows=count,
                            topk_weights=want_w,
                            topk_ids=want_i,
                        )
                    kw = {
                        "w1": w1,
                        "w2": w2,
                        "w1_scale": w1s,
                        "w2_scale": w2s,
                        "recv_token_bound": bound,
                        "routed_scale": 2.0,
                    }
                    want = mega(x, want_w, want_i, **kw).clone()
                    got_w, got_i = torch.empty_like(want_w), torch.empty_like(want_i)
                    got = mega(
                        x, got_w, got_i, router=(weight, bias, True, count), **kw
                    )
                    for name, a, b in (
                        ("ids", got_i, want_i),
                        ("weights", got_w.view(torch.int32), want_w.view(torch.int32)),
                        ("output", got.view(torch.int16), want.view(torch.int16)),
                    ):
                        check(torch.equal(a, b), f"{name} at {tokens}, turn {turn}")
            check.settle()
        finally:
            torch.cuda.synchronize()
            ctx.comm.barrier()
            mega.close()
            ctx.comm.barrier()


def _check_m31_next_norm(ctx):
    """M3.1 decode with the next layer's RMSNorm in its reduce against the same
    step before rmsnorm2d_fwd_with_add (and the MXFP8 quantization): the rows and
    the residual, bit for bit."""
    from unittest.mock import patch

    from aiter import ActivationType
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import (
        MegaMoEGeometry,
        MegaMoEGfx1250,
        MegaMoERecipe,
    )
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import config as mk
    from aiter.ops.quant import dynamic_per_group_scaled_quant
    from aiter.ops.rmsnorm import rmsnorm2d_fwd_with_add

    if ctx.world not in (4, 8):
        return
    hidden, inter, per, topk = 6144, 3072, 16, 4
    experts = per * ctx.world
    check = _Checks("M3.1 in-kernel norm")
    recipe = MegaMoERecipe.from_legacy(
        stage1_fused=True,
        stage2_fused=True,
        dispatch_wire="fp4",
        combine_quant="none",
        activation=ActivationType.Swiglu,
        swiglu_limit=7.0,
    )
    geo = MegaMoEGeometry(ctx.rank, ctx.world, hidden, inter, experts, topk, 128)
    gen = torch.Generator(device=ctx.device).manual_seed(900 + ctx.rank)

    def bf16(shape, scale, g=gen):
        x = torch.randn(shape, generator=g, device=ctx.device)
        return (x * scale).to(torch.bfloat16)

    q1, s1, q2, s2 = ctx.B.raw_quant_weights(
        bf16((per, 2 * inter, hidden), 0.05), bf16((per, hidden, inter), 0.05)
    )
    spec = ctx.B.resolve_spec("a4w4_mxfp4", "swiglu", 4.0, 25.0)
    w1, w2, w1s, w2s = ctx.B.shuffle_group(
        q1, s1, q2, s2, spec, per, allow_relayout=False
    )
    norm_w = bf16((hidden,), 0.3)
    decode = {
        (hidden, inter, ctx.world): mk.by_shape(mk.SLOTS_TILE_STEPS, hidden, inter, 8)
    }
    with (
        patch.dict(os.environ, AITER_MEGAKERNEL="1", AITER_MOE_LOC="0"),
        patch.dict(mk.SLOTS_TILE_STEPS, decode),
        patch.object(mk, "_m31_decode", lambda config: True),
    ):
        mega = MegaMoEGfx1250.from_recipe(recipe, geo, communicator=ctx.comm)
        try:
            # A partial tile after a full one, and a rank without tokens: the
            # sums a launch leaves behind must not reach the next one.
            for step, tokens in enumerate((16, 24, 40, 9, 80, 96, 33, 16)):
                bound = tokens * ctx.world
                kernel = mega._ep.megakernel_for(bound)
                check(kernel.serves_norm(False, tokens), f"{tokens} tokens: not served")
                n = 0 if step == ctx.rank + 1 else tokens
                for turn in range(3):
                    x, res = bf16((n, hidden), 1.0), bf16((n, hidden), 2.0)
                    if n:
                        res[n // 2] = float("inf")  # a row that norms to zero and NaN
                    res0 = res.clone()
                    ids = torch.rand((n, experts), generator=gen, device=ctx.device)
                    ids = ids.argsort(-1)[:, :topk].int()
                    weights = torch.rand((n, topk), generator=gen, device=ctx.device)
                    kw = {
                        "w1": w1,
                        "w2": w2,
                        "w1_scale": w1s,
                        "w2_scale": w2s,
                        "recv_token_bound": bound,
                        "routed_scale": 2.0,
                    }
                    out = mega(x, weights, ids, **kw).clone()
                    gemma = turn != 2
                    want, want_r = torch.empty_like(out), torch.empty_like(res)
                    if n:
                        rmsnorm2d_fwd_with_add(
                            want, out, res, want_r, norm_w, 1e-6, gemma_norm=gemma
                        )
                    got = mega(
                        x,
                        weights,
                        ids,
                        next_norm=(norm_w, 1e-6, gemma),
                        residual=res,
                        **kw,
                    )
                    res_out = torch.empty_like(res0)
                    values, scales = mega(
                        x,
                        weights,
                        ids,
                        next_norm=(norm_w, 1e-6, gemma, True),
                        residual=(res0, res_out),
                        **kw,
                    )
                    want_v, want_s = torch.empty_like(values), torch.empty_like(scales)
                    if n:
                        dynamic_per_group_scaled_quant(
                            want_v, want, want_s, 32, shuffle_scale=False
                        )
                    for name, a, b in (
                        ("rows", got, want),
                        ("residual", res, want_r),
                        ("MXFP8 values", values, want_v),
                        ("MXFP8 scales", scales, want_s),
                        ("MXFP8 residual", res_out, want_r),
                    ):
                        check(
                            torch.equal(a.view(torch.uint8), b.view(torch.uint8)),
                            f"{name} at {tokens}, turn {turn}",
                        )
            check.settle()
        finally:
            torch.cuda.synchronize()
            ctx.comm.barrier()
            mega.close()
            ctx.comm.barrier()


CHECKS = (
    _check_pairings,
    _check_rejected_before_alloc,
    _check_unwind,
    _check_zero_copy,
    _check_close_order,
    _check_atom_surface,
    _check_keyword_constructor,
    _check_a1_scale_refused,
    _check_m_tile,
    _check_vmm_bound,
    _check_m31_variants,
    _check_m31_workspace,
    _check_m31_router,
    _check_m31_next_norm,
)


def _worker(local_rank, world, port, failures):
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(local_rank),
        WORLD_SIZE=str(world),
        LOCAL_RANK=str(local_rank),
        AITER_FORCE_A8W4="0",
        MORI_EP_TOKOFF_EXT="0",
    )
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("gloo", rank=local_rank, world_size=world)
    from mori.cco import Communicator

    uid = [Communicator.get_unique_id() if local_rank == 0 else None]
    dist.broadcast_object_list(uid, src=0)
    comm = Communicator.init(world, local_rank, uid[0], per_rank_vmm=8 * 1024**3)
    comm.barrier()
    ctx = _Ctx(local_rank, world, comm, device)
    failed = []
    for check in CHECKS:
        try:
            check(ctx)
            status = "ok"
        except Exception:  # noqa: BLE001
            failed.append(check.__name__)
            status = "FAILED\n" + traceback.format_exc()
        if local_rank == 0:
            print(f"[{check.__name__}] {status}", flush=True)
        dist.barrier()
    comm.destroy()
    dist.destroy_process_group()
    failures[local_rank] = len(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--world", type=int, default=4)
    args = parser.parse_args()
    reason = _skip_reason()
    if reason is not None:
        print(f"SKIP test_mega_moe_gfx1250: {reason}")
        return 0
    world = min(args.world, torch.cuda.device_count())
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    failures = mp.get_context("spawn").Manager().dict()
    mp.spawn(_worker, args=(world, port, failures), nprocs=world, join=True)
    bad = sum(failures.values())
    print("test_mega_moe_gfx1250:", "FAILED" if bad else "passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
