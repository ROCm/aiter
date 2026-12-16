# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Segment `mega_moe_v2`: `MegaMoEV2` (gfx950, EP), the whole layer from dispatch to
combine in one segment.

The kernels stay in `aiter.ops.flydsl.kernels.mega_moe`: one `MegaMoEV2` instance (its
MORI symmetric-heap buffers, bundle plan and routes) per structure, owned by the
segment, which adopts it or creates it at `prepare`. A call takes one of the instance's
routes (`MegaMoEBundlePlan.route_for` of the call's `max_tokens`, the rows on its
largest rank): the staged route (fixed-slot or compact dispatch, then stage 1 and
stage 2), a small-input runtime, or the large-input runtime (on a `fused_only` plan,
EP8 Kimi-K3, never the staged route: a call above the large-input capacity runs as
several of its launches, `MegaMoEV2._large_m_forward`). Structure: `dispatch`
(the staged route's), `capacity` (`max_tok_per_rank`, which sizes the heap),
`p2p_quant` (the staged GEMM2's payload to the peers; fp8 is lossy), `small_m` (the
small-input capacities built) and `large_m` (whether the large-input route is built);
the template adds `route`, the bucket's route. The staged route's bundle entry (its
stage 1 and stage 2 tiles) is picked per call from this rank's own tokens
(`rank_local_params`): the wire does not depend on it.

The methods are `MegaMoEV2.forward` and `forward_prequant` step for step, called in
their order by path `mega_moe_v2` (`migration.mega_moe_v2.forward`).
"""

from contextlib import contextmanager
from dataclasses import dataclass
from unittest import mock

import torch

from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime

from ..dispatch.buf import CALL_INPUT, Buf
from ..dispatch.ops import Op
from ..problem import FrozenMap, ScaleSpec
from .base import RUNTIME_CLAMPS, Cap, MemoryNeed, Params, Segment
from .mxfp4 import mxfp4


def _mega():
    from aiter.ops.flydsl.kernels.mega_moe import mega_moe_v2

    return mega_moe_v2


def _config():
    from aiter.ops.flydsl.kernels.mega_moe import mega_moe_config

    return mega_moe_config


def _num_cu(device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


@dataclass(frozen=True)
class MegaV2Spec:
    """A `MegaMoEV2` instance: its constructor arguments besides the rank and the
    weights (`world_size` is checked against the engine's group)."""

    world_size: int
    model_dim: int
    inter_dim: int
    experts: int
    topk: int
    quant: str
    max_tok_per_rank: int
    mega_scheme: str = "fixedslot"
    stage2_p2p_quant: str = "auto"
    swiglu_limit: float = 0.0
    fanout_masks: tuple = ()
    act: str = "silu"
    situ_beta: float = 1.0
    situ_linear_beta: float = 1.0
    small_m_mtprs: tuple | None = None
    routed: bool = False
    # The constructor's large-input capacity (`large_m_mtpr_request`).
    large_m_mtpr: int | None = None

    def bundle_plan(self, arch: str, num_cu: int):
        """The instance's bundle plan, as its constructor builds it on `arch` with
        `num_cu` CUs (without a fit to the free memory)."""
        cfg = _config()
        epr = self.experts // self.world_size
        small = cfg.instance_small_m_mtprs(
            self.small_m_mtprs,
            self.routed,
            self.world_size,
            epr,
            self.model_dim,
            self.inter_dim,
        )
        fused = cfg.fused_layout_supported(
            arch=arch,
            world_size=self.world_size,
            model_dim=self.model_dim,
            inter_dim=self.inter_dim,
            experts=self.experts,
            topk=self.topk,
            quant=self.quant,
            swiglu_limit=float(self.swiglu_limit),
            act=self.act,
            fanout_masks=tuple(int(m) for m in self.fanout_masks),
        )
        plan = cfg.build_mega_moe_bundle_plan(
            self.max_tok_per_rank,
            a_dtype="fp4" if self.quant == "a4w4" else "fp8",
            p2p_quant=self.stage2_p2p_quant,
            experts_per_rank=epr,
            model_dim=self.model_dim,
            inter_dim=self.inter_dim,
            world_size=self.world_size,
            small_m_mtprs=(
                tuple(small)
                if fused
                and cfg.small_m_cu_supported(num_cu)
                and (self.world_size, epr, self.model_dim, self.inter_dim)
                not in cfg.LARGE_M_ONLY_LAYOUTS
                else ()
            ),
            large_m=fused
            and self.routed
            and cfg.large_m_layout_mtpr(
                self.max_tok_per_rank,
                world_size=self.world_size,
                experts_per_rank=epr,
                model_dim=self.model_dim,
                inter_dim=self.inter_dim,
                quant=self.quant,
            ),
        )
        layout = (
            self.world_size,
            self.model_dim,
            self.inter_dim,
            self.experts,
            self.topk,
        )
        capacity = cfg.large_m_mtpr_request(
            self.max_tok_per_rank, self.large_m_mtpr, layout
        )
        if capacity is None:
            return plan
        return cfg.with_large_m_capacity(plan, capacity)


def _build(spec: MegaV2Spec, rank: int, w1, w1_scale, w2, w2_scale, device=None):
    """`MegaMoEV2(...)` of `spec` on `rank` with one layer's weights, on CUDA device
    `device` (None: the constructor's default, `rank`)."""
    return _mega().MegaMoEV2(
        rank=rank,
        world_size=spec.world_size,
        model_dim=spec.model_dim,
        inter_dim=spec.inter_dim,
        experts=spec.experts,
        topk=spec.topk,
        quant=spec.quant,
        w1=w1,
        w1_scale=w1_scale,
        w2=w2,
        w2_scale=w2_scale,
        max_tok_per_rank=spec.max_tok_per_rank,
        mega_scheme=spec.mega_scheme,
        stage2_p2p_quant=spec.stage2_p2p_quant,
        swiglu_limit=spec.swiglu_limit,
        fanout_masks=spec.fanout_masks,
        act=spec.act,
        situ_beta=spec.situ_beta,
        situ_linear_beta=spec.situ_linear_beta,
        small_m_mtprs=spec.small_m_mtprs,
        routed=spec.routed,
        device=device,
        large_m_mtpr=spec.large_m_mtpr,
    )


def _mori_pe() -> tuple:
    """MORI's `(PE, number of PEs)` in this process."""
    import mori.shmem as ms

    return ms.shmem_mype(), ms.shmem_npes()


def _weights_off_device(weights, device: int) -> list:
    """`(name, device)` of the construction weights not on `cuda:device`."""
    on = torch.device("cuda", device)
    return [
        (name, t.device)
        for name, t in zip(
            ("w1", "w1_scale", "w2", "w2_scale"),
            (weights.w1, weights.w1_scale, weights.w2, weights.w2_scale),
        )
        if t.device != on
    ]


def _device_index(ctx) -> int:
    """The CUDA device the engine runs on: `ctx.device`, else the current one. The
    group's rank need not be it (e.g. a group over GPUs 4 to 7)."""
    device = ctx.device
    if device is None or device.index is None:
        return torch.cuda.current_device()
    return device.index


@contextmanager
def _counting_shmem(device, created: list):
    """MORI shmem for a dry run: every symmetric tensor a FakeTensor on `device`,
    appended to `created`; peer addresses are the local ones, barriers do nothing."""
    import mori.shmem as ms

    from aiter.ops.flydsl.kernels import flydsl_dispatch_combine_intranode_op as op

    def create_tensor(shape, dtype):
        tensor = torch.empty(shape, dtype=dtype, device=device)
        created.append(tensor)
        return tensor

    with (
        mock.patch.object(ms, "shmem_barrier_all", lambda: None),
        mock.patch.object(ms, "shmem_ptr_p2p", lambda ptr, _rank, _pe: ptr),
        mock.patch.object(op, "mori_shmem_create_tensor", create_tensor),
    ):
        yield


def _held_storages(root) -> dict:
    """`{storage id: bytes}` of the FakeTensors `root` holds: through attributes of
    aiter objects and namespaces, and the containers among them."""
    from torch._subclasses.fake_tensor import FakeTensor

    seen, storages, stack = set(), {}, [root]
    while stack:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, FakeTensor):
            storage = obj.untyped_storage()
            storages[storage._cdata] = storage.nbytes()
        elif isinstance(obj, dict):
            stack.extend(obj.values())
        elif isinstance(obj, (list, tuple, set, frozenset)):
            stack.extend(obj)
        elif hasattr(obj, "__dict__") and type(obj).__module__.startswith(
            ("aiter.", "types")
        ):
            stack.extend(vars(obj).values())
    return storages


def instance_need(spec: MegaV2Spec, weights, device) -> MemoryNeed:
    """The bytes `MegaMoEV2(...)` of `spec` allocates and holds on `device`: its
    constructor run under `aiter.aot.flydsl.dry_run` (FakeTensors; nothing is allocated,
    launched or exchanged), as on `device`'s arch, CU count and model, as rank 0 (the
    sizes do not depend on the rank), with weights of `weights`' shapes, dtypes and
    strides. `symmetric`: every MORI symmetric tensor it
    creates (their bytes, without the heap's alignment); `device`: the device storages
    the instance holds afterwards besides the weights (with the copies of weights that
    are not contiguous, which the first `bind_weights` frees). The dry run patches
    `torch.cuda` for its duration: no other thread may use the GPU meanwhile."""
    from aiter.aot.flydsl.dry_run import dry_run

    properties = torch.cuda.get_device_properties(device)
    arch, num_cu = get_gfx_runtime(), properties.multi_processor_count
    fake_device = torch.device("cuda", 0)
    created = []
    with dry_run(arch, num_cu, name=properties.name), _counting_shmem(
        fake_device, created
    ):
        fake_weights = [
            torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device=fake_device)
            for t in (weights.w1, weights.w1_scale, weights.w2, weights.w2_scale)
        ]
        held = _held_storages(_build(spec, 0, *fake_weights))
        symmetric = {
            t.untyped_storage()._cdata: t.untyped_storage().nbytes() for t in created
        }
        skip = set(symmetric) | {t.untyped_storage()._cdata for t in fake_weights}
        held_bytes = sum(n for key, n in held.items() if key not in skip)
    return MemoryNeed(device=held_bytes, symmetric=sum(symmetric.values()))


def structure(plan) -> Params:
    p2p = sorted({entry.config.p2p_quant for entry in plan.entries})
    return Params(
        dispatch="fixed_slot" if plan.fixed_slot_dispatch else "compact",
        capacity=plan.mtpr,
        p2p_quant=",".join(p2p),
        small_m=",".join(str(m) for m in plan.small_m_mtprs),
        large_m=bool(plan.large_m),
    )


class MegaMoEV2Segment(Segment):
    """A `MegaMoEV2` instance, which this segment owns: `adopt(mega)` wraps one (nothing
    to prepare), `for_spec(spec, weights)` creates one at `prepare(ctx)` on the engine's
    group, which must be MORI's world (`check_context`), with one layer's weights (the
    constructor needs them; each forward binds its own); `expected` (the structure the plans were resolved for) is checked against the
    instance built. Legacy has no health, reset or close, so neither has the segment;
    `release()` drops the instance. `workspace_bytes()`: what the constructor will
    allocate (`instance_need`, on the current device); nothing for an adopted one (the
    hook's)."""

    name = "mega_moe_v2"
    covers = (Op.COMM_IN, Op.COMM_OUT)
    capabilities = (
        Cap(
            arch=frozenset({"gfx950"}),
            w1=frozenset({mxfp4()}),
            w2=frozenset({mxfp4()}),
            out_dtype=frozenset({dtypes.bf16}),
            features=frozenset({"invalid_slots"}),
            shared=True,
            parallel=True,
            clamps=RUNTIME_CLAMPS,
        ),
    )
    structure_params = frozenset(
        {"dispatch", "capacity", "p2p_quant", "small_m", "large_m"}
    )
    rank_local_params = True
    stateful = True
    output_lifetime = "until_next_forward"
    lossy_values = FrozenMap({"p2p_quant": frozenset({"fp8_blockwise_1x32"})})
    default_lossy = FrozenMap({"p2p_quant": frozenset({"fp8_blockwise_1x32"})})

    def __init__(self, mega=None, spec: MegaV2Spec | None = None, weights=None):
        self.mega = mega
        self.spec = spec
        self.weights = weights
        self.expected = None
        self.rank = None if mega is None else mega.rank
        self.device = None
        self._preloaded = False
        self._need = None

    @classmethod
    def adopt(cls, mega) -> "MegaMoEV2Segment":
        return cls(mega=mega)

    @classmethod
    def for_spec(cls, spec: MegaV2Spec, weights) -> "MegaMoEV2Segment":
        return cls(spec=spec, weights=weights)

    def reads(self, p):
        return (CALL_INPUT,)

    def produces(self, p, params):
        return Buf("out", ScaleSpec(dtypes.bf16))

    def build(self, p, params):
        return self

    def workspace_bytes(self) -> MemoryNeed:
        if self.spec is None:
            return MemoryNeed()
        if self._need is None:
            device = torch.device("cuda", torch.cuda.current_device())
            self._need = instance_need(self.spec, self.weights, device)
        return self._need

    def check_context(self, ctx) -> None:
        spec = self.spec
        if spec is None:
            return
        if ctx.world_size != spec.world_size:
            raise ValueError(
                f"the instance is for {spec.world_size} ranks; the group has "
                f"{ctx.world_size}"
            )
        device = _device_index(ctx)
        if self.mega is not None:
            # Built for an earlier engine of the same template.
            if (ctx.rank, device) != (self.rank, self.device):
                raise ValueError(
                    f"the instance is rank {self.rank}'s on cuda:{self.device}; this "
                    f"rank is {ctx.rank} in the group, on cuda:{device}"
                )
            return
        # The constructor's barriers and peer addresses are MORI-wide.
        pe, npes = _mori_pe()
        if (ctx.rank, ctx.world_size) != (pe, npes):
            raise ValueError(
                f"the engine is rank {ctx.rank} of a {ctx.world_size}-rank group, "
                f"MORI PE {pe} of {npes}: the instance's barriers and peers are "
                "MORI's, so the engine's group must be MORI's world"
            )
        # Launches read the weights the instance is built with through their pointers.
        off = _weights_off_device(self.weights, device)
        if off:
            raise ValueError(
                ", ".join(f"weights.{name} is on {where}" for name, where in off)
                + f"; the instance runs on cuda:{device}"
            )

    def prepare(self, ctx) -> None:
        spec = self.spec
        if spec is None or self.mega is not None:
            return
        device = _device_index(ctx)
        w = self.weights
        mega = _build(spec, ctx.rank, w.w1, w.w1_scale, w.w2, w.w2_scale, device)
        built = structure(mega._bundle_plan)
        if self.expected is not None and built != self.expected:
            raise RuntimeError(
                f"{self.name}: the instance built {built}, the plans were resolved "
                f"for {self.expected}"
            )
        self.rank, self.device = ctx.rank, device
        self._preloaded = False
        self.mega = mega

    def release(self) -> None:
        if self.spec is not None:
            self.mega = None
            self._preloaded = False

    def abort(self) -> None:
        # No collective here: drop a built instance, so that a prepare after a peer's
        # failure builds it again on every rank (the constructor's MORI collectives).
        self.release()

    def preload(self) -> bool:
        """Load the instance's kernels (`preload_aot_bundles`: stage 1 and stage 2, and
        the small- and large-input runtimes', no GPU dispatch) once; False if already
        loaded."""
        if self._preloaded:
            return False
        self.mega.preload_aot_bundles()
        self._preloaded = True
        return True

    def bind(self, weights) -> None:
        """Bind a layer's weights on every route (`bind_weights`, which refuses a layout
        the instance was not built for)."""
        self.mega.bind_weights(
            weights.w1, weights.w1_scale, weights.w2, weights.w2_scale
        )

    # `MegaMoEV2.forward` and `forward_prequant`, in their order.

    def call_max_tokens(self, max_tokens):
        """The call's `max_tokens` (`_call_max_tokens`: None stays None, the staged
        route, except on a `fused_only` plan, where it is the instance capacity)."""
        return self.mega._call_max_tokens(max_tokens)

    def route(self, run_tokens: int, max_tokens, small_m: bool = True) -> tuple:
        """`(route, capacity)` of the call (`_route`; None: the staged route)."""
        return self.mega._route(run_tokens, max_tokens, small_m=small_m)

    def large_m_forward(self, x, wts, topk_ids, **kwargs):
        """The large-input route's launches of the call (`_large_m_forward`: one, or
        above its capacity several)."""
        return self.mega._large_m_forward(x, wts, topk_ids, **kwargs)

    def check_prequant(self, run_tokens: int) -> None:
        mtpr = self.mega.mtpr
        if run_tokens > mtpr:
            raise ValueError(f"run_tokens={run_tokens} > max_tok_per_rank={mtpr}")

    def small_m(self, capacity: int):
        """The small-input runtime of `capacity`."""
        mega = self.mega
        return mega._small_m_runtimes[mega._bundle_plan.small_m_mtprs.index(capacity)]

    def large_m(self):
        return self.mega._large_m

    def check(self, x, wts, topk_ids) -> int:
        """The staged route's input checks; this rank's row count."""
        mega = self.mega
        return _mega().check_forward_inputs(
            x,
            wts,
            topk_ids,
            max_rows=mega.mtpr,
            model_dim=mega.model_dim,
            topk=mega.topk,
            device=mega.dev,
        )

    def fixed_slot(self) -> bool:
        return self.mega._s1_fixed_slot

    def quantize(self, x, run_tokens: int) -> tuple:
        """Fixed-slot: the MX 1x32 quant of the tokens into the instance's buffers,
        `(x_q, scales)`."""
        mega = self.mega
        x_q = mega._s1_quant_x[:run_tokens]
        scales = mega._s1_quant_scale[:run_tokens]
        if run_tokens:
            _mega().per_1x32_mx_quant(
                x,
                quant_mode=mega._a_dtype,
                out=(x_q.view(torch.uint8) if mega._a_dtype == "fp4" else x_q, scales),
            )
        return x_q, scales

    def select(self, run_tokens: int):
        """The bundle entry's config for this rank's tokens (the instance's
        `_select_config`, which also makes it the active entry)."""
        return self.mega._select_config(run_tokens)

    def prepare_compact(self, x, topk_ids, run_tokens, config, stream) -> tuple:
        """Compact: the count exchange (collective) with the quant fused in, on
        `stream` (a torch stream); the quantized tokens and scales it wrote."""
        mega = self.mega
        mega._run_compact_prepare(
            topk_ids,
            run_tokens,
            config.stage1,
            _mega().fx.Stream(stream.cuda_stream),
            quant_input=x,
        )
        return mega._s1_quant_x[:run_tokens], mega._s1_quant_scale[:run_tokens]

    def stage1(self, x, scales, wts, topk_ids, stream, config, prepared) -> None:
        """Dispatch and GEMM1 (with the count exchange unless `prepared`)."""
        self.mega._run_fused_stage1(
            x,
            wts,
            scales,
            topk_ids,
            stream=stream,
            config=config.stage1,
            prepared=prepared,
        )

    def stage2(self, run_tokens, stream, slice_output, config, combine_ids):
        """GEMM2 into the peers' combine buffers, then the combine (collective); a view
        of the instance's output buffer."""
        return self.mega._run_stage2(
            run_tokens, stream, slice_output, config, combine_ids
        )
