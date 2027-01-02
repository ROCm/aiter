# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Segment `mega_moe_v2`: `MegaMoEV2` (gfx950, EP), the whole layer from dispatch to
combine in one segment.

The kernels stay in `aiter.ops.flydsl.kernels.mega_moe`: one `MegaMoEV2` instance (its
MORI symmetric-heap buffers, bundle plan and routes) per structure, owned by the
segment, which adopts it or creates it at `prepare`. A call takes one of the instance's
fused routes (`MegaMoEBundlePlan.route_for` of the call's `max_tokens`, the rows on its
largest rank): a small-input runtime or the large-input runtime. Structure: `capacity`
(`max_tok_per_rank`, which sizes the heap), `small_m` (the small-input capacities
built), `large_m` (whether the large-input route is built) and `combine_wire` (`auto`:
the tuned configs' combine rows, FP8 on most large-input configs, which is lossy;
`bf16`: BF16 rows on every route); the template adds `route`, the bucket's route. The
small-input route's config is picked per call from this rank's own tokens
(`rank_local_params`): the wire does not depend on it.

The methods are `MegaMoEV2.forward` step for step, called in its order by path
`mega_moe_v2` (`migration.mega_moe_v2.forward`).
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
    swiglu_limit: float = 0.0
    act: str = "silu"
    situ_beta: float | None = None
    situ_linear_beta: float | None = None
    small_m_mtprs: tuple | None = None
    combine_wire: str = "auto"

    def bundle_plan(self, arch: str, num_cu: int):
        """The instance's bundle plan, as its constructor builds it on `arch` with `num_cu` CUs."""
        return _config().instance_bundle_plan(
            self.max_tok_per_rank,
            arch=arch,
            num_cu=num_cu,
            world_size=self.world_size,
            model_dim=self.model_dim,
            inter_dim=self.inter_dim,
            experts=self.experts,
            topk=self.topk,
            quant=self.quant,
            swiglu_limit=float(self.swiglu_limit),
            act=self.act,
            small_m_mtprs=self.small_m_mtprs,
        )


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
        swiglu_limit=spec.swiglu_limit,
        act=spec.act,
        situ_beta=spec.situ_beta,
        situ_linear_beta=spec.situ_linear_beta,
        small_m_mtprs=spec.small_m_mtprs,
        combine_wire=spec.combine_wire,
        device=device,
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
def _counting_shmem(device, created: list, world_size: int):
    """MORI shmem for a dry run, as PE 0 of `world_size`: every symmetric tensor a
    FakeTensor on `device`, appended to `created`; peer addresses are the local
    ones, barriers do nothing. The dispatch/combine op's heap (`MoriSymmetricHeap`)
    and its module-level `mori_shmem_create_tensor` both look these up on
    `mori.shmem` at call time, so patching the module covers them."""
    import mori.shmem as ms

    def create_tensor(shape, dtype):
        tensor = torch.empty(shape, dtype=dtype, device=device)
        created.append(tensor)
        return tensor

    with (
        mock.patch.object(ms, "shmem_barrier_all", lambda: None),
        mock.patch.object(ms, "shmem_ptr_p2p", lambda ptr, _rank, _pe: ptr),
        mock.patch.object(ms, "shmem_mype", lambda: 0),
        mock.patch.object(ms, "shmem_npes", lambda: world_size),
        mock.patch.object(ms, "mori_shmem_create_tensor", create_tensor),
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
        fake_device, created, spec.world_size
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


def structure(plan, combine_wire: str) -> Params:
    return Params(
        capacity=plan.mtpr,
        small_m=",".join(str(m) for m in plan.small_m_mtprs),
        large_m=bool(plan.large_m),
        combine_wire=combine_wire,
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
    structure_params = frozenset({"capacity", "small_m", "large_m", "combine_wire"})
    rank_local_params = True
    stateful = True
    output_lifetime = "until_next_forward"
    lossy_values = FrozenMap({"combine_wire": frozenset({"auto"})})
    default_lossy = FrozenMap({"combine_wire": frozenset({"auto"})})

    def __init__(self, mega=None, spec: MegaV2Spec | None = None, weights=None):
        self.mega = mega
        self.spec = spec
        self.weights = weights
        self.expected = None
        self.rank = None if mega is None else mega.rank
        self.device = None
        self._preloaded = False
        self._shared_in = False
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
        built = structure(mega._bundle_plan, mega.combine_wire)
        if self.expected is not None and built != self.expected:
            raise RuntimeError(
                f"{self.name}: the instance built {built}, the plans were resolved "
                f"for {self.expected}"
            )
        self.rank, self.device = ctx.rank, device
        self._preloaded = False
        self._shared_in = False
        self.mega = mega

    def release(self) -> None:
        if self.spec is not None:
            self.mega = None
            self._preloaded = False
            self._shared_in = False

    def abort(self) -> None:
        # No collective here: drop a built instance, so that a prepare after a peer's
        # failure builds it again on every rank (the constructor's MORI collectives).
        self.release()

    def preload(self) -> bool:
        """Load the instance's kernels (`preload_aot_bundles`: the small- and large-input
        runtimes', no GPU dispatch) once; False if already loaded."""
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

    # `MegaMoEV2.forward`, in its order.

    def prepare_shared_in(self) -> None:
        """At the first call with `shared_in`: `MegaMoEV2.prepare_shared_in` (the routes'
        workspace and the instance's state), then, on an instance whose kernels are
        loaded, its shared_in kernels too (`preload_aot_bundles`, inside the instance:
        the routes' launches run outside it, so this load is where the AOT warm-up
        builds them)."""
        if self._shared_in:
            return
        self.mega.prepare_shared_in()
        self._shared_in = True
        if self._preloaded:
            self.mega.preload_aot_bundles()

    def route(self, run_tokens: int, max_tokens) -> tuple:
        """`(route, capacity)` of the call (`_route`)."""
        return self.mega._route(run_tokens, max_tokens)

    def small_m(self, capacity: int):
        """The small-input runtime of `capacity`."""
        mega = self.mega
        return mega._small_m_runtimes[mega._bundle_plan.small_m_mtprs.index(capacity)]

    def large_m(self):
        return self.mega._large_m
