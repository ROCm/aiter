# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import os

import torch
from torch.distributed import ProcessGroup

from aiter import get_hip_quant, logger
from aiter.dist import ar_rms_quant
from aiter.dist.parallel_state import is_global_first_rank
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.enum import QuantType
from aiter.utility.dtypes import fp8, fp8_e8m0

from . import ar_route_trace
from ._all_reduce_config import get_ar_1stage_max_bytes
from .base_device_communicator import All2AllManagerBase, DeviceCommunicatorBase

# gfx1250, 4 ranks: the Gluon all-reduce + RMSNorm takes up to 2048 tokens of hidden
# 2048. RCCL is faster above that.
_GLUON_AR_MAX_BYTES = 8 << 20
# The plain Gluon all-reduce is faster than the custom all-reduce and RCCL up to 4 MiB.
_GLUON_PLAIN_AR_MAX_BYTES = 4 << 20

should_nccl_symm_mem_allreduce = False
_SUPPORTED_ALL2ALL_MANAGER_BACKENDS = ("flydsl", "mori", "mori_v2")
# all_reduce_rmsnorm_per_token_quant is faster than the Lamport one-shot of the same
# op (bf16 or per-token FP8 out) up to about this many rows: TP4 graph replay, hidden
# 2048 to 8192. The Lamport kernel takes more rows where it can.
_GLUON_AR_NORM_MAX_TOKENS = 128


def _route(op, backend, inp, gemma=None):
    """Record which backend served a fused all-reduce call (AITER_AR_ROUTE_TRACE)."""
    if ar_route_trace.ENABLED:
        ar_route_trace.note(op, backend, inp, gemma=gemma)


def _use_gluon_ar_norm(comm, input_, res_inp_, weight_, lamport: bool) -> bool:
    """True if all_reduce_rmsnorm_per_token_quant takes the call: up to the 4 MiB of
    the plain Gluon all-reduce, and up to _GLUON_AR_NORM_MAX_TOKENS rows if the
    Lamport one-shot can take it (lamport). As for Lamport, operand addresses are
    not looked at: all ranks must take the same path."""
    if comm.gluon_ar_plain is None or input_.dim() != 2:
        return False
    from aiter.ops.triton.comms.all_reduce import norm_fits

    tokens, hidden = input_.shape
    return (
        norm_fits(tokens, hidden, comm.gluon_ar_plain[1])
        and (tokens <= _GLUON_AR_NORM_MAX_TOKENS or not lamport)
        and input_.dtype == res_inp_.dtype == weight_.dtype == torch.bfloat16
        and res_inp_.shape == input_.shape
        and weight_.shape == (hidden,)
        and input_.is_contiguous()
        and res_inp_.is_contiguous()
        and weight_.is_contiguous()
        and input_.device == res_inp_.device == weight_.device
        and input_.numel() * input_.element_size() <= _GLUON_PLAIN_AR_MAX_BYTES
    )


# The group quants (ar_rms_quant.GROUP_QUANTS) the Lamport one-shot has the
# epilogue of: its C++ entry picks the epilogue by the scale's dtype and shape.
_LAMPORT_GROUP_QUANTS = frozenset({"mxfp8"})


def _gluon_group_quant_op(quant: str):
    """The Gluon AR + RMSNorm launch with the epilogue of group quant ``quant``,
    or None where it has none."""
    if quant == "mxfp8":
        from aiter.ops.triton.comms.all_reduce import all_reduce_rmsnorm_mxfp8_quant

        return all_reduce_rmsnorm_mxfp8_quant
    return None


def _group_quant(x: torch.Tensor, spec: ar_rms_quant.GroupQuant):
    """``x`` quantized by group quant ``spec`` in a launch of its own: the split
    route's second half."""
    if spec.group_size == 32 and spec.scale_dtype == fp8_e8m0:
        from aiter.ops.quant import per_1x32_mx_quant_hip

        return per_1x32_mx_quant_hip(
            x, quant_dtype=spec.quant_dtype, scale_type=spec.scale_dtype
        )
    raise NotImplementedError(f"no separate quant for the group quant {spec}")


def _gluon_ar_norm(comm, input_, res_inp_, weight_, eps, gemma_norm, quant):
    """all_reduce_rmsnorm_per_token_quant on the inboxes of the plain Gluon
    all-reduce: one launch instead of the all-reduce, the HIP add_rmsnorm and with
    quant the per-token quant."""
    from aiter.ops.triton.comms.all_reduce import all_reduce_rmsnorm_per_token_quant

    inboxes, calls = comm.gluon_ar_plain
    return all_reduce_rmsnorm_per_token_quant(
        input_,
        res_inp_,
        weight_,
        eps,
        gemma_norm,
        quant=quant,
        group=comm.cpu_group,
        inboxes=inboxes,
        calls=calls,
    )


# Below the Lamport one-shot AR + RMSNorm cap, the byte ranges (low, high] where
# the Lamport two-shot all-reduce + split norm still beats the fused one-shot, by
# hidden size. Measured for hidden 6144 only (TP4, bf16, CUDA graphs, 10 calls a
# graph, gemma norm, 4x MI455X, 2026-11-21): the fused one-shot steps up past
# 512 rows, the two-shot + split norm is flat up to 4 MiB and wins only above
# 6 MiB. (2, 4] MiB used to take the split path, which made 192-341 rows a
# 22-24 us step against 16-17 us for the fused one-shot.
#   rows   192  256  320  341 | 384  512 | 544  600  640  682
#   fused 16.0 16.8 23.2 23.4 | 23.9 26.3 | 34.1 39.4 40.2 41.2 us
#   split 22.2 22.7 23.5 23.4 | 25.8 26.8 | 28.0 28.5 29.6 29.7 us
_LAMPORT_SPLIT_AR_NORM_RANGES = {6144: ((6 << 20, 8 << 20),)}

# gfx1250: fused_allreduce_rmsnorm takes the pushed two-shot AR + RMSNorm
# (CustomAllreduce.ar2s_fused_ar_rms) from this many input bytes up, i.e. above
# the Lamport two-shot's 32 MiB (4 x its 8 MiB cap), where RCCL + a separate
# norm used to run. Hidden 6144 bf16, TP4, 4x MI455X: it is level with the
# Lamport two-shot + split norm at 24 MiB and 3-10 us behind it at 12-21 and
# 27-32 MiB; above 32 MiB it is 1.3-1.9x faster than RCCL + norm.
# AITER_AR2S_RMS_MIN_SIZE overrides it (bytes); AITER_AR2S_RMS_MAX_SIZE=0 in
# custom_all_reduce.py turns the kernel off.
_AR2S_RMS_MIN_BYTES = int(
    os.environ.get("AITER_AR2S_RMS_MIN_SIZE", str((32 << 20) + 1))
)
# ... and up to this many: RCCL + norm catches up at 192 MiB (350.5 vs 356.7 us)
# and wins at 384 MiB (624.6 vs 686.2 us; 288 MiB: 537.4 vs 499.6 us).
_AR2S_RMS_MAX_TOTAL_BYTES = int(
    os.environ.get("AITER_AR2S_RMS_MAX_TOTAL", str(288 << 20))
)
# fused_allreduce_rmsnorm_group_quant ("mxfp8") in that range: ar2s quantizes to MXFP8
# in its own epilogue (bit-identical to ar2s + per_1x32_mx_quant_hip) instead
# of writing bf16 for a separate quant kernel. AITER_AR2S_MXFP8=0 keeps the two.
# Off by default: measured level with ar2s + per_1x32_mx_quant_hip (14336 rows, TP4: 318.7 vs 317.7 us), the
# quant only moves into ar2s's latency-bound phase 3. Kept for the sequence-parallel path, where it does pay.
_AR2S_MXFP8 = os.environ.get("AITER_AR2S_MXFP8", "0") != "0"
# The k5 one-shot decode AR (AITER_K5_AR=1, CustomAllreduce.k5_fused_ar_rms) quantizes to MXFP8
# in its own Lamport-order epilogue only with AITER_K5_AR_FUSED_MXFP8=1 (diagnostics: its scale
# bytes differ on some edge-case groups); by default its bf16 output goes to per_1x32_mx_quant_hip.
_K5_AR_FUSED_MXFP8 = os.environ.get("AITER_K5_AR_FUSED_MXFP8", "0") == "1"


# A routed MoE output whose last launch (gather-reduce + routed scale + shared add) was deferred
# into its consumer (aiter.ops.flydsl.moe_deferred_tail, a caller's tail-in-AR switch): the k5
# one-shot AR computes those rows in its prologue (same bits); every other path, and every
# other entry point here, runs the deferred launch first.
try:
    from aiter.ops.flydsl.moe_deferred_tail import (
        has_deferred_moe_tail as _has_deferred_tail,
        materialize_deferred_moe_tail as _materialize_deferred_tail,
        take_deferred_moe_tail as _take_deferred_tail,
    )
except ImportError:  # pragma: no cover - no FlyDSL
    _has_deferred_tail = lambda: False  # noqa: E731
    _materialize_deferred_tail = lambda x=None: None  # noqa: E731
    _take_deferred_tail = lambda x: None  # noqa: E731


def _take_tail(input_):
    return _take_deferred_tail(input_) if _has_deferred_tail() else None


try:
    from aiter.ops.flydsl.moe_deferred_tail import TAP_STATS as _TAP_STATS
    from aiter.ops.flydsl.moe_deferred_tail import take_residual_tap as _take_residual_tap
except ImportError:  # pragma: no cover - no FlyDSL
    _take_residual_tap = lambda x: None  # noqa: E731
    _TAP_STATS = {"written": 0}


def _tap_written() -> None:
    _TAP_STATS["written"] += 1


def _with_residual_tap(fn, residual_index: int):
    """An AR + norm entry point that also writes a residual tap registered for its input
    (aiter.ops.flydsl.moe_deferred_tail.register_residual_tap): its residual output."""

    def wrapped(self, input_, res_inp_, *args, **kwargs):
        tap = _take_residual_tap(input_)
        out = fn(self, input_, res_inp_, *args, **kwargs)
        if tap is not None:
            buf, rows = tap
            buf[rows] = out[residual_index]
            _tap_written()
        return out

    wrapped.__name__ = fn.__name__
    wrapped.__doc__ = fn.__doc__
    return wrapped


def _settle_tail(tail) -> None:
    """Write a taken tail's output for a path that reads it as is."""
    if tail is not None:
        tail.materialize()


def _settle_input(input_) -> None:
    if _has_deferred_tail():
        _materialize_deferred_tail(input_)


def _use_lamport_split_ar_norm(comm, input_, res_inp_, weight_, out_n: int) -> bool:
    """True if fused_allreduce_rmsnorm runs the Lamport two-shot all-reduce and
    then the split add + RMSNorm instead of a fused kernel (gfx1250, TP4):

    - above the Lamport one-shot AR + RMSNorm cap (8 MiB) and up to the
      two-shot's world_size x that cap (32 MiB), where the fused kernel syncs
      through the barrier. Hidden 6144 bf16 in CUDA graphs on 4x gfx1250:
      29.0 / 34.2 / 42.6 / 56.5 / 72.6 us against 38.8 / 49.0 / 59.1 / 77.3 /
      96.1 us at 8 / 12 / 16 / 24 / 32 MiB;
    - under the cap, in the ranges of _LAMPORT_SPLIT_AR_NORM_RANGES.

    residual_out has the same bits as the fused kernels'; out differs in the last
    bf16 bit of about 1 value in 1e5 (the norm is the split kernel's). Shapes,
    dtypes and the cap only, so every rank decides the same.
    AITER_LAMPORT_SPLIT_AR_NORM=0 turns it off."""
    ca_comm = comm.ca_comm
    if (
        ca_comm is None
        or comm.world_size != 4
        or os.environ.get("AITER_LAMPORT_SPLIT_AR_NORM", "1") != "1"
    ):
        return False
    hidden = weight_.numel()
    nbytes = input_.numel() * input_.element_size()
    cap = ca_comm._lamport_max_bytes
    if nbytes <= cap and not any(
        low < nbytes <= min(high, cap)
        for low, high in _LAMPORT_SPLIT_AR_NORM_RANGES.get(hidden, ())
    ):
        return False
    return (
        input_.dim() == 2
        and input_.shape[-1] == hidden == out_n
        and res_inp_.shape == input_.shape
        and res_inp_.dtype == weight_.dtype == input_.dtype
        and res_inp_.is_contiguous()
        and weight_.is_contiguous()
        and ca_comm.should_lamport_ar(input_, two_shot=True)
    )


class CudaCommunicator(DeviceCommunicatorBase):
    # AITER_AR_1STAGE=1 forces 1stage, =0 forces non-1stage, unset uses auto
    _ar_1stage_override = {"1": True, "0": False}.get(
        os.environ.get("AITER_AR_1STAGE", "")
    )
    _ar_1stage_max_bytes = get_ar_1stage_max_bytes(os.environ)
    _ar_quant_max_bytes = int(os.environ.get("AITER_AR_QUANT_MAX_BYTES", "-1"))
    _ar_quant_no_prefill_max_bytes = int(
        os.environ.get("AITER_AR_QUANT_NO_PREFILL_MAX_BYTES", "-1")
    )

    def __init__(
        self,
        cpu_group: ProcessGroup,
        device: torch.device | None = None,
        device_group: ProcessGroup | None = None,
        unique_name: str = "",
        reuse_from: "CudaCommunicator | None" = None,
    ):
        self._all2all_manager = None
        self._active_all2all_backend = None

        super().__init__(cpu_group, device, device_group, unique_name)
        from aiter.dist.parallel_state import _ENABLE_CUSTOM_ALL_REDUCE

        self.use_custom_allreduce = _ENABLE_CUSTOM_ALL_REDUCE
        self.use_torch_symm_mem = False

        # A reused communicator borrows the source's ca/qr comms; only the
        # owner may dispose them in destroy(), or a borrowed handle is freed
        # twice (double dispose / use-after-free).
        self._owns_comms = reuse_from is None

        if reuse_from is not None:
            # Identical-rank group: share the source's allreduce communicators
            # instead of allocating a second set. Keeps our own unique_name, so
            # is_ep_communicator/use_all2all still apply to this group.
            #
            # reuse_from is a public kwarg: validate rather than trust the
            # caller's dedup key, since a mismatch silently addresses the wrong
            # peers instead of raising.
            assert reuse_from.world_size == self.world_size, (
                f"{unique_name}: reuse_from {reuse_from.unique_name} has "
                f"world_size {reuse_from.world_size}, this group has "
                f"{self.world_size}"
            )
            assert list(reuse_from.ranks) == list(self.ranks), (
                f"{unique_name}: reuse_from {reuse_from.unique_name} spans "
                f"{reuse_from.ranks}, this group spans {self.ranks}; reuse "
                "requires an identical rank list in identical order"
            )
            assert reuse_from.device == self.device, (
                f"{unique_name}: reuse_from {reuse_from.unique_name} is on "
                f"{reuse_from.device}, this group is on {self.device}"
            )
            self.pynccl_comm = reuse_from.pynccl_comm
            self.ca_comm = reuse_from.ca_comm
            self.qr_comm = reuse_from.qr_comm
            self.symm_mem_comm = reuse_from.symm_mem_comm
            self.gluon_ar = reuse_from.gluon_ar
            self.gluon_ar_plain = reuse_from.gluon_ar_plain
            return

        # lazy import to avoid documentation build error
        from aiter.dist.device_communicators.custom_all_reduce import (
            CustomAllreduce,
        )

        # from aiter.dist.device_communicators.symm_mem import SymmMemCommunicator

        self.pynccl_comm = None
        if self.world_size > 1:
            from aiter.dist.device_communicators.communicator_pynccl import (
                PyNcclCommunicator,
            )

            try:
                self.pynccl_comm = PyNcclCommunicator(
                    group=self.cpu_group,
                    device=self.device,
                )
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    f"Failed to initialize PyNcclCommunicator for group "
                    f"{self.unique_name}. Exception: {e}"
                )
            # if is_symmetric_memory_enabled():
            #     register_nccl_symmetric_ops(self.pynccl_comm)

        self.ca_comm: CustomAllreduce | None = None
        self.qr_comm = None
        self.symm_mem_comm = None
        # if use_torch_symm_mem and current_platform.is_cuda():
        #     self.symm_mem_comm = SymmMemCommunicator(
        #         group=self.cpu_group,
        #         device=self.device,
        #     )

        if self.use_custom_allreduce and self.world_size > 1:
            # Initialize a custom fast all-reduce implementation.
            self.ca_comm = CustomAllreduce(
                group=self.cpu_group,
                device=self.device,
                # symm_mem_enabled=(
                #     self.symm_mem_comm is not None and not self.symm_mem_comm.disabled
                # ),
            )

        # Inboxes and call counters of the Gluon fused all-reduce + RMSNorm and of the
        # plain Gluon all-reduce (gfx1250, 4 ranks), one set for each op. They live as
        # long as the process: destroy() does not free them.
        self.gluon_ar = None
        self.gluon_ar_plain = None
        if (
            os.environ.get("AITER_GLUON_FUSED_AR") == "1"
            and self.world_size == 4
            and get_gfx() == "gfx1250"
        ):
            from aiter.ops.triton.comms.all_reduce import all_reduce_init

            self.gluon_ar = all_reduce_init(self.cpu_group, _GLUON_AR_MAX_BYTES)
            self.gluon_ar_plain = all_reduce_init(
                self.cpu_group, _GLUON_PLAIN_AR_MAX_BYTES
            )

        if self.world_size > 1:
            from aiter.dist.device_communicators.quick_all_reduce import (
                QuickAllReduce,
            )

            #     # Initialize a custom quick all-reduce implementation for AMD.
            #     # Quick reduce is designed as a complement to custom allreduce.
            #     # Based on quickreduce (https://github.com/mk1-project/quickreduce).
            #     # If it's a rocm, 'use_custom_allreduce==True' means it must
            #     # currently be an MI300 series.
            self.qr_comm = QuickAllReduce(group=self.cpu_group, device=self.device)

    def _create_all2all_manager(self, backend: str) -> All2AllManagerBase:
        if backend == "mori":
            from .all2all import MoriAll2AllManager

            return MoriAll2AllManager(self.cpu_group)
        if backend == "mori_v2":
            from .all2all import MoriV2All2AllManager

            return MoriV2All2AllManager(self.cpu_group)
        if backend == "flydsl":
            from .all2all import FlyDSLAll2AllManager

            return FlyDSLAll2AllManager(self.cpu_group)
        raise ValueError(
            f"Unsupported all2all manager backend {backend!r}; "
            f"expected one of {_SUPPORTED_ALL2ALL_MANAGER_BACKENDS}"
        )

    def get_or_create_all2all_manager(
        self, backend: str | None = None
    ) -> All2AllManagerBase:
        """Return the requested all-to-all manager, creating it on demand.

        Callers that require a particular transport should name it explicitly.
        Constructing a manager also initializes all resources owned by that
        backend; callers that use a different communication path should not call
        this method.
        """
        if not self.use_all2all:
            raise RuntimeError(
                f"{self.unique_name} is not an expert-parallel communicator"
            )

        manager = self._all2all_manager
        if manager is not None:
            if backend is not None and self._active_all2all_backend != backend:
                raise RuntimeError(
                    "all2all manager is already initialized with backend "
                    f"{self._active_all2all_backend!r}; cannot switch to "
                    f"{backend!r}"
                )
            return manager

        requested_backend = backend or self.all2all_backend

        # Assign only after construction succeeds. A failed collective/backend
        # initialization must not leave the communicator permanently marked as
        # initialized with a missing or partially constructed manager.
        manager = self._create_all2all_manager(requested_backend)
        self._all2all_manager = manager
        self._active_all2all_backend = requested_backend

        if is_global_first_rank():
            logger.info("Using %s all2all manager.", manager.__class__.__name__)
        return manager

    @property
    def all2all_manager(self) -> All2AllManagerBase | None:
        # Backward-compatible accessor. New callers should explicitly request
        # the backend they need through get_or_create_all2all_manager().
        if not self.use_all2all:
            return None
        return self.get_or_create_all2all_manager()

    @all2all_manager.setter
    def all2all_manager(self, value: All2AllManagerBase | None):
        self._all2all_manager = value
        self._active_all2all_backend = (
            self.all2all_backend if value is not None else None
        )

    def all_reduce_add(
        self,
        input_,
        other,
        use_new: bool = True,
        ca_fp8_quant: bool = False,
        prefill_support: bool = False,
    ) -> torch.Tensor:
        """all_reduce(input_ + other). gfx1250: the Lamport one-shot kernel adds
        the pair as it sends, so the sum is never written. gfx9: where
        all_reduce(input_ + other) would run a lamport one-shot / two-shot
        kernel, that same kernel adds the pair as it loads
        (shouldLamportAllReduceAdd). Elsewhere the add and then all_reduce.
        Either way the bits of all_reduce(input_ + other)."""
        _settle_input(input_)
        _settle_input(other)
        ca_comm = self.ca_comm
        if ca_comm is not None and ca_comm.should_lamport_ar_add(input_, other):
            return ca_comm.lamport_ar_add(input_, other)
        if self.shouldLamportAllReduceAdd(
            input_, other, use_new, ca_fp8_quant, prefill_support
        ):
            return ca_comm.lamportAllReduceAdd(input_, other)
        return self.all_reduce(input_ + other, use_new, ca_fp8_quant, prefill_support)

    def shouldLamportAllReduceAdd(
        self,
        input_,
        other,
        use_new: bool = True,
        ca_fp8_quant: bool = False,
        prefill_support: bool = False,
    ) -> bool:
        """gfx9: whether all_reduce_add fuses the add into the lamport kernel,
        i.e. whether all_reduce(input_ + other) would run one: no path all_reduce
        tries first (Gluon, quick reduce) takes the sum, and the custom
        all-reduce would hand it to a lamport kernel
        (CustomAllreduce.shouldLamportAllReduceAdd). Shapes, dtypes, sizes and
        flags only, so every rank decides the same."""
        ca_comm = self.ca_comm
        if ca_comm is None or not ca_comm.shouldLamportAllReduceAdd(
            input_, other, use_new, ca_fp8_quant, prefill_support
        ):
            return False
        if self.gluon_ar_plain is not None:
            return False
        qr_comm = self.qr_comm
        if qr_comm is None or qr_comm.disabled:
            return True
        # quick reduce's FlyDSL gate looks at the address: ask about a fresh
        # 16B-aligned tensor, as the sum would be
        probe = input_ if input_.data_ptr() % 16 == 0 else torch.empty_like(input_)
        return not qr_comm.should_quick_allreduce(probe)

    def all_reduce(
        self,
        input_,
        use_new: bool = True,
        ca_fp8_quant: bool = False,
        prefill_support: bool = False,
    ) -> torch.Tensor:
        _settle_input(input_)
        if (
            self.gluon_ar_plain is not None
            and input_.dtype == torch.bfloat16
            and input_.is_contiguous()
            and input_.numel() % 4 == 0
            and input_.data_ptr() % 16 == 0
            and input_.numel() * 2 <= _GLUON_PLAIN_AR_MAX_BYTES
        ):
            from aiter.ops.triton.comms.all_reduce import all_reduce as gluon_all_reduce

            return gluon_all_reduce(input_, self.cpu_group, *self.gluon_ar_plain)

        # Quick reduce, then custom allreduce, then pynccl. (quick reduce just
        # for ROCM MI3*)
        qr_comm = self.qr_comm
        if (
            qr_comm is not None
            and not qr_comm.disabled
            and qr_comm.should_quick_allreduce(input_)
            # input shape estimated at 2 * max concurrency for now. if performance issues, subject to change
        ):
            out = qr_comm.quick_all_reduce(input_)
            assert out is not None
            return out

        ca_comm = self.ca_comm
        if (
            ca_comm is not None
            and not ca_comm.disabled
            and ca_comm.should_custom_plain_ar(input_, prefill_support)
        ):
            out = ca_comm.custom_all_reduce(input_, use_new, ca_fp8_quant)
            assert out is not None
            return out
        symm_mem_comm = self.symm_mem_comm
        if symm_mem_comm is not None and symm_mem_comm.should_use_symm_mem(input_):
            out = symm_mem_comm.all_reduce(input_)
            assert out is not None
            return out
        pynccl_comm = self.pynccl_comm
        if pynccl_comm is not None and not pynccl_comm.disabled:
            out = pynccl_comm.all_reduce(input_)
            assert out is not None
            return out
        # fall back to the default all-reduce using PyTorch.
        # this usually happens during testing.
        # when we run the model, allreduce only happens for the TP
        # group, where we always have either custom allreduce or pynccl.
        out = input_.clone()
        torch.distributed.all_reduce(out, group=self.device_group)
        return out

    def dcp_lse_merge(
        self,
        o: torch.Tensor,
        lse: torch.Tensor,
        owned_counts: torch.Tensor | None = None,
        return_lse: bool = False,
    ):
        """Merge decode context parallel partials with the custom kernel (see
        CustomAllreduce.custom_dcp_merge), or return None when it does not take
        them and the caller merges its own way."""
        ca_comm = self.ca_comm
        if (
            ca_comm is None
            or ca_comm.disabled
            or not ca_comm.should_custom_dcp_merge(o, lse)
        ):
            return None
        return ca_comm.custom_dcp_merge(o, lse, owned_counts, return_lse)

    def fused_allreduce_rmsnorm(
        self,
        input_,
        res_inp_,
        weight_,
        eps,
        prefill_support: bool = False,
        x_pad_to_multiple: int = 0,
        gemma_norm: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # A deferred MoE tail feeding this call: the k5 branch computes it, any other path
        # writes it first (_settle_tail).
        tail = _take_tail(input_)
        from aiter.dist.device_communicators.custom_all_reduce import (
            can_pack_2d_last_dim_slice,
            is_weak_contiguous,
        )

        input_is_weak_contiguous = is_weak_contiguous(input_)
        residual_is_weak_contiguous = is_weak_contiguous(res_inp_)
        use_general_path = (
            not input_is_weak_contiguous or not residual_is_weak_contiguous
        )
        input_n = input_.shape[-1]
        residual_n = res_inp_.shape[-1]
        n = weight_.numel()
        if input_n < n:
            raise RuntimeError(
                "fused_allreduce_rmsnorm requires input width >= weight width, "
                f"got input_width={input_n}, weight_width={n}"
            )
        if residual_n != n:
            raise RuntimeError(
                "fused_allreduce_rmsnorm requires residual width == weight width, "
                f"got residual_width={residual_n}, weight_width={n}"
            )
        if input_.shape[:-1] != res_inp_.shape[:-1]:
            raise RuntimeError(
                "fused_allreduce_rmsnorm requires input and residual leading "
                f"dimensions to match, got input_shape={tuple(input_.shape)}, "
                f"residual_shape={tuple(res_inp_.shape)}"
            )
        out_n = n
        if x_pad_to_multiple > 0:
            out_n = (n + x_pad_to_multiple - 1) // x_pad_to_multiple * x_pad_to_multiple
        total_bytes = input_.numel() * input_.element_size()
        if (
            self.gluon_ar is not None
            and total_bytes <= _GLUON_AR_MAX_BYTES
            and input_.dim() == 2
            and input_n == n
            and n >= 256
            and n & (n - 1) == 0
            and input_.dtype == res_inp_.dtype == weight_.dtype == torch.bfloat16
            and input_.is_contiguous()
            and res_inp_.is_contiguous()
            and x_pad_to_multiple == 0
        ):
            from aiter.ops.triton.comms.fused.all_reduce_rmsnorm_quant import (
                all_reduce_rmsnorm_quant,
            )

            _settle_tail(tail)
            _route(
                "fused_allreduce_rmsnorm", "gluon_triton_ar_norm", input_, gemma_norm
            )
            return all_reduce_rmsnorm_quant(
                input_,
                res_inp_,
                weight_,
                eps,
                gemma_norm,
                False,
                self.cpu_group,
                *self.gluon_ar,
            )
        ca_comm = self.ca_comm
        if (
            _AR2S_RMS_MIN_BYTES <= total_bytes <= _AR2S_RMS_MAX_TOTAL_BYTES
            and x_pad_to_multiple == 0
            and input_n == n
            and ca_comm is not None
            and ca_comm.should_ar2s_rms(input_, res_inp_, weight_, _AR2S_RMS_MIN_BYTES)
        ):
            _settle_tail(tail)
            return ca_comm.ar2s_fused_ar_rms(input_, res_inp_, weight_, eps, gemma_norm)
        if x_pad_to_multiple == 0 and _use_lamport_split_ar_norm(
            self, input_, res_inp_, weight_, out_n
        ):
            # Where the Lamport two-shot all-reduce and the split norm beat the
            # fused kernels (see _use_lamport_split_ar_norm).
            from aiter import rmsnorm2d_fwd_with_add

            _settle_tail(tail)

            ar_out = ca_comm.lamport_all_reduce(input_, two_shot=True)
            out = torch.empty_like(ar_out)
            residual_out = torch.empty_like(ar_out)
            rmsnorm2d_fwd_with_add(
                out, ar_out, res_inp_, residual_out, weight_, eps, gemma_norm, 0
            )
            return out, residual_out
        # gfx1250 Lamport one-shot fused kernel: no barrier and no copy-in, so
        # it beats the routes below up to its size cap (see
        # _LAMPORT_AR_RMS_MAX_BYTES).
        lamport = (
            ca_comm is not None
            and x_pad_to_multiple == 0
            and ca_comm.should_lamport_ar_rms(input_, res_inp_, weight_, out_n)
        )
        gluon = x_pad_to_multiple == 0 and _use_gluon_ar_norm(
            self, input_, res_inp_, weight_, lamport
        )
        if (gluon or lamport) and ca_comm is not None and ca_comm.should_k5_ar(
            input_, res_inp_, weight_
        ):
            # AITER_K5_AR=1: the one-shot decode kernel, with the bits of the path it replaces
            if tail is not None:
                got = ca_comm.k5_fused_ar_rms_tail(
                    tail, res_inp_, weight_, eps, gemma_norm, lamport_order=not gluon
                )
                if got is not None:
                    return got
                _settle_tail(tail)
            return ca_comm.k5_fused_ar_rms(
                input_, res_inp_, weight_, eps, gemma_norm, lamport_order=not gluon
            )
        _settle_tail(tail)
        tail = None
        if gluon:
            _route("fused_allreduce_rmsnorm", "gluon_ar_norm", input_, gemma_norm)
            return _gluon_ar_norm(
                self, input_, res_inp_, weight_, eps, gemma_norm, quant=False
            )
        if lamport:
            _route("fused_allreduce_rmsnorm", "lamport", input_, gemma_norm)
            return ca_comm.lamport_fused_ar_rms(
                input_, res_inp_, weight_, eps, gemma_norm
            )
        can_use_fuse_ar_rms = (
            n <= 16384 and total_bytes < 8 * 1024 * 8192 and self.world_size != 6
        )
        can_use_custom_ar = (
            ca_comm is not None
            and not ca_comm.disabled
            and can_use_fuse_ar_rms
            and ca_comm.should_fuse_ar_rms(input_, n, out_n)
        )
        total_bytes_limit = (
            self._ar_1stage_max_bytes
            if self._ar_1stage_max_bytes >= 0
            else 128 * 7168 * 2 // self.world_size
        )
        use_1stage = (
            self._ar_1stage_override
            if self._ar_1stage_override is not None
            else (total_bytes <= total_bytes_limit)
        )

        qr_comm = self.qr_comm

        # Gemma on the exact bf16 pull schedule (AITER_FLY_AR_PULL=1): graph
        # captures entered through ``capture()`` only; any other call falls
        # through to the paths below.
        if (
            gemma_norm
            and not use_general_path
            and x_pad_to_multiple == 0
            and input_n == n
            and ca_comm is not None
            and not ca_comm.disabled
            and ca_comm.should_fly_pull_rmsnorm(input_, res_inp_, weight_)
        ):
            if ar_route_trace.ENABLED:
                _route(
                    "fused_allreduce_rmsnorm",
                    ca_comm._fly_pull._engine.variant(n, total_bytes),
                    input_,
                    gemma_norm,
                )
            return ca_comm.fly_pull_rmsnorm(input_, res_inp_, weight_, eps)

        # FlyDSL fused first when enabled. Try first the quantized kernels,
        # then exact one-shot.
        if (
            not use_general_path
            and x_pad_to_multiple == 0
            and input_n == n
            and not gemma_norm
        ):
            for comm in (qr_comm, ca_comm):
                if (
                    comm is not None
                    and not comm.disabled
                    and comm.should_fly_allreduce_rmsnorm(input_, res_inp_, weight_)
                ):
                    _route(
                        "fused_allreduce_rmsnorm", "flydsl_fused", input_, gemma_norm
                    )
                    return comm.fly_allreduce_rmsnorm(input_, res_inp_, weight_, eps)

        if (
            not use_1stage
            and not use_general_path
            and x_pad_to_multiple == 0
            and input_n == n
            and not gemma_norm
            and qr_comm is not None
            and not qr_comm.disabled
            and qr_comm.should_quick_allreduce_rmsnorm(input_, res_inp_, weight_, n)
        ):
            _route("fused_allreduce_rmsnorm", "quick_reduce_fused", input_, gemma_norm)
            out, res_out = qr_comm.quick_all_reduce_rmsnorm(
                input_, res_inp_, weight_, eps, n
            )
            assert out is not None
            assert res_out is not None
            return out, res_out

        if (
            not use_general_path
            and can_use_custom_ar
            and ca_comm.should_custom_ar(input_, prefill_support)
        ):
            _route(
                "fused_allreduce_rmsnorm",
                (
                    "custom_fused_ar_rms_1stage"
                    if use_1stage
                    else "custom_fused_ar_rms_2stage"
                ),
                input_,
                gemma_norm,
            )
            out, res_out = ca_comm.custom_fused_ar_rms(
                input_,
                res_inp_,
                weight_,
                eps,
                use_1stage,
                out_hidden_dim=out_n,
                gemma_norm=gemma_norm,
            )
            assert out is not None
            assert res_out is not None
            return out, res_out

        if (
            can_use_custom_ar
            and not input_is_weak_contiguous
            and residual_is_weak_contiguous
            and can_pack_2d_last_dim_slice(input_)
            and ca_comm.should_custom_ar_bytes(input_, prefill_support)
        ):
            _route(
                "fused_allreduce_rmsnorm",
                "custom_fused_ar_rms_packed",
                input_,
                gemma_norm,
            )
            out, res_out = ca_comm.custom_fused_ar_rms_packed_input(
                input_,
                res_inp_,
                weight_,
                eps,
                use_1stage,
                out_hidden_dim=out_n,
                prefill_support=prefill_support,
                gemma_norm=gemma_norm,
            )
            assert out is not None
            assert res_out is not None
            return out, res_out

        input_for_ar = input_ if input_is_weak_contiguous else input_.contiguous()
        ar_out = self.all_reduce(input_for_ar, prefill_support=prefill_support)
        if input_n != n:
            # The padded tail is semantically zero for the current MoE path, so
            # the fallback path only needs the valid hidden region for RMSNorm.
            ar_out = ar_out[..., :n].contiguous()

        if use_general_path or x_pad_to_multiple > 0 or input_n != n:
            # The custom fused AR+RMS kernel still falls back here for strided rows
            # or when custom all-reduce is unavailable for padded outputs.
            # Fall back to all-reduce + Triton RMSNorm so callers can pass strided
            # inputs/residuals and optionally request a padded output width.
            # The Triton kernel is 2-D, so flatten leading dims before launch and
            # restore the original batch shape on return.
            from aiter.ops.triton.normalization.fused_add_rmsnorm_pad import (
                fused_add_rmsnorm_pad,
            )

            _route(
                "fused_allreduce_rmsnorm",
                "unfused_all_reduce+triton_rmsnorm_pad",
                input_,
                gemma_norm,
            )
            ar_out_2d = ar_out.reshape(-1, ar_out.shape[-1])
            res_inp_2d = res_inp_.reshape(-1, res_inp_.shape[-1])
            norm_weight = weight_ + 1.0 if gemma_norm else weight_
            out_2d, residual_out_2d = fused_add_rmsnorm_pad(
                ar_out_2d,
                norm_weight,
                eps,
                res_inp_2d,
                x_pad_to_multiple=x_pad_to_multiple,
            )
            out = out_2d.reshape(input_.shape[:-1] + (out_2d.shape[-1],))
            residual_out = residual_out_2d.reshape(res_inp_.shape)
            return out, residual_out

        # call split kernel
        _route(
            "fused_allreduce_rmsnorm",
            "unfused_all_reduce+rmsnorm2d_fwd_with_add",
            input_,
            gemma_norm,
        )
        out = torch.empty_like(ar_out)
        residual_out = torch.empty_like(ar_out)
        from aiter import rmsnorm2d_fwd_with_add

        rmsnorm2d_fwd_with_add(
            out,
            ar_out,
            res_inp_,
            residual_out,
            weight_,
            eps,
            gemma_norm,
            0,
        )
        return out, residual_out

    def fused_allreduce_rmsnorm_quant(
        self,
        input_,
        res_inp_,
        weight_,
        eps,
        prefill_support: bool = False,
        quant_type="per_token",
        group_size=128,
        emit_bf16: bool = False,
        transpose_scale: bool = False,
        gemma_norm: bool = False,
        hadamard_rotate: bool = False,
    ):
        # quant_type arrives already canonicalized to a route key ("per_token"/
        # "per_group"/"mxfp4"/"mxfp8") from the public API.
        if quant_type != "mxfp8":
            _settle_input(input_)
        if hadamard_rotate and quant_type != "mxfp4":
            raise ValueError("hadamard_rotate is MXFP4-only")
        if quant_type in ar_rms_quant.GROUP_QUANTS:
            return self.fused_allreduce_rmsnorm_group_quant(
                input_, res_inp_, weight_, eps, quant_type, prefill_support, gemma_norm
            )
        if quant_type == "per_group":
            return self.fused_allreduce_rmsnorm_quant_per_group(
                input_,
                res_inp_,
                weight_,
                eps,
                group_size=group_size,
                prefill_support=prefill_support,
                emit_bf16=emit_bf16,
                transpose_scale=transpose_scale,
                gemma_norm=gemma_norm,
            )
        if quant_type == "mxfp4":
            return self.fused_allreduce_rmsnorm_mxfp4_quant(
                input_,
                res_inp_,
                weight_,
                eps,
                prefill_support=prefill_support,
                emit_bf16=emit_bf16,
                gemma_norm=gemma_norm,
                hadamard_rotate=hadamard_rotate,
            )
        # emit_bf16 additionally returns the pre-quantization bf16/fp16 normed
        # output alongside the per-token FP8 result. Used by v32 DSA models
        # (e.g. GLM-5.2) whose indexer GEMMs run in bf16 while attention QKV
        # keeps per-token FP8.
        bf16_out = None
        hidden_dim = int(input_.shape[-1])
        element_size = input_.element_size()
        total_bytes = input_.numel() * element_size
        # gfx1250 fuses only above the 4 MiB LL range, so the old-arch default
        # would rule its fused kernel out; bound it like the unquantized path.
        default_quant_bytes = (
            8 * 1024 * 8192
            if self.ca_comm is not None and not self.ca_comm.has_old_arch_fused_kernels
            else 4096 * 1024
        )
        fused_quant_bytes_limit = (
            self._ar_quant_max_bytes
            if self._ar_quant_max_bytes >= 0
            else default_quant_bytes
        )
        no_prefill_quant_bytes_limit = (
            self._ar_quant_no_prefill_max_bytes
            if self._ar_quant_no_prefill_max_bytes >= 0
            else 64 * 1024 * 1024
        )
        ca_comm = self.ca_comm
        qr_comm = self.qr_comm
        lamport = ca_comm is not None and ca_comm.should_lamport_ar_rms(
            input_, res_inp_, weight_, hidden_dim
        )
        if not emit_bf16 and _use_gluon_ar_norm(
            self, input_, res_inp_, weight_, lamport
        ):
            _route(
                "fused_allreduce_rmsnorm_quant",
                "gluon_ar_norm_quant",
                input_,
                gemma_norm,
            )
            out, res_out, scale_out = _gluon_ar_norm(
                self, input_, res_inp_, weight_, eps, gemma_norm, quant=True
            )
        elif lamport:
            # The Lamport one-shot of fused_allreduce_rmsnorm with the per-token
            # quant in the same kernel: one launch, the bits of the two below.
            _route("fused_allreduce_rmsnorm_quant", "lamport_quant", input_, gemma_norm)
            result = ca_comm.lamport_fused_ar_rms_quant(
                input_, res_inp_, weight_, eps, gemma_norm, emit_bf16
            )
            if emit_bf16:
                out, res_out, scale_out, bf16_out = result
            else:
                out, res_out, scale_out = result
        elif (
            ca_comm is not None
            and not ca_comm.disabled
            and (
                hidden_dim in [512, 1024, 2048, 4096]
                or (
                    hidden_dim in [7168, 6144]
                    and input_.dtype in (torch.float16, torch.bfloat16)
                )
            )
            and total_bytes <= fused_quant_bytes_limit
            and (prefill_support or total_bytes <= no_prefill_quant_bytes_limit)
            and ca_comm.should_fuse_ar_rms(input_, hidden_dim, hidden_dim)
            and ca_comm.should_custom_ar(input_, prefill_support)
        ):
            total_bytes_limit = (
                self._ar_1stage_max_bytes
                if self._ar_1stage_max_bytes >= 0
                else 128 * 1024
            )
            use_1stage = (
                self._ar_1stage_override
                if self._ar_1stage_override is not None
                else (total_bytes <= total_bytes_limit)
            )
            _route(
                "fused_allreduce_rmsnorm_quant",
                (
                    "custom_fused_ar_rms_quant_1stage"
                    if use_1stage
                    else "custom_fused_ar_rms_quant_2stage"
                ),
                input_,
                gemma_norm,
            )
            result = ca_comm.custom_fused_ar_rms_quant(
                input_,
                res_inp_,
                weight_,
                eps,
                use_1stage,
                prefill_support=prefill_support,
                gemma_norm=gemma_norm,
                emit_bf16=emit_bf16,
            )
            if emit_bf16:
                out, res_out, scale_out, bf16_out = result
            else:
                out, res_out, scale_out = result
        elif (
            quant_type == "per_token"
            and not emit_bf16
            and ca_comm is not None
            and not ca_comm.disabled
            and not ca_comm.has_old_arch_fused_kernels
            and input_.dim() == 2
            # Match the vectorized FP8 store alignment; tail rows keep
            # the existing standalone quantizer.
            and hidden_dim % 32 == 0
            and total_bytes > 0
            and input_.dtype in (torch.float16, torch.bfloat16)
            and input_.is_contiguous()
            and res_inp_.is_contiguous()
            and res_inp_.shape == input_.shape
            and res_inp_.dtype == input_.dtype
            and res_inp_.device == input_.device
            and weight_.is_contiguous()
            and weight_.numel() == hidden_dim
            and weight_.dtype == input_.dtype
            and weight_.device == input_.device
            and ca_comm.can_fuse_ar_rms(input_, hidden_dim, hidden_dim)
            and not ca_comm.should_fuse_ar_rms(input_, hidden_dim, hidden_dim)
            and (
                qr_comm is None
                or qr_comm.disabled
                or (
                    # This branch is already confined to the gfx1250 LL range
                    # by should_fuse_ar_rms above. Keep QR's production routing
                    # predicate authoritative for its minimum-size crossover.
                    self.world_size == 4
                    and get_gfx() == "gfx1250"
                    and input_.dtype == torch.bfloat16
                    and not qr_comm.should_quick_allreduce(input_)
                )
            )
            and ca_comm.should_custom_ar(input_, prefill_support)
        ):
            # Keep the LL all-reduce, but fuse its residual/norm and quant
            # epilogue. Round to the input dtype before amax, just as the
            # separate norm -> per-token quant path does.
            from aiter import add_rmsnorm_quant

            ar_out = self.all_reduce(input_, prefill_support=prefill_support)
            out = torch.empty_like(ar_out, dtype=fp8)
            res_out = torch.empty_like(res_inp_)
            scale_out = torch.empty(
                (*ar_out.shape[:-1], 1), dtype=torch.float32, device=ar_out.device
            )
            add_rmsnorm_quant(
                out,
                ar_out,
                res_inp_,
                res_out,
                scale_out,
                weight_,
                eps,
                gemma_norm=gemma_norm,
                round_before_quant=True,
            )
        else:
            # the norm half is routed (and traced) as fused_allreduce_rmsnorm; the
            # quantization after it is a separate kernel
            _route(
                "fused_allreduce_rmsnorm_quant",
                "fused_allreduce_rmsnorm+hip_quant",
                input_,
                gemma_norm,
            )
            out_, res_out = self.fused_allreduce_rmsnorm(
                input_,
                res_inp_,
                weight_,
                eps,
                prefill_support,
                gemma_norm=gemma_norm,
            )
            hip_quant = get_hip_quant(QuantType.per_Token)
            out, scale_out = hip_quant(out_, quant_dtype=fp8)
            if emit_bf16:
                # out_ is the pre-quantization bf16/fp16 normed activation.
                bf16_out = out_
        assert out is not None
        assert res_out is not None
        assert scale_out is not None
        if emit_bf16:
            assert bf16_out is not None
            return out, res_out, scale_out, bf16_out
        return out, res_out, scale_out

    # ---- sequence-parallel residual (ar2s_rms_ex sp_residual), prefill sizes ----
    # The residual stream lives on its owner rows only (CustomAllreduce.ar2s_sp_own_rows: chunk `rank`
    # of every ar2s launch); the normed output is whole and bit-identical to the replicated path's.
    # Every call of a forward has the same rows, so every call takes the same branch: below the ar2s
    # range they all run the replicated path, whose whole residual is a valid superset.
    def ar2s_sp_eligible(self, input_: torch.Tensor, weight_: torch.Tensor) -> bool:
        ca_comm = self.ca_comm
        if ca_comm is None or ca_comm.disabled:
            return False
        hidden = weight_.numel()
        # shapes first: the availability probe allocates the inbox on first use
        return (
            input_.dim() == 2
            and input_.dtype == torch.bfloat16
            and input_.shape[-1] == hidden
            and hidden % 512 == 0
            and hidden <= 8192
            and input_.numel() * input_.element_size() >= _AR2S_RMS_MIN_BYTES
            and ca_comm.ar2s_available()
        )

    def sp_fused_allreduce_rmsnorm(self, input_, res_inp_, weight_, eps, gemma_norm=False):
        # a deferred MoE tail: ar2s reads the input as is; the fallback below takes it
        if self.ar2s_sp_eligible(input_, weight_):
            _settle_input(input_)
            return self.ca_comm.ar2s_fused_ar_rms_ex(
                input_.contiguous(), res_inp_.contiguous(), weight_, eps, gemma_norm,
                sp_residual=True,
            )
        return self.fused_allreduce_rmsnorm(input_, res_inp_, weight_, eps, False, gemma_norm=gemma_norm)

    def sp_fused_allreduce_rmsnorm_mxfp8_quant(self, input_, res_inp_, weight_, eps, gemma_norm=False):
        # a deferred MoE tail: ar2s reads the input as is; the fallback below takes it
        if self.ar2s_sp_eligible(input_, weight_):
            _settle_input(input_)
            return self.ca_comm.ar2s_fused_ar_rms_ex(
                input_.contiguous(), res_inp_.contiguous(), weight_, eps, gemma_norm,
                fp8_out=True, sp_residual=True,
            )
        return self.fused_allreduce_rmsnorm_group_quant(
            input_, res_inp_, weight_, eps, "mxfp8", False, gemma_norm=gemma_norm
        )

    def sp_moe_front_eligible(self, input_: torch.Tensor, weight_: torch.Tensor) -> bool:
        """Whether sp_fused_allreduce_rmsnorm_moe_front takes this call: the sequence-parallel
        range at TP2 / TP4 (ar2s kernel 2) with the Lamport all-gather the owner-row routing
        gathers with. Shapes and the group only, so every rank decides the same."""
        ca_comm = self.ca_comm
        return (
            self.ar2s_sp_eligible(input_, weight_)
            and ca_comm.world_size in (2, 4)
            and getattr(ca_comm, "_lamport_max_bytes", 0) > 0
        )

    def sp_fused_allreduce_rmsnorm_moe_front(self, input_, res_inp_, weight_, eps, gemma_norm=False):
        """MiniMax-M3 MoE front on the sequence-parallel residual (CustomAllreduce.
        ar2s_fused_ar_rms_moe): (x_own, residual_out, q8, s8, q4, s4), or None outside
        sp_moe_front_eligible -- the caller then takes sp_fused_allreduce_rmsnorm, which is the
        replicated AR + norm there. Eager only (call it from inside a custom op)."""
        if not self.sp_moe_front_eligible(input_, weight_):
            return None
        return self.ca_comm.ar2s_fused_ar_rms_moe(
            input_.contiguous(), res_inp_.contiguous(), weight_, eps, gemma_norm
        )

    def sp_allreduce_add_residual(self, input_, res_inp_, weight_):
        """all_reduce(input_) + residual, whole on every rank, from a sequence-parallel residual
        (the residual_out the next replicated AR + norm would write)."""
        _settle_input(input_)
        if self.ar2s_sp_eligible(input_, weight_):
            return self.ca_comm.ar2s_fused_ar_rms_ex(
                input_.contiguous(), res_inp_.contiguous(), weight_, 0.0, False,
                sp_residual=True, aux_residual=True,
            )
        return self.all_reduce(input_) + res_inp_

    def fused_allreduce_rmsnorm_group_quant(
        self,
        input_: torch.Tensor,
        res_inp_: torch.Tensor,
        weight_: torch.Tensor,
        eps: float,
        quant: str,
        prefill_support: bool = False,
        gemma_norm: bool = False,
    ):
        """(out, residual_out, scale) of the group quant ``quant`` (a key of
        ar_rms_quant.GROUP_QUANTS): ``quant_dtype`` out and row-major
        ``scale_dtype`` scales, one per ``group_size`` values of a row, the bytes
        of the AR + RMSNorm it runs followed by that quant. One launch of the
        Lamport one-shot where it has the epilogue and can take the call
        (should_lamport_ar_rms), else of the Gluon kernel where that has it and
        takes the call (_use_gluon_ar_norm), else, for Gemma MXFP8, of the pull
        AR + RMSNorm where it serves the call (should_fly_pull_rmsnorm), else
        fused_allreduce_rmsnorm and then the quant. Lamport goes first: its MXFP8 kernel was as fast as the Gluon
        one or faster at every measured shape (TP4 graph replay, hidden 1024 to
        8192, 1 to 256 rows, and up to the 8 MiB cap)."""
        spec = ar_rms_quant.GROUP_QUANTS[quant]
        ar_rms_quant.check_input(quant, spec, input_)
        if input_.shape[0] == 0:
            scale = input_.new_empty(
                ar_rms_quant.scale_shape(spec, input_.shape), dtype=spec.scale_dtype
            )
            return input_.to(spec.quant_dtype), torch.empty_like(res_inp_), scale
        route = "fused_allreduce_rmsnorm_group_quant"
        ca_comm = self.ca_comm
        if quant == "mxfp8":
            # AITER_K5_AR=1: the one-shot decode kernel, with the bits of the path
            # it replaces. In place of the Gluon one-shot it quantizes in its own
            # epilogue; in place of the Lamport fused kernel it writes that
            # kernel's bf16 output and per_1x32_mx_quant_hip quantizes it (its
            # own Lamport-order MXFP8 epilogue, AITER_K5_AR_FUSED_MXFP8=1, does
            # not yet match the scale bytes of every group).
            lamport = ca_comm is not None and ca_comm.should_lamport_ar_rms(
                input_, res_inp_, weight_, input_.shape[-1]
            )
            gluon = _use_gluon_ar_norm(self, input_, res_inp_, weight_, lamport=lamport)
            tail = _take_tail(input_)
            if (gluon or lamport) and ca_comm is not None and ca_comm.should_k5_ar(
                input_, res_inp_, weight_
            ):
                fused_fp8 = gluon or _K5_AR_FUSED_MXFP8
                got = None
                if tail is not None:
                    # the deferred MoE tail computed in the k5 prologue (same bits)
                    got = ca_comm.k5_fused_ar_rms_tail(
                        tail, res_inp_, weight_, eps, gemma_norm,
                        lamport_order=not gluon, fp8_out=fused_fp8,
                    )
                    if got is None:
                        _settle_tail(tail)
                _route(route, "k5_mxfp8", input_, gemma_norm)
                if fused_fp8:
                    if got is not None:
                        return got
                    return ca_comm.k5_fused_ar_rms(
                        input_, res_inp_, weight_, eps, gemma_norm,
                        lamport_order=not gluon, fp8_out=True,
                    )
                normed, res_out = got if got is not None else ca_comm.k5_fused_ar_rms(
                    input_, res_inp_, weight_, eps, gemma_norm, lamport_order=True
                )
                out, scale = _group_quant(normed, spec)
                return out, res_out, scale
            _settle_tail(tail)
        if (
            quant in _LAMPORT_GROUP_QUANTS
            and ca_comm is not None
            and ca_comm.should_lamport_ar_rms(
                input_, res_inp_, weight_, input_.shape[-1]
            )
        ):
            _route(route, f"lamport_{quant}", input_, gemma_norm)
            return ca_comm.lamport_fused_ar_rms_quant(
                input_, res_inp_, weight_, eps, gemma_norm, quant=spec
            )
        gluon_op = _gluon_group_quant_op(quant)
        if gluon_op is not None and _use_gluon_ar_norm(
            self, input_, res_inp_, weight_, False
        ):
            _route(route, f"gluon_ar_norm_{quant}", input_, gemma_norm)
            return gluon_op(
                input_,
                res_inp_,
                weight_,
                eps,
                gemma_norm,
                self.cpu_group,
                *self.gluon_ar_plain,
            )
        # Gemma on the exact bf16 pull schedule has the MXFP8 epilogue (gfx950
        # TP4, graph captures entered through capture() only). Its predicate
        # (the engine's ``accepts``) is the one source of the shapes, strides
        # and dtypes it serves, as for the bf16 pull route.
        if (
            quant == "mxfp8"
            and gemma_norm
            and ca_comm is not None
            and not ca_comm.disabled
            and ca_comm.should_fly_pull_rmsnorm(input_, res_inp_, weight_, mxfp8=True)
        ):
            _route(route, "fly_pull_mxfp8", input_, gemma_norm)
            out, scale, res_out = ca_comm.fly_pull_rmsnorm_mxfp8(
                input_, res_inp_, weight_, eps
            )
            return out, res_out, scale
        # Prefill sizes: ar2s writes the MXFP8 bytes itself (the bf16 out the
        # quant below would read is never written).
        total_bytes = input_.numel() * input_.element_size()
        if (
            quant == "mxfp8"
            and _AR2S_MXFP8
            and _AR2S_RMS_MIN_BYTES <= total_bytes <= _AR2S_RMS_MAX_TOTAL_BYTES
            and input_.shape[-1] % 512 == 0
            and ca_comm is not None
            and ca_comm.should_ar2s_rms(input_, res_inp_, weight_, _AR2S_RMS_MIN_BYTES)
        ):
            _route(route, "ar2s_mxfp8", input_, gemma_norm)
            return ca_comm.ar2s_fused_ar_rms_ex(
                input_, res_inp_, weight_, eps, gemma_norm, fp8_out=True
            )
        # the norm half is routed (and traced) as fused_allreduce_rmsnorm
        _route(route, f"fused_allreduce_rmsnorm+hip_{quant}", input_, gemma_norm)
        out, res_out = self.fused_allreduce_rmsnorm(
            input_, res_inp_, weight_, eps, prefill_support, gemma_norm=gemma_norm
        )
        out, scale = _group_quant(out, spec)
        return out, res_out, scale

    def fused_allreduce_rmsnorm_quant_per_group(
        self,
        input_,
        res_inp_,
        weight_,
        eps,
        group_size=128,
        prefill_support: bool = False,
        emit_bf16: bool = False,
        transpose_scale: bool = False,
        gemma_norm: bool = False,
    ):
        """Fused AR+RMSNorm+per-group FP8 quant, optionally also emitting the
        pre-quantization bf16/fp16 normed output.

        ``gemma_norm`` normalizes with ``x * (1 + w)`` (Gemma / Qwen3.5 style)
        from the raw ``weight_``; the ``+ 1`` happens in fp32 inside the kernel.

        When ``emit_bf16=False`` returns ``(fp8, residual_out, scale)``.
        When ``emit_bf16=True`` returns ``(fp8, residual_out, scale, bf16)`` —
        used by GDN-style layers that have both an FP8 projection and a bf16
        gating projection consuming the same normed activation, so they can
        skip the separate per-group quant kernel entirely (see Qwen3.5).
        """
        total_bytes = input_.numel() * input_.element_size()
        K = input_.shape[-1]
        fused_ok = False
        out = res_out = scale_out = bf16_out = None
        if (
            K % group_size == 0
            and K <= 16384
            and total_bytes < 8 * 1024 * 8192
            and self.world_size != 6
            and (prefill_support or total_bytes <= 64 * 1024 * 1024)
        ):
            total_bytes_limit = (
                self._ar_1stage_max_bytes
                if self._ar_1stage_max_bytes >= 0
                else 128 * 1024
            )
            use_1stage = (
                self._ar_1stage_override
                if self._ar_1stage_override is not None
                else (total_bytes <= total_bytes_limit)
            )
            try:
                result = self.ca_comm.custom_fused_ar_rms_per_group_quant(
                    input_,
                    res_inp_,
                    weight_,
                    eps,
                    group_size,
                    use_1stage,
                    emit_bf16=emit_bf16,
                    transpose_scale=transpose_scale,
                    gemma_norm=gemma_norm,
                )
                if result is not None:
                    if emit_bf16:
                        out, res_out, scale_out, bf16_out = result
                    else:
                        out, res_out, scale_out = result
                    fused_ok = True
            except Exception:  # noqa: BLE001,S110
                pass
        if not fused_ok:
            out_, res_out = self.fused_allreduce_rmsnorm(
                input_, res_inp_, weight_, eps, prefill_support, gemma_norm=gemma_norm
            )
            hip_quant = get_hip_quant(QuantType.per_1x128)
            # The fused path and the registered op's fake return the per-group
            # scale in column-major (1, M) layout (stride (1, M)) when
            # transpose_scale=True. per_group_quant_hip cannot produce that
            # stride directly (with transpose_scale=True it returns a contiguous
            # (M, num_groups) buffer with SHUFFLED bytes -- a different physical
            # arrangement). So compute the plain row-major scale and, when
            # transpose_scale is requested, copy its values into a genuinely
            # column-major (1, M)-strided tensor so the runtime stride/values
            # match the fake (otherwise torch.compile's assert_size_stride fails
            # or the GEMM reads the wrong layout).
            out, scale_row = hip_quant(out_, quant_dtype=fp8, transpose_scale=False)
            if transpose_scale:
                M, num_groups = scale_row.shape
                scale_out = torch.empty(
                    (num_groups, M), dtype=scale_row.dtype, device=scale_row.device
                ).transpose(0, 1)
                scale_out.copy_(scale_row)
            else:
                scale_out = scale_row
            if emit_bf16:
                bf16_out = out_
        assert out is not None
        assert res_out is not None
        assert scale_out is not None
        if emit_bf16:
            assert bf16_out is not None
            return out, res_out, scale_out, bf16_out
        return out, res_out, scale_out

    def fused_qknorm_allreduce(
        self,
        qkv_in,
        q_w,
        k_w,
        eps,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_out, k_out, v_out = self.ca_comm.custom_fused_qknorm_ar(qkv_in, q_w, k_w, eps)
        assert q_out is not None
        assert k_out is not None
        assert v_out is not None
        return q_out, k_out, v_out

    def fused_qknorm_allreduce_rope(
        self,
        qkv_in,
        q_w,
        k_w,
        cos_sin_cache,
        position_ids,
        head_dim,
        rotary_dim,
        eps,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_out, k_out, v_out = self.ca_comm.custom_fused_qknorm_ar_rope(
            qkv_in,
            q_w,
            k_w,
            cos_sin_cache,
            position_ids,
            head_dim,
            rotary_dim,
            eps,
        )
        assert q_out is not None
        assert k_out is not None
        assert v_out is not None
        return q_out, k_out, v_out

    def fused_allreduce_rmsnorm_mxfp4_quant(
        self,
        input_,
        res_inp_,
        weight_,
        eps,
        prefill_support: bool = False,
        emit_bf16: bool = False,
        gemma_norm: bool = False,
        hadamard_rotate: bool = False,
    ):
        """Fused AR+RMSNorm with an MXFP4 quantization epilogue when supported.

        Selects the 1-stage decode-shape kernel when the shape qualifies,
        otherwise the 2-stage kernel for larger shapes that still fit in the
        512 KiB shared-memory reduce-scatter budget. Falls back to fused
        AR+RMSNorm + ``dynamic_mxfp4_quant`` for any shape neither kernel
        supports.

        ``AITER_AR_1STAGE``:
            * ``"1"``  -> only attempt the 1-stage kernel
            * ``"0"``  -> only attempt the 2-stage kernel
            * unset    -> auto: prefer 1-stage when eligible, else 2-stage
        """
        total_bytes = input_.numel() * input_.element_size()
        K = input_.shape[-1]
        token_num = input_.numel() // K
        element_size = input_.element_size()
        pack_size = 16 // element_size if element_size > 0 else 0
        block_size = K // pack_size if pack_size > 0 else 0

        # 1-stage gate: direct decode shapes only (matches kernel constraints).
        use_direct_mxfp4 = (
            token_num <= 4
            or (K <= 4096 and token_num <= 32)
            or (K <= 6144 and token_num <= 16)
            or (K == 8192 and token_num <= 8)
        )
        override = self._ar_1stage_override
        can_1stage = (
            override is not False
            and K % 32 == 0
            and K <= 16384
            and token_num <= 80
            and use_direct_mxfp4
        )

        # 2-stage gate: larger prefill shapes that still fit the 512 KiB
        # shared-memory reduce-scatter budget and split evenly across ranks.
        can_2stage = (
            override is not True
            and K % 32 == 0
            and pack_size > 0
            and K <= 8192
            and block_size % self.world_size == 0
            and (not emit_bf16 or block_size % 32 == 0)
            and total_bytes <= 512 * 1024
        )
        if override is None:
            prefer_2stage = (
                can_2stage and self.world_size == 8 and token_num >= 16 and K <= 6144
            )
            if prefer_2stage:
                can_1stage = False

        out_fp4 = res_out = scale_out = bf16_out = None
        ca_comm = self.ca_comm
        use_kernel = (
            ca_comm is not None
            and not ca_comm.disabled
            and ca_comm.has_old_arch_fused_kernels
            and ca_comm.should_custom_ar(input_, prefill_support)
            and self.world_size != 6
            and (prefill_support or total_bytes <= 64 * 1024 * 1024)
            and (can_1stage or can_2stage)
        )
        if use_kernel:
            _route(
                "fused_allreduce_rmsnorm_mxfp4_quant",
                "custom_fused_ar_rms_mxfp4_quant",
                input_,
                gemma_norm,
            )
            result = ca_comm.custom_fused_ar_rms_mxfp4_quant(
                input_,
                res_inp_,
                weight_,
                eps,
                use_1stage=can_1stage,
                emit_bf16=emit_bf16,
                gemma_norm=gemma_norm,
                hadamard_rotate=hadamard_rotate,
            )
            assert result is not None
            if emit_bf16:
                out_fp4, res_out, scale_out, bf16_out = result
            else:
                out_fp4, res_out, scale_out = result
        else:
            normed, res_out = self.fused_allreduce_rmsnorm(
                input_, res_inp_, weight_, eps, prefill_support, gemma_norm=gemma_norm
            )
            if hadamard_rotate:
                from aiter.ops.quant import per_1x32_f4_quant_hip

                out_fp4, scale_out = per_1x32_f4_quant_hip(normed, hadamard_rotate=True)
            else:
                from aiter.ops.triton.quant import dynamic_mxfp4_quant

                out_fp4, scale_out = dynamic_mxfp4_quant(normed)
            if emit_bf16:
                bf16_out = normed
        assert out_fp4 is not None
        assert res_out is not None
        assert scale_out is not None
        if emit_bf16:
            assert bf16_out is not None
            return out_fp4, res_out, scale_out, bf16_out
        return out_fp4, res_out, scale_out

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        if dim < 0:
            dim += input_.dim()
        input_size = input_.size()
        world_size = self.world_size

        is_last_dim = dim == input_.dim() - 1
        ca_comm = self.ca_comm
        if (
            ca_comm is not None
            and not ca_comm.disabled
            and ca_comm.should_custom_ag(input_)
            and (
                dim == 0
                or (is_last_dim and input_size[-1] * input_.element_size() % 16 == 0)
            )
        ):
            out = ca_comm.custom_all_gather(input_, dim)
            assert out is not None
            return out

        pynccl_comm = self.pynccl_comm
        if pynccl_comm is not None and not pynccl_comm.disabled:
            output_size = (input_size[0] * world_size,) + input_size[1:]
            output_tensor = torch.empty(
                output_size, dtype=input_.dtype, device=input_.device
            )
            pynccl_comm.all_gather(output_tensor, input_)
            output_tensor = output_tensor.reshape((world_size,) + input_size)
            output_tensor = output_tensor.movedim(0, dim)
            output_tensor = output_tensor.reshape(
                input_size[:dim]
                + (world_size * input_size[dim],)
                + input_size[dim + 1 :]
            )
            return output_tensor

        # fall back to the default all-gather using PyTorch
        output_tensor = torch.empty(
            (world_size,) + input_size, dtype=input_.dtype, device=input_.device
        )
        torch.distributed.all_gather_into_tensor(
            output_tensor, input_, group=self.device_group
        )
        output_tensor = output_tensor.movedim(0, dim)
        output_tensor = output_tensor.reshape(
            input_size[:dim] + (world_size * input_size[dim],) + input_size[dim + 1 :]
        )
        return output_tensor

    def reduce_scatter(
        self, input_: torch.Tensor, output_: torch.Tensor, dim: int = -1
    ):
        world_size = self.world_size
        ca_comm = self.ca_comm
        # Custom kernel supports scatter on first/last/mid dims; gate via
        # should_custom_rs which also rejects first-dim-non-vectorizable
        # shapes (no naive fallback exists for that case, see C++ dispatch).
        if (
            ca_comm is not None
            and not ca_comm.disabled
            and ca_comm.should_custom_rs(input_, dim)
        ):
            ca_comm.custom_reduce_scatter(input_, output_, dim)
        else:
            pynccl_comm = self.pynccl_comm
            assert pynccl_comm is not None
            if dim < 0:
                # Convert negative dim to positive.
                dim += input_.dim()

            # pynccl scatters axis 0, so bring the scattered axis there first.
            # NOTE: this must be movedim(dim, 0) -- movedim(0, dim) moves the
            # wrong axis for dim >= 2 (it only happens to coincide when dim == 1
            # for a 3-D tensor). contiguous() is required or the collective reads
            # a wrong layout.
            input_tensor = input_.movedim(dim, 0).contiguous()

            assert input_tensor.shape[0] % world_size == 0
            chunk_size = input_tensor.shape[0] // world_size
            tmp_shape = (chunk_size,) + input_tensor.shape[1:]
            # pynccl writes the scattered result with the split axis at 0, so it
            # needs its own [chunk, ...] buffer -- output_ has the caller's layout
            # ([..., dim/world_size, ...]) and a different element order. Writing
            # straight into output_ (as the old code's discarded reshape/movedim
            # did) produced a transposed, garbage result.
            tmp = torch.empty(
                tmp_shape, dtype=input_tensor.dtype, device=input_tensor.device
            )
            pynccl_comm.reduce_scatter(tmp, input_tensor)

            # Move the split axis back to `dim` and copy into the caller's
            # pre-allocated output_ (element-wise copy handles the permuted,
            # non-contiguous view).
            output_.copy_(tmp.movedim(0, dim))

    def reduce_scatterv(
        self, input_: torch.Tensor, dim: int = -1, sizes: list[int] | None = None
    ):
        world_size = self.world_size
        pynccl_comm = self.pynccl_comm
        assert pynccl_comm is not None
        if dim < 0:
            # Convert negative dim to positive.
            dim += input_.dim()

        # Bring the scattered axis to 0 for the collective. Must be
        # movedim(dim, 0), not movedim(0, dim) -- the latter moves the wrong axis
        # for dim >= 2 (it only coincides at dim == 1 for a 3-D tensor).
        # contiguous() is required or the collective reads a wrong layout.
        input_tensor = input_.movedim(dim, 0).contiguous()

        if sizes is not None:
            assert len(sizes) == world_size
            assert input_tensor.shape[0] == sum(sizes)
            chunk_size = sizes[self.rank_in_group]
        else:
            assert input_tensor.shape[0] % world_size == 0
            chunk_size = input_tensor.shape[0] // world_size
        output_shape = (chunk_size,) + input_tensor.shape[1:]

        output = torch.empty(
            output_shape, dtype=input_tensor.dtype, device=input_tensor.device
        )

        if sizes is not None:
            pynccl_comm.reduce_scatterv(output, input_tensor, sizes=sizes)
        else:
            pynccl_comm.reduce_scatter(output, input_tensor)

        # Reshape before returning
        return output.movedim(0, dim).contiguous()

    def send(self, tensor: torch.Tensor, dst: int | None = None) -> None:
        """Sends a tensor to the destination rank in a blocking way"""
        """NOTE: `dst` is the local rank of the destination rank."""
        if dst is None:
            dst = (self.rank_in_group + 1) % self.world_size

        pynccl_comm = self.pynccl_comm
        if pynccl_comm is not None and not pynccl_comm.disabled:
            pynccl_comm.send(tensor, dst)
        else:
            torch.distributed.send(tensor, self.ranks[dst], self.device_group)

    def recv(
        self, size: torch.Size, dtype: torch.dtype, src: int | None = None
    ) -> torch.Tensor:
        """Receives a tensor from the source rank."""
        """NOTE: `src` is the local rank of the source rank."""
        if src is None:
            src = (self.rank_in_group - 1) % self.world_size

        tensor = torch.empty(size, dtype=dtype, device=self.device)
        pynccl_comm = self.pynccl_comm
        if pynccl_comm is not None and not pynccl_comm.disabled:
            pynccl_comm.recv(tensor, src)
        else:
            torch.distributed.recv(tensor, self.ranks[src], self.device_group)
        return tensor

    def destroy(self):
        if self.pynccl_comm is not None:
            self.pynccl_comm = None
        if self.qr_comm is not None:
            if self._owns_comms:
                self.qr_comm.close()
            self.qr_comm = None
        if self.ca_comm is not None:
            if self._owns_comms:
                self.ca_comm.close()
            self.ca_comm = None
        if self._all2all_manager is not None:
            self._all2all_manager.destroy()
            self._all2all_manager = None
            self._active_all2all_backend = None

    def all_gatherv(
        self,
        input_: torch.Tensor | list[torch.Tensor],
        dim: int = 0,
        sizes: list[int] | None = None,
    ):
        if dim != 0:
            raise NotImplementedError("only dim 0 all-gatherv is supported")
        ca_comm = self.ca_comm
        if ca_comm is not None and not ca_comm.disabled:
            single = isinstance(input_, torch.Tensor)
            outs = ca_comm.custom_all_gatherv(
                [input_] if single else list(input_), sizes
            )
            if outs is not None:
                return outs[0] if single else outs
        world_size = self.world_size
        pynccl_comm = self.pynccl_comm
        assert pynccl_comm is not None and not pynccl_comm.disabled

        # 'sizes' is not needed if all inputs in the same group have the same
        # shape
        if sizes is not None and all(s == sizes[0] for s in sizes):
            sizes = None

        def _all_gather_single(input_: torch.Tensor, sizes: list[int] | None = None):
            input_size = input_.size()
            if sizes is not None:
                assert len(sizes) == world_size
                assert (
                    input_.shape[dim] == sizes[self.rank_in_group]
                ), f"{input_.shape[dim]} != {sizes[self.rank_in_group]}"
                output_size = (sum(sizes),) + input_size[1:]
            else:
                output_size = (input_size[0] * world_size,) + input_size[1:]
            # Allocate output tensor.
            output_tensor = torch.empty(
                output_size, dtype=input_.dtype, device=input_.device
            )
            if sizes is not None:
                pynccl_comm.all_gatherv(output_tensor, input_, sizes=sizes)
            else:
                pynccl_comm.all_gather(output_tensor, input_)
            return output_tensor

        if isinstance(input_, torch.Tensor):
            return _all_gather_single(input_, sizes)

        output_list = []
        pynccl_comm.group_start()
        for inp in input_:
            output_list.append(_all_gather_single(inp, sizes=sizes))
        pynccl_comm.group_end()

        return output_list

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        is_sequence_parallel: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        manager = self.get_or_create_all2all_manager()
        hidden_states, router_logits = manager.dispatch(
            hidden_states, router_logits, is_sequence_parallel
        )
        return hidden_states, router_logits

    def combine(
        self, hidden_states: torch.Tensor, is_sequence_parallel: bool = False
    ) -> torch.Tensor:
        manager = self.get_or_create_all2all_manager()
        hidden_states = manager.combine(hidden_states, is_sequence_parallel)
        return hidden_states


# The AR + norm entry points a MoE layer's output feeds (the next layer's input AR, the final norm's):
# they also write that layer's residual tap, if one was registered (residual output index 1).
CudaCommunicator.fused_allreduce_rmsnorm = _with_residual_tap(CudaCommunicator.fused_allreduce_rmsnorm, 1)
CudaCommunicator.fused_allreduce_rmsnorm_group_quant = _with_residual_tap(
    CudaCommunicator.fused_allreduce_rmsnorm_group_quant, 1
)
