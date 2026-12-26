# SPDX-License-Identifier: MIT
"""MegaMoE across two MI355 nodes (EP16, A4W4 or A8W4).

The public forward methods take BF16 or prequantized input, FP32 routing
weights and INT32 expert IDs. Calls accept up to ``max_tok_per_rank`` rows,
including zero rows. Input records pad unused rows with zero input/weights
and expert ID -1; communication retains its fixed capacity. By default the
returned BF16 output contains only the active input rows.

A forward quantizes input into rail records, then launches Stage1
(dispatch, GEMM1, activation and requantization) and fused Stage2
(GEMM2, node reduction, rail transfer and combine) on one stream. Optional
single-kernel and separate GEMM2/combine paths share the device routines.
Launchers are explicitly compiled once and cached per operator instance.
Device generation/parity state supports CUDA graph replay.

``layout.py`` defines the CCO window shared by both stages; ``gemm.py``
contains GEMM bodies, ``communication.py`` provides device communication,
and ``mega_moe_internode_config.py`` resolves per-shape tune parameters.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import flydsl.compiler as flyc
import torch
import torch.distributed as dist
from flydsl._mlir import ir
from flydsl.utils import env
from typing_extensions import Self

from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight, shuffle_weight_a16w4
from aiter.utility.fp4_utils import e8m0_shuffle

from ..mega_moe.quant import BLOCK as _QUANT_BLOCK
from ..mega_moe.quant import per_1x32_mx_quant
from ..mega_moe_gfx1250.arena import _CCO_VMM_GRANULARITY, _cco_alloc_bytes
from .cco_buffers import CcoBufferPlan, CcoBufferSet
from .layout import (
    MAX_FUSED_MODEL_DIM,
    MAX_FUSED_TOKENS_PER_RANK,
    STAGE1_RAIL_REGIONS,
    STAGE2_RAIL_REGIONS,
    Stage1ArenaLayout,
    Stage2ArenaLayout,
    TwoKernelArenaLayout,
    _align_up,
    validate_fused_weight_addressing,
)
from .mega_moe_internode_config import (
    NUM_QP,
    STAGE2_SDMA_PUT_BYTES,
    STAGE2_SDMA_SEND_ROWS_PER_ROUTE,
    STAGE2_TOKEN_READY,
    lookup_tune,
    select_gemm2_bk,
    select_gemm2_bm,
    select_gemm2_bn,
    select_gemm2_grid,
    select_sdma_chunk_tiles,
    select_stage1_tile,
    select_stage2_sdma,
    select_stage2_waves,
)
from .quant import get_rail_record_quant
from .shared_gemm import HIDDEN as _SF_HIDDEN
from .shared_gemm import INTER as _SF_INTER
from .shared_gemm import SWIGLU_LIMIT as _SF_SWIGLU_LIMIT
from .shared_gemm import SharedFuseLayout, shared_expert_dense, shared_fuse_enabled
from .single_kernel import compile_single_kernel
from .stage1 import WORKER_BLOCKS, compile_stage1
from .stage2 import (
    BM,
    K1_CLAIM_WORDS,
    K1_CTAS_PER_CU,
    SDMA_PLAN_WORDS_MAX,
    peer_table_launcher,
    stage2_scratch_layout,
)

__all__ = ["MegaMoEInternode", "build_window_layout"]

logger = logging.getLogger(__name__)

WORLD_SIZE = 16
GPUS_PER_NODE = 8
# Stage1 tiles are 32 rows; GMM1 groups tile_group of them, GEMM2 reads them
# one at a time.
TILE_M = 32

_COMM_QUANT = {"none": "none", "fp8": "fp8_blockwise_1x32"}
_FP4_DTYPES = (torch.uint8, getattr(torch, "float4_e2m1fn_x2", torch.uint8))

# Parity-planed regions as stage2 kernel1 / kernel2 expect them, in order.
_K1_EPOCH_PLANES = (
    "h1_output_q",
    "h1_output_scale",
    "tile_expert_sorted",
    "num_valid",
    "tile_row_source",
    "tile_row_weight",
)
_K2_PARITY_PLANES = (
    "plane_slot_inbox",
    "node_dest_slot_mask",
    "node_accumulator",
    "remote_partial_rx",
    "node_partial_ready",
    "return_group_ready",
    "return_consumed",
    "plane_slot_arrived",
)


class _CudaArrayView:
    """Minimal ``__cuda_array_interface__`` to wrap a window VA in a tensor."""

    def __init__(self, ptr: int, shape, typestr: str, strides=None):
        self.__cuda_array_interface__ = {
            "data": (int(ptr), False),
            "shape": tuple(shape),
            "typestr": typestr,
            "version": 3,
            "strides": None if strides is None else tuple(strides),
        }


def _window_view(ptr: int, shape, typestr: str, strides=None) -> torch.Tensor:
    """Zero-copy view of window memory; ``strides`` are in bytes."""
    return torch.as_tensor(_CudaArrayView(ptr, shape, typestr, strides), device="cuda")


def build_window_layout(
    *,
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    max_tok_per_rank: int,
    max_recv_routes_per_rank: int | None = None,
    tile_group: int,
    comm_quant: str = "fp8",
    quant: str = "a4w4",
    world_size: int = WORLD_SIZE,
    gpus_per_node: int = GPUS_PER_NODE,
) -> TwoKernelArenaLayout:
    """Stage1 and Stage2 layouts sharing one registered window.

    Stage2 is embedded right after Stage1's RDMA prefix, so every rail
    target sits in the front of the window and does not move with the
    route capacity.
    """
    # Rail row width, as k2 sizes it (RECORD_BYTES): fp8 rows carry e8m0 scales.
    rail_record_bytes = (
        model_dim + model_dim // 32 if comm_quant == "fp8" else 2 * model_dim
    )
    if gpus_per_node <= 0 or world_size % gpus_per_node:
        raise ValueError("world_size must divide into equal GPU nodes")
    source_nodes = world_size // gpus_per_node
    stage2 = Stage2ArenaLayout.create(
        hidden=model_dim,
        topk=topk,
        max_tokens=max_tok_per_rank,
        world_size=world_size,
        gpus_per_node=gpus_per_node,
        source_nodes=source_nodes,
        rail_record_bytes=rail_record_bytes,
    )
    stage1 = Stage1ArenaLayout.create(
        hidden=model_dim,
        inter=inter_dim,
        experts=experts,
        world_size=world_size,
        gpus_per_node=gpus_per_node,
        topk=topk,
        max_tokens=max_tok_per_rank,
        max_recv_routes_per_rank=max_recv_routes_per_rank,
        activation_dtype="fp8" if quant == "a8w4" else "fp4",
        block_m=TILE_M,
        tile_group=tile_group,
        embed_stage2_bytes=int(stage2.total_bytes),
    )
    return TwoKernelArenaLayout.compose(stage1, stage2)


@dataclass(frozen=True)
class _CcoRuntime:
    # None when the caller supplied the Communicator: then this operator owns
    # only its window/memory/dev_comm and must not destroy the communicator.
    context: Any
    communicator: Any
    memory: Any
    window: Any
    dev_comm: Any
    buffers: Any = None
    local_context: Any = None


def _close_cco_resources(
    *, memory=None, window=None, dev_comm=None, context=None, device=None
) -> None:
    """Attempt every release in dependency order and propagate the first error."""
    if context is not None:
        # MORI owns and tracks these resources; its context closes all of them.
        callbacks = [lambda: context.__exit__(None, None, None)]
    else:
        callbacks = [r.close for r in (dev_comm, window, memory) if r is not None]
    if device is not None:
        callbacks.insert(0, lambda: torch.cuda.synchronize(device))
    error = None
    for callback in callbacks:
        try:
            callback()
        except Exception as exc:
            logger.exception("MegaMoEInternode resource cleanup failed")
            if error is None:
                error = exc
    if error is not None:
        raise error


class MegaMoEInternode:
    """Fused dispatch, GEMM1, GEMM2 and combine over two nodes (EP16).

    One in-flight forward per instance, on one stream, as with MegaMoEV2.
    The instance must outlive any CUDA graphs that capture its forwards.
    Captured weights are retained until :meth:`close`. Callers keep input and
    routing tensors alive while asynchronous execution or a captured graph uses them.
    ``rank`` is the global EP rank; tensors are allocated on the current CUDA
    device.  ``torch.distributed`` must be initialized (it carries the CCO
    unique id when no ``communicator`` is given).

    Deployment environment: set these before constructing the operator or
    a caller-supplied CCO communicator. The values below are examples from
    the tested Ionic cluster. Configure socket interfaces, NIC type, RDMA
    device names and GID index for the actual environment on each node::

        export GLOO_SOCKET_IFNAME=enp193s0f1np1
        export MORI_SOCKET_IFNAME=enp193s0f1np1
        export MORI_DEVICE_NIC=ionic
        export MORI_RDMA_DEVICES='^rocep193s0f0,rocep193s0f1'
        export MORI_IB_GID_INDEX=1
        export MORI_ENABLE_SDMA=1

    ``GLOO_SOCKET_IFNAME`` applies when the application uses Gloo for its
    process group. The ``^`` RDMA device list excludes the named front-end
    HCAs; select the back-end devices matching the GPU-to-rail topology.
    ``MORI_ENABLE_SDMA=1`` enables CCO SDMA resources. The paired tune table
    and built-in rules still select the xGMI/SDMA path for each capacity.
    Set it before CCO initialization, including an externally created
    communicator; changing it before a later forward does not add queues.

    ``CCO_UNCACHED_WINDOW`` (default ``1``): the kernels treat the CCO window
    as uncached and synchronize through it with L1-only acquires and
    store-drain releases. This needs at least HIP runtime 7.14: earlier
    runtimes place uncached VMM allocations in the cached pool (MORI known
    issue 3). Beyond that, it also depends on the host's amdgpu driver, and
    neither this operator nor ``mori.cco.window_uncached()`` (which checks
    only the HIP runtime version) can verify it. With an older runtime, or if
    forward hangs or returns wrong output on a host, set
    ``CCO_UNCACHED_WINDOW=0`` before this package is imported: the kernels
    then use system-scope fences. MORI reads the same
    variable. See MORI's known issues 3 and 6
    (https://github.com/ROCm/mori/blob/main/.claude/skills/known-issues/SKILL.md).

    Optional: ``FLYDSL_RUNTIME_ENABLE_CACHE=1`` enables the compilation cache.
    ``AITER_CONFIG_MEGAMOE_INTERNODE`` overrides the paired tune CSV; without
    it, the operator loads ``aiter/configs/mega_moe_internode_tuned.csv``.
    Internal features use constructor arguments, tuning or built-in rules. The
    one exception is the fused shared expert's emergency off switch
    ``AITER_MEGAMOE_INTERNODE_SHARED_FUSE`` (default ``1``; see
    ``fuse_shared_expert`` below), which only selects kernels.
    The CCO path sizes its own memory from the configured capacity and does
    not require ``MORI_SHMEM_HEAP_SIZE`` or dispatch/combine environment flags.

    Extra keyword arguments beyond MegaMoEV2's:

    * ``act``: ``"silu"`` (default; ``swiglu_limit`` > 0 clamps it) or ``"situv2"``;
    * ``situ_beta`` / ``situ_linear_beta``: positive SiTUv2 gate/up saturation
      coefficients, both defaulting to 1;
    * ``comm_quant``: ``"fp8"`` (default) quantizes both local and remote
      node partials to FP8 with 1x32 E8M0 scales; only the remote partial
      crosses the rail. Both are decoded before the final addition, so
      source-node-only routes also incur this rounding. ``"none"`` keeps
      both node partials in BF16. Independently, intra-node SDMA quantizes
      per-route GEMM2 rows before node reduction, for both source planes by default;
    * ``max_tok_per_rank``: a power-of-two transport capacity in [1, 16384],
      shared by all ranks. Actual input row counts may differ across ranks
      and need not be powers of two;
    * ``communicator``: a ``mori.cco`` Communicator owned by the caller
      (default: create one per instance);
    * ``max_recv_routes_per_rank``: receive capacity in routes per rank. It
      takes priority when given; the default is the worst case
      ``world_size * max_tok_per_rank * topk`` (every route of every token
      lands on one rank), which is always safe. A smaller value saves window
      memory; a forward that exceeds it fails with an asynchronous assertion.
      Above ``max_tok_per_rank`` 1024 the rail regions are packed into MRs of
      at most 1 GiB; a capacity whose single region exceeds that is rejected.
    * ``gpus_per_node``: must be 8.

    ``topk_ids`` entries must lie in ``[-1, experts)``; ``-1`` marks an
    unused slot.  Other values are not checked and their routes are dropped.

    Weights are contiguous byte-sized tensors (FP4x2 or uint8 payload, E8M0
    or uint8 scales) in the preshuffled layouts; only their device, element
    size, contiguity and total bytes are checked.

    ``forward`` returns a view of an operator-owned buffer that the next
    forward overwrites; copy it to keep it.  Forwards of one instance must be
    issued on one stream (they share the records and the window), on the
    device the operator was constructed on.

    ``fuse_shared_expert`` (default ``False``): also compile the ``_sf`` variant of
    the kernel, which runs a DeepSeek-V4.1-Flash FP8 shared expert inside the
    launch when a forward passes ``shared_fuse`` (see :meth:`forward`) and returns
    ``routed + shared``. It allocates one operator buffer for the shared expert's
    intermediate (MXFP8 ``[mtpr, 2304]``), its output ``S`` (BF16 ``[mtpr, 5120]``)
    and its work counters. Only the validated configuration is accepted, else
    ``NotImplementedError``: ``model_dim`` 5120, ``inter_dim`` 2304, ``topk`` 6,
    ``quant="a8w4"``, ``act="silu"`` with ``swiglu_limit`` 10, ``comm_quant="fp8"``,
    ``world_size`` 16 (two nodes of 8 GPUs) and ``max_tok_per_rank`` <= 2048. Pass
    the same value on every rank, like the other constructor arguments (the
    configuration validated). The shared expert works on each rank's own rows
    only: the ``_sf`` kernel adds local work and local counters but keeps the
    dispatch / combine protocol, its generation and its cross-rank counters, so
    in one forward some ranks may pass ``shared_fuse`` and others not. With the
    flag off (or ``shared_fuse=None``) the launched kernel, its name and its
    output are those of the operator without the flag. ``shared_fuse`` is chosen
    per forward: on two nodes of MI355X the fused shared expert paid off against
    the routed forward plus the separate shared expert at 128..512 rows per rank
    (384 rows: about 33 us less per layer), but cost more at <= 64 rows and was
    routing-dependent at >= 1024 rows. Pass it where it pays off and run the shared
    expert separately elsewhere.

    ``AITER_MEGAMOE_INTERNODE_SHARED_FUSE`` (default ``"1"``; ``"0"`` turns the
    fusion off), as MegaMoEV2's ``AITER_MEGA_SHARED_IN``: read on every forward
    that passes ``shared_fuse``. ``"0"`` launches the plain kernel and then runs
    the shared expert as separate launches on the same stream (AITER's MXFP8 GEMM
    forced to an unsplit-K kernel, the activation and MXFP8 quant in torch, a BF16
    add into the routed rows): the same return value, byte for byte, more launches
    and slower. Under CUDA graphs the value at capture time is what the graph
    keeps. It selects kernels and changes none; without ``fuse_shared_expert`` it
    has no effect, and ranks may differ in it (the plain and the ``_sf`` kernel
    keep the same cross-rank protocol).

    ``mega_scheme`` and ``fanout_masks`` are accepted for MegaMoEV2
    compatibility; the internode dispatch has a single scheme and no fanout
    masks.
    """

    # forward(mask_invalid_slots=...) is accepted like MegaMoEV2's; -1 top-k
    # slots are always skipped here.
    supports_combine_mask = True

    # fmt: off
    def __init__(self, *, rank: int, world_size: int, model_dim: int, inter_dim: int, experts: int,
        topk: int, quant: str, w1: torch.Tensor, w1_scale: torch.Tensor, w2: torch.Tensor,
        w2_scale: torch.Tensor, max_tok_per_rank: int, mega_scheme: str = "fixedslot",
        swiglu_limit: float = 0.0, fanout_masks: tuple[int, ...] = (),
        comm_quant: str = "fp8", communicator=None, max_recv_routes_per_rank: int | None = None,
        act: str = "silu", situ_beta: float = 1.0, situ_linear_beta: float = 1.0,
        gpus_per_node: int = GPUS_PER_NODE, fuse_shared_expert: bool = False):
    # fmt: on
        if mega_scheme != "fixedslot":
            raise ValueError("mega_scheme must be 'fixedslot'")
        activation = str(act)
        from aiter.jit.utils.chip_info import get_gfx_runtime

        arch = str(get_gfx_runtime() or "")
        if not arch.startswith("gfx95"):
            raise RuntimeError(f"MegaMoEInternode requires CDNA4 (gfx95x), got {arch or 'unknown'}")
        self._validate_args(
            rank=rank, world_size=world_size, gpus_per_node=gpus_per_node,
            model_dim=model_dim, inter_dim=inter_dim,
            experts=experts, topk=topk, quant=quant, max_tok_per_rank=max_tok_per_rank,
            swiglu_limit=swiglu_limit, fanout_masks=fanout_masks, activation=activation,
            comm_quant=comm_quant,
            max_recv_routes_per_rank=max_recv_routes_per_rank,
            situ_beta=situ_beta, situ_linear_beta=situ_linear_beta,
        )
        self._fuse_shared = bool(fuse_shared_expert)
        if self._fuse_shared:
            self._validate_shared_fuse(
                world_size=world_size, gpus_per_node=gpus_per_node, model_dim=model_dim,
                inter_dim=inter_dim, topk=topk, quant=quant, max_tok_per_rank=max_tok_per_rank,
                activation=activation, swiglu_limit=swiglu_limit, comm_quant=comm_quant)
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized before MegaMoEInternode")
        if dist.get_world_size() != int(world_size) or dist.get_rank() != int(rank):
            raise ValueError("rank/world_size must match the initialized process group")

        self.rank = int(rank)
        self.world_size = int(world_size)
        self.gpus_per_node = int(gpus_per_node)
        self.model_dim = int(model_dim)
        self.inter_dim = int(inter_dim)
        self.experts = int(experts)
        self.epr = self.experts // self.world_size
        self.topk = int(topk)
        self.mtpr = int(max_tok_per_rank)
        self.swiglu_limit = float(swiglu_limit)
        self.activation = str(activation)
        self.act = self.activation
        self.situ_beta = float(situ_beta)
        self.situ_linear_beta = float(situ_linear_beta)
        self.quant = str(quant).lower()
        self._activation_dtype = "fp8" if self.quant == "a8w4" else "fp4"
        self.comm_quant = str(comm_quant)
        self.max_recv_routes_per_rank = (
            None if max_recv_routes_per_rank is None else int(max_recv_routes_per_rank)
        )
        self.device = torch.device("cuda", torch.cuda.current_device())
        self._graph_weights: dict[int, torch.Tensor] = {}
        device_cus = torch.cuda.get_device_properties(self.device).multi_processor_count
        self._device_cus = device_cus
        # The software grid barriers of the persistent kernels need every CTA
        # resident; one CTA per CU is the conservative prerequisite.
        if device_cus < WORKER_BLOCKS:
            raise RuntimeError(f"persistent kernels need {WORKER_BLOCKS} CUs, got {device_cus}")

        self._check_weight_bytes(w1, w1_scale, w2, w2_scale)
        self._w1 = _as_bytes(w1)
        self._w1_scale = _as_bytes(w1_scale)
        self._w2 = _as_bytes(w2)
        self._w2_scale = _as_bytes(w2_scale)

        self._s1_tile, self.layout, self.buffer_plan = self._window_plan(
            world_size=self.world_size, gpus_per_node=self.gpus_per_node,
            model_dim=self.model_dim, inter_dim=self.inter_dim, experts=self.experts,
            topk=self.topk, quant=self.quant, max_tok_per_rank=self.mtpr,
            comm_quant=self.comm_quant,
            max_recv_routes_per_rank=self.max_recv_routes_per_rank,
        )
        self.buffer_layout = "separate" if self.buffer_plan is not None else "legacy"
        # Tune-table lookups are keyed by GEMM rows = mtpr * topk, as in the
        # fused_moe tune tables.
        rows = self.mtpr * self.topk
        s2_tuned = self._lookup_tune(rows)
        self._gemm2_bn, _ = select_gemm2_bn(s2_tuned or None)
        gemm2_cu, _ = select_gemm2_grid(s2_tuned or None)
        self._gemm2_cu = gemm2_cu or WORKER_BLOCKS
        remote_first = bool(self._s1_tile["split_local"])
        # SDMA needs the remote-first fused kernel.
        self._stage2_sdma = bool(
            select_stage2_sdma(self.mtpr, s2_tuned or None)[0] and remote_first)
        # GEMM2 M tile (fused remote-first stage2 only; 32 elsewhere).
        self._s2_tuned = s2_tuned or None
        self._gemm2_bm, _ = select_gemm2_bm(
            self._s2_tuned, tile_group=int(self._s1_tile["tile_group"]),
            remote_first=remote_first, sdma=self._stage2_sdma)
        self._gemm2_bk, _ = select_gemm2_bk(self._s2_tuned)
        # Without a table row: one chunk per rail queue.
        # Capped at 512 (the TPR 4096 value): k2 unrolls one ready store per chunk
        # token, so mtpr > 4096 adds chunks instead of widening them.
        self._chunk_tokens = int(s2_tuned.get(
            "return_chunk_tokens", max(4, min(512, self.mtpr // NUM_QP))))

        self._buffer_regions = (
            tuple((r.stage, r.name, i) for i, r in enumerate(self.buffer_plan.regions))
            if self.buffer_plan is not None else ()
        )
        self._s2_waves = select_stage2_waves(self.model_dim // self._gemm2_bn)
        # Stage1 and Stage2 run in one kernel: Stage2 can post while Stage1
        # still retires its rail credits. Caller-ordered flushes require
        # independent QP contexts.
        self._stage2_context_base = NUM_QP
        self._gda_context_count = NUM_QP + self._stage2_context_base
        self._runtime: _CcoRuntime | None = None
        self._closed = False
        try:
            self._runtime = (
                self._initialize_separate_cco_runtime(communicator)
                if self.buffer_plan is not None else self._initialize_cco_runtime(communicator)
            )
            buffers = self._runtime.buffers
            self._transport_compile = (
                {"lsa_peer_base": buffers.lsa_peer_base,
                 "gda_peer_stride": buffers.gda_peer_stride,
                 "gda_peer_lane": buffers.gda_peer_lane,
                 "gda_physical_width": buffers.gda_physical_width}
                if buffers is not None and buffers.gda_peer_stride != 1 else {}
            )
            self._output = torch.empty(
                (self.mtpr, self.model_dim), dtype=torch.bfloat16, device=self.device)
            self._sf_layout = SharedFuseLayout(self.mtpr) if self._fuse_shared else None
            # h1 | h1 scales | work counters | S (shared_gemm.SharedFuseLayout); the
            # kernel clears the counters at the start of every launch.
            self._sf_buf = (
                torch.zeros(self._sf_layout.nbytes, dtype=torch.uint8, device=self.device)
                if self._fuse_shared else None
            )
            self._init_input_records()
            # One kernel for Stage1 + fused Stage2 when both run 8-wave CTAs;
            # Stage1 then publishes per-group GMM1 completion for GEMM2.
            self._stage1 = compile_stage1(
                self.layout.stage1, self.layout.stage2,
                rank=self.rank,
                stage2_window_offset=self.layout.stage2_offset,
                fanout_ctas_per_dest=int(self._s1_tile["fanout_ctas_per_dest"]),
                split_local=bool(self._s1_tile["split_local"]),
                activation=self.activation,
                swiglu_limit=(self.swiglu_limit or None),
                situ_beta=self.situ_beta,
                situ_linear_beta=self.situ_linear_beta,
                group_ready=True,
                buffer_regions=self._buffer_regions,
                **self._transport_compile,
            )
            self.stage1_kernel_name = self._stage1.kernel_name
            self._init_stage2()
            self._init_launchers()
            # Constructor-time clears and compiles must be complete everywhere
            # before the first generation can receive remote writes.
            torch.cuda.synchronize(self.device)
            self._runtime.communicator.barrier()
        except Exception:
            try:
                self.close()
            except Exception:
                logger.exception("MegaMoEInternode cleanup failed after initialization error")
            raise
    # construction

    @classmethod
    def required_vmm_bytes(cls, *, world_size: int, model_dim: int, inter_dim: int, experts: int,
                           topk: int, quant: str, max_tok_per_rank: int, comm_quant: str = "fp8",
                           max_recv_routes_per_rank: int | None = None,
                           gpus_per_node: int = GPUS_PER_NODE) -> int:
        """The per-rank cco VMM (``per_rank_vmm``) this operator takes from a
        caller's ``communicator``, so one can be sized before construction.

        Its windows on that communicator, rounded as ccoMemAlloc rounds them
        (above TPR 1024 only the rail windows), plus the DevComm it creates
        there. Above TPR 1024 the node-local window is on a communicator the
        operator creates and owns, which this does not count.
        """
        cls._validate_args(
            rank=0, world_size=world_size, gpus_per_node=gpus_per_node,
            model_dim=model_dim, inter_dim=inter_dim, experts=experts, topk=topk,
            quant=quant, max_tok_per_rank=max_tok_per_rank, swiglu_limit=0.0,
            fanout_masks=(), activation="silu", comm_quant=comm_quant,
            max_recv_routes_per_rank=max_recv_routes_per_rank,
        )
        _, layout, plan = cls._window_plan(
            world_size=int(world_size), gpus_per_node=int(gpus_per_node),
            model_dim=int(model_dim), inter_dim=int(inter_dim), experts=int(experts),
            topk=int(topk), quant=str(quant).lower(), max_tok_per_rank=int(max_tok_per_rank),
            comm_quant=str(comm_quant), max_recv_routes_per_rank=max_recv_routes_per_rank,
        )
        sizes = (
            [layout.total_bytes] if plan is None
            else [w.allocation_bytes for w in plan.windows if w.cco and w.rdma_register]
        )
        return sum(_cco_alloc_bytes(n, _CCO_VMM_GRANULARITY) for n in sizes) + _CCO_VMM_GRANULARITY

    @staticmethod
    def _window_plan(*, world_size, gpus_per_node, model_dim, inter_dim, experts, topk, quant,
                     max_tok_per_rank, comm_quant, max_recv_routes_per_rank):
        """The Stage1 tile, window layout and buffer plan (None for one window)
        this shape allocates."""
        s1_tile = select_stage1_tile(
            token=max_tok_per_rank * topk, model_dim=model_dim, inter_dim=inter_dim,
            expert=experts // world_size, topk=topk, quant=quant,
            world_size=world_size, gpus_per_node=gpus_per_node,
        )
        layout = build_window_layout(
            model_dim=model_dim, inter_dim=inter_dim, experts=experts, topk=topk,
            max_tok_per_rank=max_tok_per_rank,
            max_recv_routes_per_rank=max_recv_routes_per_rank,
            tile_group=s1_tile["tile_group"], comm_quant=comm_quant, quant=quant,
            world_size=world_size, gpus_per_node=gpus_per_node,
        )
        # Above TPR 1024 the rail regions go into bounded (<= 1 GiB) MRs and
        # node-local payload into its own window; one window is faster below.
        plan = (
            CcoBufferPlan.create(layout.stage1, layout.stage2)
            if max_tok_per_rank > 1024 else None
        )
        return s1_tile, layout, plan

    @staticmethod
    def _validate_args(*, rank, world_size, gpus_per_node, model_dim, inter_dim, experts, topk, quant,
                       max_tok_per_rank, swiglu_limit, fanout_masks, activation, comm_quant,
                       max_recv_routes_per_rank=None,
                       situ_beta=1.0, situ_linear_beta=1.0) -> None:
        if str(quant).lower() not in ("a4w4", "a8w4"):
            raise ValueError("MegaMoEInternode supports quant=a4w4 or a8w4")
        if int(gpus_per_node) != 8:
            raise ValueError("gpus_per_node must be 8")
        if int(world_size) % 8 or int(world_size) // 8 not in (2, 4, 8):
            raise NotImplementedError("operator forward supports 2, 4 or 8 nodes of 8 GPUs")
        if not 0 <= int(rank) < int(world_size):
            raise ValueError("rank is outside world_size")
        if not 1024 <= int(model_dim) <= MAX_FUSED_MODEL_DIM or int(model_dim) % 512:
            raise ValueError(f"model_dim must be in [1024, {MAX_FUSED_MODEL_DIM}] and divisible by 512")
        if int(inter_dim) <= 0 or int(inter_dim) % 256:
            raise ValueError("inter_dim must be positive and divisible by 256")
        if int(experts) <= 0 or int(experts) % int(world_size):
            raise ValueError("experts must be positive and divisible by world_size")
        validate_fused_weight_addressing(
            hidden=model_dim, inter=inter_dim, experts=experts, world_size=world_size)
        if not 1 <= int(topk) <= 16:
            raise ValueError("topk must be in [1, 16]")
        if not 1 <= int(max_tok_per_rank) <= MAX_FUSED_TOKENS_PER_RANK:
            raise ValueError(f"max_tok_per_rank must be in [1, {MAX_FUSED_TOKENS_PER_RANK}]")
        # Stage2 decodes source IDs with shifts and masks based on this capacity.
        if int(max_tok_per_rank) & (int(max_tok_per_rank) - 1):
            raise ValueError("max_tok_per_rank must be a power of two")
        # Worst case: every route of every token lands on this rank.
        theoretical_routes = int(world_size) * int(max_tok_per_rank) * int(topk)
        if max_recv_routes_per_rank is not None and not 1 <= int(max_recv_routes_per_rank) <= theoretical_routes:
            raise ValueError(
                f"max_recv_routes_per_rank must be in [1, {theoretical_routes}]"
            )
        # Stage2 addresses one inbox plane with a 32-bit buffer resource.
        if int(max_tok_per_rank) * int(topk) * int(model_dim) * 2 >= 1 << 31:
            raise ValueError("max_tok_per_rank * topk * model_dim * 2 must be below 2**31")
        if str(activation) not in ("silu", "situv2"):
            raise ValueError("activation must be 'silu' or 'situv2'")
        if str(activation) == "situv2" and any(
            not math.isfinite(float(v)) or float(v) <= 0
            for v in (situ_beta, situ_linear_beta)
        ):
            raise ValueError("situv2 requires finite positive situ_beta / situ_linear_beta")
        # 0.0 = no clamp; > 0 only applies to silu (DSV4: gate <= L, -L <= up <= L).
        if not math.isfinite(float(swiglu_limit)):
            raise ValueError("swiglu_limit must be finite")
        if float(swiglu_limit) != 0.0 and (str(activation) != "silu" or float(swiglu_limit) < 0):
            raise ValueError("swiglu_limit must be 0.0, or positive with silu")
        if tuple(fanout_masks):
            raise ValueError("fanout_masks are not supported by the internode dispatch")
        if str(comm_quant) not in _COMM_QUANT:
            raise ValueError(f"comm_quant must be one of {sorted(_COMM_QUANT)}, got {comm_quant!r}")

    @staticmethod
    def _validate_shared_fuse(*, world_size, gpus_per_node, model_dim, inter_dim, topk, quant,
                              max_tok_per_rank, activation, swiglu_limit, comm_quant) -> None:
        """The configuration the fused shared expert was validated on."""
        got = {
            "model_dim": int(model_dim), "inter_dim": int(inter_dim), "topk": int(topk),
            "quant": str(quant).lower(), "act": str(activation),
            "swiglu_limit": float(swiglu_limit), "comm_quant": str(comm_quant),
            "world_size": int(world_size), "gpus_per_node": int(gpus_per_node),
        }
        want = {
            "model_dim": _SF_HIDDEN, "inter_dim": _SF_INTER, "topk": 6, "quant": "a8w4",
            "act": "silu", "swiglu_limit": _SF_SWIGLU_LIMIT, "comm_quant": "fp8",
            "world_size": 16, "gpus_per_node": 8,
        }
        bad = [f"{k}={got[k]!r} (want {want[k]!r})" for k in want if got[k] != want[k]]
        if int(max_tok_per_rank) > 2048:
            bad.append(f"max_tok_per_rank={int(max_tok_per_rank)} (want <= 2048)")
        if bad:
            raise NotImplementedError(
                "fuse_shared_expert supports only the DeepSeek-V4.1-Flash EP16 configuration: "
                + ", ".join(bad))

    @staticmethod
    def prepare_weights(w1, w1_scale, w2, w2_scale):
        """Lay raw MXFP4 expert weights out for this operator.

        ``w1`` [E, 2 * inter_dim, model_dim // 2] (gate rows, then up rows) and
        ``w2`` [E, model_dim, inter_dim // 2] are packed FP4; their E8M0
        scales are per 1x32 along K, [E, rows, K // 32] or [E * rows, K // 32].
        Returns ``(w1, w1_scale, w2, w2_scale)`` for the constructor or
        :meth:`bind_weights`; A4W4 and A8W4 take the same weights."""
        experts = w1.shape[0]
        return (
            shuffle_weight(w1, layout=(16, 16)),
            e8m0_shuffle(w1_scale.reshape(-1, w1_scale.shape[-1])),
            shuffle_weight_a16w4(w2, 16, False),
            shuffle_scale_a16w4(
                w2_scale.reshape(-1, w2_scale.shape[-1]), experts, False
            ),
        )

    def bind_weights(self, w1, w1_scale, w2, w2_scale) -> None:
        """Point the next forwards at another layer's weights (same layouts as
        the constructor).  One instance serves every shape-identical MoE layer;
        the kernels read the weight addresses as runtime arguments, so a CUDA
        graph captured after this call keeps that layer's addresses. Captured
        weights stay alive until close.
        Callers must order weight preparation before the forward's stream."""
        if self._closed:
            raise RuntimeError("MegaMoEInternode is closed")
        self._check_weight_bytes(w1, w1_scale, w2, w2_scale)
        weights = tuple(_as_bytes(t) for t in (w1, w1_scale, w2, w2_scale))
        self._w1, self._w1_scale, self._w2, self._w2_scale = weights
        self._k1_ptrs["arg_bq"] = self._w2.data_ptr()
        self._k1_ptrs["arg_bscale"] = self._w2_scale.data_ptr()

    def _check_weight_bytes(self, w1, w1_scale, w2, w2_scale) -> None:
        for name, tensor in (("w1", w1), ("w1_scale", w1_scale), ("w2", w2), ("w2_scale", w2_scale)):
            if tensor.device != self.device:
                raise ValueError(f"{name} is on {tensor.device}, expected {self.device}")
            # The kernels read the bytes in place: a strided view or a wider
            # dtype of the same size would be decoded as garbage.
            if tensor.element_size() != 1 or not tensor.is_contiguous():
                raise ValueError(f"{name} must be a contiguous 1-byte tensor, got {tensor.dtype}")
        expected = {
            "w1": self.epr * 2 * self.inter_dim * self.model_dim // 2,
            "w1_scale": self.epr * 2 * self.inter_dim * (self.model_dim // 32),
            "w2": self.epr * self.model_dim * self.inter_dim // 2,
            "w2_scale": self.epr * self.model_dim * (self.inter_dim // 32),
        }
        tensors = {"w1": w1, "w1_scale": w1_scale, "w2": w2, "w2_scale": w2_scale}
        bad = [f"{name}={tensors[name].numel() * tensors[name].element_size()} (expected {want})"
               for name, want in expected.items()
               if tensors[name].numel() * tensors[name].element_size() != want]
        if bad:
            raise ValueError(f"invalid {self.quant.upper()} weight sizes in bytes: {', '.join(bad)}")

    def _lookup_tune(self, rows: int) -> dict:
        try:
            from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

            tuned = lookup_tune(
                gfx=get_gfx_runtime(), cu_num=get_cu_num(), token=rows,
                model_dim=self.model_dim, inter_dim=self.inter_dim,
                expert=self.epr, topk=self.topk, quant=self.quant,
                world_size=self.world_size, gpus_per_node=self.gpus_per_node,
            )
        except Exception:
            # A missing or unreadable table falls back to the built-in rules.
            logger.debug("Stage2 tune lookup failed; using built-in rules", exc_info=True)
            tuned = None
        return tuned or {}

    def _rdma_prefix_end(self) -> int:
        """End offset (window coordinates) of the regions the rail touches."""
        end = 0
        for r in self.layout.stage1.regions:
            if r.name in STAGE1_RAIL_REGIONS:
                end = max(end, r.offset + r.nbytes)
        for r in self.layout.stage2.regions:
            if r.name in STAGE2_RAIL_REGIONS:
                end = max(end, self.layout.stage2_offset + r.offset + r.nbytes)
        return end

    def _initialize_cco_runtime(self, communicator) -> _CcoRuntime:
        from mori.cco import Communicator, UniqueId

        if communicator is not None:
            return self._build_cco_runtime(communicator, context=None)
        uid_payload = [bytes(Communicator.get_unique_id()) if self.rank == 0 else None]
        dist.broadcast_object_list(uid_payload, src=0)
        uid = UniqueId.from_bytes(uid_payload[0])
        # Same VMM capacity on every rank, with headroom for CCO mappings.
        per_rank_vmm = max(128 << 20, _align_up(self.layout.total_bytes, 64 << 20))
        context = Communicator.init(self.world_size, self.rank, uid, per_rank_vmm=per_rank_vmm)
        return self._build_cco_runtime(context.__enter__(), context=context)

    def _initialize_separate_cco_runtime(self, communicator) -> _CcoRuntime:
        """Rail regions in bounded windows on `communicator` (or an owned one);
        node-local payload on an owned LSA-only communicator."""
        try:
            return self._build_separate_cco_runtime(communicator)
        except RuntimeError as exc:
            if not self._stage2_sdma or "SDMA queue" not in str(exc):
                raise
        # Same fallback as the single-window path: without a queue, keep the xGMI push.
        logger.warning("MegaMoEInternode: MORI gave no SDMA queue (MORI_ENABLE_SDMA "
                       "unset?); stage2 keeps the xGMI push")
        self._stage2_sdma = False
        self._gemm2_bm, _ = select_gemm2_bm(
            self._s2_tuned, tile_group=int(self._s1_tile["tile_group"]),
            remote_first=True, sdma=False)
        return self._build_separate_cco_runtime(communicator)

    def _build_separate_cco_runtime(self, communicator) -> _CcoRuntime:
        from mori.cco import Communicator, UniqueId

        if communicator is not None and (
                int(communicator.nranks) != self.world_size or int(communicator.rank) != self.rank):
            raise ValueError(
                f"communicator is rank {communicator.rank} of {communicator.nranks}, "
                f"expected {self.rank} of {self.world_size}")
        contexts = []
        buffers = None
        try:
            comms = []
            for rail, supplied in ((False, None), (True, communicator)):
                context = None
                if supplied is None:
                    payload = [bytes(Communicator.get_unique_id()) if self.rank == 0 else None]
                    dist.broadcast_object_list(payload, src=0)
                    context = Communicator.init(
                        self.world_size, self.rank, UniqueId.from_bytes(payload[0]),
                        per_rank_vmm=self.buffer_plan.per_rank_vmm(rail=rail))
                    supplied = context.__enter__()
                    contexts.append(context)
                comms.append((supplied, context))
            local_comm, local_context = comms[0]
            rail_comm, rail_context = comms[1]
            buffers = CcoBufferSet(
                self.buffer_plan, local_comm, rail_comm,
                gda_context_count=self._gda_context_count,
                sdma_queue_count=int(self._stage2_sdma))
            # Same team check as the single-window path (CcoBufferSet already
            # requires contiguous rank groups).
            lsa = buffers.local_dev_comm
            if int(lsa.lsa_size) != self.gpus_per_node or int(lsa.lsa_rank) != self.rank % self.gpus_per_node:
                raise ValueError(
                    f"CCO LSA team is rank {lsa.lsa_rank} of {lsa.lsa_size}, expected "
                    f"{self.rank % self.gpus_per_node} of {self.gpus_per_node} (consecutive ranks per node)")
            for spec in self.buffer_plan.windows:
                _window_view(buffers.windows[spec.name].local_ptr, (spec.allocation_bytes,), "|i1").zero_()
            torch.cuda.synchronize(self.device)
            rail_comm.barrier()
            return _CcoRuntime(rail_context, rail_comm, None, None, buffers.rail_dev_comm,
                               buffers=buffers, local_context=local_context)
        except Exception:
            callbacks = ([buffers.close] if buffers is not None else [])
            callbacks.extend(lambda c=c: c.__exit__(None, None, None) for c in reversed(contexts))
            for callback in callbacks:
                try:
                    callback()
                except Exception:
                    logger.exception("separated CCO setup cleanup failed")
            raise

    def _region_address(self, stage, name):
        if self._runtime.buffers is not None:
            return self._runtime.buffers.address(stage, name)
        layout = self.layout.stage1 if stage == 1 else self.layout.stage2
        offset = layout.region(name).offset + (self.layout.stage2_offset if stage == 2 else 0)
        return int(self._runtime.window.local_ptr) + offset

    def _build_cco_runtime(self, communicator, *, context) -> _CcoRuntime:
        from mori.cco import GDA_CONNECTION_RAIL, CCODevCommRequirements

        memory = window = dev_comm = None
        try:
            # A caller communicator laid out differently would address the wrong peers.
            if int(communicator.nranks) != self.world_size or int(communicator.rank) != self.rank:
                raise ValueError(
                    f"communicator is rank {communicator.rank} of {communicator.nranks}, "
                    f"expected {self.rank} of {self.world_size}")
            memory = communicator.alloc_mem(self.layout.total_bytes)
            # Only the RDMA prefix is registered with the NIC; node-local LSA
            # goes through alloc_mem's P2P mapping of the whole allocation.
            # Registering the whole window hits ENOMEM at large capacities.
            reg_bytes = min(memory.size, _align_up(self._rdma_prefix_end(), 64 << 20))
            window = communicator.register_window(memory.ptr, reg_bytes)
            requirements = CCODevCommRequirements()
            requirements.gda_connection_type = GDA_CONNECTION_RAIL
            if self.layout.stage1.num_qp != self.layout.stage2.num_qp:
                raise AssertionError("Stage1/Stage2 must use the same CCO QP count")
            requirements.gda_context_count = max(self.layout.stage1.num_qp, self._gda_context_count)
            requirements.gda_signal_count = 0
            requirements.gda_counter_count = 0
            requirements.lsa_barrier_count = 0
            requirements.rail_gda_barrier_count = 0
            requirements.barrier_count = 0
            if self._stage2_sdma:
                requirements.sdma_queue_count = 1
            dev_comm = communicator.create_dev_comm(requirements)
            # The kernels address node-local peers as rank % 8 within an
            # 8-GPU LSA team of consecutive ranks.
            if (int(dev_comm.lsa_size) != self.gpus_per_node
                    or int(dev_comm.lsa_rank) != self.rank % self.gpus_per_node):
                raise ValueError(
                    f"CCO LSA team is rank {dev_comm.lsa_rank} of {dev_comm.lsa_size}, expected "
                    f"{self.rank % self.gpus_per_node} of {self.gpus_per_node} (consecutive ranks per node)")
            if self._stage2_sdma and int(getattr(dev_comm, "sdma_num_queue", 0) or 0) <= 0:
                # Puts on a comm without queues move nothing; keep the xGMI push.
                logger.warning("MegaMoEInternode: MORI gave no SDMA queue (MORI_ENABLE_SDMA "
                               "unset?); stage2 keeps the xGMI push")
                self._stage2_sdma = False
                # The default M tile follows the path (xGMI stalls at SDMA's 128).
                self._gemm2_bm, _ = select_gemm2_bm(
                    self._s2_tuned, tile_group=int(self._s1_tile["tile_group"]),
                    remote_first=True, sdma=False)
            _window_view(window.local_ptr, (self.layout.total_bytes,), "|i1").zero_()
            torch.cuda.synchronize(self.device)
            communicator.barrier()
            return _CcoRuntime(context, communicator, memory, window, dev_comm)
        except Exception:
            try:
                _close_cco_resources(
                    memory=memory, window=window, dev_comm=dev_comm, context=context)
            except Exception:
                logger.exception("MegaMoEInternode CCO cleanup failed after initialization error")
            raise

    def _init_input_records(self) -> None:
        """Views of the rail records the input quant writes into the window.

        One record per token, ``[q | scale | topk_ids | weights | pad]``, in
        the parity-0 plane of dispatch_staging; stage1 sends each QP's token
        range with one PUT.  The plane is fixed because a captured graph
        holds fixed pointers, and the PUT is retired before stage1 ends.
        """
        hidden, mtpr, topk = self.model_dim, self.mtpr, self.topk
        self._record_quant = get_rail_record_quant(hidden, topk, self._activation_dtype)
        self._record_quant_padded = get_rail_record_quant(
            hidden, topk, self._activation_dtype, pad_tokens=mtpr
        )
        rec, off_q, off_s, off_i, off_w = self._record_quant.layout
        base = self._region_address(1, "dispatch_staging")
        self._rec_q = _window_view(base + off_q, (mtpr, self.layout.stage1.wire.payload_bytes), "|u1", (rec, 1))
        self._rec_scale = _window_view(base + off_s, (mtpr, hidden // 32), "|u1", (rec, 1))
        self._rec_ids = _window_view(base + off_i, (mtpr, topk), "<i4", (rec, 4))
        self._rec_weights = _window_view(base + off_w, (mtpr, topk), "<f4", (rec, 4))
        self._quant_grid = (mtpr * (hidden // 32) + _QUANT_BLOCK - 1) // _QUANT_BLOCK

    def _init_stage2(self) -> None:
        """Constant launch arguments and private buffers of both stage2 kernels.

        All window pointers are parity 0: the kernels load the generation
        from stage1's epoch_gate and add the parity plane themselves, so a
        replayed graph sees the current generation.
        """
        layout, s1, s2 = self.layout, self.layout.stage1, self.layout.stage2
        dev = self.device
        self._epoch_off = int(s1.offset("epoch_gate"))

        def s1_addr(name):
            return self._region_address(1, name)

        def s2_off(name):
            return layout.stage2_offset + s2.region(name).offset

        def s2_plane(name):
            return s2.region(name).nbytes // s2.parity_depth

        # Kernel1 reads stage1's metadata in sorted (expert-major) tile order
        # and finds each tile's A rows through tile_src_of_dst.  trb is the
        # identity sort-block map (one 32-row tile per sort block); one extra
        # entry because total_m_blocks rounds the row count up.
        tiles = (s1.max_route_rows + TILE_M - 1) // TILE_M
        self._k1_trb = torch.arange(tiles + 1, dtype=torch.int32, device=dev) * TILE_M
        # Kernel1's m-block tickets and done counts (see K1_CLAIM_WORDS).
        self._k1_arrival_count = torch.zeros(K1_CLAIM_WORDS, dtype=torch.int32, device=dev)
        # Each peer's plane_slot_inbox base for both parities, back to back.
        self._k1_peer_table = torch.zeros(2 * self.world_size, dtype=torch.int64, device=dev)
        fill = peer_table_launcher(
            self.gpus_per_node, self.world_size,
            lsa_peer_base=self._transport_compile.get("lsa_peer_base", 0))
        import flydsl.expr as fx

        stream = fx.Stream(torch.cuda.current_stream())
        inbox_window = self._runtime.window
        inbox_offset = s2_off("plane_slot_inbox")
        if self._runtime.buffers is not None:
            region = self.buffer_plan.region(2, "plane_slot_inbox")
            inbox_window = self._runtime.buffers.windows[region.window]
            inbox_offset = region.offset
        for parity in (0, 1):
            fill(fx.Int64(inbox_window.handle),
                 fx.Int64(self._k1_peer_table.data_ptr() + parity * self.world_size * 8),
                 fx.Int64(inbox_offset + parity * s2_plane("plane_slot_inbox")),
                 stream)
        # The arrival word of a row sits at a fixed distance from its inbox
        # row on every peer, so kernel1 reuses the peer base it already has.
        arrival_delta = s2.region("plane_slot_arrived").offset - s2.region("plane_slot_inbox").offset
        if self.buffer_plan is not None:
            arrival_delta = (self.buffer_plan.region(2, "plane_slot_arrived").offset
                             - self.buffer_plan.region(2, "plane_slot_inbox").offset)
        arrival_delta_step = s2_plane("plane_slot_arrived") - s2_plane("plane_slot_inbox")
        a_tile_map = s1.region("tile_src_of_dst")
        self._k1_ptrs = {
            "arg_aq": s1_addr("h1_output_q"), "arg_ascale": s1_addr("h1_output_scale"),
            "arg_bq": self._w2.data_ptr(), "arg_bscale": self._w2_scale.data_ptr(),
            "arg_eids": s1_addr("tile_expert_sorted"), "arg_cumsum": s1_addr("num_valid"),
            # Read at the physical arena row (a_tile_map), not a sorted copy.
            "arg_stids": s1_addr("tile_row_source"),
            "arg_sweights": s1_addr("tile_row_weight"),
            "arg_trb": self._k1_trb.data_ptr(), "arg_p2p": self._k1_peer_table.data_ptr(),
            "arg_arrival_count": self._k1_arrival_count.data_ptr(),
            "arg_generation": s1_addr("epoch_gate"), "arg_a_tile_map": s1_addr("tile_src_of_dst"),
            "row_capacity": s1.max_route_rows,
            "local_rank": self.rank % self.gpus_per_node,
            "arg_expert_count": s1_addr("expert_count"),
        }
        self._k1_compile = {
            "model_dim": self.model_dim, "inter_dim": self.inter_dim, "experts": self.epr,
            "topk": self.topk, "npes": self.world_size, "max_tok": self.mtpr,
            "a_dtype": self._activation_dtype,
            "recv_cap": self.world_size * self.mtpr,
            "comb_inp_nbytes": s2.source_nodes * self.mtpr * self.topk * self.model_dim * 2,
            "BN": self._gemm2_bn, "cu_num": self._gemm2_cu, "gpus_per_node": self.gpus_per_node,
            "arrival_delta": arrival_delta, "arrival_delta_step": arrival_delta_step,
            "epoch_planes": tuple(s1.region(n).nbytes // 2 for n in _K1_EPOCH_PLANES),
            "a_tile_map_plane": a_tile_map.nbytes // 2,
            "resident_ctas": self._device_cus * K1_CTAS_PER_CU,
            # Fused stage2 overlaps the rail with GEMM2 by doing the
            # remote-source m-blocks first (needs Stage1's local/remote split).
            "remote_first": bool(self._s1_tile["split_local"]),
            "local_experts": self.epr, "tile_group": int(self._s1_tile["tile_group"]),
            "expert_count_plane": s1.region("expert_count").nbytes // 2,
            "gemm2_bm": self._gemm2_bm,
            "gemm2_bk": self._gemm2_bk,
            "buffer_regions": self._buffer_regions,
            "group_sync_tail": self._stage1.group_sync_tail,
        }

        if self._stage2_sdma:
            # SDMA stage2 (see compile_mega_moe_stage2): the send buffer, the
            # plan's per-(ticket, dest) row prefixes (+1 end entry), its words
            # and the per-chunk done counts (128 B apart).
            sd_tiles = (s1.max_route_rows + TILE_M - 1) // TILE_M
            sd_rows = int(STAGE2_SDMA_SEND_ROWS_PER_ROUTE * self.mtpr * self.topk)
            sd_ct = select_sdma_chunk_tiles(self.mtpr * self.topk, self._gemm2_bm // TILE_M)
            sd_chunks = sd_tiles // sd_ct + 2
            # The compact landing map has one source plane per physical node.
            sd_cdone_offset = (256 + s2.source_nodes * self.mtpr * self.topk * 4 + 255) // 256 * 256
            if sd_cdone_offset + sd_chunks * 128 > s2_plane("plane_slot_arrived"):
                raise ValueError("SDMA chunk counters do not fit the arrival region")
            self._sd_send = torch.empty(sd_rows * self.model_dim * 2, dtype=torch.uint8, device=dev)
            self._sd_tile_base = torch.zeros((sd_tiles + 1) * 8, dtype=torch.int32, device=dev)
            self._sd_plan = torch.zeros(SDMA_PLAN_WORDS_MAX, dtype=torch.int32, device=dev)
            self._sd_cdone = torch.zeros(sd_chunks * 32, dtype=torch.int32, device=dev)
            self._k1_ptrs.update(
                arg_sd_send=self._sd_send.data_ptr(), arg_sd_tb=self._sd_tile_base.data_ptr(),
                arg_sd_plan=self._sd_plan.data_ptr(), arg_sd_cdone=self._sd_cdone.data_ptr())
            self._k1_compile.update(
                sdma=True, sdma_chunk_tiles=sd_ct, sdma_send_rows=sd_rows,
                sdma_put_bytes=STAGE2_SDMA_PUT_BYTES,
                sdma_arrival_woff=s2_off("plane_slot_arrived"),
                sdma_arrival_plane=s2_plane("plane_slot_arrived"), sdma_max_chunks=sd_chunks)

        scratch = stage2_scratch_layout(s2.source_nodes, self.mtpr, self._chunk_tokens, NUM_QP)
        self._k2_scratch = torch.zeros(scratch["words"], dtype=torch.int32, device=dev)
        self._k2_compile = {
            "hidden": self.model_dim, "max_tokens": self.mtpr, "topk": self.topk, "rank": self.rank,
            "source_nodes": s2.source_nodes,
            "gpus_per_node": self.gpus_per_node, "num_qp": NUM_QP, "return_chunk_tokens": self._chunk_tokens,
            "rail_quant": _COMM_QUANT[self.comm_quant],
            "inbox_off": s2_off("plane_slot_inbox"), "inbox_bytes": s2_plane("plane_slot_inbox"),
            "slot_mask_off": s2_off("node_dest_slot_mask"),
            "accumulator_off": s2_off("node_accumulator"),
            "accumulator_bytes": s2_plane("node_accumulator"),
            "rx_off": s2_off("remote_partial_rx"), "rx_bytes": s2_plane("remote_partial_rx"),
            "partial_ready_off": s2_off("node_partial_ready"),
            "group_ready_off": s2_off("return_group_ready"),
            "consumed_off": s2_off("return_consumed"), "arrival_off": s2_off("plane_slot_arrived"),
            "s2_window_off": layout.stage2_offset, "epoch_off": self._epoch_off,
            "parity_planes": tuple(s2_plane(n) for n in _K2_PARITY_PLANES),
            **({"sdma": True} if self._stage2_sdma else {}),
            "buffer_regions": self._buffer_regions,
            "gda_context_base": self._stage2_context_base,
            **self._transport_compile,
        }
        self._forward_status = None
        if s1.route_capacity < s1.source_capacity * s1.max_routes_per_token_per_rank:
            self._forward_status = _window_view(
                s1_addr("forward_status"), (1,), "<i4"
            )
            self._k2_compile.update(
                recv_overflow_off=s1.offset("recv_overflow"),
                recv_overflow_plane=s1.region("recv_overflow").nbytes // s1.parity_depth,
                forward_status_off=s1.offset("forward_status"),
            )
        s2_waves = self._s2_waves
        self._k1_compile["waves"] = s2_waves
        self._k2_compile["threads"] = 64 * s2_waves
        # Token-ready rail for the rail-bound low-topk SDMA path. High topk
        # stays on the established local critical path.
        token_ready = (STAGE2_TOKEN_READY
                       and self.world_size == 2 * self.gpus_per_node
                       and self._k1_compile["remote_first"]
                       and self._stage2_sdma and self.topk <= 8 and self.mtpr >= 2048)
        if token_ready:
            # Token service shares the arrival plane with inv and SDMA counters.
            # Keep the ordinary reduction when this optional state cannot fit.
            from .stage2 import tr_layout
            try:
                tr_base = tr_layout(self.mtpr, self.topk)["base"]
            except ValueError:
                token_ready = False
            else:
                cdone_base = (256 + 2 * self.mtpr * self.topk * 4 + 255) // 256 * 256
                cdone_end = cdone_base + self._k1_compile["sdma_max_chunks"] * 128
                token_ready = (cdone_end <= tr_base
                               and self._k2_compile["inbox_bytes"] < (1 << 31)
                               and self._chunk_tokens >= s2_waves
                               and self.comm_quant == "fp8")
        if token_ready:
            tiles = (s1.max_route_rows + TILE_M - 1) // TILE_M
            # Column units finished per m-block; the last one counts its rows.
            self._tr_mcnt = torch.zeros(tiles + 1, dtype=torch.int32, device=dev)
            self._k1_ptrs["arg_tr_mcnt"] = self._tr_mcnt.data_ptr()
            self._tr_sdprog = torch.empty(
                (self.gpus_per_node, self._k1_compile["sdma_max_chunks"]),
                dtype=torch.int64, device=dev)
            self._k1_ptrs["arg_tr_sdprog"] = self._tr_sdprog.data_ptr()
            self._k1_compile["sdma_put_bytes"] = 2 << 20
            self._k1_compile["token_ready"] = True
            self._k2_compile.update(token_ready=True, rail_idx_off=s2_off("rail_idx"),
                                    rail_idx_plane=s2_plane("rail_idx"))


    def _init_launchers(self) -> None:
        """Fix the specialization once; compiled callables belong to this instance."""
        self._compiled = {}
        self._launchers = {
            "record_quant": self._record_quant,
            "record_quant_padded": self._record_quant_padded,
        }
        self._launchers["single"] = compile_single_kernel(
            self._stage1, self._k1_compile, self._k2_compile,
            # Every CTA runs the combine in the single kernel: the
            # plane-parallel Phase 1 wants several CTAs per (plane, chunk).
            int(self._stage1.grid)
        )
        if self._fuse_shared:
            self._launchers["single_sf"] = compile_single_kernel(
                self._stage1, self._k1_compile, self._k2_compile, int(self._stage1.grid),
                shared_fuse=True)
            self.shared_fuse_kernel_name = self._launchers["single_sf"].kernel_name

    def _compile_launcher(self, name, args) -> None:
        """Compile and execute once, or only compile during preload.

        Keep an execution cache intact across compile-only contexts. FlyDSL
        can leak an MLIR context on compilation failure; unwind it so a retry
        behaves the same as the shared tensor_shim compile path.
        """
        compile_only = env.compile.compile_only
        try:
            compiled = flyc.compile(self._launchers[name], *args)
        except Exception:
            try:
                while ir.Context.current is not None:
                    ir.Context.current.__exit__(None, None, None)
            except Exception:  # noqa: BLE001, S110
                pass
            raise
        if not compile_only and compiled is not None:
            self._compiled[name] = compiled

    # forward

    def quantize(self, x_bf16: torch.Tensor):
        """Return MXFP4 ``[T, H/2]`` or MXFP8 ``[T, H]`` and E8M0 ``[T, H/32]``."""
        if x_bf16.dtype != torch.bfloat16 or not x_bf16.is_contiguous():
            raise ValueError("x_bf16 must be contiguous bfloat16")
        tokens = self._input_rows(x_bf16, self.model_dim)
        if x_bf16.device != self.device:
            raise ValueError(f"x_bf16 is on {x_bf16.device}, expected {self.device}")
        if tokens == 0:
            payload_dtype = torch.float8_e4m3fn if self.quant == "a8w4" else _FP4_DTYPES[-1]
            return (
                torch.empty((0, self.layout.stage1.wire.payload_bytes), dtype=payload_dtype, device=self.device),
                torch.empty((0, self.model_dim // 32), dtype=torch.uint8, device=self.device),
            )
        return per_1x32_mx_quant(x_bf16, quant_mode=self._activation_dtype)

    def forward(self, x_bf16, wts, topk_ids, *, stream=None, slice_output=True, mask_invalid_slots=None,
                shared_fuse=None):
        """Return this rank's BF16 output for ``[T, H]``, with ``0 <= T <= mtpr``.

        ``shared_fuse`` (operator built with ``fuse_shared_expert=True``): the shared
        expert of these ``T`` rows as ``(xq, xq_scale, w13, w13_scale, w2, w2_scale)``,
        all contiguous on this device, the two weight scales 4-byte and the rest
        16-byte aligned (any row slice of a fresh allocation is):

        * ``xq`` E4M3 ``[T, 5120]`` and ``xq_scale`` E8M0 (``uint8`` or
          ``float8_e8m0fnu``) ``[T, 160]``: the MXFP8 activation with row-major 1x32
          scales, e.g. ``per_1x32_mx_quant(x, "fp8")`` or a linear's pre-quantized input;
        * ``w13`` E4M3 ``[4608, 5120]`` (gate rows 0..2303, then up rows) and ``w2``
          E4M3 ``[5120, 2304]`` after ``aiter.ops.shuffle.shuffle_weight(w, (16, 16))``,
          as an MXFP8 linear holds them, read in place;
        * ``w13_scale`` ``[144, 160]`` and ``w2_scale`` ``[160, 72]``: row-major E8M0
          scales of 32x32 weight blocks.

        The return value is then ``routed + S`` in BF16 (torch's ``a + b`` of the two
        BF16 tensors), ``S = down(silu(min(g, 10)) * clamp(u, -10, 10))`` with the
        quantization points of AITER's group-32 MXFP8 GEMMs and vLLM's
        ``silu_and_mul_mxfp8``; capacity pad rows stay zero. ``S`` equals that chain
        with unsplit-K GEMM kernels byte for byte; a split-K tuned GEMM may round
        differently (``shared_gemm`` module docstring). Optional per call, and per rank (see the class docstring for
        the row counts where it pays off).

        Every rank still participates at the compiled communication capacity.
        ``slice_output=False`` exposes the full capacity, including zero pad rows.
        ``mask_invalid_slots`` (MegaMoEV2 compatibility): ``None``/``True``;
        -1 top-k slots are always skipped.
        """
        if x_bf16.dtype != torch.bfloat16 or not x_bf16.is_contiguous():
            raise ValueError("x_bf16 must be contiguous bfloat16")
        tokens = self._input_rows(x_bf16, self.model_dim)
        self._check_routing(x_bf16, wts, topk_ids, stream, mask_invalid_slots)
        self._check_shared_fuse(shared_fuse, tokens)
        launch_stream = self._fx_stream(stream)
        # One launch quantizes x and packs it with ids/weights into the records.
        args = (
            x_bf16.data_ptr(), topk_ids.data_ptr(), wts.data_ptr(), self._rec_q.data_ptr(),
            tokens, self._quant_grid, launch_stream,
        )
        name = "record_quant" if tokens == self.mtpr else "record_quant_padded"
        compiled = self._compiled.get(name)
        if compiled is None or env.compile.compile_only:
            self._compile_launcher(name, args)
        else:
            compiled(*args)
        out = self._run(wts, topk_ids, launch_stream, slice_output, shared_fuse, tokens)
        return out[:tokens] if slice_output and tokens != self.mtpr else out

    def forward_prequant(self, x_q, scales, wts, topk_ids, *, stream=None, slice_output=True,
                         mask_invalid_slots=None, shared_fuse=None):
        """Same as :meth:`forward` for input already quantized by :meth:`quantize`."""
        payload_dtype = (torch.float8_e4m3fn,) if self.quant == "a8w4" else _FP4_DTYPES
        payload_cols = self.layout.stage1.wire.payload_bytes
        if x_q.dtype not in payload_dtype or not x_q.is_contiguous():
            raise ValueError(f"x_q must be contiguous {self._activation_dtype} payload, got {x_q.dtype}")
        tokens = self._input_rows(x_q, payload_cols)
        if (scales.dtype != torch.uint8 or not scales.is_contiguous()
                or tuple(scales.shape) != (tokens, self.model_dim // 32)):
            raise ValueError(f"scales must be contiguous uint8 E8M0 [{tokens}, {self.model_dim // 32}]")
        if scales.device != self.device:
            raise ValueError(f"scales is on {scales.device}, expected {self.device}")
        self._check_routing(x_q, wts, topk_ids, stream, mask_invalid_slots)
        self._check_shared_fuse(shared_fuse, tokens)
        if stream is not None and not isinstance(stream, torch.cuda.Stream):
            raise ValueError("forward_prequant needs stream=None or a torch.cuda.Stream")
        # The copies into the records must be ordered before stage1 on the same stream.
        with torch.cuda.stream(stream if stream is not None else torch.cuda.current_stream()):
            if tokens:
                self._rec_q[:tokens].copy_(x_q.view(torch.uint8))
                self._rec_scale[:tokens].copy_(scales)
                self._rec_ids[:tokens].copy_(topk_ids)
                self._rec_weights[:tokens].copy_(wts)
            if tokens < self.mtpr:
                self._rec_q[tokens:].zero_()
                self._rec_scale[tokens:].fill_(127)
                self._rec_ids[tokens:].fill_(-1)
                self._rec_weights[tokens:].zero_()
        out = self._run(wts, topk_ids, self._fx_stream(stream), slice_output, shared_fuse, tokens)
        return out[:tokens] if slice_output and tokens != self.mtpr else out

    forward_bf16 = forward
    __call__ = forward

    def m_tile(self) -> int:
        """Rows each local expert's routed rows are padded to: forward()'s Stage1
        tile. Fixed -- every rank always runs the compiled mtpr capacity, whatever
        ``x_bf16`` / ``x_q`` holds, so forward takes no size argument to vary it by."""
        return self.layout.stage1.block_m

    def _input_rows(self, x, cols) -> int:
        if len(x.shape) != 2 or int(x.shape[1]) != cols:
            raise ValueError(f"input must have shape [T, {cols}], got {tuple(x.shape)}")
        tokens = int(x.shape[0])
        if not 0 <= tokens <= self.mtpr:
            raise ValueError(f"input rows must be in [0, {self.mtpr}], got {tokens}")
        return tokens

    def _check_routing(self, x, wts, topk_ids, stream, mask_invalid_slots) -> None:
        if self._closed:
            raise RuntimeError("MegaMoEInternode is closed")
        if mask_invalid_slots is not None and not mask_invalid_slots:
            raise ValueError("MegaMoEInternode always skips -1 slots; mask_invalid_slots=False is unsupported")
        # A compiled handle does not launch on another device: the forward
        # would silently return the previous output.
        stream = getattr(stream, "value", stream)
        stream_device = stream.device if isinstance(stream, torch.cuda.Stream) else None
        if torch.cuda.current_device() != self.device.index or stream_device not in (None, self.device):
            raise RuntimeError(f"forward must run on {self.device} (current device / stream mismatch)")
        shape = (int(x.shape[0]), self.topk)
        if wts.dtype != torch.float32 or not wts.is_contiguous() or tuple(wts.shape) != shape:
            raise ValueError(f"wts must be contiguous float32 {list(shape)}")
        if topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous() or tuple(topk_ids.shape) != shape:
            raise ValueError(f"topk_ids must be contiguous int32 {list(shape)}")
        for name, tensor in (("x", x), ("wts", wts), ("topk_ids", topk_ids)):
            if tensor.device != self.device:
                raise ValueError(f"{name} is on {tensor.device}, expected {self.device}")

    def _check_shared_fuse(self, sf, tokens) -> None:
        if sf is None:
            return
        if not self._fuse_shared:
            raise ValueError("shared_fuse needs an operator built with fuse_shared_expert=True")
        if not isinstance(sf, (tuple, list)) or len(sf) != 6:
            raise ValueError("shared_fuse must be (xq, xq_scale, w13, w13_scale, w2, w2_scale)")
        e4m3, e8m0 = (torch.float8_e4m3fn,), (torch.uint8, torch.float8_e8m0fnu)
        H, inter = self.model_dim, self.inter_dim
        # (name, dtypes, shape, byte alignment of the kernels' accesses: 16 B DMA of the
        # activations and 16 B weight loads, dword weight-scale loads)
        want = (
            ("xq", e4m3, (tokens, H), 16), ("xq_scale", e8m0, (tokens, H // 32), 16),
            ("w13", e4m3, (2 * inter, H), 16),
            ("w13_scale", e8m0, (2 * inter // 32, H // 32), 4),
            ("w2", e4m3, (H, inter), 16), ("w2_scale", e8m0, (H // 32, inter // 32), 4),
        )
        for t, (name, dtypes, shape, align) in zip(sf, want):
            if (not isinstance(t, torch.Tensor) or t.dtype not in dtypes or not t.is_contiguous()
                    or tuple(t.shape) != shape):
                raise ValueError(f"shared_fuse {name} must be contiguous {list(shape)} of "
                                 f"{' or '.join(str(d) for d in dtypes)}")
            if t.device != self.device:
                raise ValueError(f"shared_fuse {name} is on {t.device}, expected {self.device}")
            if t.data_ptr() % align:
                raise ValueError(f"shared_fuse {name} must start {align}-byte aligned")

    @staticmethod
    def _fx_stream(stream):
        import flydsl.expr as fx

        if stream is None:
            return fx.Stream(torch.cuda.current_stream())
        if isinstance(stream, torch.cuda.Stream):
            return fx.Stream(stream)
        return stream

    def _torch_stream(self, stream) -> torch.cuda.Stream:
        """The torch stream behind a launch stream (fx.Stream or raw handle)."""
        stream = getattr(stream, "value", stream)
        if not isinstance(stream, torch.cuda.Stream):
            stream = torch.cuda.ExternalStream(0 if stream is None else stream, device=self.device)
        return stream

    def _record_weight_usage(self, stream: torch.cuda.Stream) -> None:
        """Keep raw-pointer weights valid for eager launches and captured graphs."""
        weights = (self._w1, self._w1_scale, self._w2, self._w2_scale)
        with torch.cuda.stream(stream):
            if torch.cuda.is_current_stream_capturing():
                self._graph_weights.update((w.data_ptr(), w) for w in weights)
            else:
                for weight in weights:
                    weight.record_stream(stream)

    def _run(self, wts, topk_ids, stream, slice_output, sf=None, tokens=0):
        torch_stream = self._torch_stream(stream)
        self._record_weight_usage(torch_stream)
        if sf is not None:
            # Raw pointers: as for the routed weights, the shared weights stay alive as
            # long as a captured graph; eager launches record every tensor on the stream.
            with torch.cuda.stream(torch_stream):
                if torch.cuda.is_current_stream_capturing():
                    self._graph_weights.update((t.data_ptr(), t) for t in sf[2:])
                else:
                    for t in sf:
                        t.record_stream(torch_stream)
        # AITER_MEGAMOE_INTERNODE_SHARED_FUSE=0: the plain kernel, then the shared expert as
        # the dense chain added to the routed rows (same bytes as the _sf kernel).
        sf_dense = None
        if sf is not None and not shared_fuse_enabled():
            sf_dense, sf = sf, None
        runtime = self._runtime
        window = runtime.window
        arena_handle = window.handle if window is not None else 0
        arena_ptr = window.local_ptr if window is not None else runtime.buffers.device_table_ptr
        s1_args = (
            runtime.dev_comm.ptr, arena_handle, arena_ptr,
            self._rec_q.data_ptr(), self._rec_scale.data_ptr(),
            wts.data_ptr(), topk_ids.data_ptr(),
            self._w1.data_ptr(), self._w1_scale.data_ptr(), self.mtpr,
        )
        p = self._k1_ptrs
        gemm2_args = (
            *(p[k] for k in ("arg_aq", "arg_ascale", "arg_bq", "arg_bscale", "arg_eids",
                             "arg_cumsum", "arg_stids", "arg_sweights", "arg_trb", "arg_p2p")),
            (p["row_capacity"] + BM - 1) // BM,
            self.inter_dim, self.model_dim,
            p["arg_arrival_count"], p["arg_generation"],
            p["arg_a_tile_map"], p["local_rank"],
        )
        output_args = (self._output.data_ptr(), self._k2_scratch.data_ptr(), self.mtpr)
        extra_args = (
            *(p.get(k, 0) for k in ("arg_expert_count", "arg_sd_send", "arg_sd_tb",
                                  "arg_sd_plan", "arg_sd_cdone", "arg_tr_mcnt", "arg_tr_sdprog")),
            stream,
        )
        launches = (("single", (*s1_args, *gemm2_args, *output_args, *extra_args)),)
        if sf is not None:
            sf_args = (*(t.data_ptr() for t in sf), self._sf_buf.data_ptr(), int(tokens))
            launches = (("single_sf", (*s1_args, *gemm2_args, *output_args, *extra_args[:-1],
                                       *sf_args, extra_args[-1])),)
        for name, args in launches:
            compiled = self._compiled.get(name)
            if compiled is None or env.compile.compile_only:
                self._compile_launcher(name, args)
            else:
                compiled(*args)
        if self._forward_status is not None:
            with torch.cuda.stream(torch_stream):
                # The device status is written only after Stage2 has observed
                # every peer's error bit. The existing credit handshake drains
                # all reads before this graph-capturable asynchronous assertion.
                torch._assert_async(
                    self._forward_status == 0,
                    "MegaMoE receive capacity exceeded; all peers completed the failed forward",
                )
        if sf_dense is not None and tokens:
            with torch.cuda.stream(torch_stream):
                self._output[:tokens] += shared_expert_dense(*sf_dense)
        return self._output[: self.mtpr] if slice_output else self._output
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        runtime, self._runtime = self._runtime, None
        try:
            if runtime is not None:
                if runtime.buffers is not None:
                    callbacks = [runtime.buffers.close]
                    callbacks.extend(lambda c=c: c.__exit__(None, None, None)
                                     for c in (runtime.context, runtime.local_context) if c is not None)
                    error = None
                    for callback in callbacks:
                        try:
                            callback()
                        except Exception as exc:
                            logger.exception("separated CCO resource cleanup failed")
                            if error is None:
                                error = exc
                    if error is not None:
                        raise error
                else:
                    _close_cco_resources(
                        memory=runtime.memory, window=runtime.window, dev_comm=runtime.dev_comm,
                        context=runtime.context,
                        device=self.device)
        finally:
            self._graph_weights.clear()
            # Drop private CUDA allocations and borrowed window views too.
            # A caller-held output view still owns its ordinary torch storage.
            for name in (
                "_w1", "_w1_scale", "_w2", "_w2_scale", "_output",
                "_forward_status",
                "_rec_q", "_rec_scale", "_rec_ids", "_rec_weights",
                "_k1_trb", "_k1_arrival_count", "_k1_peer_table", "_k2_scratch",
                "_sd_send", "_sd_tile_base", "_sd_plan", "_sd_cdone",
                "_tr_mcnt", "_tr_sdprog", "_sf_buf",
            ):
                self.__dict__.pop(name, None)
            for name in ("_compiled", "_launchers", "_k1_ptrs"):
                getattr(self, name, {}).clear()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def _as_bytes(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(torch.uint8)
