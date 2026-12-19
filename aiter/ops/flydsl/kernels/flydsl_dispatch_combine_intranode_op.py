# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

from __future__ import annotations

import functools
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
import torch.distributed as dist
from flydsl.runtime.device import get_rocm_arch

from aiter.aot.flydsl.aot_launch import aot_factory
from aiter.jit.utils.chip_info import get_lds_capacity_bytes

from ..communication_ops_host_utils import IpcSymmetricHeap, MoriSymmetricHeap
from .communication_ops_utils import GeometryTuningTable
from .flydsl_dispatch_combine_intranode_kernel import (
    make_combine_jit,
    make_dispatch_jit,
)
from .kernels_common import ceildiv
from .tensor_shim import _compile_and_keep, _preload_compiled

# Reject unsupported token dtypes at construction, not deep in JIT codegen.
_SUPPORTED_TOK_DTYPES = (
    torch.bfloat16,
    torch.float32,
    torch.float8_e4m3fn,
    torch.float8_e4m3fnuz,
    torch.float4_e2m1fn_x2,
)

_SUPPORTED_QUANT_TYPES = ("none", "fp8_direct_cast")
# "fp8_blockwise_1x32" is what the gfx1250 path calls combine_quant="mxfp8"
# (mega_moe_gfx1250/recipe.py).
_SUPPORTED_STAGE2_P2P_QUANT_TYPES = ("none", "fp8_blockwise_1x32")

_MAX_INTRANODE_NPES = 8
# Widest per-row scales the token-major dispatch moves (one i32 per lane).
_MAX_TOKMAJOR_SCALE_BYTES = 256

# Kernel streams 16-byte chunks (v4i32); sets ``token_bytes`` alignment.
_TOK_BYTES_ALIGN = 16

_DEFAULT_DISPATCH_BLOCK_NUM = 128
_DEFAULT_DISPATCH_WARP_NUM = 4
_DEFAULT_COMBINE_BLOCK_NUM = 128
_DEFAULT_COMBINE_WARP_NUM = 8

logger = logging.getLogger(__name__)


def mori_shmem_create_tensor(shape, dtype):
    """A tensor on mori's symmetric heap. mori is imported only when this is
    called, so the op module does not need it; stand-ins for the heap (the
    MegaMoEV2 dry run) patch ``mori.shmem``, which this looks up on every call."""
    from mori.shmem import mori_shmem_create_tensor as create

    return create(shape, dtype)


def _zeroed_sym(shape, dtype):
    """A zeroed tensor on mori's symmetric heap (MegaMoE's shared buffers).

    mori's heap is initialised first if an EP manager registered a group."""
    from aiter.dist.device_communicators.all2all import ensure_mori_shmem

    ensure_mori_shmem()
    t = mori_shmem_create_tensor(shape, dtype)
    t.zero_()
    return t


@aot_factory("mega_moe_combine")
@functools.cache
def _fused_combine_launcher(**kwargs):
    return make_combine_jit(**kwargs)


def _make_combine_jit(**kwargs):
    """``make_combine_jit(**kwargs)``. A combine after the fused GEMM2
    (``skip_stage1``: MegaMoE's, which ``aiter.aot.flydsl.mega_moe``
    prebuilds) is its AOT cache's launch handle instead: pass it to
    ``_compile_and_keep`` or ``_preload_compiled`` only."""
    if kwargs["skip_stage1"]:
        return _fused_combine_launcher.lazy(**kwargs)
    return make_combine_jit(**kwargs)


# Launch-geometry tuned CSV lives under ``aiter/configs/`` and is resolved via
# ``AITER_CONFIGS.AITER_CONFIG_DISPATCH_COMBINE_INTRANODE_FILE``.


@functools.cache
def _device_cu_count(device_index):
    """CU count (ROCm ``multiProcessorCount``) for the resident-block bound."""
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _cap_block_num(geom):
    """A tuned or default geometry with block_num capped at the CU count.

    The tuned rows and the default target a full device; a device with fewer
    CUs (e.g. MI308X, or a CPX partition) still has to keep every block of the
    grid-wide barrier resident, and the kernels stride over their work by the
    grid size, so fewer blocks only cost time."""
    num_cu = _device_cu_count(torch.cuda.current_device())
    return (min(geom[0], num_cu), geom[1])


def _check_block_num_resident(phase, block_num):
    """Hard-cap block_num at #CU: the phase-ending grid-wide barrier needs all
    blocks co-resident, so block_num > #CU risks a spin-wait deadlock."""
    num_cu = _device_cu_count(torch.cuda.current_device())
    if block_num > num_cu:
        raise ValueError(
            f"{phase}: block_num={block_num} exceeds device CU count ({num_cu}). "
            f"The kernel uses a grid-wide barrier requiring all blocks to be "
            f"co-resident; block_num > #CU risks a spin-wait deadlock when surplus "
            f"blocks cannot be scheduled. Keep block_num <= {num_cu}."
        )


def _resolve_launch_geometry(
    phase, block_num, warp_num_per_block, table, num_tokens, default_bn, default_wpb
):
    """Geometry resolution: explicit per-call override > table lookup by token
    count > cfg default. Explicit override needs BOTH values (>0) or neither.
    A table or default block_num is capped at the device's CU count; an
    explicit one is not (the caller's check rejects it instead)."""
    has_bn = block_num is not None
    has_wpb = warp_num_per_block is not None
    if has_bn != has_wpb:
        raise ValueError(
            f"{phase}: block_num and warp_num_per_block must be passed together "
            f"or both omitted (got block_num={block_num}, warp_num_per_block={warp_num_per_block})"
        )
    if has_bn:
        if block_num <= 0 or warp_num_per_block <= 0:
            raise ValueError(
                f"{phase}: launch geometry must be positive, "
                f"got block_num={block_num}, warp_num_per_block={warp_num_per_block}"
            )
        geom, source = (block_num, warp_num_per_block), "explicit"
    else:
        hit = table.lookup(phase, num_tokens) if table is not None else None
        if hit is not None:
            geom, source = _cap_block_num(hit), "config"
        else:
            geom, source = _cap_block_num((default_bn, default_wpb)), "default"
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "%s launch geometry: block_num=%d warp_num_per_block=%d "
            "(source=%s, num_tokens=%d)",
            phase,
            geom[0],
            geom[1],
            source,
            num_tokens,
        )
    return geom


# torch dtype -> tuning-file ``dtype`` string (fp8_ocp == OCP E4M3).
_TUNING_DTYPE_NAME = {
    torch.float4_e2m1fn_x2: "fp4",
    torch.float8_e4m3fn: "fp8_ocp",
    torch.float8_e4m3fnuz: "fp8_ocp",
    torch.bfloat16: "bf16",
    torch.float32: "fp32",
}


def dtype_to_tuning_name(dt):
    try:
        return _TUNING_DTYPE_NAME[dt]
    except KeyError:
        raise ValueError(f"no tuning-table dtype name for {dt}")


def _detect_gpu_model(device_index=0):
    """GPU model substring (e.g. ``"mi355x"``) for tuning-file selection."""
    try:
        name = torch.cuda.get_device_properties(device_index).name.lower()
    except Exception:  # noqa: BLE001
        return None
    m = re.search(r"\bmi\d+\w*", name)
    return m.group(0) if m else None


def resolve_tuning_config_path(
    ep_size, *, kernel_type="IntraNode", gpu_arch=None, gpu_model=None
):
    """Resolved tuned CSV path (``kernel_type`` / ``ep_size`` kept for API compat)."""
    del ep_size, kernel_type
    from aiter.jit.core import AITER_CONFIGS

    path = Path(AITER_CONFIGS.AITER_CONFIG_DISPATCH_COMBINE_INTRANODE_FILE)
    return path if path.is_file() else None


def build_geometry_tuning_table_for_config(cfg, path=None):
    """Build a :class:`GeometryTuningTable` for ``cfg``'s shape (tuning CSV
    auto-resolved when ``path`` omitted); None on miss."""
    if path is None:
        path = resolve_tuning_config_path(cfg.world_size)
    if path is None or not Path(path).is_file():
        return None
    try:
        dispatch_dtype_name = dtype_to_tuning_name(cfg.dispatch_dtype)
    except ValueError:
        return None
    try:
        gfx = str(get_rocm_arch() or "")
    except Exception:  # noqa: BLE001
        gfx = None
    table = GeometryTuningTable.from_tuning_file(
        str(path),
        ep_size=cfg.world_size,
        gfx=gfx.split(":")[0] if gfx else None,
        gpu_model=_detect_gpu_model(),
        dtype=dispatch_dtype_name,
        hidden_dim=cfg.hidden_dim,
        zero_copy=cfg.zero_copy,
        topk=cfg.num_experts_per_token,
        local_expert_num=cfg.num_experts_per_rank,
        combine_dtype="bf16",
    )
    if not table.dispatch and not table.combine:
        logger.warning(
            "Tuning file %s has no rule matching shape "
            "(dtype=%s, hidden=%d, topk=%d, local_experts=%d, zero_copy=%s); "
            "using static geometry defaults.",
            path,
            dispatch_dtype_name,
            cfg.hidden_dim,
            cfg.num_experts_per_token,
            cfg.num_experts_per_rank,
            cfg.zero_copy,
        )
        return None
    logger.info(
        "Loaded FlyDSL launch-geometry tuning from %s "
        "(dispatch=%d rules, combine=%d rules)",
        path,
        len(table.dispatch),
        len(table.combine),
    )
    return table


def _dtype_elem_size(dt):
    """Raw storage size in bytes. fp4x2 returns 1 (two fp4 per byte)."""
    return torch.tensor([], dtype=dt).element_size()


def _is_fp4_dtype(dt):
    return dt == torch.float4_e2m1fn_x2


def _token_bytes_for(dt, hidden_dim):
    """Per-row payload bytes; parametrised on launch-time dtype so dispatch
    / combine can use independent dtypes (mori parity)."""
    if _is_fp4_dtype(dt):
        return hidden_dim // 2
    return hidden_dim * _dtype_elem_size(dt)


def _token_view_dim_for(dt, hidden_dim):
    """Per-row torch view trailing dim (fp4 packs 2 elements per byte)."""
    return hidden_dim // 2 if _is_fp4_dtype(dt) else hidden_dim


@dataclass
class FlyDSLDispatchCombineConfig:
    rank: int
    world_size: int
    hidden_dim: int
    max_num_inp_token_per_rank: int
    num_experts_per_rank: int
    num_experts_per_token: int
    data_type: torch.dtype | None = None
    # User-pinned launch geometry, resolved ONCE per op (not per call):
    # pinned value (block_num+warp must be set together) > tuning table >
    # ``default_*`` fallback above. None => not pinned.
    dispatch_block_num: int | None = None
    dispatch_warp_num_per_block: int | None = None
    combine_block_num: int | None = None
    combine_warp_num_per_block: int | None = None
    tuning_table: GeometryTuningTable | None = None
    tuning_config_path: str | None = None
    # Per-token dispatch scale count and element size.
    scale_dim: int = 0
    scale_type_size: int = 0
    enable_std_moe: bool = False
    zero_copy: bool = False
    quant_type: str | None = None
    max_total_recv_tokens: int = 0
    max_token_type_size: int = 0
    dispatch_dtype: torch.dtype | None = None
    combine_dtype: torch.dtype | None = None
    combine_quant_type: str | None = None
    stage2_p2p_quant: str = "none"
    enable_group_major: bool = False
    gm_unit_size: int = 0
    gm_scheme: str = "fixedslot"
    gm_compact: bool = False
    gm_indexed_payload: bool = False
    # CUDA device index of the op's buffers and inputs; None: the current device.
    device: int | None = None

    def __post_init__(self):
        if self.data_type is not None and (
            self.dispatch_dtype not in (None, self.data_type)
            or self.combine_dtype not in (None, self.data_type)
        ):
            raise ValueError("data_type conflicts with dispatch_dtype or combine_dtype")
        self.dispatch_dtype = self.dispatch_dtype or self.data_type or torch.bfloat16
        self.combine_dtype = self.combine_dtype or self.data_type or torch.bfloat16
        self.data_type = (
            self.dispatch_dtype if self.dispatch_dtype == self.combine_dtype else None
        )
        if self.quant_type is not None and self.combine_quant_type not in (
            None,
            self.quant_type,
        ):
            raise ValueError("quant_type conflicts with combine_quant_type")
        self.combine_quant_type = self.combine_quant_type or self.quant_type or "none"
        self.quant_type = self.combine_quant_type

    @property
    def is_fp4(self):
        return (self.data_type or self.dispatch_dtype) == torch.float4_e2m1fn_x2

    @property
    def elem_size(self):
        return _dtype_elem_size(self.data_type or self.dispatch_dtype)

    @property
    def token_bytes(self):
        return _token_bytes_for(self.data_type or self.dispatch_dtype, self.hidden_dim)

    @property
    def token_view_dim(self):
        return _token_view_dim_for(
            self.data_type or self.dispatch_dtype, self.hidden_dim
        )

    @property
    def max_token_bytes(self):
        return (
            self.hidden_dim * self.max_token_type_size
            if self.max_token_type_size > 0
            else self.token_bytes
        )

    @property
    def dispatch_is_fp4(self):
        return self.dispatch_dtype == torch.float4_e2m1fn_x2

    @property
    def combine_is_fp4(self):
        return self.combine_dtype == torch.float4_e2m1fn_x2

    @property
    def dispatch_elem_size(self):
        return _dtype_elem_size(self.dispatch_dtype)

    @property
    def combine_elem_size(self):
        return _dtype_elem_size(self.combine_dtype)

    @property
    def dispatch_token_bytes(self):
        return _token_bytes_for(self.dispatch_dtype, self.hidden_dim)

    @property
    def combine_token_bytes(self):
        return _token_bytes_for(self.combine_dtype, self.hidden_dim)

    @property
    def dispatch_token_view_dim(self):
        return _token_view_dim_for(self.dispatch_dtype, self.hidden_dim)

    @property
    def combine_token_view_dim(self):
        return _token_view_dim_for(self.combine_dtype, self.hidden_dim)

    @property
    def max_recv(self):
        return self.world_size * self.max_num_inp_token_per_rank

    @property
    def effective_max_recv_per_rank(self):
        if self.max_total_recv_tokens <= 0:
            return self.max_num_inp_token_per_rank
        per_rank = (self.max_total_recv_tokens + self.world_size - 1) // self.world_size
        return min(per_rank, self.max_num_inp_token_per_rank)

    @property
    def effective_max_recv(self):
        """Return the destination receive-slot count."""
        return self.world_size * self.effective_max_recv_per_rank

    @property
    def scale_bytes(self):
        return self.scale_dim * self.scale_type_size


def _resolve_device(device, heap):
    """The CUDA device of an op's buffers: *device* (an index), else the
    current device. A given *heap* must be on that device."""
    index = torch.cuda.current_device() if device is None else device
    dev = torch.device("cuda", index)
    if heap is not None:
        heap_index = heap.device.index
        if heap_index is None:
            heap_index = torch.cuda.current_device()
        if heap.device.type != "cuda" or heap_index != index:
            raise ValueError(
                f"the symmetric heap is on device {heap.device}, not the op's "
                f"device {dev}"
            )
    return dev


def _make_heap(rank, world_size, device, group):
    """The op's symmetric heap: HIP IPC (uncached) over *group*, or mori's
    heap for a caller without a group whose own kernels share the buffers
    (MegaMoE v2)."""
    if group is None:
        return MoriSymmetricHeap(
            rank=rank, world_size=world_size, device=device, group=None
        )
    return IpcSymmetricHeap(
        rank=rank, world_size=world_size, device=device, group=group, memory="uncached"
    )


def _publish_heap(heap, error=None):
    """Make the tensors created so far addressable by the peers. Collective.

    The caller has zero-filled them; on the IPC heap this rank's fills
    complete first, since a peer may write into the buffers as soon as they
    are published. A rank that failed since the last publish passes its
    error: every rank still joins and every rank raises (the IPC heap is
    closed first). Mori's heap without a group (MegaMoE v2, also replayed
    without a GPU at build time) is published by mori's barrier."""
    if heap.group is None:
        if error is not None:
            raise error
        heap.barrier()
        return
    if error is None:
        try:
            torch.cuda.synchronize(heap.device)
        except Exception as exc:  # noqa: BLE001
            error = exc
    heap.publish(error)


class _DispatchKey(NamedTuple):
    """What a dispatch JIT is specialised on."""

    dtype: torch.dtype
    with_scales: bool
    block_num: int
    warp_num_per_block: int


class _CombineVariant(NamedTuple):
    """What a combine JIT is specialised on, besides its launch geometry."""

    dtype: torch.dtype  # the launch dtype (fp8 for a pre-cast fused input)
    enable_weights: bool
    fp8_direct_cast: bool
    blockwise_fp8: bool
    skip_stage1: bool
    mask_topk_ids: bool
    fast_path: bool
    # The post-GEMM2 RMSNorm (fused-upstream combine only; see ``combine_no_stage1``).
    post_norm: bool = False
    post_norm_zero_centered: bool = False


class _CombineKey(NamedTuple):
    variant: _CombineVariant
    block_num: int
    warp_num_per_block: int


def group_major_capacity(
    *,
    world_size,
    hidden_dim,
    max_tok_per_rank,
    experts_per_rank,
    topk,
    data_type,
    unit_size,
    scale_dim,
    scale_type_size=1,
    compact=False,
    indexed_payload=False,
):
    """Row capacities of a group-major op: (num_valid_max, payload_rows_max, row_bytes, scale_n_i32)."""
    # Fixed-slot capacity covers the all-to-one routing case.
    ll_cap = ceildiv(world_size * max_tok_per_rank, unit_size) * unit_size
    # Compact fanout may materialize the shared pair as two independently
    # padded expert sections in addition to every normal expert section.
    if compact:
        num_valid_max = (
            world_size * max_tok_per_rank * topk + (experts_per_rank + 2) * unit_size
        )
    else:
        num_valid_max = experts_per_rank * ll_cap + 256
    # Route metadata remains expert-major.  Activations and scales use one
    # deterministic row per (source rank, source token), plus a sentinel.
    payload_rows_max = (
        world_size * max_tok_per_rank + 1 if indexed_payload else num_valid_max
    )
    scale_bytes = scale_dim * scale_type_size
    scale_n_i32 = ceildiv(scale_bytes, 4)
    return (
        int(num_valid_max),
        int(payload_rows_max),
        _token_bytes_for(data_type, hidden_dim),
        scale_n_i32,
    )


class GroupMajorPayloadArena:
    """Symmetric payload storage shared by group-major ops whose calls never overlap.

    Holds the activation rows, their scales, the route weights and the source
    map -- data every MegaMoE route rewrites or masks before it reads it and
    finishes reading before its call's closing all-rank barrier, so one call's
    route can reuse what another route's earlier call left there. Counters,
    epochs and ready flags are not shared.
    """

    def __init__(self, capacities):
        """``capacities``: the group_major_capacity() of every op that will view this arena."""
        self.rx_bytes = max(rows * row_bytes for _, rows, row_bytes, _ in capacities)
        self.scale_i32 = max(
            max(1, rows * scale_n) for _, rows, _, scale_n in capacities
        )
        self.route_rows = max(nvm for nvm, _, _, _ in capacities)
        self.rx = _zeroed_sym((self.rx_bytes,), torch.int8)
        self.scale = _zeroed_sym((self.scale_i32,), torch.int32)
        self.wts = _zeroed_sym((self.route_rows,), torch.float32)
        self.srcmap = _zeroed_sym((self.route_rows,), torch.int32)


class FlyDSLDispatchGroupMajorOp:
    """Own expert-major dispatch buffers and metadata for fused stage1."""

    def __init__(
        self,
        *,
        rank,
        world_size,
        hidden_dim,
        max_tok_per_rank,
        experts_per_rank,
        topk,
        data_type,
        unit_size,
        scale_dim,
        scale_type_size=1,
        compact=False,
        indexed_payload=False,
        heap=None,
        payload_arena=None,
        device=None,
    ):
        """``heap``: the dispatch op's symmetric heap (mori's when omitted).
        ``payload_arena``: a GroupMajorPayloadArena to view instead of allocating
        the activation, scale, route-weight and source-map buffers; it lives on
        mori's heap, so only a heap without a group can take it. ``device``: CUDA
        device index of the buffers (None: the current device); a given ``heap``
        must be on that device."""
        assert world_size <= 8
        dev = _resolve_device(device, heap)
        self._heap = (
            heap if heap is not None else _make_heap(rank, world_size, dev, None)
        )
        if payload_arena is not None and self._heap.group is not None:
            raise ValueError(
                "a group-major payload arena lives on mori's heap; it is only "
                "supported without a group"
            )
        # Compact mode uses a count-first layout without per-expert reservations.
        self.compact = bool(compact)
        self.indexed_payload = bool(indexed_payload)
        if self.indexed_payload and not self.compact:
            raise ValueError(
                "indexed payload storage requires compact group-major mode"
            )
        self.rank = rank
        self.npes = world_size
        self.hidden = hidden_dim
        self.mtpr = max_tok_per_rank
        self.epr = experts_per_rank
        self.topk = topk
        self.dtype = data_type
        self.unit = unit_size
        # Fixed-slot capacity covers the all-to-one routing case.
        self.max_tokens_per_expert = world_size * max_tok_per_rank
        self.ll_cap = (
            (self.max_tokens_per_expert + unit_size - 1) // unit_size
        ) * unit_size
        self.scale_dim = scale_dim
        self.scale_type_size = scale_type_size
        self.scale_bytes = scale_dim * scale_type_size
        self._dev = dev
        self.row_view = _token_view_dim_for(data_type, hidden_dim)
        (
            self.num_valid_max,
            self.payload_rows_max,
            self.row_bytes,
            self.scale_n_i32,
        ) = group_major_capacity(
            world_size=world_size,
            hidden_dim=hidden_dim,
            max_tok_per_rank=max_tok_per_rank,
            experts_per_rank=experts_per_rank,
            topk=topk,
            data_type=data_type,
            unit_size=unit_size,
            scale_dim=scale_dim,
            scale_type_size=scale_type_size,
            compact=self.compact,
            indexed_payload=self.indexed_payload,
        )
        self.max_blocks = ceildiv(self.num_valid_max, unit_size)
        self.payload_arena = payload_arena

        error = None
        try:
            self._alloc()
        except Exception as exc:  # noqa: BLE001 - every rank must join publish
            error = exc
        _publish_heap(self._heap, error)
        self._build_p2p()

    def _sym(self, shape, dtype):
        t = self._heap.create_tensor(shape, dtype)
        t.zero_()
        return t

    def _alloc(self):
        npes, epr = self.npes, self.epr
        nvm = self.num_valid_max
        payload_rows = self.payload_rows_max
        self.done2 = self._sym((npes,), torch.int32)
        self.running = self._sym((epr,), torch.int32)
        self.ll_count = self._sym((epr,), torch.int32)
        rx_bytes = payload_rows * self.row_bytes
        scale_i32 = max(1, payload_rows * self.scale_n_i32)
        arena = self.payload_arena
        if arena is None:
            self.rx_em = self._sym((rx_bytes,), torch.int8)
            self.scale_em = self._sym((scale_i32,), torch.int32)
        else:
            if (
                rx_bytes > arena.rx_bytes
                or scale_i32 > arena.scale_i32
                or nvm > arena.route_rows
            ):
                raise ValueError("the payload arena is smaller than this op needs")
            self.rx_em = arena.rx[:rx_bytes]
            self.scale_em = arena.scale[:scale_i32]
        self.idx_em = self._sym((nvm,), torch.int32)
        if arena is None:
            self.wts_em = self._sym((nvm,), torch.float32)
            self.srcmap_em = self._sym((nvm,), torch.int32)
        else:
            self.wts_em = arena.wts[:nvm]
            self.srcmap_em = arena.srcmap[:nvm]
        self.gb1 = torch.zeros(1, dtype=torch.int64, device=self._dev)
        self.sorted_expert_ids = torch.zeros(
            self.max_blocks, dtype=torch.int32, device=self._dev
        )
        self.tile_row_base = torch.zeros(
            self.max_blocks, dtype=torch.int32, device=self._dev
        )
        self.num_valid = torch.zeros(2, dtype=torch.int32, device=self._dev)
        # Fused dispatch writes the distinct receive count consumed by stage2.
        self.total_recv = torch.zeros(
            1, dtype=torch.int32, device=self._dev
        )  # local; kernel accumulates
        self.dest_ctr = torch.zeros(
            self.npes, dtype=torch.int32, device=self._dev
        )  # local send-count/dest
        self.recv_num = self._sym(
            (self.npes,), torch.int32
        )  # symmetric: peers signal here
        self.compact_base = None
        self.done2c = None
        self.gb_cnt = None
        self.meta2 = None
        self.write_cursor = None
        if self.compact:
            self.compact_base = self._sym(
                (epr,), torch.int32
            )  # dense prefix-sum base per local expert
            self.done2c = self._sym(
                (npes,), torch.int32
            )  # COUNT cross-PE done-barrier (vs done2 WRITE)
            self.gb_cnt = torch.zeros(
                1, dtype=torch.int64, device=self._dev
            )  # count-pass grid-arrival counter
            self.meta2 = torch.zeros(
                1, dtype=torch.int32, device=self._dev
            )  # payload-ready flag
            self.write_cursor = self._sym(
                (epr,), torch.int32
            )  # phase-2 write cursor (reset only at kernel end)
            self.done2cb = self._sym(
                (npes,), torch.int32
            )  # cross-PE#1b: gate compact_base read in phase-2
            _te = npes * epr
            self.local_hist = torch.zeros(
                _te, dtype=torch.int32, device=self._dev
            )  # per-launch reset
            self.bigcnt = self._sym((npes * _te,), torch.int32)  # [src][ge] all-gather
            self.cnt_done = self._sym((npes,), torch.int32)  # all-gather epoch barrier
            self.my_base = torch.zeros(
                _te, dtype=torch.int32, device=self._dev
            )  # my tokens' base in each dest
            self.local_cursor = torch.zeros(
                _te, dtype=torch.int32, device=self._dev
            )  # per-launch reset (write cursor)

    def _p2p_table(self, t):
        return self._heap.p2p_table(t)

    def _build_p2p(self):
        self.p2p_done2 = self._p2p_table(self.done2)
        self.p2p_running = self._p2p_table(self.running)
        self.p2p_rx_em = self._p2p_table(self.rx_em)
        self.p2p_scale_em = self._p2p_table(self.scale_em)
        self.p2p_idx_em = self._p2p_table(self.idx_em)
        self.p2p_wts_em = self._p2p_table(self.wts_em)
        self.p2p_srcmap_em = self._p2p_table(self.srcmap_em)
        self.p2p_recv_num = self._p2p_table(
            self.recv_num
        )  # Plan A: cross-PE recv-count signal target
        if self.compact:
            self.p2p_compact_base = self._p2p_table(self.compact_base)
            self.p2p_done2c = self._p2p_table(self.done2c)
            self.p2p_write_cursor = self._p2p_table(self.write_cursor)
            self.p2p_done2cb = self._p2p_table(self.done2cb)
            self.p2p_bigcnt = self._p2p_table(self.bigcnt)
            self.p2p_cnt_done = self._p2p_table(self.cnt_done)

    def reset_counters(self):
        """No-op: the per-expert count reset is folded into the kernel post-pass."""
        return

    def _ll_views(self):
        rx_dtype = torch.float4_e2m1fn_x2 if _is_fp4_dtype(self.dtype) else self.dtype
        rx_em_view = self.rx_em.view(rx_dtype).view(
            self.payload_rows_max, self.row_view
        )
        scale_em_view = self.scale_em.view(torch.uint8).view(
            self.payload_rows_max, max(1, self.scale_n_i32 * 4)
        )[:, : self.scale_bytes]
        scale_em_i32 = self.scale_em.view(
            self.payload_rows_max, max(1, self.scale_n_i32)
        )
        return {
            "rx_em": rx_em_view,
            "scale_em": scale_em_view,
            "scale_em_i32": scale_em_i32,
            "idx_em": self.idx_em,
            "wts_em": self.wts_em,
            "srcmap_em": self.srcmap_em,
            "sorted_expert_ids": self.sorted_expert_ids,
            "tile_row_base": self.tile_row_base,
            "num_valid": self.num_valid,
            "dedup_rx": None,
        }


def _check_lds_capacity(cfg, arch=None):
    """Reject configs whose combine-kernel LDS overflows the GPU."""

    # Mirror make_combine_jit's LDS layout: two 8B-aligned i64[npes] tables.
    def _align(p, a):
        return (p + a - 1) // a * a

    ptr = 0
    ptr = _align(ptr, 8) + cfg.world_size * 8
    ptr = _align(ptr, 8) + cfg.world_size * 8
    lds_bytes = max(_align(ptr, 128), 128)

    arch = arch or get_rocm_arch()
    try:
        limit = get_lds_capacity_bytes(arch)
    except ValueError:
        return
    if lds_bytes > limit:
        raise RuntimeError(
            f"combine kernel LDS needs {lds_bytes} B "
            f"(2 x i64[world_size={cfg.world_size}] P2P tables + 128 B arena), "
            f"but device {arch} provides only {limit} B"
        )


class FlyDSLDispatchCombineIntraNodeOp:
    def __init__(
        self, config, group=None, *, gm_payload_arena=None, combine_input=None
    ):
        """``group``: process group of the intra-node EP ranks; it must be a
        CPU (gloo) group, since the allocation-size check and the IPC handle
        exchange run CPU-tensor collectives on it. With a group, the symmetric
        buffers are HIP IPC allocations exchanged over it and mori is not used.
        Without one they come from mori's shmem heap, for callers whose own
        kernels share them (e.g. MegaMoE v2).

        ``gm_payload_arena``: a GroupMajorPayloadArena for the group-major op's
        payload. ``combine_input``: (token int16, weight float32) symmetric
        combine-input buffers of another op whose calls never overlap this
        op's, to view instead of allocating. Both live on mori's heap, so they
        are only accepted without a group (MegaMoE v2 shares them that way).

        Every kernel for each launch geometry the op can pick for its shape is
        compiled here (see ``_preload_geometries``), so a live call
        never compiles while its peers wait in the kernel."""
        if group is not None and (
            gm_payload_arena is not None or combine_input is not None
        ):
            raise ValueError(
                "gm_payload_arena / combine_input are mori-heap buffers shared "
                "between ops; they are only supported without a group (an op "
                "with a group allocates its own HIP IPC buffers)"
            )
        self._shared_combine_input = combine_input
        self.cfg = config
        self._check_config()
        if config.tuning_table is None:
            self.load_tuning_config(config.tuning_config_path)
        # The current device unless ``config.device`` is set, as mori uses: the
        # EP rank need not be the device index (one visible GPU per process, a
        # strided EP group).
        self._dev = _resolve_device(config.device, None)
        r = config.rank
        if group is not None and (
            dist.get_rank(group=group) != r
            or dist.get_world_size(group=group) != config.world_size
        ):
            raise ValueError(
                f"group rank/size ({dist.get_rank(group=group)}/"
                f"{dist.get_world_size(group=group)}) != config "
                f"({r}/{config.world_size})"
            )
        self._heap = _make_heap(r, config.world_size, self._dev, group)

        error = None
        try:
            self._alloc_buffers()
        except Exception as exc:  # noqa: BLE001 - e.g. an OOM on one rank only
            error = exc
        # Every rank joins; if any failed, all raise and the heap is released.
        _publish_heap(self._heap, error)

        _p2p_srcs = {
            "_p2p_tok_off": self.shmem_tok_off,
            "_p2p_tis": self.shmem_tok_id_to_src,
            "_p2p_out_wts": self.shmem_disp_out_wts,
            "_p2p_out_idx": self.shmem_disp_out_idx,
            "_p2p_out_tok": self.shmem_disp_out_tok,
            "_p2p_recv_num": self.shmem_recv_tok_num,
            "_p2p_out_scales": self.shmem_out_scales,
            "_p2p_comb_inp": self.shmem_comb_inp_tok,
            "_p2p_comb_inp_wts": self.shmem_comb_inp_wts,
            "_p2p_xdb_mem": self.shmem_xdev_bar_mem,
        }
        for _attr, _src in _p2p_srcs.items():
            setattr(self, _attr, self._heap.p2p_table(_src))

        # Dispatch (encode) and combine (decode, Stage 3) must agree on this.
        self._effective_max_recv = config.effective_max_recv

        # JIT launchers; the launch handle each one returned on its first call;
        # the keys whose kernel is compiled (_preload_geometries).
        self._disp_jit_cache: dict[_DispatchKey, Any] = {}
        self._disp_compiled_cache: dict[_DispatchKey, Any] = {}
        self._comb_jit_cache: dict[_CombineKey, Any] = {}
        self._comb_compiled_cache: dict[_CombineKey, Any] = {}
        self._loaded: set[_DispatchKey | _CombineKey] = set()

        # Start at 1: a zero flag would satisfy the first wait and skip the sync.
        self._xdev_flag = torch.ones(1, dtype=torch.int64, device=self._dev)

        _fx_srcs = {
            "_fx_out_tok": self.shmem_disp_out_tok,
            "_fx_out_idx": self.shmem_disp_out_idx,
            "_fx_tok_off": self.shmem_tok_off,
            "_fx_recv_num": self.shmem_recv_tok_num,
            "_fx_dest_ctr": self.dest_pe_ctr,
            "_fx_disp_bar": self.disp_bar,
            "_fx_tok_map": self.dest_tok_map,
            "_fx_out_shmem_tok_id_to_src": self.shmem_tok_id_to_src,
            "_fx_out_total_recv": self.total_recv,
            "_fx_comb_inp": self.shmem_comb_inp_tok,
            "_fx_comb_out": self.shmem_comb_out_tok,
            "_fx_xdb_mem": self.shmem_xdev_bar_mem,
            "_fx_xdev_flag": self._xdev_flag,
            "_fx_comb_bar": self.comb_bar,
            "_fx_trecv": self.total_recv,
            "_fx_p2p_tok_off": self._p2p_tok_off,
            "_fx_p2p_out_tok_id_to_src": self._p2p_tis,
            "_fx_p2p_out_wts": self._p2p_out_wts,
            "_fx_p2p_out_idx": self._p2p_out_idx,
            "_fx_p2p_out_tok": self._p2p_out_tok,
            "_fx_p2p_recv_num": self._p2p_recv_num,
            "_fx_p2p_out_scales": self._p2p_out_scales,
            "_fx_out_scales": self.shmem_out_scales,
            "_fx_p2p_comb_inp": self._p2p_comb_inp,
            "_fx_p2p_comb_inp_wts": self._p2p_comb_inp_wts,
            "_fx_p2p_xdb_mem": self._p2p_xdb_mem,
            "_fx_comb_inp_wts": self.shmem_comb_inp_wts,
            "_fx_comb_out_wts": self.shmem_comb_out_wts,
            "_fx_packed_recv_count": self.packed_recv_count,
            "_fx_packed_recv_src_info": self.packed_recv_src_info,
            "_fx_disp_tok_map": self.disp_tok_to_ep_slot_map,
            "_fx_disp_grid_bar": self.disp_grid_bar,
            "_fx_disp_out_wts": self.shmem_disp_out_wts,
        }
        for _attr, _src in _fx_srcs.items():
            setattr(self, _attr, fx.Int64(_src.data_ptr()))
        self._fx_rank = fx.Int32(config.rank)

        self._gm = None
        if getattr(config, "enable_group_major", False):
            self._gm = FlyDSLDispatchGroupMajorOp(
                rank=config.rank,
                world_size=config.world_size,
                hidden_dim=config.hidden_dim,
                max_tok_per_rank=config.max_num_inp_token_per_rank,
                experts_per_rank=config.num_experts_per_rank,
                topk=config.num_experts_per_token,
                data_type=config.dispatch_dtype,
                unit_size=config.gm_unit_size,
                scale_dim=config.scale_dim,
                scale_type_size=config.scale_type_size,
                compact=config.gm_compact,
                indexed_payload=config.gm_indexed_payload,
                heap=self._heap,
                payload_arena=gm_payload_arena,
                device=self._dev.index,
            )
            # Fused dispatch and combine share one receive-count buffer.
            self._gm.total_recv = self.total_recv
        else:
            # Group-major ops (MegaMoE) run the fused paths and preload those
            # themselves (preload_combine_no_stage1).
            self._preload_geometries(
                [(config.dispatch_dtype, config.scale_bytes > 0)],
                [self._default_variant()],
            )

        self._fx_tis = self._fx_out_shmem_tok_id_to_src
        if group is not None:
            torch.cuda.synchronize(self._dev)
        self._heap.barrier()

    def combine_output(self, rows):
        """The first ``rows`` rows of the combine output buffer, as [rows, token view dim]."""
        cfg = self.cfg
        return (
            self.shmem_comb_out_tok.view(torch.int8)[: rows * cfg.combine_token_bytes]
            .view(cfg.combine_dtype)
            .view(rows, cfg.combine_token_view_dim)
        )

    def load_tuning_config(self, path=None):
        """Build and attach the geometry tuning table for this op's shape."""
        self.cfg.tuning_table = build_geometry_tuning_table_for_config(self.cfg, path)
        return self.cfg.tuning_table

    def _sym(self, shape, dtype):
        """A zero-filled tensor on the op's symmetric heap; the peers can
        address it once the heap is published."""
        t = self._heap.create_tensor(shape, dtype)
        t.zero_()
        return t

    def close(self):
        """Release the op's symmetric buffers. Collective over the op's group
        (on mori's heap a no-op: mori owns that memory). The op is unusable
        afterwards."""
        self._heap.close()

    def _launch_geometries(self, phase):
        """Every (block_num, warp_num_per_block) a call can resolve to for this
        op's shape (see ``_resolve_launch_geometry``): each tuned row's, or the
        default without rows, capped at the CU count. Empty when the config
        pins the geometry (that pair is compiled on first use)."""
        cfg = self.cfg
        if phase == "dispatch":
            pinned = (cfg.dispatch_block_num, cfg.dispatch_warp_num_per_block)
            default = (_DEFAULT_DISPATCH_BLOCK_NUM, _DEFAULT_DISPATCH_WARP_NUM)
        else:
            pinned = (cfg.combine_block_num, cfg.combine_warp_num_per_block)
            default = (_DEFAULT_COMBINE_BLOCK_NUM, _DEFAULT_COMBINE_WARP_NUM)
        if pinned != (None, None):
            return []
        table = cfg.tuning_table
        rows = getattr(table, phase) if table is not None else {}
        geoms = rows.values() if rows else [default]
        return sorted({_cap_block_num(g) for g in geoms})

    def _preload_geometries(self, dispatch_variants, combine_variants):
        """Compile, without launching, the dispatch kernel of each
        (dtype, with_scales) in *dispatch_variants* and the combine kernel of
        each ``_CombineVariant`` in *combine_variants*, for every launch
        geometry of the shape. Not collective."""
        for dtype, with_scales in dispatch_variants:
            for bn, wpb in self._launch_geometries("dispatch"):
                self._preload_dispatch(_DispatchKey(dtype, with_scales, bn, wpb))
        for variant in combine_variants:
            for bn, wpb in self._launch_geometries("combine"):
                self._preload_combine(_CombineKey(variant, bn, wpb))

    def _dispatch_args(self, inp, idx, wts, scales, prx, cur_tok, stream, ptr=int):
        """Dispatch launcher arguments; *ptr* wraps the per-call pointers
        (``fx.Int64`` to compile, ``int`` to call a compiled one)."""
        return (
            ptr(inp),
            ptr(idx),
            ptr(wts),
            self._fx_tok_map,
            self._fx_tok_off,
            self._fx_dest_ctr,
            self._fx_disp_bar,
            self._fx_recv_num,
            self._fx_out_total_recv,
            self._fx_p2p_tok_off,
            self._fx_p2p_out_tok,
            self._fx_p2p_out_tok_id_to_src,
            self._fx_p2p_out_idx,
            self._fx_p2p_out_wts,
            self._fx_p2p_recv_num,
            ptr(scales),
            self._fx_p2p_out_scales,
            self._fx_out_tok,
            self._fx_out_idx,
            self._fx_out_shmem_tok_id_to_src,
            fx.Int64(prx),
            self._fx_packed_recv_count if self.cfg.enable_std_moe else fx.Int64(0),
            self._fx_packed_recv_src_info,
            self._fx_disp_tok_map,
            self._fx_disp_grid_bar,
            cur_tok,
            stream,
        )

    def _preload_dispatch(self, key):
        """Compile the dispatch kernel of *key* without launching it
        (placeholder pointers)."""
        if key in self._loaded:
            return
        stream = torch.cuda.current_stream(self._dev)
        _preload_compiled(
            self._get_dispatch_jit(key),
            *self._dispatch_args(0, 0, 0, 0, 0, 0, stream, ptr=fx.Int64),
        )
        self._loaded.add(key)

    def _launch_dispatch(self, key, *ptrs_and_count, stream):
        compiled = self._disp_compiled_cache.get(key)
        if compiled is not None:
            compiled(*self._dispatch_args(*ptrs_and_count, stream))
            return
        if key not in self._loaded:
            # The first call of a dtype / scales variant: compile its kernel for
            # every launch geometry of the shape, not just this one.
            self._preload_geometries([(key.dtype, key.with_scales)], [])
            self._preload_dispatch(key)  # a geometry the config pins
        # Launches the compiled kernel and returns its fast launch handle.
        self._disp_compiled_cache[key] = flyc.compile(
            self._get_dispatch_jit(key),
            *self._dispatch_args(*ptrs_and_count, stream, ptr=fx.Int64),
        )

    def _combine_variant(
        self,
        dtype,
        *,
        enable_weights,
        fp8_direct_cast,
        blockwise_fp8,
        skip_stage1,
        mask_topk_ids,
        post_norm=False,
        post_norm_zero_centered=False,
    ):
        cfg = self.cfg
        # The plain combine of bf16 / fp32 rows (Stage 1 run here, no cast, no
        # StdMoE) copies whole rows and reduces in 16-byte vectors.
        fast_path = (
            not cfg.zero_copy
            and not skip_stage1
            and not cfg.enable_std_moe
            and not fp8_direct_cast
            and dtype in (torch.bfloat16, torch.float32)
        )
        return _CombineVariant(
            dtype,
            bool(enable_weights),
            bool(fp8_direct_cast),
            bool(blockwise_fp8),
            bool(skip_stage1),
            bool(mask_topk_ids),
            fast_path,
            bool(post_norm),
            bool(post_norm) and bool(post_norm_zero_centered),
        )

    def _default_variant(self):
        """The combine ``combine(x, None, ids)`` runs with the configured
        combine dtype (the call ATOM makes)."""
        cfg = self.cfg
        return self._combine_variant(
            cfg.combine_dtype,
            enable_weights=cfg.enable_std_moe,
            fp8_direct_cast=cfg.combine_quant_type == "fp8_direct_cast"
            and cfg.combine_dtype == torch.bfloat16,
            blockwise_fp8=False,
            skip_stage1=False,
            mask_topk_ids=False,
        )

    def _get_combine_jit(self, key):
        fn = self._comb_jit_cache.get(key)
        if fn is None:
            cfg, v = self.cfg, key.variant
            fn = _make_combine_jit(
                npes=cfg.world_size,
                experts_per_token=cfg.num_experts_per_token,
                hidden_dim=cfg.hidden_dim,
                max_tok_per_rank=cfg.max_num_inp_token_per_rank,
                block_num=key.block_num,
                warp_num_per_block=key.warp_num_per_block,
                data_type=v.dtype,
                enable_weights=v.enable_weights,
                enable_std_moe=bool(cfg.enable_std_moe),
                zero_copy=bool(cfg.zero_copy),
                skip_stage1=v.skip_stage1,
                fp8_direct_cast=v.fp8_direct_cast,
                blockwise_fp8_transport=v.blockwise_fp8,
                # Must match dispatch's encoding stride so tok_map decode lines up.
                max_recv=self._effective_max_recv,
                mask_topk_ids=v.mask_topk_ids,
                fast_path=v.fast_path,
                post_norm=v.post_norm,
                post_norm_zero_centered=v.post_norm_zero_centered,
            )
            self._comb_jit_cache[key] = fn
        return fn

    def _combine_args(
        self,
        inp,
        wts,
        prx,
        cur_tok,
        stream,
        tok_map=None,
        ptr=int,
        route_wts=0,
        norm_gain=0,
        norm_eps=0.0,
    ):
        """Combine launcher arguments; *ptr* as in ``_dispatch_args``. The last
        three are the post-GEMM2 RMSNorm's route weights, gain and epsilon (unused,
        zero, without it)."""
        return (
            ptr(inp),
            self._fx_comb_inp,
            self._fx_comb_out,
            self._fx_xdb_mem,
            self._fx_xdev_flag,
            self._fx_tok_map if tok_map is None else tok_map,
            self._fx_comb_bar,
            self._fx_trecv,
            self._fx_out_shmem_tok_id_to_src,
            self._fx_p2p_comb_inp,
            self._fx_p2p_xdb_mem,
            ptr(wts),
            self._fx_comb_inp_wts,
            self._fx_comb_out_wts,
            self._fx_p2p_comb_inp_wts,
            ptr(prx),
            self._fx_disp_tok_map,
            self._fx_disp_out_wts,
            cur_tok,
            self._fx_rank,
            ptr(route_wts),
            ptr(norm_gain),
            fx.Float32(norm_eps),
            stream,
        )

    def _preload_combine(self, key):
        """Compile the combine kernel of *key* without launching it
        (placeholder pointers)."""
        if key in self._loaded:
            return
        stream = torch.cuda.current_stream(self._dev)
        _preload_compiled(
            self._get_combine_jit(key),
            *self._combine_args(0, 0, 0, 0, stream, ptr=fx.Int64),
        )
        self._loaded.add(key)

    def _launch_combine_kernel(
        self,
        key,
        inp,
        wts,
        prx,
        cur_tok,
        stream,
        tok_map,
        route_wts_ptr=0,
        norm_gain_ptr=0,
        norm_eps=0.0,
    ):
        compiled = self._comb_compiled_cache.get(key)
        if compiled is not None:
            compiled(
                *self._combine_args(
                    inp,
                    wts,
                    prx,
                    cur_tok,
                    stream,
                    tok_map,
                    route_wts=route_wts_ptr,
                    norm_gain=norm_gain_ptr,
                    norm_eps=norm_eps,
                )
            )
            return
        if key not in self._loaded:
            # The first call of a variant: compile it for every launch geometry.
            self._preload_geometries([], [key.variant])
            self._preload_combine(key)  # a geometry the config pins
        # Launches the compiled kernel and returns its fast launch handle (the
        # AOT cache's entry for a fused combine, if it has one).
        self._comb_compiled_cache[key] = _compile_and_keep(
            self._get_combine_jit(key),
            *self._combine_args(
                inp,
                wts,
                prx,
                cur_tok,
                stream,
                tok_map,
                ptr=fx.Int64,
                route_wts=route_wts_ptr,
                norm_gain=norm_gain_ptr,
                norm_eps=norm_eps,
            ),
        )

    @staticmethod
    def _legacy_token_bytes(cfg):
        return (
            cfg.hidden_dim * cfg.max_token_type_size
            if cfg.max_token_type_size > 0
            else 0
        )

    @classmethod
    def combine_input_numel(cls, cfg):
        """Elements of the (int16 token, float32 weight) combine input for ``cfg``."""
        k = cfg.num_experts_per_token
        mr_worst = cfg.max_recv
        # Size combine input for both sender-major and fused dest_lid*topk layouts.
        mr_worst_inp = max(mr_worst, cfg.max_num_inp_token_per_rank * k)
        comb_tb = max(cfg.combine_token_bytes, cls._legacy_token_bytes(cfg))
        return (mr_worst_inp * comb_tb + 1) // 2, mr_worst * k

    @classmethod
    def allocate_combine_input(cls, cfgs):
        """A zeroed symmetric combine input large enough for every config in ``cfgs``,
        for ops whose calls never overlap to share (``combine_input=``)."""
        tok, wts = (max(n) for n in zip(*(cls.combine_input_numel(c) for c in cfgs)))
        return _zeroed_sym((tok,), torch.int16), _zeroed_sym((wts,), torch.float32)

    def _alloc_buffers(self):
        cfg = self.cfg
        npes = cfg.world_size
        k = cfg.num_experts_per_token
        mt = cfg.max_num_inp_token_per_rank
        mr = cfg.effective_max_recv

        legacy_tb = self._legacy_token_bytes(cfg)
        disp_tb = max(cfg.dispatch_token_bytes, legacy_tb)
        comb_tb = max(cfg.combine_token_bytes, legacy_tb)
        tok_i16_mr = (mr * disp_tb + 1) // 2  # dispatch output (dispatch_dtype)
        tok_i16_mr_worst, wts_mr_worst = self.combine_input_numel(cfg)
        tok_i16_mt = (mt * comb_tb + 1) // 2  # combine output (combine_dtype)

        self.shmem_disp_out_tok = self._sym((tok_i16_mr,), torch.int16)
        self.shmem_disp_out_wts = self._sym((mr * k,), torch.float32)
        self.shmem_disp_out_idx = self._sym((mr * k,), torch.int32)
        scale_total = mr * cfg.scale_bytes if cfg.scale_bytes > 0 else 1
        self.shmem_out_scales = self._sym((scale_total,), torch.int8)
        self.shmem_tok_off = self._sym((1,), torch.int32)
        self.shmem_recv_tok_num = self._sym((npes,), torch.int32)
        self.shmem_tok_id_to_src = self._sym((mr,), torch.int32)
        if self._shared_combine_input is None:
            self.shmem_comb_inp_tok = self._sym((tok_i16_mr_worst,), torch.int16)
            self.shmem_comb_inp_wts = self._sym((wts_mr_worst,), torch.float32)
        else:
            tok, wts = self._shared_combine_input
            if tok.numel() < tok_i16_mr_worst or wts.numel() < wts_mr_worst:
                raise ValueError(
                    "the shared combine input is smaller than this op needs"
                )
            self.shmem_comb_inp_tok = tok[:tok_i16_mr_worst]
            self.shmem_comb_inp_wts = wts[:wts_mr_worst]
            self.shmem_comb_inp_tok.zero_()
            self.shmem_comb_inp_wts.zero_()
        self.shmem_comb_out_tok = self._sym((tok_i16_mt,), torch.int16)
        self.shmem_comb_out_wts = self._sym((mt * k,), torch.float32)
        self.shmem_xdev_bar_mem = self._sym((npes,), torch.int64)

        self.dest_pe_ctr = torch.zeros(npes, dtype=torch.int32, device=self._dev)
        # Zeroed row the fast combine reads for top-k slots with no contribution.
        self._zero_row = torch.zeros(
            max(comb_tb, 16), dtype=torch.int8, device=self._dev
        )
        self.disp_bar = torch.zeros(1, dtype=torch.int32, device=self._dev)
        self.comb_bar = torch.zeros(1, dtype=torch.int32, device=self._dev)
        self.total_recv = torch.zeros(1, dtype=torch.int32, device=self._dev)
        sentinel = cfg.world_size * mr
        self.dest_tok_map = torch.full(
            (mt * k,), sentinel, dtype=torch.int32, device=self._dev
        )

        if cfg.enable_std_moe:
            epr = cfg.num_experts_per_rank
            max_tok_per_expert = cfg.max_recv
            self.packed_recv_count = torch.zeros(
                epr, dtype=torch.int32, device=self._dev
            )
            self.packed_recv_src_info = torch.zeros(
                epr * max_tok_per_expert, dtype=torch.int32, device=self._dev
            )
            self.disp_tok_to_ep_slot_map = torch.full(
                (mr * k,), -1, dtype=torch.int64, device=self._dev
            )
            self.disp_grid_bar = torch.zeros(1, dtype=torch.int64, device=self._dev)
        else:
            self.packed_recv_count = torch.zeros(1, dtype=torch.int32, device=self._dev)
            self.packed_recv_src_info = torch.zeros(
                1, dtype=torch.int32, device=self._dev
            )
            self.disp_tok_to_ep_slot_map = torch.zeros(
                1, dtype=torch.int64, device=self._dev
            )
            self.disp_grid_bar = torch.zeros(1, dtype=torch.int64, device=self._dev)

    def _check_config(self):
        """Static check of ``self.cfg``; runs before any GPU alloc."""
        self.check_config(self.cfg)

    @staticmethod
    def check_config(cfg, arch=None):
        """Raise (``ValueError`` / ``NotImplementedError`` / ``RuntimeError``)
        if this op cannot serve ``cfg`` on ``arch`` (default: the current GPU).

        Allocates nothing, so a caller can use it to pick an implementation
        before building the op (``MoriAll2AllManager`` does)."""
        if not isinstance(cfg.rank, int) or cfg.rank < 0:
            raise ValueError(f"rank must be a non-negative int, got {cfg.rank!r}")
        if not isinstance(cfg.world_size, int) or cfg.world_size <= 0:
            raise ValueError(
                f"world_size must be a positive int, got {cfg.world_size!r}"
            )
        if cfg.rank >= cfg.world_size:
            raise ValueError(f"rank({cfg.rank}) must be < world_size({cfg.world_size})")
        if cfg.world_size > _MAX_INTRANODE_NPES:
            raise ValueError(
                f"world_size={cfg.world_size} exceeds intranode limit "
                f"_MAX_INTRANODE_NPES={_MAX_INTRANODE_NPES} (single-node GPU count); "
                "use an inter-node dispatch/combine op for world_size > 8"
            )

        if cfg.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {cfg.hidden_dim}")
        if cfg.max_num_inp_token_per_rank <= 0:
            raise ValueError(
                f"max_num_inp_token_per_rank must be positive, got {cfg.max_num_inp_token_per_rank}"
            )
        if cfg.num_experts_per_rank <= 0:
            raise ValueError(
                f"num_experts_per_rank must be positive, got {cfg.num_experts_per_rank}"
            )
        if cfg.num_experts_per_token <= 0:
            raise ValueError(
                f"num_experts_per_token must be positive, got {cfg.num_experts_per_token}"
            )
        if cfg.max_token_type_size < 0:
            raise ValueError(
                f"max_token_type_size must be non-negative, got {cfg.max_token_type_size}"
            )
        # k <= 64: ballot only covers 64 warp lanes.
        if cfg.num_experts_per_token > 64:
            raise ValueError(
                f"num_experts_per_token={cfg.num_experts_per_token} exceeds the warp-lane budget (64)"
            )

        if cfg.dispatch_dtype not in _SUPPORTED_TOK_DTYPES:
            raise ValueError(
                f"dispatch_dtype={cfg.dispatch_dtype} not supported. Supported: {_SUPPORTED_TOK_DTYPES}"
            )
        if cfg.combine_dtype not in _SUPPORTED_TOK_DTYPES:
            raise ValueError(
                f"combine_dtype={cfg.combine_dtype} not supported. Supported: {_SUPPORTED_TOK_DTYPES}"
            )
        if cfg.combine_quant_type not in _SUPPORTED_QUANT_TYPES:
            raise ValueError(
                f"combine_quant_type={cfg.combine_quant_type!r} not supported. Supported: {_SUPPORTED_QUANT_TYPES}"
            )
        if cfg.stage2_p2p_quant not in _SUPPORTED_STAGE2_P2P_QUANT_TYPES:
            raise ValueError(
                f"stage2_p2p_quant={cfg.stage2_p2p_quant!r} not supported. "
                f"Supported: {_SUPPORTED_STAGE2_P2P_QUANT_TYPES}"
            )
        if cfg.stage2_p2p_quant != "none" and cfg.combine_dtype != torch.bfloat16:
            raise ValueError("stage2_p2p_quant requires combine_dtype=torch.bfloat16")
        if cfg.stage2_p2p_quant != "none" and cfg.combine_quant_type != "none":
            raise ValueError(
                "stage2_p2p_quant and combine_quant_type are mutually exclusive"
            )
        if (
            cfg.combine_quant_type == "fp8_direct_cast"
            and cfg.combine_dtype != torch.bfloat16
        ):
            raise ValueError(
                f"combine_quant_type='fp8_direct_cast' requires combine_dtype=bfloat16 "
                f"(external dtype), got {cfg.combine_dtype}"
            )

        if cfg.combine_quant_type == "fp8_direct_cast" and cfg.enable_std_moe:
            raise NotImplementedError(
                "combine_quant_type='fp8_direct_cast' is not supported with "
                "enable_std_moe=True (asymmetric I/O dtypes not yet wired)"
            )

        if cfg.combine_quant_type == "fp8_direct_cast" and cfg.zero_copy:
            raise ValueError(
                "combine_quant_type='fp8_direct_cast' is incompatible with "
                "zero_copy=True (use_external_inp_buf=False): zero_copy "
                "skips Stage 1 where the bf16->fp8 cast lives."
            )

        for _tag, _tb, _dt in (
            ("dispatch", cfg.dispatch_token_bytes, cfg.dispatch_dtype),
            ("combine", cfg.combine_token_bytes, cfg.combine_dtype),
        ):
            if _tb % _TOK_BYTES_ALIGN != 0:
                raise ValueError(
                    f"{_tag} token row bytes ({_tb}) must be a multiple of "
                    f"{_TOK_BYTES_ALIGN} for v4i32 vector loads; check hidden_dim "
                    f"({cfg.hidden_dim}) and {_tag}_dtype ({_dt})"
                )

        # max_total_recv_tokens: 0 disables; >0 needs every rank >= 1 slot.
        if cfg.max_total_recv_tokens < 0:
            raise ValueError(
                f"max_total_recv_tokens must be non-negative, got {cfg.max_total_recv_tokens}"
            )
        if cfg.max_total_recv_tokens > 0:
            lo = cfg.world_size
            hi = cfg.world_size * cfg.max_num_inp_token_per_rank
            if cfg.max_total_recv_tokens < lo:
                raise ValueError(
                    f"max_total_recv_tokens={cfg.max_total_recv_tokens} < "
                    f"world_size={lo}; every rank must receive at least one slot"
                )
            if cfg.max_total_recv_tokens > hi:
                import warnings

                warnings.warn(
                    f"max_total_recv_tokens={cfg.max_total_recv_tokens} exceeds the "
                    f"worst case {hi} (= world_size * max_num_inp_token_per_rank); "
                    f"clamping to {hi}.  effective_max_recv_per_rank will be "
                    f"{cfg.max_num_inp_token_per_rank} (M).",
                    stacklevel=2,
                )

        if cfg.scale_dim < 0 or cfg.scale_type_size < 0:
            raise ValueError(
                f"scale_dim/scale_type_size must be non-negative, got "
                f"({cfg.scale_dim}, {cfg.scale_type_size})"
            )
        if (cfg.scale_dim == 0) != (cfg.scale_type_size == 0):
            raise ValueError(
                "scale_dim and scale_type_size must be both zero or both "
                f"positive, got ({cfg.scale_dim}, {cfg.scale_type_size})"
            )
        # The token-major dispatch (no StdMoE) moves a row's scales with one
        # 4-byte word per lane.
        if not cfg.enable_std_moe and cfg.scale_bytes > _MAX_TOKMAJOR_SCALE_BYTES:
            raise ValueError(
                f"scales of {cfg.scale_bytes} B per row exceed the token-major "
                f"dispatch limit ({_MAX_TOKMAJOR_SCALE_BYTES} B)"
            )
        # Both dispatch kernels move a row's scales as 4-byte words, at a
        # stride of ceil(scale_bytes / 4) words, while dispatch() returns them
        # at scale_bytes per row (and sizes the receive buffer so). The
        # group-major path pads its rows to whole words itself.
        if not cfg.enable_group_major and cfg.scale_bytes % 4:
            raise ValueError(
                f"scales of {cfg.scale_bytes} B per row (scale_dim="
                f"{cfg.scale_dim} x scale_type_size={cfg.scale_type_size}) "
                "are not a whole number of 4-byte words"
            )

        # expert_id (= dest_pe * experts_per_rank + local) must fit i32.
        total_experts = cfg.world_size * cfg.num_experts_per_rank
        if total_experts > (1 << 31) - 1:
            raise ValueError(
                f"total experts ({cfg.world_size} * {cfg.num_experts_per_rank} = {total_experts}) "
                "exceeds int32 range"
            )

        _check_lds_capacity(cfg, arch)

    def _check_tensor_device(self, name, t):
        if not torch.is_tensor(t):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(t)}")
        if not t.is_cuda:
            raise ValueError(f"{name} must live on CUDA, got device={t.device}")
        if t.device != self._dev:
            raise ValueError(
                f"{name}.device={t.device} is not the op's device {self._dev}"
            )

    def _check_dispatch_inputs(self, input, weights, scales, indices, packed_recv_x):
        cfg = self.cfg
        self._check_tensor_device("input", input)
        self._check_tensor_device("weights", weights)
        self._check_tensor_device("indices", indices)

        if input.dim() != 2:
            raise ValueError(
                f"input must be 2-D (cur_tok, hidden_dim), got shape {tuple(input.shape)}"
            )
        cur_tok = input.shape[0]
        if cur_tok > cfg.max_num_inp_token_per_rank:
            raise ValueError(
                f"input rows={cur_tok} exceeds cfg.max_num_inp_token_per_rank="
                f"{cfg.max_num_inp_token_per_rank} (would OOB-write into shmem)"
            )
        # Shared buffers are sized for the configured dispatch dtype.
        if input.dtype != cfg.dispatch_dtype:
            raise ValueError(
                f"dispatch input.dtype={input.dtype} != cfg.dispatch_dtype="
                f"{cfg.dispatch_dtype}; buffers are sized for the pinned dispatch dtype"
            )
        expected_hdim = cfg.dispatch_token_view_dim
        if input.shape[1] != expected_hdim:
            raise ValueError(
                f"input.shape[1]={input.shape[1]} != expected {expected_hdim} "
                f"(hidden_dim={cfg.hidden_dim}, dispatch_dtype={cfg.dispatch_dtype})"
            )

        if weights.dim() != 2:
            raise ValueError(
                f"weights must be 2-D (cur_tok, k), got shape {tuple(weights.shape)}"
            )
        if weights.shape != (cur_tok, cfg.num_experts_per_token):
            raise ValueError(
                f"weights.shape={tuple(weights.shape)} != expected "
                f"({cur_tok}, {cfg.num_experts_per_token})"
            )
        if weights.dtype != torch.float32:
            raise ValueError(f"weights.dtype={weights.dtype} must be torch.float32")

        if indices.dim() != 2:
            raise ValueError(
                f"indices must be 2-D (cur_tok, k), got shape {tuple(indices.shape)}"
            )
        if indices.shape != (cur_tok, cfg.num_experts_per_token):
            raise ValueError(
                f"indices.shape={tuple(indices.shape)} != expected "
                f"({cur_tok}, {cfg.num_experts_per_token})"
            )
        if indices.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"indices.dtype={indices.dtype} must be int32 or int64")

        # A scales tensor needs scale_dim>0 and scale_type_size>0. The reverse
        # is optional, as in mori: a handle configured with scales may
        # dispatch a call without them (e.g. a bf16 wire); that call moves
        # no scales and returns None for them.
        if scales is not None and cfg.scale_bytes == 0:
            raise ValueError(
                "dispatch got a scales tensor but cfg.scale_dim="
                f"{cfg.scale_dim} / cfg.scale_type_size={cfg.scale_type_size} "
                "disable the scales path"
            )
        if scales is not None:
            self._check_tensor_device("scales", scales)
            if scales.dim() != 2:
                raise ValueError(f"scales must be 2-D, got shape {tuple(scales.shape)}")
            row_bytes = scales.shape[1] * scales.element_size()
            if scales.shape[0] != cur_tok or row_bytes != cfg.scale_bytes:
                raise ValueError(
                    f"scales row-bytes={row_bytes} (shape={tuple(scales.shape)}, "
                    f"elem={scales.element_size()}B) does not match cfg.scale_bytes="
                    f"{cfg.scale_bytes}; expected ({cur_tok}, ...) totalling "
                    f"{cfg.scale_bytes}B per row"
                )

        if packed_recv_x is not None:
            self._check_tensor_device("packed_recv_x", packed_recv_x)
            if not cfg.enable_std_moe:
                raise ValueError(
                    "packed_recv_x is only consumed when cfg.enable_std_moe=True"
                )
            expected_rows = cfg.num_experts_per_rank * cfg.max_recv
            if packed_recv_x.shape[0] != expected_rows:
                raise ValueError(
                    f"packed_recv_x.shape[0]={packed_recv_x.shape[0]} != "
                    f"num_experts_per_rank * max_recv = {expected_rows}"
                )

    def _check_combine_inputs(
        self, input, weights, indices, packed_recv_x, strict_input_dtype: bool = True
    ):
        cfg = self.cfg
        self._check_tensor_device("input", input)

        if input.dim() != 2:
            raise ValueError(
                f"combine input must be 2-D, got shape {tuple(input.shape)}"
            )
        # The fused skip-stage1 path treats input as a placeholder.
        if strict_input_dtype and input.dtype != cfg.combine_dtype:
            raise ValueError(
                f"combine input.dtype={input.dtype} != cfg.combine_dtype="
                f"{cfg.combine_dtype}; buffers are sized for the pinned combine dtype"
            )
        view_dtype = input.dtype if strict_input_dtype else cfg.combine_dtype
        expected_hdim = _token_view_dim_for(view_dtype, cfg.hidden_dim)
        if input.shape[1] != expected_hdim:
            raise ValueError(
                f"combine input.shape[1]={input.shape[1]} != expected "
                f"{expected_hdim} (hidden_dim={cfg.hidden_dim}, dtype={view_dtype})"
            )
        if input.shape[0] > cfg.max_recv:
            raise ValueError(
                f"combine input rows={input.shape[0]} exceeds max_recv={cfg.max_recv}"
            )

        if weights is not None:
            self._check_tensor_device("weights", weights)
            if weights.dim() != 2 or weights.shape[1] != cfg.num_experts_per_token:
                raise ValueError(
                    f"combine weights must be (max_recv, {cfg.num_experts_per_token}), "
                    f"got shape {tuple(weights.shape)}"
                )
            if weights.dtype != torch.float32:
                raise ValueError(
                    f"combine weights.dtype={weights.dtype} must be torch.float32"
                )

        if indices is not None:
            self._check_tensor_device("indices", indices)
            if indices.dim() != 2 or indices.shape[1] != cfg.num_experts_per_token:
                raise ValueError(
                    f"combine indices must be (max_recv, {cfg.num_experts_per_token}), "
                    f"got shape {tuple(indices.shape)}"
                )
            if indices.dtype not in (torch.int32, torch.int64):
                raise ValueError(
                    f"combine indices.dtype={indices.dtype} must be int32/int64"
                )

        if packed_recv_x is not None:
            self._check_tensor_device("packed_recv_x", packed_recv_x)
            if not cfg.enable_std_moe:
                raise ValueError(
                    "packed_recv_x is only consumed when cfg.enable_std_moe=True"
                )

    def _get_dispatch_jit(self, key):
        fn = self._disp_jit_cache.get(key)
        if fn is None:
            cfg = self.cfg
            fn = make_dispatch_jit(
                rank=cfg.rank,
                npes=cfg.world_size,
                experts_per_rank=cfg.num_experts_per_rank,
                experts_per_token=cfg.num_experts_per_token,
                hidden_dim=cfg.hidden_dim,
                max_tok_per_rank=cfg.max_num_inp_token_per_rank,
                block_num=key.block_num,
                warp_num_per_block=key.warp_num_per_block,
                data_type=key.dtype,
                scale_dim=cfg.scale_dim if key.with_scales else 0,
                scale_type_size=cfg.scale_type_size if key.with_scales else 0,
                enable_std_moe=cfg.enable_std_moe,
                max_recv=self._effective_max_recv,
            )
            self._disp_jit_cache[key] = fn
        return fn

    def dispatch(
        self,
        input,
        weights,
        scales,
        indices,
        packed_recv_x=None,
    ):
        """Intranode dispatch. Launch geometry is resolved from cfg:
        cfg.dispatch_block_num/warp (user-pinned) > tuning table > default."""
        self._check_dispatch_inputs(input, weights, scales, indices, packed_recv_x)
        cfg = self.cfg
        d_dtype = input.dtype
        inp_cur_tok = input.shape[0]
        bn, wpb = _resolve_launch_geometry(
            "dispatch",
            cfg.dispatch_block_num,
            cfg.dispatch_warp_num_per_block,
            cfg.tuning_table,
            inp_cur_tok,
            _DEFAULT_DISPATCH_BLOCK_NUM,
            _DEFAULT_DISPATCH_WARP_NUM,
        )
        _check_block_num_resident("dispatch", bn)
        with_scales = scales is not None
        self._last_inp_cur_tok = inp_cur_tok
        stream = torch.cuda.current_stream()
        inp_c = input if input.is_contiguous() else input.contiguous()
        wts_c = weights if weights.is_contiguous() else weights.contiguous()
        idx_c = (
            indices
            if (indices.dtype == torch.int32 and indices.is_contiguous())
            else indices.to(torch.int32).contiguous()
        )

        sc_ptr = scales.data_ptr() if scales is not None else 0
        prx_ptr = packed_recv_x.data_ptr() if packed_recv_x is not None else 0

        if cfg.enable_std_moe:
            self.packed_recv_count.zero_()

        self._launch_dispatch(
            _DispatchKey(d_dtype, with_scales, bn, wpb),
            inp_c.data_ptr(),
            idx_c.data_ptr(),
            wts_c.data_ptr(),
            sc_ptr,
            prx_ptr,
            inp_cur_tok,
            stream=stream,
        )

        mr = cfg.effective_max_recv
        k = cfg.num_experts_per_token

        out_token_bytes = _token_bytes_for(d_dtype, cfg.hidden_dim)
        out_view_dim = _token_view_dim_for(d_dtype, cfg.hidden_dim)
        out_tok = (
            self.shmem_disp_out_tok.view(torch.int8)[: mr * out_token_bytes]
            .view(d_dtype)
            .view(mr, out_view_dim)
        )
        out_wts = self.shmem_disp_out_wts.view(mr, k)
        out_idx = self.shmem_disp_out_idx.view(mr, k)
        out_scales = None
        if with_scales:
            out_scales = (
                self.shmem_out_scales[: mr * cfg.scale_bytes]
                .view(scales.dtype)
                .view(mr, scales.shape[1])
            )

        result = (out_tok, out_wts, out_scales, out_idx, self.total_recv)
        if cfg.enable_std_moe:
            epr = cfg.num_experts_per_rank
            result = result + (
                self.packed_recv_count[:epr],
                self.packed_recv_src_info,
            )
        return result

    def _resolve_cur_tok(self, cur_tok, who):
        """cur_tok explicit or the last dispatch()'s input count; validated in range."""
        if cur_tok is None:
            cur_tok = getattr(self, "_last_inp_cur_tok", None)
            if cur_tok is None:
                raise ValueError(
                    f"{who} requires an explicit cur_tok or a preceding dispatch() on this op "
                    "(cur_tok defaults to the dispatch input.shape[0])."
                )
        mt = self.cfg.max_num_inp_token_per_rank
        if cur_tok < 0 or cur_tok > mt:
            raise ValueError(
                f"cur_tok={cur_tok} out of range [0, max_num_inp_token_per_rank={mt}]"
            )
        return cur_tok

    def _launch_combine(
        self,
        input,
        weights,
        indices,
        packed_recv_x,
        cur_tok,
        enable_weights,
        skip_stage1,
        stage2_p2p_quant=None,
        post_norm=None,
        post_norm_zero_centered=False,
    ):
        """Launch regular or skip-stage1 combine."""
        cfg = self.cfg
        stream = torch.cuda.current_stream()
        # skip_stage1 treats input as a placeholder -> relax the dtype check.
        self._check_combine_inputs(
            input, weights, indices, packed_recv_x, strict_input_dtype=not skip_stage1
        )
        norm = post_norm is not None
        zero_centered = norm and bool(post_norm_zero_centered)
        if norm:
            norm_weight, norm_eps, route_wts = post_norm
            self._check_post_norm(
                norm_weight, norm_eps, route_wts, skip_stage1, cur_tok
            )

        # fp8_direct_cast fires only when cfg asks AND launch dtype is bf16.
        fp8_dc = (
            cfg.combine_quant_type == "fp8_direct_cast"
            and input.dtype == torch.bfloat16
        )
        p2p_quant = (
            cfg.stage2_p2p_quant if stage2_p2p_quant is None else stage2_p2p_quant
        )
        if p2p_quant not in _SUPPORTED_STAGE2_P2P_QUANT_TYPES:
            raise ValueError(
                f"stage2_p2p_quant={p2p_quant!r} not supported. "
                f"Supported: {_SUPPORTED_STAGE2_P2P_QUANT_TYPES}"
            )
        blockwise_fp8 = skip_stage1 and p2p_quant == "fp8_blockwise_1x32"
        # Fused-upstream combine: top-k ids mask never-dispatched (-1) slots.
        mask_topk_ids = skip_stage1 and indices is not None and not cfg.zero_copy
        if mask_topk_ids and (
            indices.dtype != torch.int32 or not indices.is_contiguous()
        ):
            raise ValueError("combine_no_stage1 indices must be contiguous int32")
        if skip_stage1:
            # placeholder input: pre-cast to fp8 so the kernel dtype + out view match.
            if fp8_dc and input.dtype != torch.float8_e4m3fn:
                inp_c = input.to(torch.float8_e4m3fn).contiguous()
            else:
                inp_c = input if input.is_contiguous() else input.contiguous()
            c_dtype = torch.float8_e4m3fn if fp8_dc else input.dtype
        else:
            # Zero-copy contract: peers read shmem_comb_inp_tok; any other pointer is a bug.
            if cfg.zero_copy and input.data_ptr() != self.shmem_comb_inp_tok.data_ptr():
                raise ValueError(
                    "zero_copy mode requires the caller to write into the buffer "
                    "returned by op.get_registered_combine_input_buffer(combine_dtype). "
                    f"Got input.data_ptr()={input.data_ptr():#x} but "
                    f"shmem_comb_inp_tok.data_ptr()={self.shmem_comb_inp_tok.data_ptr():#x}."
                )
            inp_c = input if input.is_contiguous() else input.contiguous()
            c_dtype = input.dtype

        _cur_tok = self._resolve_cur_tok(
            cur_tok, "combine_no_stage1()" if skip_stage1 else "combine()"
        )

        # Resolve geometry on cur_tok, not input.shape[0] (ws*M under zero_copy).
        bn, wpb = _resolve_launch_geometry(
            "combine",
            cfg.combine_block_num,
            cfg.combine_warp_num_per_block,
            cfg.tuning_table,
            _cur_tok,
            _DEFAULT_COMBINE_BLOCK_NUM,
            _DEFAULT_COMBINE_WARP_NUM,
        )
        _check_block_num_resident("combine", bn)

        wts_ptr = (
            self.shmem_disp_out_wts.data_ptr()
            if weights is None
            else weights.data_ptr()
        )

        _prx_ref = None
        if fp8_dc and packed_recv_x is not None:
            # std-MoE expert-major buffer is bf16 upstream but Stage 1 reads fp8.
            _prx_ref = (
                packed_recv_x.view(torch.bfloat16).to(torch.float8_e4m3fn).contiguous()
            )
            prx_ptr = _prx_ref.data_ptr()
        else:
            prx_ptr = packed_recv_x.data_ptr() if packed_recv_x is not None else 0

        variant = self._combine_variant(
            c_dtype,
            enable_weights=enable_weights,
            fp8_direct_cast=fp8_dc,
            blockwise_fp8=blockwise_fp8,
            skip_stage1=skip_stage1,
            mask_topk_ids=mask_topk_ids,
            post_norm=norm,
            post_norm_zero_centered=zero_centered,
        )
        if variant.fast_path:
            prx_ptr = self._zero_row.data_ptr()
        self._launch_combine_kernel(
            _CombineKey(variant, bn, wpb),
            inp_c.data_ptr(),
            wts_ptr,
            prx_ptr,
            _cur_tok,
            stream,
            # Masking reads the caller's top-k ids in place of the dispatch tok_map.
            tok_map=fx.Int64(indices.data_ptr()) if mask_topk_ids else None,
            route_wts_ptr=route_wts.data_ptr() if norm else 0,
            norm_gain_ptr=norm_weight.data_ptr() if norm else 0,
            norm_eps=float(norm_eps) if norm else 0.0,
        )

        mt = cfg.max_num_inp_token_per_rank
        k = cfg.num_experts_per_token
        out_token_bytes = _token_bytes_for(c_dtype, cfg.hidden_dim)
        out_view_dim = _token_view_dim_for(c_dtype, cfg.hidden_dim)
        out_tok = (
            self.shmem_comb_out_tok.view(torch.int8)[: mt * out_token_bytes]
            .view(c_dtype)
            .view(mt, out_view_dim)
        )
        out_wts = self.shmem_comb_out_wts.view(mt, k)
        return out_tok, out_wts

    def combine(
        self,
        input,
        weights,
        indices,
        packed_recv_x=None,
        cur_tok=None,
    ):
        """Run intranode combine.

        ``weights=None``: without StdMoE, skips the per-slot weight combine
        (the returned weights view is then not written), which is what callers
        that only need the token sum (e.g. ATOM, mori-style
        ``combine(x, None, ids)``) want. With ``enable_std_moe`` the weights
        are always combined, read from the dispatch output when ``None``."""
        return self._launch_combine(
            input,
            weights,
            indices,
            packed_recv_x,
            cur_tok,
            enable_weights=weights is not None or self.cfg.enable_std_moe,
            skip_stage1=False,
        )

    # Gated reserved API: only the fused GEMM2+combine path is contract-safe.
    _ENABLE_COMBINE_NO_STAGE1 = False

    def combine_no_stage1(
        self,
        input,
        weights,
        indices,
        packed_recv_x=None,
        cur_tok=None,
        enable_weights: bool = True,
        stage2_p2p_quant=None,
        post_norm=None,
        post_norm_zero_centered=False,
    ):
        """Run combine after fused GEMM2 has populated the P2P input.

        ``indices``: optional int32 [cur_tok, topk] top-k ids; slots with id -1
        (never dispatched) are skipped instead of summing a stale partial.

        ``post_norm``: optional ``(weight, eps, topk_weights)`` for routes
        written unweighted: the output is ``sum_k w_k * rms_norm(g * y_k)``
        with ``topk_weights`` this rank's f32 ``[cur_tok, topk]`` router
        weights and ``g`` the bf16 ``[hidden_dim]`` ``weight`` (``1 + weight``
        with ``post_norm_zero_centered``).
        """
        if not type(self)._ENABLE_COMBINE_NO_STAGE1:
            raise NotImplementedError(
                "combine_no_stage1 is reserved for the fused GEMM2+combine "
                "path. Use combine(...) instead, or set "
                "FlyDSLDispatchCombineIntraNodeOp._ENABLE_COMBINE_NO_STAGE1=True "
                "after auditing the upstream IPC-ordering contract."
            )
        return self._launch_combine(
            input,
            weights,
            indices,
            packed_recv_x,
            cur_tok,
            enable_weights=enable_weights,
            skip_stage1=True,
            stage2_p2p_quant=stage2_p2p_quant,
            post_norm=post_norm,
            post_norm_zero_centered=post_norm_zero_centered,
        )

    def _check_post_norm(self, weight, eps, topk_weights, skip_stage1, cur_tok):
        cfg = self.cfg
        if not skip_stage1 or cfg.zero_copy:
            raise ValueError("post_norm needs combine_no_stage1 without zero_copy")
        if cfg.combine_dtype != torch.bfloat16:
            raise ValueError("post_norm needs combine_dtype=torch.bfloat16")
        if not eps > 0:
            raise ValueError("post_norm eps must be positive")
        rows = self._resolve_cur_tok(cur_tok, "combine_no_stage1()")
        k = cfg.num_experts_per_token
        for name, t, shape, dtype in (
            ("topk_weights", topk_weights, (rows, k), torch.float32),
            ("weight", weight, (cfg.hidden_dim,), torch.bfloat16),
        ):
            self._check_tensor_device(name, t)
            if t.dtype != dtype or not t.is_contiguous():
                raise ValueError(f"post_norm {name} must be contiguous {dtype}")
            if (
                t.dim() != len(shape)
                or t.shape[0] < shape[0]
                or t.shape[1:] != shape[1:]
            ):
                raise ValueError(
                    f"post_norm {name} shape {tuple(t.shape)} does not cover {shape}"
                )

    def preload_combine_no_stage1(
        self,
        input,
        *,
        cur_tok,
        enable_weights: bool = False,
        stage2_p2p_quant=None,
        mask_topk_ids: bool = False,
        post_norm: bool = False,
        post_norm_zero_centered: bool = False,
    ):
        """Compile one fused-Stage2 combine geometry without launching
        it; returns the key ``combine_no_stage1()`` launches it under.
        ``post_norm`` selects the post-GEMM2 RMSNorm kernel."""
        if not type(self)._ENABLE_COMBINE_NO_STAGE1:
            raise NotImplementedError("combine_no_stage1 preload is not enabled")
        cfg = self.cfg
        self._check_combine_inputs(input, None, None, None, strict_input_dtype=False)
        p2p_quant = (
            cfg.stage2_p2p_quant if stage2_p2p_quant is None else stage2_p2p_quant
        )
        if p2p_quant not in _SUPPORTED_STAGE2_P2P_QUANT_TYPES:
            raise ValueError(f"unsupported stage2_p2p_quant={p2p_quant!r}")
        fp8_dc = (
            cfg.combine_quant_type == "fp8_direct_cast"
            and input.dtype == torch.bfloat16
        )
        blockwise_fp8 = p2p_quant == "fp8_blockwise_1x32"
        c_dtype = torch.float8_e4m3fn if fp8_dc else input.dtype
        _cur_tok = self._resolve_cur_tok(cur_tok, "preload_combine_no_stage1()")
        block_num, warp_num = _resolve_launch_geometry(
            "combine",
            cfg.combine_block_num,
            cfg.combine_warp_num_per_block,
            cfg.tuning_table,
            _cur_tok,
            _DEFAULT_COMBINE_BLOCK_NUM,
            _DEFAULT_COMBINE_WARP_NUM,
        )
        _check_block_num_resident("combine", block_num)
        variant = self._combine_variant(
            c_dtype,
            enable_weights=enable_weights,
            fp8_direct_cast=fp8_dc,
            blockwise_fp8=blockwise_fp8,
            skip_stage1=True,
            mask_topk_ids=mask_topk_ids,
            post_norm=bool(post_norm),
            post_norm_zero_centered=bool(post_norm_zero_centered),
        )
        # The key combine_no_stage1() looks up for the same call.
        key = _CombineKey(variant, block_num, warp_num)
        self._preload_combine(key)
        return key

    def get_dispatch_src_token_pos(self):
        torch.cuda.synchronize()
        n = int(self.total_recv[0].item())
        return self.shmem_tok_id_to_src[:n].clone()

    def get_registered_combine_input_buffer(self, dtype=None, hidden_dim=-1):
        """Return the registered combine input with the requested view."""
        cfg = self.cfg
        dt = dtype if dtype is not None else cfg.combine_dtype
        if dt != cfg.combine_dtype:
            raise ValueError(
                f"get_registered_combine_input_buffer: dtype={dt} != cfg.combine_dtype="
                f"{cfg.combine_dtype}; buffer is sized for the pinned combine dtype"
            )
        h = hidden_dim if hidden_dim > 0 else _token_view_dim_for(dt, cfg.hidden_dim)
        return self.shmem_comb_inp_tok.view(torch.int8).view(dt).view(-1, h)
