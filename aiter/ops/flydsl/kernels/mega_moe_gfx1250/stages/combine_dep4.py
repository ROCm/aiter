# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The gemm2 epilogue's P2P scatter and the FlyDSL reduce as a combine stage."""

import logging
import os
import threading

import flydsl.expr as fx
import torch

from ...tensor_shim import _preload_compiled, _run_compiled
from ..combine_dep4 import (
    CHUNK_ELEMS as _COMBINE_CHUNK_ELEMS,
)
from ..combine_dep4 import (
    COMBINE_LDS_BUDGET,
    DIRECT_ADAPTIVE_WIDTHS,
    DIRECT_BLOCK_THREADS,
    DIRECT_PERSISTENT_BLOCKS_RESERVED_PER_XCC,
    FAST_SYNC_DECODE_MAX_EFF_RECV,
    FAST_SYNC_MAX_EFF_RECV,
    SYNC_STATE_I64_WORDS,
    SYNC_TICKET_SHARDS,
    SYNC_TICKET_SPAN,
    _make_combine_direct_fused_sync_reduce,
    _make_combine_direct_fused_sync_reduce_v2,
    _make_combine_direct_reduce,
    _make_combine_direct_reduce_t2a,
    _make_combine_fused_reduce,
    _make_combine_fused_sync,
    _make_shared_ready_publish,
    combine_direct_block_threads,
    combine_direct_reduce_blocks,
    combine_reduce_lds_bytes,
)
from ..config import _WAVE_SIZE
from ..recipe import _COMBINE_WIRE_QUANT, MegaMoEConfig
from ..types import Stage2ScatterContext, _from_gpu_ptr
from .base import (
    BatchLayout,
    Routing,
    _ComputeTarget,
    _DispatchBatch,
    _EpResources,
)

# Preferred lane tile for the TDM combine: T tokens x C chunks per block
# iteration, which the reduce turns into T*C*256/16 lanes -- so the quantized
# path runs a wider block than the bf16 one. A ceiling, not the answer:
# `_combine_tile` walks these down until the tile fits a given topk.
_COMBINE_TOKENS_PER_BLOCK = 16
_COMBINE_CHUNKS_PER_ITER = 1
# The MX wires want a larger C: at the bf16 tile their reduce runs 4-14% slower.
_COMBINE_QUANT_TOKENS_PER_BLOCK = 8
_COMBINE_QUANT_CHUNKS_PER_ITER = 4


def _combine_tile(*, topk, hidden_dim, quant_bits):
    """(tokens_per_block, chunks_per_iter) for the reduce, widest that fits.

    C has to divide the hidden chunk count, since the reduce has no tail path
    along hidden, and 2*topk, so the tile's T*topk rows spread evenly over the
    block's T*C/2 warps.

    T then takes the tile as high as the LDS budget allows, since trips per block
    is what keeps the prefetch pipeline fed. LDS grows as T*topk, so a large topk
    trades height away: topk=8 on the mxfp8 wire lands on T=4.
    """
    n_chunks = hidden_dim // _COMBINE_CHUNK_ELEMS
    max_chunks, max_toks = (
        (_COMBINE_QUANT_CHUNKS_PER_ITER, _COMBINE_QUANT_TOKENS_PER_BLOCK)
        if quant_bits
        else (_COMBINE_CHUNKS_PER_ITER, _COMBINE_TOKENS_PER_BLOCK)
    )
    for chunks in range(max_chunks, 0, -1):
        if n_chunks % chunks or (2 * topk) % chunks:
            continue
        for toks in range(max_toks, 0, -1):
            lanes = toks * chunks * _COMBINE_CHUNK_ELEMS // 16
            if lanes % _WAVE_SIZE:
                continue
            # The tile's copies pass the block's warp count to a TDM atom, which
            # takes only a power of two.
            warps = lanes // _WAVE_SIZE
            if warps & (warps - 1):
                continue
            if (
                combine_reduce_lds_bytes(
                    experts_per_token=topk,
                    quant_bits=quant_bits,
                    tokens_per_block=toks,
                    chunks_per_iter=chunks,
                )
                <= COMBINE_LDS_BUDGET
            ):
                return toks, chunks
    raise ValueError(
        f"no combine reduce tile fits the {COMBINE_LDS_BUDGET // 1024}KB LDS "
        f"budget for topk={topk}, hidden_dim={hidden_dim}, "
        f"combine_quant_bits={quant_bits}"
    )


_COMBINE_STATS: dict[str, int] = {
    "post_sync_event_waits": 0,
    "fast_sync_hits": 0,
    "fuse_sync_hits": 0,
    "fuse_sync_v2_hits": 0,
    "t2a_settle_hits": 0,
    "t2a_collapse_hits": 0,
}
_COMBINE_BT_HITS: dict[int, int] = {}
_T2A_TLS = threading.local()
_MHC_EPILOGUE_ARMED_EVER = False


class _CombineMhcEpilogueSlot:
    __slots__ = (
        "cm_ptr",
        "consumed",
        "device",
        "ep_mode",
        "expects_shared",
        "out_ptr",
        "pm_ptr",
        "pre_ptr",
        "res_ptr",
        "tokens",
    )

    def __init__(
        self,
        ep_mode: int,
        tokens: int,
        out_ptr: int,
        res_ptr: int,
        pm_ptr: int,
        cm_ptr: int,
        pre_ptr: int,
        expects_shared: bool = False,
        device=None,
    ) -> None:
        self.device = device
        self.ep_mode = ep_mode
        self.tokens = tokens
        self.out_ptr = out_ptr
        self.res_ptr = res_ptr
        self.pm_ptr = pm_ptr
        self.cm_ptr = cm_ptr
        self.pre_ptr = pre_ptr
        self.expects_shared = bool(expects_shared)
        self.consumed = False


def arm_combine_mhc_epilogue(
    ep_mode: int,
    ep_out: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    pre_mix: torch.Tensor | None = None,
    *,
    expects_shared: bool = False,
) -> _CombineMhcEpilogueSlot | None:
    """Arm a single-shot critical-path mHC settle (1) or collapse (2) epilogue."""
    if (
        os.environ.get("AITER_DSV41_PROFILE") != "dep4"
        or os.environ.get("AITER_COMBINE_MHC_EPILOGUE", "1") != "1"
        or ep_mode not in (1, 2)
        or residual.ndim < 2
        or not residual.is_cuda
        or torch.version.hip is None
    ):
        return None
    from aiter.jit.utils.chip_info import get_gfx_runtime_device

    hidden = residual.shape[-1]
    if (
        residual.shape[-2] != 4
        or get_gfx_runtime_device(residual.device.index) != "gfx1250"
        or hidden != 5120
        or residual.numel() % (4 * hidden) != 0
    ):
        return None
    tokens = residual.numel() // (4 * hidden)
    if (
        tokens <= 0
        or any(t.device != residual.device for t in (ep_out, post_mix, comb_mix))
        or residual.dtype != torch.bfloat16
        or ep_out.dtype != torch.bfloat16
        or post_mix.dtype != torch.float32
        or comb_mix.dtype != torch.float32
        or not residual.is_contiguous()
        or not ep_out.is_contiguous()
        or not post_mix.is_contiguous()
        or not comb_mix.is_contiguous()
        or post_mix.numel() != tokens * 4
        or comb_mix.numel() != tokens * 16
        or ep_out.numel() != (tokens * 4 * hidden if ep_mode == 1 else tokens * hidden)
    ):
        return None
    if ep_mode == 2 and (
        pre_mix is None
        or pre_mix.device != residual.device
        or pre_mix.dtype != torch.float32
        or not pre_mix.is_contiguous()
        or pre_mix.numel() != tokens * 4
    ):
        return None
    ptrs = [
        ep_out.data_ptr(),
        residual.data_ptr(),
        post_mix.data_ptr(),
        comb_mix.data_ptr(),
    ]
    pre_ptr = 0
    if ep_mode == 2 and pre_mix is not None:
        pre_ptr = pre_mix.data_ptr()
        ptrs.append(pre_ptr)
    if any(p % 16 != 0 for p in ptrs):
        return None
    slot = _CombineMhcEpilogueSlot(
        ep_mode=ep_mode,
        tokens=tokens,
        out_ptr=ep_out.data_ptr(),
        res_ptr=residual.data_ptr(),
        pm_ptr=post_mix.data_ptr(),
        cm_ptr=comb_mix.data_ptr(),
        pre_ptr=pre_ptr,
        expects_shared=expects_shared,
        device=residual.device,
    )
    global _MHC_EPILOGUE_ARMED_EVER
    _MHC_EPILOGUE_ARMED_EVER = True
    _T2A_TLS.slot = slot
    return slot


def clear_combine_mhc_epilogue(slot: _CombineMhcEpilogueSlot | None) -> None:
    if slot is not None and getattr(_T2A_TLS, "slot", None) is slot:
        _T2A_TLS.slot = None


def combine_stats() -> dict:
    return {
        "post_sync_event_waits": _COMBINE_STATS["post_sync_event_waits"],
        "fast_sync_hits": _COMBINE_STATS["fast_sync_hits"],
        "fuse_sync_hits": _COMBINE_STATS["fuse_sync_hits"],
        "fuse_sync_v2_hits": _COMBINE_STATS["fuse_sync_v2_hits"],
        "t2a_settle_hits": _COMBINE_STATS["t2a_settle_hits"],
        "t2a_collapse_hits": _COMBINE_STATS["t2a_collapse_hits"],
        "adaptive_bt_hits": dict(sorted(_COMBINE_BT_HITS.items())),
    }


def reset_combine_stats() -> None:
    _COMBINE_STATS["post_sync_event_waits"] = 0
    _COMBINE_STATS["fast_sync_hits"] = 0
    _COMBINE_STATS["fuse_sync_hits"] = 0
    _COMBINE_STATS["fuse_sync_v2_hits"] = 0
    _COMBINE_STATS["t2a_settle_hits"] = 0
    _COMBINE_STATS["t2a_collapse_hits"] = 0
    _COMBINE_BT_HITS.clear()


def _in_dep4_decode_scope() -> bool:
    if (
        os.environ.get("AITER_DSV41_PROFILE") != "dep4"
        or os.environ.get("AITER_DEP4_PHASE2", "1") != "1"
    ):
        return False
    from aiter.ops.flydsl import dep4

    return dep4.active()


class _FusedScatterCombine:
    """The gemm2 epilogue P2P-scatters each row into the slot of the peer its
    token came from, packed as the step's wire; after a cross-device barrier a
    FlyDSL reduce sums each token's slots."""

    wires = tuple(_COMBINE_WIRE_QUANT)
    accepted_layouts = frozenset(BatchLayout)
    uses_mori = False
    needs_aggregated_reservation = False
    # finish() can fold a bf16 [tokens, hidden] tensor into the reduce.
    adds_shared = True
    supports_post_norm = True
    waits_shared_ready_after_sync = True

    @property
    def supports_shared_ready_publish(self) -> bool:
        return not self._post_norm

    def __init__(self, config: MegaMoEConfig, caps=None):
        self.config = config
        self.res = None
        self._post_norm = config.recipe.post_expert_norm
        self._zero_centered = config.recipe.post_expert_norm_zero_centered
        self._tiles = {
            bits: _combine_tile(
                topk=config.topk, hidden_dim=config.hidden_dim, quant_bits=bits
            )
            for bits in config.combine_quant_bit_modes
        }

    @classmethod
    def check(cls, config: MegaMoEConfig) -> None:
        # Every wire, not just the quantized ones: the reduce tiles hidden in
        # whole chunks and has no tail path.
        if config.hidden_dim % _COMBINE_CHUNK_ELEMS:
            raise ValueError(
                f"the combine reduce tiles hidden in {_COMBINE_CHUNK_ELEMS}-"
                f"element chunks with no tail path, so it needs hidden_dim % "
                f"{_COMBINE_CHUNK_ELEMS} == 0, got {config.hidden_dim}"
            )

    @classmethod
    def regions(cls, config: MegaMoEConfig, caps=None) -> dict:
        return {
            "cross_device_barrier": config.world_size * 8,
            # Cut to the bf16 pitch whatever wire runs: it is the widest, so this
            # holds a step on any of them and a quantized one just packs into the
            # front of it at its own pitch.
            "comb_inp": (
                config.max_tokens_per_rank
                * config.topk
                * config.combine_slot_stride_bytes
            ),
        }

    def build(self, res: _EpResources) -> None:
        from aiter.jit.utils.chip_info import get_cu_num

        self.res = res
        config = self.config
        cu_num = int(get_cu_num())
        self._cu_num = cu_num
        slots_per_xcc = max(
            1, (2 * cu_num) // 8 - DIRECT_PERSISTENT_BLOCKS_RESERVED_PER_XCC
        )
        self._max_persistent_blocks = max(1, 8 * slots_per_xcc)
        # When waiting in-kernel on auxiliary shared_experts (SHARED_PUB), cap
        # occupancy below full WGP capacity while never exceeding _max_persistent_blocks.
        wgp_per_xcc = max(1, cu_num // 16)
        sh_wgp_slots = max(1, wgp_per_xcc - 2)
        self._max_shared_wait_blocks = min(
            self._max_persistent_blocks, max(1, 8 * sh_wgp_slots)
        )
        self._sync_state = torch.zeros(
            SYNC_STATE_I64_WORDS, dtype=torch.int64, device=res.total_recv.device
        )
        self._sync_state[0] = 1
        self._max_iters = max(
            0, int(os.environ.get("AITER_MEGA_SYNC_MAX_ITERS", "0") or "0")
        )
        off_xdb = res.arena.offset("cross_device_barrier")
        max_iters = self._max_iters
        # Keep the cross-device barrier in its own 1-block kernel so the reduce
        # grid is unconstrained. Both wires stage through LDS, so the block is
        # sized to the lane tile (T*C*256/16 lanes) -- which differs per width.
        self._reduces = {}
        self._direct_reduces_by_bt = {}
        self._direct_reduces_t2a = {}
        self._fused_sync_reduces = {}
        self._fused_sync_reduces_v2 = {}
        self._off_xdb = off_xdb
        self._preloaded = set()
        # The bf16 wire has no scale plane to stage, so it skips LDS and reduces
        # straight from global memory (see ``_make_combine_direct_reduce``).
        for bits, (toks, chunks) in self._tiles.items():
            lanes = toks * chunks * _COMBINE_CHUNK_ELEMS // 16
            for add_shared in (False, True):
                if bits == 0:
                    for bt in DIRECT_ADAPTIVE_WIDTHS:
                        self._direct_reduces_by_bt[add_shared, bt] = (
                            _make_combine_direct_reduce(
                                experts_per_token=config.topk,
                                hidden_dim=config.hidden_dim,
                                slot_stride_nbytes=config.combine_slot_stride_for(bits),
                                add_shared=add_shared,
                                block_threads=bt,
                            )
                        )
                    self._reduces[bits, add_shared] = self._direct_reduces_by_bt[
                        add_shared, DIRECT_BLOCK_THREADS
                    ]
                    for wait_sh in (False, True):
                        self._fused_sync_reduces[add_shared, wait_sh] = (
                            _make_combine_direct_fused_sync_reduce(
                                rank=config.rank,
                                npes=config.world_size,
                                off_xdb_mem=off_xdb,
                                experts_per_token=config.topk,
                                hidden_dim=config.hidden_dim,
                                slot_stride_nbytes=config.combine_slot_stride_for(0),
                                add_shared=add_shared,
                                wait_shared_flag=wait_sh,
                                max_iters=max_iters,
                            )
                        )
                    continue
                self._reduces[bits, add_shared] = _make_combine_fused_reduce(
                    experts_per_token=config.topk,
                    hidden_dim=config.hidden_dim,
                    block_num=512,
                    warp_num_per_block=lanes // _WAVE_SIZE,
                    slot_stride_nbytes=config.combine_slot_stride_for(bits),
                    quant_bits=bits,
                    tokens_per_block=toks,
                    chunks_per_iter=chunks,
                    add_shared=add_shared,
                )
        if self._post_norm:
            self._norm_slots = torch.empty(
                (config.max_tokens_per_rank * config.topk, config.hidden_dim),
                dtype=torch.bfloat16,
                device=res.total_recv.device,
            )
            toks, chunks = self._tiles[0]
            lanes = toks * chunks * _COMBINE_CHUNK_ELEMS // 16
            self._norm_reduces = {
                add_shared: _make_combine_fused_reduce(
                    experts_per_token=config.topk,
                    hidden_dim=config.hidden_dim,
                    block_num=512,
                    warp_num_per_block=lanes // _WAVE_SIZE,
                    slot_stride_nbytes=config.hidden_dim * 2,
                    quant_bits=0,
                    tokens_per_block=toks,
                    chunks_per_iter=chunks,
                    apply_route_weight=True,
                    add_shared=add_shared,
                )
                for add_shared in (False, True)
            }
        fuse_v1 = os.environ.get("AITER_COMBINE_FUSE_SYNC", "0") == "1"
        fuse_v2 = os.environ.get("AITER_COMBINE_FUSE_SYNC_V2", "0") == "1"
        self._fuse_sync_v1 = not self._post_norm and fuse_v1 and not fuse_v2
        self._fuse_sync_v2 = not self._post_norm and fuse_v2
        track_tickets = not self._post_norm and (fuse_v1 or fuse_v2)
        self._track_tickets = track_tickets
        self._sync = _make_combine_fused_sync(
            rank=config.rank,
            npes=config.world_size,
            off_xdb_mem=off_xdb,
            wait_shared_flag=False,
            track_tickets=track_tickets,
            max_iters=max_iters,
        )
        self._sync_with_shared = _make_combine_fused_sync(
            rank=config.rank,
            npes=config.world_size,
            off_xdb_mem=off_xdb,
            wait_shared_flag=True,
            track_tickets=track_tickets,
            max_iters=max_iters,
        )
        self._sync_with_shared_fast = _make_combine_fused_sync(
            rank=config.rank,
            npes=config.world_size,
            off_xdb_mem=off_xdb,
            wait_shared_flag=True,
            track_tickets=track_tickets,
            fast_sync=True,
            max_iters=max_iters,
        )
        self._shared_publish = _make_shared_ready_publish()

        from aiter.aot.flydsl.call_warm_up import _enabled

        from ..warmup import try_preload

        if _enabled():
            try_preload("the gfx1250 MegaMoE combine", self._preload)

    def _max_blocks_for_v2(self, bt: int, shared_ready_published: bool) -> int:
        scale = max(1, DIRECT_BLOCK_THREADS // max(1, int(bt)))
        if shared_ready_published:
            wgp_per_xcc = max(1, self._cu_num // 16)
            sh_wgp_slots = max(1, wgp_per_xcc - 2)
            return min(
                8 * sh_wgp_slots * min(4, scale),
                self._max_shared_wait_blocks * scale,
            )
        return min(1008, self._max_persistent_blocks * scale)

    def _has_preload_failed(self, fn) -> bool:
        failed = getattr(self, "_preload_failed", None)
        return failed is not None and id(fn) in failed

    def _is_capture_ready(self, fn) -> bool:
        if self._has_preload_failed(fn):
            return False
        preloaded = getattr(self, "_preloaded", None)
        return (preloaded is not None and id(fn) in preloaded) or getattr(
            fn, "_cf", None
        ) is not None

    def _get_fused_v2_reduce(
        self, ep_mode: int, add_shared: bool, wait_sh: bool, bt: int
    ):
        key = (int(ep_mode), bool(add_shared), bool(wait_sh), int(bt))
        fn = self._fused_sync_reduces_v2.get(key)
        if fn is None:
            fn = _make_combine_direct_fused_sync_reduce_v2(
                rank=self.config.rank,
                npes=self.config.world_size,
                off_xdb_mem=self._off_xdb,
                experts_per_token=self.config.topk,
                hidden_dim=self.config.hidden_dim,
                slot_stride_nbytes=self.config.combine_slot_stride_for(0),
                add_shared=bool(add_shared),
                wait_shared_flag=bool(wait_sh),
                block_threads=int(bt),
                ep_mode=int(ep_mode),
                max_iters=self._max_iters,
            )
            self._fused_sync_reduces_v2[key] = fn
        return fn

    def _get_t2a_reduce(self, ep_mode: int, add_shared: bool, bt: int):
        key = (int(ep_mode), bool(add_shared), int(bt))
        fn = self._direct_reduces_t2a.get(key)
        if fn is None:
            fn = _make_combine_direct_reduce_t2a(
                experts_per_token=self.config.topk,
                hidden_dim=self.config.hidden_dim,
                slot_stride_nbytes=self.config.combine_slot_stride_for(0),
                add_shared=bool(add_shared),
                block_threads=int(bt),
                ep_mode=int(ep_mode),
            )
            self._direct_reduces_t2a[key] = fn
        return fn

    def _preload_once(self, fn, *args, optional: bool = False) -> None:
        failed = getattr(self, "_preload_failed", None)
        if failed is None:
            failed = set()
            self._preload_failed = failed
        key = id(fn)
        if key in failed:
            return
        preloaded = getattr(self, "_preloaded", None)
        if preloaded is None:
            preloaded = set()
            self._preloaded = preloaded
        if key in preloaded or getattr(fn, "_cf", None) is not None:
            preloaded.add(key)
            return
        try:
            cf = _preload_compiled(fn, *args)
        except Exception as exc:
            if not optional:
                raise
            failed.add(key)
            logging.getLogger(__name__).warning(
                "Optional combine launcher preload failed (%s); falling back to plain reduce",
                exc,
            )
            return
        if callable(cf):
            fn._cf = cf
        preloaded.add(key)

    def ensure_compiled(
        self, quant_bits: int, add_shared: bool, wait_shared_flag: bool
    ) -> None:
        """Pre-compile the active combine launcher before cross-stream publish."""
        if self._post_norm or torch.cuda.is_current_stream_capturing():
            return
        fuse_v1 = bool(getattr(self, "_fuse_sync_v1", False))
        fuse_v2 = bool(getattr(self, "_fuse_sync_v2", False))
        eventless_on = (
            wait_shared_flag
            or os.environ.get("AITER_MEGA_EVENTLESS_SHARED", "0") == "1"
        )
        want_shared_pub = self.supports_shared_ready_publish and eventless_on
        want_shared_sync = not self._track_tickets and eventless_on
        want_fast_sync = (
            want_shared_sync and os.environ.get("AITER_COMBINE_FAST_SYNC", "0") == "1"
        )
        by_bt = getattr(self, "_direct_reduces_by_bt", None)
        want_adaptive_bt = (
            quant_bits == 0
            and not fuse_v1
            and by_bt is not None
            and os.environ.get("AITER_COMBINE_ADAPTIVE_BLOCK", "0") == "1"
        )
        mhc_ep_env = os.environ.get("AITER_COMBINE_MHC_EPILOGUE")
        mhc_ep_enabled = (
            quant_bits == 0
            and not fuse_v1
            and getattr(self.config, "hidden_dim", 0) == 5120
            and getattr(self, "_direct_reduces_t2a", None) is not None
            and (_MHC_EPILOGUE_ARMED_EVER or mhc_ep_env == "1")
            and (mhc_ep_env is None or mhc_ep_env == "1")
        )
        want_t2a = mhc_ep_enabled
        want_tickets = fuse_v1 and quant_bits == 0
        want_v2_tickets = fuse_v2 and quant_bits == 0
        if not (
            want_tickets
            or want_v2_tickets
            or want_shared_pub
            or want_shared_sync
            or want_fast_sync
            or want_adaptive_bt
            or want_t2a
        ):
            return
        res = self.res
        st = fx.Stream(torch.cuda.current_stream())
        if want_shared_pub:
            self._preload_once(
                self._shared_publish,
                self._sync_state.data_ptr(),
                st,
            )
        if want_shared_sync or (self._track_tickets and eventless_on):
            self._preload_once(
                self._sync_with_shared,
                res.arena.handle,
                self._sync_state.data_ptr(),
                self.config.rank,
                st,
            )
        if want_fast_sync:
            self._preload_once(
                self._sync_with_shared_fast,
                res.arena.handle,
                self._sync_state.data_ptr(),
                self.config.rank,
                st,
            )
        has_both_sh = (
            bool(getattr(self, "adds_shared", False))
            and by_bt is not None
            and (False, DIRECT_BLOCK_THREADS) in by_bt
            and (True, DIRECT_BLOCK_THREADS) in by_bt
        )
        sh_flags = (False, True) if has_both_sh else (bool(add_shared),)
        if want_adaptive_bt:
            for sh_f in sh_flags:
                for bt in DIRECT_ADAPTIVE_WIDTHS:
                    self._preload_once(
                        self._direct_reduces_by_bt[sh_f, bt],
                        res.arena.local_ptr("comb_inp"),
                        res.combine_output.data_ptr(),
                        1,
                        0 if not sh_f else res.combine_output.data_ptr(),
                        1,
                        st,
                        optional=(bt != DIRECT_BLOCK_THREADS),
                    )
        if want_t2a:
            dummy_ptr = res.combine_output.data_ptr()
            bt_list = (
                DIRECT_ADAPTIVE_WIDTHS if want_adaptive_bt else (DIRECT_BLOCK_THREADS,)
            )
            for sh_f in sh_flags:
                for ep_t in (1, 2):
                    for bt in bt_list:
                        self._preload_once(
                            self._get_t2a_reduce(ep_t, sh_f, bt),
                            res.arena.local_ptr("comb_inp"),
                            dummy_ptr,
                            1,
                            0 if not sh_f else dummy_ptr,
                            dummy_ptr,
                            dummy_ptr,
                            dummy_ptr,
                            dummy_ptr if ep_t == 2 else 0,
                            1,
                            st,
                            optional=True,
                        )
        if want_v2_tickets:
            dummy_ptr = res.combine_output.data_ptr()
            bt_list = (
                DIRECT_ADAPTIVE_WIDTHS if want_adaptive_bt else (DIRECT_BLOCK_THREADS,)
            )
            self._preload_once(
                self._sync,
                res.arena.handle,
                self._sync_state.data_ptr(),
                self.config.rank,
                st,
            )
            if not want_adaptive_bt:
                self._preload_once(
                    self._direct_reduces_by_bt[bool(add_shared), DIRECT_BLOCK_THREADS],
                    res.arena.local_ptr("comb_inp"),
                    dummy_ptr,
                    1,
                    0 if not add_shared else dummy_ptr,
                    1,
                    st,
                )
            wflags = (False, True) if eventless_on else (bool(wait_shared_flag),)
            ep_modes = (0, 1, 2) if mhc_ep_enabled else (0,)
            for ep_m in ep_modes:
                for wf in wflags:
                    for bt in bt_list:
                        self._preload_once(
                            self._get_fused_v2_reduce(ep_m, bool(add_shared), wf, bt),
                            res.arena.handle,
                            self._sync_state.data_ptr(),
                            self.config.rank,
                            res.arena.local_ptr("comb_inp"),
                            dummy_ptr,
                            1,
                            0 if not add_shared else dummy_ptr,
                            dummy_ptr if ep_m != 0 else 0,
                            dummy_ptr if ep_m != 0 else 0,
                            dummy_ptr if ep_m != 0 else 0,
                            dummy_ptr if ep_m == 2 else 0,
                            1,
                            st,
                            optional=True,
                        )
        if want_tickets:
            self._preload_once(
                self._sync,
                res.arena.handle,
                self._sync_state.data_ptr(),
                self.config.rank,
                st,
            )
            self._preload_once(
                self._direct_reduces_by_bt[bool(add_shared), DIRECT_BLOCK_THREADS],
                res.arena.local_ptr("comb_inp"),
                res.combine_output.data_ptr(),
                1,
                0 if not add_shared else res.combine_output.data_ptr(),
                1,
                st,
            )
            wflags = (False, True) if eventless_on else (bool(wait_shared_flag),)
            for wf in wflags:
                self._preload_once(
                    self._fused_sync_reduces[bool(add_shared), wf],
                    res.arena.handle,
                    self._sync_state.data_ptr(),
                    self.config.rank,
                    res.arena.local_ptr("comb_inp"),
                    res.combine_output.data_ptr(),
                    1,
                    0 if not add_shared else res.combine_output.data_ptr(),
                    1,
                    st,
                )

    def validate_shared_add(
        self, shared_add: torch.Tensor, count: int, hidden_dim: int
    ) -> None:
        if not isinstance(shared_add, torch.Tensor) or not shared_add.is_cuda:
            raise ValueError("shared_add must be a CUDA tensor")
        device = self.res.combine_output.device
        if shared_add.device != device:
            raise ValueError(
                f"shared_add must be on the combine device {device}, "
                f"got {shared_add.device}"
            )
        if (
            shared_add.dtype != torch.bfloat16
            or not shared_add.is_contiguous()
            or shared_add.dim() != 2
            or shared_add.shape[1] != hidden_dim
            or shared_add.shape[0] < count
        ):
            raise ValueError(
                f"shared_add must be a contiguous bf16 [>={count}, "
                f"{hidden_dim}] tensor, got "
                f"{tuple(shared_add.shape)} {shared_add.dtype}"
            )

    def publish_shared_ready(self, stream=None) -> None:
        """Publish shared-expert completion on ``stream`` via GL2 release flag."""
        st = fx.Stream(torch.cuda.current_stream() if stream is None else stream)
        _run_compiled(self._shared_publish, self._sync_state.data_ptr(), st)

    def _preload(self):
        """Compile the combine launchers locally: no barrier or peer writes."""
        from ...tensor_shim import preload_launches

        config, res = self.config, self.res
        if self._post_norm:
            from ...rmsnorm_gfx1250 import preload_rmsnorm_gfx1250

            preload_rmsnorm_gfx1250(config.hidden_dim)
        with preload_launches():
            stream = fx.Stream(torch.cuda.current_stream())
            _run_compiled(self._sync, res.arena.handle, 0, config.rank, stream)
            if (
                self._sync_with_shared is not None
                and os.environ.get("AITER_MEGA_EVENTLESS_SHARED", "0") == "1"
            ):
                _run_compiled(
                    self._sync_with_shared, res.arena.handle, 0, config.rank, stream
                )
            if (
                self._sync_with_shared_fast is not None
                and os.environ.get("AITER_MEGA_EVENTLESS_SHARED", "0") == "1"
                and os.environ.get("AITER_COMBINE_FAST_SYNC", "0") == "1"
            ):
                _run_compiled(
                    self._sync_with_shared_fast,
                    res.arena.handle,
                    0,
                    config.rank,
                    stream,
                )
            if self._post_norm:
                for launch in self._norm_reduces.values():
                    _run_compiled(launch, 0, 0, 0, 0, 0, stream)
            else:
                adaptive_on = os.environ.get("AITER_COMBINE_ADAPTIVE_BLOCK", "0") == "1"
                for (_has_sh, bt), launch in self._direct_reduces_by_bt.items():
                    if bt == DIRECT_BLOCK_THREADS or adaptive_on:
                        _run_compiled(launch, 0, 0, 0, 0, 0, stream)
                for launch in self._reduces.values():
                    _run_compiled(launch, 0, 0, 0, 0, 0, stream)

    def prepare(self, batch: _DispatchBatch, quant_bits: int) -> _ComputeTarget:
        config, arena = self.config, self.res.arena
        grouped = batch.layout is BatchLayout.EXPERT_GROUPED
        scatter = Stage2ScatterContext(
            arena_handle=arena.handle,
            combine_input_offset=arena.offset("comb_inp"),
            slot_stride_bytes=config.combine_slot_stride_for(quant_bits),
            max_tokens_per_rank=config.max_tokens_per_rank,
            world_size=config.world_size,
            source_token_map=batch.routing.source_token_map,
            **(batch.grouping.scatter_fields() if grouped else {}),
            combine_quant_bits=quant_bits,
            post_norm_combine=self._post_norm,
        )
        return _ComputeTarget(
            scatter=scatter, dispatch_context=scatter if grouped else None
        )

    def finish(
        self,
        routing: Routing,
        quant_bits: int,
        expert_out=None,
        shared_add=None,
        post_norm=None,
        shared_ready_published: bool = False,
        shared_ready=None,
    ) -> torch.Tensor:
        """The gemm2 epilogue has already scattered the results into the peers'
        slots, packed as the ``quant_bits`` wire; reduce them.

        ``shared_add``: a bf16 ``[>= token_count, hidden]`` CUDA tensor on the
        combine device, added to each token's sum in the reduce itself,
        bit-identical to adding it afterwards.

        ``post_norm``: ``(weight, eps, topk_weights)``. Required when the recipe
        enables ``post_expert_norm``.
        """
        res = self.res
        if (post_norm is not None) != self._post_norm:
            raise ValueError(
                "post_norm must be given exactly when the recipe enables "
                "post_expert_norm"
            )
        if shared_add is not None:
            self.validate_shared_add(
                shared_add, routing.token_count, self.config.hidden_dim
            )
        if shared_ready_published and shared_add is None:
            raise ValueError("shared_ready_published requires shared_add")
        cur_stream = torch.cuda.current_stream()
        if shared_add is not None and shared_add.device != cur_stream.device:
            raise ValueError(
                f"shared_add is on {shared_add.device}, but the combine stream "
                f"is on {cur_stream.device}"
            )
        stream = fx.Stream(cur_stream)
        shared_ptr = 0 if shared_add is None else shared_add.data_ptr()
        in_decode_scope = _in_dep4_decode_scope()
        fuse_v1 = bool(getattr(self, "_fuse_sync_v1", False))
        fuse_v2 = bool(getattr(self, "_fuse_sync_v2", False))
        adaptive_bt = (
            quant_bits == 0
            and not fuse_v1
            and int(routing.token_count) <= 640
            and in_decode_scope
            and os.environ.get("AITER_COMBINE_ADAPTIVE_BLOCK", "0") == "1"
        )
        if (
            fuse_v2
            and in_decode_scope
            and post_norm is None
            and quant_bits == 0
            and int(routing.token_count) <= 768
        ):
            bt_v2 = (
                combine_direct_block_threads(
                    self.config.hidden_dim, routing.token_count, self._cu_num
                )
                if adaptive_bt
                else DIRECT_BLOCK_THREADS
            )
            v2_base_blocks = combine_direct_reduce_blocks(
                self.config.hidden_dim, routing.token_count, bt_v2
            )
            v2_p_blocks = min(
                v2_base_blocks,
                self._max_blocks_for_v2(bt_v2, shared_ready_published),
            )
            v2_cnt_0_max = (
                ((v2_p_blocks - 1) // SYNC_TICKET_SHARDS) + 1 if v2_p_blocks > 0 else 0
            )
            t2a_slot = getattr(_T2A_TLS, "slot", None)
            use_v2_t2a = (
                t2a_slot is not None
                and t2a_slot.device == res.combine_output.device
                and not t2a_slot.consumed
                and (not t2a_slot.expects_shared or shared_add is not None)
                and t2a_slot.tokens == int(routing.token_count)
                and self.config.hidden_dim == 5120
                and os.environ.get("AITER_COMBINE_MHC_EPILOGUE", "1") == "1"
            )
            ep_m = int(t2a_slot.ep_mode) if use_v2_t2a else 0
            v2_fn = self._get_fused_v2_reduce(
                ep_m, shared_add is not None, shared_ready_published, bt_v2
            )
            if (
                v2_p_blocks > 0
                and v2_cnt_0_max <= SYNC_TICKET_SPAN
                and not self._has_preload_failed(v2_fn)
                and (
                    not torch.cuda.is_current_stream_capturing()
                    or self._is_capture_ready(v2_fn)
                )
            ):
                if adaptive_bt:
                    _COMBINE_BT_HITS[bt_v2] = _COMBINE_BT_HITS.get(bt_v2, 0) + 1
                _COMBINE_STATS["fuse_sync_v2_hits"] += 1
                if shared_ready is not None and not shared_ready_published:
                    cur_stream.wait_event(shared_ready)
                out_ptr = (
                    t2a_slot.out_ptr if use_v2_t2a else res.combine_output.data_ptr()
                )
                res_ptr = t2a_slot.res_ptr if use_v2_t2a else 0
                pm_ptr = t2a_slot.pm_ptr if use_v2_t2a else 0
                cm_ptr = t2a_slot.cm_ptr if use_v2_t2a else 0
                pre_ptr = t2a_slot.pre_ptr if use_v2_t2a else 0
                _run_compiled(
                    v2_fn,
                    res.arena.handle,
                    self._sync_state.data_ptr(),
                    self.config.rank,
                    res.arena.local_ptr("comb_inp"),
                    out_ptr,
                    routing.token_count,
                    shared_ptr,
                    res_ptr,
                    pm_ptr,
                    cm_ptr,
                    pre_ptr,
                    v2_p_blocks,
                    stream,
                )
                if use_v2_t2a:
                    t2a_slot.consumed = True
                    if ep_m == 1:
                        _COMBINE_STATS["t2a_settle_hits"] += 1
                    else:
                        _COMBINE_STATS["t2a_collapse_hits"] += 1
                return res.output(routing.token_count)
        base_blocks = (
            combine_direct_reduce_blocks(
                self.config.hidden_dim, routing.token_count, DIRECT_BLOCK_THREADS
            )
            if quant_bits == 0
            else 0
        )
        block_cap = (
            self._max_shared_wait_blocks
            if shared_ready_published
            else self._max_persistent_blocks
        )
        p_blocks = min(base_blocks, block_cap)
        cnt_0_max = ((p_blocks - 1) // SYNC_TICKET_SHARDS) + 1 if p_blocks > 0 else 0
        fuse_sync = (
            fuse_v1
            and in_decode_scope
            and post_norm is None
            and quant_bits == 0
            and p_blocks > 0
            and cnt_0_max <= SYNC_TICKET_SPAN
        )
        if fuse_sync:
            _COMBINE_STATS["fuse_sync_hits"] += 1
            if shared_ready is not None and not shared_ready_published:
                cur_stream.wait_event(shared_ready)
            fused_fn = self._fused_sync_reduces[
                shared_add is not None, shared_ready_published
            ]
            _run_compiled(
                fused_fn,
                res.arena.handle,
                self._sync_state.data_ptr(),
                self.config.rank,
                res.arena.local_ptr("comb_inp"),
                res.combine_output.data_ptr(),
                routing.token_count,
                shared_ptr,
                p_blocks,
                stream,
            )
            return res.output(routing.token_count)
        eff_recv = int(routing.token_count) * max(1, int(self.config.world_size))
        raw_cap = os.environ.get("AITER_COMBINE_FAST_SYNC_MAX_EFF_RECV", "").strip()
        default_cap = (
            FAST_SYNC_DECODE_MAX_EFF_RECV if in_decode_scope else FAST_SYNC_MAX_EFF_RECV
        )
        fast_sync_cap = int(raw_cap) if raw_cap else default_cap
        use_fast_sync = (
            shared_ready_published
            and in_decode_scope
            and not self._track_tickets
            and eff_recv <= fast_sync_cap
            and os.environ.get("AITER_COMBINE_FAST_SYNC", "0") == "1"
        )
        if use_fast_sync:
            _COMBINE_STATS["fast_sync_hits"] += 1
        sync_fn = (
            self._sync_with_shared_fast
            if use_fast_sync
            else (self._sync_with_shared if shared_ready_published else self._sync)
        )
        # 1-block cross-device barrier, then wait on any deferred auxiliary
        # shared_experts event so the cross-card xdb barrier overlaps with
        # shared_experts, then run the barrier-free reduce on the same stream.
        _run_compiled(
            sync_fn,
            res.arena.handle,
            self._sync_state.data_ptr(),
            self.config.rank,
            stream,
        )
        if shared_ready is not None and not shared_ready_published:
            cur_stream.wait_event(shared_ready)
            _COMBINE_STATS["post_sync_event_waits"] += 1
        if post_norm is not None:
            self._normalize_slots(routing.token_count, quant_bits, post_norm)
            _run_compiled(
                self._norm_reduces[shared_add is not None],
                self._norm_slots.data_ptr(),
                res.combine_output.data_ptr(),
                post_norm[2].data_ptr(),
                routing.token_count,
                shared_ptr,
                stream,
            )
            return res.output(routing.token_count)
        if quant_bits == 0:
            bt = (
                combine_direct_block_threads(
                    self.config.hidden_dim, routing.token_count, self._cu_num
                )
                if adaptive_bt
                else DIRECT_BLOCK_THREADS
            )
            if adaptive_bt:
                _COMBINE_BT_HITS[bt] = _COMBINE_BT_HITS.get(bt, 0) + 1
            n_blks = combine_direct_reduce_blocks(
                self.config.hidden_dim, routing.token_count, bt
            )
            t2a_slot = getattr(_T2A_TLS, "slot", None)
            if (
                t2a_slot is not None
                and t2a_slot.device == res.combine_output.device
                and not t2a_slot.consumed
                and not fuse_v1
                and (not t2a_slot.expects_shared or shared_add is not None)
                and t2a_slot.tokens == int(routing.token_count)
                and getattr(self.config, "hidden_dim", 0) == 5120
                and os.environ.get("AITER_COMBINE_MHC_EPILOGUE", "1") == "1"
            ):
                t2a_fn = self._get_t2a_reduce(
                    t2a_slot.ep_mode, shared_add is not None, bt
                )
                if not self._has_preload_failed(t2a_fn) and (
                    not torch.cuda.is_current_stream_capturing()
                    or self._is_capture_ready(t2a_fn)
                ):
                    _run_compiled(
                        t2a_fn,
                        res.arena.local_ptr("comb_inp"),
                        t2a_slot.out_ptr,
                        routing.token_count,
                        shared_ptr,
                        t2a_slot.res_ptr,
                        t2a_slot.pm_ptr,
                        t2a_slot.cm_ptr,
                        t2a_slot.pre_ptr,
                        n_blks,
                        stream,
                    )
                    t2a_slot.consumed = True
                    if t2a_slot.ep_mode == 1:
                        _COMBINE_STATS["t2a_settle_hits"] += 1
                    else:
                        _COMBINE_STATS["t2a_collapse_hits"] += 1
                    return res.output(routing.token_count)
            _run_compiled(
                self._direct_reduces_by_bt[shared_add is not None, bt],
                res.arena.local_ptr("comb_inp"),
                res.combine_output.data_ptr(),
                routing.token_count,
                shared_ptr,
                n_blks,
                stream,
            )
        else:
            _run_compiled(
                self._reduces[quant_bits, shared_add is not None],
                res.arena.local_ptr("comb_inp"),
                res.combine_output.data_ptr(),
                0,  # GEMM2 already applied the route weights
                routing.token_count,
                shared_ptr,
                stream,
            )
        return res.output(routing.token_count)

    def _normalize_slots(self, token_count, quant_bits, post_norm) -> None:
        """RMSNorm this rank's bf16 slots into the dense ``_norm_slots`` buffer."""
        from aiter.ops.flydsl.kernels.rmsnorm_gfx1250 import rmsnorm_flydsl_out

        if quant_bits:
            raise ValueError("the post-GEMM2 RMSNorm supports only the bf16 wire")
        config = self.config
        weight, eps, topk_weights = post_norm
        if (
            topk_weights.dtype != torch.float32
            or not topk_weights.is_contiguous()
            or tuple(topk_weights.shape) != (token_count, config.topk)
        ):
            raise ValueError(
                f"topk_weights must be contiguous fp32 [{token_count}, "
                f"{config.topk}], got {tuple(topk_weights.shape)} "
                f"{topk_weights.dtype}"
            )
        rows = token_count * config.topk
        capacity = config.max_tokens_per_rank * config.topk
        pitch = config.combine_slot_stride_for(0) // 2
        slots = torch.as_strided(
            _from_gpu_ptr(
                self.res.arena.local_ptr("comb_inp"),
                (capacity * pitch,),
                torch.bfloat16,
            ),
            (capacity, config.hidden_dim),
            (pitch, 1),
        )
        rmsnorm_flydsl_out(
            self._norm_slots[:rows],
            slots[:rows],
            weight,
            float(eps),
            zero_centered=self._zero_centered,
        )

    def close(self) -> None:
        """Nothing to release: its kernels and buffers are not held by mori."""
