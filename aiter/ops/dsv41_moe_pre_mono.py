# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Persistent MoE pre-dispatch fusion launchers for DeepSeek-V4.1 on gfx1250.

Hybrid silicon-verified cold-L2 dispatch across ReqGraph decode buckets:
  * rows in RTK_BUCKETS (6, 12, 18, 24, 30, 36, 42, 48, 72, 96):
      2-op `rtk_mono_r<rows>` (`router_nofin + top_k_reduce_splitk`, 416 B kernarg,
      1 CNT_AID_SMEM JOIN), paired with gfx1250 ASM `mega_mhc`.
  * rows in R2_BUCKETS (144, 192, 240, 288, 336, 384):
      3-op `moe_pre_mono_r<rows>` (`ffn_mhc + router_r2 + top_k_tp`, 688 B kernarg,
      CNT_AID_SMEM + same-AID GROUP_CNT_ATOMIC JOINs).

Serialize host submissions per device. The first eager launch binds one stream
across both tiers and all buckets; other eager streams return None.
Capture uses a separate scratch bank. Serialize captures and graph replays per
device, and bracket each captured forward with reset/end on its capture stream.
"""

from __future__ import annotations

import base64
import ctypes
import hashlib
import json
import logging
import os
import struct
import threading
from pathlib import Path

import torch

from ..jit.utils.asm_guard import is_gfx1250_asm_supported
from .asm.asm_utils import (
    current_raw_stream,
    get_function,
    get_gfx_from_device,
    launch_co,
)

logger = logging.getLogger("aiter")

RTK_BUCKETS = (6, 12, 18, 24, 30, 36, 42, 48, 72, 96)
R2_BUCKETS = (144, 192, 240, 288, 336, 384)
BUCKETS = RTK_BUCKETS + R2_BUCKETS
RTK_BUCKET_SET = frozenset(RTK_BUCKETS)
R2_BUCKET_SET = frozenset(R2_BUCKETS)
MAX_ROWS = 384
HIDDEN = 5120
HC_MULT = 4
EXPERTS = 384
TOPK = 6
TGS = 256

RTK_KERNARG_BYTES = 416
R2_KERNARG_BYTES = 688
SYNC_COUNTER_BYTES = 4096
R2_RECORD_BYTES = 16384
SLOT_STRIDE_BYTES = SYNC_COUNTER_BYTES + R2_RECORD_BYTES  # 20480 B (256 B aligned)
PROBE_SYMBOL = "mono_alignment_probe"
PROBE_BLOCK = (64, 1, 1)
PROBE_PC_AFTER = 12


def _resolve_asset_dir() -> Path:
    env_asm = os.environ.get("AITER_ASM_DIR")
    if env_asm:
        cand = Path(env_asm) / "dsv41_mono" / "moe_pre"
        if cand.is_dir():
            return cand
        cand2 = Path(env_asm) / "gfx1250" / "dsv41_mono" / "moe_pre"
        if cand2.is_dir():
            return cand2
    env_meta = os.environ.get("AITER_META_DIR")
    root_cands = []
    if env_meta:
        root_cands.append(Path(env_meta))
    pkg_root = Path(__file__).resolve().parents[2]
    root_cands.extend([pkg_root, pkg_root / "aiter_meta"])
    for r in root_cands:
        cand = r / "hsa" / "gfx1250" / "dsv41_mono" / "moe_pre"
        if cand.is_dir():
            return cand
    return pkg_root / "hsa" / "gfx1250" / "dsv41_mono" / "moe_pre"


_MHC_PACK = struct.Struct("<6Q2i10Qi5f2i2QI2i")
_ROUTER_PACK = struct.Struct("<6Q4i")
_TOPK_EXP_PACK = struct.Struct("<5Q2if3iQ")
_TOPK_HID_HEAD = struct.Struct("<3I3H3H")
_TOPK_HID_DIMS = struct.Struct("<H")
_JOIN1_PACK = struct.Struct("<QII")
_JOIN2_PACK = struct.Struct("<QIIQII")

assert _MHC_PACK.size == 196
assert _ROUTER_PACK.size == 64
assert _TOPK_EXP_PACK.size == 72
assert _JOIN1_PACK.size == 16
assert _JOIN2_PACK.size == 32

_lock = threading.Lock()
_manifest_cache: dict | None = None
_states: dict[int, _DeviceState] = {}
_sealed = False
_disabled = False
_sealed_devices: set[int] = set()
_disabled_devices: set[int] = set()
_hits_rtk: dict[int, int] = {}
_hits_r2: dict[int, int] = {}
_fallbacks: dict[str, int] = {}


class _BucketEntry:
    __slots__ = (
        "eager_seq",
        "eager_sync_counters",
        "eager_sync_ptr",
        "func",
        "graph_seq",
        "graph_sync_ptr",
        "kind",
        "mhc_split_k",
        "n_virtual",
        "records_off",
        "rows",
        "threads",
        "thunks",
    )

    def __init__(
        self,
        *,
        rows: int,
        kind: str,
        threads: int,
        mhc_split_k: int,
        n_virtual: int,
        records_off: int,
        func: object,
        thunks: tuple[object, ...],
        eager_sync_counters: torch.Tensor,
        eager_sync_ptr: int,
        graph_sync_ptr: int,
    ) -> None:
        self.rows = rows
        self.kind = kind  # "rtk" | "r2"
        self.threads = threads
        self.mhc_split_k = mhc_split_k
        self.n_virtual = n_virtual
        self.records_off = records_off
        self.func = func
        self.thunks = thunks
        self.eager_sync_counters = eager_sync_counters
        self.eager_sync_ptr = eager_sync_ptr
        self.graph_sync_ptr = graph_sync_ptr
        self.eager_seq = 0
        self.graph_seq = 0


class _ScratchBank:
    def __init__(self, dev: torch.device) -> None:
        self.mhc_partials = torch.empty((122880,), dtype=torch.float32, device=dev)
        self.mhc_counters = torch.zeros((24 * 32,), dtype=torch.int32, device=dev)
        self.router_ws = torch.empty((786432,), dtype=torch.float32, device=dev)
        self.router_sem = torch.zeros((4096,), dtype=torch.int32, device=dev)
        gating_raw = _alloc_aligned_bytes(MAX_ROWS * EXPERTS * 2, 256, dev)
        self.gating_scratch = gating_raw.view(torch.bfloat16).view(MAX_ROWS, EXPERTS)
        self.mhc_partials_ptr = int(self.mhc_partials.data_ptr())
        self.mhc_counters_ptr = int(self.mhc_counters.data_ptr())
        self.router_ws_ptr = int(self.router_ws.data_ptr())
        self.router_sem_ptr = int(self.router_sem.data_ptr())
        self.gating_ptr = int(self.gating_scratch.data_ptr())
        self.thunk_cursor = 0
        self.stream: int | None = None


class _DeviceState:
    def __init__(
        self,
        device: torch.device,
        rtk_buckets: dict[int, _BucketEntry],
        r2_buckets: dict[int, _BucketEntry],
        eager_arena: torch.Tensor,
        graph_arena: torch.Tensor,
        graph_counter_slices: torch.Tensor,
        eager_scratch: _ScratchBank,
        graph_scratch: _ScratchBank,
    ) -> None:
        self.device = device
        self.rtk_buckets = rtk_buckets
        self.r2_buckets = r2_buckets
        self.eager_arena = eager_arena
        self.graph_arena = graph_arena
        self.graph_counter_slices = graph_counter_slices
        self.eager_scratch = eager_scratch
        self.graph_scratch = graph_scratch

        tmpl_rtk = bytearray(RTK_KERNARG_BYTES)
        _TOPK_HID_HEAD.pack_into(tmpl_rtk, 64 + 72, TGS, 1, 1, 160, 1, 1, 0, 0, 0)
        _TOPK_HID_DIMS.pack_into(tmpl_rtk, 64 + 136, 3)
        self._rtk_template = bytes(tmpl_rtk)

        tmpl_r2 = bytearray(R2_KERNARG_BYTES)
        _TOPK_HID_HEAD.pack_into(tmpl_r2, 320 + 72, TGS, 1, 1, 160, 1, 1, 0, 0, 0)
        _TOPK_HID_DIMS.pack_into(tmpl_r2, 320 + 136, 3)
        self._r2_template = bytes(tmpl_r2)


def enabled() -> bool:
    return not _disabled


def note_hit_rtk(rows: int) -> None:
    _hits_rtk[rows] = _hits_rtk.get(rows, 0) + 1


def note_hit_r2(rows: int) -> None:
    _hits_r2[rows] = _hits_r2.get(rows, 0) + 1


def note_fallback(reason: str, rows: int = 0) -> None:
    key = f"{reason}:{int(rows)}"
    _fallbacks[key] = _fallbacks.get(key, 0) + 1


def stats() -> dict:
    return {
        "prepared_devices": sorted(_states.keys()),
        "sealed": _sealed or bool(_sealed_devices),
        "sealed_devices": sorted(_sealed_devices),
        "hits_total": sum(_hits_rtk.values()) + sum(_hits_r2.values()),
        "hits_rtk_by_rows": dict(sorted(_hits_rtk.items())),
        "hits_r2_by_rows": dict(sorted(_hits_r2.items())),
        "fallbacks_total": sum(_fallbacks.values()),
        "fallbacks_by_reason": dict(sorted(_fallbacks.items())),
    }


def reset_stats() -> None:
    _hits_rtk.clear()
    _hits_r2.clear()
    _fallbacks.clear()


def seal(device_index: int | None = None) -> None:
    global _sealed
    if device_index is None:
        _sealed = True
    else:
        _sealed_devices.add(int(device_index))


def _load_manifest() -> dict:
    global _manifest_cache
    if _manifest_cache is None:
        manifest_path = _resolve_asset_dir() / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing moe_pre_mono manifest: {manifest_path}")
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            man.get("schema") != 2
            or man.get("rtk_kernarg_bytes") != RTK_KERNARG_BYTES
            or man.get("r2_kernarg_bytes") != R2_KERNARG_BYTES
        ):
            raise ValueError(
                f"Incompatible moe_pre_mono manifest schema in {manifest_path}"
            )
        _manifest_cache = man
    return _manifest_cache


def _elf_symbol_offsets(co_bytes: bytes) -> dict[str, int]:
    (shoff,) = struct.unpack_from("<Q", co_bytes, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", co_bytes, 0x3A)
    secs = [
        struct.unpack_from("<IIQQQQIIQQ", co_bytes, shoff + i * shentsize)
        for i in range(shnum)
    ]
    out: dict[str, int] = {}
    for s in secs:
        if s[1] not in (2, 11):
            continue
        stroff = secs[s[6]][4]
        for o in range(s[4], s[4] + s[5], 24):
            nm, _info, _other, _shndx, value, _size = struct.unpack_from(
                "<IBBHQQ", co_bytes, o
            )
            end = co_bytes.index(b"\0", stroff + nm)
            out[co_bytes[stroff + nm : end].decode()] = value
    return out


def _alloc_aligned_bytes(nbytes: int, align: int, device: torch.device) -> torch.Tensor:
    raw = torch.zeros(nbytes + align, dtype=torch.uint8, device=device)
    ptr = int(raw.data_ptr())
    mis = ptr % align
    off = 0 if mis == 0 else (align - mis)
    out = raw[off : off + nbytes]
    assert int(out.data_ptr()) % align == 0 and out.numel() == nbytes
    return out


def supported_device(device: torch.device | int | None = None) -> bool:
    if torch.version.hip is None or not torch.cuda.is_available():
        return False
    if any(
        os.environ.get(k) is not None for k in ("HSA_CU_MASK", "ROC_GLOBAL_CU_MASK")
    ):
        return False
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    if dev.type != "cuda":
        return False
    idx = torch.cuda.current_device() if dev.index is None else dev.index
    if get_gfx_from_device(idx) != "gfx1250" or not is_gfx1250_asm_supported():
        return False
    return int(torch.cuda.get_device_properties(idx).multi_processor_count) == TGS


def prepare_moe_pre_mono(
    device: torch.device | int | None = None, max_rows: int = MAX_ROWS
) -> bool:
    """Preload all 2-op RTK and 3-op R2 bucket code objects and preallocate workspaces."""
    if not enabled() or not supported_device(device):
        return False
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    idx = torch.cuda.current_device() if dev.index is None else dev.index
    dev = torch.device("cuda", idx)
    with _lock, torch.cuda.device(idx):
        if idx in _states:
            return True
        if (
            _sealed
            or _disabled
            or idx in _sealed_devices
            or idx in _disabled_devices
            or torch.cuda.is_current_stream_capturing()
        ):
            return False
        try:
            asset_dir = _resolve_asset_dir()
            man = _load_manifest()
            active_rtk = [r for r in RTK_BUCKETS if r <= max_rows]
            active_r2 = [r for r in R2_BUCKETS if r <= max_rows]
            total_slots = len(active_rtk) + len(active_r2)
            if total_slots == 0:
                return False

            eager_raw = _alloc_aligned_bytes(total_slots * SLOT_STRIDE_BYTES, 256, dev)
            graph_raw = _alloc_aligned_bytes(total_slots * SLOT_STRIDE_BYTES, 256, dev)
            eager_arena = eager_raw.view(total_slots, SLOT_STRIDE_BYTES)
            graph_arena = graph_raw.view(total_slots, SLOT_STRIDE_BYTES)
            graph_counter_slices = graph_arena[:, :SYNC_COUNTER_BYTES]

            eager_scratch = _ScratchBank(dev)
            graph_scratch = _ScratchBank(dev)
            probe_buf = torch.full((256,), -1, dtype=torch.int64, device=dev)
            probe_karg = (ctypes.c_ubyte * 8).from_buffer_copy(
                struct.pack("<Q", int(probe_buf.data_ptr()))
            )

            rtk_map: dict[int, _BucketEntry] = {}
            r2_map: dict[int, _BucketEntry] = {}
            slot_idx = 0
            with torch.cuda.device(idx):
                raw_stream = current_raw_stream(idx)
                for kind, r_list, src_dict, dst_map, sym_prefix in (
                    ("rtk", active_rtk, man["rtk_buckets"], rtk_map, "rtk_mono_r"),
                    ("r2", active_r2, man["r2_buckets"], r2_map, "moe_pre_mono_r"),
                ):
                    for r in r_list:
                        binfo = src_dict[str(r)]
                        co_path = asset_dir / binfo["co_file"]
                        co_bytes = co_path.read_bytes()
                        if hashlib.sha256(co_bytes).hexdigest() != binfo["co_sha256"]:
                            raise RuntimeError(f"SHA256 mismatch for {co_path}")
                        kname = f"{sym_prefix}{r}"
                        func = get_function(str(co_path), kname, idx)
                        thunks = tuple(
                            get_function(str(co_path), t, idx) for t in binfo["thunks"]
                        )

                        syms = _elf_symbol_offsets(co_bytes)
                        probe_fn = get_function(str(co_path), PROBE_SYMBOL, idx)
                        launch_co(
                            probe_fn,
                            (1, 1, 1),
                            PROBE_BLOCK,
                            probe_karg,
                            stream=raw_stream,
                            shared_mem=0,
                        )
                        torch.cuda.synchronize(dev)
                        pc = int(probe_buf[0].item()) & ((1 << 64) - 1)
                        entry_addr = (
                            pc - PROBE_PC_AFTER - (syms[PROBE_SYMBOL] - syms[kname])
                        )
                        if entry_addr % 16384 != 0:
                            raise RuntimeError(
                                f"{kname} runtime entry {entry_addr:#x} is not 16 KiB aligned"
                            )

                        records_off = 0
                        split_k = 0
                        n_virtual = 0
                        if kind == "r2":
                            records_off = SYNC_COUNTER_BYTES
                            rec_bytes = base64.b64decode(binfo["records_b64"])
                            if (
                                len(rec_bytes) != R2_RECORD_BYTES
                                or hashlib.sha256(rec_bytes).hexdigest()
                                != binfo["records_sha256"]
                            ):
                                raise RuntimeError(
                                    f"Invalid R2 record table for rows={r}"
                                )
                            src_t = torch.frombuffer(
                                bytearray(rec_bytes), dtype=torch.uint8
                            )
                            eager_arena[slot_idx, SYNC_COUNTER_BYTES:].copy_(src_t)
                            graph_arena[slot_idx, SYNC_COUNTER_BYTES:].copy_(src_t)
                            split_k = int(binfo["mhc_split_k"])
                            blocks = (r + 15) // 16
                            unit = 8 * split_k
                            padded = ((blocks * split_k + unit - 1) // unit) * unit
                            n_virtual = padded if padded <= TGS else blocks * split_k

                        e_slot = eager_arena[slot_idx]
                        g_slot = graph_arena[slot_idx]
                        dst_map[r] = _BucketEntry(
                            rows=r,
                            kind=kind,
                            threads=int(binfo["threads"]),
                            mhc_split_k=split_k,
                            n_virtual=n_virtual,
                            records_off=records_off,
                            func=func,
                            thunks=thunks,
                            eager_sync_counters=e_slot[:SYNC_COUNTER_BYTES].view(
                                torch.int32
                            ),
                            eager_sync_ptr=int(e_slot.data_ptr()),
                            graph_sync_ptr=int(g_slot.data_ptr()),
                        )
                        slot_idx += 1
                torch.cuda.synchronize(dev)

            _states[idx] = _DeviceState(
                device=dev,
                rtk_buckets=rtk_map,
                r2_buckets=r2_map,
                eager_arena=eager_arena,
                graph_arena=graph_arena,
                graph_counter_slices=graph_counter_slices,
                eager_scratch=eager_scratch,
                graph_scratch=graph_scratch,
            )
            return True
        except Exception as exc:
            _disabled_devices.add(idx)
            logger.warning(
                "dsv41_moe_pre_mono disabled on dev=%d (%s); falling back to stock kernels",
                idx,
                exc,
                exc_info=True,
            )
            return False


def finish_capture(device_index: int | None = None, rank: int = 0) -> dict:
    """Seal allocations and return capture statistics for logging."""
    del rank
    seal(device_index)
    return stats()


def reset_moe_pre_mono_step(device: torch.device | int | None = None) -> None:
    """Zero per-bucket 4 KiB graph JOIN counter slices at the start of a captured graph."""
    if not _states or not enabled():
        return
    idx = (
        torch.cuda.current_device()
        if device is None
        else (
            device
            if isinstance(device, int)
            else (
                device.index
                if device.index is not None
                else torch.cuda.current_device()
            )
        )
    )
    state = _states.get(idx)
    if state is None:
        return
    with torch.cuda.device(idx):
        stream = current_raw_stream(idx)
        if not torch.cuda.is_current_stream_capturing():
            if state.graph_scratch.stream == stream:
                state.graph_scratch.stream = None
            if state.eager_scratch.stream == stream:
                state.eager_scratch.thunk_cursor = 0
            return
        graph = state.graph_scratch
        if graph.stream is not None and graph.stream != stream:
            note_fallback("capture_stream_mismatch", 0)
            return
        graph.stream = None
        state.graph_counter_slices.zero_()
        for b in state.rtk_buckets.values():
            b.graph_seq = 0
        for b in state.r2_buckets.values():
            b.graph_seq = 0
        graph.thunk_cursor = 0
        graph.stream = stream


def end_moe_pre_mono_step(device: torch.device | int | None = None) -> None:
    """Clear capture-reset latch at the end of a forward so un-bookended subgraphs fail closed."""
    if not _states:
        return
    idx = (
        torch.cuda.current_device()
        if device is None
        else (
            device
            if isinstance(device, int)
            else (
                device.index
                if device.index is not None
                else torch.cuda.current_device()
            )
        )
    )
    state = _states.get(idx)
    if state is None or state.graph_scratch.stream is None:
        return
    with torch.cuda.device(idx):
        if (
            state.graph_scratch.stream == current_raw_stream(idx)
            or not torch.cuda.is_current_stream_capturing()
        ):
            state.graph_scratch.stream = None


def _launch_scratch(
    state: _DeviceState, stream: int, capturing: bool
) -> _ScratchBank | None:
    if capturing:
        graph = state.graph_scratch
        return graph if graph.stream == stream else None
    eager = state.eager_scratch
    # Bind once across RTK and R2. A host lock around enqueue alone cannot
    # order GPU writes on two streams; never transfer ownership after a reset.
    if eager.stream is None:
        with _lock:
            if eager.stream is None:
                eager.stream = stream
    if eager.stream != stream:
        return None
    if state.graph_scratch.stream == stream:
        state.graph_scratch.stream = None
    return eager


def pack_r2_kernarg_bytes(
    *,
    template: bytes,
    rows: int,
    mhc_split_k: int,
    n_virtual: int,
    records_off: int,
    launch_idx: int,
    sync_ptr: int,
    mhc_partials_ptr: int,
    mhc_counters_ptr: int,
    router_ws_ptr: int,
    router_sem_ptr: int,
    gating_ptr: int,
    residual_ptr: int,
    sublayer_ptr: int,
    post_mix_ptr: int,
    comb_mix_ptr: int,
    pre_mix_ptr: int,
    fn_packed_ptr: int,
    residual_out_ptr: int,
    post_out_ptr: int,
    comb_out_ptr: int,
    layer_input_ptr: int,
    next_pre_ptr: int,
    hc_scale_ptr: int,
    hc_base_ptr: int,
    norm_weight_ptr: int,
    quant_out_ptr: int,
    quant_scale_ptr: int,
    gate_weight_ptr: int,
    correction_bias_ptr: int,
    topk_weights_ptr: int,
    topk_ids_ptr: int,
    num_valid_rows_ptr: int,
    rms_eps: float,
    hc_eps: float,
    post_mult: float,
    norm_eps: float,
    sinkhorn_iters: int,
    routed_scaling_factor: float,
) -> bytearray:
    buf = bytearray(template)
    _MHC_PACK.pack_into(
        buf,
        0,
        residual_ptr,
        sublayer_ptr,
        post_mix_ptr,
        comb_mix_ptr,
        pre_mix_ptr,
        fn_packed_ptr,
        rows,
        mhc_split_k,
        residual_out_ptr,
        post_out_ptr,
        comb_out_ptr,
        layer_input_ptr,
        next_pre_ptr,
        hc_scale_ptr,
        hc_base_ptr,
        norm_weight_ptr,
        mhc_partials_ptr,
        mhc_counters_ptr,
        HIDDEN,
        rms_eps,
        hc_eps,
        hc_eps,
        post_mult,
        norm_eps,
        sinkhorn_iters,
        rows,
        quant_out_ptr,
        quant_scale_ptr,
        1,
        8,
        n_virtual,
    )
    _ROUTER_PACK.pack_into(
        buf,
        256,
        gating_ptr,
        layer_input_ptr,
        gate_weight_ptr,
        0,
        router_ws_ptr,
        router_sem_ptr,
        rows,
        EXPERTS,
        HIDDEN,
        HIDDEN,
    )
    _TOPK_EXP_PACK.pack_into(
        buf,
        320,
        gating_ptr,
        correction_bias_ptr,
        topk_weights_ptr,
        topk_ids_ptr,
        TOPK,
        TOPK,
        rows,
        routed_scaling_factor,
        EXPERTS,
        0,
        0,
        num_valid_rows_ptr,
    )
    _JOIN2_PACK.pack_into(
        buf,
        656,
        sync_ptr,
        TGS * (launch_idx + 1),
        0,
        sync_ptr,
        launch_idx + 1,
        records_off,
    )
    return buf


def _valid_num_valid_rows(count: torch.Tensor | None, dev: torch.device) -> bool:
    # The optional pointer names the first int32, not a per-token vector.
    return count is None or (
        isinstance(count, torch.Tensor)
        and count.device == dev
        and count.dtype == torch.int32
        and count.numel() >= 1
        and count.is_contiguous()
    )


def try_rtk_mono(
    *,
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    correction_bias: torch.Tensor,
    routed_scaling_factor: float,
    topk: int = TOPK,
    renormalize: bool = True,
    scoring_func: str = "sqrtsoftplus",
    num_fused_shared_experts: int = 0,
    num_valid_rows: torch.Tensor | None = None,
    layer_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run fused 2-op `router + top_k` for `rows in RTK_BUCKETS`; return None otherwise."""
    if not enabled():
        return None
    if not isinstance(x, torch.Tensor) or not x.is_cuda:
        return None
    if x.ndim != 2 or x.shape[1] != HIDDEN:
        return None
    rows = int(x.shape[0])
    if rows not in RTK_BUCKET_SET:
        return None
    dev = x.device
    if (
        dev.index is None
        or not isinstance(gate_weight, torch.Tensor)
        or not isinstance(correction_bias, torch.Tensor)
        or topk != TOPK
        or not renormalize
        or scoring_func != "sqrtsoftplus"
        or num_fused_shared_experts != 0
        or x.dtype != torch.bfloat16
        or gate_weight.dtype != torch.bfloat16
        or gate_weight.shape != (EXPERTS, HIDDEN)
        or correction_bias.dtype != torch.float32
        or correction_bias.shape != (EXPERTS,)
        or gate_weight.device != dev
        or correction_bias.device != dev
        or not (
            x.is_contiguous()
            and gate_weight.is_contiguous()
            and correction_bias.is_contiguous()
        )
        or int(correction_bias.data_ptr()) % 8 != 0
    ):
        note_fallback("rtk_config_or_dtype", rows)
        return None
    if not _valid_num_valid_rows(num_valid_rows, dev):
        note_fallback("rtk_bad_num_valid_rows", rows)
        return None

    idx = dev.index
    state = _states.get(idx)
    if torch.cuda.current_device() != idx:
        note_fallback("rtk_wrong_current_device", rows)
        return None
    if state is None:
        if (
            _sealed
            or idx in _sealed_devices
            or idx in _disabled_devices
            or torch.cuda.is_current_stream_capturing()
        ):
            note_fallback("rtk_not_prepared", rows)
            return None
        if not prepare_moe_pre_mono(dev):
            note_fallback("rtk_prepare_declined", rows)
            return None
        state = _states[idx]
    bentry = state.rtk_buckets.get(rows)
    if bentry is None:
        note_fallback("rtk_bucket_missing", rows)
        return None
    stream = current_raw_stream(idx)
    capturing = torch.cuda.is_current_stream_capturing()
    scratch = _launch_scratch(state, stream, capturing)
    if scratch is None:
        reason = (
            "rtk_unreset_graph_capture" if capturing else "rtk_eager_stream_mismatch"
        )
        note_fallback(reason, rows)
        return None
    if capturing:
        launch_idx = bentry.graph_seq
        sync_ptr = bentry.graph_sync_ptr
    else:
        if bentry.eager_seq >= 500_000:
            bentry.eager_sync_counters.zero_()
            bentry.eager_seq = 0
        launch_idx = bentry.eager_seq
        sync_ptr = bentry.eager_sync_ptr

    topk_weights = torch.empty((rows, TOPK), dtype=torch.float32, device=dev)
    topk_ids = torch.empty((rows, TOPK), dtype=torch.int32, device=dev)
    karg = bytearray(state._rtk_template)
    _ROUTER_PACK.pack_into(
        karg,
        0,
        scratch.gating_ptr,
        int(x.data_ptr()),
        int(gate_weight.data_ptr()),
        0,
        scratch.router_ws_ptr,
        scratch.router_sem_ptr,
        rows,
        EXPERTS,
        HIDDEN,
        HIDDEN,
    )
    _TOPK_EXP_PACK.pack_into(
        karg,
        64,
        scratch.gating_ptr,
        int(correction_bias.data_ptr()),
        int(topk_weights.data_ptr()),
        int(topk_ids.data_ptr()),
        TOPK,
        TOPK,
        rows,
        float(routed_scaling_factor),
        EXPERTS,
        0,
        0,
        0 if num_valid_rows is None else int(num_valid_rows.data_ptr()),
    )
    _JOIN1_PACK.pack_into(karg, 400, sync_ptr, TGS * (launch_idx + 1), 0)

    cbuf = (ctypes.c_ubyte * RTK_KERNARG_BYTES).from_buffer_copy(karg)
    if bentry.thunks:
        thunk_idx = (layer_id if layer_id >= 0 else scratch.thunk_cursor) % len(
            bentry.thunks
        )
        fn = bentry.thunks[thunk_idx]
    else:
        fn = bentry.func
    scratch.thunk_cursor += 1
    launch_co(
        fn,
        (TGS, 1, 1),
        (bentry.threads, 1, 1),
        cbuf,
        stream=stream,
        shared_mem=0,
    )
    if capturing:
        bentry.graph_seq = launch_idx + 1
    else:
        bentry.eager_seq = launch_idx + 1
    note_hit_rtk(rows)
    return topk_weights, topk_ids


def try_moe_pre_mono(
    *,
    residual: torch.Tensor,
    pre_mix: torch.Tensor,
    sublayer_output: torch.Tensor | None,
    post_mix: torch.Tensor | None,
    combination: torch.Tensor | None,
    hc_fn_packed: torch.Tensor | None,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    post_mult: float,
    norm_eps: float,
    gate_weight: torch.Tensor,
    correction_bias: torch.Tensor,
    routed_scaling_factor: float,
    topk: int,
    renormalize: bool,
    scoring_func: str,
    num_fused_shared_experts: int,
    num_valid_rows: torch.Tensor | None,
    layer_id: int = 0,
) -> (
    tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]
    | None
):
    """Run fused 3-op `ffn_mhc + router_r2 + top_k` for `rows in R2_BUCKETS`; return None otherwise."""
    if not enabled():
        return None
    if (
        not isinstance(residual, torch.Tensor)
        or not residual.is_cuda
        or residual.ndim < 3
        or residual.shape[-2:] != (HC_MULT, HIDDEN)
    ):
        return None
    *outer, hc_mult, hidden = residual.shape
    rows = residual.numel() // (HC_MULT * HIDDEN)
    if rows not in R2_BUCKET_SET:
        return None
    dev = residual.device
    if (
        hc_fn_packed is None
        or sublayer_output is None
        or post_mix is None
        or combination is None
    ):
        note_fallback("r2_missing_seam_inputs", rows)
        return None
    if (
        dev.index is None
        or topk != TOPK
        or not renormalize
        or scoring_func != "sqrtsoftplus"
        or num_fused_shared_experts != 0
        or sinkhorn_iters != 20
    ):
        note_fallback("r2_config_mismatch", rows)
        return None
    tensors = (
        residual,
        pre_mix,
        sublayer_output,
        post_mix,
        combination,
        hc_fn_packed,
        hc_scale,
        hc_base,
        norm_weight,
        gate_weight,
        correction_bias,
    )
    if not all(
        isinstance(t, torch.Tensor) and t.device == dev and t.is_contiguous()
        for t in tensors
    ):
        note_fallback("r2_non_contiguous", rows)
        return None
    # mega_mhc_shuffle_fn exposes its packed BF16 pairs as int32. The
    # residual's outer dimensions are flattened to rows by the fixed ABI.
    mix_shape = (*outer, HC_MULT)
    if (
        residual.dtype != torch.bfloat16
        or sublayer_output.dtype != torch.bfloat16
        or sublayer_output.shape != (*outer, HIDDEN)
        or pre_mix.dtype != torch.float32
        or pre_mix.shape != mix_shape
        or post_mix.dtype != torch.float32
        or post_mix.shape not in (mix_shape, (*mix_shape, 1))
        or combination.dtype != torch.float32
        or combination.shape != (*mix_shape, HC_MULT)
        or hc_fn_packed.dtype != torch.int32
        or hc_fn_packed.shape != (HIDDEN // 32, HC_MULT, 3, 4, 16, 4)
        or hc_scale.dtype != torch.float32
        or hc_scale.shape != (3,)
        or hc_base.dtype != torch.float32
        or hc_base.shape != (24,)
        or norm_weight.dtype != torch.bfloat16
        or norm_weight.shape != (HIDDEN,)
        or gate_weight.dtype != torch.bfloat16
        or gate_weight.shape != (EXPERTS, HIDDEN)
        or correction_bias.dtype != torch.float32
        or correction_bias.shape != (EXPERTS,)
        or int(correction_bias.data_ptr()) % 8 != 0
    ):
        note_fallback("r2_dtype_or_shape", rows)
        return None
    if not _valid_num_valid_rows(num_valid_rows, dev):
        note_fallback("r2_bad_num_valid_rows", rows)
        return None

    idx = dev.index
    state = _states.get(idx)
    if torch.cuda.current_device() != idx:
        note_fallback("r2_wrong_current_device", rows)
        return None
    if state is None:
        if (
            _sealed
            or idx in _sealed_devices
            or idx in _disabled_devices
            or torch.cuda.is_current_stream_capturing()
        ):
            note_fallback("r2_not_prepared", rows)
            return None
        if not prepare_moe_pre_mono(dev):
            note_fallback("r2_prepare_declined", rows)
            return None
        state = _states[idx]
    bentry = state.r2_buckets.get(rows)
    if bentry is None:
        note_fallback("r2_bucket_missing", rows)
        return None
    stream = current_raw_stream(idx)
    capturing = torch.cuda.is_current_stream_capturing()
    scratch = _launch_scratch(state, stream, capturing)
    if scratch is None:
        reason = "r2_unreset_graph_capture" if capturing else "r2_eager_stream_mismatch"
        note_fallback(reason, rows)
        return None
    if capturing:
        launch_idx = bentry.graph_seq
        sync_ptr = bentry.graph_sync_ptr
    else:
        if bentry.eager_seq >= 500_000:
            bentry.eager_sync_counters.zero_()
            bentry.eager_seq = 0
        launch_idx = bentry.eager_seq
        sync_ptr = bentry.eager_sync_ptr

    residual_out = torch.empty_like(residual)
    layer_input = residual.new_empty((*outer, hidden))
    next_pre = residual.new_empty((*outer, hc_mult), dtype=torch.float32)
    post_out = residual.new_empty((*outer, hc_mult), dtype=torch.float32)
    comb_out = residual.new_empty((*outer, hc_mult, hc_mult), dtype=torch.float32)
    quant_out = residual.new_empty((*outer, hidden), dtype=torch.float8_e4m3fn)
    quant_scale = residual.new_empty((*outer, hidden // 32), dtype=torch.float8_e8m0fnu)
    topk_weights = residual.new_empty((rows, TOPK), dtype=torch.float32)
    topk_ids = residual.new_empty((rows, TOPK), dtype=torch.int32)

    karg = pack_r2_kernarg_bytes(
        template=state._r2_template,
        rows=rows,
        mhc_split_k=bentry.mhc_split_k,
        n_virtual=bentry.n_virtual,
        records_off=bentry.records_off,
        launch_idx=launch_idx,
        sync_ptr=sync_ptr,
        mhc_partials_ptr=scratch.mhc_partials_ptr,
        mhc_counters_ptr=scratch.mhc_counters_ptr,
        router_ws_ptr=scratch.router_ws_ptr,
        router_sem_ptr=scratch.router_sem_ptr,
        gating_ptr=scratch.gating_ptr,
        residual_ptr=int(residual.data_ptr()),
        sublayer_ptr=int(sublayer_output.data_ptr()),
        post_mix_ptr=int(post_mix.data_ptr()),
        comb_mix_ptr=int(combination.data_ptr()),
        pre_mix_ptr=int(pre_mix.data_ptr()),
        fn_packed_ptr=int(hc_fn_packed.data_ptr()),
        residual_out_ptr=int(residual_out.data_ptr()),
        post_out_ptr=int(post_out.data_ptr()),
        comb_out_ptr=int(comb_out.data_ptr()),
        layer_input_ptr=int(layer_input.data_ptr()),
        next_pre_ptr=int(next_pre.data_ptr()),
        hc_scale_ptr=int(hc_scale.data_ptr()),
        hc_base_ptr=int(hc_base.data_ptr()),
        norm_weight_ptr=int(norm_weight.data_ptr()),
        quant_out_ptr=int(quant_out.data_ptr()),
        quant_scale_ptr=int(quant_scale.data_ptr()),
        gate_weight_ptr=int(gate_weight.data_ptr()),
        correction_bias_ptr=int(correction_bias.data_ptr()),
        topk_weights_ptr=int(topk_weights.data_ptr()),
        topk_ids_ptr=int(topk_ids.data_ptr()),
        num_valid_rows_ptr=(
            0 if num_valid_rows is None else int(num_valid_rows.data_ptr())
        ),
        rms_eps=float(rms_eps),
        hc_eps=float(hc_eps),
        post_mult=float(post_mult),
        norm_eps=float(norm_eps),
        sinkhorn_iters=int(sinkhorn_iters),
        routed_scaling_factor=float(routed_scaling_factor),
    )

    cbuf = (ctypes.c_ubyte * R2_KERNARG_BYTES).from_buffer_copy(karg)
    if bentry.thunks:
        thunk_idx = (layer_id if layer_id >= 0 else scratch.thunk_cursor) % len(
            bentry.thunks
        )
        fn = bentry.thunks[thunk_idx]
    else:
        fn = bentry.func
    scratch.thunk_cursor += 1

    launch_co(
        fn,
        (TGS, 1, 1),
        (bentry.threads, 1, 1),
        cbuf,
        stream=stream,
        shared_mem=0,
    )
    if capturing:
        bentry.graph_seq = launch_idx + 1
    else:
        bentry.eager_seq = launch_idx + 1
    note_hit_r2(rows)
    return (
        residual_out,
        layer_input,
        quant_out,
        quant_scale,
        next_pre,
        post_out,
        comb_out,
        topk_weights,
        topk_ids,
    )
