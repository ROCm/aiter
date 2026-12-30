# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Persistent attention fusion launchers for DeepSeek-V4.1 on gfx1250.

Three complementary persistent decode fusion tiers (`q_len = 6`):
  1. PLAIN_BUCKETS (6, 12, 18, 24, 30, 36, 42, 48, 72, 96):
       7-op `attn_mono_r<rows>.co` (848 B kernarg, 32 SWA/REUSE layers).
  2. QKV_Q_BUCKETS (144, 192, 240, 288, 336, 384):
       3-op `qkv_q_iod_r<rows>.co` (`wqkv_a -> dual_rmsnorm_fused_kv_ring ->
       wq_b_iod4_s102`, 352 B kernarg, 32 SWA/REUSE layers), emitting BF16 `query`
       and planar KV ring bit-identically (`0-ULP`) into native multi-split
       `_asm_sparse_prefill_v41` so long-KV (16K..64K+) retains full cluster
       Split-K throughput.
  3. WO_AB_BUCKETS (144, 192, 288, 384, 480, opt-in via `AITER_DSV41_ATTN_WO_AB_IOD=1`):
       2-op `wo_ab_iod_r<rows>.co` (`wo_a_iod4 -> [s102 + wob1_hoist] ->
       wo_b_iod4_s102`, 144 B kernarg, ALL 40 main-model layers including FULL
       and REINDEX), bit-identical (`0-ULP`) to `dep4` `wo_a + wo_b`.

Residency note: each 256-TG persistent launch occupies all 256 CUs (`1 TG/CU`).
Launches must be serialized on a single stream per device (standard ATOM main-stream
decode execution; TBO and side-stream draft are excluded).
"""

from __future__ import annotations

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
from .dsv41_moe_pre_mono import _elf_symbol_offsets

logger = logging.getLogger("aiter")

PLAIN_BUCKETS = (6, 12, 18, 24, 30, 36, 42, 48, 72, 96)
BUCKETS = PLAIN_BUCKETS
PLAIN_BUCKET_SET = frozenset(PLAIN_BUCKETS)
BUCKET_SET = PLAIN_BUCKET_SET
IOD_BUCKET_SET: frozenset[int] = frozenset()

QKV_Q_BUCKETS = (144, 192, 240, 288, 336, 384)
QKV_Q_BUCKET_SET = frozenset(QKV_Q_BUCKETS)
WO_AB_BUCKETS = (144, 192, 288, 384, 480)
WO_AB_BUCKET_SET = frozenset(WO_AB_BUCKETS)

PLAIN_MAX_ROWS = 96
QKV_Q_MAX_ROWS = 384
WO_AB_MAX_ROWS = 480
MAX_ROWS = 480
TGS = 256
THREADS = 128
HIDDEN = 5120
Q_LORA_RANK = 1280
KV_LORA_RANK = 512
QKV_OUT = Q_LORA_RANK + KV_LORA_RANK  # 1792
HEADS = 64
HEAD_DIM = 512
GROUPS = 8
O_RANK = 1024
RING_CONST = 133  # 128 SWA + 5 speculative tokens (q_len = 6)

PLAIN_KERNARG_BYTES = 848
QKV_Q_KERNARG_BYTES = 352
WO_AB_KERNARG_BYTES = 144
MLA_MULTI_FLAG = 1 << 63
SYNC_SLICE_BYTES = 8192  # 256 B aligned
PROBE_SYMBOL = "mono_alignment_probe"
PROBE_BLOCK = (64, 1, 1)
PROBE_PC_AFTER = 12
_REQUIRED_OPS = ("wqkv_a", "dual_rmsnorm", "wq_b", "rope", "h64_mla", "wo_a", "wo_b")

_GEMM_PACK = struct.Struct("<6Q")
_GEMM_IOD4_PACK = struct.Struct("<6Qi")
_DUAL_PACK = struct.Struct("<7Q8i2fi4x2Q")
_DUALKV_PACK = struct.Struct("<15Q9i2fi2Q")
_ROPE_PACK = struct.Struct("<5Q2i7Q5i4x2Q")
_ROPE_HID_HEAD = struct.Struct("<3I3H3H")
_ROPE_HID_DIMS = struct.Struct("<H")
_ROPE_HID_LDS = struct.Struct("<I")
_MLA_FIR2_PACK = struct.Struct("<2QQ9Qf3I2Q4Q")
_JOIN_PACK = struct.Struct("<QII")

assert _GEMM_PACK.size == 48
assert _GEMM_IOD4_PACK.size == 52
assert _DUAL_PACK.size == 120
assert _DUALKV_PACK.size == 184
assert _ROPE_PACK.size == 144
assert _MLA_FIR2_PACK.size == 160
assert _JOIN_PACK.size == 16

_lock = threading.Lock()
_manifest_cache: dict | None = None
_states: dict[int, _DeviceState] = {}
_disabled_devices: set[int] = set()
_sealed_devices: set[int] = set()
_global_disabled = False
_hits: dict[int, int] = {}
_hits_qkv_q: dict[int, int] = {}
_hits_wo_ab: dict[int, int] = {}
_fallbacks: dict[str, int] = {}


def _resolve_asset_dir() -> Path:
    env_asm = os.environ.get("AITER_ASM_DIR")
    if env_asm:
        for sub in (
            Path(env_asm) / "dsv41_mono" / "attn",
            Path(env_asm) / "gfx1250" / "dsv41_mono" / "attn",
        ):
            if sub.is_dir():
                return sub
    env_meta = os.environ.get("AITER_META_DIR")
    roots = [Path(env_meta)] if env_meta else []
    pkg_root = Path(__file__).resolve().parents[2]
    roots.extend([pkg_root, pkg_root / "aiter_meta"])
    for r in roots:
        cand = r / "hsa" / "gfx1250" / "dsv41_mono" / "attn"
        if cand.is_dir():
            return cand
    return pkg_root / "hsa" / "gfx1250" / "dsv41_mono" / "attn"


def enabled(dev_idx: int | None = None) -> bool:
    return not _global_disabled and (
        dev_idx is None or dev_idx not in _disabled_devices
    )


def sandwich_iod_enabled(dev_idx: int | None = None) -> bool:
    """Gate for long-KV-immune 3-op `qkv_q_iod` (+ optional 2-op `wo_ab_iod`) fusion."""
    return enabled(dev_idx)


def wo_ab_iod_enabled(dev_idx: int | None = None) -> bool:
    """Opt-in gate for 2-op `wo_ab_iod` (off by default: dep4 placed wo_a+wo_b is faster across all buckets)."""
    return (
        sandwich_iod_enabled(dev_idx)
        and os.environ.get("AITER_DSV41_ATTN_WO_AB_IOD", "0") == "1"
    )


def note_hit(rows: int) -> None:
    _hits[rows] = _hits.get(rows, 0) + 1


def note_hit_qkv_q(rows: int) -> None:
    _hits_qkv_q[rows] = _hits_qkv_q.get(rows, 0) + 1


def note_hit_wo_ab(rows: int) -> None:
    _hits_wo_ab[rows] = _hits_wo_ab.get(rows, 0) + 1


def note_fallback(reason: str, rows: int = 0) -> None:
    key = f"{reason}:{int(rows)}"
    _fallbacks[key] = _fallbacks.get(key, 0) + 1


def stats() -> dict:
    return {
        "prepared_devices": sorted(_states.keys()),
        "disabled_devices": sorted(_disabled_devices),
        "sealed_devices": sorted(_sealed_devices),
        "sealed": bool(_sealed_devices),
        "hits_total": sum(_hits.values())
        + sum(_hits_qkv_q.values())
        + sum(_hits_wo_ab.values()),
        "hits_by_rows": dict(sorted(_hits.items())),
        "hits_qkv_q_by_rows": dict(sorted(_hits_qkv_q.items())),
        "hits_wo_ab_by_rows": dict(sorted(_hits_wo_ab.items())),
        "fallbacks_total": sum(_fallbacks.values()),
        "fallbacks_by_reason": dict(sorted(_fallbacks.items())),
    }


class _ScratchBank:
    """Reusable intermediate activation buffers sized independently per sub-stage."""

    __slots__ = (
        "back_rows",
        "front_rows",
        "mono_rows",
        "o_fp8",
        "o_scl",
        "q_bf16",
        "q_fp8",
        "q_scl",
        "qkv",
        "sq",
        "woa_fp8",
        "woa_scl",
        "yk",
        "yq",
    )

    def __init__(
        self,
        *,
        mono_rows: int,
        front_rows: int,
        back_rows: int,
        device: torch.device,
    ) -> None:
        self.mono_rows = mono_rows
        self.front_rows = front_rows
        self.back_rows = back_rows
        r_front = max(mono_rows, front_rows)
        r_back = max(mono_rows, back_rows)
        self.qkv = torch.empty((r_front, QKV_OUT), dtype=torch.bfloat16, device=device)
        self.yq = torch.empty(
            (r_front, Q_LORA_RANK), dtype=torch.float8_e4m3fn, device=device
        )
        self.sq = torch.empty(
            (r_front, Q_LORA_RANK // 32), dtype=torch.uint8, device=device
        )
        self.yk = torch.empty(
            (r_front, KV_LORA_RANK), dtype=torch.bfloat16, device=device
        )
        self.q_bf16 = torch.empty(
            (mono_rows, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device
        )
        self.q_fp8 = torch.empty(
            (mono_rows, HEADS, HEAD_DIM), dtype=torch.float8_e4m3fn, device=device
        )
        self.q_scl = torch.empty(
            (mono_rows, HEADS, HEAD_DIM // 32), dtype=torch.uint8, device=device
        )
        self.o_fp8 = torch.empty(
            (mono_rows, GROUPS, 8 * HEAD_DIM), dtype=torch.float8_e4m3fn, device=device
        )
        self.o_scl = torch.empty(
            (mono_rows, GROUPS, (8 * HEAD_DIM) // 32), dtype=torch.uint8, device=device
        )
        self.woa_fp8 = torch.empty(
            (r_back, GROUPS, O_RANK), dtype=torch.float8_e4m3fn, device=device
        )
        self.woa_scl = torch.empty(
            (r_back, GROUPS, O_RANK // 32), dtype=torch.uint8, device=device
        )


class _BucketEntry:
    __slots__ = (
        "eager_seq",
        "eager_sync_i32",
        "eager_sync_ptr",
        "graph_seq",
        "graph_sync_ptr",
        "iod_keys",
        "join_plan",
        "kernarg_bytes",
        "kind",
        "mla_multi_flag",
        "n_cnt_aid",
        "rope_group_params",
        "rows",
        "seg_offsets",
        "template",
        "thunks",
    )

    def __init__(
        self,
        *,
        rows: int,
        kind: str,
        kernarg_bytes: int,
        template: bytes,
        seg_offsets: dict[str, int],
        iod_keys: dict[str, tuple[int, int] | None] | None,
        mla_multi_flag: bool,
        rope_group_params: tuple[int, int, int] | None,
        thunks: tuple[object, ...],
        join_plan: tuple[tuple[int, bool], ...],
        eager_sync_i32: torch.Tensor,
        eager_sync_ptr: int,
        graph_sync_ptr: int,
    ) -> None:
        self.rows = rows
        self.kind = kind
        self.kernarg_bytes = kernarg_bytes
        self.template = template
        self.seg_offsets = seg_offsets
        self.iod_keys = iod_keys
        self.mla_multi_flag = mla_multi_flag
        self.rope_group_params = rope_group_params
        self.thunks = thunks
        self.join_plan = join_plan
        self.n_cnt_aid = sum(1 for _, is_cnt in join_plan if is_cnt)
        self.eager_sync_i32 = eager_sync_i32
        self.eager_sync_ptr = eager_sync_ptr
        self.graph_sync_ptr = graph_sync_ptr
        self.eager_seq = 0
        self.graph_seq = 0


class _DeviceState:
    def __init__(
        self,
        device: torch.device,
        buckets: dict[int, _BucketEntry],
        qkv_q_buckets: dict[int, _BucketEntry],
        wo_ab_buckets: dict[int, _BucketEntry],
        eager_arena: torch.Tensor,
        graph_arena: torch.Tensor,
        eager_scratch: _ScratchBank,
        graph_scratch: _ScratchBank,
    ) -> None:
        self.device = device
        self.buckets = buckets
        self.qkv_q_buckets = qkv_q_buckets
        self.wo_ab_buckets = wo_ab_buckets
        self.all_entries = (
            list(buckets.values())
            + list(qkv_q_buckets.values())
            + list(wo_ab_buckets.values())
        )
        self._raw_arenas: tuple[torch.Tensor, torch.Tensor] | None = None
        self.eager_arena = eager_arena
        self.graph_arena = graph_arena
        self.eager_scratch = eager_scratch
        self.graph_scratch = graph_scratch
        self.thunk_cursor = 0
        self.capture_reset_ok = False


def _load_manifest() -> tuple[Path, dict]:
    global _manifest_cache
    asset_dir = _resolve_asset_dir()
    if _manifest_cache is None:
        manifest_path = asset_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Missing dsv41_attn_mono manifest: {manifest_path}"
            )
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            man.get("schema") != 4
            or int(man.get("plain_kernarg_bytes", 0)) != PLAIN_KERNARG_BYTES
            or int(man.get("qkv_q_kernarg_bytes", 0)) != QKV_Q_KERNARG_BYTES
            or int(man.get("wo_ab_kernarg_bytes", 0)) != WO_AB_KERNARG_BYTES
        ):
            raise ValueError(
                f"Incompatible dsv41_attn_mono manifest schema in {manifest_path}"
            )
        _manifest_cache = man
    return asset_dir, _manifest_cache


def _alloc_aligned_arena(
    num_slots: int, slot_bytes: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    total = num_slots * slot_bytes
    raw = torch.zeros((total + 256,), dtype=torch.uint8, device=device)
    mis = int(raw.data_ptr()) % 256
    pad = (256 - mis) % 256
    aligned = raw[pad : pad + total].view(num_slots, slot_bytes)
    assert int(aligned.data_ptr()) % 256 == 0
    return raw, aligned


def _verify_runtime_alignment(
    co_path: Path, co_bytes: bytes, kname: str, dev_idx: int, dev: torch.device
) -> None:
    syms = _elf_symbol_offsets(co_bytes)
    probe_fn = get_function(str(co_path), PROBE_SYMBOL, dev_idx)
    probe_buf = torch.full((256,), -1, dtype=torch.int64, device=dev)
    probe_karg = (ctypes.c_ubyte * 8).from_buffer_copy(
        struct.pack("<Q", int(probe_buf.data_ptr()))
    )
    launch_co(
        probe_fn,
        (1, 1, 1),
        PROBE_BLOCK,
        probe_karg,
        stream=current_raw_stream(dev_idx),
        shared_mem=0,
    )
    torch.cuda.synchronize(dev)
    pc = int(probe_buf[0].item()) & ((1 << 64) - 1)
    entry_va = pc - PROBE_PC_AFTER - (syms[PROBE_SYMBOL] - syms[kname])
    if entry_va <= 0 or (entry_va & 0x3FFF) != 0:
        raise RuntimeError(
            f"dsv41_attn_mono {kname} entry VA {entry_va:#x} is not 16 KiB aligned on device {dev}"
        )


def _valid_placed_weight(weight: torch.Tensor, source: torch.Tensor) -> bool:
    # The packed destination, not the cache key/source, is passed to ASM.
    return (
        isinstance(weight, torch.Tensor)
        and weight.device == source.device
        and weight.dtype == source.dtype
        and weight.shape == source.shape
        and weight.is_contiguous()
    )


def _resolve_iod_view(w_3d: torch.Tensor, tn: int, tk: int, *, capturing: bool):
    """Fetch or eagerly pack dual-AID 16 KiB grain view in `dep4.placed_cache`."""
    from .flydsl import dep4

    if not dep4.active():
        return None
    dev_idx = (
        w_3d.device.index
        if w_3d.device.index is not None
        else torch.cuda.current_device()
    )
    if torch.cuda.current_device() != dev_idx:
        return None
    key = (int(w_3d.data_ptr()), int(tn), int(tk))
    with dep4._lock:
        view = dep4.placed_cache.get(key)
        if key in dep4._rejected or (
            view is not None
            and (
                view.version != dep4._version(w_3d)
                or view.source.device != w_3d.device
                or view.source.dtype != w_3d.dtype
                or view.source.shape != w_3d.shape
                or not _valid_placed_weight(view.weight, w_3d)
            )
        ):
            return None
        if capturing:
            if view is None:
                return None
            dep4._captures.setdefault(
                (dev_idx, torch.cuda.current_stream(dev_idx).cuda_stream), True
            )
            return view
        if view is not None:
            return view
        if dev_idx in _sealed_devices or not dep4.preparing():
            return None
        cost = (dep4._pages(w_3d.nbytes) + 1) * dep4._PAGE
        if (
            not dep4.partition_supported(dev_idx)
            or dep4._used.get(dev_idx, 0) + cost > dep4._CACHE_LIMIT
        ):
            return None
        try:
            with torch.cuda.device(dev_idx):
                view = dep4._pack(w_3d, int(tn), int(tk))
        except (RuntimeError, OSError, MemoryError):
            view = None
        if view is None or not _valid_placed_weight(view.weight, w_3d):
            dep4._rejected.add(key)
            return None
        actual_cost = view.cost if view.cost is not None else cost
        dep4._used[dev_idx] = dep4._used.get(dev_idx, 0) + actual_cost
        dep4.placed_cache[key] = view
        return view


def _build_entry(
    *,
    rows: int,
    family: str,
    info: dict,
    asset_dir: Path,
    dev_idx: int,
    dev: torch.device,
    e_slot: torch.Tensor,
    g_slot: torch.Tensor,
) -> _BucketEntry:
    if not info.get("pass7_passed"):
        raise RuntimeError(
            f"Missing pass7_passed verification in manifest for {family} r={rows}"
        )
    kbytes = int(info["kernarg_bytes"])
    if family == "mono7":
        kind = "plain"
        exp_kb = PLAIN_KERNARG_BYTES
        req_ops = _REQUIRED_OPS
        req_ik = ()
    elif family == "qkv_q":
        kind = "qkv_q"
        exp_kb = QKV_Q_KERNARG_BYTES
        req_ops = ("wqkv_a", "dual_rmsnorm", "wq_b")
        req_ik = ("wq_b",)
    elif family == "wo_ab":
        kind = "wo_ab"
        exp_kb = WO_AB_KERNARG_BYTES
        req_ops = ("wo_a", "wo_b")
        req_ik = ("wo_a", "wo_b")
    else:
        raise ValueError(family)

    if kbytes != exp_kb:
        raise RuntimeError(
            f"Unexpected kernarg_bytes for {family} r={rows}: {kbytes} != {exp_kb}"
        )

    co_path = asset_dir / info["co"]
    if not co_path.is_file():
        raise FileNotFoundError(f"Missing {co_path}")
    co_bytes = co_path.read_bytes()
    digest = hashlib.sha256(co_bytes).hexdigest()
    if digest != info["co_sha256"]:
        raise RuntimeError(
            f"SHA-256 mismatch for {co_path}: {digest} != {info['co_sha256']}"
        )

    kname = str(info.get("kernel_symbol", f"attn_mono_r{rows}"))
    thunks = tuple(
        get_function(str(co_path), sym, dev_idx) for sym in info["fake_pc_thunks"]
    )
    if not thunks:
        raise RuntimeError(f"Empty fake_pc_thunks for {family} r={rows}")
    _verify_runtime_alignment(co_path, co_bytes, kname, dev_idx, dev)

    seg_offsets = {str(s["op"]): int(s["offset"]) for s in info["op_segments"]}
    if any(op not in seg_offsets for op in req_ops):
        raise RuntimeError(
            f"Missing op_segments in {family} r={rows}: {sorted(seg_offsets)}"
        )

    mla_multi_flag = bool(info.get("mla_multi_flag", False))
    if family == "mono7" and mla_multi_flag != (rows > TGS):
        raise RuntimeError(f"Invalid mla_multi_flag={mla_multi_flag} for r={rows}")

    tmpl = bytearray(kbytes)
    rope_gp: tuple[int, int, int] | None = None
    iod_keys_parsed: dict[str, tuple[int, int] | None] | None = None
    if kind == "iod":
        rg = info["rope_group_mode"]
        rope_gp = (int(rg[0]), int(rg[1]), int(rg[2]))
        if rope_gp[0] != 5 * rows or rope_gp[1] <= 0 or rope_gp[2] <= 0:
            raise RuntimeError(f"Invalid rope_group_mode {rope_gp} for r={rows}")
        rope_off = seg_offsets["rope"]
        _ROPE_HID_HEAD.pack_into(
            tmpl, rope_off + 144, TGS, 1, 1, THREADS, 1, 1, 0, 0, 0
        )
        _ROPE_HID_DIMS.pack_into(tmpl, rope_off + 144 + 64, 3)
        _ROPE_HID_LDS.pack_into(tmpl, rope_off + 144 + 120, rope_gp[2])

    if req_ik:
        raw_ik = info["iod_keys"]
        if any(k not in raw_ik for k in req_ik):
            raise RuntimeError(
                f"Missing iod_keys in {family} r={rows}: {sorted(raw_ik)}"
            )
        iod_keys_parsed = {
            k: (None if v is None else (int(v[0]), int(v[1])))
            for k, v in raw_ik.items()
        }

    join_plan_list: list[tuple[int, bool]] = []
    for jm in info["join_metas"]:
        proto = jm["protocol"]
        if proto == "CNT_AID_SMEM":
            join_plan_list.append((int(jm["offset"]), True))
        elif proto == "AID_LOCAL_EPOCH_B8":
            join_plan_list.append((int(jm["offset"]), False))
        else:
            raise RuntimeError(
                f"Unsupported join protocol {proto!r} in {family} r={rows}"
            )

    return _BucketEntry(
        rows=rows,
        kind=kind,
        kernarg_bytes=kbytes,
        template=bytes(tmpl),
        seg_offsets=seg_offsets,
        iod_keys=iod_keys_parsed,
        mla_multi_flag=mla_multi_flag,
        rope_group_params=rope_gp,
        thunks=thunks,
        join_plan=tuple(join_plan_list),
        eager_sync_i32=e_slot.view(torch.int32),
        eager_sync_ptr=int(e_slot.data_ptr()),
        graph_sync_ptr=int(g_slot.data_ptr()),
    )


def prepare_attn_mono(
    device: torch.device | int | None = None,
    *,
    max_rows: int = MAX_ROWS,
) -> bool:
    """Preload Pass-7 verified 7-op, 3-op `qkv_q_iod`, and 2-op `wo_ab_iod` code objects."""
    global _global_disabled
    if not enabled():
        return False
    if os.environ.get("HSA_CU_MASK") or os.environ.get("ROC_GLOBAL_CU_MASK"):
        logger.warning(
            "Disabling dsv41_attn_mono because HSA_CU_MASK / ROC_GLOBAL_CU_MASK is set"
        )
        _global_disabled = True
        return False
    if not torch.cuda.is_available() or not is_gfx1250_asm_supported():
        return False
    if device is None:
        dev_idx = torch.cuda.current_device()
        dev = torch.device("cuda", dev_idx)
    elif isinstance(device, int):
        dev_idx = device
        dev = torch.device("cuda", dev_idx)
    else:
        dev = device
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        dev = torch.device("cuda", dev_idx)
    if dev_idx in _disabled_devices:
        return False
    if get_gfx_from_device(dev_idx) != "gfx1250":
        return False
    props = torch.cuda.get_device_properties(dev_idx)
    if getattr(props, "multi_processor_count", 0) != TGS:
        return False

    with _lock:
        if dev_idx in _states:
            return True
        if (
            dev_idx in _sealed_devices
            or dev_idx in _disabled_devices
            or torch.cuda.is_current_stream_capturing()
        ):
            note_fallback("prepare_after_seal_or_capture", 0)
            return False
        try:
            asset_dir, manifest = _load_manifest()
            from .flydsl import dep4

            dep4_on = dep4.enabled()
            sand_on = dep4_on and sandwich_iod_enabled(dev_idx)
            woab_on = dep4_on and wo_ab_iod_enabled(dev_idx)

            req_max = max(PLAIN_MAX_ROWS, int(max_rows))
            mono7_cands = [
                r for r in PLAIN_BUCKETS if r <= min(PLAIN_MAX_ROWS, req_max)
            ]
            qkvq_cands = [
                r
                for r in QKV_Q_BUCKETS
                if sand_on and r <= min(QKV_Q_MAX_ROWS, req_max)
            ]
            woab_cands = [
                r
                for r in WO_AB_BUCKETS
                if woab_on and r <= min(WO_AB_MAX_ROWS, req_max)
            ]

            total_slots = len(mono7_cands) + len(qkvq_cands) + len(woab_cands)
            if total_slots == 0:
                return False

            _raw_eager, eager_arena = _alloc_aligned_arena(
                total_slots, SYNC_SLICE_BYTES, dev
            )
            _raw_graph, graph_arena = _alloc_aligned_arena(
                total_slots, SYNC_SLICE_BYTES, dev
            )

            bucket_map: dict[int, _BucketEntry] = {}
            qkvq_map: dict[int, _BucketEntry] = {}
            woab_map: dict[int, _BucketEntry] = {}
            slot_idx = 0

            with torch.cuda.device(dev_idx):
                for rows in mono7_cands:
                    info = manifest["buckets"][str(rows)]
                    e_slot = eager_arena[slot_idx]
                    g_slot = graph_arena[slot_idx]
                    slot_idx += 1
                    bucket_map[rows] = _build_entry(
                        rows=rows,
                        family="mono7",
                        info=info,
                        asset_dir=asset_dir,
                        dev_idx=dev_idx,
                        dev=dev,
                        e_slot=e_slot,
                        g_slot=g_slot,
                    )

                for rows in qkvq_cands:
                    info = manifest["qkv_q_buckets"][str(rows)]
                    e_slot = eager_arena[slot_idx]
                    g_slot = graph_arena[slot_idx]
                    slot_idx += 1
                    try:
                        qkvq_map[rows] = _build_entry(
                            rows=rows,
                            family="qkv_q",
                            info=info,
                            asset_dir=asset_dir,
                            dev_idx=dev_idx,
                            dev=dev,
                            e_slot=e_slot,
                            g_slot=g_slot,
                        )
                    except Exception as qq_exc:
                        logger.warning(
                            "Skipping qkv_q_iod r=%d on cuda:%d: %s",
                            rows,
                            dev_idx,
                            qq_exc,
                            exc_info=True,
                        )

                for rows in woab_cands:
                    info = manifest["wo_ab_buckets"][str(rows)]
                    e_slot = eager_arena[slot_idx]
                    g_slot = graph_arena[slot_idx]
                    slot_idx += 1
                    try:
                        woab_map[rows] = _build_entry(
                            rows=rows,
                            family="wo_ab",
                            info=info,
                            asset_dir=asset_dir,
                            dev_idx=dev_idx,
                            dev=dev,
                            e_slot=e_slot,
                            g_slot=g_slot,
                        )
                    except Exception as wb_exc:
                        logger.warning(
                            "Skipping wo_ab_iod r=%d on cuda:%d: %s",
                            rows,
                            dev_idx,
                            wb_exc,
                            exc_info=True,
                        )

            mono_r = max(bucket_map.keys()) if bucket_map else PLAIN_MAX_ROWS
            front_r = max(qkvq_map.keys()) if qkvq_map else mono_r
            back_r = max(woab_map.keys()) if woab_map else mono_r
            eager_scratch = _ScratchBank(
                mono_rows=mono_r, front_rows=front_r, back_rows=back_r, device=dev
            )
            graph_scratch = _ScratchBank(
                mono_rows=mono_r, front_rows=front_r, back_rows=back_r, device=dev
            )

            st = _DeviceState(
                device=dev,
                buckets=bucket_map,
                qkv_q_buckets=qkvq_map,
                wo_ab_buckets=woab_map,
                eager_arena=eager_arena,
                graph_arena=graph_arena,
                eager_scratch=eager_scratch,
                graph_scratch=graph_scratch,
            )
            st._raw_arenas = (_raw_eager, _raw_graph)
            _states[dev_idx] = st
            logger.info(
                "Prepared dsv41_attn_mono on cuda:%d (mono7=%s, qkv_q=%s, wo_ab=%s)",
                dev_idx,
                sorted(bucket_map.keys()),
                sorted(qkvq_map.keys()),
                sorted(woab_map.keys()),
            )
            return True
        except Exception as exc:
            logger.warning(
                "Disabling dsv41_attn_mono on cuda:%d due to init error: %s",
                dev_idx,
                exc,
                exc_info=True,
            )
            _disabled_devices.add(dev_idx)
            return False


def finish_capture(device_idx: int | None = None, rank: int | None = None) -> dict:
    del rank
    with _lock:
        if device_idx is None:
            _sealed_devices.update(_states.keys())
        else:
            _sealed_devices.add(int(device_idx))
    return stats()


def reset_attn_mono_step(device: torch.device | int | None = None) -> None:
    """Reset per-step persistent JOIN counters across all tiers at forward start."""
    dev_idx = (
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
    if not enabled(dev_idx):
        return
    st = _states.get(dev_idx)
    if st is None:
        return
    st.thunk_cursor = 0
    if torch.cuda.is_current_stream_capturing():
        st.graph_arena.zero_()
        for entry in st.all_entries:
            entry.graph_seq = 0
        st.capture_reset_ok = True
    else:
        st.capture_reset_ok = False
        st.eager_arena.zero_()
        for entry in st.all_entries:
            entry.eager_seq = 0


def end_attn_mono_step(device: torch.device | int | None = None) -> None:
    dev_idx = (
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
    st = _states.get(dev_idx)
    if st is not None:
        st.capture_reset_ok = False


def _peek_sync_seq(
    st: _DeviceState, entry: _BucketEntry, capturing: bool
) -> tuple[int, int]:
    if capturing:
        if not st.capture_reset_ok:
            raise RuntimeError(
                "dsv41_attn_mono invoked under CUDA graph capture without reset_attn_mono_step()"
            )
        return entry.graph_sync_ptr, entry.graph_seq
    idx = entry.eager_seq
    if idx >= 1_000_000:
        entry.eager_sync_i32.zero_()
        entry.eager_seq = 0
        idx = 0
    return entry.eager_sync_ptr, idx


def _commit_sync_seq(entry: _BucketEntry, capturing: bool, idx: int) -> None:
    if capturing:
        entry.graph_seq = idx + 1
    else:
        entry.eager_seq = idx + 1


def _ensure_state(dev_idx: int, rows: int) -> _DeviceState | None:
    st = _states.get(dev_idx)
    if st is not None:
        return st
    if dev_idx in _sealed_devices or torch.cuda.is_current_stream_capturing():
        note_fallback("unprepared_device", rows)
        return None
    if not prepare_attn_mono(dev_idx):
        note_fallback("prepare_failed", rows)
        return None
    return _states.get(dev_idx)


def _valid_leading_shape(shape: tuple[int, ...], rows: int) -> bool:
    # Never coerce tensor dimensions to Python scalars (would synchronize).
    if not isinstance(shape, (tuple, list)):
        return False
    count = 1
    for dim in shape:
        if type(dim) is not int or dim <= 0:
            return False
        count *= dim
    return count == rows


def _dense_on(dev, *tensors):
    # All operand strides are implicit in the code objects.
    return all(
        isinstance(t, torch.Tensor) and t.device == dev and t.is_contiguous()
        for t in tensors
    )


def _valid_ring_layout(ring_start, ring_slots, slot_rows, ring_stride, run_rows):
    # The start is packed as i32; the remaining strides are compile-time constants.
    return (
        type(ring_start) is int
        and 0 <= ring_start <= 0x7FFFFFFF
        and ring_start != 1
        and type(ring_slots) is int
        and ring_slots == RING_CONST
        and type(slot_rows) is int
        and slot_rows == RING_CONST
        and type(ring_stride) is int
        and ring_stride == RING_CONST
        and type(run_rows) is int
        and run_rows == RING_CONST
    )


def _valid_qkv_inputs(
    rows,
    x_fp8,
    x_scale,
    wqkv_w,
    wqkv_ws,
    q_norm_w,
    k_norm_w,
    wqb_w,
    wqb_ws,
    cos_cache,
    sin_cache,
    positions,
    ring_data,
    ring_scale,
    batch_ids,
    cu_seqlens_q,
    slots,
    ring_start,
):
    # Decode buckets have six queries per batch slot, including graph padding.
    # Slot IDs, positions and cumulative lengths are caller-validated device data.
    batches = rows // 6
    return (
        _dense_on(
            x_fp8.device,
            x_fp8,
            x_scale,
            wqkv_w,
            wqkv_ws,
            q_norm_w,
            k_norm_w,
            wqb_w,
            wqb_ws,
            cos_cache,
            sin_cache,
            positions,
            ring_data,
            ring_scale,
            batch_ids,
            cu_seqlens_q,
            slots,
        )
        and x_fp8.dtype == torch.float8_e4m3fn
        and x_scale.shape == (rows, HIDDEN // 32)
        and x_scale.element_size() == 1
        and wqkv_w.numel() == QKV_OUT * HIDDEN
        and wqkv_w.element_size() == 1
        and wqkv_ws.numel() == (QKV_OUT // 32) * (HIDDEN // 32)
        and wqkv_ws.element_size() == 1
        and q_norm_w.shape == (Q_LORA_RANK,)
        and q_norm_w.dtype == torch.bfloat16
        and k_norm_w.shape == (KV_LORA_RANK,)
        and k_norm_w.dtype == torch.bfloat16
        and wqb_w.numel() == HEADS * HEAD_DIM * Q_LORA_RANK
        and wqb_w.element_size() == 1
        and wqb_ws.numel() == (HEADS * HEAD_DIM // 32) * (Q_LORA_RANK // 32)
        and wqb_ws.element_size() == 1
        and cos_cache.ndim == 2
        and cos_cache.shape[0] > 0
        and cos_cache.shape[1] == 32
        and cos_cache.dtype == torch.bfloat16
        and sin_cache.shape == cos_cache.shape
        and sin_cache.dtype == torch.bfloat16
        and positions.numel() >= rows
        and positions.dtype == torch.int64
        and batch_ids.numel() >= rows
        and batch_ids.dtype == torch.int32
        and cu_seqlens_q.numel() >= batches + 1
        and cu_seqlens_q.dtype == torch.int32
        and slots.numel() >= batches
        and slots.dtype == torch.int32
        and ring_data.ndim == 2
        and ring_data.shape[1] == KV_LORA_RANK
        and ring_data.shape[0] >= ring_start + batches * RING_CONST
        and ring_data.element_size() == 1
        and ring_scale.shape == (ring_data.shape[0], KV_LORA_RANK // 32)
        and ring_scale.element_size() == 1
    )


def _valid_wo_weights(dev, woa_w, woa_ws, wob_w, wob_ws):
    # Packed weights may be flattened or grouped; ASM sees a contiguous byte span.
    return (
        _dense_on(dev, woa_w, woa_ws, wob_w, wob_ws)
        and woa_w.numel() == GROUPS * O_RANK * (8 * HEAD_DIM)
        and woa_w.element_size() == 1
        and woa_ws.numel() == GROUPS * (O_RANK // 32) * (8 * HEAD_DIM // 32)
        and woa_ws.element_size() == 1
        and wob_w.numel() == HIDDEN * (GROUPS * O_RANK)
        and wob_w.element_size() == 1
        and wob_ws.numel() == (HIDDEN // 32) * (GROUPS * O_RANK // 32)
        and wob_ws.element_size() == 1
    )


def _valid_csr(rows, indptr, indices):
    # Empty visibility lists are legal; do not read indptr values on the host.
    return (
        indptr.ndim == 1
        and indptr.numel() >= rows + 1
        and indptr.dtype == torch.int32
        and indices.ndim == 1
        and indices.numel() <= 0x7FFFFFFF
        and indices.dtype == torch.int32
    )


def try_qkv_q_iod_mono(
    *,
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    wqkv_w: torch.Tensor,
    wqkv_ws: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    eps_q: float,
    eps_k: float,
    amax_floor: float,
    wqb_w: torch.Tensor,
    wqb_ws: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    positions: torch.Tensor,
    ring_data: torch.Tensor,
    ring_scale: torch.Tensor,
    batch_ids: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    slots: torch.Tensor,
    ring_start: int,
    ring_slots: int,
    slot_rows: int,
    ring_stride: int,
    run_rows: int,
    leading_shape: tuple[int, ...],
) -> torch.Tensor | None:
    """Execute 3-op `qkv_q_iod_r<rows>` (`wqkv_a -> dual_rmsnorm_fused_kv_ring -> wq_b_iod4_s102`)."""
    if not isinstance(x_fp8, torch.Tensor) or not x_fp8.is_cuda:
        return None
    dev = x_fp8.device
    dev_idx = dev.index
    if dev_idx is None or not sandwich_iod_enabled(dev_idx):
        return None
    if x_fp8.ndim != 2 or x_fp8.shape[1] != HIDDEN:
        note_fallback("qkvq_x_shape", x_fp8.shape[0] if x_fp8.ndim >= 1 else 0)
        return None
    rows = int(x_fp8.shape[0])
    if rows not in QKV_Q_BUCKET_SET:
        return None

    from .flydsl import dep4

    if not dep4.active():
        note_fallback("qkvq_dep4_inactive", rows)
        return None

    if (
        not _valid_ring_layout(ring_start, ring_slots, slot_rows, ring_stride, run_rows)
        or abs(float(amax_floor) - 1e-10) > 1e-15
    ):
        note_fallback("qkvq_constexpr_mismatch", rows)
        return None

    if not _valid_leading_shape(leading_shape, rows) or not _valid_qkv_inputs(
        rows,
        x_fp8,
        x_scale,
        wqkv_w,
        wqkv_ws,
        q_norm_w,
        k_norm_w,
        wqb_w,
        wqb_ws,
        cos_cache,
        sin_cache,
        positions,
        ring_data,
        ring_scale,
        batch_ids,
        cu_seqlens_q,
        slots,
        ring_start,
    ):
        note_fallback("qkvq_tensor_contract", rows)
        return None

    st = _ensure_state(dev_idx, rows)
    if st is None:
        return None
    entry = st.qkv_q_buckets.get(rows)
    if entry is None:
        note_fallback("qkvq_missing_bucket", rows)
        return None

    capturing = torch.cuda.is_current_stream_capturing()
    if capturing and not st.capture_reset_ok:
        note_fallback("qkvq_capture_without_reset", rows)
        return None

    assert entry.iod_keys is not None and entry.iod_keys["wq_b"] is not None
    v_wqb = _resolve_iod_view(
        wqb_w.view(1, HEADS * HEAD_DIM, Q_LORA_RANK),
        *entry.iod_keys["wq_b"],
        capturing=capturing,
    )
    if v_wqb is None:
        note_fallback("qkvq_iod_view_wq_b", rows)
        return None

    sc = st.graph_scratch if capturing else st.eager_scratch
    qkv_ptr = int(sc.qkv.data_ptr())
    yq_ptr = int(sc.yq.data_ptr())
    sq_ptr = int(sc.sq.data_ptr())
    yk_ptr = int(sc.yk.data_ptr())

    q_out = torch.empty(
        (*leading_shape, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=x_fp8.device
    )
    q_out_ptr = int(q_out.data_ptr())

    sync_ptr, idx = _peek_sync_seq(st, entry, capturing)
    kb = bytearray(entry.template)
    seg = entry.seg_offsets

    _GEMM_PACK.pack_into(
        kb,
        seg["wqkv_a"],
        qkv_ptr,
        int(x_fp8.data_ptr()),
        int(wqkv_w.data_ptr()),
        int(x_scale.data_ptr()),
        int(wqkv_ws.data_ptr()),
        qkv_ptr,
    )
    _DUALKV_PACK.pack_into(
        kb,
        seg["dual_rmsnorm"],
        qkv_ptr,
        qkv_ptr + Q_LORA_RANK * 2,
        int(q_norm_w.data_ptr()),
        int(k_norm_w.data_ptr()),
        yq_ptr,
        sq_ptr,
        yk_ptr,
        int(cos_cache.data_ptr()),
        int(sin_cache.data_ptr()),
        int(positions.data_ptr()),
        int(ring_data.data_ptr()),
        int(ring_scale.data_ptr()),
        int(batch_ids.data_ptr()),
        int(cu_seqlens_q.data_ptr()),
        int(slots.data_ptr()),
        int(ring_start),
        rows,
        Q_LORA_RANK,
        KV_LORA_RANK,
        QKV_OUT,
        QKV_OUT,
        Q_LORA_RANK,
        Q_LORA_RANK // 32,
        KV_LORA_RANK,
        float(eps_q),
        float(eps_k),
        TGS,
        0,
        0,
    )
    _GEMM_IOD4_PACK.pack_into(
        kb,
        seg["wq_b"],
        q_out_ptr,
        yq_ptr,
        int(v_wqb.weight.data_ptr()),
        sq_ptr,
        int(wqb_ws.data_ptr()),
        q_out_ptr,
        int(v_wqb.mask),
    )

    n_cnt = entry.n_cnt_aid
    c = 0
    for off, is_cnt in entry.join_plan:
        if is_cnt:
            _JOIN_PACK.pack_into(kb, off, sync_ptr, TGS * (n_cnt * idx + c + 1), 0)
            c += 1
        else:
            _JOIN_PACK.pack_into(kb, off, sync_ptr, idx + 1, 0)

    c_buf = (ctypes.c_ubyte * entry.kernarg_bytes).from_buffer_copy(kb)
    thunks = entry.thunks
    fn = thunks[st.thunk_cursor % len(thunks)]
    with torch.cuda.device(dev_idx):
        launch_co(
            fn,
            (TGS, 1, 1),
            (THREADS, 1, 1),
            c_buf,
            stream=current_raw_stream(dev_idx),
            shared_mem=0,
        )
    _commit_sync_seq(entry, capturing, idx)
    st.thunk_cursor += 1
    note_hit_qkv_q(rows)
    return q_out


def try_wo_ab_iod_mono(
    *,
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    woa_w: torch.Tensor,
    woa_ws: torch.Tensor,
    wob_w: torch.Tensor,
    wob_ws: torch.Tensor,
    leading_shape: tuple[int, ...],
) -> torch.Tensor | None:
    """Execute 2-op `wo_ab_iod_r<rows>` (`wo_a_iod4 -> [s102 + wob1_hoist] -> wo_b_iod4_s102`)."""
    if not isinstance(x_fp8, torch.Tensor) or not x_fp8.is_cuda:
        return None
    dev = x_fp8.device
    dev_idx = dev.index
    if dev_idx is None or not wo_ab_iod_enabled(dev_idx):
        return None
    if x_fp8.ndim != 3 or x_fp8.shape[1:] != (GROUPS, 8 * HEAD_DIM):
        note_fallback("woab_x_shape", x_fp8.shape[0] if x_fp8.ndim >= 1 else 0)
        return None
    rows = int(x_fp8.shape[0])
    if rows not in WO_AB_BUCKET_SET:
        return None

    from .flydsl import dep4

    if not dep4.active():
        note_fallback("woab_dep4_inactive", rows)
        return None

    if (
        not _valid_leading_shape(leading_shape, rows)
        or not _dense_on(dev, x_fp8, x_scale)
        or x_fp8.dtype != torch.float8_e4m3fn
        or x_scale.shape != (rows, GROUPS, (8 * HEAD_DIM) // 32)
        or x_scale.element_size() != 1
        or not _valid_wo_weights(dev, woa_w, woa_ws, wob_w, wob_ws)
    ):
        note_fallback("woab_tensor_contract", rows)
        return None

    st = _ensure_state(dev_idx, rows)
    if st is None:
        return None
    entry = st.wo_ab_buckets.get(rows)
    if entry is None:
        note_fallback("woab_missing_bucket", rows)
        return None

    capturing = torch.cuda.is_current_stream_capturing()
    if capturing and not st.capture_reset_ok:
        note_fallback("woab_capture_without_reset", rows)
        return None

    assert entry.iod_keys is not None
    assert entry.iod_keys["wo_a"] is not None and entry.iod_keys["wo_b"] is not None
    v_woa = _resolve_iod_view(
        woa_w.view(GROUPS, O_RANK, 8 * HEAD_DIM),
        *entry.iod_keys["wo_a"],
        capturing=capturing,
    )
    if v_woa is None:
        note_fallback("woab_iod_view_wo_a", rows)
        return None
    v_wob = _resolve_iod_view(
        wob_w.view(1, HIDDEN, GROUPS * O_RANK),
        *entry.iod_keys["wo_b"],
        capturing=capturing,
    )
    if v_wob is None:
        note_fallback("woab_iod_view_wo_b", rows)
        return None

    sc = st.graph_scratch if capturing else st.eager_scratch
    woa_f_ptr = int(sc.woa_fp8.data_ptr())
    woa_s_ptr = int(sc.woa_scl.data_ptr())

    out = torch.empty(
        (*leading_shape, HIDDEN), dtype=torch.bfloat16, device=x_fp8.device
    )
    out_ptr = int(out.data_ptr())

    sync_ptr, idx = _peek_sync_seq(st, entry, capturing)
    kb = bytearray(entry.template)
    seg = entry.seg_offsets

    _GEMM_IOD4_PACK.pack_into(
        kb,
        seg["wo_a"],
        woa_f_ptr,
        int(x_fp8.data_ptr()),
        int(v_woa.weight.data_ptr()),
        int(x_scale.data_ptr()),
        int(woa_ws.data_ptr()),
        woa_s_ptr,
        int(v_woa.mask),
    )
    _GEMM_IOD4_PACK.pack_into(
        kb,
        seg["wo_b"],
        out_ptr,
        woa_f_ptr,
        int(v_wob.weight.data_ptr()),
        woa_s_ptr,
        int(wob_ws.data_ptr()),
        out_ptr,
        int(v_wob.mask),
    )

    n_cnt = entry.n_cnt_aid
    c = 0
    for off, is_cnt in entry.join_plan:
        if is_cnt:
            _JOIN_PACK.pack_into(kb, off, sync_ptr, TGS * (n_cnt * idx + c + 1), 0)
            c += 1
        else:
            _JOIN_PACK.pack_into(kb, off, sync_ptr, idx + 1, 0)

    c_buf = (ctypes.c_ubyte * entry.kernarg_bytes).from_buffer_copy(kb)
    thunks = entry.thunks
    fn = thunks[st.thunk_cursor % len(thunks)]
    with torch.cuda.device(dev_idx):
        launch_co(
            fn,
            (TGS, 1, 1),
            (THREADS, 1, 1),
            c_buf,
            stream=current_raw_stream(dev_idx),
            shared_mem=0,
        )
    _commit_sync_seq(entry, capturing, idx)
    st.thunk_cursor += 1
    note_hit_wo_ab(rows)
    return out


def try_attn_mono(
    *,
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    wqkv_w: torch.Tensor,
    wqkv_ws: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    eps_q: float,
    eps_k: float,
    amax_floor: float,
    wqb_w: torch.Tensor,
    wqb_ws: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    positions: torch.Tensor,
    ring_data: torch.Tensor,
    ring_scale: torch.Tensor,
    batch_ids: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    slots: torch.Tensor,
    ring_start: int,
    ring_slots: int,
    slot_rows: int,
    ring_stride: int,
    run_rows: int,
    csa_data: torch.Tensor,
    csa_scale: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_extend: torch.Tensor,
    kv_indices_extend: torch.Tensor,
    attn_sink: torch.Tensor,
    softmax_scale: float,
    woa_w: torch.Tensor,
    woa_ws: torch.Tensor,
    wob_w: torch.Tensor,
    wob_ws: torch.Tensor,
    leading_shape: tuple[int, ...],
) -> torch.Tensor | None:
    """Execute 7-op `attn_mono` if all invariants hold; else `None`."""
    if not isinstance(x_fp8, torch.Tensor) or not x_fp8.is_cuda:
        return None
    dev = x_fp8.device
    dev_idx = dev.index
    if dev_idx is None or not enabled(dev_idx):
        return None
    if x_fp8.ndim != 2 or x_fp8.shape[1] != HIDDEN:
        note_fallback("x_shape", x_fp8.shape[0] if x_fp8.ndim >= 1 else 0)
        return None
    rows = int(x_fp8.shape[0])
    if rows not in BUCKET_SET:
        note_fallback("rows_not_in_bucket", rows)
        return None

    if not _valid_ring_layout(ring_start, ring_slots, slot_rows, ring_stride, run_rows):
        note_fallback("ring_constexpr_mismatch", rows)
        return None

    if abs(float(amax_floor) - 1e-10) > 1e-15:
        note_fallback("amax_floor_mismatch", rows)
        return None

    if (
        not _valid_leading_shape(leading_shape, rows)
        or not _valid_qkv_inputs(
            rows,
            x_fp8,
            x_scale,
            wqkv_w,
            wqkv_ws,
            q_norm_w,
            k_norm_w,
            wqb_w,
            wqb_ws,
            cos_cache,
            sin_cache,
            positions,
            ring_data,
            ring_scale,
            batch_ids,
            cu_seqlens_q,
            slots,
            ring_start,
        )
        or not _valid_wo_weights(dev, woa_w, woa_ws, wob_w, wob_ws)
        or not _dense_on(
            dev,
            csa_data,
            csa_scale,
            kv_indptr_prefix,
            kv_indices_prefix,
            kv_indptr_extend,
            kv_indices_extend,
            attn_sink,
        )
        or csa_data.ndim != 2
        or csa_data.shape[1] != HEAD_DIM // 2
        or csa_data.element_size() != 1
        or csa_scale.shape != (csa_data.shape[0], HEAD_DIM // 16)
        or csa_scale.element_size() != 1
        or not _valid_csr(rows, kv_indptr_prefix, kv_indices_prefix)
        or not _valid_csr(rows, kv_indptr_extend, kv_indices_extend)
        or (csa_data.shape[0] == 0 and kv_indices_prefix.numel() != 0)
        or attn_sink.shape != (HEADS,)
        or attn_sink.dtype != torch.float32
    ):
        note_fallback("tensor_contract_mismatch", rows)
        return None

    st = _ensure_state(dev_idx, rows)
    if st is None:
        return None

    entry = st.buckets.get(rows)
    if entry is None:
        note_fallback("missing_bucket", rows)
        return None

    capturing = torch.cuda.is_current_stream_capturing()
    if capturing and not st.capture_reset_ok:
        note_fallback("capture_without_reset", rows)
        return None

    sc = st.graph_scratch if capturing else st.eager_scratch

    csa_ptr = int(csa_data.data_ptr())
    if entry.mla_multi_flag:
        if (csa_ptr >> 57) != 0:
            note_fallback("ukv_addr_57bit", rows)
            return None
        csa_ptr |= MLA_MULTI_FLAG

    v_wqkv = v_wqb = v_woa = v_wob = None
    if entry.kind == "iod":
        ik = entry.iod_keys
        assert ik is not None
        if ik["wqkv_a"] is not None:
            v_wqkv = _resolve_iod_view(
                wqkv_w.view(1, QKV_OUT, HIDDEN), *ik["wqkv_a"], capturing=capturing
            )
            if v_wqkv is None:
                note_fallback("iod_view_wqkv_a", rows)
                return None
        if ik["wq_b"] is not None:
            v_wqb = _resolve_iod_view(
                wqb_w.view(1, HEADS * HEAD_DIM, Q_LORA_RANK),
                *ik["wq_b"],
                capturing=capturing,
            )
            if v_wqb is None:
                note_fallback("iod_view_wq_b", rows)
                return None
        if ik["wo_a"] is not None:
            v_woa = _resolve_iod_view(
                woa_w.view(GROUPS, O_RANK, 8 * HEAD_DIM),
                *ik["wo_a"],
                capturing=capturing,
            )
            if v_woa is None:
                note_fallback("iod_view_wo_a", rows)
                return None
        if ik["wo_b"] is not None:
            v_wob = _resolve_iod_view(
                wob_w.view(1, HIDDEN, GROUPS * O_RANK), *ik["wo_b"], capturing=capturing
            )
            if v_wob is None:
                note_fallback("iod_view_wo_b", rows)
                return None

    qkv_ptr = int(sc.qkv.data_ptr())
    yq_ptr = int(sc.yq.data_ptr())
    sq_ptr = int(sc.sq.data_ptr())
    yk_ptr = int(sc.yk.data_ptr())
    qb_ptr = int(sc.q_bf16.data_ptr())
    qf_ptr = int(sc.q_fp8.data_ptr())
    qs_ptr = int(sc.q_scl.data_ptr())
    of_ptr = int(sc.o_fp8.data_ptr())
    os_ptr = int(sc.o_scl.data_ptr())
    woa_f_ptr = int(sc.woa_fp8.data_ptr())
    woa_s_ptr = int(sc.woa_scl.data_ptr())

    out = torch.empty(
        (*leading_shape, HIDDEN), dtype=torch.bfloat16, device=x_fp8.device
    )
    out_ptr = int(out.data_ptr())

    sync_ptr, idx = _peek_sync_seq(st, entry, capturing)
    kb = bytearray(entry.template)
    seg = entry.seg_offsets

    if v_wqkv is not None:
        _GEMM_IOD4_PACK.pack_into(
            kb,
            seg["wqkv_a"],
            qkv_ptr,
            int(x_fp8.data_ptr()),
            int(v_wqkv.weight.data_ptr()),
            int(x_scale.data_ptr()),
            int(wqkv_ws.data_ptr()),
            qkv_ptr,
            int(v_wqkv.mask),
        )
    else:
        _GEMM_PACK.pack_into(
            kb,
            seg["wqkv_a"],
            qkv_ptr,
            int(x_fp8.data_ptr()),
            int(wqkv_w.data_ptr()),
            int(x_scale.data_ptr()),
            int(wqkv_ws.data_ptr()),
            qkv_ptr,
        )

    _DUAL_PACK.pack_into(
        kb,
        seg["dual_rmsnorm"],
        qkv_ptr,
        qkv_ptr + Q_LORA_RANK * 2,
        int(q_norm_w.data_ptr()),
        int(k_norm_w.data_ptr()),
        yq_ptr,
        sq_ptr,
        yk_ptr,
        rows,
        Q_LORA_RANK,
        KV_LORA_RANK,
        QKV_OUT,
        QKV_OUT,
        Q_LORA_RANK,
        Q_LORA_RANK // 32,
        KV_LORA_RANK,
        float(eps_q),
        float(eps_k),
        TGS,
        0,
        0,
    )

    if v_wqb is not None:
        _GEMM_IOD4_PACK.pack_into(
            kb,
            seg["wq_b"],
            qb_ptr,
            yq_ptr,
            int(v_wqb.weight.data_ptr()),
            sq_ptr,
            int(wqb_ws.data_ptr()),
            qb_ptr,
            int(v_wqb.mask),
        )
    else:
        _GEMM_PACK.pack_into(
            kb,
            seg["wq_b"],
            qb_ptr,
            yq_ptr,
            int(wqb_w.data_ptr()),
            sq_ptr,
            int(wqb_ws.data_ptr()),
            qb_ptr,
        )

    if entry.rope_group_params is not None:
        num_tasks, rows_per_tg, _ = entry.rope_group_params
    else:
        num_tasks = rows * (HEADS + 1)
        rows_per_tg = -(-num_tasks // TGS)
    _ROPE_PACK.pack_into(
        kb,
        seg["rope"],
        qb_ptr,
        yk_ptr,
        int(cos_cache.data_ptr()),
        int(sin_cache.data_ptr()),
        int(positions.data_ptr()),
        0,
        0,
        qf_ptr,
        qs_ptr,
        int(ring_data.data_ptr()),
        int(ring_scale.data_ptr()),
        int(batch_ids.data_ptr()),
        int(cu_seqlens_q.data_ptr()),
        int(slots.data_ptr()),
        int(ring_start),
        KV_LORA_RANK,
        rows,
        num_tasks,
        rows_per_tg,
        0,
        0,
    )

    _MLA_FIR2_PACK.pack_into(
        kb,
        seg["h64_mla"],
        qf_ptr,
        qs_ptr,
        csa_ptr,
        int(csa_scale.data_ptr()),
        int(ring_data.data_ptr()),
        int(ring_scale.data_ptr()),
        int(attn_sink.data_ptr()),
        of_ptr,
        int(kv_indptr_prefix.data_ptr()),
        int(kv_indices_prefix.data_ptr()),
        int(kv_indptr_extend.data_ptr()),
        int(kv_indices_extend.data_ptr()),
        float(softmax_scale),
        1,
        rows,
        TGS,
        0,
        0,
        os_ptr,
        int(positions.data_ptr()),
        int(cos_cache.data_ptr()),
        int(sin_cache.data_ptr()),
    )

    if v_woa is not None:
        _GEMM_IOD4_PACK.pack_into(
            kb,
            seg["wo_a"],
            woa_f_ptr,
            of_ptr,
            int(v_woa.weight.data_ptr()),
            os_ptr,
            int(woa_ws.data_ptr()),
            woa_s_ptr,
            int(v_woa.mask),
        )
    else:
        _GEMM_PACK.pack_into(
            kb,
            seg["wo_a"],
            woa_f_ptr,
            of_ptr,
            int(woa_w.data_ptr()),
            os_ptr,
            int(woa_ws.data_ptr()),
            woa_s_ptr,
        )

    if v_wob is not None:
        _GEMM_IOD4_PACK.pack_into(
            kb,
            seg["wo_b"],
            out_ptr,
            woa_f_ptr,
            int(v_wob.weight.data_ptr()),
            woa_s_ptr,
            int(wob_ws.data_ptr()),
            out_ptr,
            int(v_wob.mask),
        )
    else:
        _GEMM_PACK.pack_into(
            kb,
            seg["wo_b"],
            out_ptr,
            woa_f_ptr,
            int(wob_w.data_ptr()),
            woa_s_ptr,
            int(wob_ws.data_ptr()),
            out_ptr,
        )

    n_cnt = entry.n_cnt_aid
    c = 0
    for off, is_cnt in entry.join_plan:
        if is_cnt:
            _JOIN_PACK.pack_into(kb, off, sync_ptr, TGS * (n_cnt * idx + c + 1), 0)
            c += 1
        else:
            _JOIN_PACK.pack_into(kb, off, sync_ptr, idx + 1, 0)

    c_buf = (ctypes.c_ubyte * entry.kernarg_bytes).from_buffer_copy(kb)
    thunks = entry.thunks
    fn = thunks[st.thunk_cursor % len(thunks)]
    with torch.cuda.device(dev_idx):
        launch_co(
            fn,
            (TGS, 1, 1),
            (THREADS, 1, 1),
            c_buf,
            stream=current_raw_stream(dev_idx),
            shared_mem=0,
        )
    _commit_sync_seq(entry, capturing, idx)
    st.thunk_cursor += 1
    note_hit(rows)
    return out
