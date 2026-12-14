# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Standalone host API & self-contained IPC halo context for fused SP short convolution."""

from __future__ import annotations

import atexit
import contextlib
import ctypes

import torch
import torch.distributed as dist

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.ipc_heap import IpcHeap
from aiter.ops.flydsl.kernels import sp_short_conv as _k
from aiter.ops.flydsl.kernels import tensor_shim as _ts

SUPPORTED_GFX = ("gfx950",)
_MAX_I32_BYTES = 0x7FFFF000

_LAUNCHER_CACHE: dict[tuple, object] = {}
_CTX_CACHE: dict[tuple, SpHaloContext] = {}


def _align_4k(nbytes: int) -> int:
    return ((nbytes + 4095) // 4096) * 4096


def _device_index(device: torch.device | int | None) -> int:
    if device is None:
        return torch.cuda.current_device()
    if isinstance(device, int):
        return device
    return device.index if device.index is not None else torch.cuda.current_device()


class SpHaloContext:
    """Self-contained uncached HIP IPC halo arena for sequence-parallel short convolution.

    Allocates ~116 KiB per rank (4 KiB flag header + 4 ring slots of ``3 * D * 2`` B)
    for ``world in (2, 4, 8)`` and zero IPC memory for ``world == 1``. CUDA-graph safe
    after construction; ``reset()`` is only needed if re-synchronizing after an error.
    """

    def __init__(
        self,
        group: dist.ProcessGroup | None,
        *,
        model_dim: int,
        halo_rows: int = _k.HALO_ROWS,
        device: torch.device | int | None = None,
    ) -> None:
        if model_dim <= 0 or model_dim % 8 != 0:
            raise ValueError(f"model_dim={model_dim} must be a positive multiple of 8")
        if halo_rows != _k.HALO_ROWS:
            raise ValueError(
                f"Unsupported halo_rows={halo_rows}; expected {_k.HALO_ROWS}"
            )
        self.model_dim = int(model_dim)
        self.halo_rows = int(halo_rows)
        self.device = torch.device("cuda", _device_index(device))

        if group is not None:
            self.group = group
            self.world = dist.get_world_size(group)
            self.rank = dist.get_rank(group)
        elif dist.is_initialized():
            self.group = dist.group.WORLD
            self.world = dist.get_world_size(self.group)
            self.rank = dist.get_rank(self.group)
        else:
            self.group = None
            self.world = 1
            self.rank = 0

        if self.world not in (1, 2, 4, 8):
            raise ValueError(f"world={self.world} must be in (1, 2, 4, 8)")

        self._closed = False
        self._peer_ipc_handles: list[int] = []
        self.ipc_me_va = 0
        self.halo_slot0_off = _k.HALO_SLOT0_OFF if self.world > 1 else 0
        self.halo_slot_bytes = (
            _align_4k(self.halo_rows * self.model_dim * 2) if self.world > 1 else 0
        )
        self.ipc_total_bytes = (
            self.halo_slot0_off + _k.HALO_SLOTS * self.halo_slot_bytes
            if self.world > 1
            else 0
        )

        self.epoch_buf = torch.ones(1, dtype=torch.int32, device=self.device)
        self.halo_done_buf = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.post_done_buf = torch.zeros(2, dtype=torch.int32, device=self.device)
        self.err_buf = torch.zeros(1, dtype=torch.int32, device=self.device)

        if self.world > 1:
            cur_hip = int(self.device.index)
            peer_hip_devices: list[int] = [0] * self.world
            dist.all_gather_object(peer_hip_devices, cur_hip, group=self.group)

            hip = IpcHeap._load_hip()
            hip.hipGetLastError.restype = ctypes.c_int
            for p_dev in peer_hip_devices:
                if p_dev != cur_hip and torch.cuda.can_device_access_peer(
                    cur_hip, p_dev
                ):
                    err = hip.hipDeviceEnablePeerAccess(int(p_dev), 0)
                    if err != 0:
                        hip.hipGetLastError()

            self.ipc_me_va = IpcHeap.alloc(self.ipc_total_bytes, fill=0)
            my_handle = IpcHeap.get_mem_handle_bytes(self.ipc_me_va)
            all_handles: list[bytes] = [b""] * self.world
            dist.all_gather_object(all_handles, my_handle, group=self.group)

            peer_addrs: list[int] = []
            for r in range(self.world):
                if r == self.rank:
                    peer_addrs.append(self.ipc_me_va)
                else:
                    p_va = IpcHeap.open_mem_handle(all_handles[r])
                    self._peer_ipc_handles.append(p_va)
                    peer_addrs.append(p_va)
            self.peer_ipc_tab = torch.tensor(
                peer_addrs, dtype=torch.int64, device=self.device
            )
        else:
            self.peer_ipc_tab = torch.zeros(1, dtype=torch.int64, device=self.device)

    def reset(self) -> None:
        """Reset epoch, completion counters, error bitmask, and IPC header flags."""
        self.epoch_buf.fill_(1)
        self.halo_done_buf.zero_()
        self.post_done_buf.zero_()
        self.err_buf.zero_()
        if self.world > 1 and self.ipc_me_va:
            hip = IpcHeap._load_hip()
            IpcHeap._hip_check(
                hip.hipMemset(
                    ctypes.c_void_p(self.ipc_me_va),
                    0,
                    ctypes.c_size_t(self.halo_slot0_off),
                ),
                what="hipMemset(sp_halo_header)",
            )

    def check_error(self) -> None:
        """Synchronize and raise RuntimeError if any IPC wait timed out."""
        torch.cuda.synchronize(self.device)
        err = int(self.err_buf[0].item())
        if err != 0:
            raise RuntimeError(f"sp_fused_sconv IPC error bitmask: {err:#x}")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.world > 1:
            hip = IpcHeap._load_hip()
            for p_va in reversed(self._peer_ipc_handles):
                with contextlib.suppress(Exception):
                    hip.hipIpcCloseMemHandle(ctypes.c_void_p(p_va))
            self._peer_ipc_handles.clear()
            if self.ipc_me_va:
                with contextlib.suppress(Exception):
                    hip.hipFree(ctypes.c_void_p(self.ipc_me_va))
                self.ipc_me_va = 0

    def __del__(self) -> None:
        if contextlib is not None:
            with contextlib.suppress(Exception):
                self.close()


def get_or_create_sp_halo_ctx(
    group: dist.ProcessGroup | None,
    *,
    model_dim: int,
    halo_rows: int = _k.HALO_ROWS,
    device: torch.device | int | None = None,
) -> SpHaloContext:
    """Return a cached ``SpHaloContext`` for ``(group, model_dim, halo_rows, device)``."""
    dev_idx = _device_index(device)
    key = (
        id(group) if group is not None else None,
        int(model_dim),
        int(halo_rows),
        dev_idx,
    )
    ctx = _CTX_CACHE.get(key)
    if ctx is not None and not ctx._closed:
        return ctx
    ctx = SpHaloContext(group, model_dim=model_dim, halo_rows=halo_rows, device=dev_idx)
    _CTX_CACHE[key] = ctx
    return ctx


def close_all_sp_halo_contexts() -> None:
    for ctx in list(_CTX_CACHE.values()):
        with contextlib.suppress(Exception):
            ctx.close()
    _CTX_CACHE.clear()


atexit.register(close_all_sp_halo_contexts)


def _check_cuda_tensor(t: torch.Tensor, name: str, device: torch.device) -> None:
    if not t.is_cuda or t.device != device:
        raise ValueError(f"{name} must be on device {device}, got {t.device}")


def sp_fused_sconv(
    x_win: torch.Tensor,
    weight_2d: torch.Tensor,
    sconv_cache: torch.Tensor,
    next_state: torch.Tensor,
    *,
    safe_idx: torch.Tensor,
    cache_mask: torch.Tensor,
    cu: torch.Tensor,
    si: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    owned: torch.Tensor,
    valid_rows: int,
    ctx: SpHaloContext | None = None,
    attention: torch.Tensor | None = None,
    partial: torch.Tensor | None = None,
    track_rows: torch.Tensor | None = None,
    track_mask: torch.Tensor | None = None,
    use_residual: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run standalone 1-launch fused SP halo + 4-tap short conv + residual + next-state staging.

    Parameters
    ----------
    x_win:
        Contiguous ``(n_win_rows, D)`` bfloat16 window. When ``ctx`` has ``world > 1``,
        ``n_win_rows == valid_rows + 3`` with this rank's owned block in ``[0 : valid_rows]``
        (rank 0) or ``[3 : valid_rows + 3]`` (rank > 0); incoming halo rows are populated in
        place before boundary rows are convolved. When ``ctx is None`` or ``ctx.world == 1``,
        no IPC runs and all ``n_win_rows`` are convolved locally.
    weight_2d:
        Static depthwise conv weight ``(D, 4)`` in bfloat16 or float32 (rounded to bfloat16).
    sconv_cache:
        Read-only ``(num_slots, 3, D)`` bfloat16 conv-state pool (``stride(2) == 1``).
        Never mutated during convolution, eliminating cross-tile RAW/WAR races.
    next_state:
        Contiguous ``(M, 3, D)`` bfloat16 staging buffer (``M = 2*B`` with ``track_rows``
        else ``B``). Owned EOS states are written to ``[0:B]`` and runtime-masked owned
        track snapshots to ``[B:2B]``.
    ctx:
        Optional ``SpHaloContext``. Pass ``None`` for single-rank / no-IPC execution.
    """
    gfx = get_gfx_runtime()
    if gfx not in SUPPORTED_GFX:
        raise RuntimeError(
            f"sp_fused_sconv supports {SUPPORTED_GFX}, got runtime arch {gfx!r}"
        )

    if x_win.ndim != 2 or not x_win.is_cuda:
        raise ValueError("x_win must be a 2-D CUDA/HIP tensor")
    device = x_win.device
    dev_idx = _device_index(device)
    n_win_rows, model_dim = int(x_win.shape[0]), int(x_win.shape[1])
    if model_dim <= 0 or model_dim % 8 != 0:
        raise ValueError(f"model_dim={model_dim} must be a positive multiple of 8")
    if x_win.dtype != torch.bfloat16 or not x_win.is_contiguous():
        raise ValueError("x_win must be contiguous bfloat16")
    if x_win.data_ptr() % 16 != 0:
        raise ValueError("x_win data pointer must be 16-byte aligned")

    world = 1 if ctx is None else int(ctx.world)
    rank = 0 if ctx is None else int(ctx.rank)
    valid_rows = int(valid_rows)
    if world > 1:
        if ctx is None:
            raise ValueError("ctx is required when world > 1")
        if ctx.model_dim != model_dim:
            raise ValueError(
                f"ctx.model_dim={ctx.model_dim} != x_win model_dim={model_dim}"
            )
        if ctx.device != device:
            raise ValueError(f"ctx.device={ctx.device} != x_win.device={device}")
        if valid_rows < _k.HALO_ROWS:
            raise ValueError(
                f"sp_fused_sconv requires valid_rows >= {_k.HALO_ROWS} for world={world}, "
                f"got {valid_rows}"
            )
        if n_win_rows != valid_rows + _k.HALO_ROWS:
            raise ValueError(
                f"x_win rows={n_win_rows} != valid_rows + {_k.HALO_ROWS} ({valid_rows + _k.HALO_ROWS})"
            )

    _check_cuda_tensor(weight_2d, "weight_2d", device)
    _check_cuda_tensor(sconv_cache, "sconv_cache", device)
    _check_cuda_tensor(next_state, "next_state", device)
    if sconv_cache.ndim != 3 or sconv_cache.dtype != torch.bfloat16:
        raise ValueError("sconv_cache must be 3-D bfloat16")
    if sconv_cache.stride(2) != 1 or sconv_cache.shape[1:] != (_k.HALO_ROWS, model_dim):
        raise ValueError(
            f"Unexpected sconv_cache shape/strides: {tuple(sconv_cache.shape)} / {sconv_cache.stride()}"
        )
    if (sconv_cache.stride(0) * 2) % 16 != 0 or (sconv_cache.stride(1) * 2) % 16 != 0:
        raise ValueError("sconv_cache row/slot strides must be 16-byte aligned")
    if weight_2d.shape != (model_dim, _k.CONV_WIDTH):
        raise ValueError(
            f"weight_2d must have shape {(model_dim, _k.CONV_WIDTH)}, got {tuple(weight_2d.shape)}"
        )
    if weight_2d.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"Unsupported weight_2d dtype {weight_2d.dtype}")
    if not weight_2d.is_contiguous():
        weight_2d = weight_2d.contiguous()

    batch = int(cache_indices.shape[0])
    has_track = track_rows is not None
    if has_track and track_mask is None:
        raise ValueError("track_mask is required when track_rows is provided")
    expected_m = 2 * batch if has_track else batch
    if (
        next_state.shape != (expected_m, _k.HALO_ROWS, model_dim)
        or next_state.dtype != torch.bfloat16
        or not next_state.is_contiguous()
    ):
        raise ValueError(
            f"next_state must be contiguous bf16 {(expected_m, _k.HALO_ROWS, model_dim)}, "
            f"got {tuple(next_state.shape)} {next_state.dtype}"
        )

    if attention is None:
        if partial is not None:
            raise ValueError("partial requires attention")
        epilogue = 0
        partial_fp32 = False
        out_dtype = torch.bfloat16
    else:
        _check_cuda_tensor(attention, "attention", device)
        if (
            attention.shape != (n_win_rows, model_dim)
            or attention.dtype != torch.bfloat16
        ):
            raise ValueError("attention must be (n_win_rows, D) bfloat16")
        if not attention.is_contiguous():
            attention = attention.contiguous()
        if partial is None:
            epilogue = 2
            partial_fp32 = False
            out_dtype = torch.bfloat16
        else:
            _check_cuda_tensor(partial, "partial", device)
            if partial.shape != (n_win_rows, model_dim) or partial.dtype not in (
                torch.bfloat16,
                torch.float32,
            ):
                raise ValueError("partial must be (n_win_rows, D) bfloat16 or float32")
            if not partial.is_contiguous():
                partial = partial.contiguous()
            epilogue = 1
            partial_fp32 = partial.dtype == torch.float32
            out_dtype = partial.dtype

    max_elem_bytes = 4 if partial_fp32 else 2
    if n_win_rows * model_dim * max_elem_bytes > _MAX_I32_BYTES:
        raise ValueError(
            f"Window byte size {n_win_rows * model_dim * max_elem_bytes} exceeds 32-bit MUBUF limit"
        )

    if out is None:
        out = torch.empty((n_win_rows, model_dim), dtype=out_dtype, device=device)
    else:
        _check_cuda_tensor(out, "out", device)
        if (
            out.shape != (n_win_rows, model_dim)
            or out.dtype != out_dtype
            or not out.is_contiguous()
        ):
            raise ValueError(
                f"out must be contiguous {(n_win_rows, model_dim)} {out_dtype}"
            )

    if n_win_rows == 0:
        return out

    for name, t in (
        ("safe_idx", safe_idx),
        ("cache_mask", cache_mask),
        ("cu", cu),
        ("si", si),
        ("query_start_loc", query_start_loc),
        ("cache_indices", cache_indices),
        ("has_initial_state", has_initial_state),
        ("owned", owned),
    ):
        _check_cuda_tensor(t, name, device)

    if not safe_idx.is_contiguous():
        safe_idx = safe_idx.contiguous()
    if not cache_mask.is_contiguous():
        cache_mask = cache_mask.contiguous()
    if not cu.is_contiguous():
        cu = cu.contiguous()
    if not si.is_contiguous():
        si = si.contiguous()
    if not query_start_loc.is_contiguous():
        query_start_loc = query_start_loc.contiguous()
    if not cache_indices.is_contiguous():
        cache_indices = cache_indices.contiguous()
    if not has_initial_state.is_contiguous():
        has_initial_state = has_initial_state.contiguous()
    if not owned.is_contiguous():
        owned = owned.contiguous()
    if has_track:
        _check_cuda_tensor(track_rows, "track_rows", device)
        _check_cuda_tensor(track_mask, "track_mask", device)
        if not track_rows.is_contiguous():
            track_rows = track_rows.contiguous()
        if not track_mask.is_contiguous():
            track_mask = track_mask.contiguous()

    ci_i64 = cache_indices.dtype == torch.int64
    if not ci_i64 and cache_indices.dtype != torch.int32:
        cache_indices = cache_indices.to(torch.int32).contiguous()

    weight_fp32 = weight_2d.dtype == torch.float32
    stream_aux_mode = _k.parse_stream_aux_env()
    block_threads = _k.parse_block_threads_env()
    grid_x = _k.select_grid_x(valid_rows, model_dim, block_threads)

    halo_slot0_off = int(ctx.halo_slot0_off) if ctx is not None else 0
    halo_slot_bytes = int(ctx.halo_slot_bytes) if ctx is not None else 0

    spec_key = (
        dev_idx,
        world,
        model_dim,
        halo_slot0_off,
        halo_slot_bytes,
        epilogue,
        partial_fp32,
        weight_fp32,
        has_track,
        ci_i64,
        bool(use_residual),
        stream_aux_mode,
        block_threads,
    )
    exe = _LAUNCHER_CACHE.get(spec_key)
    if exe is None:
        exe = _k.build_sp_short_conv_launcher(
            world=world,
            model_dim=model_dim,
            halo_slot0_off=halo_slot0_off,
            halo_slot_bytes=halo_slot_bytes,
            epilogue=epilogue,
            partial_fp32=partial_fp32,
            weight_fp32=weight_fp32,
            has_track=has_track,
            ci_i64=ci_i64,
            use_residual=bool(use_residual),
            stream_aux_mode=stream_aux_mode,
            block_threads=block_threads,
        )
        _LAUNCHER_CACHE[spec_key] = exe

    cur_stream = _ts.current_stream_arg(device)
    _ts._run_compiled(
        exe,
        int(x_win.data_ptr()),
        int(weight_2d.data_ptr()),
        int(sconv_cache.data_ptr()),
        int(next_state.data_ptr()),
        int(attention.data_ptr()) if attention is not None else 0,
        int(partial.data_ptr()) if partial is not None else 0,
        int(out.data_ptr()),
        int(safe_idx.data_ptr()),
        int(cache_mask.data_ptr()),
        int(cu.data_ptr()),
        int(si.data_ptr()),
        int(query_start_loc.data_ptr()),
        int(cache_indices.data_ptr()),
        int(has_initial_state.data_ptr()),
        int(track_rows.data_ptr()) if has_track else 0,
        int(track_mask.data_ptr()) if has_track else 0,
        int(owned.data_ptr()),
        int(ctx.ipc_me_va) if (ctx is not None and world > 1) else 0,
        int(ctx.peer_ipc_tab.data_ptr()) if (ctx is not None and world > 1) else 0,
        int(ctx.epoch_buf.data_ptr()) if (ctx is not None and world > 1) else 0,
        int(ctx.err_buf.data_ptr()) if (ctx is not None and world > 1) else 0,
        int(ctx.halo_done_buf.data_ptr()) if (ctx is not None and world > 1) else 0,
        int(ctx.post_done_buf.data_ptr()) if (ctx is not None and world > 1) else 0,
        valid_rows,
        n_win_rows,
        batch,
        rank,
        int(sconv_cache.stride(0) * 2),
        int(sconv_cache.stride(1) * 2),
        grid_x,
        cur_stream,
        specialization_key=spec_key,
    )
    return out


__all__ = [
    "SUPPORTED_GFX",
    "SpHaloContext",
    "close_all_sp_halo_contexts",
    "get_or_create_sp_halo_ctx",
    "sp_fused_sconv",
]
