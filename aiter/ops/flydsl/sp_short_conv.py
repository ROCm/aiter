# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Standalone host API & self-contained IPC halo context for fused SP short convolution."""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import functools
import threading

import flydsl.expr as fx
import torch
import torch.distributed as dist
from flydsl.utils import env as _fly_env

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.ipc_heap import IpcHeap
from aiter.ops.flydsl.kernels import sp_short_conv as _k
from aiter.ops.flydsl.kernels import tensor_shim as _ts

SUPPORTED_GFX = ("gfx950",)
_MAX_I32_BYTES = 0x7FFFF000
# Verified against $ROCM_PATH/include/hip/hip_runtime_api.h and hipGetErrorName(704).
_HIP_ERROR_PEER_ACCESS_ALREADY_ENABLED = 704

_CTX_CACHE: dict[tuple, SpHaloContext] = {}
_CTX_CACHE_LOCK = threading.Lock()


def _is_fake_or_meta(t: torch.Tensor) -> bool:
    if t.is_meta:
        return True
    t_type = type(t)
    return t_type.__name__ == "FakeTensor" or "fake_tensor" in t_type.__module__


def _device_index(
    device: torch.device | int | None, *, allow_cpu_fallback: bool = False
) -> int:
    if device is None:
        return 0 if allow_cpu_fallback else torch.cuda.current_device()
    if isinstance(device, int):
        return device
    if device.index is not None:
        return int(device.index)
    if device.type == "meta" or allow_cpu_fallback:
        return 0
    return torch.cuda.current_device()


@functools.cache
def _get_launcher(
    dev_idx: int,
    world: int,
    model_dim: int,
    epilogue: int,
    partial_fp32: bool,
    weight_fp32: bool,
    has_track: bool,
    ci_i64: bool,
    use_residual: bool,
    stream_aux_mode: str,
    block_threads: int,
):
    del dev_idx  # Keyed per device: compiled FlyDSL modules bind to the active device.
    return _k.build_sp_short_conv_launcher(
        world=world,
        model_dim=model_dim,
        epilogue=epilogue,
        partial_fp32=partial_fp32,
        weight_fp32=weight_fp32,
        has_track=has_track,
        ci_i64=ci_i64,
        use_residual=use_residual,
        stream_aux_mode=stream_aux_mode,
        block_threads=block_threads,
    )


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
        self._closed = False
        self._in_cache = False
        self._peer_ipc_handles: list[int] = []
        self.ipc_me_va = 0
        self.group = None
        self.world = 1
        self.rank = 0
        self.device: torch.device | None = None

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

        if self.world not in (1, 2, 4, 8):
            raise ValueError(f"world={self.world} must be in (1, 2, 4, 8)")

        self.halo_slot0_off, self.halo_slot_bytes = _k.compute_halo_layout(
            self.world, self.model_dim
        )
        self.ipc_total_bytes = (
            self.halo_slot0_off + _k.HALO_SLOTS * self.halo_slot_bytes
            if self.world > 1
            else 0
        )

        try:
            with torch.cuda.device(self.device):
                self.epoch_buf = torch.ones(1, dtype=torch.int32, device=self.device)
                self.halo_done_buf = torch.zeros(
                    1, dtype=torch.int32, device=self.device
                )
                self.post_done_buf = torch.zeros(
                    2, dtype=torch.int32, device=self.device
                )
                self.err_buf = torch.zeros(1, dtype=torch.int32, device=self.device)

                if self.world > 1:
                    cur_hip = int(self.device.index)
                    peer_hip_devices: list[int] = [0] * self.world
                    dist.all_gather_object(peer_hip_devices, cur_hip, group=self.group)

                    neighbor_ranks: set[int] = {1 if self.rank == 0 else self.rank - 1}
                    if self.rank < self.world - 1:
                        neighbor_ranks.add(self.rank + 1)
                    if self.rank == 1:
                        neighbor_ranks.add(0)

                    required_peer_devs = {
                        int(peer_hip_devices[r])
                        for r in neighbor_ranks
                        if int(peer_hip_devices[r]) != cur_hip
                    }
                    for p_dev in sorted(required_peer_devs):
                        if not torch.cuda.can_device_access_peer(cur_hip, p_dev):
                            raise RuntimeError(
                                "sp_fused_sconv requires P2P peer access from "
                                f"cuda:{cur_hip} to neighbor device cuda:{p_dev}"
                            )

                    hip = IpcHeap._load_hip()
                    hip.hipDeviceEnablePeerAccess.restype = ctypes.c_int
                    hip.hipDeviceEnablePeerAccess.argtypes = [
                        ctypes.c_int,
                        ctypes.c_uint,
                    ]
                    hip.hipGetLastError.restype = ctypes.c_int
                    hip.hipGetLastError.argtypes = []
                    for p_dev in sorted({int(d) for d in peer_hip_devices}):
                        if p_dev != cur_hip and torch.cuda.can_device_access_peer(
                            cur_hip, p_dev
                        ):
                            err = hip.hipDeviceEnablePeerAccess(int(p_dev), 0)
                            if err == _HIP_ERROR_PEER_ACCESS_ALREADY_ENABLED:
                                hip.hipGetLastError()
                            elif err != 0:
                                IpcHeap._hip_check(
                                    err,
                                    what=f"hipDeviceEnablePeerAccess({cur_hip}->{p_dev})",
                                )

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
                    self.peer_ipc_tab = torch.zeros(
                        1, dtype=torch.int64, device=self.device
                    )

                torch.cuda.synchronize(self.device)
                if self.world > 1:
                    dist.barrier(group=self.group)
        except Exception:
            self.close()
            raise

    def reset(self) -> None:
        """Reset epoch, completion counters, error bitmask, and IPC header flags.

        Collective across ``self.group`` when ``world > 1``: synchronizes the local
        device and executes a process-group barrier so no rank starts the next epoch
        before all peers finish clearing their IPC headers.
        """
        if self._closed:
            raise RuntimeError("Cannot reset a closed SpHaloContext")
        with torch.cuda.device(self.device):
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
            torch.cuda.synchronize(self.device)
            if self.world > 1 and self.group is not None:
                dist.barrier(group=self.group)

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
        if self.world > 1 and self.device is not None:
            with torch.cuda.device(self.device):
                hip = IpcHeap._load_hip()
                for p_va in reversed(self._peer_ipc_handles):
                    with contextlib.suppress(Exception):
                        hip.hipIpcCloseMemHandle(ctypes.c_void_p(p_va))
                self._peer_ipc_handles.clear()
                if self.ipc_me_va:
                    with contextlib.suppress(Exception):
                        hip.hipFree(ctypes.c_void_p(self.ipc_me_va))
                    self.ipc_me_va = 0
        self.group = None
        if self._in_cache:
            self._in_cache = False
            with _CTX_CACHE_LOCK:
                stale_keys = [k for k, v in _CTX_CACHE.items() if v is self]
                for k in stale_keys:
                    _CTX_CACHE.pop(k, None)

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
    with _CTX_CACHE_LOCK:
        ctx = _CTX_CACHE.get(key)
        if ctx is not None and not ctx._closed:
            return ctx
        ctx = SpHaloContext(
            group, model_dim=model_dim, halo_rows=halo_rows, device=dev_idx
        )
        ctx._in_cache = True
        _CTX_CACHE[key] = ctx
        return ctx


def close_all_sp_halo_contexts() -> None:
    with _CTX_CACHE_LOCK:
        contexts = list(_CTX_CACHE.values())
        _CTX_CACHE.clear()
    for ctx in contexts:
        with contextlib.suppress(Exception):
            ctx.close()


atexit.register(close_all_sp_halo_contexts)


def _check_cuda_tensor(t: torch.Tensor, name: str, device: torch.device) -> None:
    if device.type == "meta":
        if not t.is_meta or t.device != device:
            raise ValueError(f"{name} must be on device {device}, got {t.device}")
    elif not t.is_cuda or t.device != device:
        raise ValueError(f"{name} must be on device {device}, got {t.device}")


def _check_metadata_tensor(
    t: torch.Tensor,
    name: str,
    device: torch.device,
    *,
    shapes: tuple[tuple[int, ...], ...],
    dtypes: tuple[torch.dtype, ...],
) -> None:
    _check_cuda_tensor(t, name, device)
    if tuple(t.shape) not in shapes:
        expected = " or ".join(str(s) for s in shapes)
        raise ValueError(f"{name} must have shape {expected}, got {tuple(t.shape)}")
    if t.dtype not in dtypes:
        raise ValueError(f"{name} must have dtype in {dtypes}, got {t.dtype}")
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int]:
    elem_size = t.element_size()
    base = int(t.untyped_storage().data_ptr())
    off = int(t.storage_offset())
    min_rel = sum(
        (s - 1) * st for s, st in zip(t.shape, t.stride()) if s > 0 and st < 0
    )
    max_rel = sum(
        (s - 1) * st for s, st in zip(t.shape, t.stride()) if s > 0 and st > 0
    )
    lo = base + (off + min_rel) * elem_size
    hi = base + (off + max_rel + 1) * elem_size
    return lo, hi


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if _is_fake_or_meta(a) or _is_fake_or_meta(b):
        return False
    if a.numel() == 0 or b.numel() == 0:
        return False
    a0, a1 = _tensor_byte_span(a)
    b0, b1 = _tensor_byte_span(b)
    return max(a0, b0) < min(a1, b1)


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
        Static contiguous depthwise conv weight ``(D, 4)`` in bfloat16 or float32
        (rounded to bfloat16).
    sconv_cache:
        Read-only ``(num_slots, 3, D)`` bfloat16 conv-state pool (``stride(2) == 1``).
        Never mutated during convolution, eliminating cross-tile RAW/WAR races.
    next_state:
        Contiguous ``(M, 3, D)`` bfloat16 staging buffer (``M = 2*B`` with ``track_rows``
        else ``B``). Only ``owned[:B]`` EOS slots (``next_state[b]``) and
        ``owned[B:2B] & track_mask`` track slots (``next_state[B + b]``) are written;
        all other slots remain untouched and keep their prior contents (callers must
        mask untouched slots before reduction or pre-zero ``next_state``).
    ctx:
        Optional ``SpHaloContext``. Pass ``None`` for single-rank / no-IPC execution.
    """
    gfx = get_gfx_runtime()
    if gfx not in SUPPORTED_GFX:
        raise RuntimeError(
            f"sp_fused_sconv supports {SUPPORTED_GFX}, got runtime arch {gfx!r}"
        )

    is_fake_x = _is_fake_or_meta(x_win)
    if x_win.ndim != 2 or not (x_win.is_cuda or x_win.is_meta):
        raise ValueError("x_win must be a 2-D CUDA/HIP tensor")
    device = x_win.device
    dev_idx = _device_index(device, allow_cpu_fallback=is_fake_x)
    n_win_rows, model_dim = int(x_win.shape[0]), int(x_win.shape[1])
    if model_dim <= 0 or model_dim % 8 != 0:
        raise ValueError(f"model_dim={model_dim} must be a positive multiple of 8")
    if x_win.dtype != torch.bfloat16 or not x_win.is_contiguous():
        raise ValueError("x_win must be contiguous bfloat16")
    if not is_fake_x and x_win.numel() > 0 and x_win.data_ptr() % 16 != 0:
        raise ValueError("x_win data pointer must be 16-byte aligned")

    world = 1 if ctx is None else int(ctx.world)
    rank = 0 if ctx is None else int(ctx.rank)
    valid_rows = int(valid_rows)
    if ctx is not None:
        if ctx._closed:
            raise RuntimeError("ctx is closed")
        if ctx.model_dim != model_dim:
            raise ValueError(
                f"ctx.model_dim={ctx.model_dim} != x_win model_dim={model_dim}"
            )
        if (not is_fake_x or device.type == "cuda") and ctx.device != device:
            raise ValueError(f"ctx.device={ctx.device} != x_win.device={device}")
    if world > 1:
        if valid_rows < _k.HALO_ROWS:
            raise ValueError(
                f"sp_fused_sconv requires valid_rows >= {_k.HALO_ROWS} for world={world}, "
                f"got {valid_rows}"
            )
        if n_win_rows != valid_rows + _k.HALO_ROWS:
            raise ValueError(
                f"x_win rows={n_win_rows} != valid_rows + {_k.HALO_ROWS} ({valid_rows + _k.HALO_ROWS})"
            )
    elif valid_rows != n_win_rows:
        raise ValueError(
            f"sp_fused_sconv requires valid_rows == n_win_rows ({n_win_rows}) "
            f"when world == 1, got valid_rows={valid_rows}"
        )

    _check_cuda_tensor(weight_2d, "weight_2d", device)
    _check_cuda_tensor(sconv_cache, "sconv_cache", device)
    _check_cuda_tensor(next_state, "next_state", device)
    _check_cuda_tensor(cache_indices, "cache_indices", device)

    if sconv_cache.ndim != 3 or sconv_cache.dtype != torch.bfloat16:
        raise ValueError("sconv_cache must be 3-D bfloat16")
    if sconv_cache.stride(2) != 1 or sconv_cache.shape[1:] != (_k.HALO_ROWS, model_dim):
        raise ValueError(
            f"Unexpected sconv_cache shape/strides: {tuple(sconv_cache.shape)} / {sconv_cache.stride()}"
        )
    if sconv_cache.stride(0) < 0 or sconv_cache.stride(1) < model_dim:
        raise ValueError(
            f"sconv_cache strides must satisfy stride(0) >= 0 and stride(1) >= {model_dim}, "
            f"got {sconv_cache.stride()}"
        )
    if _k.HALO_ROWS * sconv_cache.stride(1) * 2 > _MAX_I32_BYTES:
        raise ValueError(
            f"sconv_cache slot stride {sconv_cache.stride(1)} exceeds 32-bit MUBUF limit"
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
        raise ValueError("weight_2d must be contiguous")

    if cache_indices.ndim != 1 or not cache_indices.is_contiguous():
        raise ValueError(
            f"cache_indices must be contiguous 1-D, got shape={tuple(cache_indices.shape)}"
        )
    if cache_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"cache_indices must have dtype int32 or int64, got {cache_indices.dtype}"
        )
    ci_i64 = cache_indices.dtype == torch.int64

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
    if _tensors_overlap(next_state, sconv_cache):
        raise ValueError("next_state must not overlap sconv_cache storage")

    _check_metadata_tensor(
        safe_idx,
        "safe_idx",
        device,
        shapes=((batch,),),
        dtypes=(torch.int64,),
    )
    _check_metadata_tensor(
        cache_mask,
        "cache_mask",
        device,
        shapes=((batch,), (batch, 1, 1)),
        dtypes=(torch.bool, torch.uint8),
    )
    _check_metadata_tensor(
        cu,
        "cu",
        device,
        shapes=((batch + 1,),),
        dtypes=(torch.int64,),
    )
    _check_metadata_tensor(
        si,
        "si",
        device,
        shapes=((n_win_rows,),),
        dtypes=(torch.int32,),
    )
    _check_metadata_tensor(
        query_start_loc,
        "query_start_loc",
        device,
        shapes=((batch + 1,),),
        dtypes=(torch.int32,),
    )
    _check_metadata_tensor(
        has_initial_state,
        "has_initial_state",
        device,
        shapes=((batch,),),
        dtypes=(torch.bool, torch.uint8),
    )
    _check_metadata_tensor(
        owned,
        "owned",
        device,
        shapes=((expected_m,),),
        dtypes=(torch.bool, torch.uint8),
    )
    if has_track:
        _check_metadata_tensor(
            track_rows,
            "track_rows",
            device,
            shapes=((batch, _k.HALO_ROWS),),
            dtypes=(torch.int64,),
        )
        _check_metadata_tensor(
            track_mask,
            "track_mask",
            device,
            shapes=((batch,),),
            dtypes=(torch.bool, torch.uint8),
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
            or not attention.is_contiguous()
        ):
            raise ValueError(
                f"attention must be contiguous {(n_win_rows, model_dim)} bfloat16"
            )
        if partial is None:
            epilogue = 2
            partial_fp32 = False
            out_dtype = torch.bfloat16
        else:
            _check_cuda_tensor(partial, "partial", device)
            if (
                partial.shape != (n_win_rows, model_dim)
                or partial.dtype not in (torch.bfloat16, torch.float32)
                or not partial.is_contiguous()
            ):
                raise ValueError(
                    f"partial must be contiguous {(n_win_rows, model_dim)} "
                    "bfloat16 or float32"
                )
            epilogue = 1
            partial_fp32 = partial.dtype == torch.float32
            out_dtype = partial.dtype

    max_elem_bytes = 4 if partial_fp32 else 2
    if n_win_rows * model_dim * max_elem_bytes > _MAX_I32_BYTES:
        raise ValueError(
            f"Window byte size {n_win_rows * model_dim * max_elem_bytes} exceeds 32-bit MUBUF limit"
        )

    fake_tensors = [
        t
        for t in (
            x_win,
            weight_2d,
            sconv_cache,
            next_state,
            attention,
            partial,
            out,
            safe_idx,
            cache_mask,
            cu,
            si,
            query_start_loc,
            cache_indices,
            has_initial_state,
            owned,
            track_rows,
            track_mask,
        )
        if t is not None and _is_fake_or_meta(t)
    ]
    any_fake = bool(fake_tensors)

    if out is None:
        if any_fake:
            out = fake_tensors[0].new_empty((n_win_rows, model_dim), dtype=out_dtype)
        else:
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
        if _tensors_overlap(out, x_win):
            raise ValueError("out must not overlap x_win storage")

    if n_win_rows == 0:
        return out
    if any_fake and not _fly_env.compile.compile_only:
        return out

    weight_fp32 = weight_2d.dtype == torch.float32
    stream_aux_mode = _k.parse_stream_aux_env()
    block_threads = _k.parse_block_threads_env()
    grid_x = _k.select_grid_x(valid_rows, model_dim, block_threads, world=world)

    exe = _get_launcher(
        dev_idx,
        world,
        model_dim,
        epilogue,
        partial_fp32,
        weight_fp32,
        has_track,
        ci_i64,
        bool(use_residual),
        stream_aux_mode,
        block_threads,
    )

    if any_fake:
        cur_stream = fx.Stream(None)
        ptr_args = (0,) * 23
    else:
        cur_stream = _ts.current_stream_arg(device)
        use_ctx = ctx is not None and world > 1
        ptr_args = (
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
            int(ctx.ipc_me_va) if use_ctx else 0,
            int(ctx.peer_ipc_tab.data_ptr()) if use_ctx else 0,
            int(ctx.epoch_buf.data_ptr()) if use_ctx else 0,
            int(ctx.err_buf.data_ptr()) if use_ctx else 0,
            int(ctx.halo_done_buf.data_ptr()) if use_ctx else 0,
            int(ctx.post_done_buf.data_ptr()) if use_ctx else 0,
        )

    _ts._run_compiled(
        exe,
        *ptr_args,
        valid_rows,
        n_win_rows,
        batch,
        rank,
        int(sconv_cache.stride(0) * 2),
        int(sconv_cache.stride(1) * 2),
        grid_x,
        cur_stream,
    )
    return out


__all__ = [
    "SUPPORTED_GFX",
    "SpHaloContext",
    "close_all_sp_halo_contexts",
    "get_or_create_sp_halo_ctx",
    "sp_fused_sconv",
]
