# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host side of the all-reduce fused with Inkling-2's short convolution.

* ``site="attn"``: bf16 ``inp`` (the ``wo_ud`` partials); returns the conv
  output, ``short_convolution(all_reduce(inp), decode=True)``;
* ``site="moe"``: bf16 (or fp32) ``inp`` (the per-rank expert output, the EP
  combine's input); returns ``routed_sconv_epilogue``'s new residual partial,
  from ``attention`` and ``partial`` (``None`` at a block boundary), as the
  AITER MoE path calls it on the all-reduced rows (``top_k=0``). ``x_dtype``
  is what that call reads: ``"f32"``, the fp32 sum unrounded (decode, and
  verify of up to 32 rows: the upcast all-reduce's output), or ``"bf16"``,
  the sum rounded once (the combined verify rows).

Decode updates the conv state ``cache`` in place, and its track copy. A
``verify_width=V`` build (MoE site) runs MTP verify instead: requests of ``V``
consecutive rows, slot metadata per request, the cache only read, and every
row's conv window saved to ``window[window_rows[s] (or s), p]``. Every rank
sums in rank order, so the output and the state are production's bits, and the
same on every rank; the replicated state stays coherent only because of that.

Two schedules serve it, with the same contract:

* ``OneShotAllReduceSconv`` -- the Lamport one-shot (``one_shot_allreduce``):
  one fabric traversal, ``(N-1) * S`` pushed per rank. Small payloads.
* ``TwoShotAllReduceSconv`` -- the exact Lamport two-shot
  (``two_shot_exact_allreduce``): reduce-scatter in the input dtype, all-gather
  of the bf16 sum, ``(N-1)/N * S`` out on each lap. Larger payloads.

``AllReduceSconv`` holds one of each and picks by payload size.
"""

from __future__ import annotations

import logging

import torch
from flydsl.expr.typing import Float32, Int32, Int64, Stream

from .allreduce_policy import oneshot_ladder, resolve_link, select_rung
from .comm_collectives_host_shared import (
    _cuda_index,
    _StEngine,
    _validate_ipc_process_group,
    check_launch_outside_capture,
    check_world_size,
    inbox_bytes_of,
    kernel_symbol,
    preload_launcher,
    require_arch,
    resolve_inbox_flags,
)
from .kernels.comm.one_shot_allreduce import N_AUX, make_one_shot_allreduce_kernel
from .kernels.comm.one_shot_allreduce_sconv import (
    VERIFY_WIDTHS,
    WINDOW_RECORD_BYTES,
    X_DTYPES,
    sconv_hidden_supported,
)
from .kernels.comm.two_shot_exact_allreduce import make_two_shot_exact_allreduce_kernel
from .kernels.tensor_shim import _run_compiled
from .two_shot_exact_allreduce import (
    TWO_SHOT_DEFAULT_LADDER,
    TWO_SHOT_LADDERS,
    two_shot_ladder,
)

logger = logging.getLogger("aiter")

SITES = ("attn", "moe")

# Payloads (input bytes) from which AllReduceSconv runs the two-shot, per
# (world_size, site, x_dtype). The two-shot all-gathers what call 2 reads, so
# an fp32 x_dtype moves its crossover up.
TWO_SHOT_MIN_BYTES: dict[tuple[int, str, str], int] = {
    # 72 KiB: one-shot ahead at both sites; 108 KiB: two-shot ahead. The MoE
    # entries were measured on fp32 input with a bf16 all-gather and are not
    # re-measured for bf16 input or an fp32 all-gather.
    (4, "attn", "bf16"): 96 * 1024,
    (4, "moe", "bf16"): 96 * 1024,
    (4, "moe", "f32"): 96 * 1024,
    # attn: one-shot ahead at 126 KiB, two-shot at 144 KiB (hidden 4608).
    (8, "attn", "bf16"): 136 * 1024,
    # bf16 input, hidden 4608: one-shot ahead at 72 KiB, level at 144 KiB.
    (8, "moe", "bf16"): 136 * 1024,
    # bf16 input, hidden 4608, decode and verify alike: one-shot ahead at
    # 144 KiB (8.2 vs 8.9 us), two-shot at 288 KiB (9.4 vs 13.7 us); level
    # near 166 KiB by interpolation.
    (8, "moe", "f32"): 160 * 1024,
}
# Largest payload (bytes) AllReduceSconv should be asked to take, per
# (world_size, site): above it the unfused all-reduce + convolution is faster.
# Unlisted: no limit. TP4 is ahead of the unfused path up to the largest size
# measured, and so is TP8's MoE site. TP8's attention site is level with it at
# 2.25 MiB bf16.
MAX_BYTES: dict[tuple[int, str], int] = {(8, "attn"): 2 * 1024 * 1024}


class _SconvEngines:
    """Engines of one schedule for one (hidden, site), and the launch.

    A subclass names its rungs (``_rungs``: ``(min_bytes, cfg)`` by ascending
    payload) and builds a kernel spec from a cfg (``_make_spec``).
    """

    owner = "AllReduceSconv"

    def __init__(
        self,
        *,
        group,
        device,
        rank: int,
        world_size: int,
        hidden: int,
        site: str,
        width: int = 4,
        dtype: torch.dtype | None = None,
        x_dtype: str | None = None,
        verify_width: int | None = None,
        inbox_memory: str = "auto",
        link: str | None = None,
    ):
        if site not in SITES:
            raise ValueError(f"site must be one of {SITES}, got {site!r}")
        if dtype is None:
            dtype = torch.bfloat16
        if dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"dtype must be bf16 or fp32, got {dtype}")
        if x_dtype is None:
            x_dtype = "bf16" if site == "attn" else "f32"
        if x_dtype not in X_DTYPES:
            raise ValueError(f"x_dtype must be one of {X_DTYPES}, got {x_dtype!r}")
        if site == "attn" and (dtype != torch.bfloat16 or x_dtype != "bf16"):
            raise ValueError("site='attn' reduces and convolves bf16")
        if verify_width is not None:
            if site != "moe":
                raise ValueError("verify_width is built for site='moe' only")
            if int(verify_width) not in VERIFY_WIDTHS:
                raise ValueError(
                    f"verify_width must be one of {VERIFY_WIDTHS}, got {verify_width}"
                )
            verify_width = int(verify_width)
        wire = "f32" if dtype == torch.float32 else "bf16"
        if not sconv_hidden_supported(int(hidden), wire, verify_width):
            raise ValueError(
                f"hidden={hidden} is not a whole number of 16 B {wire} atoms"
                + ("" if verify_width is None else f" in waves of {verify_width} rows")
            )
        check_world_size(world_size)
        self.link = resolve_link(link)
        _validate_ipc_process_group(
            group, rank=int(rank), world_size=world_size, owner=self.owner
        )
        self.arch = require_arch(owner=self.owner)
        inbox_flags, self.inbox_memory = resolve_inbox_flags(
            inbox_memory, world_size, self.link
        )
        self._device_index = _cuda_index(device, owner=self.owner)
        self.group = group
        self.device = torch.device("cuda", self._device_index)
        self._has_launched = False
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.hidden = int(hidden)
        self.width = int(width)
        self.site = site
        self.dtype = dtype
        self.wire = wire
        self.x_dtype = x_dtype
        self.verify_width = verify_width
        self._by_cfg = {}
        try:
            # One engine per distinct cfg, in rung order: each build is a
            # collective IPC exchange, so every rank builds in the same order.
            with torch.cuda.device(self._device_index):
                for _floor, cfg in self._rungs():
                    if cfg in self._by_cfg:
                        continue
                    spec = self._make_spec(cfg)
                    self._by_cfg[cfg] = (
                        _StEngine(
                            spec=spec,
                            group=group,
                            rank=self.rank,
                            world_size=self.world_size,
                            inbox_flags=inbox_flags,
                        ),
                        spec,
                    )
        except Exception:
            self.close()
            raise

    def _rungs(self):
        raise NotImplementedError

    def _make_spec(self, cfg):
        raise NotImplementedError

    def _sconv_kw(self) -> dict:
        return {
            "fusion": "sconv",
            "hidden": self.hidden,
            "width": self.width,
            "wire": self.wire,
            "residual": self.site == "moe",
            "x_dtype": self.x_dtype,
            "verify_width": self.verify_width,
            "rank": self.rank,
            "world_size": self.world_size,
            "inbox_memory": self.inbox_memory,
        }

    @property
    def inbox_bytes(self) -> int:
        """IPC inbox bytes this object holds on this rank."""
        return inbox_bytes_of(self._by_cfg.values())

    def _pick_cfg(self, live_bytes: int):
        cfg = None
        for floor, rung_cfg in self._rungs():
            if live_bytes >= floor or cfg is None:
                cfg = rung_cfg
        return cfg

    @staticmethod
    def _tiles_and_grid(spec, live_bytes: int) -> tuple[int, int]:
        tiles = max(1, (live_bytes + spec["tile_bytes"] - 1) // spec["tile_bytes"])
        return tiles, max(1, min(tiles, spec["grid"]))

    def variant(self, nbytes: int) -> str:
        """Identity of the binary an *nbytes* payload would run."""
        eng, spec = self._by_cfg[self._pick_cfg(int(nbytes))]
        return f"{kernel_symbol(eng.launch)}/grid_x{self._tiles_and_grid(spec, int(nbytes))[1]}"

    # -- checks --------------------------------------------------------------

    def _tensor(self, name, t, dtype, shape=None):
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{self.owner} requires a Tensor for {name}")
        if t.dtype != dtype:
            raise ValueError(f"{name} must be {dtype}, got {t.dtype}")
        if not t.is_cuda or t.device.index != self._device_index:
            raise ValueError(
                f"{name} must be on cuda:{self._device_index}, got {t.device}"
            )
        if shape is not None and tuple(t.shape) != tuple(shape):
            raise ValueError(
                f"{name} must have shape {tuple(shape)}, got {tuple(t.shape)}"
            )

    def _row_tensor(self, name, t, dtype, rows):
        """A per-row metadata tensor: at least *rows* contiguous elements."""
        self._tensor(name, t, dtype)
        if not t.is_contiguous() or t.numel() < rows:
            raise ValueError(f"{name} must be contiguous with at least {rows} elements")

    def check(
        self,
        inp,
        weight,
        cache,
        safe_idx,
        cache_mask,
        track_mask=None,
        track_indices=None,
        attention=None,
        partial=None,
        out=None,
        window=None,
        window_rows=None,
    ):
        """``(payload bytes, cache span bytes)``; raises on an operand this
        build cannot take. Device values (slot indices, ``window_rows``) are
        the caller's: they must address rows of *cache* and *window*."""
        hidden, width = self.hidden, self.width
        if (
            not isinstance(inp, torch.Tensor)
            or inp.dim() != 2
            or inp.shape[1] != hidden
        ):
            raise ValueError(f"inp must be a [T, {hidden}] tensor")
        rows = int(inp.shape[0])
        dense = {"inp": (inp, self.dtype)}
        if out is not None:
            dense["out"] = (out, torch.bfloat16)
        if self.site == "moe":
            if attention is None:
                raise ValueError("site='moe' requires attention")
            dense["attention"] = (attention, torch.bfloat16)
            if partial is not None:
                dense["partial"] = (partial, torch.bfloat16)
        elif attention is not None or partial is not None:
            raise ValueError("site='attn' takes no attention or partial")
        for name, (t, dtype) in dense.items():
            self._tensor(name, t, dtype, (rows, hidden))
            if not t.is_contiguous() or int(t.data_ptr()) % 16:
                raise ValueError(f"{name} must be contiguous and 16-byte aligned")
        self._tensor("weight", weight, torch.bfloat16)
        if weight.numel() != hidden * width or not weight.is_contiguous():
            raise ValueError(f"weight must be a contiguous [{hidden}, {width}] tensor")
        self._tensor("cache", cache, torch.bfloat16)
        if cache.dim() != 3 or tuple(cache.shape[1:]) != (width - 1, hidden):
            raise ValueError(
                f"cache must be [slots, {width - 1}, {hidden}], got {tuple(cache.shape)}"
            )
        s0, s1, s2 = cache.stride()
        if s2 != 1 or s0 % 2 or s1 % 2 or int(cache.data_ptr()) % 4:
            raise ValueError(
                "cache must have unit stride along hidden, even strides and a "
                "4-byte aligned base"
            )
        span = ((cache.shape[0] - 1) * s0 + (width - 2) * s1 + hidden) * 2
        if span >= 1 << 31:
            raise ValueError(
                f"cache spans {span} B; the kernel addresses at most 2 GiB"
            )
        if self.verify_width is None:
            if window is not None or window_rows is not None:
                raise ValueError("window and window_rows take a verify build")
            meta_rows = rows
        else:
            meta_rows = self._check_window(rows, window, window_rows)
            if track_mask is not None or track_indices is not None:
                raise ValueError("verify updates no cache, so it takes no track rows")
        self._row_tensor("safe_idx", safe_idx, torch.int64, meta_rows)
        self._row_tensor("cache_mask", cache_mask, torch.bool, meta_rows)
        if (track_mask is None) != (track_indices is None):
            raise ValueError("track_mask and track_indices go together")
        if track_mask is not None:
            self._row_tensor("track_mask", track_mask, torch.bool, rows)
            self._row_tensor("track_indices", track_indices, torch.int64, rows)
        live_bytes = rows * hidden * inp.element_size()
        if live_bytes >= 1 << 31:
            raise ValueError("payload must stay below 2 GiB")
        if out is not None:
            a, b = int(inp.data_ptr()), int(out.data_ptr())
            if max(a, b) < min(a + live_bytes, b + rows * hidden * 2):
                raise ValueError("out must not overlap inp")
        return live_bytes, span

    def _check_window(self, rows, window, window_rows) -> int:
        """Requests of a verify step of *rows* rows; raises on a window this
        build cannot take."""
        v, width, hidden = self.verify_width, self.width, self.hidden
        if rows % v:
            raise ValueError(f"{rows} rows are not whole requests of {v}")
        batch = rows // v
        if window is None:
            raise ValueError("a verify build requires window")
        self._tensor("window", window, torch.bfloat16)
        if (
            window.dim() != 4
            or window.shape[0] < batch
            or window.shape[1] < v
            or tuple(window.shape[2:]) != (width - 1, hidden)
        ):
            raise ValueError(
                f"window must be [>= {batch}, >= {v}, {width - 1}, {hidden}], got "
                f"{tuple(window.shape)}"
            )
        ws = window.stride()
        if ws[3] != 1 or any(x % 2 for x in ws[:3]) or int(window.data_ptr()) % 4:
            raise ValueError(
                "window must have unit stride along hidden, even strides and a "
                "4-byte aligned base"
            )
        wspan = (
            (window.shape[0] - 1) * ws[0]
            + (window.shape[1] - 1) * ws[1]
            + (width - 2) * ws[2]
            + hidden
        ) * 2
        if wspan >= WINDOW_RECORD_BYTES:
            raise ValueError(f"window spans {wspan} B; the kernel addresses 2 GiB")
        if window_rows is not None:
            self._row_tensor("window_rows", window_rows, torch.int32, batch)
        return batch

    # -- launch --------------------------------------------------------------

    def _launch_args(self, eng, spec, ptrs, aux, stream, *, live_bytes):
        inp_ptr, out_ptr, partial_ptr, attention_ptr, weight_ptr, cache_ptr = ptrs
        num_tiles, grid_x = self._tiles_and_grid(spec, live_bytes)
        if stream is None:
            stream = Stream(torch.cuda.current_stream(self._device_index))
        elif not isinstance(stream, Stream):
            stream = Stream(stream)
        assert len(aux) == N_AUX
        return (
            Int32(self.rank),
            Int64(live_bytes),
            Int32(num_tiles),
            Int64(inp_ptr),
            Int64(out_ptr),
            Int64(int(eng._gpu_peer_ptrs)),
            Int64(int(eng._colors)),
            Int32(grid_x),
            Int64(partial_ptr),
            Int64(attention_ptr),
            Int64(weight_ptr),
            Float32(0.0),
            Int64(cache_ptr),
            *(Int64(v) for v in aux),
            stream,
        )

    def preload(self) -> None:
        """JIT-compile and load every rung binary without launching any; local
        to this rank. Call it before a HIP graph capture."""
        with torch.cuda.device(self._device_index):
            for eng, spec in self._by_cfg.values():
                args = self._launch_args(
                    eng, spec, (0,) * 6, (0,) * N_AUX, None, live_bytes=0
                )
                preload_launcher(eng.launch, *args)

    def launch(
        self,
        inp,
        weight,
        cache,
        safe_idx,
        cache_mask,
        *,
        track_mask,
        track_indices,
        attention,
        partial,
        out,
        stream,
        live_bytes,
        span,
        window=None,
        window_rows=None,
    ):
        """Launch on checked operands (``check``)."""
        eng, spec = self._by_cfg[self._pick_cfg(live_bytes)]

        def ptr(t):
            return 0 if t is None else int(t.data_ptr())

        ptrs = tuple(ptr(t) for t in (inp, out, partial, attention, weight, cache))
        s_slot, s_tap = cache.stride()[:2]
        if self.verify_width is None:
            aux = (
                ptr(safe_idx),
                ptr(cache_mask),
                ptr(track_mask),
                ptr(track_indices),
                s_slot,
                s_tap,
                span,
                0,
                0,
                0,
            )
        else:
            aux = (
                ptr(safe_idx),
                ptr(cache_mask),
                ptr(window_rows),
                ptr(window),
                s_slot,
                s_tap,
                span,
                *window.stride()[:3],
            )
        args = self._launch_args(eng, spec, ptrs, aux, stream, live_bytes=live_bytes)
        check_launch_outside_capture(eng.launch, owner=self.owner)
        self._has_launched = True
        with torch.cuda.device(self._device_index):
            _run_compiled(eng.launch, *args)

    def allreduce_sconv(
        self,
        inp,
        weight,
        cache,
        safe_idx,
        cache_mask,
        *,
        track_mask=None,
        track_indices=None,
        attention=None,
        partial=None,
        out=None,
        window=None,
        window_rows=None,
        stream=None,
    ):
        """The fused all-reduce + short conv; returns *out* (allocated bf16
        ``[T, hidden]`` when not given). Decode updates *cache* in place; a
        verify build writes *window* (``[>= T / V, >= V, W - 1, hidden]``
        bf16, rows ``window_rows`` (int32) or the request index) instead, and
        reads *safe_idx* / *cache_mask* per request."""
        if out is None:
            out = torch.empty(inp.shape, dtype=torch.bfloat16, device=inp.device)
        live_bytes, span = self.check(
            inp,
            weight,
            cache,
            safe_idx,
            cache_mask,
            track_mask,
            track_indices,
            attention,
            partial,
            out,
            window,
            window_rows,
        )
        if live_bytes:
            self.launch(
                inp,
                weight,
                cache,
                safe_idx,
                cache_mask,
                track_mask=track_mask,
                track_indices=track_indices,
                attention=attention,
                partial=partial,
                out=out,
                stream=stream,
                live_bytes=live_bytes,
                span=span,
                window=window,
                window_rows=window_rows,
            )
        return out

    def close(self):
        engines = getattr(self, "_by_cfg", None)
        if not engines:
            return
        with torch.cuda.device(self._device_index):
            if getattr(self, "_has_launched", False):
                torch.cuda.synchronize(self._device_index)
                self._has_launched = False
            for eng, _ in engines.values():
                eng.close()
            engines.clear()

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            return


class OneShotAllReduceSconv(_SconvEngines):
    """The fused one-shot. Its tile configuration comes from the plain
    one-shot's ladder (``oneshot_ladder``) at the payload's byte size, unless
    *ladder* (``OneShotRung``s) is given: the epilogue does not change the
    wire."""

    owner = "OneShotAllReduceSconv"

    def __init__(self, *, ladder=None, **kw):
        self._ladder = None if ladder is None else tuple(ladder)
        self._ladder_kw = kw
        super().__init__(**kw)

    def _rungs(self):
        if self._ladder is None:
            self._ladder = oneshot_ladder(
                world_size=self._ladder_kw["world_size"], link=self.link, arch=self.arch
            )
        return [(r.min_bytes, r.cfg) for r in self._ladder]

    def _pick_cfg(self, live_bytes: int):
        return select_rung(self._ladder, live_bytes).cfg

    def _make_spec(self, cfg):
        atoms, grid, fanout, block = cfg
        return make_one_shot_allreduce_kernel(
            atoms=atoms, grid=grid, fanout=fanout, block=block, **self._sconv_kw()
        )


class TwoShotAllReduceSconv(_SconvEngines):
    """The fused exact two-shot. *ladder* is ``(min_bytes, atoms, grid_cap,
    waves_per_owner)`` rungs by ascending payload (default: the plain
    two-shot's, ``two_shot_ladder``): the epilogue does not change the wire."""

    owner = "TwoShotAllReduceSconv"

    def __init__(self, *, ladder=None, **kw):
        if ladder is None:
            ladder = two_shot_ladder(kw["world_size"])
        self._ladder = tuple(ladder)
        if not self._ladder:
            raise ValueError("ladder must have at least one rung")
        super().__init__(**kw)

    def _rungs(self):
        return [(floor, (atoms, grid, wpo)) for floor, atoms, grid, wpo in self._ladder]

    def _make_spec(self, cfg):
        atoms, grid, wpo = cfg
        return make_two_shot_exact_allreduce_kernel(
            atoms=atoms, grid=grid, waves_per_owner=wpo, **self._sconv_kw()
        )


class AllReduceSconv:
    """The fused all-reduce + short conv (decode, or verify with
    ``verify_width``), one-shot below ``two_shot_min_bytes`` and exact two-shot
    from it.

    ``two_shot_min_bytes`` defaults to ``TWO_SHOT_MIN_BYTES`` for this world
    size, site and ``x_dtype`` (no two-shot where it has no entry). ``max_bytes`` (default
    ``MAX_BYTES``) is advisory: the largest payload a caller should route here,
    as the unfused path is faster above it; ``allreduce_sconv`` itself takes
    any size. Building is a collective: every rank must construct it with the
    same arguments.
    """

    def __init__(
        self,
        *,
        two_shot_min_bytes: int | None = None,
        max_bytes: int | None = None,
        one_shot_ladder=None,
        two_shot_ladder=None,
        **kw,
    ):
        key = (int(kw["world_size"]), kw["site"])
        x_dtype = kw.get("x_dtype") or ("bf16" if kw["site"] == "attn" else "f32")
        if two_shot_min_bytes is None:
            two_shot_min_bytes = TWO_SHOT_MIN_BYTES.get((*key, x_dtype))
        self.two_shot_min_bytes = two_shot_min_bytes
        self.max_bytes = int(
            MAX_BYTES.get(key, (1 << 31) - 1) if max_bytes is None else max_bytes
        )
        self.one_shot = OneShotAllReduceSconv(ladder=one_shot_ladder, **kw)
        self.hidden = self.one_shot.hidden
        self.dtype = self.one_shot.dtype
        self.site = self.one_shot.site
        self.world_size = self.one_shot.world_size
        self.two_shot = None
        try:
            if two_shot_min_bytes is not None:
                self.two_shot = TwoShotAllReduceSconv(ladder=two_shot_ladder, **kw)
        except Exception:
            self.one_shot.close()
            raise

    def schedule(self, nbytes: int):
        if self.two_shot is not None and int(nbytes) >= self.two_shot_min_bytes:
            return self.two_shot
        return self.one_shot

    def variant(self, nbytes: int) -> str:
        return self.schedule(nbytes).variant(nbytes)

    @property
    def inbox_bytes(self) -> int:
        return sum(
            s.inbox_bytes for s in (self.one_shot, self.two_shot) if s is not None
        )

    def preload(self) -> None:
        for s in (self.one_shot, self.two_shot):
            if s is not None:
                s.preload()

    def allreduce_sconv(
        self,
        inp,
        weight,
        cache,
        safe_idx,
        cache_mask,
        *,
        track_mask=None,
        track_indices=None,
        attention=None,
        partial=None,
        out=None,
        window=None,
        window_rows=None,
        stream=None,
    ):
        """See ``_SconvEngines.allreduce_sconv``."""
        nbytes = int(inp.numel()) * int(inp.element_size())
        return self.schedule(nbytes).allreduce_sconv(
            inp,
            weight,
            cache,
            safe_idx,
            cache_mask,
            track_mask=track_mask,
            track_indices=track_indices,
            attention=attention,
            partial=partial,
            out=out,
            window=window,
            window_rows=window_rows,
            stream=stream,
        )

    def close(self):
        for s in (self.one_shot, self.two_shot):
            if s is not None:
                s.close()


__all__ = [
    "SITES",
    "TWO_SHOT_DEFAULT_LADDER",
    "TWO_SHOT_LADDERS",
    "TWO_SHOT_MIN_BYTES",
    "AllReduceSconv",
    "OneShotAllReduceSconv",
    "TwoShotAllReduceSconv",
]
