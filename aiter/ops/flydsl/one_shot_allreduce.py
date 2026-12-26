# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host launch for the exact one-shot (1-stage) all-reduce.

Public types ``OneShotAllReduce`` (plain) and ``OneShotAllReduceRMSNorm``
(fused with residual-add + RMSNorm). Decode-only by policy: one round and no
grid-wide barrier, paid for with ``(N-1)*S`` of wire volume against the
mesh's ``2(N-1)/N*S``.
"""

from __future__ import annotations

import dataclasses
import logging

import torch
from flydsl.expr.typing import Float32, Int32, Int64, Stream

from .allreduce_policy import (
    PAD_MASK_MAX_BYTES,
    SUPPORTED_ATOMS,
    SUPPORTED_SPLITS,
    AllReduceAlgorithm,
    OneShotRung,
    fused_oneshot_ladder,
    oneshot_ladder,
    resolve_family_policy,
    resolve_fused_policy,
    resolve_link,
    select_rung,
)
from .comm_collectives_host_shared import (
    _cuda_index,
    _StEngine,
    _validate_ipc_process_group,
    check_build_outside_capture,
    check_fused_aliasing,
    check_launch_outside_capture,
    check_payload,
    check_world_size,
    inbox_bytes_of,
    kernel_symbol,
    payload_probes,
    preload_launcher,
    require_arch,
    resolve_inbox_flags,
)
from .kernels.comm.one_shot_allreduce import make_one_shot_allreduce_kernel
from .kernels.comm.one_shot_allreduce_rmsnorm import (
    fused_block_options,
    fused_padded_block_options,
    fused_split_options,
)
from .kernels.tensor_shim import _run_compiled

logger = logging.getLogger("aiter")


def resolve_oneshot_max_bytes(
    *, world_size: int, link: str | None = None, arch: str | None = None
) -> int:
    """Largest payload this kernel should be asked to move, inclusive.

    The maximum of the exact-mode one-shot window of this rank's policy, with
    the environment overrides applied.
    """
    window = resolve_family_policy(
        world_size=int(world_size), arch=arch, link=link
    ).window(AllReduceAlgorithm.OneShot, quantized=False)
    return 0 if window is None else window.inclusive_range()[1]


def resolve_fused_oneshot_max_bytes(
    *, world_size: int, link: str | None = None, arch: str | None = None
) -> int:
    """Largest payload the fused one-shot should be asked to move, inclusive.

    The maximum of the one-shot window of this rank's fused policy, with the
    environment overrides applied.
    """
    window = resolve_fused_policy(
        world_size=int(world_size), arch=arch, link=link
    ).window(AllReduceAlgorithm.OneShot, quantized=False)
    return 0 if window is None else window.inclusive_range()[1]


# The schedule's four extra epilogue operands (ext0..ext3): zero for the plain and RMSNorm builds, which never read
# them; the AttnRes epilogue takes the bank, ow and the bank strides there.
_NO_EXT = (Int64(0), Int64(0), Int64(0), Int64(0))


class OneShotAllReduce:
    """IPC inbox + launch wrapper for ``one_shot_allreduce``.

    The kernel configuration comes from the one-shot tuning ladder of the
    policy (``oneshot_ladder``). ``ladder`` overrides it.

    ``max_bytes`` is the payload above which this ``allreduce`` refuses to run,
    defaulting to ``resolve_oneshot_max_bytes``.

    ``link`` is the interconnect type and it is detected from the KFD topology
    when not explicitly given.

    ``inbox_memory`` type: ``"auto"`` picks ``uncached`` on xGMI
    hosts and ``finegrained`` on PCIe ones. One exception: at TP2 it picks
    ``uncached`` on PCIe too, since a single remote destination cannot collapse.

    A rank never round-trips through its own inbox: its own contribution stays
    in registers. That specialises the kernel to this rank, so the JIT symbol
    carries an ``_r<n>_`` field and the binary is not shared across ranks.
    """

    def __init__(
        self,
        *,
        group,
        device,
        rank: int,
        world_size: int,
        inbox_memory: str = "auto",
        max_bytes: int | None = None,
        link: str | None = None,
        ladder: tuple[OneShotRung, ...] | None = None,
    ):
        check_world_size(world_size)
        link = resolve_link(link)
        self.link = link
        _validate_ipc_process_group(
            group, rank=int(rank), world_size=world_size, owner="OneShotAllReduce"
        )
        arch = require_arch(owner="OneShotAllReduce")
        if ladder is None:
            ladder = oneshot_ladder(world_size=world_size, link=link, arch=arch)
        if not ladder:
            raise ValueError("ladder must have at least one rung")
        self._ladder = tuple(ladder)

        inbox_flags, resolved_inbox = resolve_inbox_flags(
            inbox_memory, world_size, link
        )
        self._device_index = _cuda_index(device, owner="OneShotAllReduce")
        self.group = group
        self.device = torch.device("cuda", self._device_index)
        self._has_launched = False
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.inbox_memory = resolved_inbox
        self.max_bytes = (
            resolve_oneshot_max_bytes(world_size=world_size, link=link, arch=arch)
            if max_bytes is None
            else int(max_bytes)
        )

        # One engine per distinct rung config, built in ladder order: each does
        # its own IPC handle exchange, which is a collective, so ranks
        # disagreeing on the order would deadlock. The ladder is the same table
        # on every rank, so the order is too.
        #
        # No ``clamp_grid_cap`` here, unlike the two-shot schedules: no rung
        # caps the grid above 128, which is more than an order of magnitude
        # under the residency of any supported device, so the clamp could only
        # ever be a no-op bought with an extra collective per engine.
        self._by_cfg = {}
        try:
            with torch.cuda.device(self._device_index):
                for rung in self._ladder:
                    key = rung.cfg
                    if key in self._by_cfg:
                        continue
                    spec = make_one_shot_allreduce_kernel(
                        world_size=self.world_size,
                        atoms=key[0],
                        grid=key[1],
                        inbox_memory=resolved_inbox,
                        fanout=key[2],
                        block=key[3],
                        rank=self.rank,
                    )
                    self._by_cfg[key] = (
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

        # The first rung's shape, reported as this object's own: it describes
        # the smallest payloads.
        first = self._ladder[0].cfg
        eng, spec = self._by_cfg[first]
        self.atoms = first[0]
        self.grid_cap = first[1]
        self.fanout = first[2]
        self.block = first[3]
        self.tile_bytes = spec["tile_bytes"]
        self.wire_tile_bytes = spec["wire_tile_bytes"]
        self.buf_bytes = eng.buf_bytes

    @property
    def inbox_bytes(self) -> int:
        """IPC inbox bytes this object holds on this rank."""
        return inbox_bytes_of(self._by_cfg.values())

    def _pick_cfg(self, live_bytes: int) -> tuple:
        """``(atoms, grid_cap, fanout, block)`` the ladder assigns to
        *live_bytes*."""
        return select_rung(self._ladder, live_bytes).cfg

    @staticmethod
    def _num_tiles(live_bytes: int, tile_bytes: int) -> int:
        return max(1, (live_bytes + tile_bytes - 1) // tile_bytes)

    @staticmethod
    def _grid_x(num_tiles: int, grid_cap: int) -> int:
        return max(1, min(num_tiles, grid_cap))

    def _launch_args(self, eng, spec, inp_ptr, out_ptr, stream, *, live_bytes):
        num_tiles = self._num_tiles(live_bytes, spec["tile_bytes"])
        grid_x = self._grid_x(num_tiles, spec["grid"])
        if stream is None:
            stream = Stream(torch.cuda.current_stream(self._device_index))
        elif not isinstance(stream, Stream):
            stream = Stream(stream)
        return (
            Int32(self.rank),
            Int64(live_bytes),
            Int32(num_tiles),
            Int64(inp_ptr),
            Int64(out_ptr),
            Int64(int(eng._gpu_peer_ptrs)),
            Int64(int(eng._colors)),
            Int32(grid_x),
            # The fused epilogue's operands, then the split build's exchange
            # state. One kernel signature serves both modes (see the factory),
            # and a plain build's ``const_expr(fused)`` arms never read these.
            Int64(0),
            Int64(0),
            Int64(0),
            Float32(0.0),
            Int64(0),
            *_NO_EXT,
            stream,
        )

    def _launch_eng(self, eng, spec, inp, out, stream, *, live_bytes: int) -> None:
        args = self._launch_args(
            eng,
            spec,
            int(inp.data_ptr()),
            int(out.data_ptr()),
            stream,
            live_bytes=live_bytes,
        )
        # A launch may still be using the raw HIP allocations when Python drops
        # the communicator. Keep cleanup conservative even if launch raises.
        self._has_launched = True
        with torch.cuda.device(self._device_index):
            _run_compiled(eng.launch, *args)

    def _launch(self, inp, out, stream, *, live_bytes: int) -> None:
        eng, spec = self._by_cfg[self._pick_cfg(live_bytes)]
        self._launch_eng(eng, spec, inp, out, stream, live_bytes=live_bytes)

    def cfgs_for(self, lo: int, hi: int) -> list[tuple]:
        """``_by_cfg`` keys a payload of ``lo..hi`` bytes (inclusive) can
        select, in build order."""
        floors = [rung.min_bytes for rung in self._ladder]
        picked = {self._pick_cfg(n) for n in payload_probes(floors, lo, hi)}
        return [key for key in self._by_cfg if key in picked]

    def preload(self, *, payload_range=None) -> None:
        """JIT-compile rung binaries and load them onto the device, without
        launching any of them.

        ``payload_range=(lo, hi)`` takes only the rungs ``allreduce`` would run
        for a payload of ``lo..hi`` bytes (inclusive); ``None`` takes every one.
        The ladder builds engines for the whole size range, while a dispatcher
        routes only its own window here, so the rest never run.

        Local to this rank, not a collective. ``CustomAllreduce`` calls it once
        at init, via ``preload_fly_engines``, to keep each rung's JIT compile and
        module load off the first real all-reduce, which may be inside a HIP
        graph capture.
        """
        keys = self._by_cfg if payload_range is None else self.cfgs_for(*payload_range)
        with torch.cuda.device(self._device_index):
            for key in keys:
                eng, spec = self._by_cfg[key]
                args = self._launch_args(eng, spec, 0, 0, None, live_bytes=0)
                preload_launcher(eng.launch, *args)

    def variant(self, nbytes: int) -> str:
        """Identity of the binary an *nbytes* payload would run."""
        cfg = self._pick_cfg(int(nbytes))
        eng, spec = self._by_cfg[cfg]
        grid_x = self._grid_x(self._num_tiles(int(nbytes), spec["tile_bytes"]), cfg[1])
        return f"{kernel_symbol(eng.launch)}/grid_x{grid_x}"

    def is_beneficial(self, nbytes: int) -> bool:
        return int(nbytes) <= self.max_bytes

    def allreduce(self, inp, out, stream=None):
        live_bytes = check_payload(
            inp, out, device_index=self._device_index, owner="OneShotAllReduce"
        )
        if live_bytes == 0:
            return
        if not self.is_beneficial(live_bytes):
            raise ValueError(
                f"OneShotAllReduce got a {live_bytes} B payload, above the "
                f"{self.max_bytes} B ceiling: this kernel pushes the whole "
                "payload to every peer, so its wire volume is (N-1)x the "
                "message where a mesh schedule moves 2(N-1)/N. Route large messages "
                "to FlyQuickAllReduce or cross_device_reduce, or pass max_bytes to "
                "override."
            )
        self._launch(inp, out, stream, live_bytes=live_bytes)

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
            # Destructors must not raise, especially during interpreter shutdown.
            return


class OneShotAllReduceRMSNorm:
    """One-shot all-reduce fused with residual-add and RMSNorm.

    Per token row:

        acc = sum_r input_r            (fp32, rank order)
        acc = float(bf16(acc))         (deliberate: matches the unfused path)
        acc += residual_in
        residual_out = bf16(acc)
        out = bf16(acc * rsqrt(sum(acc^2)/hidden + eps) * weight)

    The wire layout depends on ``hidden``, because the tile is pinned to one
    token row so the norm's reduction fits in one workgroup. A new hidden dim
    therefore needs a new engine, and building one is a collective (IPC handle exchange).
    Engines are built lazily on first use, which is safe because TP ranks enter
    a collective with the same shape in lockstep. Passing ``hiddens=(...)`` builds
    them up front.

    ``split`` spreads each row over that many workgroups instead (``block *
    atoms * 8 * split == hidden``), which joins the row's sum of squares through
    one HBM exchange word; at decode sizes one workgroup per row leaves most of
    the GPU idle. A width with no split geometry for the requested value takes
    the nearest one it has, and a padded width runs unsplit.

    Each width runs its own ladder from the policy (``fused_oneshot_ladder``
    at that hidden), or the policy's default ladder when it has none for the
    width. ``atoms``, ``grid_cap``, ``fanout`` and ``split`` each override that
    field on every rung of every width's ladder, and ``block`` overrides the
    geometry of every rung; the knobs left unset keep the ladder's values.
    """

    def __init__(
        self,
        *,
        group,
        device,
        rank: int,
        world_size: int,
        atoms: int | None = None,
        grid_cap: int | None = None,
        inbox_memory: str = "auto",
        fanout: str | None = None,
        block: int | None = None,
        max_bytes: int | None = None,
        link: str | None = None,
        hiddens: tuple[int, ...] = (),
        split: int | None = None,
    ):
        check_world_size(world_size)
        link = resolve_link(link)
        self.link = link
        if atoms is not None and atoms not in SUPPORTED_ATOMS:
            raise ValueError(f"atoms must be one of {SUPPORTED_ATOMS}, got {atoms!r}")
        if split is not None and int(split) not in SUPPORTED_SPLITS:
            raise ValueError(f"split must be one of {SUPPORTED_SPLITS}, got {split!r}")
        if block is not None and atoms is not None:
            raise ValueError(
                f"pin atoms or block, not both: block={block} and atoms={atoms} "
                "are the same knob here (block * atoms * 8 == hidden)"
            )
        if grid_cap is not None and int(grid_cap) < 1:
            raise ValueError(f"grid_cap must be positive, got {grid_cap}")
        _validate_ipc_process_group(
            group,
            rank=int(rank),
            world_size=world_size,
            owner="OneShotAllReduceRMSNorm",
        )
        arch = require_arch(owner="OneShotAllReduceRMSNorm")

        inbox_flags, resolved_inbox = resolve_inbox_flags(
            inbox_memory, world_size, link
        )
        self._device_index = _cuda_index(device, owner="OneShotAllReduceRMSNorm")
        self.group = group
        self.device = torch.device("cuda", self._device_index)
        self._has_launched = False
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.inbox_memory = resolved_inbox
        self._inbox_flags = inbox_flags
        self.max_bytes = (
            resolve_fused_oneshot_max_bytes(world_size=world_size, link=link, arch=arch)
            if max_bytes is None
            else int(max_bytes)
        )
        self.block = None if block is None else int(block)

        # A pinned knob overrides its field on every ladder rung. A pinned
        # ``block`` is not a rung field: ``_geom_for`` reads it.
        pins = {
            name: value
            for name, value in (
                ("atoms", None if atoms is None else int(atoms)),
                ("grid_cap", None if grid_cap is None else int(grid_cap)),
                ("fanout", fanout),
                ("split", None if split is None else int(split)),
            )
            if value is not None
        }
        self._pins = pins
        self._arch = arch
        # hidden -> that width's ladder, the policy's for the width or its
        # default, with the pins applied.
        self._ladders: dict[int, tuple] = {}

        # (hidden, atoms, grid_cap, fanout, h_pad, split) -> (engine, spec)
        self._by_cfg: dict[tuple, tuple] = {}
        try:
            for h in sorted({int(x) for x in hiddens}):
                self._build_hidden(h)
        except Exception:
            self.close()
            raise

    # -- engine construction -------------------------------------------------

    @staticmethod
    def _nearest(legal, want: int) -> int:
        """*want* if legal, else the nearest legal value, ties to the smaller."""
        want = int(want)
        return want if want in legal else min(legal, key=lambda v: (abs(v - want), v))

    def _split_geom_for(self, hidden: int, rung_atoms: int, rung_split: int):
        """``(atoms, hidden, split)`` for a split rung, or None to run unsplit.

        Only native widths split. The requested split resolves to the nearest
        one this width has (7168 has {2, 7, 14}); then ``atoms`` resolves as in
        ``_geom_for``, or from a pinned ``block``, which is then the slice's.
        """
        opts = [o for o in fused_split_options(hidden) if o[0] > 1]
        if self.block:
            opts = [o for o in opts if o[1] == self.block]
        if not opts:
            return None
        split = self._nearest(sorted({k for k, _b, _a in opts}), rung_split)
        atoms = self._nearest([a for k, _b, a in opts if k == split], rung_atoms)
        return atoms, hidden, split

    def _geom_for(
        self, hidden: int, rung_atoms: int, rung_split: int = 1
    ) -> tuple[int, int, int]:
        """``(atoms, h_pad, split)`` for a rung at hidden dim.

        A split rung takes a split geometry if the width has one
        (``_split_geom_for``) and otherwise runs unsplit. Unsplit, a width with
        a native geometry resolves exactly and ``h_pad == hidden``. A width that
        native geometry cannot cover falls to the padded set, where the pad
        leads. ``fused_padded_block_options`` is ordered by ascending ``h_pad``,
        so this takes the least wire volume available and only then uses the
        rung's ``atoms`` to break the tie.
        """
        hidden = int(hidden)
        if int(rung_split) > 1:
            geom = self._split_geom_for(hidden, rung_atoms, rung_split)
            if geom is not None:
                return geom
        native = fused_block_options(hidden)
        if self.block:
            native_atoms = next((a for b, a in native if b == self.block), None)
            if native_atoms is not None:
                return native_atoms, hidden, 1
        elif native:
            return self._nearest([a for _b, a in native], rung_atoms), hidden, 1

        opts = fused_padded_block_options(hidden)
        if self.block:
            pinned = [o for o in opts if o[0] == self.block]
            if pinned:
                return pinned[0][1], pinned[0][2], 1
        elif opts:
            least_pad = opts[0][2]
            tied = [o for o in opts if o[2] == least_pad]
            _b, atoms, h_pad = min(
                tied, key=lambda o: (abs(o[1] - int(rung_atoms)), o[1])
            )
            return atoms, h_pad, 1

        # No geometry at all -- or a pinned block padding cannot reach. Returning
        # the rung's own atoms lets the build raise with the message that names
        # the constraint that failed.
        return int(rung_atoms), hidden, 1

    def _cfg_key(self, hidden: int, rung: tuple) -> tuple:
        """A ladder rung's engine key at *hidden*.

        A split build's grid cap is rounded down to a multiple of its split --
        a row group is ``split`` consecutive workgroups and all of them must be
        launched -- so a cap of 64 runs 63 workgroups at split=7.
        """
        atoms, h_pad, split = self._geom_for(hidden, rung.atoms, rung.split)
        cap = max(split, int(rung.grid_cap) // split * split)
        return (int(hidden), atoms, cap, rung.fanout, h_pad, split)

    def _ladder(self, hidden: int) -> tuple:
        """The rungs at hidden: the policy's ladder for this width, or its
        default ladder (``fused_oneshot_ladder``), with the pins applied."""
        hidden = int(hidden)
        ladder = self._ladders.get(hidden)
        if ladder is None:
            ladder = tuple(
                dataclasses.replace(rung, **self._pins)
                for rung in fused_oneshot_ladder(
                    world_size=self.world_size,
                    link=self.link,
                    arch=self._arch,
                    hidden=hidden,
                )
            )
            self._ladders[hidden] = ladder
        return ladder

    def _build_hidden(self, hidden: int) -> None:
        """Build every rung for hidden dim. Collective: all ranks must call it in
        the same order. Raises under HIP graph capture when any rung is
        missing."""
        for rung in self._ladder(hidden):
            key = self._cfg_key(hidden, rung)
            if key in self._by_cfg:
                continue
            check_build_outside_capture(
                owner="OneShotAllReduceRMSNorm", hidden=int(hidden)
            )
            spec = make_one_shot_allreduce_kernel(
                world_size=self.world_size,
                atoms=key[1],
                grid=key[2],
                inbox_memory=self.inbox_memory,
                fanout=key[3],
                rank=self.rank,
                fusion="rmsnorm",
                hidden=key[0],
                h_pad=key[4],
                split=key[5],
            )
            with torch.cuda.device(self._device_index):
                self._by_cfg[key] = (
                    _StEngine(
                        spec=spec,
                        group=self.group,
                        rank=self.rank,
                        world_size=self.world_size,
                        inbox_flags=self._inbox_flags,
                    ),
                    spec,
                )

    def _pick_cfg(self, hidden: int, live_bytes: int) -> tuple:
        key = self._cfg_key(hidden, select_rung(self._ladder(hidden), live_bytes))
        if key not in self._by_cfg:
            self._build_hidden(int(hidden))
        return key

    @property
    def inbox_bytes(self) -> int:
        """IPC inbox bytes this object holds on this rank."""
        return inbox_bytes_of(self._by_cfg.values())

    @property
    def hiddens(self) -> tuple[int, ...]:
        return tuple(sorted({k[0] for k in self._by_cfg}))

    def supports_hidden(self, hidden: int) -> bool:
        """Whether any build exists for hidden dim, padded and split ones included.

        A split rung counts when ``_split_geom_for`` resolves it. With a pinned
        ``block`` that is the slice's width, which the unsplit sets below need
        not list: 4096 at ``block=64`` exists only as a split build.
        """
        hidden = int(hidden)
        if any(
            r.split > 1 and self._split_geom_for(hidden, r.atoms, r.split) is not None
            for r in self._ladder(hidden)
        ):
            return True
        if self.block is not None:
            if any(b == self.block for b, _ in fused_block_options(hidden)):
                return True
            return any(
                b == self.block for b, _a, _h in fused_padded_block_options(hidden)
            )
        if fused_block_options(hidden):
            return True
        return bool(fused_padded_block_options(hidden))

    def pads_hidden(self, hidden: int) -> int:
        """``h_pad`` this width would run at, or hidden dim when it needs no padding."""
        first = self._ladder(hidden)[0]
        return self._geom_for(int(hidden), first.atoms, first.split)[1]

    # -- launch --------------------------------------------------------------

    def _check(self, inp, residual_in, weight, out, residual_out):
        tensors = {
            "inp": inp,
            "residual_in": residual_in,
            "weight": weight,
            "out": out,
            "residual_out": residual_out,
        }
        for name, t in tensors.items():
            if not isinstance(t, torch.Tensor):
                raise TypeError(f"OneShotAllReduceRMSNorm requires a Tensor for {name}")
            if t.dtype != torch.bfloat16:
                raise ValueError(
                    f"OneShotAllReduceRMSNorm is bf16-only, {name} is {t.dtype}"
                )
            if not t.is_cuda or t.device.index != self._device_index:
                raise ValueError(
                    f"{name} must be on cuda:{self._device_index}, got {t.device}"
                )
            if not t.is_contiguous():
                raise ValueError(f"{name} must be contiguous")
            if int(t.data_ptr()) % 16 != 0:
                raise ValueError(f"{name} must be 16-byte aligned")

        hidden = int(inp.shape[-1])
        if weight.numel() != hidden:
            raise ValueError(
                f"weight width {weight.numel()} does not match input width {hidden}"
            )
        if tuple(residual_in.shape) != tuple(inp.shape):
            raise ValueError(
                f"residual_in shape {tuple(residual_in.shape)} != inp {tuple(inp.shape)}"
            )
        if tuple(out.shape) != tuple(inp.shape) or tuple(residual_out.shape) != tuple(
            inp.shape
        ):
            raise ValueError("out/residual_out must have the input's shape")
        if not self.supports_hidden(hidden):
            pin = (
                f"block={self.block}"
                if self.block is not None
                else f"atoms={[r.atoms for r in self._ladder(hidden)]}"
            )
            raise ValueError(
                f"no fused build for hidden={hidden} at {pin}: one block "
                "covers one row, so hidden/(8*atoms) must be a multiple of 64 and "
                f"at most 1024 -- the legal (block, atoms) pairs for this width "
                f"are {fused_block_options(hidden)}"
            )
        live_bytes = int(inp.numel()) * 2
        if live_bytes > 0xFFFFFFFF:
            raise ValueError("payload must not exceed the 4 GiB buffer window")
        if live_bytes > PAD_MASK_MAX_BYTES and self.pads_hidden(hidden) != hidden:
            raise ValueError(
                f"a padded fused build (hidden={hidden} runs at "
                f"h_pad={self.pads_hidden(hidden)}) takes payloads of at most "
                f"{PAD_MASK_MAX_BYTES} B; got {live_bytes} B"
            )
        check_fused_aliasing(inp, residual_in, out, residual_out, live_bytes)
        return hidden, live_bytes

    def _launch_args(self, eng, spec, ptrs, eps, stream, *, hidden, live_bytes):
        """Kernel arguments. *ptrs* is ``(inp, out, residual_in, residual_out,
        weight)`` as raw addresses."""
        inp_ptr, out_ptr, res_in_ptr, res_out_ptr, w_ptr = ptrs
        num_tiles, grid_x = self._tiles_and_grid(spec, hidden, live_bytes)
        if stream is None:
            stream = Stream(torch.cuda.current_stream(self._device_index))
        elif not isinstance(stream, Stream):
            stream = Stream(stream)
        return (
            Int32(self.rank),
            Int64(live_bytes),
            Int32(num_tiles),
            Int64(inp_ptr),
            Int64(out_ptr),
            Int64(int(eng._gpu_peer_ptrs)),
            Int64(int(eng._colors)),
            Int32(grid_x),
            Int64(res_in_ptr),
            Int64(res_out_ptr),
            Int64(w_ptr),
            Float32(float(eps)),
            Int64(int(eng._xchg)),
            *_NO_EXT,
            stream,
        )

    @staticmethod
    def _tiles_and_grid(spec, hidden: int, live_bytes: int) -> tuple[int, int]:
        """``(num_tiles, grid_x)`` for a launch.

        A split build views the ``(M, hidden)`` operands as ``(M*split,
        hidden/split)``, so it has ``split`` tiles per token, and launches whole
        row groups: a group whose workgroups were not all launched would wait
        forever on the missing ones' contributions.
        """
        split = int(spec.get("split", 1))
        tokens = live_bytes // (int(hidden) * 2)
        grid_x = max(1, min(tokens, spec["grid"] // split)) * split
        assert grid_x % split == 0 and grid_x <= spec["grid"], (grid_x, split)
        return tokens * split, grid_x

    def _launch(
        self,
        inp,
        residual_in,
        weight,
        eps,
        out,
        residual_out,
        stream,
        *,
        hidden,
        live_bytes,
    ):
        eng, spec = self._by_cfg[self._pick_cfg(hidden, live_bytes)]
        ptrs = tuple(
            int(t.data_ptr()) for t in (inp, out, residual_in, residual_out, weight)
        )
        args = self._launch_args(
            eng, spec, ptrs, eps, stream, hidden=hidden, live_bytes=live_bytes
        )
        check_launch_outside_capture(eng.launch, owner="OneShotAllReduceRMSNorm")
        self._has_launched = True
        with torch.cuda.device(self._device_index):
            _run_compiled(eng.launch, *args)

    def allreduce_rmsnorm(
        self,
        inp,
        residual_in,
        weight,
        eps,
        *,
        out=None,
        residual_out=None,
        stream=None,
    ):
        """``(out, residual_out)``; both are allocated when not supplied."""
        if out is None:
            out = torch.empty_like(inp)
        if residual_out is None:
            residual_out = torch.empty_like(residual_in)
        hidden, live_bytes = self._check(inp, residual_in, weight, out, residual_out)
        if live_bytes == 0:
            # Nothing to reduce. A launch has at least one block, which would
            # run tile 0 of a tensor with no storage.
            return out, residual_out
        if not self.is_beneficial(live_bytes):
            raise ValueError(
                f"OneShotAllReduceRMSNorm got a {live_bytes} B payload, above the "
                f"{self.max_bytes} B ceiling: this schedule pushes the whole payload "
                "to every peer, so its wire volume is (N-1)x the message. Pass "
                "max_bytes to override."
            )
        self._launch(
            inp,
            residual_in,
            weight,
            eps,
            out,
            residual_out,
            stream,
            hidden=hidden,
            live_bytes=live_bytes,
        )
        return out, residual_out

    def cfgs_for(self, hidden: int, lo: int, hi: int) -> list[tuple]:
        """``_by_cfg`` keys at hidden dim a payload of ``lo..hi`` bytes
        (inclusive) can select, in build order. Builds the width if needed."""
        hidden = int(hidden)
        floors = [rung.min_bytes for rung in self._ladder(hidden)]
        picked = {self._pick_cfg(hidden, n) for n in payload_probes(floors, lo, hi)}
        return [key for key in self._by_cfg if key in picked]

    def preload(self, hidden: int, *, payload_range=None) -> None:
        """Build hidden dim and JIT-compile its rung binaries and load them onto
        the device, without launching any of them.

        ``payload_range=(lo, hi)`` takes only the rungs ``allreduce_rmsnorm``
        would run for a payload of ``lo..hi`` bytes (inclusive); ``None`` takes
        every one. The build still covers the whole ladder: a width's engines
        are built together.

        A collective only when hidden dim is not built yet, since building
        exchanges IPC handles, so every rank must call it with the same widths
        in the same order. The compile itself is local. ``FlyDSLAllReduceRMSNorm``
        calls it via ``preload_fly_engines`` to keep the JIT and the module load
        off the first real call, which may be inside a HIP graph capture.
        """
        hidden = int(hidden)
        self._build_hidden(hidden)
        if payload_range is None:
            keys = [key for key in self._by_cfg if key[0] == hidden]
        else:
            keys = self.cfgs_for(hidden, *payload_range)
        with torch.cuda.device(self._device_index):
            for key in keys:
                eng, spec = self._by_cfg[key]
                args = self._launch_args(
                    eng, spec, (0,) * 5, 0.0, None, hidden=hidden, live_bytes=0
                )
                preload_launcher(eng.launch, *args)

    def variant(self, hidden: int, nbytes: int) -> str:
        """``<jit symbol>/g<grid_cap>/x<grid_x>`` for this (hidden, payload)."""
        key = self._pick_cfg(int(hidden), int(nbytes))
        eng, spec = self._by_cfg[key]
        # The symbol names a split build (``_k<split>``); grid_x counts its
        # workgroups, ``split`` per token.
        _tiles, grid_x = self._tiles_and_grid(spec, int(hidden), int(nbytes))
        return f"{kernel_symbol(eng.launch)}/g{key[2]}/x{grid_x}"

    def is_beneficial(self, nbytes: int) -> bool:
        return int(nbytes) <= self.max_bytes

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
            # Destructors must not raise, especially during interpreter shutdown.
            return


# The decode AttnRes read fused into the one-shot all-reduce (Kimi-K3): up to this many tokens, up to this many blocks.
ATTN_RES_MAX_TOKENS = 8
ATTN_RES_MAX_NVB = 8
_ATTN_RES_BLOCK = 128  # threads per workgroup; one 8-element atom per thread, so a tile is 1024 elements


class OneShotAllReduceAttnRes:
    """The decode all-reduce of a TP group followed by the attention-residual read, as one one-shot launch with the
    AttnRes epilogue (``kernels/comm/one_shot_allreduce_attn_res.py``).

    ``__call__(inp, residual, bank, nvb, cw, ow)`` takes this rank's partial ``inp`` [M, H] bf16, the running
    residual [M, H] bf16, the blocks ``bank`` [M, NB, H] bf16 (rows ``0..nvb`` valid), and the fp32 [H] score weight
    ``cw`` and output-norm weight ``ow``. It returns ``(out, prefix)``: the normed read and the new residual
    ``residual + all_reduce(inp)``. Each token row is split over ``H / 1024`` workgroups (a split build).

    It fuses up to ``max_fused_tokens`` tokens (and 1 <= nvb <= 8, H = 1024 x a supported split, gfx950); elsewhere it
    returns None and the caller runs its own all-reduce and read. ``fuses()`` gives the same answer without a call.
    One engine (an IPC inbox: a collective) per nvb: ``specs`` builds the kernels (local), then ``engines`` creates
    them (every rank, outside graph capture, as the warm-up pass does); ``compile_only`` then only compiles (local, so a failing rank can tell its peers before
    any of them waits in the kernel).
    """

    def __init__(
        self,
        *,
        group,
        device,
        rank,
        world_size,
        hidden,
        inbox_memory="auto",
        link=None,
        max_fused_tokens=ATTN_RES_MAX_TOKENS,
    ):
        from aiter.jit.utils.chip_info import get_gfx_runtime

        if not 0 <= int(max_fused_tokens) <= ATTN_RES_MAX_TOKENS:
            raise ValueError(
                f"OneShotAllReduceAttnRes: max_fused_tokens must be in [0, {ATTN_RES_MAX_TOKENS}], "
                f"got {max_fused_tokens}"
            )
        self.group, self.device = group, device
        self.rank, self.world_size, self.hidden = (
            int(rank),
            int(world_size),
            int(hidden),
        )
        self.max_fused_tokens = int(max_fused_tokens)
        self._device_index = _cuda_index(device, owner="OneShotAllReduceAttnRes")
        self.inbox_flags, self.inbox_memory = resolve_inbox_flags(
            inbox_memory, self.world_size, resolve_link(link)
        )
        self.split = self.hidden // (_ATTN_RES_BLOCK * 8)
        # gfx950-only instructions in the epilogue (permlane swaps, 16x16x32 bf16 MFMA)
        self._fused_arch = get_gfx_runtime() == "gfx950"
        self._specs = {}  # nvb -> kernel spec
        self._eng = {}  # nvb -> (engine, spec)

    def fuses(self, num_tokens, nvb):
        """Whether a call with these shapes runs the fused kernel (the same answer on every rank)."""
        return (
            self._fused_arch
            and 1 <= num_tokens <= self.max_fused_tokens
            and 1 <= nvb <= ATTN_RES_MAX_NVB
            and self.hidden == self.split * _ATTN_RES_BLOCK * 8
            and self.split in SUPPORTED_SPLITS
        )

    def _spec(self, nvb):
        """nvb's kernel spec (local: no collective)."""
        if (spec := self._specs.get(nvb)) is None:
            spec = self._specs[nvb] = make_one_shot_allreduce_kernel(
                world_size=self.world_size,
                atoms=1,
                grid=self.max_fused_tokens * self.split,
                inbox_memory=self.inbox_memory,
                fanout="peer",
                rank=self.rank,
                block=_ATTN_RES_BLOCK,
                fusion="attn_res",
                hidden=self.hidden,
                split=self.split,
                nvb=nvb,
            )
        return spec

    def _engine(self, nvb):
        if (got := self._eng.get(nvb)) is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"OneShotAllReduceAttnRes: nvb={nvb} was not warmed up before graph capture"
                )
            spec = self._spec(nvb)
            with torch.cuda.device(self._device_index):
                eng = _StEngine(
                    spec=spec,
                    group=self.group,
                    rank=self.rank,
                    world_size=self.world_size,
                    inbox_flags=self.inbox_flags,
                )
            got = self._eng[nvb] = (eng, spec)
        return got

    def _args(
        self, eng, m, inp, out, prefix, residual, bank, bank_strides, cw, ow, eps
    ):
        score_eps, out_eps = (float(e) for e in eps)
        tiles = m * self.split
        out_eps_bits = (
            int(torch.tensor([out_eps], dtype=torch.float32).view(torch.int32).item())
            & 0xFFFFFFFF
        )
        stride_t, stride_b = bank_strides
        return (
            Int32(self.rank),
            Int64(m * self.hidden * 2),
            Int32(tiles),
            Int64(inp),
            Int64(out),
            Int64(int(eng._gpu_peer_ptrs)),
            Int64(int(eng._colors)),
            Int32(tiles),  # one tile per workgroup
            Int64(residual),
            Int64(prefix),
            Int64(cw),
            Float32(score_eps),
            Int64(int(eng._xchg)),
            Int64(ow),
            Int64(bank),
            Int64((int(stride_t) << 32) | int(stride_b)),
            Int64(out_eps_bits),
            Stream(torch.cuda.current_stream(self._device_index)),
        )

    def specs(self):
        """Build the kernel spec of every nvb (local: a failing rank can tell its peers before any collective)."""
        for nvb in range(1, ATTN_RES_MAX_NVB + 1):
            self._spec(nvb)
        return self

    def engines(self):
        """Create the engine of every nvb (collectives, once, after ``specs`` on every rank). Each engine votes
        its own setup failure, so it raises on every rank together."""
        for nvb in range(1, ATTN_RES_MAX_NVB + 1):
            self._engine(nvb)
        return self

    def compile_only(self, m, nvb, eps=(1e-6, 1e-6)):
        """Compile and load nvb's launch without launching (after ``engines``: local, no collective)."""
        if nvb not in self._eng:
            raise RuntimeError(
                f"OneShotAllReduceAttnRes: engines() first, nvb={nvb} has no engine"
            )
        eng, _ = self._eng[nvb]
        p = int(eng._xchg)
        with torch.cuda.device(self._device_index):
            preload_launcher(
                eng.launch, *self._args(eng, m, p, p, p, p, p, (0, 0), p, p, eps)
            )

    def zeros(self, m, nvb):
        """The inputs of warm(m, nvb): inp / residual, bank and the weights, all zeros."""
        h = self.hidden
        z = torch.zeros((m, h), dtype=torch.bfloat16, device=self.device)
        bank = torch.zeros((m, nvb, h), dtype=torch.bfloat16, device=self.device)
        w = torch.zeros(h, dtype=torch.float32, device=self.device)
        return z, bank, w

    def warm(self, m, nvb, eps=(1e-6, 1e-6), zeros=None):
        """One call on zeros at (m, nvb, eps), after compile_only on every rank. A collective, like every call."""
        z, bank, w = self.zeros(m, nvb) if zeros is None else zeros
        self(z, z, bank, nvb, w, w, *eps)

    def __call__(self, inp, residual, bank, nvb, cw, ow, score_eps=1e-6, out_eps=1e-6):
        m = inp.shape[0]
        if not self.fuses(m, nvb):
            return None
        self._check(inp, residual, bank, nvb, cw, ow)
        eng, _ = self._engine(nvb)
        out2 = torch.empty((2, m, self.hidden), dtype=inp.dtype, device=inp.device)
        args = self._args(
            eng,
            m,
            inp.data_ptr(),
            out2[0].data_ptr(),
            out2[1].data_ptr(),
            residual.data_ptr(),
            bank.data_ptr(),
            (bank.stride(0), bank.stride(1)),
            cw.data_ptr(),
            ow.data_ptr(),
            (score_eps, out_eps),
        )
        with torch.cuda.device(self._device_index):
            _run_compiled(eng.launch, *args)
        return out2[0], out2[1]

    def _check(self, inp, residual, bank, nvb, cw, ow):
        """Host-only metadata checks (graph-safe): the kernel takes raw pointers, so a wrong dtype, layout or
        device would read garbage without an error."""
        m, h = inp.shape[0], self.hidden
        bf16, f32 = torch.bfloat16, torch.float32
        for name, t, dtype, shape in (
            ("inp", inp, bf16, (m, h)),
            ("residual", residual, bf16, (m, h)),
            ("cw", cw, f32, (h,)),
            ("ow", ow, f32, (h,)),
        ):
            if t.dtype != dtype or tuple(t.shape) != shape or not t.is_contiguous():
                raise ValueError(
                    f"OneShotAllReduceAttnRes: {name} must be a contiguous {dtype} tensor of shape {shape}, "
                    f"got {t.dtype} {tuple(t.shape)} contiguous={t.is_contiguous()}"
                )
            if t.device != inp.device:
                raise ValueError(
                    f"OneShotAllReduceAttnRes: {name} is on {t.device}, inp on {inp.device}"
                )
        if (
            bank.dtype != bf16
            or bank.dim() != 3
            or bank.shape[0] < m
            or bank.shape[1] < nvb
            or bank.shape[2] != h
            or bank.stride(2) != 1
            or bank.device != inp.device
        ):
            raise ValueError(
                f"OneShotAllReduceAttnRes: bank must be bf16 [>= {m}, >= {nvb}, {h}] with unit stride on H and on "
                f"{inp.device}, got {bank.dtype} {tuple(bank.shape)} strides {bank.stride()} on {bank.device}"
            )

    def close(self):
        for eng, _ in self._eng.values():
            eng.close()
        self._eng.clear()
