# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Structural checks on the FlyDSL all-reduce dispatch tables.

No GPU required.

Run with ``pytest op_tests/flydsl_tests/test_flydsl_allreduce_policy.py``.
"""

from __future__ import annotations

import dataclasses
import json
import os
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
from aiter.dist.device_communicators.flydsl_backends import (
    FlyDSLAllReduceRMSNorm,
    FlyDSLQuickAllReduce,
)

# The custom all-reduce's own ``is_weak_contiguous`` is strict; the quick-reduce
# one still accepts a transpose of a whole allocation, which is the gap the
# FlyDSL selectors have to close.
from aiter.dist.device_communicators.quick_all_reduce import is_weak_contiguous
from aiter.ops.flydsl import allreduce_policy as P
from aiter.ops.flydsl import comm_collectives_host_shared as H
from aiter.ops.flydsl.allreduce_policy import (
    RING_SUPER_TILES,
    SUPPORTED_ATOMS,
    SUPPORTED_BLOCKS,
    SUPPORTED_SPLITS,
    AllReduceAlgorithm,
    FamilyPolicy,
    Window,
    fused_mesh_st_ladder,
    fused_oneshot_ladder,
    fused_ring_st_ladder,
    mesh_st_ladder,
    oneshot_ladder,
    ring_st_ladder,
)
from aiter.ops.flydsl.comm_collectives_host_shared import eligible_payload_bytes
from aiter.ops.flydsl.one_shot_allreduce import (
    resolve_fused_oneshot_max_bytes,
    resolve_oneshot_max_bytes,
)

WORLDS = P.SUPPORTED_WORLDS
ARCHES = P.SUPPORTED_ARCHS
# Every platform that exists, as ``(link, world_size, arch)``.
CELLS = [
    (link, ws, arch)
    for arch in ARCHES
    for link in P.LINKS
    for ws in WORLDS
    if (arch, link) not in P.NOT_SUPPORTED_PLATFORMS
]
ONESHOT = AllReduceAlgorithm.OneShot
MESH = AllReduceAlgorithm.TwoShotMesh
RING = AllReduceAlgorithm.TwoShotRing
HIER = AllReduceAlgorithm.TwoShotHierarchical


def _row(link, ws, arch):
    return P.family_policy(arch=arch, link=link, world_size=ws)


def test_every_platform_has_one_policy():
    """One row per existing ``(arch, link, world_size)``, and none for a
    platform that does not exist."""
    keys = [(r.arch, r.link, r.world_size) for r in P.FAMILY_POLICIES]
    assert len(keys) == len(set(keys))
    assert sorted(keys) == sorted((a, link, ws) for link, ws, a in CELLS)


def _policy(**windows):
    return FamilyPolicy(arch="gfx950", link="pcie", world_size=4, **windows)


def test_window_bounds():
    w = Window(16, 64)
    assert not w.contains(0) and w.contains(16) and w.contains(48)
    assert not w.contains(64)
    assert Window(16, None).contains(1 << 40)
    assert Window(32, 32).is_empty and not Window(32, 32).contains(32)
    with pytest.raises(ValueError):
        Window(64, 16)
    with pytest.raises(ValueError):
        Window(-16, None)


def test_mesh_and_ring_windows_must_not_overlap():
    with pytest.raises(ValueError, match="overlaps"):
        _policy(oneshot=None, mesh=Window(0, 256), ring=Window(128, None))
    with pytest.raises(ValueError, match="overlaps"):
        # An unbounded window must be the last one.
        _policy(oneshot=None, mesh=Window(0, None), ring=Window(1 << 20, None))
    # Gaps and disabled algorithms are fine.
    p = _policy(oneshot=Window(0, 64), mesh=Window(128, None), ring=Window(5, 5))
    assert p.algorithms(quantized=True) == (ONESHOT, MESH)
    assert p.window(RING, quantized=True) is None
    assert p.select(96, quantized=True) is None


def test_unbounded_one_shot_window():
    """A one-shot that wins at every size, in both modes, is a valid policy."""
    row = _policy(oneshot=Window(0, None), mesh=None, ring=None)
    assert row.select(1 << 30, quantized=True) == ONESHOT
    assert row.select(1 << 30, quantized=False) == ONESHOT


def test_mesh_and_ring_take_precedence_over_the_one_shot():
    """The one-shot window may overlap the quantized windows. With quantization
    on, ``QuickAllReduce`` serves the mesh and the ring first, and ``select``
    follows it. With quantization off, the one-shot serves its whole window."""
    p = _policy(oneshot=Window(0, 1024), mesh=Window(128, 512), ring=Window(512, None))
    assert p.select(64, quantized=True) == ONESHOT
    assert p.select(256, quantized=True) == MESH
    assert p.select(768, quantized=True) == RING
    assert p.select(256, quantized=False) == ONESHOT
    assert p.select(768, quantized=False) == ONESHOT
    assert p.select(2048, quantized=False) is None
    assert p.window(MESH, quantized=False) is None
    assert p.window(ONESHOT, quantized=True) == p.window(ONESHOT, quantized=False)


@pytest.mark.parametrize("cell", CELLS)
def test_quantized_algorithms_cover_the_axis_in_order(cell):
    """With quantization on, the enabled windows read one-shot, mesh, ring in
    payload order."""
    order = _row(*cell).algorithms(quantized=True)
    assert list(order) == [a for a in (ONESHOT, MESH, RING) if a in order]


@pytest.mark.parametrize("cell", CELLS)
def test_dispatch_is_monotone(cell):
    """The algorithm never goes backwards as the payload grows.

    ``fallback`` (``cross_device_reduce``) sits between the one-shot and the
    mesh: where it beats both FlyDSL families, the payload falls through to
    it, and only larger payloads reach the mesh.
    """
    row = _row(*cell)
    order = {ONESHOT: 0, None: 1, MESH: 2, RING: 3}
    for quantized in (False, True):
        first = min(
            (
                w.min
                for a in AllReduceAlgorithm
                if (w := row.window(a, quantized=quantized)) is not None
            ),
            default=0,
        )
        sizes = [1 << k for k in range(4, 33) if 1 << k >= first]
        seen = [order[row.select(n, quantized=quantized)] for n in sizes]
        assert seen == sorted(seen), quantized


@pytest.mark.parametrize("cell", CELLS)
def test_exact_mode_runs_only_the_one_shot(cell):
    row = _row(*cell)
    assert row.algorithms(quantized=False) in ((), (ONESHOT,))


@pytest.mark.parametrize("alg", list(AllReduceAlgorithm))
def test_ladders_match_the_windows(alg):
    """An algorithm has a ladder exactly on the platforms whose policy gives it
    a window. Without one, dispatch would route payloads to an engine that
    cannot be built."""
    windowed = sorted(
        (arch, link, ws)
        for link, ws, arch in CELLS
        if any(
            row.window(alg, quantized=True) is not None
            for row in (
                _row(link, ws, arch),
                _row(link, ws, arch).with_topology(hierarchical=True),
            )
        )
    )
    assert sorted(P.LADDERS[alg]) == windowed


@pytest.mark.parametrize("cell", CELLS)
def test_ladders_are_well_formed(cell):
    """Every ladder starts at 0, ascends, and names values its kernel accepts.

    A ladder that does not start at 0 leaves the smallest payloads with no
    rung; one that is not ascending makes ``select_rung``, which takes the
    *last* rung at or below the payload, select something arbitrary.
    """
    link, ws, arch = cell
    kw = {"world_size": ws, "link": link, "arch": arch}
    # The mesh's legal super-tiles depend on the rung's handshake.
    two_shot = [("mesh", mesh_st_ladder(**kw), None)]
    if _row(*cell).window(RING, quantized=True) is not None:
        two_shot.append(("ring", ring_st_ladder(**kw), RING_SUPER_TILES))
    if _row(*cell).hier is not None:
        hier = P.hier_st_ladder(**kw)
        assert all(isinstance(r, P.HierRung) for r in hier)
        two_shot.append(("hier", hier, P.HIER_SUPER_TILES))
    for name, rungs, valid_st in two_shot:
        assert rungs, name
        assert rungs[0].min_bytes == 0, name
        floors = [r.min_bytes for r in rungs]
        assert floors == sorted(floors), name
        for r in rungs:
            legal = P.mesh_super_tiles(r.handshake) if valid_st is None else valid_st
            assert r.super_tile in legal, (name, r)
            assert r.grid_cap >= 1, (name, r)
            assert r.block in SUPPORTED_BLOCKS, (name, r)
            # Only a Lamport mesh rung builds with non-default knobs.
            if r.knobs != P.DEFAULT_MESH_KNOBS:
                assert name == "mesh" and r.handshake == "lamport", (name, r)
            assert r.handshake in P.HANDSHAKES, (name, r)
        # One FlyQuickAllReduce runs one handshake.
        assert len({r.handshake for r in rungs}) == 1, name

    one = oneshot_ladder(**kw)
    assert one and one[0].min_bytes == 0
    floors = [r.min_bytes for r in one]
    assert floors == sorted(floors)
    for r in one:
        assert r.atoms in SUPPORTED_ATOMS, r
        assert r.grid_cap >= 1, r
        assert r.fanout in ("peer", "atom"), r
        assert r.block in SUPPORTED_BLOCKS, r


def test_ladder_lookup_rejects_unknown_keys():
    """No fallback rungs: an unknown platform raises."""
    for ladder in (oneshot_ladder, mesh_st_ladder, ring_st_ladder):
        with pytest.raises(P.NoPolicyError):
            ladder(world_size=4, link="pcie", arch="gfx942")
        with pytest.raises(ValueError):
            ladder(world_size=4, link="nosuchlink", arch="gfx950")
        with pytest.raises(P.NoPolicyError):
            ladder(world_size=4, link="xgmi", arch="gfx1250")


@pytest.mark.parametrize("cell", CELLS)
def test_oneshot_max_bytes_is_keyed_on_the_fabric(cell):
    """The default ceiling is where the fallback overtakes the one-shot, which
    is a property of the arch and the fabric.
    """
    link, ws, arch = cell
    one = _row(*cell).window(ONESHOT, quantized=False)
    got = resolve_oneshot_max_bytes(world_size=ws, link=link, arch=arch)
    assert got == one.max - 1


def test_oneshot_max_bytes_follows_the_overrides():
    """The standalone default ceiling is the one CustomAllreduce serves."""
    kw = {"world_size": 4, "link": "pcie", "arch": "gfx950"}
    with _env(AITER_FLY_AR_ONESHOT_MAX_BYTES="65536"):
        assert resolve_oneshot_max_bytes(**kw) == 65536 - 1
    # A maximum of 0 disables the one-shot.
    with _env(AITER_FLY_AR_ONESHOT_MAX_BYTES="0"):
        assert resolve_oneshot_max_bytes(**kw) == 0
    # The mesh variables do not move the one-shot window.
    with _env(AITER_FLY_AR_MESH_MIN_BYTES="65536"):
        assert (
            resolve_oneshot_max_bytes(**kw) == _row("pcie", 4, "gfx950").oneshot.max - 1
        )
    # Invalid overrides raise, as they do in the dispatchers.
    with (
        _env(AITER_FLY_AR_MESH_MAX_BYTES="inf"),
        pytest.raises(ValueError, match="overlaps"),
    ):
        resolve_oneshot_max_bytes(**kw)


@pytest.mark.parametrize("cell", CELLS)
def test_ladder_rungs_fall_inside_their_dispatch_window(cell):
    """A rung above its algorithm's window is an engine and an IPC inbox built
    for payloads that can never arrive."""
    link, ws, _arch = cell
    row = _row(*cell)
    one = row.window(ONESHOT, quantized=False)
    kw = {"world_size": ws, "link": link, "arch": _arch}
    for r in oneshot_ladder(**kw)[1:]:
        assert one.contains(r.min_bytes), ("oneshot", cell, r)
    mesh = row.window(MESH, quantized=True)
    if mesh is not None and mesh.max is not None:
        for r in mesh_st_ladder(**kw)[1:]:
            assert r.min_bytes < mesh.max, ("mesh", cell, r)
    # Ring rungs are offsets into an unbounded window, so only the ordering
    # above constrains them.


def _env(**kw):
    return mock.patch.dict(os.environ, {k: v for k, v in kw.items()}, clear=False)


def _resolve(link="pcie", ws=4, arch="gfx950"):
    return P.resolve_family_policy(world_size=ws, arch=arch, link=link)


@pytest.mark.parametrize("ws", WORLDS)
def test_gfx950_xgmi_never_rings(ws):
    """On gfx950/xGMI the ring is disabled, and the payloads between the
    one-shot and the mesh windows go to ``cross_device_reduce``."""
    row = _row("xgmi", ws, "gfx950")
    assert row.window(RING, quantized=True) is None
    one = row.window(ONESHOT, quantized=True)
    mesh = row.window(MESH, quantized=True)
    for k in range(4, 33):
        got = row.select(1 << k, quantized=True)
        assert got != RING
        if one.max <= 1 << k < mesh.min:
            assert got is None


def test_enable_flag_is_opt_in_only():
    with _env(AITER_FLY_AR="1"):
        assert P.enabled() is True
    with _env(AITER_FLY_AR="0"):
        assert P.enabled() is False
    with _env(AITER_FLY_AR=""):
        assert P.enabled() is False
    with _env(AITER_FLY_AR="true"):
        assert P.enabled() is False


def test_no_overrides_is_the_table():
    assert _resolve() == _row("pcie", 4, "gfx950")


def test_window_overrides():
    table = _row("pcie", 4, "gfx950")
    # The ONESHOT variables move the window CustomAllreduce serves, in both
    # modes, and leave the mesh and the ring alone.
    with _env(AITER_FLY_AR_ONESHOT_MAX_BYTES="65536"):
        p = _resolve()
        for quantized in (False, True):
            assert p.window(ONESHOT, quantized=quantized) == Window(0, 65536)
        assert p.window(MESH, quantized=True) == table.mesh
        assert p.window(RING, quantized=True) == table.ring
        # Between the one-shot and the mesh, cross_device_reduce.
        assert p.select(96 << 10, quantized=True) is None
    # A maximum of 0 disables only the one-shot.
    with _env(AITER_FLY_AR_ONESHOT_MAX_BYTES="0"):
        p = _resolve()
        assert p.window(ONESHOT, quantized=False) is None
        assert p.window(MESH, quantized=True) == table.mesh
    # Lowering the mesh floor alone moves the boundary with quantization on.
    with _env(AITER_FLY_AR_MESH_MIN_BYTES="65536"):
        p = _resolve()
        assert p.select(96 << 10, quantized=True) == MESH
        assert p.select(96 << 10, quantized=False) == ONESHOT
    # A minimum alone keeps the table maximum.
    with _env(AITER_FLY_AR_ONESHOT_MIN_BYTES="1024"):
        assert _resolve().oneshot == Window(1024, table.oneshot.max)
    # No upper limit, and a maximum of 0 disables the ring.
    with _env(AITER_FLY_AR_MESH_MAX_BYTES="inf", AITER_FLY_AR_RING_MAX_BYTES="0"):
        p = _resolve()
        assert p.window(MESH, quantized=True).max is None
        assert p.window(RING, quantized=True) is None


def test_link_variable_backs_up_an_unreadable_probe():
    # The KFD probe comes first; the variable is only the backup. When the probe
    # is unreadable the variable decides, and is stripped, lowercased and
    # validated against LINKS.
    probe = "aiter.ops.flydsl.comm_collectives_host_shared.probe_xgmi_peer_links"
    P._probe_link.cache_clear()
    with mock.patch(probe, return_value=None):
        with _env(AITER_FLY_AR_LINK=" PCIe "):
            assert P.detect_link() == "pcie"
        with _env(AITER_FLY_AR_LINK="xgmi"):
            assert P.detect_link() == "xgmi"
            assert P.resolve_link(None) == "xgmi"
        with _env(AITER_FLY_AR_LINK="nvlink"), pytest.raises(ValueError, match="LINK"):
            P.detect_link()
    P._probe_link.cache_clear()


def test_unreadable_topology_needs_the_link_variable():
    env = {k: v for k, v in os.environ.items() if k != "AITER_FLY_AR_LINK"}
    probe = "aiter.ops.flydsl.comm_collectives_host_shared.probe_xgmi_peer_links"
    for found, expected in ((True, "xgmi"), (False, "pcie")):
        P._probe_link.cache_clear()
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch(probe, return_value=found),
        ):
            assert P.detect_link() == expected
    P._probe_link.cache_clear()
    with (
        mock.patch.dict(os.environ, env, clear=True),
        mock.patch(probe, return_value=None),
    ):
        with pytest.raises(ValueError, match="AITER_FLY_AR_LINK"):
            P.detect_link()
        # The variable replaces the probe, so an unreadable topology is fine.
        with _env(AITER_FLY_AR_LINK="xgmi"):
            assert P.detect_link() == "xgmi"
    P._probe_link.cache_clear()


@pytest.mark.parametrize("cell", [("xgmi", ws, "gfx950") for ws in WORLDS])
def test_override_cannot_enable_an_algorithm_without_a_ladder(cell):
    """gfx950/xGMI has no ring, and no ring ladder to build one from. An
    override that would open a ring window is ignored, with a warning."""
    link, ws, _arch = cell
    table = _row(*cell)
    with (
        _env(
            AITER_FLY_AR_MESH_MAX_BYTES=str(512 << 20),
            AITER_FLY_AR_RING_MIN_BYTES=str(512 << 20),
        ),
        mock.patch.object(P.logger, "warning") as warning,
    ):
        p = _resolve(link, ws)
    assert p.window(RING, quantized=True) is None
    assert p.mesh == Window(table.mesh.min, 512 << 20)
    assert p.select(1 << 30, quantized=True) is None
    warning.assert_called_once()
    assert warning.call_args.args[1] == "RING"


def test_mesh_is_the_fallback_of_a_host_that_does_not_split():
    """PCIe TP8 runs the mesh up to the ring unless the host splits into two
    groups, where it runs up to ``hier``. The mesh variables move the mesh
    window on either kind of host, and a mesh floor at or above ``hier``'s
    leaves a split host no mesh."""
    var = "AITER_FLY_AR_MESH_MIN_BYTES"
    flat = _resolve(ws=8)
    assert flat.window(MESH, quantized=True) == Window(96 << 10, 256 << 20)
    assert (
        flat.with_topology(hierarchical=False).select(1 << 20, quantized=True) == MESH
    )
    split = flat.with_topology(hierarchical=True)
    assert split.window(MESH, quantized=True) == Window(96 << 10, 28 << 20)
    assert split.select(27 << 20, quantized=True) == MESH
    assert split.select(28 << 20, quantized=True) == HIER
    with _env(**{var: str(256 << 10)}):
        flat = _resolve(ws=8)
        assert flat.window(MESH, quantized=True) == Window(256 << 10, 256 << 20)
        split = flat.with_topology(hierarchical=True)
        assert split.window(MESH, quantized=True) == Window(256 << 10, 28 << 20)
    with _env(**{var: str(32 << 20)}):
        split = _resolve(ws=8).with_topology(hierarchical=True)
        assert split.window(MESH, quantized=True) is None


def test_split_host_runs_hier_over_the_ring_window():
    """On a split PCIe TP8 host ``hier`` takes the quantized payloads from its
    floor up and the ring does not run, and below it the mesh runs. A bounded
    ``hier`` hands the rest to the ring."""
    flat = _resolve(ws=8)
    split = flat.with_topology(hierarchical=True)
    assert split.window(HIER, quantized=True) == Window(28 << 20, None)
    assert split.window(RING, quantized=True) is None
    assert split.select(1 << 31, quantized=True) == HIER
    assert flat.with_topology(hierarchical=False).window(RING, quantized=True) == (
        Window(256 << 20, None)
    )
    with _env(AITER_FLY_AR_HIER_MAX_BYTES=str(512 << 20)):
        split = _resolve(ws=8).with_topology(hierarchical=True)
        assert split.window(RING, quantized=True) == Window(512 << 20, None)
        assert split.select(512 << 20, quantized=True) == RING
        assert split.select(511 << 20, quantized=True) == HIER


def test_equal_bounds_disable():
    with _env(
        AITER_FLY_AR_RING_MIN_BYTES=str(1 << 30),
        AITER_FLY_AR_RING_MAX_BYTES=str(1 << 30),
    ):
        assert _resolve(ws=8).window(RING, quantized=True) is None


def test_ignored_overrides():
    table = _resolve()
    for value in ("-1", "", "lots", "-7"):
        with _env(AITER_FLY_AR_MESH_MIN_BYTES=value):
            assert _resolve() == table, value
    # A minimum cannot be unbounded.
    with _env(AITER_FLY_AR_MESH_MIN_BYTES="inf"):
        assert _resolve() == table


def test_overlapping_overrides_raise():
    # Raising the mesh ceiling without moving the ring floor.
    with (
        _env(AITER_FLY_AR_MESH_MAX_BYTES=str(512 << 20)),
        pytest.raises(ValueError, match="overlaps"),
    ):
        _resolve()
    # Raising the one-shot ceiling into the mesh window is fine.
    with _env(AITER_FLY_AR_ONESHOT_MAX_BYTES=str(64 << 20)):
        assert _resolve().select(32 << 20, quantized=True) == RING
    # A mesh floor above the mesh ceiling.
    with _env(AITER_FLY_AR_MESH_MIN_BYTES=str(1 << 30)), pytest.raises(ValueError):
        _resolve()


def test_resolve_rejects_unknown_keys():
    with pytest.raises(ValueError):
        _resolve(link="infiniband")
    with pytest.raises(ValueError):
        _resolve(ws=3)
    with pytest.raises(P.NoPolicyError):
        _resolve(link="pcie", arch="gfx942")


@pytest.mark.parametrize("ws", WORLDS)
def test_default_codecs(ws):
    """The ring's reduce-scatter lap is INT6 from ``RS_INT6_MIN_WORLD``; the
    mesh, which has no INT6 path, stays INT4 on both laps."""
    rs = "int6" if ws >= P.RS_INT6_MIN_WORLD else "int4"
    assert P.default_codecs("ring", ws) == (rs, "int4")
    assert P.default_codecs("mesh", ws) == ("int4", "int4")
    for algorithm, (rs_codecs, ag_codecs) in (
        ("mesh", (P.MESH_CODECS, P.MESH_CODECS)),
        ("ring", (P.RS_CODECS, P.AG_CODECS)),
    ):
        got_rs, got_ag = P.default_codecs(algorithm, ws)
        assert got_rs in rs_codecs and got_ag in ag_codecs


def test_hier_rungs_name_their_local_schedules():
    """A ``HierRung`` runs the mesh on both local laps unless it names the
    ring, and its schedules are part of the engine key, so two rungs that
    differ only there build two engines."""
    rung = P.HierRung(min_bytes=0, super_tile=8, grid_cap=128, block=512)
    assert (rung.local_rs, rung.local_ag) == ("mesh", "mesh")
    assert rung.engine_key == (8, 512, "mesh", "mesh", None, None, None)
    ring = dataclasses.replace(rung, local_rs="ring", local_ag="ring", x_codec="int5")
    assert ring.engine_key == (8, 512, "ring", "ring", None, "int5", None)
    assert P.TwoShotRung(0, 8, 128, 512).engine_key == (8, 512, P.DEFAULT_MESH_KNOBS)
    # A tuned mesh rung never shares an engine with a default one.
    on = P.MeshKnobs(stripe="full")
    tuned = P.TwoShotRung(0, 8, 128, 512, handshake="lamport", knobs=on)
    assert tuned.engine_key == (8, 512, on)
    with pytest.raises(ValueError, match="local_rs"):
        P.HierRung(0, 8, 128, 512, local_rs="tree")
    with pytest.raises(ValueError, match="local_ag"):
        P.HierRung(0, 8, 128, 512, local_ag="tree")
    with pytest.raises(ValueError, match="rs_codec"):
        P.HierRung(0, 8, 128, 512, rs_codec="int3")


def test_hier_engines_resolve_their_rungs():
    """The host turns any rung into a ``HierRung`` and pins the requested
    local schedules on it, keeping its codecs. An engine's codecs are the
    caller's, else the rung's, else ``HIER_X_CODEC`` on the exchange and that
    of a TP``G`` schedule like its own on a local lap."""
    from aiter.ops.flydsl.quick_allreduce import _as_hier_rung, _hier_codecs

    plain = P.TwoShotRung(0, 8, 128, 512)
    assert _as_hier_rung(plain, None, None) == P.HierRung(0, 8, 128, 512)
    ring_rs = P.HierRung(0, 8, 128, 512, local_rs="ring", rs_codec="int5")
    pinned = _as_hier_rung(ring_rs, None, "ring")
    assert (pinned.local_rs, pinned.local_ag, pinned.rs_codec) == (
        "ring",
        "ring",
        "int5",
    )
    assert _as_hier_rung(ring_rs, "mesh", None).local_rs == "mesh"
    none = (None, None, None)
    x = P.HIER_X_CODEC
    mesh = P.HierRung(0, 8, 128, 512)
    ring = dataclasses.replace(mesh, local_rs="ring", local_ag="ring")
    assert _hier_codecs(none, mesh, 4) == ("int4", x, "int4")
    assert _hier_codecs(none, ring, 4) == ("int6", x, "int4")
    assert _hier_codecs(none, ring, 2) == ("int4", x, "int4")
    assert _hier_codecs(none, ring_rs, 4) == ("int5", x, "int4")
    assert _hier_codecs(("fp16", "fp16", None), ring_rs, 4) == ("fp16", "fp16", "int4")


def test_hier_lds_follows_the_local_schedules():
    """A mesh lap stages ``G - 1`` destinations, a ring hop and the exchange
    one. Block 512, G = 4: two rank-tiles per destination, INT4 576 i32,
    INT6 832 i32."""
    from aiter.ops.flydsl.kernels.comm.quick_allreduce_hier import (
        hier_fanout_quads,
        hier_lds_bytes,
    )

    assert hier_lds_bytes(512, 4, "int4", "int6", "int4") == 4 * 3 * 2 * 576
    assert hier_lds_bytes(512, 4, "int6", "int6", "int4", "ring", "ring") == (
        4 * 2 * 832
    )
    assert hier_lds_bytes(512, 4, "int6", "int6", "int4", "ring", "mesh") == (
        4 * 3 * 2 * 576
    )
    # Only a mesh lap needs a quad per (destination, sector) of a stripe.
    assert hier_fanout_quads(512, 4, ()) == (128, 0)
    assert hier_fanout_quads(512, 4, ("int4",)) == (128, 3 * 8)


def test_default_inbox_memory():
    """Uncached on xGMI and at TP2, fine-grained on PCIe above TP2."""
    for ws in WORLDS:
        assert P.default_inbox_memory(ws, "xgmi") == "uncached"
        assert P.default_inbox_memory(ws, "pcie") == (
            "uncached" if ws == 2 else "finegrained"
        )
    assert set(P.INBOX_MEMORY_MODES) - {"auto"} == {"uncached", "finegrained"}


@pytest.mark.parametrize("cell", CELLS)
@pytest.mark.parametrize("fused", (False, True))
def test_quantized_floor_is_where_quantization_starts(cell, fused):
    """A mesh or ring host refuses what the policy would not quantize, and
    accepts everything it would."""
    link, ws, arch = cell
    row = (P.fused_family_policy if fused else P.family_policy)(
        arch=arch, link=link, world_size=ws
    )
    floor = P.quantized_floor(world_size=ws, link=link, arch=arch, fused=fused)
    quantized = [
        w for alg in (MESH, RING) if (w := row.window(alg, quantized=True)) is not None
    ]
    if not quantized:
        assert floor == 0
        return
    assert row.select(floor, quantized=True) in (MESH, RING)
    if floor > 0:
        assert row.select(floor - 1, quantized=True) not in (MESH, RING)


def test_quantized_floor_follows_the_overrides():
    kw = {"world_size": 4, "link": "pcie", "arch": "gfx950"}
    fused = P.quantized_floor(fused=True, **kw)
    with _env(AITER_FLY_AR_MESH_MIN_BYTES=str(256 << 10)):
        assert P.quantized_floor(**kw) == 256 << 10
        # The plain variable leaves the fused floor alone.
        assert P.quantized_floor(fused=True, **kw) == fused
    with _env(AITER_FLY_AR_FUSED_MESH_MIN_BYTES=str(512 << 10)):
        assert P.quantized_floor(fused=True, **kw) == 512 << 10
    with _env(AITER_FLY_AR_MESH_MAX_BYTES="0", AITER_FLY_AR_RING_MAX_BYTES="0"):
        assert P.quantized_floor(**kw) == 0


def _full_storage_transpose(nbytes: int) -> torch.Tensor:
    """A bf16 view that is weakly but not strictly contiguous.

    The transpose of a whole contiguous allocation covers its storage exactly,
    so quick-reduce's ``is_weak_contiguous`` accepts it while
    ``Tensor.is_contiguous()`` does not -- the gap the FlyDSL selectors have to
    close.
    """
    cols = 64
    rows = nbytes // (cols * 2)
    t = torch.zeros(rows, cols, dtype=torch.bfloat16).t()
    assert not t.is_contiguous() and is_weak_contiguous(t)
    return t


def test_selectors_reject_non_contiguous():
    """Both FlyDSL selectors decline a weakly-contiguous view.

    ``QuickAllReduce`` admits weakly-contiguous tensors, but both FlyDSL
    engines require strict contiguity and raise otherwise. Once dispatch has
    picked FlyDSL the exception replaces the fallback, so the selectors must
    decline these tensors themselves. ``CustomAllreduce`` now admits only
    strictly contiguous tensors, so its selector is checked as a guard: the
    one-shot must not rely on the caller's check. Each selector is run against a stand-in
    ``self`` (the fields it reads), so no process group or GPU is needed. The
    contiguous copy of the same payload is accepted, which shows the refusal
    comes from contiguity rather than from size, dtype or alignment.
    """
    policy = _row("pcie", 4, "gfx950")
    qr = SimpleNamespace(
        disabled=False,
        policy=policy,
        engines={MESH: object(), RING: object()},
        device=torch.device("cpu"),
    )
    qr.select = lambda nbytes: FlyDSLQuickAllReduce.select(qr, nbytes)
    t = _full_storage_transpose(policy.window(MESH, quantized=True).min + (64 << 10))
    assert FlyDSLQuickAllReduce.should_fly_ar(qr, t.contiguous())
    assert not FlyDSLQuickAllReduce.should_fly_ar(qr, t)

    one = policy.window(ONESHOT, quantized=False)
    ca = SimpleNamespace(
        _fly_oneshot=object(), _fly_window=one, device=torch.device("cpu")
    )
    t = _full_storage_transpose(max(one.min, 1 << 12))
    assert CustomAllreduce._should_fly_oneshot(ca, t.contiguous(), True, False)
    assert not CustomAllreduce._should_fly_oneshot(ca, t, True, False)


def test_quick_allreduce_int4_alias_matches_old_vllm_usage():
    """vLLM builds ``QuickAllReduceInt4`` with no ``algorithm`` and calls
    ``compile`` on it. The old class had no payload floor, so neither has the
    alias by default."""
    from aiter.ops.flydsl import FlyQuickAllReduce, QuickAllReduceInt4

    assert issubclass(QuickAllReduceInt4, FlyQuickAllReduce)
    seen = {}

    def fake_init(self, **kwargs):
        seen.update(kwargs)

    with mock.patch.object(FlyQuickAllReduce, "__init__", fake_init):
        QuickAllReduceInt4(group="g", device="d", rank=1, world_size=2)
        assert seen == {
            "group": "g",
            "device": "d",
            "rank": 1,
            "world_size": 2,
            "algorithm": "mesh",
            "min_bytes": 0,
        }
        QuickAllReduceInt4(
            group="g", device="d", rank=1, world_size=2, algorithm="ring"
        )
        assert seen["algorithm"] == "ring"
        QuickAllReduceInt4(group="g", device="d", rank=1, world_size=2, min_bytes=None)
        assert seen["min_bytes"] is None

        calls = []
        with mock.patch.object(
            FlyQuickAllReduce, "preload", lambda self: calls.append(self)
        ):
            eng = QuickAllReduceInt4(group="g", device="d", rank=0, world_size=2)
            eng.compile(object(), object())
        assert calls == [eng]


def test_eligible_payload_bytes():
    """The size of an input ``check_payload`` accepts, and None for each input
    it rejects, without raising."""
    cpu = torch.device("cpu")
    x = torch.zeros(1024, dtype=torch.bfloat16)
    assert eligible_payload_bytes(x, device=cpu) == 2048
    assert eligible_payload_bytes(x[:0], device=cpu) == 0
    rejected = {
        "not a tensor": [0.0] * 8,
        "fp16": x.half(),
        "other device": x.to("meta"),
        "non-contiguous": x.view(32, 32).t(),
        "misaligned address": x[1:9],
        "size not a multiple of 16 B": x[:7],
    }
    for name, inp in rejected.items():
        assert eligible_payload_bytes(inp, device=cpu) is None, name
    with mock.patch.object(H, "MAX_PAYLOAD_BYTES", 1024):
        assert eligible_payload_bytes(x, device=cpu) is None, "too large"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


# Fused all-reduce + RMSNorm
# ==========================
#
# The fused kernels have tables of their own, read by the same ``FamilyPolicy``
# and ``select_rung`` machinery. ``AITER_QUICK_REDUCE_QUANTIZATION=INT4`` opens
# the quantized windows, and the overrides carry a ``FUSED`` infix.


def _fused_row(link, ws, arch):
    return P.fused_family_policy(arch=arch, link=link, world_size=ws)


def _resolve_fused(link="pcie", ws=4, arch="gfx950"):
    return P.resolve_fused_policy(world_size=ws, arch=arch, link=link)


def test_every_platform_has_one_fused_policy():
    keys = sorted((r.arch, r.link, r.world_size) for r in P.FUSED_FAMILY_POLICIES)
    assert keys == sorted((a, link, ws) for link, ws, a in CELLS)


def test_every_platform_has_one_fused_ladder_per_algorithm():
    """A default ladder per platform and algorithm, and per-width ladders only
    for platforms that exist."""
    keys = sorted((a, link, ws) for link, ws, a in CELLS)
    for table in (
        P.FUSED_ONESHOT_LADDER,
        P.FUSED_MESH_ST_LADDER,
        P.FUSED_RING_ST_LADDER,
    ):
        assert sorted(k[:3] for k in table if k[3] is None) == keys
        assert {k[:3] for k in table} <= set(keys)


def _widths(link, ws, arch):
    """``None`` (the default ladder) and every width with a ladder of its own."""
    return (None, *P.fused_ladder_hiddens(world_size=ws, link=link, arch=arch))


@pytest.mark.parametrize("cell", CELLS)
def test_fused_rungs_sharing_an_engine_state_the_cap_that_runs(cell):
    """Rungs with one engine key share one engine, built at the first such
    rung's ``grid_cap``; a later rung must state that cap, not another."""
    link, ws, arch = cell
    for ladder in (fused_mesh_st_ladder, fused_ring_st_ladder):
        for hidden in _widths(link, ws, arch):
            caps = {}
            for rung in ladder(world_size=ws, link=link, arch=arch, hidden=hidden):
                key = (rung.super_tile, rung.low_latency, rung.knobs)
                first = caps.setdefault(key, rung.grid_cap)
                assert rung.grid_cap == first, (ladder.__name__, hidden, rung)


@pytest.mark.parametrize("cell", CELLS)
def test_fused_disabled_ring_is_reachable_by_env_override(cell):
    """A fused family whose default window is empty keeps its ladder because
    the window variables can enable it: the ring is off by default on xGMI and
    at PCIe TP8, and ``AITER_FLY_AR_FUSED_MESH_MAX_BYTES`` plus
    ``AITER_FLY_AR_FUSED_RING_MIN_BYTES`` turn it on. The ladder it then uses is
    the table's, so the table must be well formed."""
    link, ws, arch = cell
    row = _fused_row(*cell)
    if row.ring is not None and not row.ring.is_empty:
        pytest.skip("the ring is on by default here")
    boundary = 4 * max(row.mesh.min, 1 << 20)
    env = {
        f"{P.FUSED_ENV_PREFIX}_MESH_MAX_BYTES": str(boundary),
        f"{P.FUSED_ENV_PREFIX}_RING_MIN_BYTES": str(boundary),
    }
    with mock.patch.dict(os.environ, env):
        forced = P.resolve_fused_policy(world_size=ws, link=link, arch=arch)
    assert forced.select(2 * boundary, quantized=True) == RING
    rungs = fused_ring_st_ladder(world_size=ws, link=link, arch=arch)
    assert rungs and rungs[0].min_bytes == 0


@pytest.mark.parametrize("cell", CELLS)
def test_fused_dispatch_is_monotone(cell):
    row = _fused_row(*cell)
    order = {ONESHOT: 0, None: 1, MESH: 2, RING: 3}
    for quantized in (False, True):
        sizes = [1 << k for k in range(4, 33)]
        seen = [order[row.select(n, quantized=quantized)] for n in sizes]
        # Past the last window everything falls back, so drop the tail.
        while seen and seen[-1] == order[None]:
            seen.pop()
        assert seen == sorted(seen), quantized


@pytest.mark.parametrize("cell", CELLS)
def test_fused_unquantized_runs_only_the_one_shot(cell):
    assert _fused_row(*cell).algorithms(quantized=False) == (ONESHOT,)


@pytest.mark.parametrize("cell", CELLS)
def test_fused_quantized_reaches_past_the_one_shot(cell):
    """Quantization pays above the one-shot on every platform, so there is
    always a quantized window, and it is unbounded above."""
    row = _fused_row(*cell)
    algs = row.algorithms(quantized=True)
    assert algs[0] == ONESHOT and len(algs) >= 2, algs
    assert row.window(algs[-1], quantized=True).max is None


@pytest.mark.parametrize("cell", CELLS)
def test_fused_ladders_are_well_formed(cell):
    """The fused ladders obey the rules of the plain ones, with no ``block``:
    a fused build sizes its workgroup to the token row."""
    link, ws, arch = cell
    for hidden in _widths(*cell):
        kw = {"world_size": ws, "link": link, "arch": arch, "hidden": hidden}
        for name, rungs, valid_st in (
            ("mesh", fused_mesh_st_ladder(**kw), None),
            ("ring", fused_ring_st_ladder(**kw), RING_SUPER_TILES),
        ):
            assert rungs and rungs[0].min_bytes == 0, (name, hidden)
            floors = [r.min_bytes for r in rungs]
            assert floors == sorted(floors), (name, hidden)
            for r in rungs:
                legal = (
                    P.mesh_super_tiles(r.handshake) if valid_st is None else valid_st
                )
                assert r.super_tile in legal, (name, hidden, r)
                assert r.grid_cap >= 1, (name, hidden, r)
                assert r.handshake in P.HANDSHAKES, (name, hidden, r)
            # One engine set per width runs one handshake.
            assert len({r.handshake for r in rungs}) == 1, (name, hidden)

        one = fused_oneshot_ladder(**kw)
        assert one and one[0].min_bytes == 0, hidden
        floors = [r.min_bytes for r in one]
        assert floors == sorted(floors), hidden
        for r in one:
            assert r.atoms in SUPPORTED_ATOMS, (hidden, r)
            assert r.grid_cap >= 1, (hidden, r)
            assert r.fanout in ("peer", "atom"), (hidden, r)
            assert r.split in SUPPORTED_SPLITS, (hidden, r)


@pytest.mark.parametrize("cell", CELLS)
def test_fused_default_oneshot_ladder_does_not_split(cell):
    """The default one-shot ladder runs at every width, so even with
    ``AITER_FLY_AR_FUSED_SPLIT=1`` it keeps one workgroup per row."""
    link, ws, arch = cell
    with _env(**{P.FUSED_SPLIT_ENV: "1"}):
        rungs = fused_oneshot_ladder(world_size=ws, link=link, arch=arch)
    assert all(r.split == 1 for r in rungs), rungs


@pytest.mark.parametrize("cell", CELLS)
def test_fused_width_without_a_ladder_runs_the_default(cell):
    """A width with no entry of its own, or no width at all, resolves to the
    platform's default ladder and ``atoms_per_row``; a width with an entry to
    that entry."""
    link, ws, arch = cell
    kw = {"world_size": ws, "link": link, "arch": arch}
    widths = P.fused_ladder_hiddens(**kw)
    unknown = max((*widths, 0)) + 1024
    for lookup, table in (
        (fused_oneshot_ladder, P.FUSED_ONESHOT_LADDER),
        (fused_mesh_st_ladder, P.FUSED_MESH_ST_LADDER),
        (fused_ring_st_ladder, P.FUSED_RING_ST_LADDER),
    ):
        default = lookup(**kw)
        assert lookup(**kw, hidden=unknown) == default
        for h in widths:
            own = table.get((arch, link, ws, h))
            if own is None:
                assert lookup(**kw, hidden=h) == default
            elif lookup is not fused_oneshot_ladder:
                assert lookup(**kw, hidden=h) == own
    for alg in P.FUSED_QR_ALGORITHMS:
        default = P.fused_qr_row_atoms(**kw, algorithm=alg)
        assert default == P.FUSED_QR_ROW_ATOMS.get((arch, link, ws, alg, None))
        assert P.fused_qr_row_atoms(**kw, algorithm=alg, hidden=unknown) == default


def test_fused_oneshot_split_is_opt_in():
    """Without ``AITER_FLY_AR_FUSED_SPLIT=1`` every fused one-shot rung is
    unsplit and otherwise the table's rung; with it, the table's splits."""
    for link, ws, arch in CELLS:
        for hidden in _widths(link, ws, arch):
            kw = {"world_size": ws, "link": link, "arch": arch, "hidden": hidden}
            # A width with a mesh/ring ladder only runs the default one-shot.
            table = P.FUSED_ONESHOT_LADDER.get(
                (arch, link, ws, hidden), P.FUSED_ONESHOT_LADDER[(arch, link, ws, None)]
            )
            with mock.patch.dict(os.environ):
                os.environ.pop(P.FUSED_SPLIT_ENV, None)
                off = P.fused_oneshot_ladder(**kw)
                os.environ[P.FUSED_SPLIT_ENV] = "0"
                assert P.fused_oneshot_ladder(**kw) == off
                os.environ[P.FUSED_SPLIT_ENV] = "1"
                on = P.fused_oneshot_ladder(**kw)
            assert on == table
            assert all(r.split == 1 for r in off)
            assert off == tuple(dataclasses.replace(r, split=1) for r in table)


def test_fused_row_atoms_divide_the_chunk():
    """Every ``FUSED_QR_ROW_ATOMS`` entry divides what its schedule normalizes
    at once -- a ring row a rank's reduce-scatter chunk, ``8 // world_size``
    atoms, a mesh row the gathered tile's 8 -- and names a platform that
    exists."""
    platforms = {(a, link, ws) for link, ws, a in CELLS}
    for (arch, link, ws, algorithm, _h), atoms in P.FUSED_QR_ROW_ATOMS.items():
        assert (arch, link, ws) in platforms, (arch, link, ws)
        assert algorithm in ("mesh", "ring"), algorithm
        span = 8 if algorithm == "mesh" else 8 // ws
        if atoms is not None:
            assert atoms >= 1 and span % atoms == 0, (arch, link, ws, atoms)


def test_fused_ladder_lookup_rejects_unknown_keys():
    for ladder in (fused_oneshot_ladder, fused_mesh_st_ladder, fused_ring_st_ladder):
        with pytest.raises(P.NoPolicyError):
            ladder(world_size=4, link="pcie", arch="gfx942")
        with pytest.raises(ValueError):
            ladder(world_size=4, link="nosuchlink", arch="gfx950")


# The fused ladder file
# ---------------------


def _oneshot_rung(min_bytes, split=1):
    return {
        "min_bytes": min_bytes,
        "atoms": 1,
        "grid_cap": 128,
        "fanout": "peer",
        "split": split,
    }


def _ladder_doc():
    """A one-platform ladder file: per-width entries for the one-shot (7168)
    and the mesh (4096), none for the ring."""
    plat = {
        "arch": "gfx950",
        "link": "pcie",
        "world_size": 4,
        "_comment": "comments are ignored",
        "oneshot": {
            "default": {"rungs": [_oneshot_rung(0)]},
            "hidden": {
                "7168": {"rungs": [_oneshot_rung(0, split=7), _oneshot_rung("48 KiB")]}
            },
        },
        "mesh": {
            "default": {
                "atoms_per_row": 2,
                "rungs": [
                    {"min_bytes": 0, "super_tile": 1, "grid_cap": 32},
                    {"min_bytes": "1 MiB", "super_tile": 8, "grid_cap": 128},
                ],
            },
            "hidden": {
                "4096": {"rungs": [{"min_bytes": 0, "super_tile": 8, "grid_cap": 64}]}
            },
        },
        "ring": {
            "default": {"rungs": [{"min_bytes": 0, "super_tile": 16, "grid_cap": 128}]}
        },
    }
    return {"schema_version": P.FUSED_LADDERS_SCHEMA_VERSION, "platforms": [plat]}


def _write_ladders(tmp_path, doc) -> str:
    path = tmp_path / "ladders.json"
    path.write_text(doc if isinstance(doc, str) else json.dumps(doc))
    return str(path)


def test_fused_ladder_file_reads_what_it_says(tmp_path):
    got = P.load_fused_ladders(_write_ladders(tmp_path, _ladder_doc()))
    cell = ("gfx950", "pcie", 4)
    assert got.oneshot[(*cell, 7168)] == (
        P.FusedOneShotRung(min_bytes=0, atoms=1, grid_cap=128, fanout="peer", split=7),
        P.FusedOneShotRung(
            min_bytes=48 * P.KiB, atoms=1, grid_cap=128, fanout="peer", split=1
        ),
    )
    assert got.mesh[(*cell, None)][1] == P.FusedTwoShotRung(
        min_bytes=P.MiB, super_tile=8, grid_cap=128
    )
    assert sorted(got.oneshot, key=str) == [(*cell, 7168), (*cell, None)]
    assert sorted(got.mesh, key=str) == [(*cell, 4096), (*cell, None)]
    assert list(got.ring) == [(*cell, None)]
    assert got.row_atoms == {(*cell, "mesh", None): 2}


def test_fused_lookups_read_the_file(tmp_path):
    """The lookups take a width's own ladder where it has one and the default
    elsewhere; a width's entry without ``atoms_per_row`` takes the default's."""
    got = P.load_fused_ladders(_write_ladders(tmp_path, _ladder_doc()))
    kw = {"world_size": 4, "link": "pcie", "arch": "gfx950"}
    with (
        mock.patch.multiple(
            P,
            FUSED_ONESHOT_LADDER=got.oneshot,
            FUSED_MESH_ST_LADDER=got.mesh,
            FUSED_RING_ST_LADDER=got.ring,
            FUSED_QR_ROW_ATOMS=got.row_atoms,
        ),
        _env(**{P.FUSED_SPLIT_ENV: "1"}),
    ):
        assert fused_oneshot_ladder(**kw, hidden=7168)[0].split == 7
        assert fused_oneshot_ladder(**kw, hidden=4096) == fused_oneshot_ladder(**kw)
        assert fused_mesh_st_ladder(**kw, hidden=4096)[0].super_tile == 8
        assert fused_mesh_st_ladder(**kw, hidden=7168) == fused_mesh_st_ladder(**kw)
        assert P.fused_qr_row_atoms(**kw, algorithm="mesh", hidden=4096) == 2
        assert P.fused_qr_row_atoms(**kw, algorithm="ring", hidden=4096) is None
        assert P.fused_ladder_hiddens(**kw) == (4096, 7168)
        assert [h for h, *_ in P.fused_platform_ladders(**kw)] == [None, 4096, 7168]
        with pytest.raises(P.NoPolicyError):
            fused_oneshot_ladder(world_size=8, link="pcie", arch="gfx950", hidden=7168)


def _set(path, value):
    """Set the entry at *path* (keys and indices into the platform) to
    *value*, or delete it when *value* is ``_DROP``."""

    def edit(plat):
        *head, last = path
        node = plat
        for key in head:
            node = node[key]
        if value is _DROP:
            del node[last]
        else:
            node[last] = value

    return edit


_DROP = object()
_D1 = ("oneshot", "default", "rungs", 0)
_MESH = ("mesh", "default")


@pytest.mark.parametrize(
    "edit, match",
    [
        (_set((*_D1, "split"), 7), "does not split"),
        (_set((*_MESH, "rungs", 0, "min_bytes"), 64), "start at 0"),
        (_set((*_MESH, "rungs", 1, "min_bytes"), 0), "increase"),
        (_set((*_MESH, "rungs", 0, "super_tile"), 16), "super_tile"),
        (_set(("ring", "default", "rungs", 0, "super_tile"), 2), "super_tile"),
        (_set(("ring", "default", "rungs", 0, "block"), 256), "unknown"),
        (_set(("ring", "default", "rungs", 0, "grid_cap"), _DROP), "missing"),
        (_set(("ring", "default", "rungs", 0, "grid_cap"), 0), "grid_cap"),
        (_set(("ring", "default", "rungs", 0, "handshake"), "ll"), "handshake"),
        (_set(("oneshot", "hidden", "7168", "rungs", 0, "split"), 3), "split"),
        (_set((*_D1, "atoms"), 3), "atoms"),
        (_set((*_D1, "fanout"), "ring"), "fanout"),
        (_set((*_D1, "min_bytes"), "0 KB"), "KiB"),
        (_set((*_MESH, "atoms_per_row"), 3), "atoms_per_row"),
        # TP4: a ring row must fit a rank's 2-atom chunk; the mesh's need not.
        (_set(("ring", "default", "atoms_per_row"), 4), "atoms_per_row"),
        (_set(("oneshot", "default", "atoms_per_row"), 1), "unknown"),
        (_set(("oneshot", "hidden", "07168"), {"rungs": [_oneshot_rung(0)]}), "width"),
        (_set(("oneshot", "hidden", "-1"), {"rungs": [_oneshot_rung(0)]}), "width"),
        (_set(("ring", "default", "rungs"), []), "non-empty"),
        (_set(("ring",), _DROP), "missing"),
        (_set(("link",), "nvlink"), "link"),
        (_set(("arch",), "gfx942"), "PCIe"),
    ],
)
def test_fused_ladder_file_rejects(tmp_path, edit, match):
    doc = _ladder_doc()
    edit(doc["platforms"][0])
    with pytest.raises(ValueError, match=match):
        P.load_fused_ladders(_write_ladders(tmp_path, doc))


def test_fused_ladder_file_rejects_a_mixed_handshake_ladder(tmp_path):
    """One engine set serves a width's ladder, so its rungs name one handshake;
    the loader says so up front, not at the first launch."""
    doc = _ladder_doc()
    plat = doc["platforms"][0]
    for edit in (
        _set((*_MESH, "rungs", 0, "super_tile"), 1),
        _set((*_MESH, "rungs", 1, "super_tile"), 1),
        _set((*_MESH, "rungs", 1, "handshake"), "lamport"),
    ):
        edit(plat)
    with pytest.raises(ValueError, match="one handshake"):
        P.load_fused_ladders(_write_ladders(tmp_path, doc))


@pytest.mark.parametrize("apr", [4, 8])
def test_fused_ladder_file_takes_wide_mesh_rows(tmp_path, apr):
    """A mesh row may span several ranks' chunks (up to the tile's 8 atoms);
    at TP4 a chunk is 2 atoms, so these are wider than a ring row could be."""
    doc = _ladder_doc()
    _set((*_MESH, "atoms_per_row"), apr)(doc["platforms"][0])
    got = P.load_fused_ladders(_write_ladders(tmp_path, doc))
    assert apr in got.row_atoms.values()


def test_fused_ladder_file_rejects_duplicates_and_other_schemas(tmp_path):
    doc = _ladder_doc()
    doc["platforms"].append(doc["platforms"][0])
    with pytest.raises(ValueError, match="duplicate platform"):
        P.load_fused_ladders(_write_ladders(tmp_path, doc))

    text = json.dumps(_ladder_doc()).replace(
        '"hidden": {"7168": ', '"hidden": {"7168": {"rungs": []}, "7168": ', 1
    )
    with pytest.raises(ValueError, match="duplicate key '7168'"):
        P.load_fused_ladders(_write_ladders(tmp_path, text))

    doc = _ladder_doc()
    doc["schema_version"] = P.FUSED_LADDERS_SCHEMA_VERSION + 1
    with pytest.raises(ValueError, match="schema_version"):
        P.load_fused_ladders(_write_ladders(tmp_path, doc))


def test_fused_ladder_file_env_override(tmp_path):
    """``AITER_FLY_AR_FUSED_LADDERS`` replaces the shipped file, read when the
    policy module is imported."""
    import subprocess
    import sys

    with _env(**{P.FUSED_LADDERS_ENV: ""}):
        assert P.fused_ladders_path() == P.FUSED_LADDERS_JSON
    path = _write_ladders(tmp_path, _ladder_doc())
    with _env(**{P.FUSED_LADDERS_ENV: path}):
        assert P.fused_ladders_path() == path
        out = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "from aiter.ops.flydsl import allreduce_policy as P; "
                    "print(sorted(P.FUSED_ONESHOT_LADDER, key=str))"
                ),
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    assert out.strip().splitlines()[-1] == str(
        [("gfx950", "pcie", 4, 7168), ("gfx950", "pcie", 4, None)]
    )


@pytest.mark.parametrize("cell", CELLS)
def test_fused_oneshot_max_bytes_is_the_window_max(cell):
    link, ws, arch = cell
    want = _fused_row(*cell).window(ONESHOT, quantized=False).inclusive_range()[1]
    got = resolve_fused_oneshot_max_bytes(world_size=ws, link=link, arch=arch)
    assert got == want


def test_fused_overrides_are_separate_from_the_plain_ones():
    plain = _resolve()
    fused = _resolve_fused()
    with _env(AITER_FLY_AR_ONESHOT_MAX_BYTES="65536"):
        assert _resolve_fused() == fused
    with _env(
        AITER_FLY_AR_FUSED_ONESHOT_MAX_BYTES="65536",
        AITER_FLY_AR_FUSED_MESH_MIN_BYTES="65536",
    ):
        got = _resolve_fused()
        assert got.window(ONESHOT, quantized=True) == Window(0, 65536)
        assert got.window(ONESHOT, quantized=False) == Window(0, 65536)
        assert got.window(MESH, quantized=True).min == 65536
        assert _resolve() == plain


class _FakeFusedEngine:
    """The geometry methods the fused predicate asks an engine."""

    def supports_hidden(self, hidden):
        return True

    def pads_hidden(self, hidden):
        return hidden


def _fused_backend(quantized, link="pcie", ws=4, arch="gfx950"):
    """A ``FlyDSLAllReduceRMSNorm`` with fake engines and every width ready, so
    no process group or GPU is needed. The families are the ones its
    constructor builds."""
    policy = _fused_row(link, ws, arch)
    b = object.__new__(FlyDSLAllReduceRMSNorm)
    b.disabled = False
    b.device = torch.device("cpu")
    b.policy = policy
    b._quantized = quantized
    b._engines = {
        alg.value: _FakeFusedEngine()
        for alg in policy.algorithms(quantized=quantized)
        if quantized != (alg == ONESHOT)
    }
    b._ready = {(fam, h) for fam in b._engines for h in (64, 4096)}
    b._failed = set()
    b._warned_capture = False
    return b


def test_fused_backends_split_the_families():
    """The exact backend (``CustomAllreduce``) runs only the one-shot; the
    quantized one (``QuickAllReduce``) only the mesh and the ring, and declines
    the one-shot's payloads so the exact backend gets them."""
    policy = _fused_row("pcie", 4, "gfx950")
    exact, quant = _fused_backend(False), _fused_backend(True)
    assert set(exact._engines) == {ONESHOT.value}
    assert ONESHOT.value not in quant._engines and quant._engines
    small = policy.window(ONESHOT, quantized=False).min + 4096
    big = policy.window(MESH, quantized=True).min + (64 << 10)
    assert exact.family_for(small) == ONESHOT.value
    assert quant.family_for(small) is None
    assert quant.family_for(big) == policy.select(big, quantized=True).value
    assert exact.family_for(big) == (
        ONESHOT.value if policy.window(ONESHOT, quantized=False).contains(big) else None
    )


def test_fused_selector_rejects_what_the_engines_reject():
    """The fused predicate declines a weakly-contiguous view, a misaligned
    tensor, a non-bf16 one and a wrong-width weight: once dispatch picks
    FlyDSL, the engine's exception replaces the fallback."""
    b = _fused_backend(False)
    hidden = 4096
    inp = torch.zeros(4, hidden, dtype=torch.bfloat16)
    res = torch.zeros_like(inp)
    w = torch.ones(hidden, dtype=torch.bfloat16)
    assert b.should_fly_fused_ar_rms(inp, res, w)

    weak = torch.zeros(hidden, 4, dtype=torch.bfloat16).t()
    assert is_weak_contiguous(weak) and not weak.is_contiguous()
    assert not b.should_fly_fused_ar_rms(weak, res, w)
    assert not b.should_fly_fused_ar_rms(inp, weak, w)

    flat = torch.zeros(4 * hidden + 1, dtype=torch.bfloat16)
    shifted = flat[1:].view(4, hidden)
    assert shifted.data_ptr() % 16
    assert not b.should_fly_fused_ar_rms(shifted, res, w)
    assert not b.should_fly_fused_ar_rms(inp.half(), res, w)
    assert not b.should_fly_fused_ar_rms(inp, res, w[:-64])


def test_fused_hiddens_env():
    with _env(AITER_FLY_AR_FUSED_HIDDENS=""):
        assert P.fused_hiddens((4096, 0, 4096)) == (4096,)
    with _env(AITER_FLY_AR_FUSED_HIDDENS="7168, 2048,x,-1"):
        assert P.fused_hiddens((4096,)) == (2048, 4096, 7168)


def test_resolve_fused_rejects_unknown_keys():
    with pytest.raises(ValueError):
        _resolve_fused(link="infiniband")
    with pytest.raises(ValueError):
        _resolve_fused(ws=3)
    with pytest.raises(P.NoPolicyError):
        _resolve_fused(link="pcie", arch="gfx942")


def _policy_agreement_rank(rank, init_method, queue, differ_by):
    """One rank: build the fused backend with a window override (*differ_by*
    ``"window"``) or a width's ladder (``"width"``) that only rank 1 has. The
    arch and link are fixed so the host does not matter; the ranks meet in the
    agreement check, before any engine is built."""
    import torch.distributed as dist

    os.environ["AITER_FLY_AR"] = "1"
    if rank == 1 and differ_by == "window":
        os.environ["AITER_FLY_AR_FUSED_ONESHOT_MAX_BYTES"] = str(1 << 20)
    if rank == 1 and differ_by == "width":
        P.FUSED_ONESHOT_LADDER[("gfx950", "pcie", 2, 5120)] = (
            P.FusedOneShotRung(
                min_bytes=0, atoms=1, grid_cap=64, fanout="peer", split=1
            ),
        )
    dist.init_process_group("gloo", init_method=init_method, world_size=2, rank=rank)
    from aiter.dist.device_communicators import flydsl_backends as B

    same = B.all_ranks_same(7, dist.group.WORLD)
    differ = B.all_ranks_same(7 + rank, dist.group.WORLD)
    builds = []

    def fake_build(self, family):
        builds.append(family)
        raise RuntimeError("no GPU here")

    with (
        mock.patch("aiter.jit.utils.chip_info.get_gfx_runtime", return_value="gfx950"),
        mock.patch.object(P, "detect_link", return_value="pcie"),
        mock.patch.object(B.FlyDSLAllReduceRMSNorm, "_build", fake_build),
    ):
        backend = B.FlyDSLAllReduceRMSNorm(
            group=dist.group.WORLD, device=torch.device("cpu"), quantized=False
        )
    queue.put((rank, same, differ, backend.disabled, builds))
    dist.destroy_process_group()


@pytest.mark.parametrize("differ_by", ("window", "width"))
def test_fused_backend_declines_together_when_policies_differ(differ_by):
    """Ranks that resolved different windows, or different ladders at any
    width, must all decline, not deadlock in the IPC exchange that building an
    engine starts."""
    import torch.multiprocessing as mp

    from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    procs = [
        ctx.Process(
            target=_policy_agreement_rank,
            args=(r, init_method, queue, differ_by),
        )
        for r in range(2)
    ]
    for p in procs:
        p.start()
    got = sorted(queue.get(timeout=120) for _ in procs)
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0
    assert [(r, same, disabled) for r, same, _d, disabled, _b in got] == [
        (0, True, True),
        (1, True, True),
    ]
    assert not any(differ for _r, _s, differ, _d, _b in got)
    # No rank started an engine build, which is the collective that hangs.
    assert [builds for *_rest, builds in got] == [[], []]


def _plain_agreement_rank(rank, init_method, queue, differ):
    """One rank of the plain-backend agreement test: when *differ*, rank 1
    moves the mesh window, and both ranks must decline without building."""
    import torch.distributed as dist

    os.environ["AITER_FLY_AR"] = "1"
    if rank == 1 and differ:
        os.environ["AITER_FLY_AR_MESH_MIN_BYTES"] = str(1 << 20)
    dist.init_process_group("gloo", init_method=init_method, world_size=2, rank=rank)
    from aiter.dist.device_communicators import flydsl_backends as B

    builds = []

    def fake_engine(**kw):
        builds.append(kw["algorithm"])
        raise RuntimeError("no GPU here")

    with (
        mock.patch("aiter.jit.utils.chip_info.get_gfx_runtime", return_value="gfx950"),
        mock.patch.object(P, "detect_link", return_value="pcie"),
        mock.patch.object(B, "FlyQuickAllReduce", side_effect=fake_engine),
    ):
        backend = B.FlyDSLQuickAllReduce(
            group=dist.group.WORLD, device=torch.device("cpu")
        )
    queue.put((rank, backend.disabled, builds))
    dist.destroy_process_group()


@pytest.mark.parametrize("differ", (False, True))
def test_plain_backend_declines_together(differ):
    """The quantized plain backend declines on every rank together: before any
    build when the ranks resolved different policies, and after a failed build
    (here: no GPU) otherwise."""
    import torch.multiprocessing as mp

    from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    procs = [
        ctx.Process(target=_plain_agreement_rank, args=(r, init_method, queue, differ))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    got = sorted(queue.get(timeout=120) for _ in procs)
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0
    assert [(r, disabled) for r, disabled, _b in got] == [(0, True), (1, True)]
    builds = [b for *_rest, b in got]
    if differ:
        assert builds == [[], []]
    else:
        # The gfx950/pcie TP2 row serves the mesh; each rank tried to build it.
        assert all(builds) and builds[0] == builds[1]


def test_unknown_quantization_declines(tmp_path):
    """The decline still goes through the vote, which needs a group."""
    import torch.distributed as dist

    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1
    )
    try:
        with mock.patch.object(P, "enabled", return_value=True):
            backend = FlyDSLQuickAllReduce(
                dist.group.WORLD, torch.device("cpu"), quantization="INT8"
            )
    finally:
        dist.destroy_process_group()
    assert backend.disabled and backend.select(1 << 20) is None


def test_old_ipc_module_name_still_imports():
    """vLLM imports ``UncachedIpcHeap`` from ``quick_allreduce_int4_ipc``, the
    module's name before ``ipc_heap``. A merge with a branch that renames the
    module leaves the old name out of the merged tree, so check it here."""
    from aiter.ops.flydsl.ipc_heap import UncachedIpcHeap
    from aiter.ops.flydsl.quick_allreduce_int4_ipc import UncachedIpcHeap as Old

    assert Old is UncachedIpcHeap


# --- Lamport mesh tuning knobs ------------------------------------------------


def test_mesh_knobs_default_tag_and_string_are_empty():
    k = P.DEFAULT_MESH_KNOBS
    assert k == P.MeshKnobs() and k.is_default()
    assert k.tag() == "" and str(k) == ""
    assert P.MeshKnobs.parse("") == k and P.MeshKnobs.parse(None) == k


@pytest.mark.parametrize(
    "text",
    [
        "stripe=full",
        "fanout=sector",
        "fanout=peer",
        "poll_sleep=2",
        "recv_order=per_source",
        "lds_bufs=2",
        "prio=1",
        "stripe=full;lds_bufs=2",
        "stripe=full;fanout=peer;poll_sleep=1;recv_order=per_source;lds_bufs=2;prio=2",
    ],
)
def test_mesh_knobs_parse_round_trip(text):
    k = P.MeshKnobs.parse(text)
    assert not k.is_default()
    assert P.MeshKnobs.parse(str(k)) == k
    # The string form is canonical (field order); the tag is deterministic.
    assert str(k) == str(P.MeshKnobs.parse(str(k)))
    assert k.tag() == P.MeshKnobs.parse(str(k)).tag() and k.tag().startswith("_k")
    assert P.MeshKnobs.parse(k) is k


def test_mesh_knobs_tag_example_and_uniqueness():
    k = P.MeshKnobs.parse("lds_bufs=2;stripe=full")
    assert k.tag() == "_kstripefull_klds2" and str(k) == "stripe=full;lds_bufs=2"
    singles = [
        "stripe=full",
        "fanout=sector",
        "fanout=peer",
        "poll_sleep=1",
        "poll_sleep=2",
        "recv_order=per_source",
        "lds_bufs=2",
        "prio=1",
        "prio=2",
    ]
    tags = [P.MeshKnobs.parse(t).tag() for t in singles]
    assert len(set(tags)) == len(tags)


@pytest.mark.parametrize(
    "text",
    [
        "nosuch=1",
        "stripe=wide",
        "fanout=atom",
        "poll_sleep=3",
        "poll_sleep=x",
        "recv_order=random",
        "prefetch=1",
        "lds_bufs=3",
        "prio=-1",
        "stripe",
        "stripe=full;stripe=cap8",
    ],
)
def test_mesh_knobs_parse_rejects_bad_input(text):
    with pytest.raises(ValueError):
        P.MeshKnobs.parse(text)


def test_mesh_knobs_constructor_rejects_bad_values():
    for kw in ({"lds_bufs": True}, {"prio": 7}, {"stripe": "x"}):
        with pytest.raises(ValueError):
            P.MeshKnobs(**kw)


def test_two_shot_rung_knob_combinations():
    base = {"min_bytes": 0, "grid_cap": 64, "block": 256}
    on = P.MeshKnobs.parse("stripe=full;lds_bufs=2")
    # Defaults are legal on every handshake and super-tile.
    P.TwoShotRung(**base, super_tile=8, handshake="flag")
    P.TwoShotRung(**base, super_tile=8, handshake="lamport")
    # Any non-default knob needs the Lamport handshake.
    with pytest.raises(ValueError, match="lamport"):
        P.TwoShotRung(**base, super_tile=1, handshake="flag", knobs=on)
    P.TwoShotRung(**base, super_tile=1, handshake="lamport", knobs=on)
    P.TwoShotRung(**base, super_tile=8, handshake="lamport", knobs=on)
    # ``dataclasses.replace`` re-validates, as the host does with the handshake.
    rung = P.TwoShotRung(**base, super_tile=1, handshake="lamport", knobs=on)
    with pytest.raises(ValueError, match="lamport"):
        dataclasses.replace(rung, handshake="flag")


def test_lamport_super_tiles_2_and_4_flag_does_not():
    assert P.mesh_super_tiles("lamport") == (1, 2, 4, 8)
    assert P.mesh_super_tiles("flag") == P.SUPER_TILES == (1, 8)
    assert set(P.RING_SUPER_TILES) >= {1, 8}
    kernel = pytest.importorskip("aiter.ops.flydsl.kernels.comm.quick_allreduce_mesh")
    # The kernel's own build check is handshake-aware too.
    for st in (2, 4):
        with pytest.raises(ValueError, match="super_tile"):
            kernel.make_quick_allreduce_mesh_kernel(
                world_size=8,
                super_tile=st,
                grid=8,
                inbox_memory="uncached",
                codec="int4",
                block=256,
                rank=0,
                handshake="flag",
            )


def test_fused_two_shot_check_is_handshake_aware():
    check = P._two_shot_check(
        P.SUPER_TILES, low_latency=True, by_handshake=P.mesh_super_tiles
    )

    def mk(st, hs):
        return P.FusedTwoShotRung(min_bytes=0, super_tile=st, grid_cap=8, handshake=hs)

    check(mk(2, "lamport"), "r")
    check(mk(4, "lamport"), "r")
    with pytest.raises(ValueError, match="super_tile"):
        check(mk(2, "flag"), "r")


def test_mesh_lds_bytes_counts_the_buffers():
    from aiter.ops.flydsl.kernels.comm.quick_allreduce_mesh import mesh_lds_bytes

    one = mesh_lds_bytes(256, 8, "int4")
    assert mesh_lds_bytes(256, 8, "int4", lds_bufs=2) == 2 * one
    assert mesh_lds_bytes(256, 8, "int4", 16, 2) == 2 * one + 64


# --- Fused Lamport mesh tuning knobs ---------------------------------------------


def _shipped_fused_doc():
    with open(P.fused_ladders_path()) as f:
        return json.load(f)


def _first_lamport_mesh_rung(doc):
    for plat in doc["platforms"]:
        spec = plat["mesh"]["default"]
        rung = spec["rungs"][0]
        if rung.get("handshake") == "lamport":
            return plat, rung
    raise AssertionError("no Lamport mesh rung in the shipped file")


def test_fused_json_knobs_parse(tmp_path):
    doc = _shipped_fused_doc()
    plat, rung = _first_lamport_mesh_rung(doc)
    rung["knobs"] = "stripe=full;fanout=peer"
    got = P.load_fused_ladders(_write_ladders(tmp_path, doc))
    cell = (plat["arch"], plat["link"], plat["world_size"], None)
    assert got.mesh[cell][0].knobs == P.MeshKnobs(stripe="full", fanout="peer")
    # Lamport accepts super-tiles 2 and 4 on a fused mesh rung too.
    rung["super_tile"] = 2
    got = P.load_fused_ladders(_write_ladders(tmp_path, doc))
    assert got.mesh[cell][0].super_tile == 2


@pytest.mark.parametrize(
    "knobs, match",
    [
        ("nosuch=1", "knobs"),
        ("stripe=wide", "knobs"),
        (7, "string"),
    ],
)
def test_fused_json_rejects_bad_knobs(tmp_path, knobs, match):
    doc = _shipped_fused_doc()
    _plat, rung = _first_lamport_mesh_rung(doc)
    rung["knobs"] = knobs
    with pytest.raises(ValueError, match=match):
        P.load_fused_ladders(_write_ladders(tmp_path, doc))


def test_fused_json_rejects_knobs_on_flag_and_ring_rungs(tmp_path):
    doc = _shipped_fused_doc()
    plat, rung = _first_lamport_mesh_rung(doc)
    rung["knobs"] = "stripe=full"
    rung["handshake"] = "flag"
    with pytest.raises(ValueError, match="lamport"):
        P.load_fused_ladders(_write_ladders(tmp_path, doc))
    # A flag rung may not take super_tile 2 either.
    doc = _shipped_fused_doc()
    _plat, rung = _first_lamport_mesh_rung(doc)
    rung["handshake"] = "flag"
    rung["super_tile"] = 2
    with pytest.raises(ValueError, match="super_tile"):
        P.load_fused_ladders(_write_ladders(tmp_path, doc))
    # The ring takes no knobs, Lamport or not.
    doc = _shipped_fused_doc()
    plat = doc["platforms"][0]
    ring_rung = plat["ring"]["default"]["rungs"][0]
    ring_rung["handshake"] = "lamport"
    ring_rung["knobs"] = "stripe=full"
    with pytest.raises(ValueError, match="mesh rung"):
        P.load_fused_ladders(_write_ladders(tmp_path, doc))


def test_fused_rung_knob_rules():
    base = {"min_bytes": 0, "grid_cap": 8}
    on = P.MeshKnobs.parse("stripe=full;fanout=peer")
    P.FusedTwoShotRung(**base, super_tile=1, handshake="lamport", knobs=on)
    # Low latency composes with the knobs (checked on the GPU).
    P.FusedTwoShotRung(
        **base, super_tile=1, low_latency=True, handshake="lamport", knobs=on
    )
    with pytest.raises(ValueError, match="lamport"):
        P.FusedTwoShotRung(**base, super_tile=1, handshake="flag", knobs=on)


@pytest.mark.parametrize("rung_cls", [P.TwoShotRung, P.FusedTwoShotRung])
def test_handshake_pin_resets_knobs_alike_in_both_engines(rung_cls):
    from aiter.ops.flydsl.quick_allreduce import _pin_handshake

    on = P.MeshKnobs.parse("stripe=full;fanout=peer")
    extra = {"block": 256} if rung_cls is P.TwoShotRung else {}
    tuned = rung_cls(
        min_bytes=0,
        super_tile=1,
        grid_cap=64,
        handshake="lamport",
        knobs=on,
        **extra,
    )
    assert _pin_handshake(tuned, "lamport") == tuned
    flagged = _pin_handshake(tuned, "flag")
    assert flagged.handshake == "flag"
    assert flagged.knobs == P.DEFAULT_MESH_KNOBS


def test_shipped_fused_ladders_knobs_are_legal():
    ladders = P.load_fused_ladders(P.fused_ladders_path())
    for rungs in ladders.ring.values():
        assert all(r.knobs == P.DEFAULT_MESH_KNOBS for r in rungs)
    for rungs in ladders.mesh.values():
        assert all(
            r.knobs == P.DEFAULT_MESH_KNOBS or r.handshake == "lamport" for r in rungs
        )


# The hierarchical schedule
# =========================


@pytest.mark.parametrize("cell", CELLS)
def test_flat_host_never_selects_hier(cell):
    """A table row is the policy of a host that does not split: the
    hierarchical window stays off until ``with_topology`` turns it on."""
    for row in (_row(*cell), _row(*cell).with_topology(hierarchical=False)):
        assert row.window(HIER, quantized=True) is None
        assert HIER not in row.algorithms(quantized=True)
        for k in range(4, 33):
            assert row.select(1 << k, quantized=True) != HIER


@pytest.mark.parametrize("cell", CELLS)
def test_hier_takes_its_window_first_on_a_split_host(cell):
    """On a split host every payload of the hier window runs hier and the rest
    runs what the flat host runs, so the mesh window lies inside the hier one."""
    flat = _row(*cell)
    split = flat.with_topology(hierarchical=True)
    hier = flat.hier
    if hier is None:
        assert split == dataclasses.replace(flat, hierarchical=False)
        return
    assert split.mesh is None or split.mesh.max <= hier.min
    for k in range(4, 33):
        n = 1 << k
        if hier.contains(n):
            assert split.select(n, quantized=True) == HIER
        else:
            assert split.select(n, quantized=True) == flat.select(n, quantized=True)


def _weights(n, group_of, near=40, far=72):
    return [
        [
            0 if i == j else (near if group_of(i) == group_of(j) else far)
            for j in range(n)
        ]
        for i in range(n)
    ]


@pytest.mark.parametrize(
    "weights, want",
    [
        # The MI350P host: two sockets of four.
        (_weights(8, lambda r: r // 4), ((0, 1, 2, 3), (4, 5, 6, 7))),
        # Interleaved rank order.
        (_weights(8, lambda r: r % 2), ((0, 2, 4, 6), (1, 3, 5, 7))),
        # TP4 across the sockets (GPUs 0, 1, 4, 5).
        (_weights(4, lambda r: r // 2), ((0, 1), (2, 3))),
        # A uniform xGMI mesh is flat.
        (_weights(8, lambda r: 0, near=15), ((0, 1, 2, 3, 4, 5, 6, 7),)),
        # Unequal groups are flat.
        (_weights(8, lambda r: r < 5), ((0, 1, 2, 3, 4, 5, 6, 7),)),
        # Singleton groups are flat.
        (_weights(4, lambda r: r), ((0, 1, 2, 3),)),
    ],
)
def test_socket_groups(weights, want):
    assert H.socket_groups(weights) == want


def test_socket_groups_needs_one_far_weight():
    """Two different cross-group weights are not a uniform split."""
    w = _weights(8, lambda r: r // 4)
    w[0][4] = w[4][0] = 80
    assert H.socket_groups(w) == (tuple(range(8)),)


def test_peer_topology_partner():
    topo = H.PeerTopology(groups=((0, 2, 4, 6), (1, 3, 5, 7)))
    assert topo.is_hierarchical
    assert [topo.partner(r) for r in range(8)] == [1, 0, 3, 2, 5, 4, 7, 6]
    assert topo.local_index(5) == 2
    assert not H.PeerTopology(groups=(tuple(range(8)),)).is_hierarchical


@pytest.mark.parametrize(
    "grid, block, cu_count, want",
    [
        # One workgroup per CU of 4 waves: one wave per SIMD.
        (128, 256, 128, 1),
        # A lone 8-wave workgroup still takes two waves on each SIMD.
        (64, 512, 128, 2),
        # The shipped PCIe TP8 hier rung: two b512 workgroups per CU.
        (256, 512, 128, 4),
        # Three 2-wave workgroups per CU spread over the 4 SIMDs.
        (384, 128, 128, 2),
        # One workgroup past a whole number per CU rounds up.
        (129, 256, 128, 2),
    ],
)
def test_resident_waves_per_eu(grid, block, cu_count, want):
    assert H.resident_waves_per_eu(grid=grid, block=block, cu_count=cu_count) == want


def test_check_resident_grid_raises_on_a_grid_that_cannot_be_resident():
    """A persistent grid larger than the compiled kernel's occupancy would
    hang; the check raises before the first launch instead."""
    compiled = SimpleNamespace(max_blocks_per_cu=lambda: 2)
    H.check_resident_grid(object(), compiled, grid=256, cu_count=128, owner="t")
    with pytest.raises(RuntimeError, match="would hang"):
        H.check_resident_grid(object(), compiled, grid=257, cu_count=128, owner="t")


@pytest.mark.parametrize(
    "plain_per_cu, hinted_per_cu, want",
    [
        # Fits as compiled: no hint, one compile, the code it had.
        (2, 2, {}),
        # Does not fit: compiled again under the grid's waves-per-EU floor.
        (1, 2, {"waves_per_eu": 4}),
        # Not even the floor fits: raise instead of hanging. This is also what
        # a hinted compile served by the unhinted binary's cache entry returns.
        (1, 1, None),
    ],
)
def test_quick_allreduce_loads_a_binary_whose_grid_is_resident(
    plain_per_cu, hinted_per_cu, want
):
    """``FlyQuickAllReduce`` keeps a binary that fits its persistent grid, and
    recompiles one that does not under the ``waves_per_eu`` floor of the grid
    (``resident_waves_per_eu``). Each decision is taken on the handle that
    compile returned."""
    from flydsl.compiler.kernel_function import CompilationContext

    from aiter.ops.flydsl import quick_allreduce as QA

    def load(launch, *args):
        hinted = CompilationContext.get_compile_hints().get("waves_per_eu")
        per_cu = hinted_per_cu if hinted else plain_per_cu
        return SimpleNamespace(max_blocks_per_cu=lambda: per_cu)

    # The shipped PCIe TP8 hier rung: 256 b512 workgroups on 128 CUs.
    eng = SimpleNamespace(launch=object(), grid=256, block=512, compile_hints=None)
    host = SimpleNamespace(_cu_count=128)
    with mock.patch.object(QA, "load_launcher", side_effect=load) as loads:
        if want is None:
            with pytest.raises(RuntimeError, match="would hang"):
                QA.FlyQuickAllReduce._load_checked(host, eng, ())
            return
        assert QA.FlyQuickAllReduce._load_checked(host, eng, ()) == want
        assert loads.call_count == (1 if not want else 2)
        # A second load, e.g. a first call inside a HIP graph capture after
        # ``preload``, reuses the decision: no compile, no module load and no
        # occupancy query, which capture forbids.
        assert QA.FlyQuickAllReduce._load_checked(host, eng, ()) == want
        assert loads.call_count == (1 if not want else 2)


def _build_plain_engines(link, world_size, *, cu_count, split, windowed):
    """``{algorithm: FlyQuickAllReduce}`` as ``FlyDSLQuickAllReduce`` builds
    them on gfx950, with the IPC setup and the device stubbed out: the real
    ladders, grid clamps and kernel specs, and so the real inbox sizes."""
    import contextlib

    import torch

    from aiter.ops.flydsl import quick_allreduce as QA

    class Engine:
        def __init__(self, *, spec, **_):
            self.spec, self.grid = spec, spec["grid"]
            self.buf_bytes = spec["flags_bytes"] + spec["data_bytes"]
            self.block, self.super_tile = spec["block"], spec["super_tile"]
            self.lds_bytes = self.tile_bytes = self.tile_fp16 = None
            self.rank_tile_bytes = self.wire_tile_bytes = None

        def close(self):
            pass

    half = world_size // 2
    groups = (tuple(range(half)), tuple(range(half, world_size)))
    policy = P.family_policy(
        arch="gfx950", link=link, world_size=world_size
    ).with_topology(hierarchical=split)
    props = SimpleNamespace(multi_processor_count=cu_count)
    engines = {}
    with contextlib.ExitStack() as stack:
        for name, stub in (
            ("_StEngine", Engine),
            ("_validate_ipc_process_group", lambda *a, **k: None),
            ("require_arch", lambda **k: "gfx950"),
            ("_cuda_index", lambda *a, **k: 0),
            ("_check_inbox_agrees", lambda *a: None),
        ):
            stack.enter_context(mock.patch.object(QA, name, stub))
        stack.enter_context(mock.patch.object(QA.dist, "all_reduce"))
        stack.enter_context(
            mock.patch.object(torch.cuda, "get_device_properties", lambda i: props)
        )
        stack.enter_context(
            mock.patch.object(torch.cuda, "device", lambda i: contextlib.nullcontext())
        )
        for alg in policy.algorithms(quantized=True):
            if alg == P.AllReduceAlgorithm.OneShot:
                continue
            kw = {}
            if windowed:
                kw["payload_range"] = policy.window(
                    alg, quantized=True
                ).inclusive_range()
            if alg == P.AllReduceAlgorithm.TwoShotHierarchical:
                kw["groups"] = groups
            engines[alg] = QA.FlyQuickAllReduce(
                group=None,
                device=None,
                rank=0,
                world_size=world_size,
                algorithm=alg.value,
                min_bytes=0,
                link=link,
                **kw,
            )
    return policy, engines


def test_quick_allreduce_builds_only_the_engines_its_window_selects():
    """On a split gfx950/PCIe TP8 host ``hier`` starts at 28 MiB, far above a
    super-tile of tiles, so its ST=1 fallbacks can never run, and the mesh
    ends there, below its top rung. With the policy window as its
    ``payload_range`` an engine holds no inbox for either."""
    Hier, Mesh = (
        P.AllReduceAlgorithm.TwoShotHierarchical,
        P.AllReduceAlgorithm.TwoShotMesh,
    )
    _, full = _build_plain_engines("pcie", 8, cu_count=128, split=True, windowed=False)
    policy, cut = _build_plain_engines(
        "pcie", 8, cu_count=128, split=True, windowed=True
    )

    assert {key[0] for key in full[Hier]._by_cfg} == {1, 8, 16}
    assert {key[0] for key in cut[Hier]._by_cfg} == {8, 16}
    assert len(cut[Mesh]._by_cfg) < len(full[Mesh]._by_cfg)
    for alg, eng in cut.items():
        assert set(eng._by_cfg) < set(full[alg]._by_cfg), alg
        assert eng.inbox_bytes < full[alg].inbox_bytes, alg
        # Every payload of the window finds its engine, and those are all of
        # them: nothing is built that the window cannot select.
        lo, hi = policy.window(alg, quantized=True).inclusive_range()
        assert eng.cfgs_for(lo, hi) == list(eng._by_cfg), alg
        # A wider request is cut to the window rather than failing.
        assert eng.cfgs_for(0, P.MAX_PAYLOAD_BYTES) == list(eng._by_cfg), alg
        for e in (eng, full[alg]):
            e._by_cfg = {}


@pytest.mark.parametrize("link", ["xgmi", "pcie"])
@pytest.mark.parametrize("world_size", WORLDS)
def test_quick_allreduce_window_keeps_every_engine_a_payload_can_select(
    link, world_size
):
    """The window never drops an engine one of its payloads selects: on every
    gfx950 platform the windowed build holds every key the full build picks
    over the window, the ST=1 fallbacks of small payloads included."""
    cu_count = 256 if link == "xgmi" else 128
    _, full = _build_plain_engines(
        link, world_size, cu_count=cu_count, split=False, windowed=False
    )
    policy, cut = _build_plain_engines(
        link, world_size, cu_count=cu_count, split=False, windowed=True
    )
    for alg, eng in cut.items():
        lo, hi = policy.window(alg, quantized=True).inclusive_range()
        assert set(full[alg].cfgs_for(lo, hi)) <= set(eng._by_cfg), alg
        assert eng.cfgs_for(lo, hi) == full[alg].cfgs_for(lo, hi), alg
        for e in (eng, full[alg]):
            e._by_cfg = {}


@pytest.mark.parametrize(
    "text, want",
    [
        ("0,1,2,3;4,5,6,7", ((0, 1, 2, 3), (4, 5, 6, 7))),
        (" 2,3 ; 0,1 ", ((0, 1), (2, 3))),
    ],
)
def test_parse_groups_env(text, want):
    assert H.parse_groups_env(text, len([r for g in want for r in g])) == want


@pytest.mark.parametrize("text", ["0,1;2", "0,1;1,2,3", "a,b;c,d"])
def test_parse_groups_env_rejects(text):
    with pytest.raises(ValueError):
        H.parse_groups_env(text, 4)


def test_kfd_link_weights_from_a_fake_tree(tmp_path):
    """Weights come from ``io_links`` and ``p2p_links`` alike."""
    for node, links in {
        2: [("io_links", 0, 20), ("p2p_links", 3, 40), ("p2p_links", 4, 72)],
        3: [("p2p_links", 2, 40), ("p2p_links", 4, 72)],
        4: [("io_links", 2, 72), ("p2p_links", 3, 72)],
    }.items():
        for k, (sub, to, weight) in enumerate(links):
            d = tmp_path / str(node) / sub / str(k)
            d.mkdir(parents=True)
            (d / "properties").write_text(
                f"type 2\nnode_from {node}\nnode_to {to}\nweight {weight}\n"
            )
    assert H.kfd_link_weights([2, 3, 4], root=tmp_path) == [
        [0, 40, 72],
        [40, 0, 72],
        [72, 72, 0],
    ]
    # A pair with no link at all: unknown.
    assert H.kfd_link_weights([2, 3, 5], root=tmp_path) is None


def test_hier_rung_is_lamport_only_and_takes_no_knobs():
    base = {"min_bytes": 0, "super_tile": 1, "grid_cap": 64, "block": 256}
    assert P.HierRung(**base).handshake == "lamport"
    with pytest.raises(ValueError, match="Lamport handshake only"):
        P.HierRung(**base, handshake="flag")
    with pytest.raises(ValueError, match="knobs"):
        P.HierRung(**base, handshake="lamport", knobs=P.MeshKnobs(stripe="full"))


def test_lamport_finegrained_inbox_holds_the_late_rearm_buffers():
    """On a fine-grained inbox the Lamport mesh and ring re-arm a round late,
    which takes four buffers on the mesh (three uncached) and three on the
    ring (two uncached); the flag handshake is the same on both."""
    mesh = pytest.importorskip("aiter.ops.flydsl.kernels.comm.quick_allreduce_mesh")
    ring = pytest.importorskip("aiter.ops.flydsl.kernels.comm.quick_allreduce_ring")

    def data_bytes(build, memory, **kw):
        return build(inbox_memory=memory, rank=0, grid=64, **kw)["data_bytes"]

    for build, kw, ratio in (
        (
            mesh.make_quick_allreduce_mesh_kernel,
            {"world_size": 8, "super_tile": 1, "codec": "int4", "block": 256},
            (4, 3),
        ),
        (
            ring.make_quick_allreduce_ring_kernel,
            {
                "world_size": 8,
                "super_tile": 8,
                "rs_codec": "int6",
                "ag_codec": "int4",
                "block": 256,
            },
            (3, 2),
        ),
    ):
        fine = data_bytes(build, "finegrained", handshake="lamport", **kw)
        uncached = data_bytes(build, "uncached", handshake="lamport", **kw)
        assert fine * ratio[1] == uncached * ratio[0]
        assert data_bytes(build, "finegrained", handshake="flag", **kw) == data_bytes(
            build, "uncached", handshake="flag", **kw
        )


@pytest.mark.parametrize(
    "text", ("0,1,2;3,4,5,6,7", "0,1,2,3,4,5,6,7", "0,1;2,3;4,5;6,7", "0;1,2,3,4,5,6,7")
)
def test_groups_override_the_hier_kernel_cannot_build_on_is_rejected(text):
    """``parse_groups_env`` accepts any partition of the ranks; the backend runs
    ``check_groups`` on the probed groups and falls back to the flat schedules
    when it raises, instead of failing in the engine build."""
    from aiter.ops.flydsl.comm_collectives_host_shared import parse_groups_env
    from aiter.ops.flydsl.kernels.comm.quick_allreduce_hier import check_groups

    groups = parse_groups_env(text, 8)
    with pytest.raises(ValueError):
        check_groups(groups, 8)
    assert check_groups(parse_groups_env("0,1,2,3;4,5,6,7", 8), 8)


def test_check_groups_order_is_canonical():
    from aiter.ops.flydsl.kernels.comm.quick_allreduce_hier import check_groups

    a = check_groups(((4, 5, 6, 7), (0, 1, 2, 3)), 8)
    assert (
        a
        == check_groups(((3, 2, 1, 0), (7, 6, 5, 4)), 8)
        == ((0, 1, 2, 3), (4, 5, 6, 7))
    )


def test_lamport_grid_clamp_follows_the_codec():
    """The Lamport mesh's VGPR count grows with the codec, so a wider one is
    resident fewer workgroups per CU."""
    from aiter.ops.flydsl.comm_collectives_host_shared import clamp_grid_cap

    def cap(codec):
        return clamp_grid_cap(
            10_000,
            arch="gfx950",
            world_size=8,
            super_tile=1,
            cu_count=256,
            handshake="lamport",
            codec=codec,
        )

    assert [cap(c) for c in ("int4", "int5", "int6", "fp16")] == [
        4 * 256,
        3 * 256,
        3 * 256,
        2 * 256,
    ]


# The pull schedule: exact bf16 Gemma all-reduce + RMSNorm on registered
# graph inputs. Its window and ladder are table data like every other family's.

PULL_H = 6144
PULL_ROW = 2 * PULL_H
PULL_CELL = ("xgmi", 4, "gfx950")


def _pull_rows_rung(rows, ladder=None):
    """The rung that runs *rows* rows of hidden 6144 (what ``rung()`` of the
    engine does)."""
    ladder = ladder or P.fused_pull_ladder(
        world_size=4, link="xgmi", arch="gfx950", hidden=PULL_H
    )
    return P.select_rung(ladder, rows * PULL_ROW)


def _pull_doc(rungs):
    doc = _ladder_doc()
    doc["platforms"][0]["pull"] = {"hidden": {"6144": {"rungs": rungs}}}
    return doc


def test_pull_window_is_rows_1_to_1024_at_the_decode_platform():
    row = _fused_row(*PULL_CELL)
    w = row.pull_window()
    assert w.contains(PULL_ROW) and w.contains(1024 * PULL_ROW)
    assert not w.contains(1025 * PULL_ROW)


@pytest.mark.parametrize("cell", CELLS)
def test_only_the_decode_platform_serves_pull(cell):
    row = _fused_row(*cell)
    assert (row.pull_window() is not None) == (cell == PULL_CELL)
    kw = {"world_size": cell[1], "link": cell[0], "arch": cell[2]}
    assert bool(P.fused_pull_hiddens(**kw)) == (cell == PULL_CELL)


@pytest.mark.parametrize("cell", CELLS)
def test_pull_is_no_algorithm_of_the_other_families(cell):
    """The mesh, ring and one-shot selection ignores the pull window."""
    row = _fused_row(*cell)
    no_pull = dataclasses.replace(row, pull=None)
    for quantized in (False, True):
        assert row.algorithms(quantized=quantized) == no_pull.algorithms(
            quantized=quantized
        )
        for n in (1 << k for k in range(4, 30)):
            assert row.select(n, quantized=quantized) == no_pull.select(
                n, quantized=quantized
            )


def test_pull_ladder_tiers():
    """The kernel of every row count of the shipped ladder (fitted by
    bench_fused_ar_rms_gemma.py): one-shot with acks to 11 rows, one-row pull
    to 256 (per-wave hand-offs 37-96), streamed with the weight hoisted above
    (2 rows per workgroup to 512, 4 above)."""
    want = []
    for rows in range(1, 1025):
        if rows <= 11:
            want.append(("oneshot",))
        elif rows <= 256:
            want.append(("pull", 37 <= rows <= 96))
        else:
            want.append(("stream", 2 if rows <= 512 else 4, True))
    assert [_pull_rows_rung(r).cfg for r in range(1, 1025)] == want


@pytest.mark.parametrize(
    "rows", [8, 16, 32, 64, 96, 128, 192, 256, 384, 512, 640, 768, 1024]
)
def test_m31_decode_rows_route_to_pull(rows):
    """MiniMax-M3.1 TP4 decode (hidden 6144, DSpark rows 8..512): inside the
    pull window, on a rung of the ladder."""
    row = _fused_row(*PULL_CELL)
    assert row.pull_window().contains(rows * PULL_ROW)
    assert _pull_rows_rung(rows).kernel in P.PULL_KERNELS


@pytest.mark.parametrize("rows", [2048, 4096])
def test_m31_long_prefill_rows_are_not_pull(rows):
    assert not _fused_row(*PULL_CELL).pull_window().contains(rows * PULL_ROW)


def test_pull_window_env_overrides():
    link, ws, arch = PULL_CELL
    p = f"{P.FUSED_ENV_PREFIX}_PULL"
    with mock.patch.dict(os.environ, {f"{p}_MAX_BYTES": "0"}):
        assert _resolve_fused(link, ws, arch).pull_window() is None
    with mock.patch.dict(os.environ, {f"{p}_MAX_BYTES": str(129 * PULL_ROW)}):
        w = _resolve_fused(link, ws, arch).pull_window()
    assert w.contains(128 * PULL_ROW) and not w.contains(129 * PULL_ROW)
    with mock.patch.dict(os.environ, {f"{p}_MIN_BYTES": str(16 * PULL_ROW)}):
        w = _resolve_fused(link, ws, arch).pull_window()
    assert not w.contains(15 * PULL_ROW) and w.contains(16 * PULL_ROW)
    with mock.patch.dict(os.environ, {f"{p}_MAX_BYTES": "none"}):
        assert _resolve_fused(link, ws, arch).pull_window().max is None


def test_pull_window_env_is_ignored_without_a_ladder():
    """A platform with no pull ladder cannot be enabled by a window variable,
    as for the other families."""
    p = f"{P.FUSED_ENV_PREFIX}_PULL"
    with mock.patch.dict(os.environ, {f"{p}_MIN_BYTES": "0", f"{p}_MAX_BYTES": "1MB"}):
        assert _resolve_fused("pcie", 4, "gfx950").pull_window() is None
    # the plain table has no pull window and the plain prefix does not make one
    with mock.patch.dict(os.environ, {"AITER_FLY_AR_PULL_MAX_BYTES": "1048576"}):
        assert (
            P.resolve_family_policy(world_size=4, arch="gfx950", link="xgmi").pull
            is None
        )


def test_pull_digest_follows_window_and_rungs():
    from aiter.dist.device_communicators.flydsl_backends import _pull_digest

    link, ws, arch = PULL_CELL
    kw = {"world_size": ws, "link": link, "arch": arch}
    ladders = {PULL_H: P.fused_pull_ladder(**kw, hidden=PULL_H)}
    window = _resolve_fused(link, ws, arch).pull_window()
    base = _pull_digest(link=link, arch=arch, window=window, ladders=ladders)
    assert base == _pull_digest(link=link, arch=arch, window=window, ladders=ladders)
    other = P.Window(window.min, window.max - PULL_ROW)
    assert base != _pull_digest(link=link, arch=arch, window=other, ladders=ladders)
    moved = list(ladders[PULL_H])
    moved[1] = dataclasses.replace(moved[1], min_bytes=moved[1].min_bytes + PULL_ROW)
    assert base != _pull_digest(
        link=link, arch=arch, window=window, ladders={PULL_H: tuple(moved)}
    )
    # the platform ladders the other fused engines vote on carry the pull ones too
    assert P.fused_platform_ladders(**kw)[-1][0] == "pull"


def test_pull_ladder_file_round_trip(tmp_path):
    rungs = [
        {"min_bytes": 0, "kernel": "oneshot"},
        {"min_bytes": 12 * PULL_ROW, "kernel": "pull", "wave": True},
        {"min_bytes": 288 * PULL_ROW, "kernel": "stream", "rows_per_wg": 4},
    ]
    got = P.load_fused_ladders(_write_ladders(tmp_path, _pull_doc(rungs)))
    ladder = got.pull[("gfx950", "pcie", 4, PULL_H)]
    assert [r.cfg for r in ladder] == [
        ("oneshot",),
        ("pull", True),
        ("stream", 4, True),
    ]
    assert [r.min_bytes for r in ladder] == [r["min_bytes"] for r in rungs]
    # a file without the key has no pull ladder
    plain = P.load_fused_ladders(_write_ladders(tmp_path, _ladder_doc()))
    assert plain.pull == {}


@pytest.mark.parametrize(
    "rungs, match",
    [
        ([{"min_bytes": 0, "kernel": "mesh"}], "kernel"),
        ([{"min_bytes": 64, "kernel": "pull"}], "start at 0"),
        ([{"min_bytes": 0, "kernel": "stream"}], "rows_per_wg"),
        ([{"min_bytes": 0, "kernel": "stream", "rows_per_wg": 3}], "rows_per_wg"),
        ([{"min_bytes": 0, "kernel": "oneshot", "wave": True}], "wave"),
        ([{"min_bytes": 0, "kernel": "pull", "rows_per_wg": 2}], "stream rung"),
        ([{"min_bytes": 0, "kernel": "pull", "grid_cap": 8}], "unknown"),
        ([], "non-empty"),
    ],
)
def test_pull_ladder_file_rejects(tmp_path, rungs, match):
    with pytest.raises(ValueError, match=match):
        P.load_fused_ladders(_write_ladders(tmp_path, _pull_doc(rungs)))


def test_shipped_pull_ladder_is_sorted_and_row_aligned():
    ladder = P.fused_pull_ladder(
        world_size=4, link="xgmi", arch="gfx950", hidden=PULL_H
    )
    assert ladder[0].min_bytes == 0
    assert all(r.min_bytes % PULL_ROW == 0 for r in ladder)
    assert all(r.kernel in P.PULL_KERNELS for r in ladder)


def test_pull_engine_refuses_a_ladder_that_hangs():
    """A one-row pull rung that the window lets reach 768 rows would hang its
    graph replay: the engine's check refuses it, a stream rung there passes."""
    pytest.importorskip("flydsl")
    from aiter.ops.flydsl.pull_allreduce_rmsnorm import PullAllReduceRMSNorm

    R = P.FusedPullRung
    bad = (R(0, "oneshot"), R(12 * PULL_ROW, "pull"))
    ok = (
        R(0, "oneshot"),
        R(12 * PULL_ROW, "pull"),
        R(257 * PULL_ROW, "stream", rows_per_wg=2),
    )
    window = P.Window(0, 1025 * PULL_ROW)
    eng = object.__new__(PullAllReduceRMSNorm)
    eng.window, eng.max_rows = window, 1024
    eng._check_ladder(ok)
    with pytest.raises(ValueError, match="only known to run"):
        eng._check_ladder(bad)
    # a window that ends before the bad rows makes the same ladder legal
    eng.window, eng.max_rows = P.Window(0, 641 * PULL_ROW), 640
    eng._check_ladder(bad)
