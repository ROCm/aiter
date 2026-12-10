# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host-side checks on the FlyDSL Lamport reduce-scatter and all-gather
(``kernels/comm/quick_rs_ag_mesh.py``) that need no GPU: which kernels the
builder accepts.

Run with ``pytest op_tests/flydsl_tests/test_flydsl_quick_rs_ag_host.py``.
"""

from __future__ import annotations

import pytest

from aiter.ops.flydsl.kernels.comm import quick_rs_ag_mesh as K
from aiter.ops.flydsl.kernels.comm.quick_allreduce_codec import GROUP


def _build(block, codec="int4", op="ag"):
    return K.make_quick_rs_ag_kernel(
        op=op, world_size=2, rank=0, grid=1, codec=codec, block=block
    )


@pytest.mark.parametrize("block", [64, 192])
def test_block_with_a_partial_scale_sector_is_rejected(block):
    """A scale plane short of a whole sector would push padding that no
    reader re-arms, so the builder refuses the block."""
    with pytest.raises(ValueError, match="multiple of 128"):
        _build(block)


@pytest.mark.parametrize("block", [128, 256, 512])
@pytest.mark.parametrize("codec", K.RS_AG_CODECS)
def test_accepted_blocks_push_only_polled_dwords(block, codec):
    """At every accepted block the builder takes each codec, and a scaled
    codec's scale plane, the last of its packet, has no padding: every dword
    a packet pushes is one its reader polls and re-arms."""
    _build(block, codec, op="rs" if codec in K.RS_CODECS else "ag")
    c = K.rs_ag_codec(codec, block)
    if c.has_scale:
        assert c.rank_tile_i32 - c.scale_i32_off == block // GROUP


# ---- support probe -------------------------------------------------------------


@pytest.mark.parametrize(
    "world, arch, link, expect",
    [
        (2, "gfx950", "xgmi", True),
        (8, "gfx950", "xgmi", True),
        (2, "gfx950", "pcie", False),
        (2, "gfx942", "xgmi", False),
        (3, "gfx950", "xgmi", False),
    ],
)
def test_supported_checks_world_arch_and_link(monkeypatch, world, arch, link, expect):
    """``supported`` says yes only where the constructor would not refuse the
    platform, so a caller that asks first never meets that refusal."""
    import aiter.jit.utils.chip_info as chip_info
    from aiter.dist.device_communicators import quick_rs_ag as Q
    from aiter.dist.device_communicators.flydsl_backends import FlyDSLQuickRsAg
    from aiter.ops.flydsl import quick_rs_ag as F

    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: arch)
    monkeypatch.setattr(F, "resolve_link", lambda link_=None: link)
    assert F.FlyQuickRsAg.supported(world) is expect
    assert Q.supported(world) is expect
    assert FlyDSLQuickRsAg.supported(world) is expect
