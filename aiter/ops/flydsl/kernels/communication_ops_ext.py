# SPDX-License-Identifier: Apache-2.0
"""Extended gfx1250 agent-scope synchronization helpers kept out of
``communication_ops_utils.py`` so prebuilt FlyDSL AOT cache source hashes
(``_MXSCALE_GEMM``, ``gemm_a16w16_tdm_gfx1250``, ``mega_moe_*``) match the
upstream AOT cache manifests.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr.typing import T

from .communication_ops_utils import *  # noqa: F401,F403
from .communication_ops_utils import _device_trap, _to_ptr_global


def load_i64_global_agent(addr_i64):
    """Volatile monotonic i64 load with agent-one-as visibility."""
    return fx.generic_load(
        _to_ptr_global(addr_i64, fx.Int64, 8),
        volatile=True,
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope=fx.rocdl.SyncScope.AgentOneAs,
    )


@flyc.jit
def spin_until_ge_i64_agent(addr_i64, val, *, max_iters=0, sleep=True):
    """Spin until an agent-visible i64 flag is at least ``val``."""
    cur = fx.Int64(load_i64_global_agent(addr_i64))
    if fx.const_expr(max_iters > 0):
        polls = fx.Int32(0)
        while cur < fx.Int64(val):
            if fx.const_expr(sleep):
                fx.rocdl.s_sleep(1)
            polls = polls + fx.Int32(1)
            if polls >= fx.Int32(max_iters):
                _device_trap()
            cur = fx.Int64(load_i64_global_agent(addr_i64))
    else:
        while cur < fx.Int64(val):
            if fx.const_expr(sleep):
                fx.rocdl.s_sleep(1)
            cur = fx.Int64(load_i64_global_agent(addr_i64))
    return cur


def store_i64_global_agent_release(addr_i64, val):
    """Agent-one-as release i64 store to ``addr_i64``."""
    fx.generic_store(
        _to_ptr_global(addr_i64, fx.Int64, 8),
        fx.Int64(val),
        memory_order=fx.AtomicOrdering.Release,
        syncscope=fx.rocdl.SyncScope.AgentOneAs,
    )


def store_i64_global_agent_monotonic(addr_i64, val):
    """Agent-one-as monotonic i64 store (writes through WGP$ to GL2 without global_wb)."""
    fx.generic_store(
        _to_ptr_global(addr_i64, fx.Int64, 8),
        fx.Int64(val),
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope=fx.rocdl.SyncScope.AgentOneAs,
    )


def hw_phys_xcc_id_gfx1250():
    """Physical XCD index (0..7) on gfx1250 via MSG_RTN_GET_HW_ID (135)."""
    hw_id = fx.Int32(
        llvm.InlineAsmOp(
            T.i32,
            [],
            "s_sendmsg_rtn_b32 $0, sendmsg(135)\ns_wait_kmcnt 0",
            "=s",
            has_side_effects=True,
        ).result
    )
    return (hw_id >> fx.Int32(16)) & fx.Int32(7)


def invalidate_wgp_gfx1250():
    """Invalidate this WGP's vector cache on gfx1250 and wait for completion."""
    llvm.InlineAsmOp(
        None,
        [],
        "global_inv scope:SCOPE_SE\ns_wait_loadcnt 0",
        "",
        has_side_effects=True,
    )


def atomic_max_agent(addr_i64, val):
    """Agent-scope monotonic global fetch-and-max."""
    dtype = (
        fx.Int32
        if isinstance(val, int)
        else fx.Int64 if fx.as_ir_value(val).type == T.i64 else fx.Int32
    )
    ptr = _to_ptr_global(addr_i64, dtype, dtype.width // 8)
    return fx.atomic_max(ptr, dtype(val), syncscope=fx.rocdl.SyncScope.Agent)
