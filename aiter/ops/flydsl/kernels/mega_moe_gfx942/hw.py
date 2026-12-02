# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx942 (MI300X, MI308X) facts the kernels rely on, and helpers tied to the wave / XCD
structure.

Grids sized from the GPU's CU count (persistent kernels, grid barriers) need the whole
GPU: with fewer free CUs they deadlock instead of slowing down.
"""

import inspect

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import rocdl
from flydsl.expr.typing import T

from .mem import _raw

LDS_BYTES_MAX = 65536  # per WG; a kernel over it fails at launch without raising

# cache policy bits of buffer / global loads and stores (the aux operand)
CM_SC0, CM_NT, CM_SC1 = 1, 2, 16
CM_SYS = CM_SC0 | CM_SC1  # system scope: loads bypass, stores write through the XCD L2s


def _u(v):
    """Wave-uniform copy (readfirstlane) of an i32."""
    # readfirstlane is unstable (not in fx.rocdl.__all__, FlyDSL 0.5.3) and has no stable
    # counterpart: fx.gpu offers lane_id and the shuffles, whose results are VGPRs.
    return fx.Int32(rocdl.readfirstlane(T.i32, _raw(fx.Int32(v))))


def _readlane(v, lane):
    """The i32 ``v`` of the wave-uniform, run-time ``lane``, in an SGPR."""
    # readlane is unstable (not in fx.rocdl.__all__). Its stable counterpart,
    # fx.gpu.shuffle_idx, gives v_readlane only for a compile-time lane; for a run-time
    # one it is a ds_bpermute into a VGPR (gfx942 compile-only probe).
    return fx.Int32(rocdl.readlane(T.i32, _raw(fx.Int32(v)), _raw(fx.Int32(lane))))


def _sleep(n):
    """s_sleep n (about 64 n cycles) between two polls of a spin loop."""
    # s_sleep is unstable (not in fx.rocdl.__all__) and has no stable counterpart.
    rocdl.s_sleep(n)


def _sched_fence():
    """No instruction is scheduled across this point (sched_barrier 0)."""
    # sched_barrier is unstable (not in fx.rocdl.__all__). The stable fx.rocdl.sched_*
    # helpers are sched_group_barriers: they order groups of instructions, not a fence.
    rocdl.sched_barrier(0)


def _opaque_tx(tx):
    """(tx, lane, wave) re-derived from an asm copy of tx right before a tile body:
    LLVM cannot hoist the body's per-lane address math (out of the tile loop / to
    the kernel start), whose long live ranges would spill."""
    # Raw asm: FlyDSL 0.5.3 has no stable opaque value. kernels_common.pin_i32 is a
    # pure asm, which loop-invariant code motion still hoists; this one has side
    # effects, so it stays in the tile body. With a plain tx the main kernel spills 84
    # VGPRs (320 B scratch per lane) and 67 SGPRs, against 0 and 9 (gfx942
    # compile-only, every config).
    t = fx.Int32(
        llvm.inline_asm(
            T.i32, [_raw(tx)], "v_mov_b32 $0, $1", "=v,v", has_side_effects=True
        )
    )
    return (
        t,
        t % fx.Int32(64),
        _u(t // fx.Int32(64)),
    )


def _with_params(fn, params):
    """``fn`` (taking keyword arguments) with the signature of ``params``: FlyDSL takes a
    kernel's or a launcher's parameters, their types and their kernarg order from its
    signature, and passes them by keyword."""
    fn.__signature__ = inspect.Signature(
        [
            inspect.Parameter(n, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=t)
            for n, t in params
        ]
    )
    return fn


def kernel_launcher(body, *, threads, name=None, params=None, grid=None, attrs=None):
    """The FlyDSL kernel that runs ``body`` on workgroups of ``threads`` threads -> its
    launcher, which takes the kernel's arguments, then (``grid`` None) the grid as an
    i32 and the stream. The arguments are ``body``'s annotated parameters, or
    ``params`` ((name, fx type) pairs, in kernarg order) for a ``body(**args)``.
    ``name``: the kernel's (None: FlyDSL's, after ``body``); ``grid``: the workgroups,
    an int or the name of the argument that holds them; ``attrs``: the kernel call's
    value_attrs."""
    if params is None:
        params = [
            (p.name, p.annotation) for p in inspect.signature(body).parameters.values()
        ]
    else:
        body = _with_params(body, params)
    kernel = flyc.kernel(name=name, known_block_size=[threads, 1, 1])(body)
    names = [n for n, _ in params]
    kw = {"value_attrs": attrs} if attrs else {}
    if grid is None:
        params, grid = params + [("i32_grid", fx.Int32)], "i32_grid"

    def launch(**a):
        workgroups = fx.Int64(a[grid]) if isinstance(grid, str) else grid
        kernel(*[a[n] for n in names], **kw).launch(
            grid=(workgroups, 1, 1), block=(threads, 1, 1), stream=a["stream"]
        )

    return flyc.jit(_with_params(launch, params + [("stream", fx.Stream)]))


def reload_kernargs(params, like=None):
    """The kernel's arguments ``params`` (as ``kernel_launcher`` took them) read again from
    the kernarg segment through an opaque base -> {name: value}: with loop-invariant
    arguments LLVM hoists every task kind's address math out of a persistent kernel's
    task loop and runs out of registers. A pointer argument takes the type of its value
    in ``like``."""
    # Raw intrinsic, asm and loads: FlyDSL 0.5.3 has no stable way to re-read a kernel
    # argument. Passing the args themselves raises the main kernel's SGPR spills from 9
    # to 151 and its VGPRs from 239 to 250 (gfx942 compile-only, every config).
    ptr4 = ir.Type.parse("!llvm.ptr<4>")
    seg = llvm.call_intrinsic(ptr4, "llvm.amdgcn.kernarg.segment.ptr", [], [], [])
    base = fx.Int64(
        llvm.inline_asm(
            T.i64,
            [llvm.ptrtoint(T.i64, seg)],
            "s_mov_b64 $0, $1",
            "=s,s",
            has_side_effects=True,
        )
    )
    args, off = {}, 0
    for name, ty in params:
        size = 8 if ty in (fx.Int64, fx.Pointer) else 4
        off = -(-off // size) * size
        raw = llvm.LoadOp(
            T.i64 if size == 8 else (T.f32 if ty is fx.Float32 else T.i32),
            llvm.inttoptr(ptr4, (base + fx.Int64(off)).ir_value()),
            alignment=size,
        ).result
        if ty is fx.Pointer:
            args[name] = fx.inttoptr(like[name].type, fx.Int64(raw))
        else:
            args[name] = ty(raw)
        off += size
    return args
