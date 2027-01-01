# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The three HIP launches of the one-pass FlashKDA and the plan that they share
(``Plan`` in ``kda_hip.h``): the 32-row chunks of all prompts, cut into bins.

Every launch has a build for each kind of plan. "": any bin may cut prompts.
"whole": no bin cuts a prompt. "mixed": a prompt that is cut has bins of its own, the
other bins hold whole prompts. Whole prompts need no scan: the chain writes their states.
"short": as whole, for short bins. The chain does the work of the output launch, too."""

import bisect
import ctypes
import functools
import itertools
import os

import torch

CHUNK = 32
MAX_BINS, MAX_SEQS = 21, 32
# Bytes per head: raw outputs of a chunk, maps and start state of a segment.
CHUNK_BYTES, RECORD_BYTES, START_BYTES = 16384, 98816, 32768
_i32, _u32, _u64 = ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint64
_f32, _vp = ctypes.c_float, ctypes.c_void_p


def _struct(name, *fields):
    names = [(n, kind) for text, kind in fields for n in text.split()]
    return type(name, (ctypes.Structure,), {"_fields_": names})


Plan = _struct(
    "Plan",
    ("bins seqs", _i32),
    ("seq", _u32 * (MAX_SEQS + 1)),
    ("first", _u32 * (MAX_BINS + 1)),
    ("span", _u32 * MAX_SEQS),
)
ChainArgs = _struct(
    "ChainArgs",
    ("q k g v beta a_log dt_bias out maps ck_off ck_rows", _vp),
    ("scale lower_bound", _f32),
    ("row_bytes", _u32),
    ("ckpt", _i32),
    ("plan", Plan),
    ("state slot has ck_state", _vp),
    ("stride ck_stride", _u64),
    ("gate w fin", _vp),
    ("eps", _f32),
)
ScanArgs = _struct(
    "ScanArgs",
    ("maps start state slot has ck_state ck_off ck_rows", _vp),
    ("stride ck_stride", _u64),
    ("heads ckpt", _i32),
    ("plan", Plan),
    ("picks", _i32),
    ("pick", _u32 * MAX_SEQS),
)
OutputArgs = _struct(
    "OutputArgs",
    ("raw start gate w out", _vp),
    ("eps", _f32),
    ("row_bytes", _u32),
    ("split", _i32),
    ("plan", Plan),
)
_KERNELS = {ChainArgs: "chain", ScanArgs: "scan", OutputArgs: "output"}
_BUILDS = ("chain", "scan", "output", "chain_whole", "output_whole")
_BUILDS += ("chain_mixed", "scan_mixed", "output_mixed", "chain_short")


@functools.cache
def load():
    """The library. It stays loaded: a captured graph may replay its kernels."""
    here = os.path.dirname(os.path.abspath(__file__))
    lib = ctypes.CDLL(os.path.join(here, "libkda_prefill.so"))
    for name in _BUILDS:
        getattr(lib, f"kda_prefill_{name}_launch").argtypes = [_vp, _i32, _vp]
    for args, name in _KERNELS.items():
        if getattr(lib, f"kda_prefill_{name}_args_size")() != ctypes.sizeof(args):
            raise ImportError("libkda_prefill.so and flash_kda_hip.py do not match")
    return lib


def make_plan(lens, first):
    """Prompts of ``lens`` tokens. ``first``: the first chunk of every bin, then
    the number of chunks."""
    plan = Plan(bins=len(first) - 1, seqs=len(lens))
    plan.first[: len(first)] = first
    tokens = [0, *itertools.accumulate(lens)]
    chunks = [0, *itertools.accumulate((n + CHUNK - 1) // CHUNK for n in lens)]
    plan.seq[: len(chunks)] = [c | t << 16 for c, t in zip(chunks, tokens)]
    for q, (chunk, end) in enumerate(itertools.pairwise(chunks)):
        b = bisect.bisect_right(first, chunk) - 1
        plan.span[q] = b | bisect.bisect_left(first, end) - b << 16
    return plan


def _launch(args, heads, kind):
    name = f"kda_prefill_{_KERNELS[type(args)]}" + (kind and "_" + kind)
    stream = torch.cuda.current_stream().cuda_stream
    if error := getattr(load(), f"{name}_launch")(ctypes.byref(args), heads, stream):
        raise RuntimeError(f"{name}: HIP error {error}")
    return name, args, heads


# Address in a launch -> name in ``repeatable``, if it is another one
_NAMES = {
    "a_log": "A_log",
    "w": "norm_weight",
    "gate": "out_gate",
    "fin": "out",
    "state": "state_cache",
    "slot": "state_indices",
    "has": "has_initial_state",
    "ck_state": "checkpoint_state",
    "ck_off": "checkpoint_offsets",
    "ck_rows": "checkpoint_state_indices",
}


def repeatable(launches, address):
    """What ``repeat`` needs to do these launches again with other addresses. None if they
    used an address that is not in ``address``, a dict by name."""
    steps = []
    for name, args, heads in launches:
        names = _NAMES | {"out": "raw"} if type(args) is ChainArgs else _NAMES
        fields = [f for f, kind in args._fields_ if kind is _vp and getattr(args, f)]
        fields = [(f, names.get(f, f)) for f in fields]
        if any(address.get(source) != getattr(args, f) for f, source in fields):
            return None
        launch = getattr(load(), f"{name}_launch")
        steps.append((name, launch, type(args), bytes(args), fields, heads))
    return steps


def repeat(steps, address):
    """The launches of ``repeatable`` with the addresses of another call."""
    stream = torch.cuda.current_stream().cuda_stream
    for name, launch, kind, data, fields, heads in steps:
        args = kind.from_buffer_copy(data)
        for field, source in fields:
            setattr(args, field, address[source])
        if error := launch(ctypes.byref(args), heads, stream):
            raise RuntimeError(f"{name}: HIP error {error}")


def _ptr(*tensors):
    return [None if t is None else t.data_ptr() for t in tensors]


def _ckpt(offsets, rows):
    return 0 if offsets is None else 1 if rows.dtype == torch.int32 else 2


def _strides(state_cache, ckpt_state):
    return [0 if t is None else t.stride(0) * 4 for t in (state_cache, ckpt_state)]


def onepass_chain(
    q, k, g, v, beta, A_log, dt_bias, raw, maps, state_cache, state_indices,
    has_initial_state, ckpt_state, ckpt_offsets, ckpt_rows, scale, lower_bound,
    plan, heads, kind="", out=None, out_gate=None, norm_weight=None, norm_eps=0.0,
):  # fmt: skip
    """Launch 1: the raw outputs of every segment from state 0 and from the
    identity, and its maps. For whole prompts the raw outputs from their start
    states, their final states and checkpoints. ``out`` and what belongs to it: only
    for short bins, the output of the layer."""
    ptr = _ptr(q, k, g, v, beta, A_log, dt_bias, raw, maps, ckpt_offsets, ckpt_rows)
    pitch, ckpt = beta.stride(1) * 2, _ckpt(ckpt_offsets, ckpt_rows)
    states = _ptr(state_cache, state_indices, has_initial_state, ckpt_state)
    states += _strides(state_cache, ckpt_state)
    last = _ptr(out_gate, norm_weight, out)
    args = ChainArgs(
        *ptr, scale, lower_bound, pitch, ckpt, plan, *states, *last, norm_eps
    )
    return _launch(args, heads, kind)


def onepass_scan(
    maps, start, state_cache, state_indices, has_initial_state,
    ckpt_state, ckpt_offsets, ckpt_rows, plan, heads, kind="",
):  # fmt: skip
    """Launch 2: the start state of every segment, the final states and the
    checkpoints of all prompts, or of those that a mixed plan cuts."""
    ptr = _ptr(maps, start, state_cache, state_indices, has_initial_state)
    ptr += _ptr(ckpt_state, ckpt_offsets, ckpt_rows)
    strides, ckpt = _strides(state_cache, ckpt_state), _ckpt(ckpt_offsets, ckpt_rows)
    pick = [q for q in range(plan.seqs) if plan.span[q] >> 16 > 1] if kind else []
    args = ScanArgs(*ptr, *strides, heads, ckpt, plan, len(pick))
    args.pick[: len(pick)] = pick
    return _launch(args, heads, kind)


def onepass_output(
    raw, start, out, out_gate, norm_weight, norm_eps, plan, heads, split, kind=""
):  # fmt: skip
    """Launch 3: ``out`` = o_b + O_A h, or o_b for whole prompts, then the RMS norm
    and the output gate. ``2**split`` workgroups for each bin and head. If all prompts
    are whole, the bins need not be those of the chain."""
    ptr = _ptr(raw, start, out_gate, norm_weight, out)
    pitch = out_gate.stride(1) * 2
    return _launch(OutputArgs(*ptr, norm_eps, pitch, split, plan), heads, kind)
