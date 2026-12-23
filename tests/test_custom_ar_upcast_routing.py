# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The host-side routes of the all-reduce into fp32 and of the fused all-reduce
+ short convolution. They cover which kernels
custom_all_reduce(x, out_dtype=fp32) takes above the Lamport one-shot's cap,
the cap each capture path takes, and the copy that a captured input they
cannot load in place gets. They also cover which captured outs are checked for
export, and the archs launch_fused_allreduce_short_conv runs on. No GPU or
process group is needed: the communicator is a stub and the ops are mocks.
"""

import re
from pathlib import Path

import pytest
import torch

from aiter.dist.device_communicators import custom_all_reduce as car
from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
from aiter.ops import custom_all_reduce as ops

CUH = Path(__file__).resolve().parents[1] / "csrc/include/custom_all_reduce.cuh"
FUSED_CU = Path(__file__).resolve().parents[1] / "csrc/kernels/fused_ar_short_conv.cu"


def _comm(is_gfx1250, world_size):
    """A communicator whose size gates admit every input and whose
    _all_reduce_out_of_place records (input dtype, out dtype)."""
    ca = CustomAllreduce.__new__(CustomAllreduce)
    ca.disabled = False
    ca._ptr = 0  # close() disposes nothing
    ca.world_size = world_size
    ca._is_gfx1250 = is_gfx1250
    ca.lamport_enabled = False
    ca._lamport_upcast_caps = car._UpcastCaps(0, 0)
    ca._IS_CAPTURING = False
    ca.calls = []
    ca.should_custom_ar = lambda inp, prefill_support=False: True
    ca._fits_custom_ar_size = lambda inp, prefill_support=False: True
    ca.select_lamport_ar = lambda inp: None
    ca._should_fly_oneshot = lambda inp, use_new, open_fp8_quant: False

    def out_of_place(inp, out_dtype, use_new, open_fp8_quant):
        ca.calls.append((inp.dtype, out_dtype))
        return torch.zeros(inp.shape, dtype=out_dtype)

    ca._all_reduce_out_of_place = out_of_place
    return ca


@pytest.mark.parametrize(
    "is_gfx1250,world_size,use_new,route",
    [
        (False, 2, True, "upcast"),
        (False, 4, True, "upcast"),
        (False, 8, True, "upcast"),
        (True, 2, True, "cast"),  # gfx1250's kernels have no upcast form
        (True, 4, True, "cast"),
        (True, 8, True, "cast"),
        (False, 6, True, "cast"),  # nor do 6 ranks
        (False, 8, False, "cast"),  # nor use_new off
    ],
)
def test_fp32_out_above_the_one_shot_cap(is_gfx1250, world_size, use_new, route):
    """Above the cap: the kernels into fp32 read the bf16 input, or the cast
    input goes to the plain all-reduce, custom_all_reduce(x.float())."""
    ca = _comm(is_gfx1250, world_size)
    x = torch.zeros(8, 512, dtype=torch.bfloat16)
    out = ca.custom_all_reduce(x, use_new, out_dtype=torch.float32)
    assert out.dtype == torch.float32
    want = (torch.bfloat16 if route == "upcast" else torch.float32, torch.float32)
    assert ca.calls == [want]


KIB = 1024


@pytest.mark.parametrize(
    "capturing,registered_path,nbytes,route",
    [
        # eager calls copy in: the copy-in entry, whatever the capture path
        (False, True, 288 * KIB, "one-shot"),
        (False, True, 288 * KIB + 16, "upcast"),
        (False, False, 288 * KIB, "one-shot"),
        # capture (and its warm-up) on the copy-in path
        (True, False, 288 * KIB, "one-shot"),
        (True, False, 288 * KIB + 16, "upcast"),
        # capture on the registered path: its own, smaller entry
        (True, True, 144 * KIB, "one-shot"),
        (True, True, 144 * KIB + 16, "upcast"),
        (True, True, 288 * KIB, "upcast"),
    ],
)
def test_fp32_cap_keyed_on_the_capture_path(
    monkeypatch, capturing, registered_path, nbytes, route
):
    """custom_all_reduce(x, out_dtype=fp32) takes the lamport one-shot up to
    the entry of the call's capture path: in capture, the path capture()
    agreed on; otherwise copy-in, as eager calls copy in."""
    ca = _comm(False, 4)
    ca.lamport_enabled = True
    ca._lamport_upcast_caps = car._UpcastCaps(144 * KIB, 288 * KIB)
    ca._IS_CAPTURING = capturing
    ca._register_for_capturing = registered_path
    one_shot = []
    monkeypatch.setattr(
        car.ops, "lamportAllReduce", lambda fa, inp, out, k: one_shot.append(k)
    )
    x = torch.zeros(nbytes // 2, dtype=torch.bfloat16)
    ca.custom_all_reduce(x, out_dtype=torch.float32)
    if route == "one-shot":
        assert one_shot == [1] and ca.calls == []
    else:
        assert one_shot == [] and ca.calls == [(torch.bfloat16, torch.float32)]


def _short_conv_operands():
    rows, dim = 8, 16
    bf16 = torch.bfloat16
    return {
        "_fa": 0,
        "inp": torch.zeros(rows, dim, dtype=bf16),
        "attention": torch.zeros(rows, dim, dtype=bf16),
        "weight": torch.zeros(dim, 4, dtype=bf16),
        "conv_state": torch.zeros(rows + 1, 3, dim, dtype=bf16),
        "conv_state_indices": torch.arange(1, rows + 1),
        "has_state": torch.ones(rows, dtype=torch.bool),
        "scale": 1.0,
    }


@pytest.mark.parametrize(
    "gfx,runs",
    [("gfx942", True), ("gfx950", True), ("gfx1250", False), ("gfx90a", False)],
)
def test_fused_short_conv_launcher_arch(monkeypatch, gfx, runs):
    """The launcher calls the op on gfx942 and gfx950 only, and raises
    elsewhere before any call."""
    calls = []
    # raising=False: a build without the check has no get_gfx_runtime here
    monkeypatch.setattr(ops, "get_gfx_runtime", lambda: gfx, raising=False)
    monkeypatch.setattr(ops, "fused_allreduce_short_conv", lambda *a: calls.append(a))
    if runs:
        ops.launch_fused_allreduce_short_conv(**_short_conv_operands())
        assert len(calls) == 1
    else:
        with pytest.raises(RuntimeError, match=f"not {gfx}"):
            ops.launch_fused_allreduce_short_conv(**_short_conv_operands())
        assert not calls


class _Store:
    """The store exchange of a communicator: records what this rank sends.
    The routes into fp32 must send nothing."""

    def __init__(self):
        self.sent = []

    def all_gather_object(self, obj):
        self.sent.append(obj)
        return [obj] * 4


def _capturing_comm(monkeypatch):
    """A communicator of four ranks inside a capture on the registered path,
    whose all_reduce records the input it gets and registered_input."""
    ca = CustomAllreduce.__new__(CustomAllreduce)
    ca.disabled = False
    ca._ptr = 0
    ca._IS_CAPTURING = True
    ca._register_for_capturing = True
    ca._pool = _Store()
    ca.calls = []
    ca._capture_registered = lambda inp: ca.enable_register_for_capturing

    def all_reduce(inp, *, out=None, use_new, open_fp8_quant, registered_input):
        ca.calls.append((inp, registered_input))
        return out

    ca.all_reduce = all_reduce
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    return ca


@pytest.mark.parametrize(
    "offset,out_dtype,copied",
    [
        (0, torch.float32, False),
        (1, torch.float32, True),  # 2B past an 8B boundary
        (2, torch.float32, True),  # 4B
        (4, torch.float32, False),  # 8B
        (1, torch.bfloat16, False),  # the plain all-reduce keeps its input
    ],
)
def test_captured_input_alignment(monkeypatch, offset, out_dtype, copied):
    """Into fp32 on the registered path, a captured input the kernels cannot
    load in place (not _UPCAST_LOAD_BYTES aligned) reaches the op as an
    aligned copy, which is registered. Each case registers its input, as
    every other rank does, and no case uses the store."""
    ca = _capturing_comm(monkeypatch)
    x = torch.arange(4096 + 8, dtype=torch.bfloat16)
    assert x.data_ptr() % 8 == 0  # kUpcastLoadBytes
    view = x[offset : offset + 4096]
    ca._all_reduce_out_of_place(view, out_dtype, True, False)
    [(inp, registered)] = ca.calls
    assert registered and ca._pool.sent == []
    if copied:
        assert inp.data_ptr() % 8 == 0 and inp.data_ptr() != view.data_ptr()
        assert torch.equal(inp, view)
    else:
        assert inp is view


@pytest.mark.parametrize("offset", [0, 1])  # on 8B; 2B past it
def test_unexportable_captured_input_raises_on_every_rank(monkeypatch, offset):
    """Into fp32 on the registered path, an input that cannot be IPC-exported
    raises whatever its address, so every rank fails at the same collective.
    A rank whose input is not aligned must not check its copy instead, which
    can be exported: it would go on to flush_graph_buffers alone."""
    ca = _capturing_comm(monkeypatch)
    del ca._capture_registered  # the export check itself
    x = torch.arange(4096 + 8, dtype=torch.bfloat16)
    view = x[offset : offset + 4096]
    lo = x.untyped_storage().data_ptr()
    hi = lo + x.untyped_storage().nbytes()
    monkeypatch.setattr(car, "_ipc_exportable", lambda ptr: not lo <= ptr < hi)
    with pytest.raises(RuntimeError, match="cannot be IPC-exported"):
        ca._all_reduce_out_of_place(view, torch.float32, True, False)
    assert ca.calls == []


@pytest.mark.parametrize("state", ["copy-in path", "eager", "warm-up"])
def test_upcast_input_not_copied(monkeypatch, state):
    """Into fp32, an input that is not _UPCAST_LOAD_BYTES aligned is not
    copied where nothing loads it in place. On the copy-in path the ranks
    agreed at capture start and in eager mode, it goes to the copy-in pool.
    In the warm-up before a capture the call returns zeros. No case copies a
    tensor or uses the store."""
    ca = _capturing_comm(monkeypatch)
    x = torch.ones(4096 + 8, dtype=torch.bfloat16)
    view = x[1:4097]

    def no_clone(*args, **kwargs):
        raise AssertionError("copied")

    monkeypatch.setattr(torch.Tensor, "clone", no_clone)
    if state == "copy-in path":
        ca._register_for_capturing = False
    elif state == "eager":
        ca._IS_CAPTURING = False
    else:
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    out = ca._all_reduce_out_of_place(view, torch.float32, True, False)
    assert ca._pool.sent == []
    if state == "warm-up":
        assert ca.calls == [] and out.dtype == torch.float32 and not out.any()
    else:
        [(inp, registered)] = ca.calls
        assert inp is view and not registered


def test_upcast_load_bytes_match_the_kernels():
    """_UPCAST_LOAD_BYTES is kUpcastLoadBytes of custom_all_reduce.cuh."""
    src = CUH.read_text()
    pack = re.search(r"constexpr int kUpcastPack = (\d+);", src)
    load = re.search(r"constexpr int kUpcastLoadBytes = kUpcastPack \* (\d+);", src)
    assert pack and load
    assert car._UPCAST_LOAD_BYTES == int(pack[1]) * int(load[1])


def test_fused_native_entry_checks_the_arch_before_the_communicator():
    """The exported aiter.fused_allreduce_short_conv rejects an arch outside
    FUSED_AR_SHORT_CONV_GFX before it reads _fa (on gfx1250, _fa is another class
    of another layout), not only through launch_fused_allreduce_short_conv:
    its get_gpu_arch() check comes before the first read of fa, and names the
    launcher's archs."""
    src = FUSED_CU.read_text()
    body = src[src.index("void fused_allreduce_short_conv(") :]
    first_read = body.index("fa->")
    assert "get_gpu_arch()" in body[:first_read], "arch check after the first read"
    archs = set(re.findall(r'arch != "(gfx\d+)"', body[:first_read]))
    assert archs == set(ops.FUSED_AR_SHORT_CONV_GFX)


@pytest.mark.parametrize("out_dtype,checked", [(torch.bfloat16, 1), (torch.float32, 0)])
def test_registered_capture_checks_out_only_where_peers_read_it(
    monkeypatch, out_dtype, checked
):
    """The registered path exports a same-dtype out at flush (write mode), so
    it is checked; the kernels into fp32 read no peer's output, so an fp32 out
    is not."""
    ca = CustomAllreduce.__new__(CustomAllreduce)
    ca.disabled = False
    ca._ptr = 0
    ca._is_gfx1250 = False
    outs = []
    ca._capture_registered = lambda t: outs.append(t) or True
    ca._ops_all_reduce = lambda *args: None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    inp = torch.zeros(4, 8, dtype=torch.bfloat16)
    out = torch.empty(4, 8, dtype=out_dtype)
    ca.all_reduce(inp, out=out, registered_input=True)
    assert len(outs) == checked and all(t is out for t in outs)
