# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Which kernel takes fused_allreduce_rmsnorm(_quant). gfx1250 TP4: the Gluon
all_reduce_rmsnorm_per_token_quant, the Lamport one-shot (FP8 in the same kernel),
the Gluon all_reduce_rmsnorm_quant, the barrier fused kernel or the split path. gfx9
TP8: the opt-in routes, the Lamport one-shot / two-shot (no quant) or the custom
fused kernel. No GPU or process group is needed: the production gates run on a stub
communicator and the kernels are mocks.
"""

from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from aiter import dtypes
from aiter.dist import ar_rms_quant, parallel_state
from aiter.dist.device_communicators import communicator_cuda as cc
from aiter.dist.device_communicators import custom_all_reduce as car
from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
from aiter.ops.enum import QuantType

CALLS = torch.zeros(2 * 8192 + 1, dtype=torch.int32)  # all_reduce_init(4 MiB)
CAP = cc._GLUON_AR_NORM_MAX_TOKENS


@pytest.mark.parametrize(
    "case,m,n,lamport,expected",
    [
        ("ok", 16, 6152, False, True),
        ("ok", CAP, 6144, True, True),
        ("ok", CAP + 1, 6144, True, False),  # Lamport is faster past CAP rows
        ("ok", CAP + 1, 6144, False, True),
        ("ok", 340, 6152, False, True),  # 4 MiB
        ("ok", 341, 6152, False, False),
        ("ok", 16, 6148, False, False),  # hidden % 8
        ("ok", 1, 32768, False, False),  # more than 32 waves
        ("ok", 8192, 8, False, True),  # every chunk of the inboxes
        ("ok", 8193, 8, False, False),
        ("fp16", 16, 6152, False, False),
        ("strided", 16, 6152, False, False),
        ("off", 16, 6152, False, False),
        ("misaligned", 16, 6152, False, True),  # copied: no rank leaves the path
    ],
)
def test_gluon_ar_norm_gates(case, m, n, lamport, expected):
    dtype = torch.float16 if case == "fp16" else torch.bfloat16
    x = torch.zeros(m * n + 1, dtype=dtype)[1:].view(m, n)
    if case != "misaligned":
        x = torch.zeros((m, n), dtype=dtype)
    residual = torch.zeros((m, 2 * n), dtype=dtype)[:, ::2]
    if case != "strided":
        residual = torch.zeros_like(x)
    comm = SimpleNamespace(gluon_ar_plain=None if case == "off" else ("in", CALLS))
    weight = torch.ones(n, dtype=dtype)
    assert cc._use_gluon_ar_norm(comm, x, residual, weight, lamport) == expected


@pytest.mark.parametrize(
    "quant,m,n,emit_bf16,gluon,expected",
    [
        (False, 1, 6144, False, True, "gluon_norm"),
        (False, CAP, 6144, False, True, "gluon_norm"),
        (False, CAP + 1, 6144, False, True, "lamport"),
        (False, 16, 6144, False, False, "lamport"),
        (False, 16, 4096, False, True, "gluon_fused"),  # power-of-2 hidden
        (False, 340, 6152, False, True, "gluon_norm"),  # not a Lamport hidden
        (False, 341, 6152, False, True, "custom_fused"),  # past 4 MiB
        (True, 1, 6144, False, True, "gluon_norm"),
        (True, CAP + 1, 6144, False, True, "lamport"),
        (True, 16, 6144, True, True, "lamport"),  # only Lamport has the bf16 out
        (True, 16, 6144, False, False, "lamport"),
        (True, 16, 4096, False, True, "gluon_norm"),
        (True, 682, 6144, False, True, "lamport"),  # 8 MiB, the TP4 Lamport cap
        (True, 683, 6144, False, True, "custom_fused"),
        (True, 513, 8192, False, True, "split"),
        (True, 341, 6152, False, True, "split"),
    ],
)
def test_ar_norm_precedence(quant, m, n, emit_bf16, gluon, expected):
    x = torch.zeros((m, n), dtype=torch.bfloat16)
    weight = torch.ones(n, dtype=torch.bfloat16)
    scale = torch.ones((m, 1))
    ca = SimpleNamespace(
        disabled=False,
        has_old_arch_fused_kernels=False,
        _is_gfx1250=True,
        _lamport_max_bytes=8 << 20,
        _fly_rms=None,
        should_custom_ar=lambda *args: True,
        lamport_fused_ar_rms=Mock(return_value=(x, x)),
        lamport_fused_ar_rms_quant=Mock(
            side_effect=lambda *args: (x, x, scale, x)[: 4 if args[-1] else 3]
        ),
        custom_fused_ar_rms=Mock(return_value=(x, x)),
        custom_fused_ar_rms_quant=Mock(return_value=(x, x, scale)),
    )
    for name in (
        "can_fuse_ar_rms",
        "should_fuse_ar_rms",
        "should_lamport_ar_rms",
        "should_fly_allreduce_rmsnorm",
    ):
        setattr(ca, name, MethodType(getattr(CustomAllreduce, name), ca))
    comm = SimpleNamespace(
        ca_comm=ca,
        qr_comm=None,
        world_size=4,
        cpu_group="group",
        gluon_ar=("fused_inboxes", "fused_calls") if gluon else None,
        gluon_ar_plain=("inboxes", CALLS) if gluon else None,
        _ar_quant_max_bytes=-1,
        _ar_quant_no_prefill_max_bytes=-1,
        _ar_1stage_max_bytes=-1,
        _ar_1stage_override=None,
        all_reduce=Mock(return_value=x),
        fused_allreduce_rmsnorm=Mock(return_value=(x, x)),
    )
    epilogue = Mock(return_value=(x, x, scale) if quant else (x, x))
    gluon_fused = Mock(return_value=(x, x))
    with patch(
        "aiter.ops.triton.comms.all_reduce.all_reduce_rmsnorm_per_token_quant",
        epilogue,
    ), patch(
        "aiter.ops.triton.comms.fused.all_reduce_rmsnorm_quant.all_reduce_rmsnorm_quant",
        gluon_fused,
    ), patch(
        "aiter.rmsnorm2d_fwd_with_add"
    ) as split_norm, patch.object(
        cc, "get_hip_quant", return_value=Mock(return_value=(x, scale))
    ):
        if quant:
            result = cc.CudaCommunicator.fused_allreduce_rmsnorm_quant(
                comm, x, x, weight, 1e-6, emit_bf16=emit_bf16
            )
            assert len(result) == (4 if emit_bf16 else 3)
        else:
            cc.CudaCommunicator.fused_allreduce_rmsnorm(comm, x, x, weight, 1e-6)
    taken = {
        "gluon_norm": epilogue.called,
        "gluon_fused": gluon_fused.called,
        "lamport": ca.lamport_fused_ar_rms.called
        or ca.lamport_fused_ar_rms_quant.called,
        "custom_fused": ca.custom_fused_ar_rms.called
        or ca.custom_fused_ar_rms_quant.called,
        "split": split_norm.called or comm.fused_allreduce_rmsnorm.called,
    }
    assert taken == {path: path == expected for path in taken}, taken
    if expected == "gluon_norm":
        assert epilogue.call_args.args[3:] == (1e-6, False)
        kwargs = epilogue.call_args.kwargs
        assert kwargs.pop("calls") is CALLS
        assert kwargs == {"quant": quant, "group": "group", "inboxes": "inboxes"}
    if expected == "lamport" and quant:
        args = ca.lamport_fused_ar_rms_quant.call_args.args
        assert args[3:] == (1e-6, False, emit_bf16)


@pytest.mark.parametrize(
    "m,n,gluon,expected",
    [
        (1, 6144, True, "lamport"),  # Lamport first wherever it runs
        (128, 6144, True, "lamport"),
        (129, 6144, True, "lamport"),
        (1, 7168, True, "lamport"),
        (2048, 1024, True, "lamport"),  # 4 MiB
        (4096, 1024, True, "lamport"),  # 8 MiB, the TP4 Lamport cap
        (4097, 1024, True, "split"),  # the Gluon power-of-2 kernel and the quant
        (513, 4096, True, "lamport"),
        (1, 6144, False, "lamport"),
        (682, 6144, False, "lamport"),  # 8 MiB, the TP4 Lamport cap
        (683, 6144, False, "split"),
        (16, 2880, True, "gluon"),  # not a Lamport hidden
        (16, 2880, False, "split"),
    ],
)
def test_mxfp8_route(m, n, gluon, expected):
    x = torch.zeros((m, n), dtype=torch.bfloat16)
    weight = torch.ones(n, dtype=torch.bfloat16)
    out = (x, x, x)
    ca = SimpleNamespace(
        disabled=False,
        _is_gfx1250=True,
        _lamport_max_bytes=8 << 20,
        lamport_fused_ar_rms_quant=Mock(return_value=out),
    )
    ca.should_lamport_ar_rms = MethodType(CustomAllreduce.should_lamport_ar_rms, ca)
    comm = SimpleNamespace(
        ca_comm=ca,
        cpu_group="group",
        gluon_ar=("fused_inboxes", "fused_calls") if gluon else None,
        gluon_ar_plain=("inboxes", CALLS) if gluon else None,
        fused_allreduce_rmsnorm=Mock(return_value=(x, x)),
    )
    gluon_op = Mock(return_value=out)
    with patch(
        "aiter.ops.triton.comms.all_reduce.all_reduce_rmsnorm_mxfp8_quant", gluon_op
    ), patch("aiter.ops.quant.per_1x32_mx_quant_hip", return_value=(x, x)) as quant:
        cc.CudaCommunicator.fused_allreduce_rmsnorm_group_quant(
            comm, x, x, weight, 1e-6, "mxfp8"
        )
    taken = {
        "gluon": gluon_op.called,
        "lamport": ca.lamport_fused_ar_rms_quant.called,
        "split": quant.called and comm.fused_allreduce_rmsnorm.called,
    }
    assert taken == {path: path == expected for path in taken}, taken
    if expected == "lamport":
        call = ca.lamport_fused_ar_rms_quant.call_args
        assert call.args[3:] == (1e-6, False)
        assert call.kwargs == {"quant": ar_rms_quant.GROUP_QUANTS["mxfp8"]}
    if expected == "split":
        kwargs = quant.call_args.kwargs
        assert kwargs == {"quant_dtype": dtypes.fp8, "scale_type": dtypes.fp8_e8m0}


def gfx9_stub(x, cap=2 << 20):
    """A gfx9 TP8 communicator with the production gates and mocked kernels; the
    C++ picker (car.ops.fused_allreduce_rmsnorm_lamport_kernel) is the caller's to patch.
    """
    scale = torch.ones((x.shape[0], 1))
    ca = SimpleNamespace(
        disabled=False,
        has_old_arch_fused_kernels=True,
        _is_gfx1250=False,
        _lamport_max_bytes=0,
        _lamport_gfx9_rms_max_bytes=cap,
        _ptr=0,
        _fly_rms=None,
        should_custom_ar=lambda *args: True,
        lamport_fused_ar_rms=Mock(return_value=(x, x)),
        lamport_fused_ar_rms_quant=Mock(return_value=(x, x, scale)),
        custom_fused_ar_rms=Mock(return_value=(x, x)),
        custom_fused_ar_rms_quant=Mock(return_value=(x, x, scale)),
    )
    for name in (
        "can_fuse_ar_rms",
        "should_fuse_ar_rms",
        "should_lamport_ar_rms",
        "should_fly_allreduce_rmsnorm",
        "should_fly_pull_rmsnorm",
    ):
        setattr(ca, name, MethodType(getattr(CustomAllreduce, name), ca))
    comm = SimpleNamespace(
        ca_comm=ca,
        qr_comm=None,
        world_size=8,
        cpu_group="group",
        gluon_ar=None,
        gluon_ar_plain=None,
        _ar_quant_max_bytes=-1,
        _ar_quant_no_prefill_max_bytes=-1,
        _ar_1stage_max_bytes=-1,
        _ar_1stage_override=None,
        all_reduce=Mock(return_value=x),
        fused_allreduce_rmsnorm=Mock(return_value=(x, x)),
    )
    return ca, comm


@pytest.mark.parametrize(
    "gfx1250,opt_in,expected",
    [
        (False, None, "lamport"),
        (False, "fly_pull", "fly_pull"),
        (False, "flydsl", "flydsl"),
        (False, "quick_reduce", "quick_reduce"),
        # gfx1250: the Lamport one-shot stays ahead of them
        (True, "fly_pull", "lamport"),
        (True, "flydsl", "lamport"),
        (True, "quick_reduce", "lamport"),
    ],
)
def test_opt_in_routes_win_over_gfx9_lamport(gfx1250, opt_in, expected):
    # 896 KiB: past the one-stage kernel's size, where quick-reduce may run
    x = torch.zeros((64, 7168), dtype=torch.bfloat16)
    weight = torch.ones(7168, dtype=torch.bfloat16)
    ca, comm = gfx9_stub(x)
    if gfx1250:
        ca._is_gfx1250, ca._lamport_max_bytes = True, 8 << 20
    ca.should_fly_pull_rmsnorm = lambda *args: opt_in == "fly_pull"
    ca.fly_pull_rmsnorm = Mock(return_value=(x, x))
    ca.should_fly_allreduce_rmsnorm = lambda *args: opt_in == "flydsl"
    ca.fly_allreduce_rmsnorm = Mock(return_value=(x, x))
    comm.qr_comm = SimpleNamespace(
        disabled=False,
        should_fly_allreduce_rmsnorm=lambda *args: False,
        should_quick_allreduce_rmsnorm=lambda *args: opt_in == "quick_reduce",
        quick_all_reduce_rmsnorm=Mock(return_value=(x, x)),
    )
    with patch.object(
        car.ops, "fused_allreduce_rmsnorm_lamport_kernel", Mock(return_value=2)
    ):
        cc.CudaCommunicator.fused_allreduce_rmsnorm(
            comm, x, x, weight, 1e-6, gemma_norm=opt_in == "fly_pull"
        )
    taken = {
        "fly_pull": ca.fly_pull_rmsnorm.called,
        "flydsl": ca.fly_allreduce_rmsnorm.called,
        "quick_reduce": comm.qr_comm.quick_all_reduce_rmsnorm.called,
        "lamport": ca.lamport_fused_ar_rms.called,
    }
    assert taken == {path: path == expected for path in taken}, taken


def test_gfx9_quant_routes_never_take_lamport():
    """The gfx9 Lamport kernels have no quant epilogue: where the plain route takes
    them, the per-token and mxfp8 routes do not."""
    x = torch.zeros((4, 7168), dtype=torch.bfloat16)
    weight = torch.ones(7168, dtype=torch.bfloat16)
    ca, comm = gfx9_stub(x)
    with patch.object(
        car.ops, "fused_allreduce_rmsnorm_lamport_kernel", Mock(return_value=1)
    ), patch("aiter.rmsnorm2d_fwd_with_add"), patch.object(
        cc, "get_hip_quant", return_value=Mock(return_value=(x, x[:, :1]))
    ), patch(
        "aiter.ops.quant.per_1x32_mx_quant_hip", return_value=(x, x)
    ):
        assert ca.should_lamport_ar_rms(x, x, weight, 7168)
        cc.CudaCommunicator.fused_allreduce_rmsnorm_quant(comm, x, x, weight, 1e-6)
        assert ca.custom_fused_ar_rms_quant.called
        cc.CudaCommunicator.fused_allreduce_rmsnorm_group_quant(
            comm, x, x, weight, 1e-6, "mxfp8"
        )
    assert not ca.lamport_fused_ar_rms_quant.called


@pytest.mark.parametrize(
    "arch,tp,env,expected",
    [
        ("gfx950", 8, None, 2 << 20),
        ("gfx950", 4, None, 2 << 20),
        ("gfx950", 2, None, 2 << 20),
        ("gfx942", 8, None, 0),  # gfx942 is not measured
        ("gfx950", 8, "0", 0),
        ("gfx942", 4, "65536", 65536),
    ],
)
def test_gfx9_lamport_rms_cap(monkeypatch, arch, tp, env, expected):
    env_name = car._LAMPORT_GFX9_RMS_MAX_SIZE_ENV
    if env is None:
        monkeypatch.delenv(env_name, raising=False)
    else:
        monkeypatch.setenv(env_name, env)
    # gfx1250's knob leaves the gfx9 cap alone
    monkeypatch.setenv(car._LAMPORT_AR_RMS_MAX_SIZE_ENV, "16777216")
    defaults = car._LAMPORT_GFX9_RMS_MAX_BYTES.get(arch, {})
    got = car._resolve_lamport_ar_rms_max_size(tp, defaults, env_name)
    assert got == expected


@pytest.mark.parametrize("quant", [None, "mxfp8"])
def test_the_lamport_wrapper_lays_out_the_quant_outputs(quant):
    """One Lamport wrapper for every quant epilogue: per-token without ``quant``,
    a group quant's outputs from its spec; the C++ entry gets no bf16/fp16
    output pointer unless emit_bf16."""
    x = torch.zeros((5, 6144), dtype=torch.bfloat16)
    weight = torch.ones(6144, dtype=torch.bfloat16)
    spec = None if quant is None else ar_rms_quant.GROUP_QUANTS[quant]
    ca = SimpleNamespace(_ptr=0)
    with patch.object(
        car.ops, "fused_allreduce_rmsnorm_quant_lamport_gfx1250", create=True
    ) as op:
        out, res_out, scale = CustomAllreduce.lamport_fused_ar_rms_quant(
            ca, x, x, weight, 1e-6, True, quant=spec
        )
    args = op.call_args.args
    assert args[3] is res_out and args[4] is out and args[5] is scale
    assert args[-1] == 0
    if spec is None:
        assert (out.dtype, scale.shape, scale.dtype) == (
            dtypes.fp8,
            (5, 1),
            torch.float32,
        )
    else:
        assert (out.dtype, scale.shape, scale.dtype) == (
            spec.quant_dtype,
            (5, 6144 // spec.group_size),
            spec.scale_dtype,
        )


def test_the_lamport_wrapper_writes_bf16_only_with_the_per_token_quant():
    x = torch.zeros((5, 6144), dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        CustomAllreduce.lamport_fused_ar_rms_quant(
            SimpleNamespace(_ptr=0),
            x,
            x,
            torch.ones(6144, dtype=torch.bfloat16),
            1e-6,
            emit_bf16=True,
            quant=ar_rms_quant.GROUP_QUANTS["mxfp8"],
        )


@pytest.mark.parametrize(
    "quant_type,quant_dtype,expected",
    [
        # Each supported pair, in every spelling the API takes.
        ("per_token", None, "per_token"),
        ("fp8", None, "per_token"),
        (QuantType.per_Token, None, "per_token"),
        (QuantType.per_Token, dtypes.fp8, "per_token"),
        ("per_group", None, "per_group"),
        ("per_1x128", dtypes.fp8, "per_group"),
        (QuantType.per_1x128, None, "per_group"),
        ("per_1x32", None, "mxfp4"),  # FP4: what per_1x32 meant before quant_dtype
        ("mxfp4", None, "mxfp4"),
        (QuantType.per_1x32, dtypes.fp4x2, "mxfp4"),
        (QuantType.per_1x32, dtypes.fp8, "mxfp8"),
        (QuantType.per_1x32.value, dtypes.fp8, "mxfp8"),
        ("per_1x32", dtypes.fp8, "mxfp8"),
        ("MXFP8", None, "mxfp8"),
        ("mxfp8", dtypes.fp8, "mxfp8"),
        # A format name and another element type; pairs no route takes; names
        # the fused op does not take.
        ("mxfp8", dtypes.fp4x2, ValueError),
        ("fp8", dtypes.fp4x2, ValueError),
        (QuantType.per_Token, dtypes.fp4x2, ValueError),
        (QuantType.per_1x128, dtypes.fp4x2, ValueError),
        ("per_1x32", torch.bfloat16, ValueError),
        ("nvfp4", None, ValueError),
        (QuantType.No, None, ValueError),
    ],
)
def test_quant_type_and_dtype_pick_one_route(quant_type, quant_dtype, expected):
    pick = ar_rms_quant.canonical_quant_type
    if expected is ValueError:
        with pytest.raises(ValueError):
            pick(quant_type, quant_dtype)
    else:
        assert pick(quant_type, quant_dtype) == expected


def test_each_group_quant_route_is_its_pair():
    """A group quant's spec and the (granularity, element type) pair the public API
    maps to it say the same: per_1xN with N its group size, the same element type."""
    quants = ar_rms_quant.QUANTS
    pairs = {route: pair for pair, route in quants.items()}
    for key, spec in ar_rms_quant.GROUP_QUANTS.items():
        granularity, quant_dtype = pairs[key]
        assert granularity == f"per_1x{spec.group_size}"
        assert quant_dtype == spec.quant_dtype


def test_the_group_quant_fake_follows_its_spec():
    x = torch.zeros((5, 6144), dtype=torch.bfloat16)
    out, res_out, scale = parallel_state.fused_allreduce_rmsnorm_group_quant_fake(
        x, x, torch.ones(6144, dtype=torch.bfloat16), 1e-6, "tp", "mxfp8"
    )
    assert (out.shape, out.dtype) == (x.shape, dtypes.fp8)
    assert (res_out.shape, res_out.dtype) == (x.shape, x.dtype)
    assert (scale.shape, scale.dtype) == ((5, 6144 // 32), dtypes.fp8_e8m0)


@pytest.mark.parametrize(
    "gemma_norm, served, expected",
    [(True, True, "pull"), (True, False, "split"), (False, True, "split")],
)
def test_the_mxfp8_pull_route_hands_back_out_residual_scale(
    gemma_norm, served, expected
):
    """Gemma MXFP8 where the pull engine serves the call: its one launch, its
    ``(codes, scales, residual_out)`` handed back in the group-quant order
    ``(out, residual_out, scale)``; otherwise the AR + RMSNorm and the quant."""
    x = torch.zeros((8, 6144), dtype=torch.bfloat16)
    weight = torch.ones(6144, dtype=torch.bfloat16)
    codes, scales, res = object(), object(), object()
    ca = SimpleNamespace(
        disabled=False,
        _is_gfx1250=False,
        should_lamport_ar_rms=Mock(return_value=False),
        should_fly_pull_rmsnorm=Mock(return_value=served),
        fly_pull_rmsnorm_mxfp8=Mock(return_value=(codes, scales, res)),
    )
    comm = SimpleNamespace(
        ca_comm=ca,
        cpu_group="group",
        gluon_ar=None,
        gluon_ar_plain=None,
        fused_allreduce_rmsnorm=Mock(return_value=(x, x)),
    )
    with patch("aiter.ops.quant.per_1x32_mx_quant_hip", return_value=(x, x)) as quant:
        got = cc.CudaCommunicator.fused_allreduce_rmsnorm_group_quant(
            comm, x, x, weight, 1e-6, "mxfp8", gemma_norm=gemma_norm
        )
    if expected == "pull":
        assert got == (codes, res, scales)
        assert ca.fly_pull_rmsnorm_mxfp8.call_args.args == (x, x, weight, 1e-6)
        assert ca.should_fly_pull_rmsnorm.call_args.kwargs == {"mxfp8": True}
        assert not quant.called and not comm.fused_allreduce_rmsnorm.called
    else:
        assert not ca.fly_pull_rmsnorm_mxfp8.called
        assert quant.called and comm.fused_allreduce_rmsnorm.called
