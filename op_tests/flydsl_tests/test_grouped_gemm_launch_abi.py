# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""CPU regression tests for grouped GEMM's host C ABI (issue #7241)."""

import ctypes
import inspect

import pytest
import torch

pytest.importorskip("flydsl.compiler")

from flydsl.compiler.jit_executor import CallState
from flydsl.compiler.jit_function import _build_call_spec

from aiter.ops.flydsl import grouped_gemm_mxfp4 as grouped
from aiter.ops.flydsl.kernels import tensor_shim
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.types import Stage2ScatterContext
from aiter.ops.flydsl.kernels.mxfp4_preshuffle_gfx1250_tdm import (
    launch_gemm_a8w4_tdm,
    launch_gemm_a8w4_tdm_ep,
)
from aiter.ops.flydsl.kernels.shared_expert_gfx1250 import launch_shared_gemm2_ep

_ADDRESS_ARGS = (
    "arg_c",
    "arg_a",
    "arg_b",
    "arg_scale_a",
    "arg_scale_b",
    "arg_m_tile_map",
    "arg_bias",
    "arg_quant_scale",
    "arg_ep_row_map",
    "arg_loc_phase",
)


@pytest.fixture
def dispatch(monkeypatch):
    """Exercise the real host C ABI while replacing GPU compilation/execution."""
    # A miss of the bound launcher's AOT cache takes the JIT path stubbed
    # below instead of building the entry.
    monkeypatch.setenv("AITER_FLYDSL_AOT_RUNTIME_BUILD", "0")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    compiled = []
    launches = []

    def compile_and_run(exe, *args):
        # The ep-scatter variant has its own launcher of the same function.
        assert exe in (
            launch_gemm_a8w4_tdm,
            launch_gemm_a8w4_tdm_ep(),
            launch_shared_gemm2_ep(),
        )
        signature = inspect.signature(exe.func)
        names = tuple(signature.parameters)
        assert len(names) == len(args)
        assert ("shared_down" in names) == (exe is launch_shared_gemm2_ep())
        slots = _build_call_spec(signature, args)
        address_slots = {
            names[index]: ctype
            for index, ctype, _fill in slots
            if index >= 0 and names[index] in _ADDRESS_ARGS
        }
        state = CallState(slots, lambda _packed: None)

        def dispatch(*live_args):
            state(live_args)
            launches.append(
                {
                    names[index]: storage.value
                    for (index, _ctype, _fill), storage in zip(
                        slots, state._tls.storages
                    )
                    if index >= 0
                }
            )

        compiled.append(dispatch)
        dispatch(*args)
        assert address_slots == dict.fromkeys(_ADDRESS_ARGS, ctypes.c_void_p)
        assert not any(
            index >= 0 and names[index] == "ep_arena_handle"
            for index, _ctype, _fill in slots
        )
        return dispatch

    monkeypatch.setattr(tensor_shim, "_compile_and_run", compile_and_run)
    for launcher in (
        launch_gemm_a8w4_tdm,
        launch_gemm_a8w4_tdm_ep(),
        launch_shared_gemm2_ep(),
    ):
        monkeypatch.setattr(launcher, "_cf_by_specialization", {}, raising=False)
    return compiled, launches


@pytest.mark.parametrize("ep_quant_bits", [None, 0, 4, 8])
@pytest.mark.parametrize("use_default_buffers", [False, True])
def test_large_buffers_pack_on_first_and_cached_calls(
    dispatch, ep_quant_bits, use_default_buffers
):
    # Meta tensors exercise multi-billion-element dimensions without allocating
    # GPU memory. Arena addresses remain constexprs and are not ABI slots.
    compiled, launches = dispatch
    arena_handle = 132319086288896

    def meta(shape, dtype=torch.uint8):
        return torch.empty(shape, dtype=dtype, device="meta")

    source_map = meta((64, 8192), torch.int32)
    scatter = (
        None
        if ep_quant_bits is None
        else Stage2ScatterContext(
            arena_handle=arena_handle,
            combine_input_offset=1611085056,
            slot_stride_bytes=16384,
            max_tokens_per_rank=8192,
            world_size=4,
            source_token_map=source_map,
            combine_quant_bits=ep_quant_bits,
        )
    )
    for shape in [(64, 8192, 7168), (64, 1, 7168)]:
        out = meta(shape, torch.bfloat16)
        assert (
            grouped.flydsl_grouped_gemm_a8w4_masked(
                out,
                meta((64, 256)),
                meta((64, 7168, 128)),
                meta((2**33,)),  # int32 view still has 2**31 elements
                meta((2**33,)),
                meta((64,), torch.int32),
                n_experts=64,
                contiguous_m=shape[0] * shape[1],
                N=7168,
                K=256,
                stream=0,
                quant_scale=None if use_default_buffers else meta((2**31,)),
                ep_row_map=(
                    None if use_default_buffers else meta((2**31,), torch.int32)
                ),
                stage2_scatter=scatter,
            )
            is out
        )

    assert len(compiled) == 1
    assert len(launches) == 2


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.uint8])
def test_pitched_and_offset_addresses_survive_cached_dispatch(dispatch, dtype):
    compiled, launches = dispatch
    for rows in (64, 128):
        out = torch.empty((rows, 256), dtype=dtype)
        a = torch.empty((rows, 260), dtype=torch.uint8)[:, 4:]
        w = torch.empty((1, 256, 128), dtype=torch.uint8)
        # Compact scales are a pitched window with a nonzero storage offset.
        storage = torch.empty(rows * 512 + 4, dtype=torch.uint8)
        a_scales = torch.as_strided(storage, (rows, 224), (512, 1), storage_offset=4)
        w_scales = torch.empty((256, 8), dtype=torch.uint8)
        tile_map = torch.empty(1, dtype=torch.int32)
        quant_scale = torch.empty((rows, 8), dtype=torch.uint8)[:, 4:]
        row_map = torch.empty(rows + 1, dtype=torch.int32)[1:]
        assert (
            grouped.flydsl_grouped_gemm_a8w4_masked(
                out,
                a,
                w,
                a_scales,
                w_scales,
                tile_map,
                n_experts=1,
                contiguous_m=rows,
                N=256,
                K=256,
                stream=0,
                out_is_f16=int(dtype == torch.float16),
                stage1_act=int(dtype == torch.uint8),
                stage1_quant_out=int(dtype == torch.uint8),
                quant_scale=quant_scale,
                ep_row_map=row_map,
            )
            is out
        )
        expected = {
            "arg_c": out,
            "arg_a": a,
            "arg_b": w,
            "arg_scale_a": a_scales,
            "arg_scale_b": w_scales,
            "arg_m_tile_map": tile_map,
            "arg_bias": a,
            "arg_quant_scale": quant_scale,
            "arg_ep_row_map": row_map,
            "arg_loc_phase": out,
        }
        assert {name: launches[-1][name] for name in expected} == {
            name: tensor.data_ptr() for name, tensor in expected.items()
        }
        assert launches[-1]["i32_m"] == rows
    assert len(compiled) == 1
    assert len(launches) == 2


def test_large_device_pointer_is_preserved_by_the_cabi():
    address = 132319086288896
    pointer = tensor_shim.flyc.from_c_void_p(tensor_shim.fx.Uint8, address)

    def launcher(buffer):
        pass

    slots = _build_call_spec(inspect.signature(launcher), (pointer,))
    state = CallState(slots, lambda _packed: None)
    state((pointer,))
    assert state._tls.storages[0].value == address


def test_changing_arena_or_device_selects_a_new_specialization(dispatch, monkeypatch):
    compiled, launches = dispatch
    out = torch.empty((64, 256), dtype=torch.bfloat16, device="meta")
    data = torch.empty((64, 256), dtype=torch.uint8, device="meta")
    ids = torch.empty(64, dtype=torch.int32, device="meta")
    arena = 132319086288896
    for device, handle in [(0, arena), (0, arena), (0, arena + 4096), (1, arena)]:
        monkeypatch.setattr(torch.cuda, "current_device", lambda d=device: d)
        scatter = Stage2ScatterContext(handle, 1611085056, 16384, 8192, 4, ids)
        grouped.flydsl_grouped_gemm_a8w4_masked(
            out,
            data,
            data,
            data,
            data,
            ids,
            n_experts=1,
            contiguous_m=64,
            N=256,
            K=256,
            stream=0,
            stage2_scatter=scatter,
        )
    assert len(compiled) == 3
    assert len(launches) == 4


def test_grouped_launch_abis_are_isolated():
    from aiter.aot.flydsl.sources import AOT_CACHES

    routed = tuple(inspect.signature(launch_gemm_a8w4_tdm.func).parameters)
    shared = tuple(inspect.signature(launch_shared_gemm2_ep().func).parameters)
    assert len(routed) == 65 and routed[-1] == "mma_prio"
    assert tuple(inspect.signature(launch_gemm_a8w4_tdm_ep().func).parameters) == routed
    hints = launch_gemm_a8w4_tdm.compile_hints
    assert {
        "amdgpu-expert-scheduling-mode",
        "amdgpu-kernarg-preload",
        "amdgpu-kernarg-preload-count",
    } <= hints["llvm_options"].keys()
    assert shared[: len(routed)] == routed
    assert shared[len(routed) :] == (
        "shared_down",
        "arg_shared_out",
        "arg_shared_a",
        "arg_shared_b",
        "arg_shared_sa",
        "arg_shared_sb",
        "shared_rows",
        "gemm2_combine_sync",
        "arg_sync_state",
        "arg_sync_phase",
    )
    sources = set(AOT_CACHES["grouped_gemm_a8w4_tdm_gfx1250"]["sources"])
    assert "kernels/shared_expert_gfx1250.py" not in sources
    assert "kernels/mega_moe_gfx1250/combine.py" not in sources
    assert "kernels/mega_moe_gfx1250/combine_sync.py" not in sources
    for ep in (launch_gemm_a8w4_tdm_ep(), launch_shared_gemm2_ep()):
        assert not getattr(ep, "_aiter_aot", None)
        assert ep.compile_hints == hints
        assert ep.compile_hints is not hints
    assert (
        launch_shared_gemm2_ep().compile_hints["llvm_options"]
        is not hints["llvm_options"]
    )


@pytest.mark.parametrize(
    "workers,iod,cluster_m,expect_sync",
    [
        (0, False, 1, False),
        (256, False, 1, True),
        (0, True, 1, True),
        (0, True, 2, False),
    ],
)
def test_shared_gemm2_cached_live_pointers_and_sync(
    dispatch, workers, iod, cluster_m, expect_sync, monkeypatch
):
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.types import Stage2SyncContext
    from aiter.ops.flydsl.shared_expert import SharedExperts

    monkeypatch.setenv("AITER_FLYDSL_PERSISTENT_WORKERS2", str(workers))
    compiled, launches = dispatch
    data = torch.empty((64, 256), dtype=torch.uint8)
    out = torch.empty_like(data, dtype=torch.bfloat16)
    ids = torch.empty(64, dtype=torch.int32)
    if iod:
        from aiter.ops.flydsl import iod_locality

        monkeypatch.setattr(
            iod_locality, "lookup", lambda *args: (1, iod_locality.GROUP)
        )
        monkeypatch.setattr(iod_locality, "mode", lambda: 1)
        monkeypatch.setenv("AITER_MOE_LOC_PW", "256")
    sync = Stage2SyncContext(1, 64, ids, ids)
    shared = object.__new__(SharedExperts)
    shared.down_specs = tuple(
        ((occ, False), (256, 256, 64, 128, 128, 2, 32, 2)) for occ in (4, 1, 2)
    )
    scatter = Stage2ScatterContext(
        77, 16, 16384, 8192, 4, ids, shared_gemm2=(shared, sync)
    )
    # Keep the same objects and change storage between cached launches.
    buffers = tuple(torch.empty(0) for _ in range(5))
    shared.output, shared.a2, shared.w2, shared.a2_scale, shared.w2_scale = buffers
    shared.x = shared.a2
    for rows in (17, 33):
        for buf in buffers:
            buf.set_(torch.empty(rows, 256))
        sync.phase = torch.empty(1, dtype=torch.int64)
        sync.consumed = False
        grouped.flydsl_grouped_gemm_a8w4_masked(
            out,
            data,
            data,
            data,
            data,
            ids,
            n_experts=1,
            contiguous_m=64,
            N=256,
            K=256,
            stream=0,
            stage2_scatter=scatter,
            cluster_m=cluster_m,
        )
        assert launches[-1]["shared_rows"] == rows
        for name, buf in zip(("out", "a", "b", "sa", "sb"), buffers):
            assert launches[-1]["arg_shared_" + name] == buf.data_ptr()
        assert sync.consumed == expect_sync
        assert (launches[-1]["arg_sync_phase"] or 0) == (
            sync.phase.data_ptr() if expect_sync else 0
        )
    assert len(compiled) == 1


@pytest.mark.parametrize(
    "index,value",
    [
        (0, 0),  # empty dimension
        (0, 320),  # incomplete N tile
        (1, 511),  # incomplete scale group
        (1, 256),  # one K tile cannot fill the two preload slots
        (2, 48),  # fractional M warp tile
        (3, 80),  # fractional N warp tile
        (3, 32),  # a gate/up group needs 64 columns
        (4, 192),  # incomplete WMMA K tile
        (5, 1),  # no pipeline
        (6, 16),  # unsupported scale block
        (7, 0),  # no experts
    ],
)
def test_inline_shared_tile_guards(index, value, monkeypatch):
    from aiter.ops.flydsl.kernels import shared_expert_gfx1250 as shared

    spec = [640, 512, 64, 128, 256, 3, 32, 2]
    spec[index] = value
    monkeypatch.setattr(
        shared,
        "build_gemm_a8w8_task",
        lambda **kw: pytest.fail("accepted invalid tile"),
    )
    with pytest.raises(ValueError):
        shared.build_shared_task(
            tuple(spec), m_warp=2, n_warp=2, lds_base=[None], occupancy=2, gate_up=True
        )


def test_shared_buffer_bound_and_square_warps(monkeypatch):
    from aiter.ops.flydsl.kernels import shared_expert_gfx1250 as shared
    from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import (
        shared_buffer_limit,
        shared_spec,
    )

    assert shared_buffer_limit(256, 128, inline=False) == 2
    assert shared_buffer_limit(256, 128, inline=True) == 3
    spec = shared_spec(512, 256, 2, (128, 256, 256, 3), 32)
    assert spec == (512, 256, 128, 256, 256, 2, 32, 2)

    def build(**kw):
        assert kw["m_warp"] == kw["n_warp"] == 2
        return None, 128, "test", {"arena": 81920}

    monkeypatch.setattr(shared, "build_gemm_a8w8_task", build)
    spec = (512, 256, 64, 64, 128, 3, 32, 2)
    with pytest.raises(ValueError, match="occupancy"):
        shared.build_shared_task(
            spec, m_warp=1, n_warp=4, lds_base=[None], occupancy=4, gate_up=True
        )
    with pytest.raises(ValueError, match="SiLU"):
        shared.build_shared_task(
            spec,
            m_warp=1,
            n_warp=4,
            lds_base=[None],
            occupancy=2,
            gate_up=True,
            activation="situv2",
        )


def test_down_tile_must_cover_whole_n_warps(monkeypatch):
    from aiter.ops.flydsl.kernels import shared_expert_gfx1250 as shared

    # 96 divides N and covers three scale groups, but not four 16-column warps.
    monkeypatch.setattr(
        shared,
        "build_gemm_a8w8_task",
        lambda **kw: pytest.fail("accepted fractional warp tile"),
    )
    with pytest.raises(ValueError, match="Invalid shared task"):
        shared.build_shared_task(
            (576, 512, 64, 96, 256, 3, 32, 2),
            m_warp=1,
            n_warp=4,
            lds_base=[None],
            occupancy=2,
            gate_up=False,
        )


def test_gate_up_uses_separate_runtime_arguments():
    from aiter.ops.flydsl.kernels.gemm_a8w8_gfx1250 import (
        launch_gemm_a8w8,
        launch_shared_gate_up,
    )

    gemm = inspect.signature(launch_gemm_a8w8.func).parameters
    shared = inspect.signature(launch_shared_gate_up.func).parameters
    assert shared.keys() - gemm.keys() == {
        "activation",
        "swiglu_limit",
        "situ_beta",
        "situ_linear_beta",
    }
    assert tuple(gemm)[-2:] == ("fuse_act_mul", "act_limit")
    assert "act_limit" not in shared
    assert launch_shared_gate_up.compile_hints == launch_gemm_a8w8.compile_hints
    assert "llvm_options" in launch_shared_gate_up.compile_hints


def test_fused_quant_refuses_plain_nonbatched_gemm():
    from aiter.ops.flydsl.kernels.gemm_a8w8_gfx1250 import build_gemm_a8w8_task

    with pytest.raises(ValueError, match="batched or gate_up"):
        build_gemm_a8w8_task(
            tile_m=64,
            tile_n=128,
            tile_k=256,
            m_warp=2,
            n_warp=2,
            out_is_f16=0,
            num_buffers=3,
            cluster_m=1,
            cluster_n=1,
            is_mxscale=True,
            block_size=32,
            fuse_quant_out=True,
        )


def test_specialization_rejects_live_arguments_and_unknown_names():
    hints = launch_gemm_a8w4_tdm.compile_hints
    for name, value in (
        ("arg_a", tensor_shim.ptr_arg(torch.empty(1))),
        ("stream", tensor_shim.fx.Stream(123)),
        ("misspelled", 0),
    ):
        with pytest.raises(TypeError, match=name):
            tensor_shim.specialize(compile_hints={}, routed={name: value})(
                launch_gemm_a8w4_tdm
            )
        assert launch_gemm_a8w4_tdm.compile_hints is hints


@pytest.mark.parametrize(
    "pw_env,want_workers,want_sync",
    [("", 256, True), ("1024", 1024, False)],
)
def test_iod_shared_combine_sync_residency(
    dispatch, monkeypatch, pw_env, want_workers, want_sync
):
    from types import SimpleNamespace

    from aiter.jit.utils import chip_info
    from aiter.ops.flydsl import iod_locality
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.types import Stage2SyncContext

    if pw_env:
        monkeypatch.setenv("AITER_MOE_LOC_PW", pw_env)
    else:
        monkeypatch.delenv("AITER_MOE_LOC_PW", raising=False)
    monkeypatch.setattr(chip_info, "get_cu_num", lambda: 256)
    monkeypatch.setattr(iod_locality, "mode", lambda: 1)

    def meta(shape, dtype=torch.uint8):
        return torch.empty(shape, dtype=dtype, device="meta")

    phase = meta((1024,), torch.int32)
    monkeypatch.setattr(iod_locality, "lookup", lambda *a, **kw: (phase, 1, 4))

    seen = {}
    orig_compile = tensor_shim._compile_and_run

    def spy_compile(exe, *args):
        sig = tuple(inspect.signature(exe.func).parameters)
        seen["persistent_workers"] = args[sig.index("persistent_workers")]
        seen["gemm2_combine_sync"] = args[sig.index("gemm2_combine_sync")]
        return orig_compile(exe, *args)

    monkeypatch.setattr(tensor_shim, "_compile_and_run", spy_compile)

    sync = Stage2SyncContext(
        rank=0,
        barrier_offset=64,
        arrivals=meta((32,), torch.int32),
        phase=meta((1,), torch.int64),
    )
    spec = (5120, 2304, 128, 256, 256, 3, 32, 1)
    shared = SimpleNamespace(
        x=meta((128, 5120), torch.float8_e4m3fn),
        down_specs=(
            ((1, False), spec),
            ((2, False), spec),
            ((4, False), spec),
        ),
        output=meta((1, 128, 5120), torch.bfloat16),
        a2=meta((1, 128, 2304), torch.float8_e4m3fn),
        w2=meta((1, 5120, 2304), torch.float8_e4m3fn),
        a2_scale=meta((1, 128, 72), torch.uint8),
        w2_scale=meta((1, 160, 72), torch.uint8),
    )
    scatter = Stage2ScatterContext(
        arena_handle=132319086288896,
        combine_input_offset=1611085056,
        slot_stride_bytes=16384,
        max_tokens_per_rank=128,
        world_size=4,
        source_token_map=meta((4, 128), torch.int32),
        shared_gemm2=(shared, sync),
    )
    grouped.flydsl_grouped_gemm_a8w4_masked(
        meta((128, 5120), torch.bfloat16),
        meta((128, 2304 // 2)),
        meta((4, 5120, 2304 // 2)),
        meta((128, 2304 // 32)),
        meta((4, 5120 // 32, 2304)),
        meta((4,), torch.int32),
        n_experts=4,
        contiguous_m=128,
        N=5120,
        K=2304,
        stream=0,
        tile_m=128,
        tile_n=256,
        tile_k=256,
        m_warp=1,
        n_warp=4,
        num_buffers=2,
        a_is_fp4=True,
        stage2_scatter=scatter,
    )
    assert seen["persistent_workers"] == want_workers
    assert bool(seen["gemm2_combine_sync"]) is want_sync
    assert sync.consumed is want_sync
