# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import contextlib
import functools
import inspect
import itertools
import sys
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

import aiter
from aiter import dtypes
from aiter.ops import attention
from aiter.ops.attention import (
    _MLA_ASM_STATUSES,
    _MLA_BACKENDS,
    MLA_DECODE_KERNEL_HEAD_COUNTS,
    MlaAsmStatus,
    MlaBackend,
    _mla_decode_head_plan,
    _mla_decode_launch_plan,
    decode_update_mla_metadata_v1,
    get_mla_decode_num_heads,
    get_mla_decode_shape_support,
    mla_decode_asm_query,
)

KV_LORA_RANK = 512
QK_ROPE = 64
KV_LENS = [100, 37]
MAX_SPLIT_PER_BATCH = 16

requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() == 0,
    reason="needs a GPU",
)


@pytest.fixture(autouse=True)
def _no_opus_env(monkeypatch):
    # The tests pin the default backends; AITER_MLA_USE_OPUS is read on every
    # query and launch, so an inherited value would select OPUS instead. Tests
    # that cover OPUS set it themselves.
    monkeypatch.delenv("AITER_MLA_USE_OPUS", raising=False)


@pytest.fixture
def gfx1250_b0(monkeypatch):
    """Has aiter take the host for a gfx1250 B0, or after gfx1250_b0(False) for an A0,
    with asm_allowed=True for one under AITER_GFX1250_A0_ALLOW_ASM=1.

    The stepping is fixed for a process, so no plan cache has it in its key."""
    caches = (
        attention._mla_decode_head_plan_by_dtype,
        attention._mla_decode_head_plan_cached,
        attention._get_mla_decode_shape_support_cached,
        attention._mla_metadata_info_v1_cached,
    )

    def clear_caches():
        for cached in caches:
            cached.cache_clear()

    def set_stepping(is_b0, asm_allowed=False):
        monkeypatch.setattr(attention, "is_gfx1250_a0", lambda: not is_b0)
        monkeypatch.setattr(
            attention, "is_gfx1250_asm_supported", lambda: is_b0 or asm_allowed
        )
        clear_caches()

    set_stepping(True)
    yield set_stepping
    clear_caches()


def _dtype(name):
    return dtypes.fp8 if name == "fp8" else torch.bfloat16


def _gfx950_dtype(name):
    # For queries pinned to arch="gfx950": the host's dtypes.fp8 is e4m3fnuz on
    # gfx942 (and uint8 without a GPU), which would pick a different backend.
    return torch.float8_e4m3fn if name == "fp8" else torch.bfloat16


def _fold(arch, d, n, msq=1, page_size=1):
    t = torch.float8_e4m3fn if d == "fp8" else torch.bfloat16
    s = get_mla_decode_shape_support(
        n,
        msq,
        t,
        t,
        arch=arch,
        enable_experimental=False,
        flydsl_ps1=False,
        page_size=page_size,
    )
    return s.fold_factor if s.planner_accepts else None


def test_planner_verdict():
    assert [_fold("gfx950", "fp8", n) for n in (48, 64, 96, 128)] == [3, 1, 1, 1]
    assert _fold("gfx950", "fp8", 96, 6) == 1 and _fold("gfx950", "fp8", 96, 7) == 6
    assert _fold("gfx950", "fp8", 24) is None
    assert [_fold("gfx950", "bf16", n) for n in (40, 48, 144)] == [1, 1, 1]
    # gfx942 native qh64 fp8 (PR #3188) is only valid at page_size=64; page_size=1
    # folds to the qh16 kernel (otherwise the native kernel OOB-faults).
    assert _fold("gfx942", "fp8", 64, page_size=64) == 1
    assert _fold("gfx942", "fp8", 64, page_size=1) == 4
    assert _fold("gfx942", "fp8", 64, 2) == 4
    assert _fold("gfx942", "bf16", 128) == 8
    assert _fold("gfx1250", "fp8", 64) == 4


@pytest.mark.parametrize("batch_size,qlen", [(1, 1), (64, 1), (64, 2)])
@pytest.mark.parametrize("is_sparse", [True, False])
def test_qh64_metadata_capacity(monkeypatch, batch_size, qlen, is_sparse):
    # Sizing has no page_size argument: cover the PS1 four-way head fold even
    # when callers also use these buffers for the native PS64 path.
    monkeypatch.setattr(attention, "get_gfx", lambda: "gfx942")
    monkeypatch.setattr(attention, "_mla_resolve_arch", lambda arch: "gfx942")
    monkeypatch.setattr(attention, "get_mla_decode_fwd_max_splits", lambda *args: 304)
    monkeypatch.delenv("AITER_ENABLE_EXPERIMENTAL", raising=False)
    monkeypatch.delenv("AITER_MLA_DECODE_PS1_FLYDSL", raising=False)
    attention._mla_metadata_info_v1_cached.cache_clear()
    try:
        info = aiter.get_mla_metadata_info_v1(
            batch_size, qlen, 64, dtypes.fp8, dtypes.fp8, is_sparse=is_sparse
        )
        # Sparse treats each query as a separate tile. Dense Q1/Q2 packs each
        # 16-head group into one 128-element query/head tile.
        tiles = batch_size * (qlen if is_sparse else 1) * 4
        assert info[3][0] >= tiles + 1  # reduce_indptr
        assert info[4][0][0] >= tiles  # reduce_final_map
        assert info[2][0][0] >= tiles + 304 - 1  # work_info_set
        split_tiles = min(tiles + 304 - 1, 2 * (304 - 1))
        assert info[5][0] >= split_tiles  # reduce_partial_map
        if not is_sparse and qlen == 1:
            # The shared folded plan already bounds dense split storage; do not
            # multiply that global split budget by the legacy four head tiles.
            assert info[5][0] == split_tiles
    finally:
        attention._mla_metadata_info_v1_cached.cache_clear()


@pytest.mark.parametrize(
    "dtype", [torch.float8_e4m3fn, torch.bfloat16], ids=["fp8", "bf16"]
)
@pytest.mark.parametrize("batch_size", [1, 128])
def test_flydsl_ps1_metadata_capacity(monkeypatch, gfx1250_b0, batch_size, dtype):
    # A shape the FlyDSL PS1 gate leaves unfolded is sized for the qo tiles its
    # query is cut into, not for one tile per 16 heads.
    max_splits = 256
    # The host's own fp8 type is e4m3fnuz on gfx942 and uint8 without a GPU.
    monkeypatch.setattr(attention.dtypes, "fp8", torch.float8_e4m3fn)
    monkeypatch.setattr(attention, "get_gfx", lambda: "gfx1250")
    monkeypatch.setattr(attention, "_mla_resolve_arch", lambda arch: "gfx1250")
    monkeypatch.setattr(
        attention, "get_mla_decode_fwd_max_splits", lambda *args: max_splits
    )
    monkeypatch.delenv("AITER_ENABLE_EXPERIMENTAL", raising=False)
    monkeypatch.setenv("AITER_MLA_DECODE_PS1_FLYDSL", "1")

    def sizes(heads, qlen, is_sparse):
        info = aiter.get_mla_metadata_info_v1(
            batch_size, qlen, heads, dtype, dtype, is_sparse=is_sparse
        )
        _, _, work_info, reduce_indptr, final_map, partial_map = (s for s, _ in info)
        return work_info[0], reduce_indptr, final_map[0], partial_map

    for heads, qlen, tiles in (
        (32, 4, 1),
        (32, 5, 2),
        (32, 8, 2),
        (64, 1, 1),
        (64, 2, 1),
        (64, 3, 2),
        (64, 4, 2),
        (64, 8, 4),
        (96, 8, 8),
        (128, 1, 1),
    ):
        dense = sizes(heads, qlen, False)
        assert dense == (
            (batch_size + max_splits - 1) * tiles,
            batch_size * tiles + 1,
            batch_size * tiles,
            min(batch_size + max_splits - 1, 2 * (max_splits - 1)) * tiles,
        ), (heads, qlen)
        if heads <= 64:
            # A caller may plan this dense step into sparse-sized buffers.
            sparse = sizes(heads, qlen, True)
            assert all(s >= d for s, d in zip(sparse, dense)), (heads, qlen)
    # An A0 keeps the larger estimate for what it runs, whichever arch it reports
    # and with the asm opt-in too.
    own = sizes(64, 2, False)
    for arch, asm_allowed in itertools.product(
        ("gfx1250", "gfx1250-strict"), (False, True)
    ):
        gfx1250_b0(False, asm_allowed)
        monkeypatch.setattr(attention, "_mla_resolve_arch", lambda _, a=arch: a)
        larger = sizes(64, 2, False)
        assert all(s > d for s, d in zip(larger, own)), (arch, asm_allowed)


def _asm_status(arch, heads, qlen, lse):
    code = mla_decode_asm_query(
        arch, "fp8", "fp8", heads, 1, qlen, True, True, lse, False
    )
    return _MLA_ASM_STATUSES.get(code[0], MlaAsmStatus.UNKNOWN)


def test_asm_lse_availability():
    built = [
        a
        for a in ("gfx942", "gfx950")
        if _asm_status(a, 16, 1, False) is not MlaAsmStatus.ARCH_NOT_BUILT
    ]
    if not built:
        pytest.skip("no gfx942/gfx950 asm table built")
    if "gfx942" in built:
        assert _asm_status("gfx942", 128, 1, True) is not MlaAsmStatus.OK
        assert _asm_status("gfx942", 64, 1, True) is MlaAsmStatus.OK
    if "gfx950" in built:
        assert _asm_status("gfx950", 16, 2, True) is not MlaAsmStatus.OK
        for heads in (32, 64, 128):
            assert _asm_status("gfx950", heads, 2, True) is MlaAsmStatus.OK, heads


def _non_persistent_query(arch, heads, qlen):
    code, _, _, kernel = mla_decode_asm_query(
        arch, "fp8", "fp8", heads, 1, qlen, False, True, False, False
    )
    return _MLA_ASM_STATUSES.get(code, MlaAsmStatus.UNKNOWN), kernel


def test_non_persistent_asm():
    built = [
        a
        for a in ("gfx942", "gfx950")
        if _asm_status(a, 16, 1, False) is not MlaAsmStatus.ARCH_NOT_BUILT
    ]
    if not built:
        pytest.skip("no gfx942/gfx950 asm table built")
    if "gfx942" in built:
        status, _ = _non_persistent_query("gfx942", 64, 1)
        assert status is MlaAsmStatus.REMAP_REJECT
    if "gfx950" in built:
        status, kernel = _non_persistent_query("gfx950", 64, 1)
        assert status is MlaAsmStatus.OK, status
        assert kernel.endswith("qseqlen1_gqaratio64E"), kernel
        status, _ = _non_persistent_query("gfx950", 64, 2)
        assert status is MlaAsmStatus.REMAP_REJECT
        fp8 = torch.float8_e4m3fn
        s = get_mla_decode_shape_support(
            8, 1, fp8, fp8, persistent=False, arch="gfx950"
        )
        assert not s.planner_accepts and s.supported is True, s.reasons
        assert s.backend is MlaBackend.ASM


def test_gfx1250_flydsl_ps1_backend(monkeypatch, gfx1250_b0):
    monkeypatch.delenv("AITER_MLA_DECODE_PS1_ASM", raising=False)
    fp8 = torch.float8_e4m3fn

    def support(n, msq, arch="gfx1250", **kw):
        return get_mla_decode_shape_support(
            n, msq, fp8, fp8, arch=arch, enable_experimental=False, **kw
        )

    assert [support(96, q, flydsl_ps1=True).fold_factor for q in (1, 7)] == [1, 1]
    assert support(96, 1, flydsl_ps1=False).fold_factor == 6
    s = support(96, 4, flydsl_ps1=True, return_lse=True)
    assert s.backend is MlaBackend.PS1_FP8_ASM
    assert s.asm_status in (MlaAsmStatus.OK, MlaAsmStatus.ARCH_NOT_BUILT)
    assert s.supported is (s.asm_status is MlaAsmStatus.OK), s.reasons
    s = support(64, 1, flydsl_ps1=True, cp_round_robin=True)
    assert s.backend is MlaBackend.FLYDSL_PS1
    s = support(96, 1, flydsl_ps1=True, fast_mode=False)
    assert (s.backend, s.fold_factor) == (MlaBackend.PS1_FP8_ASM, 6)
    assert s.supported is False, s.reasons
    # #6563: 16 and 32/64 heads also take a multi-token query (16 heads at
    # qlen <= 4 only), and bf16/bf16 runs the FlyDSL JIT kernel (no asm table).
    assert support(32, 4, flydsl_ps1=True).backend is MlaBackend.FLYDSL_PS1
    assert support(32, 4, flydsl_ps1=True).fold_factor == 1
    assert support(16, 5, flydsl_ps1=True).backend is MlaBackend.ASM
    # Past 128 rows, 32/64 heads take the query as several planner qo tiles
    # (64 x 4 -> two 2-row tiles) up to qlen 8, unfolded and on FlyDSL JIT (no
    # code object at those head counts); qlen 9 is past the kernel's bound.
    tiled = ((64, 3), (64, 4), (64, 8), (32, 5), (32, 8))
    for n, q in tiled:
        s = support(n, q, flydsl_ps1=True)
        assert (s.backend, s.fold_factor) == (MlaBackend.FLYDSL_PS1, 1), (n, q)
        # fast_mode=False folds the heads, and the kernels read no such query folded.
        s = support(n, q, flydsl_ps1=True, fast_mode=False)
        assert s.backend is MlaBackend.ASM and s.fold_factor != 1, (n, q)
    assert support(64, 9, flydsl_ps1=True).backend is MlaBackend.ASM
    bf16 = torch.bfloat16
    for n in (64, 128):
        s = get_mla_decode_shape_support(
            *(n, 1, bf16, bf16),
            arch="gfx1250",
            enable_experimental=False,
            flydsl_ps1=True,
        )
        assert (s.backend, s.fold_factor) == (MlaBackend.FLYDSL_PS1, 1), n
    monkeypatch.setenv("AITER_MLA_DECODE_PS1_ASM", "0")
    assert support(128, 1, flydsl_ps1=True).backend is MlaBackend.FLYDSL_PS1
    s = support(64, 1, flydsl_ps1=True, fast_mode=False)
    assert (s.backend, s.fold_factor, s.supported) == (MlaBackend.FLYDSL_PS1, 4, False)
    # An A0 has not run a query of several qo tiles, whichever arch it reports: one
    # tile of 128 rows is its bound. The asm opt-in, which reads gfx1250-strict as
    # gfx1250, does not lift it.
    for is_b0, asm_allowed, arch in (
        (False, False, "gfx1250"),
        (False, True, "gfx1250"),
        (False, False, "gfx1250-strict"),
        (True, False, "gfx1250-strict"),
    ):
        gfx1250_b0(is_b0, asm_allowed)
        for n, q in tiled:
            s = support(n, q, arch=arch, flydsl_ps1=True)
            assert s.backend is MlaBackend.ASM and s.fold_factor != 1, (arch, n, q)
            s = support(n, 128 // n, arch=arch, flydsl_ps1=True)
            assert (s.backend, s.fold_factor) == (MlaBackend.FLYDSL_PS1, 1), (arch, n)


def test_flydsl_ps1_routes_only_what_its_launcher_takes(monkeypatch, gfx1250_b0):
    # The launcher raises on a shape its wave layout does not hold; nothing falls
    # back from there. The header and the layout state their bounds separately.
    from aiter.ops.flydsl.kernels.mla_gfx1250.mla_common import wave_layout

    monkeypatch.setenv("AITER_MLA_DECODE_PS1_ASM", "0")
    routed = set()
    for n, q, dtype in itertools.product(
        (16, 32, 64, 96, 128),
        (*range(1, 10), 16),
        (torch.float8_e4m3fn, torch.bfloat16),
    ):
        s = get_mla_decode_shape_support(
            *(n, q, dtype, dtype),
            arch="gfx1250",
            enable_experimental=False,
            flydsl_ps1=True,
        )
        if (s.backend, s.fold_factor) == (MlaBackend.FLYDSL_PS1, 1):
            wave_layout(n, q)
            routed.add((n, q))
    assert {(16, 4), (32, 8), (64, 8), (96, 9), (96, 16), (128, 1)} <= routed
    for n, longest in ((16, 4), (32, 8), (64, 8)):
        assert (n, longest + 1) not in routed
        with pytest.raises(ValueError, match=f"up to {longest}, got {longest + 1}"):
            wave_layout(n, longest + 1)


def _stub_launches(monkeypatch, module):
    # Lets the FlyDSL launchers of a module take CPU tensors, up to the launch: nothing
    # runs. Each launch adds its kernel arguments to the list returned. It goes to the
    # current GPU, so it must be made under on_device() of the tensors.
    launched, current = [], []

    @contextlib.contextmanager
    def on_device(device):
        current.append(device)
        yield
        current.pop()

    def run_compiled(*args, **kwargs):
        assert current == [torch.device("cpu")]
        launched.append(args)

    monkeypatch.setattr(module, "ptr_arg", lambda tensor, _type: tensor)
    monkeypatch.setattr(module, "on_device", on_device)
    monkeypatch.setattr(module, "_run_compiled", run_compiled)
    return launched


def _ps1_launcher(monkeypatch, heads, qlen, bs=2, dtype="bf16"):
    # A FlyDSL PS1 launcher on CPU tensors, with the list of its launches. The device
    # is spelled out because other test files change the default.
    from aiter.ops.flydsl import mla_kernels

    launched = _stub_launches(monkeypatch, mla_kernels)
    monkeypatch.setattr(mla_kernels, "get_rocm_arch", lambda: "gfx1250")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(shared_memory_per_multiprocessor=1 << 16),
    )
    bf16, i32 = torch.bfloat16, torch.int32
    zeros = functools.partial(torch.zeros, device="cpu")
    qkv, scales = bf16, {}
    if dtype == "fp8":
        qkv, scales = torch.float8_e4m3fn, {"q_scale": zeros(1), "kv_scale": zeros(1)}
    run = functools.partial(
        getattr(mla_kernels, f"flydsl_mla_pagesize1_{dtype}_{dtype}"),
        zeros(1, heads, 512),  # split_data
        zeros(1, heads),  # split_lse
        zeros(bs * qlen, heads, 512, dtype=bf16),  # final_output
        zeros(bs * qlen, heads, 576, dtype=qkv),  # q
        zeros(4, 1, 1, 576, dtype=qkv),  # kv_buffer
        zeros(4, dtype=i32),  # kv_page_indices
        zeros(3, dtype=i32),  # work_indptr
        zeros(2, 8, dtype=i32),  # work_info
        1.0,  # softmax_scale
        max_seqlen_q=qlen,
        stream=object(),
        **scales,
    )
    return run, launched, torch.arange(bs + 1, dtype=i32, device="cpu") * qlen


@pytest.mark.parametrize(
    "heads,qlen,tiled", [(64, 4, True), (32, 8, True), (64, 2, False), (96, 4, False)]
)
def test_flydsl_ps1_tiled_causal_query_needs_qo_indptr(monkeypatch, heads, qlen, tiled):
    # A causal query cut into several multi-row qo tiles masks each row from the
    # request's last row: the launcher hands the kernel qo_indptr, and raises
    # without it instead of launching.
    run, launched, qo_indptr = _ps1_launcher(monkeypatch, heads, qlen)
    run(causal=True, qo_indptr=qo_indptr)
    assert any(arg is qo_indptr for arg in launched.pop()) is tiled
    run(causal=False)
    assert launched.pop()
    if tiled:
        with pytest.raises(ValueError, match="needs qo_indptr"):
            run(causal=True)
        assert not launched
    else:
        run(causal=True)
        assert launched.pop()


@pytest.mark.parametrize(
    "dtype,ranks,count",
    [("fp8", 1, 11), ("fp8", 2, 13), ("bf16", 1, 9), ("bf16", 2, 11)],
)
def test_flydsl_ps1_refuses_a_tensor_off_the_query_device(
    monkeypatch, dtype, ranks, count
):
    # The kernel gets bare addresses: each tensor it is given must be on q's device.
    run, launched, indptr = _ps1_launcher(monkeypatch, 64, 4, dtype=dtype)
    call = dict(inspect.signature(run.func).bind(*run.args, **run.keywords).arguments)
    for name in ("qo_indptr", "kv_indptr", "g_kv_indptr"):
        call[name] = indptr.clone()
    call["final_lse"] = torch.zeros(8, 64, device="cpu")
    call |= {"causal": True, "cp_world_size": ranks}
    run.func(**call)
    given = [id(arg) for arg in launched.pop() if isinstance(arg, torch.Tensor)]
    names = [name for name, arg in call.items() if name != "q" and id(arg) in given]
    assert len(names) == count, names
    for name in names:
        with pytest.raises(ValueError, match=f"^{name}: expected a .*tensor on cpu"):
            run.func(**{**call, name: call[name].to("meta")})
    assert not launched


@pytest.mark.parametrize("name", ["q_scale", "kv_scale"])
def test_flydsl_ps1_refuses_a_scale_that_is_not_fp32(monkeypatch, name):
    # The kernel reads four bytes at its address, whatever the tensor holds.
    run, launched, _ = _ps1_launcher(monkeypatch, 64, 2, dtype="fp8")
    for scale in (None, torch.ones(1, dtype=torch.bfloat16, device="cpu")):
        with pytest.raises(ValueError, match=f"^{name}: expected .*float32"):
            run(causal=False, **{name: scale})
    assert not launched
    run(causal=False)
    assert launched


@pytest.mark.parametrize(
    "name,count",
    [("flydsl_mla_pagesize64_fp8_fp8", 10), ("flydsl_mla_decode_reduce", 3)],
)
def test_flydsl_ps64_and_reduce_refuse_a_tensor_off_the_device(
    monkeypatch, name, count
):
    # The same for the page 64 kernel, on q's device, and for the reduce, on out's.
    from aiter.ops.flydsl import mla_kernels
    from aiter.ops.flydsl.kernels import mla_reduce

    launched = _stub_launches(monkeypatch, mla_kernels)
    monkeypatch.setattr(mla_reduce, "compile_mla_decode_reduce", lambda **shape: None)
    zeros = functools.partial(torch.zeros, device="cpu")
    fp8, i32 = torch.float8_e4m3fn, torch.int32
    tensors = {
        "split_data": zeros(2, 3, 128, 512),
        "split_lse": zeros(2, 3, 128, 1),
        "q": zeros(2, 128, 576, dtype=fp8),
        "kv_buffer": zeros(4, 64 * 576, dtype=fp8),
        "kv_indptr": zeros(3, dtype=i32),
        "kv_page_indices": zeros(4, dtype=i32),
        "kv_last_page_lens": zeros(2, dtype=i32),
        "qo_indptr": zeros(3, dtype=i32),
        "num_kv_splits_indptr": zeros(3, dtype=i32),
        "q_scale": zeros(1),
        "kv_scale": zeros(1),
        "seqused_k": zeros(2, dtype=i32),
        "out": zeros(2, 128, 512, dtype=torch.bfloat16),
    }
    given = {
        **tensors,
        "softmax_scale": 1.0,
        "num_splits": 3,
        "num_tokens_per_seq": 1,
        "stream": object(),
    }
    launcher = getattr(mla_kernels, name)
    call = {
        k: v for k, v in given.items() if k in inspect.signature(launcher).parameters
    }
    launcher(**call)
    assert launched.pop()
    names = [k for k in call if k in tensors and k not in ("q", "out")]
    assert len(names) == count, names
    for k in names:
        with pytest.raises(ValueError, match=f"^{k}: expected a tensor on cpu"):
            launcher(**{**call, k: call[k].to("meta")})
    assert not launched


@pytest.mark.parametrize("splits,launches", [(2, 1), (64, 2)])
def test_flydsl_reduce_v1_launches_on_the_outputs_device(monkeypatch, splits, launches):
    # The reduce of gfx942 and gfx950, as one kernel and, with many splits, as two. It
    # refuses CPU tensors, so its input check is left out.
    from aiter.ops.flydsl import mla_reduce_kernels as reduce

    launched = _stub_launches(monkeypatch, reduce)
    zeros = functools.partial(torch.zeros, device="cpu")
    for name, stub in {
        "_validate_mla_reduce_inputs": lambda *args: None,
        "compile_mla_reduce": lambda **shape: None,
        "compile_mla_reduce_splitk": lambda **shape: (None, None),
        "_get_splitk_scratch": lambda *args: (zeros(1), zeros(1)),
    }.items():
        monkeypatch.setattr(reduce, name, stub)
    monkeypatch.setattr(reduce.fx, "Stream", lambda stream: stream)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=304),
    )
    i32 = torch.int32
    reduce.flydsl_mla_reduce_v1(
        zeros(splits, 16, 512),  # partial_output
        zeros(splits, 16),  # partial_lse
        torch.tensor([0, splits], dtype=i32, device="cpu"),  # reduce_indptr
        zeros(1, 2, dtype=i32),  # reduce_final_map
        zeros(splits, dtype=i32),  # reduce_partial_map
        1,  # max_seqlen_q
        zeros(1, 16, 512, dtype=torch.bfloat16),  # final_output
        zeros(1, 16),  # final_lse
        num_kv_splits=splits,
        actual_max_splits=splits,
        stream=object(),
    )
    assert len(launched) == launches


@requires_gpu
def test_ps1_asm_refuses_a_tensor_off_the_query_device():
    # The other launcher of the kernel, for its code objects. There is none for 64
    # heads: a call that gets past the checks raises there, and nothing is launched.
    if attention._mla_resolve_arch(None) not in ("gfx1250", "gfx1250-strict"):
        pytest.skip("the launcher is for gfx1250")
    zeros = functools.partial(torch.zeros, device="cuda")
    fp8, bf16, i32 = torch.float8_e4m3fn, torch.bfloat16, torch.int32
    tensors = {
        "split_data": zeros(1, 64, 512),
        "split_lse": zeros(1, 64),
        "final_output": zeros(2, 64, 512, dtype=bf16),
        "final_lse": zeros(2, 64),
        "kv_buffer": zeros(4, 1, 1, 576, dtype=fp8),
        "kv_page_indices": zeros(4, dtype=i32),
        "work_indptr": zeros(3, dtype=i32),
        "work_info_set": zeros(2, 8, dtype=i32),
        "q_scale": zeros(1),
        "kv_scale": zeros(1),
        "qo_indptr": zeros(3, dtype=i32),
        "kv_indptr": zeros(3, dtype=i32),
        "g_kv_indptr": zeros(3, dtype=i32),
    }
    run = functools.partial(
        aiter.mla_ps1_fp8_asm_fwd,
        q=zeros(2, 64, 576, dtype=fp8),
        softmax_scale=1.0,
        max_seqlen_q=1,
        causal=True,
        cp_world_size=2,
    )
    with pytest.raises(RuntimeError, match="no mla_ps1 code object"):
        run(**tensors)
    for name, tensor in tensors.items():
        with pytest.raises(RuntimeError, match=f": {name} must be on the query's dev"):
            run(**{**tensors, name: tensor.cpu()})


def test_planner_gets_the_stepping_of_the_host(monkeypatch, gfx1250_b0):
    # A planner that looked for the stepping itself could cut a query for other heads
    # than mla_decode_fwd reads the plan with, on a node that has both steppings.
    planned_for_b0 = []
    monkeypatch.setattr(
        attention,
        "_get_mla_metadata_v1_impl",
        lambda *args, **kwargs: planned_for_b0.append(kwargs["gfx1250_b0"]),
    )
    for is_b0 in (True, False):
        gfx1250_b0(is_b0)
        aiter.get_mla_metadata_v1(*(None,) * 12)
    assert planned_for_b0 == [True, False]


def test_head_plan_without_a_stepping_is_the_a0_one():
    # A call from before the argument, 64 heads x 4 tokens on FlyDSL PS1.
    fp8 = attention._aiter_dtype_ids["fp8"]
    old_call = (1, 64, 4, 4, fp8, fp8, True, False, "gfx1250", 0, 1, 512, 1, 1)
    old_call += (False, True, False, False)
    plan = attention.get_mla_decode_head_plan_v1
    assert plan(*old_call) == plan(*old_call, False)
    assert plan(*old_call) != plan(*old_call, True)


def test_decode_num_heads(monkeypatch, gfx1250_b0):
    monkeypatch.delenv("AITER_MLA_DECODE_PS1_ASM", raising=False)
    monkeypatch.delenv("AITER_MLA_DECODE_PS1_TILED_Q", raising=False)
    bf16 = torch.bfloat16

    def heads(n, msq, arch="gfx1250", **kw):
        # A gfx1250 DCP decode: round-robin KV shards, LSE for the merge.
        return get_mla_decode_num_heads(
            *(n, msq, bf16, bf16),
            arch=arch,
            enable_experimental=False,
            flydsl_ps1=True,
            return_lse=True,
            cp_world_size=8,
            cp_round_robin=True,
            **kw,
        )

    # Kept if it runs, else padded to the next that does (PS1: 16 heads up to
    # qlen 4, 32/64 up to 128 head-rows, 96 at any qlen).
    shapes = ((16, 1), (16, 4), (16, 5), (32, 4), (32, 5), (64, 2), (64, 3), (96, 4))
    one_tile = [16, 16, 96, 32, 96, 64, 96, 96]
    assert [heads(n, q) for n, q in shapes] == one_tile
    assert heads(65, 1) == 96
    # 32/64 heads run a query of several multi-row qo tiles up to qlen 8, but it
    # counts with the switch on only, and never on an A0.
    monkeypatch.setenv("AITER_MLA_DECODE_PS1_TILED_Q", "1")
    assert [heads(n, q) for n, q in shapes] == [16, 16, 32, 32, 32, 64, 64, 96]
    assert [heads(64, q) for q in (8, 9)] == [64, 96]
    for asm_allowed, arch in (
        (False, "gfx1250"),
        (True, "gfx1250"),
        (False, "gfx1250-strict"),
    ):
        gfx1250_b0(False, asm_allowed)
        got = [heads(n, q, arch=arch) for n, q in shapes]
        assert got == one_tile, (arch, asm_allowed)
    gfx1250_b0(True)
    # A folded PS1 route does not count (fast_mode=False folds 64 and 96).
    assert heads(64, 1, fast_mode=False) == 128
    # Every answer is one the shape query says runs.
    for n, q in itertools.product((1, 16, 33, 64, 96), (1, 3, 8)):
        h = heads(n, q)
        s = get_mla_decode_shape_support(
            h,
            q,
            bf16,
            bf16,
            arch="gfx1250",
            enable_experimental=False,
            flydsl_ps1=True,
            return_lse=True,
            cp_world_size=8,
            cp_round_robin=True,
        )
        assert h >= n and s.supported is not False, (n, q, h, s.reasons)
        assert h == n or h in MLA_DECODE_KERNEL_HEAD_COUNTS, (n, q, h)

    # The limit of 128 head-rows is FlyDSL PS1's: gfx950 keeps 64 heads x 4 tokens.
    monkeypatch.delenv("AITER_MLA_DECODE_PS1_TILED_Q")
    fp8 = torch.float8_e4m3fn
    if _asm_status("gfx950", 16, 1, False) is not MlaAsmStatus.ARCH_NOT_BUILT:
        asm = {"arch": "gfx950", "enable_experimental": False}
        assert get_mla_decode_num_heads(64, 4, fp8, fp8, **asm) == 64

    # HK (gfx950, experimental) ignores q/kv scales: never counted.
    hk = {"arch": "gfx950", "enable_experimental": True}
    s = get_mla_decode_shape_support(128, 1, fp8, fp8, **hk)
    assert (s.backend, s.supported) == (MlaBackend.HK, None), s.reasons
    assert get_mla_decode_num_heads(128, 1, fp8, fp8, **hk) is None

    # OPUS (as in test_opus_cp): counted only where its rules accept the call.
    monkeypatch.setenv("AITER_MLA_USE_OPUS", "1")
    get_mla_decode_shape_support.cache_clear()
    opus = {"cp_world_size": 4, "arch": "gfx950", "enable_experimental": False}
    try:
        s = get_mla_decode_shape_support(16, 1, fp8, fp8, cp_round_robin=True, **opus)
        assert (s.backend, s.supported) == (MlaBackend.OPUS, None), s.reasons
        for n, q in ((16, 1), (64, 4)):
            h = get_mla_decode_num_heads(n, q, fp8, fp8, cp_round_robin=True, **opus)
            assert h == n, (q, h)
        for dtype, rr in ((fp8, False), (bf16, True)):
            h = get_mla_decode_num_heads(16, 1, dtype, dtype, cp_round_robin=rr, **opus)
            assert h is None or h > 16, (dtype, rr, h)
    finally:
        monkeypatch.delenv("AITER_MLA_USE_OPUS")
        get_mla_decode_shape_support.cache_clear()


def test_ps1_asm_cprr_kernel(monkeypatch):
    monkeypatch.delenv("AITER_MLA_DECODE_PS1_ASM", raising=False)
    monkeypatch.setattr(attention, "is_gfx1250_asm_supported", lambda: True)
    fp8 = torch.float8_e4m3fn

    def support(world, rr):
        return get_mla_decode_shape_support(
            *(128, 1, fp8, fp8),
            arch="gfx1250",
            enable_experimental=False,
            flydsl_ps1=True,
            cp_world_size=world,
            cp_round_robin=rr,
        )

    s = support(4, False)
    assert s.backend is MlaBackend.ASM and s.supported is False, s.reasons
    s = support(1, True)
    assert s.backend is MlaBackend.PS1_FP8_ASM
    if s.asm_status is MlaAsmStatus.ARCH_NOT_BUILT:
        pytest.skip("no gfx1250 PS1 asm table built")
    assert s.supported is True and "cprr" not in s.asm_kernel, s.asm_kernel
    s = support(4, True)
    assert s.supported is True and "cprr" in s.asm_kernel, s.asm_kernel


def test_hk_backend():
    fp8 = torch.float8_e4m3fn

    def support(n, msq, **kw):
        return get_mla_decode_shape_support(
            n, msq, fp8, fp8, arch="gfx950", enable_experimental=True, **kw
        )

    s = support(128, 1)
    assert (s.backend, s.supported) == (MlaBackend.HK, None), s.reasons
    for n, msq, kw in (
        (128, 1, {"return_lse": True}),
        (64, 2, {"causal": False}),
        (128, 1, {"cp_world_size": 2, "cp_round_robin": True}),
    ):
        s = support(n, msq, **kw)
        assert (s.backend, s.supported) == (MlaBackend.HK, False), (n, msq, kw)


def test_gfx1250_asm_page_size():
    fp8 = torch.float8_e4m3fn

    def support(page_size):
        return get_mla_decode_shape_support(
            *(16, 1, fp8, fp8),
            persistent=False,
            page_size=page_size,
            arch="gfx1250",
        )

    s = support(1)
    assert s.asm_status is MlaAsmStatus.NO_KERNEL and s.supported is False
    assert support(64).asm_status in (MlaAsmStatus.OK, MlaAsmStatus.ARCH_NOT_BUILT)


class _PlanCaptured(Exception):
    pass


def _decode_fwd(n, msq, **call_kw):
    """mla_decode_fwd on one FP8 request with a persistent plan."""
    fp8, dim = torch.float8_e4m3fn, KV_LORA_RANK + QK_ROPE
    i32 = torch.int32
    aiter.mla.mla_decode_fwd(
        torch.zeros(msq, n, dim).to(fp8),
        torch.zeros(4, 1, 1, dim).to(fp8),
        torch.empty(msq, n, KV_LORA_RANK, dtype=torch.bfloat16),
        torch.tensor([0, msq], dtype=i32),
        torch.tensor([0, 4], dtype=i32),
        torch.arange(4, dtype=i32),
        torch.ones(1, dtype=i32),
        msq,
        num_kv_splits=1,
        work_meta_data=torch.zeros(1, dtype=i32),
        q_scale=torch.ones(1),
        kv_scale=torch.ones(1),
        **call_kw,
    )


def _launch_plan_call(monkeypatch, n, msq, **call_kw):
    """The head-plan inputs mla_decode_fwd uses, captured before any launch."""
    seen = {}

    def capture(*args, **kw):
        bound = inspect.signature(_mla_decode_launch_plan).bind(*args, **kw)
        seen.update(bound.arguments)
        raise _PlanCaptured

    monkeypatch.setattr(aiter.mla, "_mla_decode_launch_plan", capture)
    with pytest.raises(_PlanCaptured):
        _decode_fwd(n, msq, **call_kw)
    return seen


def test_cp_world_size_matches_launch(monkeypatch):
    fp8 = torch.float8_e4m3fn
    flags = {"arch": "gfx1250", "enable_experimental": False, "flydsl_ps1": True}
    g_kv_indptr = torch.tensor([0, 4], dtype=torch.int32)
    backends = {}
    for world, rr in ((1, False), (4, False), (4, True)):
        kw = _launch_plan_call(
            monkeypatch,
            64,
            1,
            cp_world_size=world,
            cp_rank=0,
            g_kv_indptr=g_kv_indptr if rr else None,
        )
        assert (kw["cp_world_size"], kw["cp_round_robin"]) == (world, rr)
        shape = ("num_heads", "max_seqlen_qo", "q_dtype", "kv_dtype")
        args = [kw.pop(k) for k in shape]
        launch = _mla_decode_head_plan(*args, **kw, **flags)
        query = get_mla_decode_shape_support(
            64, 1, fp8, fp8, cp_world_size=world, cp_round_robin=rr, **flags
        )
        assert query.backend is _MLA_BACKENDS[launch.backend], (world, rr)
        backends[world, rr] = query.backend
    assert backends == {
        (1, False): MlaBackend.FLYDSL_PS1,
        (4, False): MlaBackend.ASM,
        (4, True): MlaBackend.FLYDSL_PS1,
    }
    # Without round-robin, CP takes persistent gfx1250 stage 1, which has no kernel.
    s = get_mla_decode_shape_support(64, 1, fp8, fp8, cp_world_size=4, **flags)
    assert s.supported is False, s.reasons


@pytest.mark.parametrize(
    "heads,fast_mode,refused",
    [
        (32, False, True),
        (64, False, True),
        (96, False, True),
        # Not folded.
        (16, False, False),
        (128, False, False),
        (64, True, False),
        (96, True, False),
    ],
)
def test_decode_fwd_refuses_a_folded_ps1_plan(
    monkeypatch, gfx1250_b0, heads, fast_mode, refused
):
    # Its batches are 16-head parts of a request. A PS1 kernel takes each for a request
    # of its own and reads and writes past the last one.
    from aiter.ops.flydsl import mla_kernels

    monkeypatch.delenv("AITER_MLA_DECODE_PS1_ASM", raising=False)
    plan = _mla_decode_head_plan(
        **_launch_plan_call(monkeypatch, heads, 1, fast_mode=fast_mode),
        arch="gfx1250",
        enable_experimental=False,
        flydsl_ps1=True,
    )
    launched = []

    def launch(*args, **kwargs):
        launched.append(args)

    monkeypatch.setattr(aiter.mla, "_mla_decode_launch_plan", lambda *_: (plan, 1))
    monkeypatch.setattr(aiter, "mla_ps1_fp8_asm_fwd", launch)
    monkeypatch.setattr(mla_kernels, "flydsl_mla_pagesize1_fp8_fp8", launch)
    decode = functools.partial(
        _decode_fwd, heads, 1, fast_mode=fast_mode, has_partials=False
    )
    if refused:
        with pytest.raises(ValueError, match=f"folds {heads} heads {heads // 16}x"):
            decode()
        assert not launched
    else:
        decode()
        assert launched


def test_opus_cp(monkeypatch):
    monkeypatch.setenv("AITER_MLA_USE_OPUS", "1")
    get_mla_decode_shape_support.cache_clear()
    fp8, bf16 = torch.float8_e4m3fn, torch.bfloat16

    def support(dtype, world, rr):
        return get_mla_decode_shape_support(
            *(16, 1, dtype, dtype),
            cp_world_size=world,
            cp_round_robin=rr,
            arch="gfx950",
            enable_experimental=False,
        )

    try:
        for dtype, world, rr, expect in (
            (fp8, 1, False, None),
            (fp8, 4, True, None),
            (fp8, 4, False, False),
            (bf16, 4, True, False),
        ):
            s = support(dtype, world, rr)
            assert s.backend is MlaBackend.OPUS, s.backend
            assert s.supported is expect, (dtype, world, rr, s.reasons)
    finally:
        monkeypatch.delenv("AITER_MLA_USE_OPUS")
        get_mla_decode_shape_support.cache_clear()


def _indptrs(bs, msq):
    kv = KV_LENS[:bs]
    qo = torch.arange(bs + 1, dtype=torch.int32, device="cuda") * msq
    kv_indptr = torch.tensor(
        [0] + list(itertools.accumulate(kv)), dtype=torch.int32, device="cuda"
    )
    last = torch.ones(bs, dtype=torch.int32, device="cuda")
    return qo, kv_indptr, last


def _run_planner(bs, msq, n, q, kv):
    kw = {"fast_mode": True, "intra_batch_mode": False}
    kw["max_split_per_batch"] = MAX_SPLIT_PER_BATCH
    info = aiter.get_mla_metadata_info_v1(
        bs, msq, n, q, kv, is_sparse=False, num_kv_splits=MAX_SPLIT_PER_BATCH, **kw
    )
    bufs = [
        (
            torch.zeros(s, dtype=t, device="cuda")
            if t == torch.uint64
            else torch.full(
                s if isinstance(s, tuple) else (s,), -7, dtype=t, device="cuda"
            )
        )
        for s, t in info
    ]
    wmd, wind, winfo, rind, rfm, rpm = bufs
    meta = (wmd, winfo, wind, rind, rfm, rpm)
    qo, kv_indptr, last = _indptrs(bs, msq)
    aiter.get_mla_metadata_v1(
        *(qo, kv_indptr, last, n, 1, True, *meta),
        page_size=1,
        kv_granularity=16,
        max_seqlen_qo=msq,
        uni_seqlen_qo=msq,
        dtype_q_nope=q,
        dtype_kv_nope=kv,
        **kw,
    )
    torch.cuda.synchronize()
    written = wind[wind != -7]
    n_work = int(written.max().item()) if written.numel() else 0
    n_bid = int(winfo[:n_work, 0].max().item()) + 1 if n_work else 0
    return n_bid, n_work, meta


@requires_gpu
def test_planner_fold_agreement():
    for n, msq, d in itertools.product(
        (16, 48, 64, 96, 128), (1, 2, 7), ("fp8", "bf16")
    ):
        s = get_mla_decode_shape_support(n, msq, _dtype(d), _dtype(d))
        if not s.planner_accepts:
            continue
        n_bid, _, _ = _run_planner(1, msq, n, _dtype(d), _dtype(d))
        assert n_bid == s.fold_factor * s.seqlen_fold, (n, msq, d, n_bid)


@requires_gpu
def test_planner_folds_a_tiled_query_as_the_host_does(monkeypatch, gfx1250_b0):
    """For both answers of is_gfx1250_a0(): unfolded, in several qo tiles, on a
    gfx1250 B0, and in batches of 16 heads on an A0."""
    monkeypatch.setenv("AITER_MLA_DECODE_PS1_FLYDSL", "1")
    arch = attention._mla_resolve_arch(None)
    if arch not in ("gfx1250", "gfx1250-strict"):
        pytest.skip("only gfx1250 plans by its stepping")
    for is_b0, (n, msq), d in itertools.product(
        (True, False), ((64, 4), (32, 8)), ("fp8", "bf16")
    ):
        gfx1250_b0(is_b0)
        case = (is_b0, n, msq, d)
        s = get_mla_decode_shape_support(n, msq, _dtype(d), _dtype(d))
        unfolded = is_b0 and arch == "gfx1250"
        assert s.fold_factor == (1 if unfolded else n // 16), case
        n_bid, _, _ = _run_planner(1, msq, n, _dtype(d), _dtype(d))
        assert n_bid == s.fold_factor, (case, n_bid)


def _run_decode(n, msq, d, lse, bs=2, persistent=True, v_head_dim=KV_LORA_RANK):
    qd = _dtype(d)
    qo, kv_indptr, last = _indptrs(bs, msq)
    total_q, total_kv = bs * msq, int(kv_indptr[-1].item())
    dim = KV_LORA_RANK + QK_ROPE
    g = torch.Generator().manual_seed(1234)
    qt = torch.randn(total_q, n, dim, generator=g).to("cuda").to(qd)
    kvb = torch.randn(total_kv, 1, 1, dim, generator=g).to("cuda").to(qd)
    kv_indices = torch.randperm(total_kv, generator=g).to(torch.int32).to("cuda")
    kw = {}
    if d == "fp8":
        kw["q_scale"] = torch.ones(1, dtype=torch.float, device="cuda")
        kw["kv_scale"] = torch.ones(1, dtype=torch.float, device="cuda")
    o = torch.empty(total_q, n, v_head_dim, dtype=torch.bfloat16, device="cuda")
    if persistent:
        _, _, meta = _run_planner(bs, msq, n, qd, qd)
        names = ("work_meta_data", "work_info_set", "work_indptr")
        names += ("reduce_indptr", "reduce_final_map", "reduce_partial_map")
        kw.update(zip(names, meta))
    aiter.mla.mla_decode_fwd(
        *(qt, kvb, o, qo, kv_indptr, kv_indices, last, msq),
        page_size=1,
        nhead_kv=1,
        sm_scale=1.0 / dim**0.5,
        return_lse=lse,
        causal=True,
        **kw,
    )
    torch.cuda.synchronize()


@requires_gpu
def test_decode_agreement():
    bad = []
    for n, msq, d, lse in itertools.product(
        (16, 48, 64, 128), (1, 2), ("fp8", "bf16"), (False, True)
    ):
        s = get_mla_decode_shape_support(n, msq, _dtype(d), _dtype(d), return_lse=lse)
        if not s.planner_accepts or not s.reduce_supported:
            assert s.supported is False
            continue
        try:
            _run_decode(n, msq, d, lse)
            ok = True
        except (RuntimeError, AttributeError):
            ok = False
        if ok != s.supported:
            bad.append((n, msq, d, lse, s.backend.value, s.supported))
    assert not bad, bad


def _dim_rejected(s):
    return any("v_head_dim 512" in r for r in s.reasons)


@requires_gpu
def test_decode_asm_route_needs_v_head_dim_512():
    # mla_reduce_v1 has a (12, 128) case for prefill, but the stage-1 asm decode
    # kernels only take v_head_dim 512; the reducer row must not make 128 pass.
    def support(v_head_dim):
        return get_mla_decode_shape_support(
            *(12, 1, _gfx950_dtype("fp8"), _gfx950_dtype("fp8")),
            v_head_dim=v_head_dim,
            arch="gfx950",
            enable_experimental=False,
            flydsl_ps1=False,
        )

    s = support(128)
    assert s.backend is MlaBackend.ASM, s.backend
    assert s.supported is False and _dim_rejected(s), s.reasons
    s512 = support(512)
    assert s512.backend is MlaBackend.ASM, s512.backend
    assert not _dim_rejected(s512), s512.reasons
    # A build without the gfx950 asm table (e.g. gfx942 only) rejects every shape.
    if s512.asm_status is not MlaAsmStatus.ARCH_NOT_BUILT:
        assert s512.supported is not False, s512.reasons


def test_decode_opus_needs_v_head_dim_512(monkeypatch):
    # opus_mla_decode_fwd checks that the output's last dim is 512 as well.
    monkeypatch.setenv("AITER_MLA_USE_OPUS", "1")
    for v_dim in (128, KV_LORA_RANK):
        s = get_mla_decode_shape_support(
            *(12, 1, _gfx950_dtype("fp8"), _gfx950_dtype("fp8")),
            v_head_dim=v_dim,
            arch="gfx950",
            enable_experimental=False,
            flydsl_ps1=False,
        )
        assert s.backend is MlaBackend.OPUS, s.backend
        if v_dim == KV_LORA_RANK:
            assert s.supported is not False and not _dim_rejected(s), s.reasons
        else:
            assert s.supported is False, s.reasons
            assert any(
                r.startswith("opus_mla_decode_fwd") and "v_head_dim 512" in r
                for r in s.reasons
            ), s.reasons


@requires_gpu
def test_decode_non_persistent_asm_needs_v_head_dim_512():
    # Non-persistent decode runs the same mla_decode_stage1_asm_fwd, which rejects
    # an output head dim other than 512, so v_head_dim 128 fails there too.
    run = aiter.get_gfx() == "gfx950"
    for d in ("bf16", "fp8"):
        for v_dim, ok in ((128, False), (KV_LORA_RANK, True)):
            s = get_mla_decode_shape_support(
                *(16, 1, _gfx950_dtype(d), _gfx950_dtype(d)),
                v_head_dim=v_dim,
                persistent=False,
                arch="gfx950",
            )
            assert s.backend is MlaBackend.ASM, s.backend
            assert _dim_rejected(s) is not ok, s.reasons
            # A build without the gfx950 asm table (e.g. gfx942 only) has no
            # kernel to launch and reports every shape as unsupported.
            built = s.asm_status is not MlaAsmStatus.ARCH_NOT_BUILT
            if not ok:
                assert s.supported is False, s.reasons
            elif built:
                assert s.supported is not False, s.reasons
            if not (run and built):
                continue
            if ok:
                _run_decode(16, 1, d, False, persistent=False, v_head_dim=v_dim)
            else:
                with pytest.raises(RuntimeError, match="v_head_dim 512"):
                    _run_decode(16, 1, d, False, persistent=False, v_head_dim=v_dim)


@pytest.mark.parametrize("dtype", ["fp8", "bf16"])
@pytest.mark.parametrize(
    "arch,is_b0,heads,qlen,refused",
    [
        ("gfx1250", True, 64, 3, True),
        ("gfx1250", True, 64, 8, True),
        ("gfx1250", True, 32, 5, True),
        # One tile a request.
        ("gfx1250", True, 64, 2, False),
        ("gfx1250", True, 32, 4, False),
        # Not checked: one row a tile, more than PS1 takes, an A0's fold, gfx950.
        ("gfx1250", True, 96, 2, False),
        ("gfx1250", True, 64, 9, False),
        ("gfx1250", False, 64, 4, False),
        ("gfx950", False, 64, 4, False),
    ],
)
def test_decode_update_refuses_a_tiled_ps1_query(
    monkeypatch, gfx1250_b0, arch, is_b0, heads, qlen, refused, dtype
):
    # It keeps the plan's work items, and with several multi-row tiles a request some
    # of them are on rows the next token does not have.
    gfx1250_b0(is_b0)
    monkeypatch.setenv("AITER_MLA_DECODE_PS1_FLYDSL", "1")
    monkeypatch.setattr(attention, "_mla_resolve_arch", lambda _: arch)
    launched = []
    kernel = defaultdict(lambda: lambda *args: launched.append(args))
    monkeypatch.setattr(attention, "decode_update_mla_metadata_v1_kernel", kernel)
    buffers = [torch.zeros(3, dtype=torch.int32, device="cpu")] * 9
    update = functools.partial(
        decode_update_mla_metadata_v1,
        *(*buffers[:3], heads, 1, True, *buffers[3:]),
        max_seqlen_qo=qlen,
        dtype_q=_gfx950_dtype(dtype),
        dtype_kv=_gfx950_dtype(dtype),
    )
    if refused:
        with pytest.raises(ValueError, match="with get_mla_metadata_v1"):
            update()
        assert not launched
    else:
        update()
        assert launched


@requires_gpu
def test_decode_update_keeps_planner_work_info(monkeypatch):
    # With the flag, a gfx1250 B0 plans 64 heads x 4 tokens as the update refuses.
    monkeypatch.delenv("AITER_MLA_DECODE_PS1_FLYDSL", raising=False)
    bs, n, qd = len(KV_LENS), 64, dtypes.fp8
    for msq in (1, 2, 4):
        _, n_work, meta = _run_planner(bs, msq, n, qd, qd)
        winfo = meta[1]
        planned = winfo[:n_work].clone()
        qo, kv_indptr, last = _indptrs(bs, msq)
        decode_update_mla_metadata_v1(
            *(qo, kv_indptr, last, n, 1, True, *meta),
            max_seqlen_qo=msq,
            dtype_q=qd,
            dtype_kv=qd,
            num_reject_tokens=torch.ones(bs, dtype=torch.int32, device="cuda"),
        )
        torch.cuda.synchronize()
        cols = [0, 4, 5, 6]
        assert torch.equal(winfo[:n_work, cols], planned[:, cols]), msq


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", *sys.argv[1:]]))
