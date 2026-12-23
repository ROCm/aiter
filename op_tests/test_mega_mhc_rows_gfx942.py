# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx942 prefill rows path of mega_mhc: unit tests and micro-benchmark.

The unit tests run on CPU without ROCm: they check the support query, the pack
layout and the mega_mhc dispatch with stubbed launchers. When aiter cannot be
imported (no ROCm), the module under test loads from source with stubbed
dependencies. The GPU tests need a gfx942 device; they compare every post/pre
mode with the FP32 reference, with and without a prebuilt pack, replay a CUDA
graph across an in-place weight update, and run on two GPUs when present.

    pytest op_tests/test_mega_mhc_rows_gfx942.py
    python op_tests/test_mega_mhc_rows_gfx942.py --bench
"""

import argparse
import contextlib
import importlib.util
import os
import sys
import types
from pathlib import Path
from unittest import mock

import pytest
import torch

H = 5120
MODES = ("post", "no_post", "identity_pre", "no_post_identity")
# rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sinkhorn_repeat. The two
# eps differ so a swapped pair shows.
SCALARS = (1e-6, 3e-6, 1e-4, 2.0, 20)
BENCH_TOKEN_COUNTS = (4096, 8192, 12288, 16384)


def _restore_aiter_modules(before):
    """Drop the aiter modules loaded since `before` was taken and put back the
    ones it held. Other packages stay, as unloading a C extension is unsafe."""
    for name in [n for n in sys.modules if n == "aiter" or n.startswith("aiter.")]:
        if name not in before:
            del sys.modules[name]
    sys.modules.update(before)


def _load_stubbed_module():
    """aiter/ops/mega_mhc.py from source with its imports stubbed, for hosts
    where aiter itself cannot be imported. The stubs are removed again once the
    module is loaded."""
    root = Path(__file__).resolve().parents[1] / "aiter"
    installed = []

    def install(name, module):
        sys.modules[name] = module
        installed.append(name)
        return module

    def package(name, path):
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        return install(name, module)

    aiter = package("aiter", root)
    aiter.logger = mock.MagicMock()
    package("aiter.ops", root / "ops")
    package("aiter.jit", root / "jit")
    package("aiter.jit.utils", root / "jit" / "utils")
    core = install("aiter.jit.core", types.ModuleType("aiter.jit.core"))
    core.compile_ops = lambda *args, **kwargs: lambda fn: fn
    # every query of the guard module answers "not supported"
    guard = install(
        "aiter.jit.utils.asm_guard", types.ModuleType("aiter.jit.utils.asm_guard")
    )
    guard.__getattr__ = lambda name: lambda *args, **kwargs: False
    chip = install(
        "aiter.jit.utils.chip_info", types.ModuleType("aiter.jit.utils.chip_info")
    )
    chip.get_gfx_runtime = lambda: "gfx942"
    if importlib.util.find_spec("triton") is None:
        triton = install("triton", types.ModuleType("triton"))
        triton.jit = lambda *args, **kwargs: lambda fn: fn
        triton.cdiv = lambda a, b: -(-a // b)
        language = install("triton.language", types.ModuleType("triton.language"))
        language.constexpr = int
        triton.language = language
    spec = importlib.util.spec_from_file_location(
        "aiter.ops.mega_mhc", root / "ops" / "mega_mhc.py"
    )
    module = importlib.util.module_from_spec(spec)
    install("aiter.ops.mega_mhc", module)
    try:
        spec.loader.exec_module(module)
    finally:
        for name in installed:
            del sys.modules[name]
    return module


def _load_module():
    """(mega_mhc module, whether it is the real aiter one, why it is not)."""
    before = {n: m for n, m in sys.modules.items() if n.split(".")[0] == "aiter"}
    try:
        import aiter.ops.mega_mhc as module

        return module, True, None
    except Exception as error:  # noqa: BLE001
        # any failure to import aiter without ROCm
        _restore_aiter_modules(before)
        return _load_stubbed_module(), False, repr(error)


mod, _REAL_AITER, _IMPORT_ERROR = _load_module()
# Smallest T of the rows path with post-mix (rows_pack given, or fn packed on
# every call), without post-mix, and from where its GEMM runs transposed.
POST_MIN = mod._ROWS_GFX942_POST_MIN_TOKENS
POST_NO_PACK_MIN = mod._ROWS_GFX942_POST_NO_PACK_MIN_TOKENS
NO_POST_MIN = mod._ROWS_GFX942_NO_POST_MIN_TOKENS
TRANSPOSED_MIN = mod._ROWS_GFX942_TRANSPOSED_MIN_TOKENS
PACK_IDS = ("no_pack", "pack")


def rows_min(mode, use_pack=True):
    if "no_post" in mode:
        return NO_POST_MIN
    return POST_MIN if use_pack else POST_NO_PACK_MIN


# (mode, T, use_pack) of the rows path: at each threshold and transposed
ROWS_CASES = [
    pytest.param(mode, t, use_pack, id=f"{mode}-{t}-{PACK_IDS[use_pack]}")
    for mode in MODES
    for use_pack in (False, True)
    for t in sorted({NO_POST_MIN, POST_MIN, POST_NO_PACK_MIN, TRANSPOSED_MIN})
    if t >= rows_min(mode, use_pack)
]


def _base():
    """op_tests/test_mega_mhc.py: a package module under pytest from the repo
    root, a sibling when this file runs as a script."""
    try:
        return importlib.import_module("op_tests.test_mega_mhc")
    except ModuleNotFoundError as error:
        if error.name not in ("op_tests", "op_tests.test_mega_mhc"):
            raise
        return importlib.import_module("test_mega_mhc")


def _host_is_gfx942():
    """From torch alone, so a broken aiter build cannot hide a gfx942 GPU."""
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx942"
    )


def _require_real_aiter():
    assert _REAL_AITER, f"aiter import failed on gfx942: {_IMPORT_ERROR}"


# CPU-only hosts and other GPUs skip; a gfx942 host with a broken aiter build
# fails (test_real_aiter_imported_on_gfx942 and the GPU helpers).
needs_gfx942 = pytest.mark.skipif(not _host_is_gfx942(), reason="needs a gfx942 GPU")


# ---------------------------------------------------------------- CPU unit tests


@contextlib.contextmanager
def fake_gpu(arch="gfx942", cus=mod._ROWS_GFX942_DEFAULT_CUS):
    """Run mega_mhc on CPU tensors: they report as GPU tensors, the device
    context is a no-op, the architecture is `arch` and CU count is `cus`."""
    with (
        mock.patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
        mock.patch.object(
            torch.cuda, "device", lambda device: contextlib.nullcontext()
        ),
        mock.patch.object(mod, "get_gfx_runtime", lambda: arch),
        mock.patch.object(mod, "_current_device_cus", lambda: cus),
    ):
        yield


@pytest.fixture(autouse=True)
def rows_env(monkeypatch):
    monkeypatch.delenv("AITER_MEGA_MHC_GFX942_ROWS", raising=False)


@pytest.mark.parametrize(
    "arch, hidden, hc, cus, expected",
    [
        ("gfx942", 5120, 4, 80, True),
        ("gfx942", 5120, 4, 304, False),
        ("gfx942", 5120, 4, 64, False),
        ("gfx950", 5120, 4, 80, False),
        ("gfx90a", 5120, 4, 80, False),
        ("gfx942", 7168, 4, 80, False),
        ("gfx942", 4096, 4, 80, False),
        ("gfx942", 5120, 8, 80, False),
        ("gfx942", 5120, 2, 80, False),
    ],
)
def test_supported_matrix(arch, hidden, hc, cus, expected):
    assert mod.mega_mhc_gfx942_rows_supported(hidden, hc, arch, cus) is expected


def test_supported_env_switch(monkeypatch):
    for cus, empty_expected in ((80, True), (304, False)):
        for value, expected in (("0", False), ("1", True), ("", empty_expected)):
            monkeypatch.setenv("AITER_MEGA_MHC_GFX942_ROWS", value)
            assert mod.mega_mhc_gfx942_rows_supported(H, 4, "gfx942", cus) is expected
    monkeypatch.setenv("AITER_MEGA_MHC_GFX942_ROWS", "1")
    assert not mod.mega_mhc_gfx942_rows_supported(H, 4, "gfx950", 80)


@pytest.mark.parametrize("mask_var", ("HSA_CU_MASK", "ROC_GLOBAL_CU_MASK"))
def test_supported_cu_mask_blocks_default(mask_var, monkeypatch):
    monkeypatch.setenv(mask_var, "0xff")
    assert not mod.mega_mhc_gfx942_rows_supported(H, 4, "gfx942", 80)
    monkeypatch.setenv("AITER_MEGA_MHC_GFX942_ROWS", "1")
    assert mod.mega_mhc_gfx942_rows_supported(H, 4, "gfx942", 80)


def test_supported_defaults_to_current_arch_and_cus():
    with fake_gpu("gfx942", cus=80):
        assert mod.mega_mhc_gfx942_rows_supported(H)
    with fake_gpu("gfx942", cus=304):
        assert not mod.mega_mhc_gfx942_rows_supported(H)
    with fake_gpu("gfx942", cus=None):
        assert not mod.mega_mhc_gfx942_rows_supported(H)
    with fake_gpu("gfx950", cus=80):
        assert not mod.mega_mhc_gfx942_rows_supported(H)


def test_exported():
    assert "mega_mhc_gfx942_rows_supported" in mod.__all__
    assert "mega_mhc_pack_rows_fn" in mod.__all__


def make_fn(hidden=512, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(24, 4 * hidden, generator=g) * 0.01


def test_pack_layout():
    fn = make_fn()
    with fake_gpu():
        pack = mod.mega_mhc_pack_rows_fn(fn)
    assert pack.shape == (64, fn.shape[1])
    assert pack.dtype == torch.bfloat16 and pack.is_contiguous()
    hi = fn.to(torch.bfloat16)
    lo = (fn - hi.float()).to(torch.bfloat16)
    torch.testing.assert_close(pack[:24], hi, rtol=0, atol=0)
    torch.testing.assert_close(pack[24:48], lo, rtol=0, atol=0)
    assert not pack[48:].any()
    # hi + lo recover fn to far better than one BF16 rounding
    torch.testing.assert_close(
        pack[:24].float() + pack[24:48].float(), fn, rtol=1e-4, atol=1e-8
    )


def test_pack_out_refresh_keeps_address():
    fn = make_fn(seed=1)
    with fake_gpu():
        pack = mod.mega_mhc_pack_rows_fn(fn)
        address = pack.data_ptr()
        new_fn = make_fn(seed=2)
        fn.data.copy_(new_fn)
        assert mod.mega_mhc_pack_rows_fn(fn, out=pack) is pack
        assert pack.data_ptr() == address
        torch.testing.assert_close(
            pack, mod.mega_mhc_pack_rows_fn(new_fn), rtol=0, atol=0
        )


def test_pack_rejects_bad_inputs():
    good = make_fn()
    with fake_gpu():
        for bad in (
            good.to(torch.bfloat16),  # dtype
            good[:23].contiguous(),  # rows
            make_fn(hidden=8),  # H not divisible by 32
            torch.zeros(24, 0),  # H = 0
            good.t().contiguous().t(),  # not contiguous
            good.flatten(),  # not a matrix
        ):
            with pytest.raises(ValueError):
                mod.mega_mhc_pack_rows_fn(bad)
        for bad_out in (
            torch.empty(64, good.shape[1]),  # dtype
            torch.empty(63, good.shape[1], dtype=torch.bfloat16),  # shape
            torch.empty(good.shape[1], 64, dtype=torch.bfloat16).t(),  # layout
        ):
            with pytest.raises(ValueError):
                mod.mega_mhc_pack_rows_fn(good, out=bad_out)
    with pytest.raises(ValueError):  # CPU tensor, no fake GPU
        mod.mega_mhc_pack_rows_fn(good)


class Fell(Exception):
    """The call left the rows path."""


class Recorder:
    """Stubs the launchers and the GEMM of the rows path and the paths it
    falls through to."""

    def __init__(self):
        self.row_calls, self.gate_calls, self.mm_calls = [], [], []
        self.asm_calls, self.pack_calls = [], []

    def row_pass(self, *args):
        self.row_calls.append(args)

    def gate_pass(self, *args):
        self.gate_calls.append(args)

    def mm(self, a, b):
        self.mm_calls.append((a, b))
        return torch.zeros(a.shape[0], b.shape[1])

    def asm(self, *args):
        self.asm_calls.append(args)
        raise Fell("asm")

    @contextlib.contextmanager
    def patched(self):
        real_pack = mod.mega_mhc_pack_rows_fn

        def counting_pack(fn, out=None):
            self.pack_calls.append(fn)
            return real_pack(fn, out)

        def no_scratch(*args, **kwargs):
            raise Fell("stream")

        asm_supported = types.ModuleType("aiter.ops.mhc")
        asm_supported.mhc_fused_post_pre_delayed_asm_supported = (
            lambda h, hc, arch: arch == "gfx942" and h == H
        )
        with (
            mock.patch.object(
                mod, "_rows_launchers", lambda: (self.row_pass, self.gate_pass)
            ),
            mock.patch.object(mod, "_rows_mm", self.mm),
            mock.patch.object(mod, "_rows_mm_available", lambda: True),
            mock.patch.object(mod, "mega_mhc_pack_rows_fn", counting_pack),
            mock.patch.object(mod, "_mega_mhc_asm", self.asm),
            mock.patch.object(mod, "mega_mhc_shuffle_fn", lambda fn: fn),
            mock.patch.object(mod, "_prepare_scratch", no_scratch),
            mock.patch.dict(sys.modules, {"aiter.ops.mhc": asm_supported}),
        ):
            yield


def cpu_pack():
    with fake_gpu():
        return mod.mega_mhc_pack_rows_fn(make_fn(H))


def lazy(*shape, dtype=torch.bfloat16):
    """Uninitialized storage: the stubbed launchers never touch it."""
    return torch.empty(*shape, dtype=dtype)


def call_args(t, mode, rows_pack=None, scalars=SCALARS):
    has_post = "no_post" not in mode
    residual = lazy(t, 4, H)
    fn = make_fn(H)
    args = [
        residual,
        fn,
        torch.tensor([0.7, 1.3, 0.9]),
        torch.randn(24),
        *scalars,
    ]
    kwargs = {
        "pre_mix": None if "identity" in mode else torch.rand(t, 4),
        "norm_weight": lazy(H),
        "rows_pack": rows_pack,
    }
    if has_post:
        kwargs.update(
            sublayer_out=lazy(t, H),
            post_layer_mix=torch.rand(t, 4, 1),
            comb_res_mix=torch.rand(t, 4, 4),
        )
    return args, kwargs


@pytest.mark.parametrize("mode, t, use_pack", ROWS_CASES)
def test_rows_path_all_modes(mode, t, use_pack):
    rec = Recorder()
    args, kwargs = call_args(t, mode, rows_pack=cpu_pack() if use_pack else None)
    with fake_gpu(), rec.patched():
        out = mod.mega_mhc(*args, **kwargs)
    has_post = "no_post" not in mode
    assert not rec.asm_calls
    (row,) = rec.row_calls
    # residual_out, layer_input, sq, residual, sublayer_out, post, comb, pre,
    # norm_weight, norm_eps, has_post, identity_pre
    assert row[3] is args[0]
    assert row[10] is has_post and row[11] is ("identity" in mode)
    assert row[9] == 1e-6
    assert (row[4] is kwargs["sublayer_out"]) if has_post else (row[4] is args[0])
    if has_post:
        assert row[0] is out[0] and row[0].shape == (t, 4, H)
        assert row[0].data_ptr() != args[0].data_ptr()
    else:
        assert row[0] is args[0] and out[0] is args[0]
    if "identity" not in mode:
        assert row[7] is kwargs["pre_mix"]
    post_out, comb_out, layer_input, next_pre = out[1:]
    assert post_out.shape == (t, 4, 1) and comb_out.shape == (t, 4, 4)
    assert layer_input.shape == (t, H) and layer_input.dtype == torch.bfloat16
    assert next_pre.shape == (t, 4)
    assert row[1] is layer_input
    (gate,) = rec.gate_calls
    # next_pre, post_out, comb_out, dots, sq, scale, base, hidden, rms_eps,
    # hc_pre_eps, hc_sinkhorn_eps, post_mult, sinkhorn_repeat, transposed
    assert gate[0] is next_pre and gate[1] is post_out and gate[2] is comb_out
    assert gate[4] is row[2] and gate[7] == H
    assert gate[8:13] == SCALARS
    assert gate[9] != gate[10]
    a, b = rec.mm_calls[0]
    if t >= TRANSPOSED_MIN:
        assert gate[13] is True
        assert a.shape == (48, 4 * H) and b.shape == (4 * H, t)
    else:
        assert gate[13] is False
        assert a.shape == (t, 4 * H) and b.shape == (4 * H, 64)


def test_orientation_threshold():
    for t, transposed in (
        (NO_POST_MIN, False),
        (TRANSPOSED_MIN - 1, False),
        (TRANSPOSED_MIN, True),
    ):
        rec = Recorder()
        args, kwargs = call_args(t, "no_post")
        with fake_gpu(), rec.patched():
            mod.mega_mhc(*args, **kwargs)
        assert rec.gate_calls[0][13] is transposed


def test_rows_pack_is_used_not_repacked():
    with fake_gpu():
        pack = mod.mega_mhc_pack_rows_fn(make_fn(H))
    rec = Recorder()
    args, kwargs = call_args(POST_MIN, "post", rows_pack=pack)
    with fake_gpu(), rec.patched():
        mod.mega_mhc(*args, **kwargs)
    assert not rec.pack_calls
    assert rec.mm_calls[0][1].data_ptr() == pack.data_ptr()


def test_missing_rows_pack_packs_fn():
    rec = Recorder()
    args, kwargs = call_args(POST_NO_PACK_MIN, "post")
    with fake_gpu(), rec.patched():
        mod.mega_mhc(*args, **kwargs)
    assert len(rec.pack_calls) == 1 and rec.pack_calls[0] is args[1]


@pytest.mark.parametrize("use_pack", (False, True), ids=PACK_IDS)
@pytest.mark.parametrize("mode", MODES)
def test_at_threshold_takes_rows_path(mode, use_pack):
    rec = Recorder()
    args, kwargs = call_args(
        rows_min(mode, use_pack), mode, rows_pack=cpu_pack() if use_pack else None
    )
    with fake_gpu(), rec.patched():
        mod.mega_mhc(*args, **kwargs)
    assert len(rec.row_calls) == 1 and not rec.asm_calls


@pytest.mark.parametrize("use_pack", (False, True), ids=PACK_IDS)
@pytest.mark.parametrize("mode", MODES)
def test_below_threshold_skips_rows_path(mode, use_pack):
    rec = Recorder()
    args, kwargs = call_args(
        rows_min(mode, use_pack) - 1, mode, rows_pack=cpu_pack() if use_pack else None
    )
    with fake_gpu(), rec.patched(), pytest.raises(Fell) as fell:
        mod.mega_mhc(*args, **kwargs)
    assert not rec.row_calls and not rec.mm_calls
    # post mode keeps the ASM seam; the others the stream kernels
    has_post = "no_post" not in mode
    assert fell.value.args == ("asm" if has_post else "stream",)
    assert bool(rec.asm_calls) is has_post


@pytest.mark.parametrize("mode", ("post", "identity_pre"))
def test_post_modes_need_more_tokens_than_no_post(mode):
    """Between the two thresholds only the modes without post-mix take the
    rows path; the ASM seam is faster below POST_MIN."""
    assert NO_POST_MIN < POST_MIN
    rec = Recorder()
    args, kwargs = call_args(NO_POST_MIN, mode, rows_pack=cpu_pack())
    with fake_gpu(), rec.patched(), pytest.raises(Fell) as fell:
        mod.mega_mhc(*args, **kwargs)
    assert fell.value.args == ("asm",) and not rec.row_calls


@pytest.mark.parametrize("mode", ("post", "identity_pre"))
def test_post_modes_without_pack_need_more_tokens_than_with_pack(mode):
    """Between POST_MIN and POST_NO_PACK_MIN a prebuilt rows_pack takes the
    rows path; packing fn on every call is slower than the ASM seam."""
    assert POST_MIN < POST_NO_PACK_MIN
    rec = Recorder()
    args, kwargs = call_args(POST_MIN, mode, rows_pack=cpu_pack())
    with fake_gpu(), rec.patched():
        mod.mega_mhc(*args, **kwargs)
    assert len(rec.row_calls) == 1 and not rec.asm_calls
    rec = Recorder()
    args, kwargs = call_args(POST_MIN, mode)
    with fake_gpu(), rec.patched(), pytest.raises(Fell) as fell:
        mod.mega_mhc(*args, **kwargs)
    assert fell.value.args == ("asm",) and not rec.row_calls and not rec.pack_calls


def test_no_post_threshold_does_not_depend_on_rows_pack():
    for pack in (None, cpu_pack()):
        rec = Recorder()
        args, kwargs = call_args(NO_POST_MIN, "no_post", rows_pack=pack)
        with fake_gpu(), rec.patched():
            mod.mega_mhc(*args, **kwargs)
        assert len(rec.row_calls) == 1


@pytest.mark.parametrize("mode", MODES)
def test_env_off_skips_rows_path(mode, monkeypatch):
    monkeypatch.setenv("AITER_MEGA_MHC_GFX942_ROWS", "0")
    rec = Recorder()
    args, kwargs = call_args(rows_min(mode), mode)
    with fake_gpu(), rec.patched(), pytest.raises(Fell):
        mod.mega_mhc(*args, **kwargs)
    assert not rec.row_calls


@pytest.mark.parametrize("arch", ("gfx950", "gfx90a"))
def test_other_arch_skips_rows_path(arch):
    rec = Recorder()
    args, kwargs = call_args(POST_NO_PACK_MIN, "post")
    with fake_gpu(arch), rec.patched(), pytest.raises(Fell):
        mod.mega_mhc(*args, **kwargs)
    assert not rec.row_calls


@pytest.mark.parametrize("use_pack", (False, True), ids=PACK_IDS)
@pytest.mark.parametrize("mode", MODES)
def test_304cu_gfx942_skips_by_default_and_runs_with_opt_in(
    mode, use_pack, monkeypatch
):
    pack = cpu_pack() if use_pack else None
    for t in (POST_NO_PACK_MIN, TRANSPOSED_MIN):
        rec = Recorder()
        args, kwargs = call_args(t, mode, rows_pack=pack)
        with fake_gpu("gfx942", cus=304), rec.patched(), pytest.raises(Fell) as fell:
            mod.mega_mhc(*args, **kwargs)
        has_post = "no_post" not in mode
        assert not rec.row_calls and not rec.mm_calls
        assert fell.value.args == ("asm" if has_post else "stream",)
    monkeypatch.setenv("AITER_MEGA_MHC_GFX942_ROWS", "1")
    rec = Recorder()
    args, kwargs = call_args(POST_NO_PACK_MIN, mode, rows_pack=pack)
    with fake_gpu("gfx942", cus=304), rec.patched():
        mod.mega_mhc(*args, **kwargs)
    assert len(rec.row_calls) == 1 and not rec.asm_calls


def test_other_calls_skip_rows_path():
    cases = (
        ("mxfp8 output", {"out_dtype": "mxfp8"}, "gfx942"),
        ("shuffled fn", {"w_preshuffle_bf16": True}, "gfx942"),
        ("zero repeats", {}, "gfx942"),
    )
    for name, extra, arch in cases:
        rec = Recorder()
        args, kwargs = call_args(NO_POST_MIN, "no_post")
        if name == "zero repeats":
            args[4:] = [1e-6, 1e-6, 1e-6, 2.0, 0]
        if name == "shuffled fn":
            args[1] = torch.empty(H // 32, 4, 3, 4, 16, 4, dtype=torch.int32)
        with fake_gpu(arch), rec.patched():
            try:
                mod.mega_mhc(*args, **kwargs, **extra)
            except (Fell, RuntimeError):
                pass
        assert not rec.row_calls, name


def test_misaligned_inputs_skip_rows_path():
    base = torch.empty(NO_POST_MIN * 4 * H + 1, dtype=torch.bfloat16)
    rec = Recorder()
    args, kwargs = call_args(NO_POST_MIN, "no_post")
    args[0] = base[1:].view(NO_POST_MIN, 4, H)
    assert args[0].data_ptr() % 16
    with fake_gpu(), rec.patched(), pytest.raises(Fell):
        mod.mega_mhc(*args, **kwargs)
    assert not rec.row_calls


@pytest.mark.parametrize(
    "bad",
    (
        lambda: torch.empty(64, 4 * H),  # dtype
        lambda: torch.empty(48, 4 * H, dtype=torch.bfloat16),  # shape
        lambda: torch.empty(4 * H, 64, dtype=torch.bfloat16).t(),  # layout
    ),
)
def test_invalid_rows_pack_raises(bad):
    rec = Recorder()
    args, kwargs = call_args(NO_POST_MIN, "no_post", rows_pack=bad())
    with fake_gpu(), rec.patched(), pytest.raises(ValueError, match="rows_pack"):
        mod.mega_mhc(*args, **kwargs)
    assert not rec.row_calls


def test_launcher_names_are_specific():
    """compile_ops registers torch.ops.aiter.<function name>: keep it unique."""
    seen = []

    def fake_compile_ops(module, fc_name=None, **kwargs):
        def decorate(fn):
            seen.append((module, fc_name, fn.__name__, kwargs.get("develop")))
            return fn

        return decorate

    with mock.patch.object(mod, "compile_ops", fake_compile_ops):
        mod._rows_launchers.__wrapped__()
    assert seen == [
        (
            "module_mega_mhc_rows_gfx942",
            f"mega_mhc_rows_gfx942_{step}",
            f"_mega_mhc_rows_gfx942_{step}",
            True,
        )
        for step in ("phase1", "gates")
    ]


def test_torch_without_mm_out_dtype_skips_rows_path():
    rec = Recorder()
    args, kwargs = call_args(POST_NO_PACK_MIN, "post")
    with (
        fake_gpu(),
        rec.patched(),
        mock.patch.object(mod, "_rows_mm_available", lambda: False),
        pytest.raises(Fell),
    ):
        mod.mega_mhc(*args, **kwargs)
    assert not rec.row_calls and not rec.mm_calls
    assert rec.asm_calls


def test_empty_batch_skips_rows_path():
    rec = Recorder()
    args, kwargs = call_args(0, "no_post")
    with fake_gpu(), rec.patched(), pytest.raises(Fell):
        mod.mega_mhc(*args, **kwargs)
    assert not rec.row_calls


def test_flat_post_layer_mix_takes_rows_path():
    rec = Recorder()
    args, kwargs = call_args(POST_NO_PACK_MIN, "post")
    kwargs["post_layer_mix"] = torch.rand(POST_NO_PACK_MIN, 4)
    with fake_gpu(), rec.patched():
        mod.mega_mhc(*args, **kwargs)
    assert rec.row_calls[0][5] is kwargs["post_layer_mix"]


def test_float_inputs_need_only_element_alignment():
    """The kernels read hc_scale, hc_base and the mixes element by element."""
    rec = Recorder()
    args, kwargs = call_args(POST_NO_PACK_MIN, "post")
    args[2] = torch.rand(2, 3)[1]
    args[3] = torch.rand(25)[1:]
    kwargs["pre_mix"] = torch.rand(POST_NO_PACK_MIN * 4 + 1)[1:].view(
        POST_NO_PACK_MIN, 4
    )
    assert args[2].data_ptr() % 16 and args[3].data_ptr() % 16
    with fake_gpu(), rec.patched():
        mod.mega_mhc(*args, **kwargs)
    assert len(rec.row_calls) == 1


@pytest.mark.parametrize("which", ("sublayer_out", "residual_out", "norm_weight"))
def test_misaligned_vector_inputs_skip_rows_path(which):
    rec = Recorder()
    args, kwargs = call_args(POST_NO_PACK_MIN, "post")
    shapes = {
        "sublayer_out": (POST_NO_PACK_MIN, H),
        "residual_out": (POST_NO_PACK_MIN, 4, H),
        "norm_weight": (H,),
    }
    n = 1
    for dim in shapes[which]:
        n *= dim
    kwargs[which] = torch.empty(n + 1, dtype=torch.bfloat16)[1:].view(shapes[which])
    assert kwargs[which].data_ptr() % 16
    with fake_gpu(), rec.patched(), pytest.raises(Fell):
        mod.mega_mhc(*args, **kwargs)
    assert not rec.row_calls


def test_residual_out_must_not_alias_residual():
    rec = Recorder()
    args, kwargs = call_args(POST_NO_PACK_MIN, "post")
    kwargs["residual_out"] = args[0]
    with fake_gpu(), rec.patched(), pytest.raises(ValueError, match="share storage"):
        mod.mega_mhc(*args, **kwargs)
    assert not rec.row_calls


# --------------------------------------------------------------------- GPU tests


def _reference_case(t, mode, device="cuda", seed=0, scalars=SCALARS):
    _require_real_aiter()
    base = _base()
    r, y, fn, scale, base_, post, comb, pre, weight = base.make_inputs(
        t, H, device=device, seed=seed
    )
    args = (r, fn, scale, base_, *scalars)
    kwargs = {"pre_mix": pre, "norm_weight": weight}
    if "no_post" not in mode:
        kwargs.update(sublayer_out=y, post_layer_mix=post, comb_res_mix=comb)
    if "identity" in mode:
        kwargs["pre_mix"] = None
    return args, kwargs, base.reference_for(args, kwargs)


def _check(out, reference):
    _base().check(out, reference)


@contextlib.contextmanager
def _rows_opt_in():
    """Opt in to the rows path on any gfx942 GPU (including 304-CU MI300X CI)."""
    with mock.patch.dict(os.environ, {"AITER_MEGA_MHC_GFX942_ROWS": "1"}):
        yield


def _call_rows(args, kwargs, rows_pack=None):
    """mega_mhc with explicit rows opt-in, asserting that the rows path ran."""
    _require_real_aiter()
    with (
        _rows_opt_in(),
        mock.patch.object(
            mod, "_mega_mhc_rows_gfx942", wraps=mod._mega_mhc_rows_gfx942
        ) as rows,
    ):
        out = mod.mega_mhc(*args, **kwargs, rows_pack=rows_pack)
    rows.assert_called_once()
    return out


@needs_gfx942
def test_real_aiter_imported_on_gfx942():
    _require_real_aiter()


@needs_gfx942
def test_gpu_default_dispatch_matches_cu_count():
    """Unset AITER_MEGA_MHC_GFX942_ROWS enables rows only on unmasked 80-CU gfx942."""
    _require_real_aiter()
    cu = torch.cuda.get_device_properties(0).multi_processor_count
    masked = any(
        os.environ.get(name) is not None
        for name in ("HSA_CU_MASK", "ROC_GLOBAL_CU_MASK")
    )
    expected = cu == mod._ROWS_GFX942_DEFAULT_CUS and not masked
    assert mod.mega_mhc_gfx942_rows_supported(H) is expected
    args, kwargs, _ = _reference_case(POST_NO_PACK_MIN, "post")
    pack = mod.mega_mhc_pack_rows_fn(args[1])
    for rows_pack in (None, pack):
        with mock.patch.object(
            mod, "_mega_mhc_rows_gfx942", wraps=mod._mega_mhc_rows_gfx942
        ) as rows:
            mod.mega_mhc(*args, **kwargs, rows_pack=rows_pack)
        assert rows.called is expected


@needs_gfx942
@pytest.mark.parametrize("mode, t, use_pack", ROWS_CASES)
def test_gpu_matches_reference(mode, t, use_pack):
    args, kwargs, reference = _reference_case(t, mode)
    pack = mod.mega_mhc_pack_rows_fn(args[1]) if use_pack else None
    _check(_call_rows(args, kwargs, pack), reference)


# T that is no multiple of a row tile: the phase-1 and gate kernels must guard
# row >= T (post modes at the 4096 threshold + 1, no-post modes at 1024 + 1).
RAGGED_CASES = [
    pytest.param(mode, rows_min(mode) + 1, id=f"{mode}-{rows_min(mode) + 1}")
    for mode in MODES
]


@needs_gfx942
@pytest.mark.parametrize("mode, t", RAGGED_CASES)
def test_gpu_ragged_token_count(mode, t):
    args, kwargs, reference = _reference_case(t, mode)
    pack = mod.mega_mhc_pack_rows_fn(args[1])
    _check(_call_rows(args, kwargs, pack), reference)


@needs_gfx942
@pytest.mark.parametrize("repeat", (1, 5))
@pytest.mark.parametrize("mode", ("post", "no_post_identity"))
def test_gpu_sinkhorn_repeat_not_20(mode, repeat):
    scalars = (*SCALARS[:4], repeat)
    t = rows_min(mode)
    args, kwargs, reference = _reference_case(t, mode, scalars=scalars)
    pack = mod.mega_mhc_pack_rows_fn(args[1])
    _check(_call_rows(args, kwargs, pack), reference)


@needs_gfx942
def test_gpu_weight_update_in_place_eager_and_graph():
    t = POST_MIN
    args, kwargs, _ = _reference_case(t, "post")
    fn = args[1]
    pack = mod.mega_mhc_pack_rows_fn(fn)
    address = pack.data_ptr()
    # Warm up (JIT build, hipBLASLt handle and workspace) on the capture stream.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            _call_rows(args, kwargs, pack)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with (
        _rows_opt_in(),
        mock.patch.object(
            mod, "_mega_mhc_rows_gfx942", wraps=mod._mega_mhc_rows_gfx942
        ) as rows,
        torch.cuda.graph(graph, stream=stream),
    ):
        captured = mod.mega_mhc(*args, **kwargs, rows_pack=pack)
    rows.assert_called_once()
    torch.cuda.current_stream().wait_stream(stream)
    # The weights change after the capture; the pack is refreshed in place.
    fn.data.copy_(torch.randn_like(fn) * 0.02)
    assert mod.mega_mhc_pack_rows_fn(fn, out=pack) is pack
    assert pack.data_ptr() == address
    reference = _base().reference_for(args, kwargs)
    graph.replay()
    torch.cuda.synchronize()
    _check(captured, reference)
    _check(_call_rows(args, kwargs, pack), reference)


@needs_gfx942
def test_gpu_unaligned_float_inputs():
    """hc_scale, hc_base and pre_mix at 4-byte offsets still take the rows path."""
    t = POST_NO_PACK_MIN
    args, kwargs, _ = _reference_case(t, "post")
    args = list(args)
    args[2] = torch.stack([args[2], args[2]])[1]
    args[3] = torch.cat([args[3][:1], args[3]])[1:]
    kwargs["pre_mix"] = torch.cat(
        [kwargs["pre_mix"].flatten()[:1], kwargs["pre_mix"].flatten()]
    )[1:].view(t, 4)
    assert args[2].data_ptr() % 16 and args[3].data_ptr() % 16
    _check(_call_rows(args, kwargs), _base().reference_for(args, kwargs))


@needs_gfx942
def test_gpu_fp32_norm_weight_matches_bf16():
    """The row kernel also takes an FP32 norm weight (mega_mhc passes BF16)."""
    t = 1024
    args, kwargs, _ = _reference_case(t, "no_post_identity")
    residual, hc_base = args[0], args[3]
    row_pass, _ = mod._rows_launchers()
    outs = []
    for weight in (kwargs["norm_weight"], kwargs["norm_weight"].float()):
        layer_input = torch.empty(t, H, device="cuda", dtype=torch.bfloat16)
        sq = torch.empty(t, 2, device="cuda", dtype=torch.float32)
        row_pass(
            residual,
            layer_input,
            sq,
            residual,
            residual,
            hc_base,
            hc_base,
            hc_base,
            weight,
            SCALARS[0],
            False,
            True,
        )
        outs.append(layer_input)
    torch.testing.assert_close(outs[0], outs[1], rtol=0, atol=0)


@needs_gfx942
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="needs two GPUs",
)
def test_gpu_two_devices_one_process():
    torch.cuda.set_device(0)
    for index in (0, 1):
        device = f"cuda:{index}"
        args, kwargs, reference = _reference_case(
            POST_NO_PACK_MIN, "post", device, seed=index
        )
        _check(_call_rows(args, kwargs), reference)
    # back on the first device after the second
    args, kwargs, reference = _reference_case(NO_POST_MIN, "no_post_identity", "cuda:0")
    _check(_call_rows(args, kwargs), reference)


# --------------------------------------------------------------------- benchmark


def _bench_calls(scalars, triton_fn):
    """Backends taking every tensor positionally, so that run_perftest rotates
    them (and the pack) through the L2 cache."""

    def keywords(pre, y, post, comb, weight, out):
        return {
            "pre_mix": pre,
            "sublayer_out": y,
            "post_layer_mix": post,
            "comb_res_mix": comb,
            "norm_weight": weight,
            "residual_out": out,
        }

    def rows_pack(r, fn, scale, base, pre, y, post, comb, weight, out, pack):
        return mod.mega_mhc(
            r,
            fn,
            scale,
            base,
            *scalars,
            **keywords(pre, y, post, comb, weight, out),
            rows_pack=pack,
        )

    def rows(r, fn, scale, base, pre, y, post, comb, weight, out, pack):
        # the default call: fn is packed on every call
        return mod.mega_mhc(
            r, fn, scale, base, *scalars, **keywords(pre, y, post, comb, weight, out)
        )

    def asm(r, fn, scale, base, pre, y, post, comb, weight, out, pack):
        # AITER_MEGA_MHC_GFX942_ROWS=0 (see run_bench) keeps the ASM seam
        return mod.mega_mhc(
            r, fn, scale, base, *scalars, **keywords(pre, y, post, comb, weight, out)
        )

    def triton(r, fn, scale, base, pre, y, post, comb, weight, out, pack):
        return triton_fn(
            r, fn, scale, base, *scalars, **keywords(pre, y, post, comb, weight, out)
        )

    # backend -> (call, AITER_MEGA_MHC_GFX942_ROWS)
    return {
        "rows_pack": (rows_pack, "1"),
        "rows": (rows, "1"),
        "asm": (asm, "0"),
        "triton": (triton, "1"),
    }


def run_bench(token_counts, num_iters):
    """Rows path with a prebuilt rows_pack (rows_pack) and with fn packed on
    every call (rows) against the ASM seam and Triton (post-mix with pre_mix,
    BF16).

    The rows entries run the rows path whatever T is: their thresholds are
    lifted.
    """
    import pandas as pd

    from aiter.ops.triton.fusions.mhc_fused_post_pre_delayed_rmsnorm import (
        mhc_fused_post_pre_delayed_rmsnorm,
    )
    from aiter.test_common import run_perftest

    if not _host_is_gfx942():
        raise SystemExit("--bench needs a gfx942 GPU")
    _require_real_aiter()
    base = _base()
    calls = _bench_calls(SCALARS, mhc_fused_post_pre_delayed_rmsnorm)
    rows = []
    for t in token_counts:
        args, kwargs, reference = _reference_case(t, "post")
        tensors = (
            *args[:4],
            kwargs["pre_mix"],
            kwargs["sublayer_out"],
            kwargs["post_layer_mix"],
            kwargs["comb_res_mix"],
            kwargs["norm_weight"],
            torch.empty_like(args[0]),
            mod.mega_mhc_pack_rows_fn(args[1]),
        )
        row = {"T": t, "H": H}
        for name, (call, rows_env_value) in calls.items():
            with contextlib.ExitStack() as stack:
                stack.enter_context(
                    mock.patch.dict(
                        os.environ, {"AITER_MEGA_MHC_GFX942_ROWS": rows_env_value}
                    )
                )
                if name.startswith("rows"):
                    for threshold in (
                        "_ROWS_GFX942_POST_MIN_TOKENS",
                        "_ROWS_GFX942_POST_NO_PACK_MIN_TOKENS",
                    ):
                        stack.enter_context(mock.patch.object(mod, threshold, 1))
                with mock.patch.object(
                    mod, "_mega_mhc_rows_gfx942", wraps=mod._mega_mhc_rows_gfx942
                ) as launched:
                    out = call(*tensors)
                assert launched.called is name.startswith("rows"), f"{name} at T={t}"
                # mhc_seam_fused_asm truncates residual_out to BF16 instead of
                # rounding to nearest even; op_tests/test_mhc_seam.py checks it
                # against its own truncated output.
                if name != "asm":
                    base.check(out, reference)
                _, us = run_perftest(call, *tensors, num_iters=num_iters)
            row[f"{name}_us"] = us
        row["rows_pack_vs_asm"] = row["asm_us"] / row["rows_pack_us"]
        row["rows_vs_asm"] = row["asm_us"] / row["rows_us"]
        row["rows_vs_triton"] = row["triton_us"] / row["rows_us"]
        rows.append(row)
    mod.logger.info(
        "\n%s", pd.DataFrame(rows).to_string(index=False, float_format="%.2f")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--bench", action="store_true", help="run the micro-benchmark")
    parser.add_argument(
        "-t",
        "--tokens",
        type=int,
        nargs="+",
        default=BENCH_TOKEN_COUNTS,
        help="prefill sizes for --bench",
    )
    parser.add_argument("--num-iters", type=int, default=101)
    options = parser.parse_args()
    if options.bench:
        run_bench(options.tokens, options.num_iters)
    else:
        sys.exit(pytest.main([__file__, "-q"]))


if __name__ == "__main__":
    main()
