# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Pure-Python unit tests for Mega-MHC scratch workspace cache and prewarm."""

from __future__ import annotations

import contextlib
import importlib.util
import math
import os
import pathlib
import sys
import threading
import types
import unittest
from unittest import mock

_MEGA_MHC_PATH = (
    pathlib.Path(__file__).resolve().parents[1] / "aiter" / "ops" / "mega_mhc.py"
)


class _FakeDevice:
    def __init__(self, spec="cuda:0", index=None):
        if isinstance(spec, _FakeDevice):
            self.type = spec.type
            self.index = spec.index
        elif isinstance(spec, str):
            if ":" in spec:
                dev_type, idx_s = spec.split(":", 1)
                self.type = dev_type
                self.index = int(idx_s)
            else:
                self.type = spec
                self.index = index
        else:
            self.type = "cuda"
            self.index = int(spec)

    def __eq__(self, other):
        return (
            isinstance(other, _FakeDevice)
            and self.type == other.type
            and self.index == other.index
        )

    def __hash__(self):
        return hash((self.type, self.index))

    def __repr__(self):
        return f"device(type={self.type!r}, index={self.index!r})"


class _FakeStorage:
    def __init__(self, ptr: int):
        self._ptr = ptr

    def data_ptr(self) -> int:
        return self._ptr


class _FakeTensor:
    _next_storage_id = 1

    def __init__(self, shape, dtype="float32", device=None, storage=None):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device if device is not None else _FakeDevice("cuda:0")
        if storage is None:
            storage = _FakeStorage(_FakeTensor._next_storage_id)
            _FakeTensor._next_storage_id += 1
        self._storage = storage

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def is_cuda(self):
        return self.device.type == "cuda"

    def is_contiguous(self):
        return True

    def contiguous(self):
        return self

    def untyped_storage(self):
        return self._storage

    def numel(self):
        return math.prod(self.shape) if self.shape else 1

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        if len(shape) == 1 and shape[0] == -1:
            return _FakeTensor((self.numel(),), self.dtype, self.device, self._storage)
        new_shape = list(shape)
        if -1 in new_shape:
            neg_idx = new_shape.index(-1)
            known = math.prod(d for d in new_shape if d != -1)
            new_shape[neg_idx] = self.numel() // known
        return _FakeTensor(tuple(new_shape), self.dtype, self.device, self._storage)

    def unsqueeze(self, dim):
        s = list(self.shape)
        s.insert(dim, 1)
        return _FakeTensor(tuple(s), self.dtype, self.device, self._storage)

    def expand(self, *shape):
        return _FakeTensor(tuple(shape), self.dtype, self.device, self._storage)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self.shape[0])
            new_len = len(range(start, stop, step))
            return _FakeTensor(
                (new_len, *self.shape[1:]), self.dtype, self.device, self._storage
            )
        if isinstance(idx, tuple) and len(idx) == 2:
            row, col = idx
            if isinstance(row, int) and isinstance(col, slice):
                start, stop, step = col.indices(self.shape[1])
                new_len = len(range(start, stop, step))
                return _FakeTensor(
                    (new_len, *self.shape[2:]), self.dtype, self.device, self._storage
                )
        if isinstance(idx, int):
            return _FakeTensor(self.shape[1:], self.dtype, self.device, self._storage)
        raise NotImplementedError(f"unsupported fake slice: {idx!r}")


class _FakeCudaState:
    def __init__(self):
        self.current_dev = 0
        self.streams = {0: 0x1000, 1: 0x2000}
        self.cu_counts = {0: 256, 1: 256}
        self.capturing = False
        self.get_device_props_calls = 0
        self.sync_calls = []

    def current_device(self):
        return self.current_dev

    @contextlib.contextmanager
    def device(self, dev):
        prev = self.current_dev
        if isinstance(dev, int):
            self.current_dev = dev
        elif getattr(dev, "index", None) is not None:
            self.current_dev = dev.index
        try:
            yield
        finally:
            self.current_dev = prev

    def current_stream(self, dev=None):
        idx = self.current_dev
        if isinstance(dev, int):
            idx = dev
        elif getattr(dev, "index", None) is not None:
            idx = dev.index
        return types.SimpleNamespace(cuda_stream=self.streams.get(idx, 0x1000))

    def get_device_properties(self, dev):
        self.get_device_props_calls += 1
        idx = dev if isinstance(dev, int) else getattr(dev, "index", self.current_dev)
        if idx is None:
            idx = self.current_dev
        return types.SimpleNamespace(multi_processor_count=self.cu_counts.get(idx, 256))

    def is_current_stream_capturing(self):
        return self.capturing

    def synchronize(self, dev=None):
        self.sync_calls.append(dev)


def _load_isolated_mega_mhc():
    """Load aiter/ops/mega_mhc.py in isolation with mocked torch/triton/aiter deps."""
    cuda_state = _FakeCudaState()

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _FakeTensor
    fake_torch.device = _FakeDevice
    fake_torch.float32 = "float32"
    fake_torch.int32 = "int32"
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.uint8 = "uint8"
    fake_torch.float8_e4m3fn = "float8_e4m3fn"
    fake_torch.cuda = cuda_state
    fake_torch.no_grad = contextlib.nullcontext

    def _shape_arg(args):
        if len(args) == 1 and isinstance(args[0], (tuple, list)):
            return tuple(args[0])
        return tuple(args)

    fake_torch.empty = lambda *args, device=None, dtype="float32": _FakeTensor(
        _shape_arg(args), dtype=dtype, device=_FakeDevice(device or "cuda:0")
    )
    fake_torch.empty_like = lambda t: _FakeTensor(
        t.shape, dtype=t.dtype, device=t.device
    )
    fake_torch.zeros = lambda *args, device=None, dtype="float32": _FakeTensor(
        _shape_arg(args), dtype=dtype, device=_FakeDevice(device or "cuda:0")
    )
    fake_torch.ones = lambda *args, device=None, dtype="float32": _FakeTensor(
        _shape_arg(args), dtype=dtype, device=_FakeDevice(device or "cuda:0")
    )
    fake_torch.full = lambda shape, _val, device=None, dtype="float32": _FakeTensor(
        tuple(shape), dtype=dtype, device=_FakeDevice(device or "cuda:0")
    )
    fake_torch.eye = lambda n, device=None, dtype="float32": _FakeTensor(
        (n, n), dtype=dtype, device=_FakeDevice(device or "cuda:0")
    )

    fake_triton = types.ModuleType("triton")
    fake_triton.jit = lambda *a, **kw: (lambda fn: fn)
    fake_triton.cdiv = lambda x, y: (x + y - 1) // y
    fake_tl = types.ModuleType("triton.language")
    fake_tl.constexpr = object
    fake_triton.language = fake_tl

    pkg = "_mega_mhc_isolated"
    fake_root = types.ModuleType(pkg)
    fake_root.__path__ = []
    fake_root.logger = types.SimpleNamespace(warning=lambda *a, **kw: None)

    fake_ops = types.ModuleType(f"{pkg}.ops")
    fake_ops.__path__ = []

    fake_jit = types.ModuleType(f"{pkg}.jit")
    fake_jit.__path__ = []
    fake_jit_core = types.ModuleType(f"{pkg}.jit.core")
    fake_jit_core.compile_ops = lambda *a, **kw: (lambda fn: fn)
    fake_jit_utils = types.ModuleType(f"{pkg}.jit.utils")
    fake_jit_utils.__path__ = []
    fake_asm_guard = types.ModuleType(f"{pkg}.jit.utils.asm_guard")
    fake_asm_guard.is_gfx1250_asm_supported = lambda: True
    fake_chip_info = types.ModuleType(f"{pkg}.jit.utils.chip_info")
    fake_chip_info.get_gfx_runtime = lambda: "gfx1250"

    injected = {
        "torch": fake_torch,
        "triton": fake_triton,
        "triton.language": fake_tl,
        pkg: fake_root,
        f"{pkg}.ops": fake_ops,
        f"{pkg}.jit": fake_jit,
        f"{pkg}.jit.core": fake_jit_core,
        f"{pkg}.jit.utils": fake_jit_utils,
        f"{pkg}.jit.utils.asm_guard": fake_asm_guard,
        f"{pkg}.jit.utils.chip_info": fake_chip_info,
    }
    saved = {name: sys.modules.get(name) for name in injected}
    try:
        sys.modules.update(injected)
        spec = importlib.util.spec_from_file_location(
            f"{pkg}.ops.mega_mhc", _MEGA_MHC_PATH
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod, cuda_state
    finally:
        sys.modules.pop(f"{pkg}.ops.mega_mhc", None)
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


class TestMegaMHCScratchCache(unittest.TestCase):
    def setUp(self):
        self.mod, self.cuda = _load_isolated_mega_mhc()
        self.dev0 = _FakeDevice("cuda:0")
        self.dev1 = _FakeDevice("cuda:1")
        self.arch = "gfx1250"
        self.gfx_calls = 0

        def _fake_gfx():
            self.gfx_calls += 1
            return self.arch

        self.mod.get_gfx_runtime = _fake_gfx
        self.mod.is_gfx1250_asm_supported = lambda: True

    def test_ws_cache_hit_and_device_cu_cache(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            ws1 = self.mod._prepare_scratch(self.dev0, 64, 5120)
            self.assertEqual(self.gfx_calls, 1)
            self.assertEqual(self.cuda.get_device_props_calls, 1)

            # Repeated identical call hits ws_cache without calling get_gfx_runtime
            # or get_device_properties again.
            ws2 = self.mod._prepare_scratch(self.dev0, 64, 5120)
            self.assertIs(ws1, ws2)
            self.assertEqual(self.gfx_calls, 1)
            self.assertEqual(self.cuda.get_device_props_calls, 1)

            # Cache miss on a different token count still reuses cached _device_cus.
            ws3 = self.mod._prepare_scratch(self.dev0, 128, 5120)
            self.assertIsNot(ws1, ws3)
            self.assertEqual(ws3.tokens, 128)
            self.assertEqual(self.gfx_calls, 2)
            self.assertEqual(self.cuda.get_device_props_calls, 1)

    def test_ws_cache_misses_on_asm_env_tokens_and_stream(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            ws_default = self.mod._prepare_scratch(self.dev0, 64, 5120)
            self.assertIsNotNone(ws_default.asm_partials)

            # Toggling AITER_MEGA_MHC_ASM=0 misses and drops asm_partials.
            os.environ["AITER_MEGA_MHC_ASM"] = "0"
            ws_hip = self.mod._prepare_scratch(self.dev0, 64, 5120)
            self.assertIsNot(ws_default, ws_hip)
            self.assertIsNone(ws_hip.asm_partials)

            # Switching back to unset hits the original cached workspace.
            del os.environ["AITER_MEGA_MHC_ASM"]
            self.assertIs(self.mod._prepare_scratch(self.dev0, 64, 5120), ws_default)

            # Changing stream misses and isolates scratch per stream.
            self.cuda.streams[0] = 0x3000
            ws_other_stream = self.mod._prepare_scratch(self.dev0, 64, 5120)
            self.assertIsNot(ws_default, ws_other_stream)
            self.assertEqual(ws_other_stream.stream, 0x3000)

            # prepare_mega_mhc (reuse_scratch=False) and explicit split_k bypass cache.
            self.cuda.streams[0] = 0x1000
            ws_private = self.mod.prepare_mega_mhc(self.dev0, 64, 5120)
            self.assertIsNot(ws_private, ws_default)
            ws_split = self.mod._prepare_scratch(self.dev0, 64, 5120, split_k=4)
            self.assertIsNot(ws_split, ws_default)
            self.assertEqual(ws_split.variant, "generic")

    def test_ws_cache_invalidates_when_scratch_grows(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            # Populate stream 0x1000 and another stream 0x2000 on device 0.
            ws_small = self.mod._prepare_scratch(self.dev0, 64, 5120)
            old_part_ptr = ws_small.partials.untyped_storage().data_ptr()

            self.cuda.streams[0] = 0x2000
            ws_stream2 = self.mod._prepare_scratch(self.dev0, 64, 5120)

            # Switch back to stream 0x1000 and grow buffers with T=4096.
            self.cuda.streams[0] = 0x1000
            ws_large = self.mod._prepare_scratch(self.dev0, 4096, 5120)
            new_part_ptr = ws_large.partials.untyped_storage().data_ptr()
            self.assertNotEqual(old_part_ptr, new_part_ptr)
            self.assertGreaterEqual(len(self.mod._SCRATCH.retired), 1)

            # Previous T=64 entry on stream 0x1000 was invalidated and now points to
            # the newly grown buffer rather than the retired buffer.
            ws_small_refreshed = self.mod._prepare_scratch(self.dev0, 64, 5120)
            self.assertIsNot(ws_small_refreshed, ws_small)
            self.assertEqual(
                ws_small_refreshed.partials.untyped_storage().data_ptr(), new_part_ptr
            )

            # Unrelated stream 0x2000 entry stayed cached.
            self.cuda.streams[0] = 0x2000
            self.assertIs(self.mod._prepare_scratch(self.dev0, 64, 5120), ws_stream2)

    def test_ws_cache_invalidation_handles_unindexed_cuda_device(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            unindexed = _FakeDevice("cuda", index=None)
            ws1 = self.mod._prepare_scratch(unindexed, 64, 5120)
            old_ptr = ws1.partials.untyped_storage().data_ptr()

            # Growth via unindexed device still resolves dev_idx=0 and invalidates.
            ws_big = self.mod._prepare_scratch(unindexed, 4096, 5120)
            new_ptr = ws_big.partials.untyped_storage().data_ptr()
            self.assertNotEqual(old_ptr, new_ptr)

            ws2 = self.mod._prepare_scratch(self.dev0, 64, 5120)
            self.assertIsNot(ws2, ws1)
            self.assertEqual(ws2.partials.untyped_storage().data_ptr(), new_ptr)

    def test_cu_mask_env_bypasses_ws_cache(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            ws_cached = self.mod._prepare_scratch(self.dev0, 64, 5120)
            self.assertEqual(ws_cached.variant, "gfx1250_split32")

            for env_var in ("HSA_CU_MASK", "ROC_GLOBAL_CU_MASK"):
                with mock.patch.dict(os.environ, {env_var: "0xff"}, clear=True):
                    ws_masked = self.mod._prepare_scratch(self.dev0, 64, 5120)
                    self.assertIsNot(ws_masked, ws_cached)
                    self.assertEqual(ws_masked.variant, "generic")
                    self.assertEqual(ws_masked.split_k, 1)
                    self.assertIsNone(ws_masked.asm_partials)

            # Original unmasked cache entry remains intact.
            self.assertIs(self.mod._prepare_scratch(self.dev0, 64, 5120), ws_cached)

    def test_stale_generation_put_is_ignored_and_concurrent_access_is_safe(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            ws_old = self.mod._prepare_scratch(self.dev0, 64, 5120)
            key = (0, 0x1000, 64, 5120, None)
            stale_gen = self.mod._SCRATCH._generations[(0, 0x1000)]

            # Trigger buffer growth to bump generation and invalidate key.
            self.mod._prepare_scratch(self.dev0, 4096, 5120)
            self.assertIsNone(self.mod._SCRATCH.get_cached(key))

            # Attempting to insert with the stale generation must be rejected.
            self.mod._SCRATCH.put_cached(key, ws_old, stale_gen)
            self.assertIsNone(self.mod._SCRATCH.get_cached(key))

            # Concurrent callers across token sizes must not raise or corrupt cache.
            errors = []

            def worker(token_list):
                try:
                    for t in token_list:
                        ws = self.mod._prepare_scratch(self.dev0, t, 5120)
                        if ws.tokens != t:
                            errors.append(f"expected {t}, got {ws.tokens}")
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)

            threads = [
                threading.Thread(target=worker, args=([16, 64, 256, 1024, 4096] * 10,))
                for _ in range(4)
            ]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            self.assertEqual(errors, [])

    def test_prewarm_noop_and_multi_arch_dispatch(self):
        self.assertIn("prewarm_mega_mhc", self.mod.__all__)

        calls = []

        def fake_shuffle(fn_raw):
            h = fn_raw.shape[1] // 4
            return _FakeTensor(
                (h // 32, 4, 3, 4, 16, 4), dtype="int32", device=fn_raw.device
            )

        def fake_mega_mhc(res, *args, **kwargs):
            calls.append(
                (
                    res.shape[0],
                    res.shape[2],
                    args[9] is not None,  # sublayer_out -> has_post
                    kwargs.get("out_dtype"),
                    kwargs.get("scale_row_major"),
                    kwargs.get("w_preshuffle_bf16"),
                )
            )

        self.mod.mega_mhc_shuffle_fn = fake_shuffle
        self.mod.mega_mhc = fake_mega_mhc

        # Unsupported hidden / non-positive max_tokens / unsupported arch -> no-op.
        self.mod.prewarm_mega_mhc(self.dev0, max_tokens=1024, hidden=4096)
        self.mod.prewarm_mega_mhc(self.dev0, max_tokens=0, hidden=5120)
        self.mod.prewarm_mega_mhc(self.dev0, max_tokens=-16, hidden=5120)
        self.arch = "gfx90a"
        self.mod.prewarm_mega_mhc(self.dev0, max_tokens=1024, hidden=5120)
        self.assertEqual(calls, [])
        self.assertEqual(self.cuda.sync_calls, [])

        # gfx1250 H=5120 default max_tokens=16384 warms HIP (1056) + ASM (64, 512, 2048)
        # for both bf16 and mxfp8.
        self.arch = "gfx1250"
        self.mod.prewarm_mega_mhc(self.dev0, max_tokens=16384, hidden=5120)
        self.assertEqual(len(self.cuda.sync_calls), 1)
        toks_by_dt = {
            dt: sorted({c[0] for c in calls if c[3] == dt}) for dt in ("bf16", "mxfp8")
        }
        self.assertEqual(toks_by_dt["bf16"], [64, 512, 1056, 2048])
        self.assertEqual(toks_by_dt["mxfp8"], [64, 512, 1056, 2048])
        self.assertTrue(all(c[5] is True for c in calls))

        # gfx1250 with small max_tokens=128 never launches tokens > 128.
        calls.clear()
        self.mod.prewarm_mega_mhc(self.dev0, max_tokens=128, hidden=5120)
        self.assertTrue(all(c[0] <= 128 for c in calls))

        # gfx950 warms bf16 + mxfp8 at t=32.
        calls.clear()
        self.arch = "gfx950"
        self.mod.prewarm_mega_mhc(self.dev0, max_tokens=4096, hidden=5120)
        self.assertEqual({c[3] for c in calls}, {"bf16", "mxfp8"})
        self.assertEqual({c[0] for c in calls}, {32})

        # gfx942 warms bf16 only (mxfp8 is unsupported on gfx942).
        calls.clear()
        self.arch = "gfx942"
        self.mod.prewarm_mega_mhc(self.dev0, max_tokens=4096, hidden=5120)
        self.assertEqual({c[3] for c in calls}, {"bf16"})
        self.assertEqual({c[0] for c in calls}, {32})

    def test_prewarm_end_to_end_through_real_mega_mhc(self):
        """Exercise prewarm_mega_mhc through real mega_mhc validation and dispatch."""
        hip_launches = []
        asm_launches = []

        def fake_shuffle(fn_raw):
            h = fn_raw.shape[1] // 4
            return _FakeTensor(
                (h // 32, 4, 3, 4, 16, 4), dtype="int32", device=fn_raw.device
            )

        def fake_native_launcher(hidden):
            def _launch(*args):
                # args[0]=residual_out, args[25]=has_post, args[28]=mxfp8
                hip_launches.append((hidden, args[0].shape[0], args[25], args[28]))

            return _launch

        def fake_asm_launch(*args):
            # args[0]=residual_out, args[23]=tile_tokens, args[24]=mxfp8, args[26]=has_post
            asm_launches.append((args[0].shape[0], args[23], args[24], args[26]))

        self.mod.mega_mhc_shuffle_fn = fake_shuffle
        self.mod._native_launcher = fake_native_launcher
        self.mod._mega_mhc_gfx1250_asm_available = lambda *a: 1
        self.mod._mega_mhc_gfx1250_asm_launch = fake_asm_launch
        self.mod._asm_available.cache_clear()

        with mock.patch.dict(os.environ, {}, clear=True):
            # gfx1250 H=5120: 1056 hits HIP fatbin; 64/512/2048 hit ASM tiles 16/32/64.
            self.arch = "gfx1250"
            self.mod.prewarm_mega_mhc(self.dev0, max_tokens=16384, hidden=5120)
            self.assertEqual({x[1] for x in hip_launches}, {1056})
            self.assertEqual({x[3] for x in hip_launches}, {False, True})
            self.assertEqual({x[1] for x in asm_launches}, {16, 32, 64})
            self.assertEqual({x[2] for x in asm_launches}, {False, True})

            # gfx950 H=5120: HIP only for bf16 + mxfp8.
            hip_launches.clear()
            asm_launches.clear()
            self.arch = "gfx950"
            self.mod.prewarm_mega_mhc(self.dev0, max_tokens=4096, hidden=5120)
            self.assertEqual(asm_launches, [])
            self.assertEqual({x[3] for x in hip_launches}, {False, True})

            # gfx942 H=5120: HIP only for bf16 (never mxfp8).
            hip_launches.clear()
            self.arch = "gfx942"
            self.mod.prewarm_mega_mhc(self.dev0, max_tokens=4096, hidden=5120)
            self.assertEqual(asm_launches, [])
            self.assertEqual({x[3] for x in hip_launches}, {False})


if __name__ == "__main__":
    unittest.main()
