# SPDX-License-Identifier: MIT
"""Host dispatch regressions; no torch, FlyDSL or GPU initialization."""

from __future__ import annotations

import ast
import os
import threading
import unittest
from functools import cache
from pathlib import Path
from types import FunctionType
from types import SimpleNamespace as NS
from typing import NamedTuple
from unittest.mock import MagicMock, Mock, patch

OPS = Path(__file__).resolve().parents[1] / "aiter/ops"


def host(path, names, **env):
    # Load only the host definitions, not package initialization or JIT code.
    tree = ast.parse((OPS / path).read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
    FunctionType(compile(tree, path, "exec"), env)()
    return NS(**env)


class Tensor:
    is_cuda = True
    _version = 0

    def __init__(self, shape, dtype="fp8", device=None):
        self.shape, self.ndim, self.dtype = shape, len(shape), dtype
        self.device = device or NS(type="cuda", index=0)
        self.ptr = id(self)

    def data_ptr(self):
        return self.ptr

    def is_contiguous(self):
        return True

    def is_inference(self):
        return False

    def stride(self, axis=None):
        strides = (self.shape[-1], 1)
        return strides if axis is None else strides[axis]


class CacheGuards(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, AITER_DSPARK_RTK_FUSED="1")
        env.start()
        self.addCleanup(env.stop)
        self.torch = MagicMock(Tensor=Tensor, bfloat16="bf16", float32="f32")
        self.cuda = self.torch.cuda
        self.cuda.current_device.return_value = 0
        self.cuda.current_stream.return_value.cuda_stream = 7
        self.cuda.is_current_stream_capturing.return_value = False
        self.cuda.get_device_properties.return_value = NS(multi_processor_count=256)

    def test_scale_replacement_version_and_prewarm(self):
        import ctypes

        w = Tensor((5120, 8192))
        scale = Tensor((160, 256), "e8m0")
        lib = Mock()
        lib.iod_prefill_launch.return_value = 0
        pack = Mock()
        pf = host(
            "gemm_iod_prefill.py",
            {"_version", "_PackedEntry", "try_run_prefill_iod", "select_cluster_y"},
            NamedTuple=NamedTuple,
            torch=self.torch,
            dtypes=NS(bf16="bf16", fp8="fp8", fp8_e8m0="e8m0"),
            ctypes=ctypes,
            _SUPPORTED_NK_MIN_M={w.shape: 14336},
            _MAX_SUPPORTED_M=32768,
            _SA_SCRATCH_BYTES=1 << 24,
            _LOCK=threading.Lock(),
            _LIB=lib,
            _SEALED=False,
            _DRAFT_CHECKER=None,
            enabled=lambda: True,
            _PACKED={},
            _ensure_device_ready=lambda d: True,
            _pack_weight_locked=pack,
            _bind_stream_scratch=lambda *a: (object(), ""),
            _note_fallback=Mock(),
            _SCRATCH={(0, 7): Tensor((1,))},
            _FUNCS={(0, 4): 1},
            _HITS={},
        )
        pack.side_effect = lambda w, s, b: pf._PackedEntry(
            w, pf._version(w), s, pf._version(s), b, 1, s.ptr, 0, 0
        )

        def run(s, m=16384, block="32x32"):
            return pf.try_run_prefill_iod(
                Tensor((m, 8192)),
                w,
                Tensor((m, 256), "e8m0"),
                s,
                Tensor((m, 5120), "bf16"),
                block,
            )

        self.assertFalse(run(scale, 256))
        self.assertTrue(run(scale))
        other = Tensor(scale.shape, "e8m0")
        self.assertTrue(run(other))
        self.assertEqual(lib.iod_prefill_launch.call_args.args[6].value, other.ptr)
        self.assertEqual(pack.call_count, 2)
        other._version += 1
        self.cuda.is_current_stream_capturing.return_value = True
        self.assertFalse(run(other))
        self.cuda.is_current_stream_capturing.return_value = False
        self.assertFalse(run(other, 256))
        self.assertTrue(run(other))
        self.assertEqual(pack.call_count, 3)
        pf.try_run_prefill_iod.__globals__["_SEALED"] = True
        self.assertFalse(run(scale))
        self.assertFalse(run(Tensor((5120, 256), "e8m0"), block="1x32"))
        self.assertFalse(
            run(Tensor(scale.shape, "e8m0", device=NS(type="cuda", index=1)))
        )
        w._version += 1
        self.assertFalse(run(other))
        self.assertEqual(pack.call_count, 3)
        self.assertEqual(lib.iod_prefill_launch.call_count, 3)

    def test_inference_identity_and_metadata(self):
        pf = host(
            "gemm_iod_prefill.py", {"_version", "_PackedEntry"}, NamedTuple=NamedTuple
        )
        w, s = Tensor((5120, 8192)), Tensor((160, 256))
        s.is_inference = lambda: True
        entry = pf._PackedEntry(w, 0, s, None, "32x32", 0, 0, 0, 0)
        self.assertTrue(entry.matches(w, s, "32x32"))
        self.assertFalse(entry.matches(w, s, "1x32"))
        for attr, value in (
            ("shape", (256, 160)),
            ("dtype", "u8"),
            ("stride", lambda: (1, 160)),
        ):
            view = Tensor(s.shape)
            view.ptr, view.is_inference = s.ptr, s.is_inference
            setattr(view, attr, value)
            self.assertFalse(entry.matches(w, view, "32x32"))

    def test_dspark_prewarm_owns_only_current_stream(self):
        stream = Mock(return_value=7)
        launch, build = Mock(), Mock(return_value=NS(_cf=object()))
        self.torch.empty.side_effect = lambda size, **kw: (
            object() if isinstance(size, int) else Tensor(size)
        )
        rtk = host(
            "flydsl/kernels/dspark_rtk_gfx1250.py",
            {
                "_get_ws",
                "_exe_capture_ready",
                "preload_dspark_rtk_gfx1250",
                "try_dspark_rtk_gfx1250",
            },
            os=os,
            torch=self.torch,
            HIDDEN=5120,
            TOPK=3,
            EXPERTS=128,
            MAX_FUSED_ROWS=640,
            _WS_CACHE={},
            _PRELOADED_DEVS=set(),
            _STATS={"hits": 0, "fallbacks": 0},
            current_raw_stream=stream,
            get_gfx_runtime=lambda: "gfx1250",
            _stock_tdm_split_k=lambda *a: 8,
            build_dspark_rtk_gfx1250=build,
            _run_compiled=launch,
            ptr_arg=lambda x, dtype: x,
            fx=MagicMock(Stream=int),
        )
        x = Tensor((640, 5120), "bf16")

        def run():
            return rtk.try_dspark_rtk_gfx1250(
                x=x,
                gate_weight=Tensor((128, 5120), "bf16"),
                correction_bias=Tensor((128,), "f32"),
                routed_scaling_factor=2.5,
                topk=3,
                renormalize=True,
                scoring_func="sqrtsoftplus",
                num_fused_shared_experts=0,
            )

        preload = rtk.preload_dspark_rtk_gfx1250
        preload(x.device)
        first = rtk._WS_CACHE[0, 7]
        stream.return_value = 8
        self.cuda.is_current_stream_capturing.return_value = True
        preload(x.device)
        self.assertIsNone(run())
        self.torch.empty.assert_called_once()
        self.cuda.is_current_stream_capturing.return_value = False
        preload(x.device)
        self.assertEqual(build.call_count, 4)
        second = rtk._WS_CACHE[0, 8]
        self.assertIsNot(first, second)
        self.assertIsNotNone(run())
        self.assertIs(launch.call_args.args[7], second)
        self.cuda.is_current_stream_capturing.return_value = True
        stream.return_value = 7
        self.assertIsNotNone(run())
        self.assertIs(launch.call_args.args[7], first)
        self.assertEqual(launch.call_args.args[-1], 7)
        self.assertIsNone(rtk._get_ws(1, 7, True))
        self.assertIsNot(first, rtk._get_ws(1, 7, False))

    def test_shared_arch_and_partition(self):
        arch = Mock(return_value="gfx950")
        w4 = host(
            "dsv41_post_w4.py", {"_is_gfx1250"}, torch=self.torch, get_gfx_runtime=arch
        )
        dep = host(
            "flydsl/dep4.py", {"_partition"}, cache=cache, torch=self.torch, Path=Path
        )
        modules = {
            "aiter.jit.utils.chip_info": NS(get_gfx_runtime=arch),
            "aiter.utility.package_power": NS(_hip_pci_bus_id=lambda i: "00:00.0"),
        }
        with (
            patch.dict("sys.modules", modules),
            patch.object(Path, "read_text", side_effect=["SPX", "NPS1"]),
        ):
            self.assertFalse(w4._is_gfx1250(NS(type="cuda")))
            self.assertFalse(dep._partition(0))
            self.cuda.get_device_properties.assert_not_called()
            arch.return_value = "gfx1250"
            self.assertTrue(w4._is_gfx1250(NS(type="cuda")))
            self.assertTrue(dep._partition(1))
            self.cuda.get_device_properties.return_value = NS(multi_processor_count=128)
            self.assertFalse(dep._partition(2))

    def test_c16_probe_specializes_on_device(self):
        tree = ast.parse((OPS / "flydsl/c16_pack.py").read_text())
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and getattr(node.func, "id", None) == "_run_compiled"
        ]
        self.assertEqual(len(calls), 1)
        key = next(
            kw.value for kw in calls[0].keywords if kw.arg == "specialization_key"
        )
        self.assertEqual(ast.unparse(key), "dev.index")


if __name__ == "__main__":
    unittest.main()
