# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only unit tests for the host-side FP8 conversion architecture guards."""

import ast
import functools
import importlib.util
import inspect
import pathlib
import re
import subprocess
import sys
import types
import unittest
from unittest import mock

_REPO = pathlib.Path(__file__).resolve().parents[1]
_NON_FP8 = ("gfx1100", "gfx1151", "gfx908", "gfx90a")
_FP8 = ("gfx942", "gfx950", "gfx1200", "gfx1201", "gfx1250", "gfx1250-strict")

# (guard_fp8_args decorators, inline require_hw_fp8_cvt calls) per aiter/ops module.
_GUARDS = {
    "activation": (3, 0),
    "cache": (12, 0),
    "custom_all_reduce": (4, 0),
    "fused_qk_norm_rope_cache_quant": (1, 3),
    "fused_qk_rmsnorm_group_quant": (0, 2),
    "fused_qknorm_idxrqknorm": (0, 1),
    "gated_rmsnorm_fp8_group_quant": (1, 0),
    "gated_rmsnorm_fp8_per_token_quant": (1, 0),
    "inverse_rope_group_quant": (0, 1),
    "quant": (9, 1),
    "rmsnorm": (2, 1),
}

_HAS_TORCH = importlib.util.find_spec("torch") is not None

# Real torch, stubbed arch: the first FP8 call is compiled, the next one eager.
_COMPILE_CHECK = """
import importlib.util, sys, types, warnings, torch

# Dynamo warns when it traces through a functools cache.
warnings.filterwarnings("error", message=".*lru_cache")

def stub(name, **attrs):
    sys.modules[name] = types.ModuleType(name)
    vars(sys.modules[name]).update(attrs)

for pkg in ("aiter", "aiter.utility", "aiter.jit", "aiter.jit.utils"):
    stub(pkg, __path__=[])
stub("aiter.utility.aiter_types", aiter_dtypes={}, aiter_tensor_t=object)
rt = lambda: arch
stub("aiter.jit.utils.chip_info", get_gfx_runtime=rt, get_gfx_runtime_device=rt)
arch = "gfx950"
spec = importlib.util.spec_from_file_location("aiter.utility.dtypes", sys.argv[1])
dtypes = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = dtypes
spec.loader.exec_module(dtypes)

@dtypes.guard_fp8_args("op", tensor_args=("out",))
def op(out, x):
    return x + 1

graphs = []
def backend(gm, _inputs):
    graphs.append(gm)
    return gm.forward

out = torch.zeros(4, dtype=torch.uint8).view(torch.float8_e4m3fn)
dtypes._hw_fp8_cvt.cache_clear()
compiled = torch.compile(op, backend=backend)
for fn in (compiled, op, compiled):
    fn(out, torch.zeros(4))
assert len(graphs) == 1, f"compiled {len(graphs)} times"

# The inline form with a CPU tensor traces without a graph break, too.
def inline(out, x):
    dtypes.require_hw_fp8_cvt("inline", out)
    return x + 1

torch.compile(inline, backend=backend, fullgraph=True)(out, torch.zeros(4))

arch = "gfx1151"
dtypes._hw_fp8_cvt.cache_clear()
torch._dynamo.reset()
try:
    torch.compile(op, backend=backend)(out, torch.zeros(4))
except RuntimeError as e:
    assert "gfx1151" in str(e), e
else:
    raise AssertionError("compiled FP8 call was not refused")
"""


class _DType:
    def __init__(self, name: str):
        self.name = name


class _FakeTensor:
    def __init__(self, dtype: _DType, n: int = 16, dev: int | None = None):
        self.dtype, self._n, self.is_cuda = dtype, n, dev is not None
        self.device = types.SimpleNamespace(
            type="cuda" if self.is_cuda else "cpu", index=dev
        )

    def numel(self) -> int:
        return self._n


def _extract_body(src: str, anchor: str) -> str:
    start, depth = src.index("{", src.index(anchor)), 0
    for pos in range(start, len(src)):
        depth += (src[pos] == "{") - (src[pos] == "}")
        if depth == 0:
            return src[start : pos + 1]
    raise AssertionError(f"unterminated body for {anchor}")


def _restore(saved: dict[str, types.ModuleType]) -> None:
    for k in [k for k in sys.modules if k.split(".", 1)[0] in {"aiter", "torch"}]:
        del sys.modules[k]
    sys.modules.update(saved)


def _load_env(repo: pathlib.Path, *, cpu_only: bool = False):
    saved = {
        k: v for k, v in sys.modules.items() if k.split(".", 1)[0] in {"aiter", "torch"}
    }
    try:
        for k in list(saved):
            del sys.modules[k]
        t = types.ModuleType("torch")
        t.Tensor, t.dtype = _FakeTensor, _DType
        for n in (
            "float16",
            "bfloat16",
            "float32",
            "int8",
            "int16",
            "int32",
            "int64",
            "uint8",
            "uint32",
            "uint64",
            "float8_e4m3fn",
            "float8_e4m3fnuz",
            "float8_e8m0fnu",
            "float4_e2m1fn_x2",
        ):
            setattr(t, n, _DType(n))
        t.version = types.SimpleNamespace(hip=None if cpu_only else "7.2.4")
        t.cuda = types.SimpleNamespace(is_available=lambda: not cpu_only)
        t.compiler = types.SimpleNamespace(
            assume_constant_result=lambda f: f, is_compiling=lambda: False
        )
        sys.modules["torch"] = t

        st: dict[str, object] = {"gfx": "gfx1151", "devs": {}, "rt": 0, "dc": []}
        launched: list[str] = []

        def fake_rt() -> str:
            st["rt"] = int(st["rt"]) + 1
            return str(st["gfx"])

        def fake_dev(dev=None) -> str:
            st["dc"].append(dev)
            return str(st["devs"].get(dev, st["gfx"]))

        def fake_co(_mod: str, fc_name: str | None = None, **_kw):
            def dec(fn):
                op = fc_name or fn.__name__

                @functools.wraps(fn)
                def run(*_a, **_k):
                    launched.append(op)

                return run

            return dec

        ad = (
            "fp8",
            "fp8_e8m0",
            "fp4x2",
            "fp16",
            "bf16",
            "fp32",
            "u32",
            "i32",
            "i16",
            "i8",
            "u8",
            "i64",
            "u64",
            "i4x2",
        )
        for name, attrs in (
            ("aiter", {"__path__": [str(repo / "aiter")]}),
            ("aiter.jit", {}),
            ("aiter.jit.core", {"compile_ops": fake_co}),
            ("aiter.jit.utils", {}),
            (
                "aiter.jit.utils.chip_info",
                {"get_gfx_runtime": fake_rt, "get_gfx_runtime_device": fake_dev},
            ),
            ("aiter.ops", {"__path__": [str(repo / "aiter/ops")]}),
            ("aiter.utility", {"__path__": [str(repo / "aiter/utility")]}),
            (
                "aiter.utility.aiter_types",
                {
                    "aiter_dtypes": {n: i for i, n in enumerate(ad)},
                    "aiter_tensor_t": object,
                },
            ),
        ):
            m = types.ModuleType(name)
            vars(m).update(attrs)
            sys.modules[name] = m

        def load(name: str, rel: str):
            spec = importlib.util.spec_from_file_location(name, repo / rel)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            return mod

        dm = load("aiter.utility.dtypes", "aiter/utility/dtypes.py")
        sys.modules["aiter.utility"].dtypes = dm
        if cpu_only:
            return dm, None, None, t, st, launched, saved
        qm = load(
            "aiter.ops.fused_qknorm_idxrqknorm", "aiter/ops/fused_qknorm_idxrqknorm.py"
        )
        cm = load("aiter.ops.custom_all_reduce", "aiter/ops/custom_all_reduce.py")
        return dm, qm, cm, t, st, launched, saved
    except BaseException:
        _restore(saved)
        raise


class Fp8CvtHostGuardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dtypes, cls.qknorm, cls.car, cls.torch, cls.st, cls.launched, cls._saved = (
            _load_env(_REPO)
        )

    @classmethod
    def tearDownClass(cls):
        _restore(cls._saved)

    def _set_arch(self, arch: str, devs: dict[int, str] | None = None) -> None:
        self.st.update(gfx=arch, devs=dict(devs or {}), rt=0)
        self.st["dc"].clear()
        self.dtypes._hw_fp8_cvt.cache_clear()
        self.dtypes.fp8 = (
            self.torch.float8_e4m3fnuz
            if arch == "gfx942"
            else (
                self.torch.uint8
                if arch in ("gfx908", "gfx90a")
                else self.torch.float8_e4m3fn
            )
        )

    def test_header_arch_sync_and_helpers(self):
        for rel, anchor in (
            ("csrc/include/opus/opus.hpp", "fp32_to_fp8("),
            ("csrc/include/opus/opus.hpp", "fp8_to_fp32("),
            ("csrc/include/aiter_opus_plus.h", "fp32_to_fp8_scaled_x2("),
            ("csrc/include/aiter_opus_plus.h", "fp32_to_fp8_div_x2_noclamp("),
            ("csrc/include/aiter_opus_plus.h", "fp32_to_bf8_scaled_x2("),
        ):
            body = _extract_body((_REPO / rel).read_text(), anchor)
            arches = {
                m.replace("_strict", "-strict")
                for m in re.findall(r"defined\(__([a-z0-9_]+)__\)", body)
                if m.startswith("gfx")
            }
            self.assertEqual(arches, set(self.dtypes._FP8_CVT_ARCHS), f"{rel}:{anchor}")

        t = self.torch
        for dt in (t.float8_e4m3fn, t.float8_e4m3fnuz):
            self.assertTrue(self.dtypes.is_fp8_e4m3_dtype(dt))
        for dt in (t.uint8, t.int8, t.bfloat16, t.float8_e8m0fnu, t.float4_e2m1fn_x2):
            self.assertFalse(self.dtypes.is_fp8_e4m3_dtype(dt))

        for arch in _NON_FP8:
            self._set_arch(arch)
            self.assertFalse(self.dtypes.has_hw_fp8_cvt())
            with self.assertRaisesRegex(RuntimeError, f"probe_op.*{arch}"):
                self.dtypes.require_hw_fp8_cvt("probe_op")
        for arch in _FP8:
            self._set_arch(arch)
            self.assertTrue(self.dtypes.has_hw_fp8_cvt())
            self.dtypes.require_hw_fp8_cvt("probe_op")

    def test_cached_detection_and_cpu_import(self):
        t, ran = self.torch, 0
        self._set_arch("gfx950")

        @self.dtypes.guard_fp8_args("hot_op", tensor_args=("out",))
        def hot_op(out, x):
            nonlocal ran
            ran += 1

        fp8, i8 = _FakeTensor(t.float8_e4m3fn), _FakeTensor(t.int8)
        for _ in range(10):
            hot_op(fp8, i8)
            self.dtypes.require_hw_fp8_cvt("hot_op")
        self.assertEqual((ran, self.st["rt"]), (10, 1))

        self.dtypes._hw_fp8_cvt.cache_clear()
        hot_op(fp8, i8)
        self.assertEqual(self.st["rt"], 2)

        cdm, _, _, ct, cst, _, csaved = _load_env(_REPO, cpu_only=True)
        try:
            size = cdm._hw_fp8_cvt.cache_info().currsize
            self.assertEqual((cst["rt"], cst["dc"], size), (0, [], 0))
            # ROCm torch without a visible GPU, e.g. fake CUDA tensors.
            ct.version.hip = "7.2.4"
            self.assertFalse(cdm.has_hw_fp8_cvt(0))
            self.assertEqual((cst["rt"], cst["dc"]), (1, []))
        finally:
            _restore(csaved)

    @unittest.skipUnless(_HAS_TORCH, "needs torch")
    def test_eager_call_does_not_recompile_compiled_caller(self):
        path = _REPO / "aiter/utility/dtypes.py"
        cmd = [sys.executable, "-c", _COMPILE_CHECK, str(path)]
        r = subprocess.run(cmd, check=False, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_mixed_gpu_per_device_lookup(self):
        t, seen = self.torch, []

        @self.dtypes.guard_fp8_args("dev_op", tensor_args=("out",))
        def dev_op(out, x):
            seen.append(out.device.index)

        fp8_d0, fp8_d1 = _FakeTensor(t.float8_e4m3fn, dev=0), _FakeTensor(
            t.float8_e4m3fn, dev=1
        )
        bf_d1 = _FakeTensor(t.bfloat16, dev=1)

        self._set_arch("gfx1151", {0: "gfx1151", 1: "gfx1201"})
        for _ in range(4):
            dev_op(fp8_d1, bf_d1)
        self.assertEqual((seen, self.st["dc"]), ([1, 1, 1, 1], [1]))
        with self.assertRaisesRegex(RuntimeError, "gfx1151"):
            dev_op(fp8_d0, bf_d1)
        self.assertEqual(self.st["dc"], [1, 0])

        seen.clear()
        self._set_arch("gfx950", {0: "gfx950", 1: "gfx1151"})
        dev_op(fp8_d0, bf_d1)
        self.assertEqual(seen, [0])
        with self.assertRaisesRegex(RuntimeError, "gfx1151"):
            dev_op(fp8_d1, bf_d1)

    def test_guard_modes_and_op_name_preservation(self):
        t, launches, reg = self.torch, [], {}

        def fake_co(_m: str, fc_name: str | None = None):
            def dec(fn):
                reg[fn.__name__] = fc_name or fn.__name__

                @functools.wraps(fn)
                def run(*_a, **_kw):
                    launches.append(reg[fn.__name__])

                return run

            return dec

        @self.dtypes.guard_fp8_args("t_op", tensor_args=("out",))
        @fake_co("m")
        def t_op(out, x, opt=None): ...

        @self.dtypes.guard_fp8_args("s_op", dtype_str_args=("kv_dtype",))
        @fake_co("m")
        def s_op(x, kv_dtype="auto"): ...

        @self.dtypes.guard_fp8_args("a_op", always=True)
        @fake_co("m")
        def a_op(x): ...

        self.assertEqual(reg, {"t_op": "t_op", "s_op": "s_op", "a_op": "a_op"})
        self.assertEqual(list(inspect.signature(t_op).parameters), ["out", "x", "opt"])

        fp8, fnuz = _FakeTensor(t.float8_e4m3fn), _FakeTensor(t.float8_e4m3fnuz)
        i8, u8 = _FakeTensor(t.int8), _FakeTensor(t.uint8)
        self._set_arch("gfx1151")
        for fn in (
            lambda: t_op(i8, i8),
            lambda: t_op(u8, i8),
            lambda: t_op(None, i8),
            lambda: s_op(i8, "auto"),
        ):
            launches.clear()
            fn()
            self.assertEqual(len(launches), 1)
        self.assertEqual(self.st["rt"], 0)
        for fn in (
            lambda: t_op(fp8, i8),
            lambda: t_op(out=fnuz, x=i8),
            lambda: s_op(i8, "fp8"),
            lambda: a_op(i8),
        ):
            launches.clear()
            with self.assertRaises(RuntimeError):
                fn()
            self.assertEqual(launches, [])
        self._set_arch("gfx950")
        for fn in (lambda: t_op(fp8, i8), lambda: s_op(i8, "fp8"), lambda: a_op(i8)):
            launches.clear()
            fn()
            self.assertEqual(len(launches), 1)

    def test_fused_qknorm_skip_index_branch_and_q_out_contract(self):
        t, op = self.torch, self.qknorm
        bf, fp8, u8 = (
            _FakeTensor(t.bfloat16),
            _FakeTensor(t.float8_e4m3fn),
            _FakeTensor(t.uint8),
        )
        base = [bf, bf, bf, bf, bf, 1, 1, 64, 1e-6]

        self._set_arch("gfx950")
        with mock.patch.object(op, "_take_deferred_front", return_value=None):
            with mock.patch.object(op, "get_gfx_runtime", return_value="gfx1100"):
                self.launched.clear()
                with self.assertRaisesRegex(RuntimeError, "fp8 q_out"):
                    op.fused_qknorm_idxrqknorm(*base, q_out=fp8)
                self.assertEqual(self.launched, [])

            self._set_arch("gfx1151")
            for kw in (
                {"q_out": bf},
                {
                    "num_index_heads": 1,
                    "slot_mapping": bf,
                    "kv_cache_k": bf,
                    "kv_cache_v": bf,
                    "index_q_out": fp8,
                    "index_cache": fp8,
                    "index_cache_dtype": "fp8",
                    "skip_index_branch": True,
                },
                {"index_q_out": u8, "skip_index_branch": True},
                {"index_cache": fp8},  # no KV insert: the kernel does not read it
            ):
                self.launched.clear()
                op.fused_qknorm_idxrqknorm(*base, **kw)
                self.assertEqual(self.launched, ["fused_qknorm_idxrqknorm"])

            for kw in (
                {"index_q_out": fp8},
                {"index_q_out": u8},
                {
                    "num_index_heads": 1,
                    "slot_mapping": bf,
                    "kv_cache_k": bf,
                    "kv_cache_v": bf,
                    "index_cache": fp8,
                    "index_cache_dtype": "fp8",
                },
                {
                    "slot_mapping": bf,
                    "kv_cache_k": u8,
                    "kv_cache_v": u8,
                    "kv_cache_dtype": "fp8_e4m3_unit",
                    "skip_index_branch": True,
                },
            ):
                self.launched.clear()
                with self.assertRaises(RuntimeError):
                    op.fused_qknorm_idxrqknorm(*base, **kw)
                self.assertEqual(self.launched, [])

    def test_custom_all_reduce_and_decorator_placement(self):
        t, car = self.torch, self.car
        bf16, fp32, fp16, fp8 = (
            _FakeTensor(d, 4096)
            for d in (t.bfloat16, t.float32, t.float16, t.float8_e4m3fn)
        )
        self._set_arch("gfx1151")
        for x in (bf16, fp32, fp16):
            self.launched.clear()
            car.all_reduce(0, x, x, True, True, 0, 0)
            car.all_reduce_add(0, x, x, x, True, True, 0, 0)
            self.assertEqual(self.launched, ["all_reduce", "all_reduce_add"])
        self.launched.clear()
        with self.assertRaises(RuntimeError):
            car.fused_allreduce_rmsnorm_quant(
                0, bf16, bf16, bf16, fp8, fp32, bf16, 1e-6, 0, 0, True
            )
        self.assertEqual(self.launched, [])

        guards = {}
        for path in sorted((_REPO / "aiter/ops").rglob("*.py")):
            src = path.read_text()
            if "guard_fp8_args" not in src and "require_hw_fp8_cvt" not in src:
                continue
            tree = ast.parse(src, str(path))
            calls = [
                ast.unparse(n.func).rpartition(".")[2]
                for n in ast.walk(tree)
                if isinstance(n, ast.Call)
            ]
            guards[path.stem] = (
                calls.count("guard_fp8_args"),
                calls.count("require_hw_fp8_cvt"),
            )
            for node in tree.body:
                if not isinstance(node, ast.FunctionDef):
                    continue
                decs = [
                    ast.unparse(d.func) if isinstance(d, ast.Call) else ""
                    for d in node.decorator_list
                ]
                g = [i for i, d in enumerate(decs) if d.endswith("guard_fp8_args")]
                if not g:
                    continue
                c = [i for i, d in enumerate(decs) if d.endswith("compile_ops")]
                self.assertEqual((len(g), len(c)), (1, 1), f"{path.name}:{node.name}")
                self.assertLess(g[0], c[0], f"{path.name}:{node.name}")
                params = {
                    a.arg
                    for a in node.args.posonlyargs
                    + node.args.args
                    + node.args.kwonlyargs
                }
                for kw in node.decorator_list[g[0]].keywords:
                    if kw.arg in ("tensor_args", "dtype_str_args"):
                        for item in ast.literal_eval(kw.value):
                            self.assertIn(item, params, f"{path.name}:{node.name}")
        self.assertEqual(guards, _GUARDS)


if __name__ == "__main__":
    unittest.main()
