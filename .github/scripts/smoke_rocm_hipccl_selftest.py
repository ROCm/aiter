"""Deterministic regression checks for the ROCm hipCCL compile smoke test.

Exercises smoke_rocm_hipccl.py's outcome branches against a fake jit.core,
without needing a GPU, a HIP compiler, or AITER's sources.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

SCRIPT = Path(__file__).with_name("smoke_rocm_hipccl.py")
SPEC = importlib.util.spec_from_file_location("smoke_rocm_hipccl", SCRIPT)
assert SPEC and SPEC.loader


def load_module() -> Any:
    module = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(module)
    return module


class FakeJitCore:
    """Stands in for aiter's jit.core: get_args_of_build + build_module."""

    JIT_LIB_EXT = ".so"

    def __init__(self, behaviors: dict[str, str]):
        self.behaviors = behaviors
        self.build_calls: list[str] = []

    def get_args_of_build(self, name: str) -> dict[str, Any]:
        return {
            "srcs": [],
            "flags_extra_cc": [],
            "flags_extra_hip": [],
            "blob_gen_cmd": "",
            "extra_include": [],
            "extra_ldflags": None,
            "verbose": False,
            "is_python_module": True,
            "is_standalone": False,
            "torch_exclude": name == "module_topk_plain",
            "third_party": [],
        }

    def build_module(self, md_name: str, **_kwargs: Any) -> None:
        self.build_calls.append(md_name)
        behavior = self.behaviors[md_name]
        if behavior == "pass":
            jit_dir = os.environ["AITER_JIT_DIR"]
            Path(jit_dir, f"{md_name}{self.JIT_LIB_EXT}").write_text("x")
            return
        if behavior == "known_gap":
            self._raise_wrapped(
                md_name,
                'hipcub/libcxx.hpp:104:10: error: "libhipcxx could not be found"',
            )
        if behavior == "other_error":
            self._raise_wrapped(md_name, "segfault in ninja")
        raise ValueError(f"unknown behavior {behavior!r}")

    @staticmethod
    def _raise_wrapped(md_name: str, inner_message: str) -> None:
        # Mirrors aiter/jit/core.py's raise_build_error(): the real compiler
        # diagnostic lives on the chained __cause__, the outer message is
        # generic. A signature check that only reads str(error) would miss
        # this entirely -- see smoke_rocm_hipccl.py's _full_error_text().
        try:
            raise RuntimeError(inner_message)
        except RuntimeError as inner:
            raise RuntimeError(f"[aiter] build [{md_name}] failed !!!!!!") from inner


class RunSmokeTestCase(unittest.TestCase):
    def run_main(self, behaviors: dict[str, str]) -> tuple[str, list[str]]:
        """Runs main() with jit.core faked out. Returns (outcome, stdout_lines)."""
        module = load_module()
        fake_core = FakeJitCore(behaviors)
        real_import_module = importlib.import_module

        def fake_import_module(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "jit.core":
                return fake_core
            return real_import_module(name, *args, **kwargs)

        importlib.import_module = fake_import_module
        printed: list[str] = []
        real_print = print

        def capture_print(*args: Any, **kwargs: Any) -> None:
            printed.append(" ".join(str(a) for a in args))

        try:
            sys.modules["builtins"].print = capture_print
            try:
                module.main()
                return "ok", printed
            except Exception as error:  # noqa: BLE001
                return f"raised: {error}", printed
        finally:
            sys.modules["builtins"].print = real_print
            importlib.import_module = real_import_module

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        os.environ["AITER_JIT_DIR"] = self._tmp.name
        os.environ["GPU_ARCHS"] = "gfx950"

    def tearDown(self) -> None:
        self._tmp.cleanup()
        os.environ.pop("AITER_JIT_DIR", None)

    def test_known_gap_is_xfail_not_a_hard_failure(self) -> None:
        outcome, printed = self.run_main(
            {"module_attention": "pass", "module_topk_plain": "known_gap"}
        )
        self.assertEqual(outcome, "ok")
        joined = "\n".join(printed)
        self.assertIn("PASS module_attention", joined)
        self.assertIn("XFAIL module_topk_plain", joined)
        self.assertIn("libhipcxx could not be found", joined)

    def test_gap_fixed_prints_a_notice_but_still_passes(self) -> None:
        outcome, printed = self.run_main(
            {"module_attention": "pass", "module_topk_plain": "pass"}
        )
        self.assertEqual(outcome, "ok")
        joined = "\n".join(printed)
        self.assertIn("PASS module_topk_plain -- the known hipccl gap", joined)
        self.assertIn("appears fixed", joined)

    def test_unrelated_failure_on_topk_plain_is_a_hard_failure(self) -> None:
        outcome, _printed = self.run_main(
            {"module_attention": "pass", "module_topk_plain": "other_error"}
        )
        self.assertTrue(outcome.startswith("raised:"), outcome)
        self.assertIn("failed !!!!!!", outcome)

    def test_module_attention_failure_is_never_swallowed(self) -> None:
        # module_attention has no known_gap_signature: any failure there must
        # surface as a real CI failure, never be mistaken for the tracked gap.
        outcome, _printed = self.run_main(
            {"module_attention": "other_error", "module_topk_plain": "pass"}
        )
        self.assertTrue(outcome.startswith("raised:"), outcome)

    def test_full_error_text_walks_cause_and_context_chain(self) -> None:
        module = load_module()
        try:
            try:
                raise RuntimeError("root cause")
            except RuntimeError as inner:
                raise RuntimeError("wrapper") from inner
        except RuntimeError as outer:
            text = module._full_error_text(outer)
        self.assertIn("root cause", text)
        self.assertIn("wrapper", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
