# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Let the provider-interface tests run without a built AITER.

RFC #7240 asks for "CPU-only handshake validation for Provider API and routed
op versions" among the checks that block every AITER PR. A gate that needs a
ROCm build and a GPU runner is not that gate: it queues behind hardware and
cannot be required on a documentation PR.

``aiter.plugin`` imports nothing but the standard library, by design, so the
interface *can* be exercised without a build -- but importing it the normal way
runs ``aiter/__init__.py``, which needs torch and a compiled module. When that
import fails, this loads the plugin module on its own and registers it under
its real name.

The fallback is deliberately narrow: it triggers only when the real package is
unavailable, so a built checkout always tests the real thing. If someone gives
``aiter/plugin`` a third-party import, this stops working and the CPU gate goes
red -- which is the property worth protecting.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import types

# Every aiter.moev2 call cache hit is also decided afresh, and a difference raises
# (aiter/moev2/dispatch/call_cache.py).
os.environ.setdefault("AITER_MOEV2_CALL_CACHE", "check")

_PLUGIN = (
    pathlib.Path(__file__).resolve().parents[1] / "aiter" / "plugin" / "__init__.py"
)


def _load_plugin_standalone() -> None:
    package = types.ModuleType("aiter")
    package.__path__ = [str(_PLUGIN.parent.parent)]
    # Marked so that tests which need the real package can tell. Without this
    # they would see the stub, pass importorskip, and fail instead of skipping.
    package.__aiter_stub__ = True
    sys.modules.setdefault("aiter", package)

    spec = importlib.util.spec_from_file_location("aiter.plugin", _PLUGIN)
    module = importlib.util.module_from_spec(spec)
    sys.modules["aiter.plugin"] = module
    spec.loader.exec_module(module)
    package.plugin = module


try:  # pragma: no cover - which branch runs depends on the environment
    import aiter  # noqa: F401
except Exception:  # noqa: BLE001 - any import failure means "not built here"
    _load_plugin_standalone()


def requires_built_aiter() -> None:
    """Skip the calling module where AITER is not built.

    ``importorskip("aiter")`` is not enough on its own: this file may have put a
    stub under that name so the interface can be tested without a build.
    """

    import pytest

    package = sys.modules.get("aiter")
    if package is None or getattr(package, "__aiter_stub__", False):
        pytest.skip("needs a built AITER", allow_module_level=True)


# The tests that call the GEMM and fused-MoE entries under a simulated arch
# (the aiter.moev2 dispatch tests): a replay for the real device would build
# nothing they launch, and only cost time. Only these: every other test runs
# with the calls' warm-up on, as a user's process does
# (aiter.ops.flydsl.call_warm_up; tests/test_flydsl_strict_gate.py is its
# gate on a device).
_SIMULATED_ARCH_TESTS = ("test_moev2_", "test_moe_dispatch_")

try:
    import pytest
except ImportError:  # imported as a plain module (requires_built_aiter)
    pytest = None

if pytest is not None:

    @pytest.fixture
    def no_call_warm_up(monkeypatch):
        """No GEMM or fused-MoE call warms itself up during the test."""
        monkeypatch.setenv("AITER_FLYDSL_AOT_WARM_UP_SHAPES", "0")

    def pytest_collection_modifyitems(items):
        for item in items:
            module = getattr(item, "module", None)
            name = getattr(module, "__name__", "").rpartition(".")[2]
            if name.startswith(_SIMULATED_ARCH_TESTS):
                item.add_marker(pytest.mark.usefixtures("no_call_warm_up"))
