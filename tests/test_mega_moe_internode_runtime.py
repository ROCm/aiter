# SPDX-License-Identifier: MIT
"""Exercise CCO ownership and rollback without initializing ROCm."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def runtime(monkeypatch):
    path = (
        Path(__file__).resolve().parents[1]
        / "aiter/ops/flydsl/kernels/mega_moe_internode"
    )
    package = ModuleType("mmi_runtime_test")
    package.__path__ = [str(path)]
    events = []
    torch = ModuleType("torch")
    torch.cuda = SimpleNamespace(synchronize=lambda device: events.append("sync"))
    torch.distributed = Mock()
    for name, module in {
        package.__name__: package,
        "torch": torch,
        "torch.distributed": torch.distributed,
        "mori.cco": SimpleNamespace(
            GDA_CONNECTION_RAIL=1, CCODevCommRequirements=SimpleNamespace
        ),
        "mmi_runtime_test.communication": Mock(),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    for name in ("layout", "cco_buffers", "cco_runtime"):
        spec = importlib.util.spec_from_file_location(
            f"mmi_runtime_test.{name}", path / f"{name}.py"
        )
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, mod)
        spec.loader.exec_module(mod)
    mod._window_view = Mock()
    comm = Mock(rank=0, nranks=16)
    comm.barrier.side_effect = lambda: events.append("barrier")
    mem = comm.alloc_mem.return_value = Mock(size=128 << 20, ptr=16)
    win = comm.register_window.return_value
    dev = comm.create_dev_comm.return_value = Mock(
        lsa_rank=0, lsa_size=8, sdma_num_queue=0
    )
    for obj, label in ((mem, "memory"), (win, "window"), (dev, "device")):
        obj.close.side_effect = lambda label=label: events.append(label)
    stage = SimpleNamespace(
        num_qp=4,
        regions=[SimpleNamespace(name="dispatch_staging", offset=0, nbytes=64)],
    )
    layout = SimpleNamespace(
        total_bytes=mem.size, stage1=stage, stage2=stage, stage2_offset=0
    )
    args = {
        "rank": 0,
        "world_size": 16,
        "gpus_per_node": 8,
        "device": 0,
        "layout": layout,
        "buffer_plan": None,
        "gda_context_count": 8,
        "sdma": True,
    }
    return mod, comm, args, events


def test_single_window_reuses_borrowed_comm_without_sdma(runtime):
    mod, comm, args, events = runtime
    rt = mod.CcoRuntime(comm, **args)
    assert not rt.sdma
    comm.register_window.assert_called_once_with(16, 64 << 20)
    assert comm.create_dev_comm.call_args.args[0].sdma_queue_count == 1
    rt.close()
    rt.close()
    assert events == ["sync", "barrier", "sync", "device", "window", "memory"]
    comm.close.assert_not_called()


def test_partial_setup_preserves_original_error(runtime):
    mod, comm, args, events = runtime
    comm.create_dev_comm.side_effect = RuntimeError("setup")
    comm.register_window.return_value.close.side_effect = RuntimeError("cleanup")
    with pytest.raises(RuntimeError, match="setup"):
        mod.CcoRuntime(comm, **args)
    assert events == ["memory"]
    comm.close.assert_not_called()


def test_close_continues_after_failure(runtime):
    mod, comm, args, events = runtime
    rt = mod.CcoRuntime(comm, **args)
    rt.dev_comm.close.side_effect = RuntimeError("first")
    rt.window.close.side_effect = RuntimeError("second")
    with pytest.raises(RuntimeError, match="first"):
        rt.close()
    rt.close()
    assert events == ["sync", "barrier", "sync", "memory"]


@pytest.mark.parametrize("borrowed", [True, False])
@pytest.mark.parametrize("queue_missing", [True, False])
def test_separate_windows_release_only_owned_contexts(runtime, borrowed, queue_missing):
    mod, comm, args, events = runtime
    args["buffer_plan"] = Mock(windows=[])

    def context(label):
        return SimpleNamespace(__exit__=lambda *exc: events.append(label))

    mod.CcoRuntime._open_context = Mock(
        side_effect=[(context("local"), Mock()), (context("rail"), comm)]
    )
    buffers = Mock(local_dev_comm=Mock(lsa_rank=0, lsa_size=8, sdma_num_queue=1))
    buffers.close.side_effect = lambda: events.append("buffers")
    mod.CcoBufferSet = Mock(return_value=buffers)
    supplied = comm if borrowed else None
    if queue_missing:
        mod.CcoBufferSet.side_effect = RuntimeError("missing SDMA queue")
        with pytest.raises(RuntimeError, match="SDMA queue"):
            mod.CcoRuntime(supplied, **args)
    else:
        rt = mod.CcoRuntime(supplied, **args)
        assert rt.sdma
        rt.close()
    expected = [] if queue_missing else ["sync", "barrier", "buffers"]
    assert events == expected + (["local"] if borrowed else ["rail", "local"])
    comm.close.assert_not_called()
