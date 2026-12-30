# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""One rank without its RCCL communicator must not leave the others waiting.

ncclCommInitRank returns on a rank only after every rank of the group has called
it, and it has no timeout. A rank whose call failed used to log a warning and go
on, so the job hung: the other ranks were still inside the call.

These tests run the real CudaCommunicator constructor, one thread for each rank,
on stand-ins for torch, RCCL and the shared store. They need no GPU, no torch
and no built AITER.
"""

import importlib
import logging
import pathlib
import sys
import threading
import types
import unittest
from datetime import timedelta
from unittest import mock

_DIST = pathlib.Path(__file__).resolve().parents[1] / "aiter" / "dist"
_COMMUNICATORS = "aiter.dist.device_communicators"

_OK, _RAISES, _NO_LIBRARY = "ok", "raises", "no library"
_ERROR = "NCCL error: unhandled system error"


class _Store:
    """The calls of torch's Store that the constructor uses. The wait is cut to
    patience_s, so a test does not take the caller's whole timeout."""

    def __init__(self, patience_s=0.2):
        self.keys = {}
        self.timeouts = []
        self._patience_s = patience_s
        self._changed = threading.Condition()

    def set(self, key, value):
        with self._changed:
            self.keys[key] = value.encode()
            self._changed.notify_all()

    def check(self, keys):
        with self._changed:
            return self.keys.keys() >= set(keys)

    def get(self, key):
        with self._changed:
            return self.keys[key]

    def compare_set(self, key, expected, desired):
        with self._changed:
            if self.keys.get(key, b"") == expected.encode():
                self.keys[key] = desired.encode()
            return self.keys[key]

    def wait(self, keys, timeout):
        with self._changed:
            self.timeouts.append(timeout)
            if not self._changed.wait_for(
                lambda: self.keys.keys() >= set(keys), self._patience_s
            ):
                raise RuntimeError("wait timeout")


class _Group:
    def __init__(self, rank, ranks):
        self.rank = rank
        self.ranks = ranks


class _World:
    """What RCCL does on each global rank, and what came of it. The groups have
    one name, as aiter gives all TP groups of a job the same."""

    def __init__(self, outcomes, groups=None, store=None, name="dp:0"):
        self.outcomes = outcomes
        self.name = name
        self.groups = groups or [list(range(len(outcomes)))]
        self.store = store or _Store()
        # ncclCommInitRank of each group
        self.init_rank = [threading.Barrier(len(ranks)) for ranks in self.groups]
        self.results = {}
        self.thread = threading.local()

    def pynccl(self, group, device):
        outcome = self.outcomes[group.ranks[group.rank]]
        if outcome == _RAISES:
            raise RuntimeError(_ERROR)
        if outcome == _OK:
            self.init_rank[self.groups.index(group.ranks)].wait()
        return types.SimpleNamespace(disabled=outcome == _NO_LIBRARY)

    def _group_of(self, rank):
        return next(ranks for ranks in self.groups if rank in ranks)

    def _init_rank_ends(self, rank):
        ranks = self._group_of(rank)
        released = self.init_rank[self.groups.index(ranks)].broken
        return released or {self.outcomes[r] for r in ranks} == {_OK}

    def _run_rank(self, communicator_cls, rank):
        self.thread.rank = rank
        ranks = self._group_of(rank)
        group = _Group(ranks.index(rank), ranks)
        try:
            self.results[rank] = communicator_cls(group, unique_name=self.name)
        except RuntimeError as e:
            self.results[rank] = e
            if self.outcomes[rank] == _RAISES:
                # The rank exits. It had reached RCCL, which now returns an error on
                # the ranks that wait for it.
                self.init_rank[self.groups.index(ranks)].abort()

    def run(self, communicator_cls):
        """Construct on every rank; return the ranks still in ncclCommInitRank
        after the others ended."""
        threads = [
            threading.Thread(
                target=self._run_rank, args=(communicator_cls, rank), daemon=True
            )
            for rank in range(len(self.outcomes))
        ]
        for thread in threads:
            thread.start()
        for outcome, thread in zip(self.outcomes, threads):
            if outcome != _OK:
                thread.join(30)
        for rank, thread in enumerate(threads):
            if self._init_rank_ends(rank):
                thread.join(30)
        waiting = [rank for rank, t in enumerate(threads) if t.is_alive()]
        for barrier in self.init_rank:
            barrier.abort()
        for thread in threads:
            thread.join(30)
        return waiting


def _module(name, **attributes):
    module = types.ModuleType(name)
    vars(module).update(attributes)
    return module


def _stand_ins(world):
    """The modules communicator_cuda.py imports, except its own neighbours that
    need only torch: those are the real ones."""

    distributed = _module(
        "torch.distributed",
        ProcessGroup=_Group,
        get_rank=lambda group=None: group.rank if group else world.thread.rank,
        get_world_size=lambda group=None: len(group.ranks if group else world.outcomes),
        get_process_group_ranks=lambda group: group.ranks,
        get_group_rank=lambda group, global_rank: group.ranks.index(global_rank),
        distributed_c10d=types.SimpleNamespace(_get_default_store=lambda: world.store),
    )
    nn = types.SimpleNamespace(Module=object)
    torch = _module("torch", distributed=distributed, nn=nn)
    for name in ("Tensor", "Size", "dtype"):
        setattr(torch, name, type(name, (), {}))
    torch.device = type("device", (), {"__init__": lambda self, name: None})

    package = _module("aiter", get_hip_quant=None, logger=logging.getLogger("aiter"))
    package.__path__ = []
    dist = _module("aiter.dist", ar_rms_quant=types.SimpleNamespace(GroupQuant=object))
    dist.__path__ = [str(_DIST)]
    communicators = _module(_COMMUNICATORS)
    communicators.__path__ = [str(_DIST / "device_communicators")]

    class Reduce:
        def __init__(self, group, device):
            pass

    modules = [
        torch,
        distributed,
        package,
        dist,
        communicators,
        _module(
            "aiter.dist.parallel_state",
            is_global_first_rank=lambda: False,
            _ENABLE_CUSTOM_ALL_REDUCE=True,
        ),
        _module("aiter.jit.utils.chip_info", get_gfx=lambda: "gfx950"),
        _module("aiter.ops.enum", QuantType=None),
        _module("aiter.utility.dtypes", fp8=None, fp8_e8m0=None),
        _module(
            f"{_COMMUNICATORS}.communicator_pynccl", PyNcclCommunicator=world.pynccl
        ),
        _module(f"{_COMMUNICATORS}.custom_all_reduce", CustomAllreduce=Reduce),
        _module(f"{_COMMUNICATORS}.quick_all_reduce", QuickAllReduce=Reduce),
    ]
    for parent in ("aiter.jit", "aiter.jit.utils", "aiter.ops", "aiter.utility"):
        module = _module(parent)
        module.__path__ = []
        modules.append(module)
    return {module.__name__: module for module in modules}


def _construct(world):
    with mock.patch.dict(sys.modules):
        for name in list(sys.modules):
            if name.split(".")[0] in ("aiter", "torch"):
                del sys.modules[name]
        sys.modules.update(_stand_ins(world))
        cuda = importlib.import_module(f"{_COMMUNICATORS}.communicator_cuda")
        with mock.patch.object(cuda.logger, "warning"):
            return world.run(cuda.CudaCommunicator)


class PyNcclInitFailureTest(unittest.TestCase):
    def assert_every_rank_raises(self, world, reason=_ERROR, waiting=()):
        """`waiting` are the ranks that RCCL does not let go of: the launcher has
        to stop them, once the failed rank has raised."""
        waits_before = len(world.store.timeouts)
        self.assertEqual(
            _construct(world), list(waiting), "these wait in ncclCommInitRank"
        )
        failed = [rank for rank, o in enumerate(world.outcomes) if o != _OK]
        for rank, result in world.results.items():
            self.assertIsInstance(
                result, RuntimeError, f"rank {rank} went on, but not every rank failed"
            )
            if rank in failed:
                self.assertIn(reason, str(result))
        self.assertLessEqual(
            len(world.store.timeouts) - waits_before,
            len(failed),
            "a rank that RCCL let go of need not wait for the others again",
        )

    def test_a_rank_that_fails_alone_raises(self):
        for failed in (0, 3):
            with self.subTest(failed=failed):
                outcomes = [_OK] * 8
                outcomes[failed] = _RAISES
                world = _World(outcomes)
                self.assert_every_rank_raises(world)
                self.assertIn(
                    "not every rank reported a failure within 120 s (store: wait timeout)",
                    str(world.results[failed]),
                )

    def test_several_failed_ranks_raise_if_one_works(self):
        for working in ([0, 1, 3, 4, 6, 7], [7], [0]):
            with self.subTest(working=working):
                outcomes = [_OK if rank in working else _RAISES for rank in range(8)]
                self.assert_every_rank_raises(_World(outcomes))

    def test_a_rank_that_fails_later_takes_the_first_result(self):
        class Store(_Store):
            def wait(self, keys, timeout):
                """Rank 0's wait times out while rank 1 waits. Rank 1's ends with
                all reports, as rank 0's exit makes rank 2 report too."""
                with self._changed:
                    self.timeouts.append(timeout)
                    self._changed.notify_all()
                    if world.thread.rank == 0:
                        self._changed.wait_for(lambda: len(self.timeouts) == 2, 30)
                        raise RuntimeError("wait timeout")
                    self._changed.wait_for(lambda: self.keys.keys() >= set(keys), 30)

        world = _World([_RAISES, _RAISES, _OK], store=Store())
        self.assert_every_rank_raises(world)

    def test_a_failure_in_another_group_does_not_count(self):
        outcomes = [_RAISES, _OK, _OK, _RAISES]
        self.assert_every_rank_raises(_World(outcomes, groups=[[0, 1], [2, 3]]))

    def test_a_failure_of_another_group_on_the_same_ranks_does_not_count(self):
        store = _Store()
        _construct(_World([_RAISES] * 2, store=store, name="tp:0"))
        self.assert_every_rank_raises(_World([_RAISES, _OK], store=store, name="ep:0"))

    def test_a_rank_without_the_library_raises(self):
        # It never reached RCCL, so RCCL cannot tell the other ranks.
        self.assert_every_rank_raises(
            _World([_OK, _NO_LIBRARY]), "library could not be used", waiting=[0]
        )

    def test_all_ranks_fall_back_if_none_has_a_communicator(self):
        for outcomes, groups in (
            ([_RAISES] * 4, None),
            ([_NO_LIBRARY] * 4, None),
            ([_RAISES, _NO_LIBRARY], None),
            ([_RAISES] * 4, [[0, 1], [2, 3]]),
        ):
            with self.subTest(outcomes=outcomes, groups=groups):
                world = _World(outcomes, groups, _Store(patience_s=30))
                self.assertEqual(_construct(world), [])
                self.assertEqual(len(world.results), len(outcomes))
                for rank, result in world.results.items():
                    self.assertNotIsInstance(result, Exception, f"rank {rank}")
                    self.assertIsNotNone(result.qr_comm)

    def test_no_store_traffic_if_every_rank_succeeds(self):
        world = _World([_OK] * 4)
        self.assertEqual(_construct(world), [])
        for result in world.results.values():
            self.assertFalse(result.pynccl_comm.disabled)
        self.assertEqual(world.store.keys, {})
        self.assertEqual(world.store.timeouts, [])

    def test_the_wait_for_the_other_ranks_has_a_limit(self):
        world = _World([_RAISES, _OK])
        _construct(world)
        self.assertTrue(world.store.timeouts)
        self.assertLessEqual(max(world.store.timeouts), timedelta(minutes=5))

    def test_a_lost_store_raises_with_the_rccl_error(self):
        def lost(*args):
            raise RuntimeError("store is gone")

        # Lost before the wait, and after a wait that saw all reports.
        for call in ("set", "compare_set"):
            with self.subTest(call=call):
                store = _Store(patience_s=30)
                setattr(store, call, lost)
                world = _World([_RAISES] * 2, store=store)
                self.assertEqual(_construct(world), [])
                self.assertEqual(len(world.results), 2)
                for rank, result in world.results.items():
                    self.assertIsInstance(result, RuntimeError, f"rank {rank}")
                    self.assertIn(_ERROR, str(result))
                    self.assertIn("store failed", str(result))
                    self.assertIn("store is gone", str(result))
                    self.assertNotIn("not every rank reported", str(result))


if __name__ == "__main__":
    unittest.main()
