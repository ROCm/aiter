# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""`GroupCoordinator.graph_capture` without a context runs every capture on the same stream.

A new `torch.cuda.Stream()` per capture left what is cached per stream behind (the cache keys
are the stream's handle and are never dropped), once for every re-capture of an engine.
"""

import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _group():
    """A `GroupCoordinator` with no communicator: `graph_capture` then only picks the stream."""
    from aiter.dist import parallel_state as ps

    group = object.__new__(ps.GroupCoordinator)
    group.device_communicator = None
    return ps, group


def test_two_consecutive_captures_get_the_same_stream():
    ps, group = _group()
    ps._CAPTURE_STREAMS.clear()

    with group.graph_capture() as first:
        pass
    with group.graph_capture() as second:
        pass

    assert first.stream is second.stream
    assert len(ps._CAPTURE_STREAMS) == 1


def test_a_cache_keyed_by_the_streams_handle_does_not_grow_with_the_captures():
    ps, group = _group()
    ps._CAPTURE_STREAMS.clear()
    # What aiter's scratch caches do: one entry per stream handle, never dropped.
    cache = {}

    for _ in range(5):
        with group.graph_capture() as context:
            cache.setdefault(context.stream.cuda_stream, object())

    assert len(cache) == 1


def test_a_context_the_caller_passes_is_used_as_it_is():
    ps, group = _group()
    context = ps.GraphCaptureContext(torch.cuda.Stream())

    with group.graph_capture(context) as got:
        assert got is context
        assert torch.cuda.current_stream() == context.stream


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_each_device_has_its_own_stream():
    ps, group = _group()
    ps._CAPTURE_STREAMS.clear()
    streams = []
    for device in (0, 1):
        with torch.cuda.device(device), group.graph_capture() as context:
            streams.append(context.stream)
    with torch.cuda.device(0), group.graph_capture() as again:
        pass

    assert streams[0] is not streams[1]
    assert again.stream is streams[0]


if __name__ == "__main__":
    # aiter_test.sh runs op tests as `python3 <file>`: run the cases through pytest.
    sys.exit(pytest.main([__file__, "-q"]))
