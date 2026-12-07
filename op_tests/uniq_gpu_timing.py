# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Time captured GPU work with native HIP graph event-record nodes.

PyTorch's captured ordinary events are dependency-only in this ROCm build,
and external=True is rejected. Native HIP event-record nodes keep timing
boundaries on the device. Idempotent local components repeat 32 calls to
amortize the event-node cost. Epoch-sensitive communication keeps one body
per replay followed by its untimed completion. run_perftest drives the samples.
"""

import ctypes as ct
import json
import statistics


class HipEvents:
    def __init__(self):
        self.lib = ct.CDLL("libamdhip64.so")
        pointer = ct.c_void_p
        pp = ct.POINTER(pointer)
        sizep = ct.POINTER(ct.c_size_t)
        signatures = {
            "hipEventCreateWithFlags": [pp, ct.c_uint],
            "hipEventDestroy": [pointer],
            "hipEventSynchronize": [pointer],
            "hipEventElapsedTime": [ct.POINTER(ct.c_float), pointer, pointer],
            "hipGraphGetNodes": [pointer, pp, sizep],
            "hipGraphGetRootNodes": [pointer, pp, sizep],
            "hipGraphGetEdges": [pointer, pp, pp, sizep],
            "hipGraphAddEventRecordNode": [pp, pointer, pp, ct.c_size_t, pointer],
            "hipGraphAddDependencies": [pointer, pp, pp, ct.c_size_t],
        }
        for name, args in signatures.items():
            fn = getattr(self.lib, name)
            fn.argtypes = args
            fn.restype = ct.c_int

    def call(self, name, *args):
        error = getattr(self.lib, name)(*args)
        if error:
            raise RuntimeError(f"{name} failed with HIP status {error}")

    def nodes(self, graph, roots=False):
        count = ct.c_size_t()
        api = "hipGraphGetRootNodes" if roots else "hipGraphGetNodes"
        self.call(api, graph, None, ct.byref(count))
        array = (ct.c_void_p * count.value)()
        self.call(api, graph, array, ct.byref(count))
        return list(array)[:count.value]

    def instrument(self, graph):
        handle = ct.c_void_p(graph.raw_cuda_graph())
        nodes = self.nodes(handle)
        roots = self.nodes(handle, roots=True)
        if not nodes or not roots:
            raise RuntimeError("A GPU timing graph must contain work")
        count = ct.c_size_t()
        self.call("hipGraphGetEdges", handle, None, None, ct.byref(count))
        sources = (ct.c_void_p * count.value)()
        destinations = (ct.c_void_p * count.value)()
        self.call("hipGraphGetEdges", handle, sources, destinations, ct.byref(count))
        outgoing = set(list(sources)[:count.value])
        leaves = [node for node in nodes if node not in outgoing]
        start, end = ct.c_void_p(), ct.c_void_p()
        self.call("hipEventCreateWithFlags", ct.byref(start), 0)
        self.call("hipEventCreateWithFlags", ct.byref(end), 0)
        start_node, end_node = ct.c_void_p(), ct.c_void_p()
        self.call("hipGraphAddEventRecordNode", ct.byref(start_node), handle,
                  None, 0, start)
        before = (ct.c_void_p * len(roots))(*([start_node.value] * len(roots)))
        after = (ct.c_void_p * len(roots))(*roots)
        self.call("hipGraphAddDependencies", handle, before, after, len(roots))
        dependencies = (ct.c_void_p * len(leaves))(*leaves)
        self.call("hipGraphAddEventRecordNode", ct.byref(end_node), handle,
                  dependencies, len(leaves), end)
        graph.instantiate()
        return start, end

    def elapsed_us(self, start, end):
        self.call("hipEventSynchronize", end)
        value = ct.c_float()
        self.call("hipEventElapsedTime", ct.byref(value), start, end)
        if not value.value > 0:
            raise RuntimeError(f"Invalid native GPU event duration: {value.value}")
        return value.value * 1000


def timed_native(fn, stream=None, completion=None, repetitions=32):
    import torch
    from aiter.test_common import run_perftest

    fn()
    if completion is not None:
        completion()
    torch.cuda.synchronize()
    if completion is not None:
        # Epoch-sensitive communication must complete before another replay.
        repetitions = 1
    if repetitions < 1:
        raise ValueError("A timing batch must contain at least one call")
    body = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(body, stream=stream):
        for _ in range(repetitions):
            result = fn()
    hip = HipEvents()
    start, end = hip.instrument(body)
    tail = None
    if completion is not None:
        tail = torch.cuda.CUDAGraph()
        with torch.cuda.graph(tail, stream=stream):
            completion()
    samples = []

    def replay():
        body.replay()
        if tail is not None:
            tail.replay()
        samples.append(hip.elapsed_us(start, end) / repetitions)
        return result

    try:
        output, outside_us = run_perftest(replay, num_warmup=5, num_iters=20,
            num_rotate_args=1, use_cuda_event=True)
        torch.cuda.synchronize()
        if len(samples) != 25:
            raise RuntimeError(f"Unexpected timed invocation count: {len(samples)}")
        mean_us = statistics.mean(samples[5:])
        print("NATIVE_GPU_EVENT_TIMING", json.dumps(dict(
            callback=getattr(fn, "__name__", "callback"), samples_us=samples[5:],
            warmup=5, iters=20, native_mean_us=mean_us,
            outside_driver_us=outside_us, graph_calls_per_replay=repetitions,
            completion_in_timed_region=False)), flush=True)
        return output, mean_us
    finally:
        torch.cuda.synchronize()
        body.reset()
        if tail is not None:
            tail.reset()
        hip.call("hipEventDestroy", end)
        hip.call("hipEventDestroy", start)


def timed_native_group(callbacks, producers=None, repetitions=32):
    """Alternate captured local candidates before any reference calculation.

    Each body retains its own native event nodes and the same 32-call timing
    region as timed_native. Alternating order avoids coupling a candidate's
    measurement to the preceding candidate's large torch reference checks.
    Epoch-sensitive communication continues to use timed_native separately.
    """
    import torch
    from aiter.test_common import run_perftest

    if repetitions < 1 or not callbacks:
        raise ValueError("A local timing group requires callbacks and positive repetitions")
    producers = {} if producers is None else producers
    if set(producers) - set(callbacks):
        raise ValueError("A producer must name an existing local callback")
    hip = HipEvents()
    captured = {}
    samples = {name: [] for name in callbacks}
    iteration = 0
    try:
        for name, fn in callbacks.items():
            if name in producers:
                producers[name]()
            fn()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(graph):
                for _ in range(repetitions):
                    result = fn()
            start, end = hip.instrument(graph)
            captured[name] = (graph, start, end, result)

        def replay_group():
            nonlocal iteration
            order = list(callbacks)
            if iteration % 2:
                order.reverse()
            iteration += 1
            for name in order:
                graph, start, end, _ = captured[name]
                graph.replay()
                samples[name].append(hip.elapsed_us(start, end) / repetitions)
            return None

        run_perftest(replay_group, num_warmup=5, num_iters=20,
                     num_rotate_args=1, use_cuda_event=True)
        torch.cuda.synchronize()
        results = {}
        for name, values in samples.items():
            if len(values) != 25:
                raise RuntimeError(f"Unexpected grouped sample count for {name}: {len(values)}")
            mean_us = statistics.mean(values[5:])
            print("NATIVE_GPU_EVENT_GROUP_TIMING", json.dumps(dict(
                candidate=name, samples_us=values[5:], warmup=5, iters=20,
                native_mean_us=mean_us, graph_calls_per_replay=repetitions,
                alternating_candidate_order=True, reference_between_samples=False)), flush=True)
            results[name] = (captured[name][3], mean_us)
        return results
    finally:
        torch.cuda.synchronize()
        for graph, start, end, _ in captured.values():
            graph.reset()
            hip.call("hipEventDestroy", end)
            hip.call("hipEventDestroy", start)
