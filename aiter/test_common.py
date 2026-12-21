# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
import contextlib
import copy
import inspect
import math
import multiprocessing as mp
import os
from functools import wraps

import numpy as np
import pandas as pd
import torch
import torch.profiler as tpf

from aiter import logger
from aiter.utility import dtypes
from aiter.utility.benchmark_cache import flush_llc, llc_bytes

pd.set_option("display.max_rows", 200)
## debug ##
# pd.set_option("display.max_rows", None)
# pd.set_option("display.max_columns", None)
# pd.set_option("display.width", None)
# pd.set_option("display.max_colwidth", None)
# pd.set_option("display.expand_frame_repr", False)


def ensure_spawn_method():
    """
    Ensure multiprocessing uses 'spawn' start method.

    This is required for CUDA/distributed tests. Only sets the method if
    it hasn't been set yet, avoiding conflicts with existing initialization.

    Usage:
        Called at the beginning of multi-GPU test functions before spawning
        worker processes.
    """
    try:
        current_method = mp.get_start_method(allow_none=True)
        if current_method is None:
            mp.set_start_method("spawn")
        elif current_method != "spawn":
            logger.warning(
                f"Multiprocessing start method already set to '{current_method}', "
                f"expected 'spawn'. This may cause issues with CUDA."
            )
    except RuntimeError:
        # Already set, which is fine
        pass


# ---- multi-GPU test arguments ----
# CI runs op_tests/multigpu_tests/ one file after another in a single 8-GPU job with a
# 120-minute step timeout. A test that loops over world sizes, dtypes or scenarios and
# starts a new process group for each one costs seconds per group. Tests written that way
# pushed the job past its timeout on every run of 2026-12-07 and 2026-12-08: #5799 creates
# 29 groups and #5461 creates 27, where one would do. So the default run takes one world
# size and one dtype and initializes the group once. --full runs every combination, which
# may need one group per combination. CI never passes --full; the PR author runs it and
# pastes the result in the PR description.
MULTIGPU_DEFAULT_TP = {"gfx9": 8, "gfx1250": 4}


def multigpu_default_tp(gfx: str | None = None, n_gpu: int | None = None) -> int:
    """The world size of a multi-GPU test's default run. The cap is 8 on gfx9, 4 on
    gfx1250 and 8 on any other arch; the result is the visible GPU count if that is
    lower. The arch is the running GPU's (get_gfx_runtime), not the last GPU_ARCHS
    build target that get_gfx returns."""
    if n_gpu is None:
        n_gpu = torch.cuda.device_count()
    if n_gpu < 2:
        # Every cap is at least 4, so the GPU count is the answer; no device to probe.
        return n_gpu
    if gfx is None:
        from aiter.jit.utils.chip_info import get_gfx_runtime

        gfx = get_gfx_runtime()
    family = "gfx9" if gfx.startswith("gfx9") else gfx
    return min(MULTIGPU_DEFAULT_TP.get(family, 8), n_gpu)


def add_multigpu_args(
    parser,
    *,
    tp_choices=(2, 4, 8),
    dtypes=("bf16",),
    default_dtype=None,
    tp_flags=("-t", "--tp"),
    dtype_flags=("-d", "--dtype"),
    default_max_tp=None,
):
    """Add the world-size, dtype and --full arguments to a multi-GPU test's parser. Read
    the result with resolve_multigpu_args.

    tp_choices: the world sizes this test supports. The default run takes the largest one
        that fits (see resolve_multigpu_args); --full takes every one that fits.
    dtypes: the dtype names (keys of aiter.dtypes.d_dtypes) that --full runs, or None for
        a test with no dtype axis (no dtype argument is added).
    default_dtype: the one dtype of the default run (default: dtypes[0]).
    tp_flags, dtype_flags: the option strings, to keep a test's existing command line.
        The values are always args.tp and args.dtype.
    default_max_tp: a lower cap on the default run's world size, for a test whose
        largest size runs fewer checks than a smaller one (--full still runs them all).
    """
    parser.add_argument(
        *tp_flags,
        dest="tp",
        type=int,
        nargs="+",
        default=None,
        help=f"world sizes to run, of {list(tp_choices)}. Default: the largest that "
        "fits (at most 8 on gfx9, 4 on gfx1250); with --full, every one that fits",
    )
    if dtypes:
        default_dtype = default_dtype or dtypes[0]
        parser.add_argument(
            *dtype_flags,
            dest="dtype",
            nargs="+",
            choices=list(dtypes),
            default=None,
            help=f"dtypes to run. Default: {default_dtype}; with --full, all of "
            f"{list(dtypes)}",
        )
    parser.add_argument(
        "--full",
        action="store_true",
        help="run every world size, dtype and case this test defines. Off in CI; "
        "paste its result in the PR description",
    )
    parser.set_defaults(
        _mgpu_tp_choices=tuple(sorted(tp_choices)),
        _mgpu_dtypes=tuple(dtypes or ()),
        _mgpu_default_dtype=default_dtype,
        _mgpu_default_max_tp=default_max_tp,
    )
    if not dtypes:
        parser.set_defaults(dtype=None)


def resolve_multigpu_args(args, gfx: str | None = None, n_gpu: int | None = None):
    """(world sizes, torch dtypes) to run for args parsed with add_multigpu_args.

    An explicit world size or dtype wins. Otherwise --full takes every choice that fits,
    and the default run takes one dtype and one world size: the largest choice at or under
    multigpu_default_tp. World sizes under 2 are dropped, so the list is empty when no
    choice fits (one GPU), and the caller skips the test. The dtype list is empty for a
    test added with dtypes=None.
    """
    from aiter import dtypes as aiter_dtypes

    if n_gpu is None:
        n_gpu = torch.cuda.device_count()
    choices = args._mgpu_tp_choices
    if args.tp:
        tps = list(args.tp)
    elif args.full:
        tps = [tp for tp in choices if tp <= n_gpu]
    else:
        cap = multigpu_default_tp(gfx, n_gpu)
        if args._mgpu_default_max_tp:
            cap = min(cap, args._mgpu_default_max_tp)
        tps = [tp for tp in choices if tp <= cap][-1:]
    if args.dtype:
        names = list(args.dtype)
    elif args.full:
        names = list(args._mgpu_dtypes)
    else:
        names = [args._mgpu_default_dtype] if args._mgpu_dtypes else []
    return [tp for tp in tps if tp >= 2], [aiter_dtypes.d_dtypes[n] for n in names]


def perftest(
    num_iters=101,
    num_warmup=2,
    testGraph=False,
    num_rotate_args=0,
    needTrace=False,
    use_cuda_event=False,
    profile_warm_iters=1,
    working_set_bytes=None,
):
    def decorator(func):
        def wrapper(*args, **kwargs):
            copy_pool = []
            try:
                return timed(copy_pool, *args, **kwargs)
            finally:
                if copy_pool:
                    copy_pool.clear()
                    torch.cuda.empty_cache()

        def timed(copy_pool, *args, **kwargs):
            _cold_fallback.clear()
            num = num_rotate_args
            cold = num < 1
            pristine = None
            if cold:
                warn_if_unrotatable(func, args, kwargs)
                gpu_id = torch.cuda.current_device()
                passed = _device_tensor_bytes(args, kwargs, gpu_id) + 1
                # The flush colds the first pass; a ring that reads 2 x LLC keeps later
                # passes cold. A sparse call reads less than it is passed (a MoE reads
                # only its routed experts), so the ring is sized by what one call reads.
                read = passed
                if working_set_bytes is not None:
                    read = max(1, min(int(working_set_bytes), passed))
                flush_bytes = 2 * llc_bytes(gpu_id)
                wanted = min(math.ceil(flush_bytes / read), num_iters)
                num, pristine = _size_rotation(
                    func, args, kwargs, gpu_id, wanted, flush_bytes
                )
            num = min(num, num_iters)

            # Keep copies out of the cached blocks the candidate needs again.
            pool = contextlib.nullcontext()
            if cold:
                copy_pool.append(torch.cuda.MemPool())
                pool = torch.cuda.use_mem_pool(copy_pool[-1])
            with pool:
                rotate_args = input_copies(
                    args, kwargs, num, pristine, num_iters, allow_partial=cold
                )
            del pristine
            if cold:
                warn_if_memory_capped(func, len(rotate_args), wanted)
            # Warm up on every copy so none is first used inside the timed loop, then
            # (auto mode) flush_llc below re-colds the cache before timing:
            #
            #   warm-up   c0 c1 .. cN    every copy pays its first-use cost here
            #   flush                    evicts what the warm-up left in the LLC
            #   timed     c0 c1 .. cN    no first use, cold cache
            #
            # Warming only the caller's inputs would time each copy's first use.
            num_warmup_calls = num_warmup
            if cold or len(rotate_args) > 1:
                num_warmup_calls = max(num_warmup, len(rotate_args))
            run_iters_rotate(num_warmup_calls, func, rotate_args)
            torch.cuda.synchronize()
            if int(os.environ.get("AITER_LOG_MORE", "0")) or use_cuda_event:
                latencies = []
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                for _ in range(num_iters):
                    start_event.record()
                    data = func(*args, **kwargs)
                    end_event.record()
                    end_event.synchronize()
                    latencies.append(start_event.elapsed_time(end_event))
                avg = np.mean(latencies) * 1000
                logger.info(f"avg: {avg} us/iter from cuda.Event")
                if use_cuda_event:
                    return data, avg

            if cold:
                _flush_before_timing(func, gpu_id)
            with tpf.profile(
                activities=[tpf.ProfilerActivity.CPU, tpf.ProfilerActivity.CUDA],
                profile_memory=False,
                with_stack=False,
                with_modules=True,
                # record_shapes=True,
                on_trace_ready=(
                    tpf.tensorboard_trace_handler(f"./aiter_logs/gpu_id_{gpu_id}")
                    if needTrace
                    else None
                ),
            ) as prof:
                data = run_iters_rotate(num_iters, func, rotate_args)
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            avg = get_trace_perf(prof, num_iters, warm_iter=profile_warm_iters)

            if testGraph:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    data = run_iters_rotate(num_iters, func, rotate_args)
                if cold:
                    _flush_before_timing(func, gpu_id)
                with tpf.profile(
                    activities=[tpf.ProfilerActivity.CPU, tpf.ProfilerActivity.CUDA],
                    profile_memory=True,
                    with_stack=True,
                    with_modules=True,
                ) as prof:
                    run_iters(1, graph.replay)
                avg = get_trace_perf(prof, num_iters, warm_iter=profile_warm_iters)
                logger.info(f"avg: {avg} us/iter with hipgraph")

            if os.environ.get("AITER_SMI_MONITOR", "0") == "1":
                # Import lazily: normal library/test use has no amdsmi dependency.
                from aiter.smi_monitor import replay_with_smi_metadata

                if testGraph:
                    replay = graph.replay
                    # One replay contains num_iters calls captured above.
                    replay_us = avg * num_iters
                else:
                    replay_index = 0

                    def replay():
                        nonlocal replay_index
                        replay_args, replay_kwargs = rotate_args[
                            replay_index % len(rotate_args)
                        ]
                        replay_index += 1
                        return func(*replay_args, **replay_kwargs)

                    replay_us = avg

                replay_with_smi_metadata(
                    func,
                    args,
                    kwargs,
                    replay,
                    synchronize=torch.cuda.synchronize,
                    estimated_us=replay_us,
                )

            return data, avg

        return wrapper

    return decorator


def benchmark():
    def decorator(func):
        def wrapper(*args, **kwargs):
            callargs = log_args(func, *args, **kwargs)
            if os.environ.get("AITER_SMI_MONITOR", "0") == "1":
                from aiter.smi_monitor import benchmark_call_context

                with benchmark_call_context(func, callargs):
                    ret = func(*args, **kwargs)
            else:
                ret = func(*args, **kwargs)
            if ret is not None:
                callargs.update(ret)
            return callargs

        return wrapper

    return decorator


def _size_rotation(func, args, kwargs, gpu_id, wanted, flush_bytes):
    """Keep the old positional memory cap separate from the unique bytes read."""
    if wanted <= 1:
        return 1, None
    free_memory = torch.cuda.mem_get_info(gpu_id)[0]
    positional = sum(
        t.nbytes
        for t in args
        if isinstance(t, torch.Tensor) and t.is_cuda and t.device.index == gpu_id
    )
    stored = _device_storage_bytes(args, kwargs, gpu_id)
    slot_bytes = max(positional, stored) + 1
    # A transient HIP workspace can abort the worker before Python can retry.
    # If only the caller fits, do not allocate a snapshot or run a sizing call.
    if free_memory * 0.9 <= slot_bytes:
        return 1, None

    pristine = None
    if 2 * (stored + 1) <= free_memory:
        reserved = torch.cuda.memory_reserved(gpu_id)
        try:
            pristine = copy.deepcopy((args, kwargs))
        except torch.cuda.OutOfMemoryError:
            # No candidate has run yet. Warm up on the untouched caller's inputs.
            return 1, None
        # Reusing a cached block does not reduce driver free memory.
        growth = torch.cuda.memory_reserved(gpu_id) - reserved
        snapshot_credit = min(stored, max(0, growth))
    profile = None
    try:
        profile = device_memory_profiling(func, *args, **kwargs)
    except RuntimeError as e:
        if pristine is None or not _is_oom(e):
            raise
    # Restore before retrying; leave the except block to release failed frames.
    if profile is None:
        restore_from_snapshot(args, kwargs, pristine)
        pristine = None
        torch.cuda.empty_cache()
        profile = device_memory_profiling(func, *args, **kwargs)
    iter_used_memory, input_size, _, _ = profile
    if pristine is not None:
        restore_from_snapshot(args, kwargs, pristine)

    # Budget the flush without holding it across a transient HIP workspace.
    free_memory = torch.cuda.mem_get_info(gpu_id)[0]
    if free_memory >= flush_bytes:
        free_memory -= flush_bytes
    if pristine is not None:
        free_memory += snapshot_credit
    copies_fit = (free_memory - iter_used_memory + input_size) * 0.9 / slot_bytes
    return max(1, min(wanted, math.ceil(copies_fit))), pristine


def device_memory_profiling(func, *args, **kwargs):
    gpu_id = torch.cuda.current_device()
    inputSize = _device_tensor_bytes(args, kwargs, gpu_id) + 1
    torch.cuda.reset_peak_memory_stats(gpu_id)
    cuda_memory_before = (
        torch.cuda.mem_get_info(gpu_id)[1] - torch.cuda.mem_get_info(gpu_id)[0]
    )
    torch_memory_before = torch.cuda.memory_reserved(gpu_id)
    torch_peak_before = torch.cuda.memory_stats(gpu_id).get(
        "allocated_bytes.all.peak", 0
    )
    non_torch_memory_before = cuda_memory_before - torch_memory_before

    _ = func(*args, **kwargs)

    torch.cuda.reset_peak_memory_stats(gpu_id)
    cuda_memory_after = (
        torch.cuda.mem_get_info(gpu_id)[1] - torch.cuda.mem_get_info(gpu_id)[0]
    )
    torch_memory_after = torch.cuda.memory_reserved(gpu_id)
    torch_peak_after = torch.cuda.memory_stats(gpu_id).get(
        "allocated_bytes.all.peak", 0
    )
    non_torch_memory_after = cuda_memory_after - torch_memory_after

    torch_peak_increase = torch_peak_after - torch_peak_before
    non_torch_increase = non_torch_memory_after - non_torch_memory_before
    iter_used_memory = torch_peak_increase + non_torch_increase + inputSize

    return iter_used_memory, inputSize, torch_peak_increase, non_torch_increase


def run_iters(num_iters, func, *args, **kwargs):
    data = None
    for _ in range(num_iters):
        data = func(*args, **kwargs)
    return data


def _device_tensors(args, kwargs, device_index):
    """Visit each GPU tensor once, including the containers restored by `_tensor_pairs`."""
    pending = [*args, *kwargs.values()]
    seen = set()
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, torch.Tensor):
            if value.is_cuda and device_index in (None, value.device.index):
                yield value
        elif isinstance(value, (list, tuple)):
            pending.extend(value)
        elif isinstance(value, dict):
            pending.extend(value.values())


def _device_tensor_bytes(args, kwargs, device_index=None):
    """Count each GPU tensor once, across all devices if `device_index` is None."""
    return sum(t.nbytes for t in _device_tensors(args, kwargs, device_index))


def _device_storage_bytes(args, kwargs, device_index=None):
    """GPU bytes a deep copy of `args` and `kwargs` allocates: each storage once, whole."""
    storages = {}
    for t in _device_tensors(args, kwargs, device_index):
        if t.layout != torch.strided:
            storages[id(t)] = t.nbytes
            continue
        storage = t.untyped_storage()
        storages[storage.data_ptr()] = storage.nbytes()
    return sum(storages.values())


_warned_unrotatable = set()
_warned_memory_capped = set()
_warned_no_flush = set()
_cold_fallback = []


def perftest_cold_fallback():
    """Why the last `perftest` call in this process could not time cold, or "" if it did."""
    return "; ".join(_cold_fallback)


def _is_oom(exc):
    """The test `mp_tuner` uses to label a candidate `oom_runtime`."""
    return isinstance(exc, torch.cuda.OutOfMemoryError) or (
        "out of memory" in str(exc).lower()
    )


def _func_label(func):
    """Name of `func` for a log line, and the key that makes a warning fire once per function."""
    func = inspect.unwrap(func)
    code = getattr(func, "__code__", None)
    name = getattr(func, "__qualname__", type(func).__name__)
    if code is not None:
        name = f"{name} ({code.co_filename}:{code.co_firstlineno})"
    return name, name if code is None else code


def warn_if_unrotatable(func, args, kwargs):
    """Warn once per function when it gets no GPU tensors, since perftest cannot copy them."""
    if _device_tensor_bytes(args, kwargs):
        return
    name, key = _func_label(func)
    if key in _warned_unrotatable:
        return
    _warned_unrotatable.add(key)
    logger.warning(
        f"perftest: {name} takes no GPU tensors, so its inputs cannot be rotated "
        "and are timed warm. Pass the tensors as arguments, or num_rotate_args=1 "
        "to time without rotation."
    )


def warn_if_memory_capped(func, num, wanted):
    """Warn once per function when free memory leaves fewer copies than keep its inputs cold."""
    num = max(num, 1)
    if num >= wanted:
        return
    _cold_fallback.append(f"free memory fits {num} of {wanted} input copies")
    name, key = _func_label(func)
    if key in _warned_memory_capped:
        return
    _warned_memory_capped.add(key)
    logger.warning(
        f"perftest: free memory fits {num} of the {wanted} input copies {name} "
        "needs, so later timed passes may read its inputs from the LLC and time warm."
    )


def _flush_before_timing(func, device):
    """Keep the private flush pool alive only until eviction has completed."""
    held = []
    if not take_flush_buffer(func, device, held):
        return
    try:
        # Partials must not split the cached workspace or survive the flush.
        with torch.cuda.use_mem_pool(held[0]):
            flush_llc(held[-1])
    except RuntimeError as e:
        if not _is_oom(e):
            raise
        _warn_no_flush(func)
    else:
        torch.cuda.synchronize()
    finally:
        held.clear()


def take_flush_buffer(func, device, held):
    """Keep the pool and buffer in `held` until the flush has synchronized."""
    size = 2 * llc_bytes(device)
    # Device memory the driver has free, never blocks torch cached for the candidate:
    # its workspace is in them, and the default pool would split them for the buffer.
    if torch.cuda.mem_get_info(device)[0] >= size:
        pool = torch.cuda.MemPool()
        try:
            with torch.cuda.use_mem_pool(pool):
                buf = torch.empty(size // 8, dtype=torch.int64, device=device)
            held[:] = [pool, buf]
            return True
        except RuntimeError as e:
            if not _is_oom(e):
                raise
    _warn_no_flush(func)
    return False


def _warn_no_flush(func):
    _cold_fallback.append("the LLC flush buffer does not fit in free memory")
    name, key = _func_label(func)
    if key not in _warned_no_flush:
        _warned_no_flush.add(key)
        logger.warning(
            f"perftest: the LLC flush buffer does not fit beside {name}, "
            "so it is timed without a flush and may read its inputs from cache."
        )


def _tensor_pairs(dst, src):
    """Tensors of `dst` with their counterparts in `src`, a deep copy of it."""
    if isinstance(dst, torch.Tensor):
        yield dst, src
    elif isinstance(dst, (list, tuple)):
        for d, s in zip(dst, src):
            yield from _tensor_pairs(d, s)
    elif isinstance(dst, dict):
        for key, d in dst.items():
            yield from _tensor_pairs(d, src[key])


def restore_from_snapshot(args, kwargs, pristine):
    """Copy the snapshot's bytes back into the caller's tensors, one copy per storage."""
    done = set()
    for dst, src in _tensor_pairs((args, kwargs), pristine):
        if dst.layout != torch.strided:
            continue
        storage = dst.untyped_storage()
        if storage.data_ptr() not in done:
            done.add(storage.data_ptr())
            storage.copy_(src.untyped_storage())


def input_copies(
    args, kwargs, num, pristine=None, num_iters=None, *, allow_partial=False
):
    """Rotate whole input sets, keeping the caller's tensors for the last timed call."""
    if num < 2:
        return [(args, kwargs)]
    source = (args, kwargs) if pristine is None else pristine
    copies = [] if pristine is None else [pristine]
    while len(copies) < num - 1:
        try:
            copies.append(copy.deepcopy(source))
        except torch.cuda.OutOfMemoryError:
            # Driver free memory can exceed the private pool's allocation limit.
            if not allow_partial:
                raise
            break
    slot = len(copies) if num_iters is None else (num_iters - 1) % (len(copies) + 1)
    copies.insert(slot, (args, kwargs))
    return copies


def run_iters_rotate(num_iters, func, rotate_args):
    data = None
    num_rotate_args = len(rotate_args)
    for _ in range(num_iters):
        args, kwargs = rotate_args[_ % num_rotate_args]
        data = func(*args, **kwargs)

    return data


def run_perftest(
    func,
    *args,
    num_iters=101,
    num_warmup=2,
    testGraph=False,
    num_rotate_args=0,
    needTrace=False,
    use_cuda_event=False,
    profile_warm_iters=1,
    working_set_bytes=None,
    **kwargs,
):
    """Time `func(*args, **kwargs)` on rotated input copies.

    Pass `working_set_bytes` when one call reads much less than it is passed, so the
    copies are sized by what it reads; it is ignored when `num_rotate_args` is set.
    """

    @perftest(
        num_iters=num_iters,
        num_warmup=num_warmup,
        testGraph=testGraph,
        num_rotate_args=num_rotate_args,
        needTrace=needTrace,
        use_cuda_event=use_cuda_event,
        profile_warm_iters=profile_warm_iters,
        working_set_bytes=working_set_bytes,
    )
    @wraps(func)
    def worker(*args, **kwargs):
        return func(*args, **kwargs)

    return worker(*args, **kwargs)


def log_args(func, *args, **kwargs):
    import inspect

    callargs = inspect.getcallargs(func, *args, **kwargs)

    prefix = f"calling {func.__name__}("
    blanks = " " * (len(prefix))

    def getTensorInfo(el):
        if isinstance(el, torch.Tensor):
            return f"{el.shape} {el.dtype} {el.device} {hex(el.data_ptr())}"
        elif isinstance(el, tuple):
            viewNum = 5
            if len(el) > viewNum:
                el = list(el[:viewNum]) + ["..."]
            return f'\n{" "*(len(prefix)+31)}'.join(
                ["("] + [f" {getTensorInfo(e)}" for e in el] + [")"]
            )
        return el

    info = [f"{el:<28} = {getTensorInfo(callargs[el])}" for el in callargs]
    info = f",\n{blanks}".join(info)
    logger.info(f"\n{prefix}{info})")
    return callargs


def post_process_data(df, num_iters, warm_iter=1):
    """remove abnormal data"""

    device_df = df[df["device_type"].astype(str).str.contains("DeviceType.CUDA")]
    # print("devicedf is ", device_df)
    if device_df.empty:
        return [], 0
    kernels_num = int(len(device_df) / num_iters)

    act_iters = num_iters
    valid_n = len(device_df)
    dropped_indexs = []
    if len(device_df) % num_iters == 0:
        kernels_num = int(len(device_df) / num_iters)
    else:
        ##get correct kernel num
        name_list = device_df["name"].tolist()
        max_kernel_num = 20
        n = len(name_list)
        for step in range(1, min(max_kernel_num, n // 2 + 1)):
            sub_list = [name_list[i] for i in range(step)]
            m = len(sub_list)

            valid_n = int(n / m) * m
            pattern_match = all(
                name_list[i] == sub_list[i % m] for i in range(int(n / m) * m)
            )
            if pattern_match:
                kernels_num = m
                act_iters = valid_n / m
                break
        dropped_indexs = device_df.iloc[valid_n:].index.tolist()
        if kernels_num == 0:
            print("data missed, the time may be inaccurate!")

    test_df = device_df.iloc[:valid_n].reset_index()
    grouped_kernel_df = test_df.groupby(test_df.index // kernels_num, sort=False).agg(
        {"self_device_time_total": "sum", "index": list}
    )

    # rm warm iters
    sum_df = grouped_kernel_df.iloc[warm_iter:].reset_index(drop=True)
    out_range_idx = []
    if num_iters > 30:
        # IQR to remove abnormal data
        k = 1.5
        Q1 = sum_df["self_device_time_total"].quantile(0.25)
        Q3 = sum_df["self_device_time_total"].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - k * IQR
        upper = Q3 + k * IQR
        out_range_idx = sum_df.index[
            (sum_df["self_device_time_total"] < lower)
            | (sum_df["self_device_time_total"] > upper)
        ].tolist()
    out_range_num = len(out_range_idx)

    indices = {idx for i in out_range_idx for idx in sum_df.iloc[i]["index"]}

    index_sublists = grouped_kernel_df["index"].head(warm_iter).tolist()
    indices_to_add = [idx for sublist in index_sublists for idx in sublist]
    indices.update(indices_to_add)
    indices.update(dropped_indexs)
    if int(os.environ.get("AITER_LOG_MORE", "0")):
        logger.info(f"abnormal data indices: {indices}")
        for i in indices:
            logger.info(f"abnormal data: {df.iloc[i]['self_device_time_total']}")
    return list(indices), out_range_num + warm_iter + num_iters - act_iters


def get_trace_perf(prof, num_iters, warm_iter=1):
    assert num_iters > 1
    num_iters -= warm_iter
    df = []
    cols = [
        "name",
        "self_cpu_time_total",
        "self_device_time_total",
        "device_type",
        "device_index",
    ]
    for el in prof.events():
        df.append([getattr(el, x, None) for x in cols])
    df = pd.DataFrame(df, columns=cols)
    ###remove abnormal data
    dropped_num = warm_iter
    dropped_indexs, dropped_num = post_process_data(
        df, num_iters + warm_iter, warm_iter
    )
    df = df.drop(dropped_indexs)
    iter_init = 0  # warm_iter dropped
    df["cnt"] = 1
    rets = []

    for name, d in df.groupby("name", sort=False):
        kernel_num_per_iter = iter_init
        if str(d["device_type"].iat[0]).split(".")[-1] != "CUDA":
            kernel_num_per_iter = 1
        r = d.iloc[kernel_num_per_iter:][
            ["cnt", "self_cpu_time_total", "self_device_time_total"]
        ].sum()
        if not r.empty:
            device_type = str(d["device_type"].iat[0]).split(".")[-1]
            r["name"] = name
            r["device_type"] = device_type
            r["device_index"] = str(d["device_index"].iat[0])
            if device_type == "CUDA":
                r["device_time_sum"] = r["self_device_time_total"]
                r["host_time_sum"] = 0
            else:
                r["host_time_sum"] = r["self_device_time_total"]
                r["device_time_sum"] = 0
            r["device_time_avg"] = (
                r["device_time_sum"] / r["cnt"] if r["cnt"] > 0 else 0
            )
        rets.append(r)
    df = pd.DataFrame(rets)
    cols = [
        "name",
        "cnt",
        "host_time_sum",
        "device_time_sum",
        "device_time_avg",
        "device_type",
        "device_index",
    ]
    cols = [el for el in cols if el in df.columns]
    df = df[(df.host_time_sum > 0) | (df.device_time_sum > 0)]

    timerList = [
        "host_time_sum",
        "device_time_sum",
    ]
    df = df[cols].sort_values(timerList, ignore_index=True)
    actual_iters = num_iters + warm_iter - dropped_num
    if df.empty:
        logger.info("no valida data after post process!")

    avg_name = "[avg us/iter]"
    for el in timerList:
        if el == "host_time_sum":
            df.at[avg_name, el] = df[el].sum() / num_iters
        else:
            df.at[avg_name, el] = df[el].sum() / actual_iters
    if int(os.environ.get("AITER_LOG_MORE", "0")):
        pd.set_option("display.expand_frame_repr", False)
        pd.set_option("display.float_format", "{:,.1f}".format)
        # ``name`` is the only potentially long text column in this profiler
        # table. Keep its full kernel symbol for downstream log parsers without
        # changing pandas' process-wide column-width setting.
        logger.info(df.to_string(max_colwidth=None))
    return df.at[avg_name, "device_time_sum"]


_CATASTROPHIC_REL_THRESHOLD = 0.5


def _relmag_catastrophic(actual_max_delta, b):
    """Relative-magnitude catastrophic heuristic.

    Triggers when ``max(|a - b|) > ref_abs_max * 0.5`` -- i.e. a single
    element diverges by more than half of the reference tensor's peak
    magnitude. Designed to catch real precision regressions in kernels that
    write plausible-looking but wrong values to specific positions (e.g.
    bpreshuffle precision drift, wrong scale/quant, half-broken pipeline).

    By contract, ``catastrophic_check=True`` is opt-in: the caller asserts
    the comparison is *position-sensitive* (no sort/ties permutation
    semantics). For position-insensitive data (sorted topk_ids, sort+gather
    weights with degenerate scores, byte-viewed fp4) this heuristic would
    misfire, so callers MUST NOT enable it there.

    For non-floating-point tensors this returns False -- there is no
    meaningful "magnitude" notion for integer indices/IDs. Callers who want
    a hard cap on integer deltas can still use explicit ``max_abs_delta``.
    """
    if not b.is_floating_point():
        return False
    ref_abs_max = max(b.abs().max().item(), 1.0)
    return actual_max_delta > ref_abs_max * _CATASTROPHIC_REL_THRESHOLD


def _check_catastrophic(actual_max_delta, a, b, max_abs_delta, catastrophic_check):
    """Decide whether a checkAllclose mismatch is "catastrophic" (fail-fast).

    Priority order (returns True at the first hit):

    1. Explicit ``max_abs_delta`` -- opt-in hard cap, takes precedence over
       the relative heuristic for callers that know the acceptable absolute
       magnitude.
    2. ``catastrophic_check=True`` -- enables NaN/Inf detection and the
       relative-magnitude heuristic (delta > ref_max * 0.5). NaN/Inf in
       either tensor is catastrophic (covers tuner NaN sentinel and
       numerically blown-up kernels). Do NOT enable on data that may
       legitimately contain NaN in padding regions.
    3. Otherwise: not catastrophic. The caller gets ``err_ratio`` back via
       the normal return value and decides what to do with it.

    ``torch.isfinite`` is safe on integer / byte tensors (returns all True),
    so this function works uniformly across dtypes.
    """
    if max_abs_delta is not None:
        return actual_max_delta > max_abs_delta
    if catastrophic_check:
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            return True
        return _relmag_catastrophic(actual_max_delta, b)
    return False


def _catastrophic_check_silent(a, b, max_abs_delta, catastrophic_check):
    """Same policy as ``_check_catastrophic`` but without an already-computed
    ``actual_max_delta``. Used by the not-printLog (tuner) fast path so we
    avoid materialising masked tensors when ``isclose`` already failed."""
    if max_abs_delta is not None:
        return (a - b).abs().max().item() > max_abs_delta
    if catastrophic_check:
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            return True
        return _relmag_catastrophic((a - b).abs().max().item(), b)
    return False


def checkAllclose(
    a,
    b,
    rtol=1e-2,
    atol=1e-2,
    tol_err_ratio=0.05,
    msg="",
    printNum=8,
    printLog=True,
    max_abs_delta=None,
    catastrophic_check=False,
    mask=None,
):
    isClose = torch.isclose(a, b, rtol=rtol, atol=atol)
    # mask (bool, broadcastable to a/b): True = compare, False = ignore.
    # Error ratio is taken over the checked elements only.
    if mask is not None:
        mask = mask.to(device=isClose.device, dtype=torch.bool).broadcast_to(
            isClose.shape
        )
        isClose = isClose | ~mask
        denom = int(mask.sum().item())
        if denom == 0:
            if printLog:
                logger.info(
                    f"{msg}[checkAllclose {atol=} {rtol=} "
                    f"\033[33mskipped: empty mask\033[0m]"
                )
            return 0
    else:
        denom = a.numel()

    if isClose.all():
        if printLog:
            logger.info(f"{msg}[checkAllclose {atol=} {rtol=} \033[32mpassed~\033[0m]")
        return 0
    else:
        try:
            mismatch = ~isClose
            num = int(mismatch.sum().item())
            printNum = min(printNum, num)
            percent = num / denom
            if not printLog:
                if percent >= tol_err_ratio:
                    return percent
                is_cat = _catastrophic_check_silent(
                    a, b, max_abs_delta, catastrophic_check
                )
                return 1.0 if is_cat else percent
            a_msked = a[mismatch]
            b_msked = b[mismatch]
            delta = (a_msked - b_msked).abs()
        except RuntimeError:
            a, b = a.to("cpu"), b.to("cpu")
            mismatch = ~isClose.to("cpu")
            num = int(mismatch.sum().item())
            printNum = min(printNum, num)
            percent = num / denom
            if not printLog:
                if percent >= tol_err_ratio:
                    return percent
                is_cat = _catastrophic_check_silent(
                    a, b, max_abs_delta, catastrophic_check
                )
                return 1.0 if is_cat else percent
            a_msked = a[mismatch]
            b_msked = b[mismatch]
            delta = (a_msked - b_msked).abs()

        actual_max_delta = delta.max().item()
        is_catastrophic = _check_catastrophic(
            actual_max_delta, a, b, max_abs_delta, catastrophic_check
        )

        # Real failures log at ERROR so they survive a WARNING-level logger (pytest);
        # a mismatch within tol_err_ratio is accepted, so it stays at INFO like passed~.
        report = (
            logger.error if is_catastrophic or percent > tol_err_ratio else logger.info
        )
        if is_catastrophic:
            report(
                f"""{msg}[checkAllclose {atol=} {rtol=} \033[31mcatastrophic!\033[0m] max abs delta {actual_max_delta:.4f}
    a    : {a.shape}
           {a_msked[:printNum]}
    b    : {b.shape}
           {b_msked[:printNum]}
    delta:
           {delta[:printNum]}"""
            )
        elif percent > tol_err_ratio:
            report(f"""{msg}[checkAllclose {atol=} {rtol=} \033[31mfailed!\033[0m]
    a    : {a.shape}
           {a_msked[:printNum]}
    b    : {b.shape}
           {b_msked[:printNum]}
    delta:
           {delta[:printNum]}""")
        else:
            report(
                f"""{msg}[checkAllclose {atol=} {rtol=} \033[33mwarning!\033[0m] a and b results are not all close"""
            )
        report(
            f"-->max abs delta:{delta.max()}, delta details: {percent:.1%} ({num} of {denom}) elements"
        )
        if is_catastrophic:
            raise AssertionError(
                f"{msg}catastrophic error: max abs delta {actual_max_delta:.4f}, "
                f"{percent:.1%} ({num} of {denom}) elements mismatch"
            )
        return percent


def assertAllclose(a, b, rtol=1e-2, atol=1e-2, tol_err_ratio=0.05, msg="", **kwargs):
    """checkAllclose only logs and returns the mismatch ratio; this variant fails
    the test when the mismatch ratio exceeds tol_err_ratio, i.e. exactly the
    cases checkAllclose already reports as failed."""
    # Own the separator so no caller has to pad msg; checkAllclose interpolates it too.
    prefix = f"{msg.strip()} " if msg.strip() else ""
    ratio = checkAllclose(
        a, b, rtol=rtol, atol=atol, tol_err_ratio=tol_err_ratio, msg=prefix, **kwargs
    )
    assert (
        ratio <= tol_err_ratio
    ), f"{prefix}{ratio:.3%} of elements exceed atol={atol} rtol={rtol}"
    return ratio


COS_DIFF_THRESHOLD = 1e-1


def _all_finite(tensor: torch.Tensor) -> bool:
    return bool(torch.isfinite(tensor).all().item())


_E2M1_MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_LUT = _E2M1_MAG + tuple(-v for v in _E2M1_MAG)


def _to_f64_flat(t):
    """Flatten to float64, unpacking fp4x2 by hand.

    ``fp4x2.double()`` faults the queue (HIP unspecified launch failure), and
    viewing it as uint8 would compare two packed e2m1 codes as one byte value,
    so decode the nibbles into their represented values instead.
    """
    if t.dtype == dtypes.fp4x2:
        b = t.reshape(-1).view(torch.uint8)
        lut = torch.tensor(_E2M1_LUT, device=b.device, dtype=torch.float64)
        return torch.stack(
            [lut[(b & 0xF).long()], lut[((b >> 4) & 0xF).long()]], dim=-1
        ).flatten()
    return t.double().flatten()


def cosine_diff_compare(ref, res, msg="", printLog=True):

    x = _to_f64_flat(ref)
    y = _to_f64_flat(res)
    # Keep the reduction and ratio on the accelerator. Only the final scalar is
    # copied to the host, where Python needs it for immediate fail-fast control.
    cos_diff = (
        1 - 2 * (x * y).sum() / torch.clamp((x * x + y * y).sum(), min=1e-12)
    ).item()
    if printLog:
        if cos_diff < COS_DIFF_THRESHOLD:
            logger.info(f"{msg}[cosine_diff={cos_diff:.6f} \033[32mpassed~\033[0m]")
        else:
            logger.info(f"{msg}[cosine_diff={cos_diff:.6f} \033[31mfailed!\033[0m]")
    # return real cos_diff (no flooring to 0) so small errors stay visible, not hidden
    return cos_diff


def limit_cosine_diff_compare(ref, res, msg="", printLog=True):
    # A tiny swiglu_limit makes correct outputs tiny or all zero, which the
    # 1e-12 floor in cosine_diff_compare rejects, so normalize first.
    x = _to_f64_flat(ref)
    y = _to_f64_flat(res)
    scale = torch.maximum(x.abs().max(), y.abs().max())
    if scale.item() == 0:
        return 0.0
    return cosine_diff_compare(x / scale, y / scale, msg, printLog)


def tensor_compare_diagnostics(
    ref, res, rtol=1e-2, atol=1e-2, max_items=3, sample_elements=4096
):
    """Return a compact, log-safe summary for run_config mismatches."""
    try:
        with torch.no_grad():
            ref_flat = ref.detach().flatten()
            res_flat = res.detach().flatten()
            ref_numel = ref_flat.numel()
            res_numel = res_flat.numel()
            total = min(ref_numel, res_numel)
            max_items = max(0, int(max_items))
            sample_limit = max(0, int(sample_elements))
            sample_count = min(total, sample_limit)
            examples = []

            parts = [
                f"shape=out{tuple(res.shape)},ref{tuple(ref.shape)}",
                f"dtype=out={res.dtype},ref={ref.dtype}",
                f"numel=out={res_numel},ref={ref_numel}",
            ]
            if tuple(res.shape) != tuple(ref.shape):
                parts.append("shape_mismatch=True")
            if res_numel != ref_numel:
                parts.append("numel_mismatch=True")

            if sample_count:
                if sample_count == 1:
                    sample_idx_cpu = torch.zeros(1, device="cpu", dtype=torch.long)
                else:
                    sample_idx_cpu = torch.arange(
                        sample_count, device="cpu", dtype=torch.long
                    )
                    sample_idx_cpu = sample_idx_cpu * (total - 1) // (sample_count - 1)

                ref_idx = (
                    sample_idx_cpu
                    if ref_flat.device.type == "cpu"
                    else sample_idx_cpu.to(ref_flat.device)
                )
                res_idx = (
                    sample_idx_cpu
                    if res_flat.device.type == "cpu"
                    else sample_idx_cpu.to(res_flat.device)
                )
                ref_f = ref_flat[ref_idx].to(device="cpu", dtype=torch.float32)
                res_f = res_flat[res_idx].to(device="cpu", dtype=torch.float32)
                delta = (res_f - ref_f).abs()
                close = torch.isclose(res_f, ref_f, rtol=rtol, atol=atol)
                mismatch = ~close

                sample_mismatch = int(mismatch.sum().item())
                finite_delta = delta[torch.isfinite(delta)]
                max_abs = float(delta.max().item())
                mean_abs = (
                    float(finite_delta.mean().item())
                    if finite_delta.numel()
                    else float("nan")
                )
                out_norm = float(torch.linalg.vector_norm(res_f).item())
                ref_norm = float(torch.linalg.vector_norm(ref_f).item())
                nonfinite = int(
                    (
                        torch.logical_not(torch.isfinite(ref_f))
                        | torch.logical_not(torch.isfinite(res_f))
                    )
                    .sum()
                    .item()
                )
                parts.extend(
                    [
                        f"sampled={sample_count}/{total}",
                        f"mismatch={sample_mismatch}/{sample_count}",
                        f"max_abs={max_abs:.6g}",
                        f"mean_abs={mean_abs:.6g}",
                        f"out_norm={out_norm:.6g}",
                        f"ref_norm={ref_norm:.6g}",
                    ]
                )
                if nonfinite:
                    parts.append(f"nonfinite={nonfinite}/{sample_count}")

                if sample_mismatch > 0 and max_items > 0:
                    positions = torch.nonzero(mismatch, as_tuple=False).flatten()
                    for pos in positions[:max_items].tolist():
                        src_idx = int(sample_idx_cpu[pos].item())
                        examples.append(
                            (
                                src_idx,
                                float(res_f[pos].item()),
                                float(ref_f[pos].item()),
                                float(delta[pos].item()),
                            )
                        )
            else:
                parts.append(f"sampled=0/{total}")

        if examples:
            example_text = []
            for idx, out_value, ref_value, abs_value in examples:
                example_text.append(
                    f"{idx}:out={out_value:.6g},"
                    f"ref={ref_value:.6g},"
                    f"abs={abs_value:.6g}"
                )
            parts.append("top=[" + "; ".join(example_text) + "]")
        return ", ".join(parts)
    except Exception as exc:  # noqa: BLE001
        return f"diagnostic_error={type(exc).__name__}:{exc}"


def tensor_dump(x: torch.Tensor, name: str, dir="./"):
    x_cpu = x.cpu().view(torch.uint8)
    filename = f"{dir}/{name}.bin"
    x_cpu.numpy().tofile(filename)
    logger.info(f"saving {filename} {x.shape}, {x.dtype}")

    with open(f"{dir}/{name}.meta", "w") as f:
        f.writelines([f"{el}\n" for el in [x.shape, x.dtype]])


def tensor_load(filename: str):
    DWs = np.fromfile(filename, dtype=np.uint32)
    metafile = ".".join(filename.split(".")[:-1]) + ".meta"
    with open(metafile) as fh:
        shape, dtype = [eval(line.strip()) for line in fh]
    return torch.tensor(DWs).view(dtype).view(shape)
