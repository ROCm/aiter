# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
import gc
import math
import multiprocessing as mp
import os
import time
from contextlib import contextmanager, suppress
from functools import partial
from multiprocessing import TimeoutError as MPTimeoutError
from queue import Empty
from typing import Any, NamedTuple

import psutil
import torch

from aiter import dtypes, logger
from aiter.jit.core import observe_jit_build
from aiter.test_common import checkAllclose
from aiter.utility.tune_result import TuneResult
from aiter_worker_limits import configure_worker_subprocesses

_TASK_START_TIMES = None
_TASK_PIDS = None
# Native JIT builds do not consume the execution timeout, but a build (or wait
# for a peer's build) still running after this many seconds is presumed stuck:
# a hung compiler, or a live peer that never releases the build lock. 0 disables.
AITER_TUNE_BUILD_TIMEOUT = int(os.getenv("AITER_TUNE_BUILD_TIMEOUT", "7200"))
# rocprofiler-sdk exports these (setenv, so os.environ doesn't see them) when this
# process initializes the GPU runtime. Spawned workers inherit them, and then the
# torch profiler there records no GPU kernels, so every candidate times as 0 us.
_ROCPROFILER_ENV = ("ROCPROFILER_REGISTER_LIBRARY", "HSA_TOOLS_ROCPROFILER_V1_TOOLS")


def clear_inherited_rocprofiler_env():
    """Call before starting worker processes that run the torch profiler."""
    for name in _ROCPROFILER_ENV:
        os.environ.pop(name, None)
        os.unsetenv(name)


def _new_pool(parallel_num, task_start_times, task_pids):
    clear_inherited_rocprofiler_env()
    return mp.Pool(
        processes=parallel_num,
        initializer=_init_task_start_times,
        initargs=(task_start_times, task_pids),
    )


class GpuContextLost(RuntimeError):
    """Raised by a worker whose GPU context a candidate broke, whatever the
    original exception type, so the parent restarts the pool."""


def _is_mapping_error(exc: BaseException) -> bool:
    return isinstance(exc, KeyError)


def _is_accelerator_error(exc: BaseException) -> bool:
    # Parent side: by type only. The pickled exception carries no context.
    return type(exc).__name__ in ("AcceleratorError", "GpuContextLost")


def _raise_if_gpu_fault(exc: BaseException):
    """Worker side: raise GpuContextLost if ``exc`` left the GPU context
    unusable, i.e. it is an AcceleratorError or a synchronize now fails."""
    if isinstance(exc, GpuContextLost):
        raise exc
    if type(exc).__name__ == "AcceleratorError":
        raise GpuContextLost(_candidate_failure_detail(exc)) from exc
    if not torch.cuda.is_initialized():
        return
    try:
        torch.cuda.synchronize()
    except Exception as error:
        raise GpuContextLost(_candidate_failure_detail(exc)) from error


def _init_task_start_times(task_start_times, task_pids=None):
    global _TASK_START_TIMES, _TASK_PIDS
    configure_worker_subprocesses()
    _TASK_START_TIMES = task_start_times
    _TASK_PIDS = task_pids
    if os.name == "posix":
        # Keep compiler descendants addressable after their worker exits.
        # Each task publishes this session/process-group leader in task_pids.
        os.setsid()


@contextmanager
def _pause_timeout_for_build(task_index):
    started_at = _TASK_START_TIMES[task_index]
    if started_at <= 0:
        # A nested build is already covered by the outer build's interval.
        yield
        return
    build_started_at = time.monotonic()
    # One shared slot publishes the phase to the parent: zero is
    # queued, negative is building, positive is the execution clock's origin.
    # Do not hold an interprocess lock that a killed worker could abandon.
    _TASK_START_TIMES[task_index] = -build_started_at
    try:
        yield
    finally:
        # Shift the origin instead of resetting it: execution before this
        # build still counts, including across multiple builds in a group.
        _TASK_START_TIMES[task_index] = started_at + (
            time.monotonic() - build_started_at
        )


def _run_with_start_tracking(task_index, func, args):
    if _TASK_START_TIMES is None:
        raise RuntimeError("Task start-time storage is not initialized")
    if _TASK_PIDS is not None:
        _TASK_PIDS[task_index] = os.getpid()
    _TASK_START_TIMES[task_index] = time.monotonic()
    with observe_jit_build(partial(_pause_timeout_for_build, task_index)):
        return func(*args)


def _task_worker_exited(task_pids, task_index):
    """True once the worker that started this task is gone. A worker killed by a
    GPU memory fault never returns a result, so waiting on it only ends at the
    task timeout (or never, without one)."""
    pid = task_pids[task_index]
    if pid == 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


def _elapsed_since_task_start(task_start_times, task_index, now=None):
    started_at = task_start_times[task_index]
    if started_at <= 0:
        return None
    current_time = time.monotonic() if now is None else now
    return current_time - started_at


def _elapsed_since_build_start(task_start_times, task_index, now=None):
    started_at = task_start_times[task_index]
    if started_at >= 0:
        return None
    current_time = time.monotonic() if now is None else now
    # A building task's slot holds the negated build start.
    return current_time + started_at


def _kill_worker_sessions(sessions, timeout=5.0):
    """Drain reaped workers' sessions before reusing their build directories."""
    deadline = time.monotonic() + timeout
    was_empty = False
    while sessions:
        live = []
        for proc in psutil.process_iter():
            with suppress(ProcessLookupError, psutil.NoSuchProcess):
                if os.getsid(proc.pid) not in sessions:
                    continue
                # An orphan may remain a zombie until init reaps it.
                if proc.status() == psutil.STATUS_ZOMBIE:
                    continue
                live.append(proc.pid)
                # Kill spawners as well as compilers. Process.kill checks PID
                # reuse and works across Ninja's separate process groups.
                proc.kill()
        # A launcher can exit between the PID snapshot and getsid(), leaving
        # only its newly forked child. Confirm an empty scan with a fresh one.
        if not live and was_empty:
            return
        was_empty = not live
        # SIGKILL is asynchronous. A spawner can also fork after process_iter
        # took its snapshot, so waiting for just the known PIDs is insufficient.
        if live and time.monotonic() >= deadline:
            raise RuntimeError(
                "Cannot safely reuse JIT build directories: "
                f"worker session processes still alive after {timeout}s: {live}"
            )
        if live:
            time.sleep(0.01)


def _terminate_pool(pool, task_pids):
    """Stop all workers and their compilers before any task is resubmitted.

    Let Pool stop its handlers and reap its workers first: killing workers
    ourselves can race its replacement thread or abandon its queue locks.
    POSIX worker sessions keep even orphaned compiler processes reachable.
    """
    children = []
    if os.name != "posix":
        for worker in pool._pool:
            with suppress(psutil.NoSuchProcess):
                children.extend(psutil.Process(worker.pid).children(recursive=True))
    pool.terminate()
    pool.join()
    if os.name == "posix":
        # Read after termination: a worker can start another queued task while
        # the pool is shutting down. Workers call setsid(), so each tracked PID
        # is a session ID. Ninja gives each compile its own process group inside
        # that session. Skip a reaped worker's PID if it has been reused.
        dead = {pid for pid in set(task_pids) - {0} if not psutil.pid_exists(pid)}
        _kill_worker_sessions(dead)
    else:
        for child in children:
            with suppress(psutil.NoSuchProcess):
                child.kill()


def _reset_task_start_times(task_start_times, task_indices, task_pids=None):
    """Mark tasks as queued again, so a resubmit is not judged against the
    timestamp (or worker) its previous attempt left behind."""
    for k in task_indices:
        task_start_times[k] = 0
        if task_pids is not None:
            task_pids[k] = 0


def _merge_error_ratio(current, observed):
    if not math.isfinite(observed):
        return 1.0
    return max(current, observed)


def _candidate_failure_status(exc: BaseException) -> str:
    # Labels a failure only; kernels signal unsupported via RuntimeError text.
    message = str(exc).lower()
    if isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in message:
        return "oom_runtime"
    if isinstance(exc, (ValueError, NotImplementedError)) or any(
        marker in message
        for marker in ("not support", "unsupported", "invalid argument", "rejected")
    ):
        return "unsupported"
    if isinstance(exc, TimeoutError):
        return "timeout"
    return "crash"


def _candidate_failure_detail(exc: BaseException, limit: int = 300) -> str:
    """Exception class and one-line message for the candidate journal."""
    message = " ".join(str(exc).split())
    if len(message) > limit:
        message = message[: limit - 3] + "..."
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


class _Candidate(NamedTuple):
    """One candidate's outcome inside mp_tuner. Callers get a ``TuneResult``
    and, with ``return_status``, a separate ``(status, detail)``."""

    info: Any
    us: float
    err_ratio: float
    status: str
    detail: str = ""
    watts: float = float("nan")


def _format_worker_result(
    info, us, max_err_ratio, status, detail="", watts=float("nan")
):
    return _Candidate(info, us, round(max_err_ratio, 4), status, detail, watts)


def _failed_result(task, status, detail):
    info = task[0] if len(task) > 0 else "unknown"
    return _format_worker_result(info, float("inf"), 1.0, status, detail)


# A group whose resubmissions keep faulting before measuring anything (e.g. its
# reference itself faults) stops being resubmitted after this many faults.
_MAX_FAULTS_WITHOUT_PROGRESS = 5


def _info_key(info):
    try:
        hash(info)
    except TypeError:
        return repr(info)
    return info


def _measured_prefix(pending, measured):
    """Split a group's pending candidates into the results already measured,
    in order, and the candidates still to run. ``measured`` maps
    ``_info_key(info)`` to a result."""
    n = 0
    while (
        n < len(pending)
        and len(pending[n]) > 0
        and _info_key(pending[n][0]) in measured
    ):
        n += 1
    return [measured[_info_key(task[0])] for task in pending[:n]], pending[n:]


def _split_after_fault(pending, measured, status, detail):
    """Results of a group stopped by a fault: what it measured, then the
    candidate that was running (the first unmeasured one) failed with
    ``status``, and the candidates still to run."""
    done, rest = _measured_prefix(pending, measured)
    if rest:
        done.append(_failed_result(rest[0], status, detail))
        rest = rest[1:]
    return done, rest


def worker(
    gpu_id,
    info,
    func,
    args,
    kwargs,
    ref=None,
    rtol=1e-2,
    atol=1e-2,
    printLog=False,
    tol_err_ratio=0.05,
    compare_fn=None,
    max_abs_delta=None,
    output_keys=None,
    _arg_key_list=None,
    catastrophic_check=True,
    policy=None,
):
    from aiter.test_common import perftest_cold_fallback, run_perftest
    from aiter.utility.selection_policy import LATENCY

    policy = LATENCY if policy is None else policy

    pid = mp.current_process().pid
    device = torch.device(f"cuda:{gpu_id}")
    max_err_ratio = 0.0
    watts = float("nan")
    res = None
    status = "ok"
    detail = ""
    try:
        torch.cuda.set_device(device)
        args = [el.to(device) if isinstance(el, torch.Tensor) else el for el in args]
        if output_keys is not None and _arg_key_list is not None:
            for key in output_keys:
                if key in _arg_key_list:
                    idx = _arg_key_list.index(key)
                    if idx < len(args) and isinstance(args[idx], torch.Tensor):
                        # Fill output with NaN before run_perftest so that
                        # warmup runs with this initial state.  If the kernel
                        # does not fully write the output, NaN values survive
                        # through warmup/iters and will be caught by
                        # checkAllclose.
                        args[idx].fill_(float("nan"))
        torch.cuda.synchronize()
        res = None
        us = float("inf")
        try:
            res, us = run_perftest(func, *args, **kwargs)
            us = round(us, 4)

        except (RuntimeError, ValueError) as e:
            _raise_if_gpu_fault(e)
            print(f"run gpu func warning: info:{info}\t {e}", flush=True)
            us = -1  # not support or error
            max_err_ratio = 1.0
            status = _candidate_failure_status(e)
            detail = _candidate_failure_detail(e)
        max_retries = 3
        retry_count = 0

        while us == 0 and retry_count < max_retries:
            print(f"!!!! us = 0, try {retry_count + 1} run")
            res, us = run_perftest(func, *args, **kwargs)
            retry_count += 1
        if us == 0:
            print(
                f"Warning: try run {max_retries} times, but still get 0! "
                "Marking the measurement as failed."
            )
            us = -1
            max_err_ratio = 1.0
            status = "zero_time"
            detail = f"timed 0 us in {max_retries + 1} runs"
        if status == "ok" and perftest_cold_fallback():
            status, detail = "ok_warm", perftest_cold_fallback()
        torch.cuda.synchronize()
        if us == -1 or res is None:
            return _format_worker_result(info, us, max_err_ratio, status, detail)
        if ref is not None:
            if isinstance(ref, torch.Tensor):
                ref = [ref]
            if isinstance(res, torch.Tensor):
                res = [res]
            ref = [
                (
                    el.to(device)
                    if isinstance(el, torch.Tensor) and el.device != device
                    else el
                )
                for el in ref
            ]
            for i in range(len(ref)):
                if isinstance(ref[i], torch.Tensor):
                    # Skip generic reshape when a custom compare_fn is given: it
                    # handles shape/dtype itself (e.g. v2 stage1 compares fp4-packed
                    # uint8 res against unpacked bf16 ref -- different numel by design).
                    if compare_fn is None and res[i].shape != ref[i].shape:
                        res[i] = res[i].view(-1)[: ref[i].numel()].view(ref[i].shape)
                    if compare_fn is not None:
                        err_ratio = compare_fn(
                            ref[i],
                            res[i],
                            msg=f"info:{info} res[{i}] ",
                            printLog=printLog,
                        )
                    else:
                        if ref[i].dtype.itemsize == 1:
                            ref[i] = ref[i].view(torch.uint8).to(dtypes.fp32)
                            res[i] = res[i].view(torch.uint8).to(dtypes.fp32)
                        err_ratio = checkAllclose(
                            ref[i],
                            res[i],
                            atol=atol,
                            rtol=rtol,
                            tol_err_ratio=tol_err_ratio,
                            printLog=printLog,
                            msg=f"info:{info} res[{i}] ",
                            max_abs_delta=max_abs_delta,
                            catastrophic_check=catastrophic_check,
                        )
                    max_err_ratio = _merge_error_ratio(max_err_ratio, err_ratio)
            if max_err_ratio > tol_err_ratio:
                status = "mismatch"
    except RuntimeError as e:
        _raise_if_gpu_fault(e)
        if "CUDA" in str(e) or "HIP" in str(e) or "out of memory" in str(e).lower():
            if printLog:
                print(f"GPU Runtime Error in process:{pid} info:{info}: {e}")
            # Try to recover GPU state
            try:
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            except Exception as e:  # noqa: BLE001  blanket catch is intentional here
                if printLog:
                    print(f"Error in process:{pid} info:{info}: {e}")
        else:
            print(f"Runtime Error in process:{pid} info:{info}: {e}")
        us = -1  # float("inf")
        max_err_ratio = 1.0
        status = _candidate_failure_status(e)
        detail = _candidate_failure_detail(e)
    except TimeoutError as e:
        if printLog:
            print(f"Timeout in process:{pid} info:{info}: {e}")
        us = float("inf")
        max_err_ratio = 1.0
        status = "timeout"
        detail = _candidate_failure_detail(e)
    except Exception as e:  # noqa: BLE001
        _raise_if_gpu_fault(e)
        if printLog:
            print(f"Unexpected Error in process:{pid} info:{info}: {e}")
            import traceback

            traceback.print_exc()
        us = -1  # float("inf")
        max_err_ratio = 1.0
        status = _candidate_failure_status(e)
        detail = _candidate_failure_detail(e)

    if us not in (-1, 0) and us != float("inf") and res is not None:
        watts = policy.measure_timed(
            func, args, kwargs, device_index=gpu_id, kernel_us=us
        )

    return _format_worker_result(info, us, max_err_ratio, status, detail, watts)


def work_group(
    GPUIDMap,
    fast_mode,
    err_ratio,
    in_data,
    tasks,
    verbose=False,
    policy=None,
    progress_queue=None,
):
    """Work group that processes a batch of related tasks."""
    shape_grouped = isinstance(tasks, list)
    group_task = tasks if shape_grouped else [tasks]
    kernels_num, (input_data) = in_data
    expected_tasks = kernels_num if shape_grouped else 1
    if len(group_task) != expected_tasks:
        raise ValueError(
            f"work group declares {kernels_num} kernels but contains "
            f"{len(group_task)} tasks"
        )
    (
        info,
        gen_data,
        gen_args,
        func,
        args,
        kwargs,
        ref_func,
        ref_args,
        ref_kwargs,
        ref,
        *rest,
    ) = group_task[0]
    pid = mp.current_process().pid
    gpuID = GPUIDMap[pid]
    device = torch.device(f"cuda:{gpuID}")
    torch.cuda.set_device(device)
    assert ref_func is not None or ref is not None or fast_mode != 0
    # ref=None & ref_func=None & fast_mode=1: fast tune, not compare results, do not postprocess,return all results
    # ref=None & fast_mode=0: ref_func should be given and return best result
    # (ref!=None | ref_func!=None) & fast_mode=1: compare results and return all results, but do not postprocess
    # (ref!=None | ref_func!=None) & fast_mode=0: return best result, postprocess
    data = None
    data_key = None
    cached_ref = ref
    cached_ref_key = None

    def make_data_key(cur_gen_data, cur_gen_args):
        def normalize(arg):
            if isinstance(arg, torch.Tensor):
                return ("tensor", arg.data_ptr(), tuple(arg.shape), str(arg.dtype))
            if isinstance(arg, (tuple, list)):
                return tuple(normalize(el) for el in arg)
            if isinstance(arg, dict):
                return tuple(
                    sorted((key, normalize(value)) for key, value in arg.items())
                )
            return arg

        return (id(cur_gen_data), normalize(cur_gen_args))

    def ensure_data(cur_gen_data, cur_gen_args):
        nonlocal data, data_key, cached_ref_key
        cur_data_key = make_data_key(cur_gen_data, cur_gen_args)
        if cur_data_key != data_key:
            data = (
                cur_gen_data(*cur_gen_args, device=device)
                if not input_data and cur_gen_data is not None
                else input_data
            )
            data_key = cur_data_key
            cached_ref_key = None
        return data

    rets = []

    def record(ret):
        rets.append(ret)
        if progress_queue is not None:
            progress_queue.put(ret)

    try:
        solutions = 1 if not shape_grouped else kernels_num
        for i in range(solutions):
            (
                info,
                gen_data,
                gen_args,
                func,
                args,
                kwargs,
                ref_func,
                ref_args,
                ref_kwargs,
                ref_noused,
                *rest,
            ) = group_task[i]
            try:
                # either gen_data func or inpur data
                data = ensure_data(gen_data, gen_args)

                new_args = (
                    (tuple(data[k] for k in args[0]) + tuple(args[1:]))
                    if gen_data is not None
                    else args
                )

                if ref_noused is not None:
                    ref = ref_noused
                else:
                    ref = cached_ref
                    _cur_key = (id(ref_func), ref_args, data_key)
                    if (
                        ref is None
                        and not fast_mode
                        or (ref_func is not None and fast_mode)
                    ) and _cur_key != cached_ref_key:
                        ref_data_keys_i, *rest_i = ref_args
                        updated = tuple(data[k] for k in ref_data_keys_i) + tuple(
                            rest_i
                        )
                        ref = ref_func(*updated, **ref_kwargs)
                        torch.cuda.synchronize()
                        cached_ref = ref
                        cached_ref_key = _cur_key
            except Exception as e:  # noqa: BLE001 - a fault is re-raised below
                import traceback

                _raise_if_gpu_fault(e)
                print(f"Critical error in work_group: {e!r}")
                traceback.print_exc()
                status = (
                    "oom_preflight"
                    if isinstance(e, torch.cuda.OutOfMemoryError)
                    or "out of memory" in str(e).lower()
                    else "crash"
                )
                detail = f"failed before launch: {_candidate_failure_detail(e)}"
                record(_failed_result(group_task[i], status, detail))
                continue

            # Extract rtol, atol from rest if available, otherwise use defaults.
            # Optional rest[2]: custom compare callable (e.g. cosine diff for a8w4).
            # Optional rest[3]: explicit max_abs_delta for catastrophic error detection.
            # Optional rest[4]: output_keys -- names of output tensors to NaN-init.
            rtol = rest[0] if len(rest) > 0 else 1e-2
            atol = rest[1] if len(rest) > 1 else 1e-2
            compare_fn = rest[2] if len(rest) > 2 and callable(rest[2]) else None
            max_abs_delta = rest[3] if len(rest) > 3 else None
            output_keys = (
                rest[4]
                if len(rest) > 4 and isinstance(rest[4], (list, tuple))
                else None
            )
            arg_key_list = list(args[0]) if gen_data is not None else None

            work_args = (
                gpuID,
                info,
                func,
                new_args,
                kwargs,
                ref,
                rtol,
                atol,
                verbose,
                err_ratio,
                compare_fn,
                max_abs_delta,
                output_keys,
                arg_key_list,
                True,
                policy,
            )

            # Run worker with explicit GPU ID
            record(worker(*work_args))
        return rets
    finally:
        data = None
        cached_ref = None
        ref = None
        # Per call this costs ~120 ms, so only a shape group pays it; an
        # ungrouped candidate's fault restarts the pool anyway.
        if shape_grouped:
            gc.collect()
            try:
                torch.cuda.empty_cache()
            except Exception as error:  # noqa: BLE001 - cleanup is best-effort
                logger.debug("cache cleanup after a faulted context failed: %s", error)


def get_pid(delay=3):
    if delay:
        time.sleep(delay)
    return mp.current_process().pid


def mp_tuner(
    tasks,
    in_datas,
    mp_num=0,
    fast_mode=False,
    shape_grouped=False,
    err_ratio=0.05,
    timeout=None,
    verbose=False,  # print verbose log
    policy=None,
    final_timing=None,
    return_status=False,
    build_timeout=AITER_TUNE_BUILD_TIMEOUT,
):
    """Multi-process tuner with one long-lived worker per selected GPU.

    Shape-grouped callers reuse one input/reference allocation for every
    candidate of a shape. GPU faults and hangs trigger a full pool restart;
    each group releases its tensors and allocator cache before the worker takes
    another shape.

    Args:
        tasks: List of tuning tasks
        in_datas: Input data for tasks
        mp_num: Number of parallel processes (0 = use all GPUs)
        fast_mode: Skip result comparison if True
        shape_grouped: Group tasks by shape
        err_ratio: Error tolerance ratio
        timeout: Execution timeout in seconds for each task group (None = no
            timeout). Native AITER JIT builds, including build-lock waits, do
            not consume this budget. Kernel warmup and execution still do.
        verbose: Print per-task progress and pool restarts
        policy: SelectionPolicy for the run; None uses the one the tuner activated
        final_timing: whether these times pick the winner (default: not fast_mode).
            Only a final timing pass is power-sampled.
        return_status: Also return each candidate's status and detail
        build_timeout: Limit in seconds on one native JIT build, including the
            wait for a peer's build (None or 0 = no limit). A build that
            exceeds it fails its candidate, and its worker and compiler
            processes are killed. Defaults to AITER_TUNE_BUILD_TIMEOUT.

    A candidate that faults the GPU, kills its worker or hangs fails alone: the
    pool restarts and the group's remaining candidates are resubmitted, keeping
    what it had already measured.

    Returns:
        One ``TuneResult`` per candidate, in task order: (info, latency,
        error_ratio), with ``.watts`` when the power policy measured it, NaN
        otherwise. With return_status, ``(results, statuses)``: statuses holds
        one (status, detail) per result, in the same order, where status is
        one of ok, ok_warm (timed, but the cold setup did not fit in free
        memory, so its inputs may have come from cache), mismatch,
        unsupported, crash, timeout, zero_time,
        oom_runtime, oom_preflight (outside a candidate's run, e.g. generating
        inputs) or not_run (never run: its group kept faulting before
        measuring anything).
    """
    from aiter.utility.selection_policy import LATENCY, active_policy

    gpu_num = torch.cuda.device_count()
    if gpu_num < 1:
        raise RuntimeError("mp_tuner requires at least one visible GPU")
    mp.set_start_method("spawn", force=True)
    if policy is None:
        policy = active_policy()
    if final_timing is None:
        # fast_mode is the hipblaslt latency screen. The MoE tuner also sets it,
        # and passes final_timing because that call is its only timing pass.
        final_timing = not fast_mode
    if not final_timing:
        policy = LATENCY
    mp_num = gpu_num if mp_num < 1 or mp_num > gpu_num else mp_num
    if policy.measures_power and mp_num > 1:
        from aiter.utility.package_power import shared_power_override_rejected

        rejected = shared_power_override_rejected()
        if rejected:
            raise ValueError(rejected)
    parallel_num = mp_num
    start_idx = 0
    if not tasks:
        return ([], []) if return_status else []
    if mp_num == 1 and fast_mode == 0:
        shape_grouped = True
    # time.sleep(2)
    task_group = []
    # dispatch per shape to one pid
    if shape_grouped:
        from collections import OrderedDict

        info_key_groups = OrderedDict()
        for task in tasks:
            info_keys = task[0][0] if task and len(task) > 0 else None
            if info_keys not in info_key_groups:
                info_key_groups[info_keys] = []
            info_key_groups[info_keys].append(task)

        task_group = list(info_key_groups.values())
        print(
            f"[Task Grouping] Grouped {len(tasks)} tasks into {len(task_group)} groups by info_keys"
        )

        # in_datas has one entry per shape from the tuner, in task order; a
        # shape without candidates has an entry (count 0) but no group.
        in_datas = [data for data in in_datas if data[0] > 0]
        assert len(task_group) == len(
            in_datas
        ), f"shape_grouped: group count ({len(task_group)}) != in_datas count ({len(in_datas)})"
        ref_data_index = list(range(len(task_group)))
    else:
        task_group = tasks
        import numpy as np

        cumulative = np.cumsum([size for size, _ in in_datas])
        ref_data_index = np.searchsorted(
            cumulative, np.arange(len(task_group)), side="right"
        )

    print(f"Distributing {len(task_group)} task groups across {mp_num} GPUs")

    # Per-candidate results, so a faulted group resumes after what it measured.
    # Under spawn the manager process re-imports the tuner script (~1 GB), so
    # start it only when a group holds more than one candidate.
    grouped = any(isinstance(g, list) and len(g) > 1 for g in task_group)
    manager = mp.Manager() if grouped else None
    progress_queue = manager.Queue() if grouped else None
    progress_results = {}
    pending = {
        k: list(group) if isinstance(group, list) else [group]
        for k, group in enumerate(task_group)
    }
    settled = {k: [] for k in pending}
    barren_faults = dict.fromkeys(pending, 0)

    def drain_progress():
        while progress_queue is not None:
            try:
                result = progress_queue.get_nowait()
            except Empty:
                return
            progress_results[_info_key(result[0])] = result

    def settle_measured(k):
        """Move what group k measured out of its pending candidates; True once
        nothing is left to run."""
        drain_progress()
        done, pending[k] = _measured_prefix(pending[k], progress_results)
        settled[k].extend(done)
        if not pending[k]:
            result_dict[k] = settled[k]
        return not pending[k]

    def settle_fault(k, status, detail):
        """Fail the candidate group k was running when it faulted; True once
        nothing is left to resubmit."""
        drain_progress()
        done, rest = _split_after_fault(pending[k], progress_results, status, detail)
        barren_faults[k] = barren_faults[k] + 1 if len(done) <= 1 else 0
        if rest and barren_faults[k] >= _MAX_FAULTS_WITHOUT_PROGRESS:
            reason = (
                f"not run: the group faulted {barren_faults[k]} times in a row "
                f"before measuring anything (last: {status})"
            )
            done += [_failed_result(t, "not_run", reason) for t in rest]
            rest = []
        settled[k].extend(done)
        pending[k] = rest
        if not rest:
            result_dict[k] = settled[k]
        return not rest

    # Helper function to submit tasks to pool
    def submit_tasks(pool, gpu_map, task_indices):
        """Submit tasks to the pool and return async results as a dict"""
        task_indices = list(task_indices)
        _reset_task_start_times(task_start_times, task_indices, task_pids)
        return {
            k: pool.apply_async(
                _run_with_start_tracking,
                args=(
                    k,
                    work_group,
                    (
                        gpu_map,
                        fast_mode,
                        err_ratio,
                        (
                            (len(pending[k]), in_datas[ref_data_index[k]][1])
                            if isinstance(task_group[k], list)
                            else in_datas[ref_data_index[k]]
                        ),
                        (
                            pending[k]
                            if isinstance(task_group[k], list)
                            else task_group[k]
                        ),
                        verbose,
                        policy,
                        progress_queue,
                    ),
                ),
            )
            for k in task_indices
        }

    # Create initial pool and submit all tasks
    task_start_times = mp.RawArray("d", len(task_group))
    task_pids = mp.RawArray("i", len(task_group))
    pool = _new_pool(parallel_num, task_start_times, task_pids)
    pid_delay = 0 if mp_num == 1 else 3
    pids = [
        pool.apply_async(get_pid, args=(pid_delay,)) for i in range(start_idx, mp_num)
    ]
    gpu_map = {el.get(): i + start_idx for i, el in enumerate(pids)}
    rets_dict = submit_tasks(pool, gpu_map, range(len(task_group)))
    # Convert to list for compatibility with existing code
    rets = [rets_dict[k] for k in range(len(task_group))]
    pool.close()

    result_dict = {}  # Store results by task index
    failed_tasks = []
    remaining_tasks = list(enumerate(rets))

    check_interval = 10  # Check every 10 seconds for responsive polling
    build_timeout = build_timeout or None

    timeout_msg = (
        f"timeout={timeout}s each" if timeout is not None else "no timeout limit"
    )
    if build_timeout is not None:
        timeout_msg += f", JIT builds up to {build_timeout}s"
    print(f"Waiting for {len(remaining_tasks)} tasks to complete ({timeout_msg})...")

    # Process tasks as they complete
    pool_restart_needed = False
    logged_error_types = (
        set()
    )  # Track error types that already logged to avoid duplicates
    mapping_error_tasks = set()

    try:
        while remaining_tasks:
            drain_progress()
            completed_this_round = []
            consecutive_timeouts = 0
            half_gpu = max(1, (mp_num + 1) // 2)

            for k, async_result in remaining_tasks:
                try:
                    elapsed = _elapsed_since_task_start(task_start_times, k)
                    if elapsed is None:
                        if task_start_times[k] < 0:
                            # Poll builds too: a worker that dies while building
                            # must still take the normal worker-exit recovery path.
                            actual_timeout = check_interval
                        elif not async_result.ready():
                            # Queued tasks have no execution timeout yet.
                            consecutive_timeouts = 0
                            continue
                        else:
                            actual_timeout = 0
                    elif timeout is not None:
                        remaining_time = timeout - elapsed
                        # Use the smaller of check_interval and remaining_time, but at least 1 second
                        actual_timeout = max(1, min(check_interval, remaining_time))
                    else:
                        # No timeout set, use default check_interval
                        actual_timeout = check_interval

                    # Non-blocking check with dynamic timeout
                    task_result = async_result.get(timeout=actual_timeout)

                    # Task completed successfully
                    result_dict[k] = settled[k] + list(task_result)
                    completed_this_round.append((k, async_result))
                    consecutive_timeouts = 0
                    elapsed = _elapsed_since_task_start(task_start_times, k)
                    if verbose:
                        print(
                            f"[Done] Task {k}/{len(rets) - 1} completed in {elapsed:.1f}s ({len(result_dict)}/{len(rets)} done)"
                        )

                except MPTimeoutError:
                    if _task_worker_exited(task_pids, k):
                        print(
                            f"[!] Task {k} lost its worker (pid {task_pids[k]} exited) - likely a GPU fault",
                            flush=True,
                        )
                        failed_tasks.append((k, "worker exited"))
                        if settle_fault(
                            k,
                            "crash",
                            f"worker process {task_pids[k]} exited; "
                            "likely a GPU memory fault",
                        ):
                            completed_this_round.append((k, async_result))
                        pool_restart_needed = True
                        break
                    build_elapsed = _elapsed_since_build_start(task_start_times, k)
                    if (
                        build_timeout is not None
                        and build_elapsed is not None
                        and build_elapsed > build_timeout
                    ):
                        print(
                            f"[!] Task {k} JIT build still running after {build_elapsed:.1f}s "
                            f"(limit: {build_timeout}s) - likely a hung compiler or build lock",
                            flush=True,
                        )
                        failed_tasks.append((k, "build timeout"))
                        if settle_fault(
                            k,
                            "timeout",
                            f"JIT build exceeded {build_timeout}s after "
                            f"{build_elapsed:.1f}s; likely a hung compiler or build lock",
                        ):
                            completed_this_round.append((k, async_result))
                        pool_restart_needed = True
                        break
                    # Check if this specific task has exceeded its timeout (only if timeout is set)
                    if timeout is not None:
                        elapsed = _elapsed_since_task_start(task_start_times, k)

                        if elapsed is not None and elapsed > timeout:
                            consecutive_timeouts += 1

                            error_msg = f"[!] Task {k} timed out after {elapsed:.1f}s (limit: {timeout}s) - likely GPU hang or infinite loop"
                            print(error_msg)
                            failed_tasks.append((k, "timeout"))
                            if settle_fault(
                                k,
                                "timeout",
                                f"exceeded {timeout}s after {elapsed:.1f}s; "
                                "likely GPU hang or infinite loop",
                            ):
                                completed_this_round.append((k, async_result))

                            # Trigger pool restart for timeout (similar to crash)
                            pool_restart_needed = True

                            # If half the GPUs worth of consecutive timeouts, pool is in bad shape
                            if consecutive_timeouts >= half_gpu:
                                print(
                                    f"\n[!] {consecutive_timeouts} consecutive tasks timed out (>= {half_gpu}/{mp_num} GPUs likely stuck)"
                                )
                                print("[!] Triggering immediate pool restart...\n")
                                break
                        else:
                            consecutive_timeouts = 0

                except Exception as e:  # noqa: BLE001
                    # Check if it's a process crash (segfault, memory fault, etc.)
                    error_type = type(e).__name__
                    is_mapping_error = _is_mapping_error(e)
                    is_accelerator_error = _is_accelerator_error(e)
                    if is_mapping_error:
                        error_msg = f"[Mapping Error] Task {k} - Process PID not in GPU map: {error_type} - {e}"
                        mapping_error_tasks.add(k)
                    elif is_accelerator_error:
                        # GPU fault (e.g. illegal memory access): worker returns exception instead of
                        # hanging. Unlike hang->timeout, the faulting worker may stay alive and accept
                        # more tasks on the same bad GPU. Break immediately to trigger restart and
                        # terminate the pool before that worker processes further tasks (same as when
                        # fault used to hang and timeout would eventually break).
                        error_msg = f"\033[1;31m[GPU Fault]\033[0m Task {k} failed with {error_type}: {e}"
                        print(error_msg, flush=True)
                        failed_tasks.append((k, "accelerator error"))
                        if settle_fault(
                            k,
                            "crash",
                            f"accelerator fault: {_candidate_failure_detail(e)}",
                        ):
                            completed_this_round.append((k, async_result))
                        pool_restart_needed = True
                        break
                    else:
                        error_msg = f"[Failed] Task {k} failed with {error_type}: {e}"
                        failed_tasks.append((k, "unknown error"))
                        if settle_fault(k, "crash", _candidate_failure_detail(e)):
                            completed_this_round.append((k, async_result))
                        else:
                            pool_restart_needed = True

                    # Only log error once per error type
                    if error_type not in logged_error_types:
                        logger.error(error_msg)
                        logged_error_types.add(error_type)

            #
            # Remove completed tasks from remaining list
            for item in completed_this_round:
                remaining_tasks.remove(item)
            remaining_task_indices = {k for k, _ in remaining_tasks}
            mapping_error_tasks.intersection_update(remaining_task_indices)

            # Mapping errors are symptoms of a worker restart, not necessarily the
            # root failure. Keep polling other tasks so timeout/worker-exit handling
            # can identify the cause. If every remaining task has a stale mapping,
            # rebuild the pool rather than livelocking on the tail.
            if remaining_tasks and all(
                k in mapping_error_tasks for k, _ in remaining_tasks
            ):
                pool_restart_needed = True

            # If pool restart needed due to crash, restart pool and resubmit remaining tasks
            if pool_restart_needed and remaining_tasks:
                if verbose:
                    print(f"\n{'=' * 60}")
                    print(
                        "? Pool restart needed due to crash. Restarting pool...",
                        flush=True,
                    )
                    print(f"Remaining tasks: {len(remaining_tasks)}", flush=True)
                    print(f"{'=' * 60}\n", flush=True)

                # A failed cleanup must abort recovery, not start another pool
                # or retry the same shutdown in the outer finally.
                try:
                    _terminate_pool(pool, task_pids)
                except Exception:
                    pool = None
                    raise
                pool = None
                # Groups the restart interrupted resume after what they measured.
                remaining_tasks = [
                    (k, ar) for k, ar in remaining_tasks if not settle_measured(k)
                ]
                pool_restart_needed = False
                mapping_error_tasks.clear()
                if remaining_tasks:
                    # Create new pool
                    pool = _new_pool(parallel_num, task_start_times, task_pids)

                    # Recreate gpu_map for new processes (new PIDs)
                    pids = [pool.apply_async(get_pid) for i in range(start_idx, mp_num)]
                    gpu_map = {el.get(): i + start_idx for i, el in enumerate(pids)}

                    # Resubmit remaining tasks
                    remaining_task_indices = [k for k, _ in remaining_tasks]
                    new_rets_dict = submit_tasks(pool, gpu_map, remaining_task_indices)
                    pool.close()

                    # Update remaining_tasks with new async results
                    remaining_tasks = [
                        (k, new_rets_dict[k]) for k in remaining_task_indices
                    ]
                    print(
                        f"Pool restarted. Continuing with {len(remaining_tasks)} remaining tasks...\n",
                        flush=True,
                    )

            # Small sleep to avoid busy waiting
            if remaining_tasks and not completed_this_round:
                time.sleep(1)

        # Reconstruct results in original task order
        result = []
        for k in range(len(rets)):
            task_result = result_dict.get(k)
            if not task_result:
                # Defensive fallback: keep output cardinality stable even if a task result is missing.
                task_result = settled[k] + [
                    _failed_result(
                        task, "crash", "no result returned by the worker pool"
                    )
                    for task in pending[k]
                ]
            if shape_grouped:
                result.extend(task_result)
            else:
                result.append(task_result[0])

    finally:
        # Interrupts and unexpected parent errors must not leave compilers
        # running in the worker sessions either.
        try:
            if pool is not None:
                _terminate_pool(pool, task_pids)
        finally:
            if manager is not None:
                manager.shutdown()

    # Print summary
    if failed_tasks:
        timeout_count = sum(1 for _, reason in failed_tasks if reason == "timeout")
        build_timeout_count = sum(
            1 for _, reason in failed_tasks if reason == "build timeout"
        )
        crash_count = len(failed_tasks) - timeout_count - build_timeout_count
        summary = (
            f"\n{'=' * 60}\n"
            f"Tuning Summary:\n"
            f"  Total tasks: {len(rets)}\n"
            f"  Successful: {len(rets) - len(failed_tasks)}\n"
            f"  Failed: {len(failed_tasks)}\n"
            f"    - Timeouts (GPU hang): {timeout_count}\n"
            f"    - Build timeouts (stuck JIT build): {build_timeout_count}\n"
            f"    - Crashes (memory fault): {crash_count}\n"
            f"{'=' * 60}"
        )
        logger.warning(summary)

    results = [TuneResult(c.info, c.us, c.err_ratio, c.watts) for c in result]
    if return_status:
        return results, [(c.status, c.detail) for c in result]
    return results
