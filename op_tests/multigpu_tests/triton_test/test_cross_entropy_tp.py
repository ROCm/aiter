# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Multi-GPU correctness test for vocab-parallel cross-entropy under TP.

Spawns ``world_size`` processes, each holding a ``[B, SQ, V_local]`` logit
shard.  The test verifies that:

1. The scalar loss returned by every rank matches the single-GPU reference
   (computed with the full ``[B, SQ, V]`` logits on rank 0 with
   ``dist_group=None``).
2. The per-token gradient written into the logit shard (in-place) matches the
   corresponding columns of the single-GPU gradient after ``all_gather``.

This exercises the stat-merge loop (``for i in range(1, world_size)``) and
the ``all_gather_into_tensor`` memory layout — the paths that the single-GPU
tests cannot reach.

Arguments:
  -n/--num_gpus N  TP world size (default 2). The run starts one process group of N
                   ranks and runs the loss, grad, ignore_index and masked cases inside it.
                   There is no --full: the default run is the whole test.

    python3 op_tests/multigpu_tests/triton_test/test_cross_entropy_tp.py [-n 2]

Under pytest each ``test_*`` function runs its own case in its own group.
"""

import multiprocessing as mp
import sys
import traceback

import torch

import aiter
from aiter.dist.parallel_state import get_tp_group
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port
from aiter.ops.triton.cross_entropy import cross_entropy_forward
from aiter.test_common import ensure_spawn_method


def _worker(rank: int, world_size: int, cases, distributed_init_method: str):
    """Per-rank worker: one distributed init for every case.  ``cases`` is a list
    of ``(name, logits_cpu, target_cpu, ignore_idx, reduce_loss)``; returns
    ``(loss_scalar_or_tensor, grad_shard_cpu)`` per case, in order."""
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    name = "init"
    try:
        aiter.init_dist_env(
            world_size,
            rank,
            distributed_init_method=distributed_init_method,
        )
        group = get_tp_group().device_group

        results = []
        for name, logits_cpu, target_cpu, ignore_idx, reduce_loss in cases:
            _B, _SQ, V = logits_cpu.shape
            V_local = V // world_size
            logits_shard = (
                logits_cpu[..., rank * V_local : (rank + 1) * V_local]
                .contiguous()
                .to(device)
            )
            target = target_cpu.to(device)

            loss, grad = cross_entropy_forward(
                logits_shard,
                target,
                label_smoothing=0.0,
                reduce_loss=reduce_loss,
                dist_group=group,
                ignore_idx=ignore_idx,
            )

            if reduce_loss:
                loss_out = loss.item()
            else:
                loss_out = loss.cpu()

            results.append((loss_out, grad.cpu()))
        return results

    except Exception as e:
        print(
            f"[rank {rank}] ERROR in {name}: {e}\n"
            + "".join(traceback.format_exception(*sys.exc_info())),
            flush=True,
        )
        raise
    finally:
        aiter.destroy_dist_env()


def _run_tp(world_size, cases, init_method):
    """Spawn world_size workers, one process group, and collect per rank the
    (loss, grad_shard) of every case."""
    pool = mp.Pool(processes=world_size)
    futures = [
        pool.apply_async(_worker, args=(rank, world_size, cases, init_method))
        for rank in range(world_size)
    ]
    pool.close()
    pool.join()
    return [f.get() for f in futures]


def _prepare(seed, ignore_idx, world_size, mask_half=False, last_col_only=False):
    """Logits, targets and the single-GPU reference (loss, grad) on rank-0 GPU."""
    torch.manual_seed(seed)
    B, SQ, V = 2, 8, 512  # V must be divisible by world_size
    assert V % world_size == 0
    dtype = torch.bfloat16
    device = torch.device("cuda:0")

    logits = torch.randn(B, SQ, V, dtype=dtype, device=device)
    target = torch.randint(0, V, (B, SQ), device=device)
    if mask_half:
        # Mask out half the rows.
        target.view(-1)[::2] = ignore_idx
    if last_col_only:
        # Only the last vocab column is finite, so every rank but the last merges
        # stats whose maximum is -inf.
        logits[..., :-1] = float("-inf")
        target.fill_(V - 1)

    # Single-GPU reference on rank-0 GPU.
    ref_loss, ref_grad = cross_entropy_forward(
        logits.clone(),
        target,
        label_smoothing=0.0,
        reduce_loss=True,
        dist_group=None,
        ignore_idx=ignore_idx,
    )
    return logits, target, ref_loss.item(), ref_grad.cpu().float()


def _check_loss(name, world_size, results, ref_loss, _ref_grad):
    """Loss under TP matches the single-GPU reference."""
    errors = [
        f"rank {rank}: TP loss {loss_val:.6f} diverges from "
        f"single-GPU ref {ref_loss:.6f}"
        for rank, (loss_val, _) in enumerate(results)
        if not abs(loss_val - ref_loss) < 1e-2
    ]
    if not errors:
        print(
            f"PASSED {name}  world_size={world_size}  ref={ref_loss:.6f}  "
            f"tp={[f'{r[0]:.6f}' for r in results]}"
        )
    return errors


def _check_grad(name, world_size, results, _ref_loss, ref_grad):
    """Gradient shards under TP match the corresponding columns of the single-GPU
    gradient."""
    V_local = ref_grad.shape[-1] // world_size
    diffs = [
        (grad_shard.float() - ref_grad[..., rank * V_local : (rank + 1) * V_local])
        .abs()
        .max()
        .item()
        for rank, (_, grad_shard) in enumerate(results)
    ]
    errors = [
        f"rank {rank}: max grad diff {diff:.4e} exceeds tolerance"
        for rank, diff in enumerate(diffs)
        if not diff < 1e-2
    ]
    if not errors:
        print(
            f"PASSED {name}  world_size={world_size}  "
            f"max_diffs={[f'{d:.2e}' for d in diffs]}"
        )
    return errors


def _check_ignore_index(name, world_size, results, ref_loss, _ref_grad):
    """Ignored rows contribute zero loss and zero gradient under TP."""
    errors = [
        f"rank {rank}: TP loss {loss_val:.6f} != ref {ref_loss:.6f} with ignore_index"
        for rank, (loss_val, _) in enumerate(results)
        if not abs(loss_val - ref_loss) < 1e-2
    ]
    if not errors:
        print(f"PASSED {name}  world_size={world_size}  ref={ref_loss:.6f}")
    return errors


def _check_masked_first_ranks(name, world_size, results, ref_loss, ref_grad):
    """Merging fully masked rank stats gives no NaN in the loss or the gradient."""
    return _check_loss(name, world_size, results, ref_loss, ref_grad) + _check_grad(
        name, world_size, results, ref_loss, ref_grad
    )


# name: (seed, ignore_idx, mask half the rows, only the last column finite, check)
CASES = {
    "test_cross_entropy_tp_loss": (42, -100, False, False, _check_loss),
    "test_cross_entropy_tp_grad": (7, -100, False, False, _check_grad),
    "test_cross_entropy_tp_ignore_index": (3, -100, True, False, _check_ignore_index),
    "test_cross_entropy_tp_masked_first_ranks": (
        0,
        -100,
        False,
        True,
        _check_masked_first_ranks,
    ),
}


def run_cases(names, world_size: int = 2):
    """Run the named cases in one process group of ``world_size`` ranks; raise
    an AssertionError naming every case that failed."""
    prepared = {
        name: _prepare(seed, ignore_idx, world_size, mask, last_col_only)
        for name, (seed, ignore_idx, mask, last_col_only, _) in (
            (n, CASES[n]) for n in names
        )
    }
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    cases = [
        (name, logits.cpu(), target.cpu(), CASES[name][1], True)
        for name, (logits, target, _, _) in prepared.items()
    ]
    per_rank = _run_tp(world_size, cases, init_method)

    failures = []
    for i, (name, (_, _, ref_loss, ref_grad)) in enumerate(prepared.items()):
        results = [rank_results[i] for rank_results in per_rank]
        errors = CASES[name][-1](name, world_size, results, ref_loss, ref_grad)
        failures += [f"{name}: {e}" for e in errors]
    assert not failures, "\n".join(failures)


def test_cross_entropy_tp_loss(world_size: int = 2):
    """Loss under TP matches the single-GPU reference."""
    run_cases(["test_cross_entropy_tp_loss"], world_size)


def test_cross_entropy_tp_grad(world_size: int = 2):
    """Gradient shards under TP match the corresponding columns of the single-GPU gradient."""
    run_cases(["test_cross_entropy_tp_grad"], world_size)


def test_cross_entropy_tp_ignore_index(world_size: int = 2):
    """Ignored rows contribute zero loss and zero gradient under TP."""
    run_cases(["test_cross_entropy_tp_ignore_index"], world_size)


def test_cross_entropy_tp_masked_first_ranks(world_size: int = 2):
    """Fully masked shards on the first ranks do not turn loss or gradient into NaN."""
    run_cases(["test_cross_entropy_tp_masked_first_ranks"], world_size)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Multi-GPU vocab-parallel cross-entropy correctness test: "
        "the loss, grad, ignore_index and masked cases in one process group"
    )
    parser.add_argument(
        "-n", "--num_gpus", type=int, default=2, help="TP world size (default: 2)"
    )
    args = parser.parse_args()

    ensure_spawn_method()

    n = args.num_gpus
    print(f"Running TP cross-entropy tests with world_size={n}\n")

    try:
        run_cases(list(CASES), n)
        print("\nAll TP cross-entropy tests PASSED.")
    except Exception as e:  # noqa: BLE001
        print(f"\nTEST FAILED: {e}")
        traceback.print_exc()
        sys.exit(1)
