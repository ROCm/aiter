# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from datetime import timedelta
from typing import Any

_ALL_FAILED = b"all ranks failed"
_NOT_ALL_FAILED = b"not all ranks failed"


def require_every_rank_failed(
    store: Any,
    key: str,
    rank: int,
    ranks: list[int],
    error: Exception,
    timeout_s: float = 120.0,
) -> None:
    """Return if every rank of the group failed as this one did, else raise.

    Called by a rank that could not create its RCCL communicator. If no rank has
    one, the group can go on without it. If this rank failed alone, the others
    wait for it, in ncclCommInitRank, which has no timeout, or in the broadcast
    of the RCCL id before it. So this rank must fail for the job to stop.

    Args:
        store: the KV store all ranks share (torch.distributed's default store).
        key: names this communicator, the same on every rank of the group and
            not used for another one.
        rank: this rank in the group.
        ranks: the global ranks of the group.
        error: why this rank has no communicator.
        timeout_s: how long the other ranks have to report their own failure.
    """
    reports = [f"{key}/r{r}" for r in range(len(ranks))]
    result_key, result = f"{key}/result", _NOT_ALL_FAILED
    reason = f"not every rank reported a failure within {timeout_s:g} s"
    try:
        store.set(reports[rank], str(error))
        # The first result is the result of all ranks. When a failed rank that had
        # reached RCCL exits, RCCL returns an error on ranks that waited for it.
        # They must not take this for a failure of the whole group, and need not
        # wait again.
        if store.check([result_key]):
            result = store.get(result_key)
        else:
            try:
                store.wait(reports, timedelta(seconds=timeout_s))
                result = _ALL_FAILED
            except RuntimeError as e:
                reason += f" (store: {e})"
            result = store.compare_set(result_key, "", result.decode())
    except RuntimeError as e:
        result = _NOT_ALL_FAILED
        reason = f"the default store failed before the ranks agreed (store: {e})"
    if result != _ALL_FAILED:
        raise RuntimeError(
            f"Rank {rank} of the group with global ranks {list(ranks)} could not "
            f"create its RCCL communicator: {error}. The group cannot go on without "
            f"RCCL, as {reason}."
        ) from error
