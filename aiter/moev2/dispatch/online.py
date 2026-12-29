# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""AITER_ONLINE_TUNE=1: tune a key on the fly, as legacy's `get_2stage_cfgs` does.

A key that no tuned table has a row for (after the swiglu_limit and stage-2 FP8 rows,
outside a dedicated table) is appended to `untuned_fmoe.csv` beside the legacy main
table (`AITER_CONFIGS.AITER_CONFIG_FMOE_FILE`), which the legacy tuner
(`gemm_moe_tune.py --last`) then tunes into that table. That tuner tunes the file's last
row, so the append and the tune of a key run under one lock per file for every key
(`tune_lock`, which legacy's online tuning takes too), and a caller that waited for it
then runs its own. The same files, lock and command as legacy, so v2 and legacy calls
share each other's tunes. `tune` then reads that table, still under the lock (the
tuner rewrites it in place), which `tuned_table.lookup` looks a key up in after the
others (`tuned_table.read_online`), and `resolver` looks the key up again. As legacy
reads the whole table, `tune` reads it before tuning too, under the lock, and runs no
tuner for a key another process or rank already tuned into it; under
`AITER_MOEV2_TUNED_TABLE_MODE=replace` it reads only the rows it tuned. The online flow
on the v2 tuner is todo 7.4. That table is legacy's merge of the shipped tables, which
a new process may rewrite: the hint names a copy for `AITER_MOEV2_TUNED_TABLE`.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

import os
import re
import threading

from aiter import logger

from .. import envs
from . import tuned_plans, tuned_table
from .tuned import cached

_UNTUNED_HEADER = (
    "token,model_dim,inter_dim,expert,topk,act_type,dtype,q_dtype_a,q_dtype_w,q_type,"
    "use_g1u1,doweight_stage1"
)


_lock = threading.Lock()


@cached
def _tuned() -> dict:
    """`{log keys: local key}` of the keys `tune` tuned in this process, once their
    rows are read (`tuned_table.read_online`)."""
    return {}


@cached
def _tuning() -> dict:
    """`{log keys: threading.Event}` of the keys a thread is tuning, set when done."""
    return {}


def tune(problem) -> None:
    """Tune `problem`'s key with the legacy tuner into the legacy main table, then read
    the table (`tuned_table.read_online`); once per key, as legacy's cached lookup tunes
    a key once. Another thread tuning the key meanwhile waits for its rows, and tunes
    the key itself if that thread fails. Outside replace mode the whole table is read,
    first to find a row another process tuned."""
    keys = problem.log_keys()
    while True:
        with _lock:
            if keys in _tuned():
                return
            done = _tuning().get(keys)
            if done is None:
                done = _tuning()[keys] = threading.Event()
                break
        done.wait()
    tuned, tuning = _tuned(), _tuning()
    whole = envs.tuned_table()[1] != "replace"
    try:
        local_key = tuned_plans.key_values(problem)[
            : len(tuned_plans.LOCAL_KEY_COLUMNS)
        ]

        def read():
            with _lock:
                rows = None if whole else {*tuned.values(), local_key}
                tuned_table.read_online(_tune_file(), rows)
                tuned[keys] = local_key

        _run_tuner(keys, (lambda: _tuned_elsewhere(problem)) if whole else None, read)
    finally:
        with _lock:
            tuning.pop(keys, None)
        done.set()


def _tune_file() -> str:
    """The legacy main table, which the legacy tuner tunes into."""
    from aiter.jit.core import AITER_CONFIGS

    return AITER_CONFIGS.AITER_CONFIG_FMOE_FILE


def _tuned_elsewhere(problem) -> bool:
    """Whether the legacy main table has a row for `problem` (read whole): another
    process or rank tuned the key."""
    with _lock:
        tuned_table.read_online(_tune_file(), None)
    return tuned_table.lookup(problem).cells is not None


def tune_lock(untune_file) -> str:
    """The lock of the append-and-tune transaction on `untune_file`, one for every key
    and caller, legacy's included: `gemm_moe_tune.py --last` tunes the file's last row,
    so one key's append and tune must not interleave with another's."""
    from aiter.jit.core import bd_dir

    name = re.sub(r"[^\w.\-]", "_", os.path.abspath(untune_file))
    return os.path.join(bd_dir, f"lock_fmoe_tune_{name}")


def _run_tuner(keys, elsewhere=None, read=None) -> None:
    """Tune the key of `keys` (`MoeProblem.log_keys`) into the legacy main table under
    `tune_lock`, unless `elsewhere()`, asked under the lock, finds that another process
    or rank tuned it meanwhile; then `read()` the table, still under the lock, which
    keeps another caller's tuner from rewriting it while it is read."""
    from aiter.jit.core import AITER_CSRC_DIR, PY, mp_lock

    _, _, token, model_dim, inter_dim, expert, topk, activation = keys[:8]
    dtype, q_dtype_a, q_dtype_w, q_type, use_g1u1, doweight_stage1 = keys[8:14]
    tune_file = _tune_file()
    config_path = os.path.dirname(tune_file)
    untune_file = os.path.join(config_path, "untuned_fmoe.csv")
    profile_file = os.path.join(config_path, "profile_fmoe.csv")

    def tune_key():
        with open(untune_file, "a") as f:
            if os.path.getsize(untune_file) == 0:
                f.write(_UNTUNED_HEADER)
            q_dtype_ws = q_dtype_w if q_dtype_w != "torch.uint32" else "torch.int4"
            f.write(
                f"\n{token},{model_dim},{inter_dim},{expert},{topk},{activation},"
                f"{dtype},{q_dtype_a},{q_dtype_ws},{q_type},{int(use_g1u1)},"
                f"{int(doweight_stage1)}"
            )
        logger.info("\033[34m Start tuning fmoe")
        os.system(  # nosec B605
            f"{PY} {AITER_CSRC_DIR}/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py "
            f"-i {untune_file} -o {tune_file} -o2 {profile_file} --last"
        )

    def MainFunc():
        if elsewhere is None or not elsewhere():
            tune_key()
        if read is not None:
            read()

    def FinalFunc():
        logger.info(
            f"[Hint] tuned configs are saved in {tune_file}, which a new process "
            "may rewrite from the shipped tables: copy it and set "
            "AITER_MOEV2_TUNED_TABLE to the copy "
            "(AITER_MOEV2_TUNED_TABLE_MODE=replace) to use tuned configs"
        )
        logger.info("\033[0m")

    mp_lock(
        tune_lock(untune_file),
        MainFunc=MainFunc,
        FinalFunc=FinalFunc,
        build_after_wait=True,
    )
