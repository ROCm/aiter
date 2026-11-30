#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""AOT pre-compilation for the fused TP MegaMoE (``MegaMoeTP``, gfx950).

Each job builds the runtime's own ``MegaMoeTP`` for one shape, TP size, comm
mode and comm dtype and arms every launch config its small-batch engines
reach (``MegaMoeTPEngine.prepare`` without the warmup), with the fused-tail
variants where the mode has them. The kernels take the rank, the peers'
arena addresses and the token count at launch, so rank 0's instance builds
the kernels of every rank. Inside :func:`aiter.aot.flydsl.dry_run.dry_run`
those kernels are compiled into the cache instead of launched. The symmetric
arena, which maps every rank's buffers with hipIpc over a process group,
hands out FakeTensors and fake peer addresses, so no GPU or process group is
needed.

The big-M kernels (``MegaMoeTPBigM``) and their signal read link MORI's
SDMA bitcode and stay on the JIT path; the profile still constructs its
MORI SDMA queues, which are faked like the arena.

The shapes are those of the tuned tables (``mega_moe_tp_tuned.csv``,
``mega_moe_tp_sm_tuned.csv`` and ``mega_moe_tp_bigm_tuned.csv``), each in
both comm modes and both comm dtypes, and with the MXFP8 shared expert where
a table has rows of it. ``max_local_tokens`` is large enough for the big-M
path, so each small engine holds what it can: a caller whose
``max_local_tokens`` reaches the big-M threshold gets the same engines, and
so these kernels. ``act_dtype="auto"`` builds both engines; the a4w4 one is
armed at every local token count, which covers ``act_dtype="fp4"`` too.

Like the MegaMoE replay this one runs in a process of its own, started with
``GPU_ARCHS`` naming gfx950 and ``AITER_AOT_REPLAY=1``. It is skipped when
``GPU_ARCHS`` names targets without gfx950.

Usage:
    # Every tuned shape
    python -m aiter.aot.flydsl.mega_moe_tp

    # One shape
    python -m aiter.aot.flydsl.mega_moe_tp --shape 6144 768 129 5 4

    # Check that a cache holds every kernel of the same jobs (compiles nothing)
    python -m aiter.aot.flydsl.mega_moe_tp --check
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import torch

from aiter.aot.flydsl.common import (
    aot_target_archs,
    check_replay_process,
    replay_env,
    run_jobs_parallel,
)
from aiter_worker_limits import adopt_legacy_max_jobs

ARCH = "gfx950"
NUM_CU = 256
COMM_MODES = ("ag_rs", "ar")
COMM_DTYPES = ("bf16", "fp8")
# Enough local tokens for the big-M path of every tuned shape (32768 tokens on
# tp4), so the small engines are sized by what they hold, not by the caller.
MAX_LOCAL_TOKENS = 8192
# Activations of the models the tuned shapes are of, by (model_dim, experts):
# (activation, SiTU beta, SiTU linear beta). Others run SiLU.
MODEL_ACTS = {
    (3584, 896): ("situv2", 4.0, 25.0),  # Kimi-K3
    (6144, 128): ("swiglu", 1.0, 1.0),  # MiniMax-M3 (routed experts only)
    (6144, 129): ("swiglu", 1.0, 1.0),  # MiniMax-M3 (+ the shared expert)
}
_SHAPE_FIELDS = ("model_dim", "inter_dim", "experts", "topk", "tp")


def _tuned_tables() -> list[str]:
    from aiter.jit.core import AITER_CONFIGS

    return [
        AITER_CONFIGS.AITER_CONFIG_MEGA_MOE_TP_FILE,
        AITER_CONFIGS.AITER_CONFIG_MEGA_MOE_TP_SM_FILE,
        AITER_CONFIGS.AITER_CONFIG_MEGA_MOE_TP_BIGM_FILE,
    ]


def tuned_shapes(paths=None) -> dict[tuple, set]:
    """(model_dim, inter_dim, experts, topk, tp) of every gfx950 row of the
    tuned tables -> the comm modes with MXFP8 shared-expert rows."""
    shapes: dict[tuple, set] = {}
    for path in paths if paths is not None else _tuned_tables():
        if not os.path.isfile(path):
            continue
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if row.get("gfx", ARCH) != ARCH:
                    continue
                shape = tuple(int(row[k]) for k in _SHAPE_FIELDS)
                sh8 = shapes.setdefault(shape, set())
                mode = row.get("comm_mode") or row.get("mode") or ""
                if mode.endswith("_sh8"):
                    sh8.add(mode[: -len("_sh8")])
    return shapes


def default_jobs(shapes: dict[tuple, set], max_local_tokens=MAX_LOCAL_TOKENS):
    """One job per (shape, comm mode, comm dtype, shared-expert format); the
    kernels take the rank at launch, so one job serves every rank."""
    jobs = []
    for shape, sh8_modes in sorted(shapes.items()):
        model_dim, inter_dim, experts, topk, tp = shape
        act, beta, linear_beta = MODEL_ACTS.get(
            (model_dim, experts), ("silu", 1.0, 1.0)
        )
        for mode in COMM_MODES:
            for comm_dtype in COMM_DTYPES:
                for sh8 in (False, True) if mode in sh8_modes else (False,):
                    jobs.append(
                        {
                            "kernel_name": (
                                f"mega_moe_tp_h{model_dim}_i{inter_dim}_e{experts}"
                                f"_k{topk}_tp{tp}_{mode}_{comm_dtype}"
                                f"{'_sh8' if sh8 else ''}"
                            ),
                            "model_dim": model_dim,
                            "inter_dim": inter_dim,
                            "experts": experts,
                            "topk": topk,
                            "world_size": tp,
                            "comm_mode": mode,
                            "comm_dtype": comm_dtype,
                            "sh8": sh8,
                            "act": act,
                            "beta": beta,
                            "linear_beta": linear_beta,
                            "max_local_tokens": max_local_tokens,
                        }
                    )
    return jobs


@contextmanager
def _fake_arena(world_size: int):
    """A symmetric arena of FakeTensors with fake peer addresses, on a
    process group of ``world_size`` ranks that does not exist."""
    import torch.distributed as dist

    from aiter.ops.flydsl.kernels.mega_moe_tp import mega_moe_tp as tp_mod

    def commit(self):
        total = tp_mod.ceildiv(self._cursor, tp_mod._ALIGN) * tp_mod._ALIGN
        self._storage = torch.zeros(total, dtype=torch.uint8, device=self.device)
        for s in self._slices.values():
            s.local = self._storage[s.offset : s.offset + s.nbytes].view(s.dtype)
            s.local = s.local.view(s.shape)
        # Launch arguments only: never dereferenced.
        self._base_ptrs = (int(self._storage.data_ptr()),) * self.world_size
        return self

    with (
        mock.patch.object(dist, "get_rank", lambda group=None: 0),
        mock.patch.object(dist, "get_world_size", lambda group=None: world_size),
        mock.patch.object(tp_mod.SymmetricArena, "commit", commit),
        mock.patch.object(tp_mod.SymmetricArena, "barrier", lambda self: None),
    ):
        yield


@contextmanager
def _fake_sdma():
    """MORI SDMA queues that do not exist over the (fake) arena, which a
    profile that reaches the big-M path constructs."""
    from aiter.ops import communication

    def commit(self):
        self.arena.commit()
        self.storage = self.arena.storage
        self.base = int(self.storage.data_ptr())
        self.bases = torch.tensor(
            self.arena.base_ptrs, dtype=torch.int64, device=self.device
        )
        self.consumed = torch.zeros(
            (2, self.world * self.nq), dtype=torch.int32, device=self.device
        )
        # Launch arguments only: never dereferenced.
        self.dev_comm = SimpleNamespace(ptr=0)
        self._committed = True
        return self

    with (
        mock.patch.object(communication, "_mori", lambda: (None, None, None)),
        mock.patch.object(communication.SdmaComm, "commit", commit),
        mock.patch.object(communication.SdmaComm, "close", lambda self: None),
    ):
        yield


def _weights(job: dict, device) -> dict:
    """Expert weights as byte buffers of the sizes the engine checks (it
    views them as bytes): MXFP4 values with E8M0 scales, and the shared
    expert's MXFP8 ones."""
    H, I = job["model_dim"], job["inter_dim"]
    routed = job["experts"] - 1 if job["sh8"] else job["experts"]

    def empty(n):
        return torch.empty(n, dtype=torch.uint8, device=device)

    weights = {
        "w1": empty(routed * 2 * I * H // 2),
        "w1_scale": empty(routed * 2 * I * H // 32),
        "w2": empty(routed * H * I // 2),
        "w2_scale": empty(routed * H * I // 32),
    }
    if job["sh8"]:
        weights.update(
            w1_shared=empty(2 * I * H),
            w1_shared_scale=empty(2 * I * H // 32),
            w2_shared=empty(H * I),
            w2_shared_scale=empty(H * I // 32),
        )
    return weights


def compile_one_config(**job):
    """Build a profile and leave the kernels of its small engines in the
    cache."""
    from aiter.aot.flydsl.dry_run import dry_run

    result = {**job, "compile_time": None}
    started = time.time()
    try:
        device = torch.device("cuda", 0)
        with dry_run(ARCH, NUM_CU), _fake_arena(job["world_size"]), _fake_sdma():
            from aiter import ActivationType
            from aiter.ops.flydsl.mega_moe_tp import MegaMoeTP, MegaMoeTPConfig

            act = {
                "silu": ActivationType.Silu,
                "swiglu": ActivationType.Swiglu,
                "situv2": ActivationType.Situv2,
            }[job["act"]]
            moe = MegaMoeTP(
                MegaMoeTPConfig(
                    rank=0,
                    world_size=job["world_size"],
                    model_dim=job["model_dim"],
                    inter_dim=job["inter_dim"],
                    experts=job["experts"],
                    topk=job["topk"],
                    max_local_tokens=job["max_local_tokens"],
                    activation=act,
                    beta=job["beta"],
                    linear_beta=job["linear_beta"],
                    comm_mode=job["comm_mode"],
                    comm_dtype=job["comm_dtype"],
                    act_dtype="auto",
                    fit_max_local=True,
                ),
                device=device,
                **_weights(job, device),
            )
            # The fused tail is the caller's choice: both variants where the
            # engine has them (tail_ok).
            tail = job["comm_mode"] == "ag_rs"
            for eng in moe._engines():
                # engine16 runs the batches below a16_local only.
                upto = moe.a16_local - 1 if eng is moe.engine16 else eng.mmax
                local_tokens = []
                for m in range(1, upto + 1):
                    try:
                        eng.config(m)
                    except ValueError:  # a batch this engine does not run
                        continue
                    local_tokens.append(m)
                eng.prepare(local_tokens, tail, tail, warmup=False)
        result["compile_time"] = time.time() - started
    except Exception as error:  # noqa: BLE001
        print(f"  [FAIL] {job['kernel_name']}: {type(error).__name__}: {error}")
    return result


def run(argv: list[str] | None = None) -> int:
    """Replay in a process of its own; returns its exit status."""
    targets = aot_target_archs()
    if targets and ARCH not in targets:
        print(
            f"[aiter] FlyDSL MegaMoE TP replay: skipped, GPU_ARCHS omits {ARCH}",
            flush=True,
        )
        return 0
    command = [sys.executable, "-m", "aiter.aot.flydsl.mega_moe_tp", *(argv or [])]
    return subprocess.run(command, env=replay_env(ARCH), check=False).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shape",
        type=int,
        nargs=5,
        action="append",
        metavar=("MODEL_DIM", "INTER_DIM", "EXPERTS", "TOPK", "TP"),
        help="replay these shapes only (default: every tuned shape)",
    )
    parser.add_argument("--comm-mode", nargs="+", choices=COMM_MODES)
    parser.add_argument("--comm-dtype", nargs="+", choices=COMM_DTYPES)
    parser.add_argument("--max-local-tokens", type=int, default=MAX_LOCAL_TOKENS)
    parser.add_argument(
        "--check",
        action="store_true",
        help="compile nothing; fail on any kernel the replay needs but the cache lacks",
    )
    args = parser.parse_args()
    if args.check:
        # Every launch the replay reaches must load from the cache instead of compiling.
        os.environ["FLYDSL_RUNTIME_RUN_ONLY"] = "1"
    if os.environ.get("AITER_AOT_REPLAY") != "1":
        raise SystemExit(run(sys.argv[1:]))
    check_replay_process(ARCH)
    shapes = tuned_shapes()
    if args.shape:
        shapes = {tuple(s): shapes.get(tuple(s), set()) for s in args.shape}
    jobs = [
        job
        for job in default_jobs(shapes, args.max_local_tokens)
        if (not args.comm_mode or job["comm_mode"] in args.comm_mode)
        and (not args.comm_dtype or job["comm_dtype"] in args.comm_dtype)
    ]
    results = run_jobs_parallel(compile_one_config, jobs)
    failed = sum(result["compile_time"] is None for result in results)
    print(
        f"[aiter] FlyDSL MegaMoE TP {'cache check' if args.check else 'replay'}: "
        f"{len(results) - failed} ok, {failed} failed",
        flush=True,
    )
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    adopt_legacy_max_jobs()
    main()
