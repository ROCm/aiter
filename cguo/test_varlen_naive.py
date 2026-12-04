# SPDX-License-Identifier: MIT
"""Regression test: FlyDSL varlen forward vs fp32 reference (and CK's error level).

  pytest cguo/test_varlen_naive.py -q
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_varlen import acc_suite, run_case  # noqa: E402


def _case_id(cfg):
    lens = lambda x: str(x[0]) if len(set(x)) == 1 else f"{min(x)}-{max(x)}"  # noqa: E731
    mask = "causal" if cfg["causal"] else "full"
    win = "" if tuple(cfg["window"][:2]) == (-1, -1) else "-w" + "_".join(map(str, cfg["window"]))
    extra = "".join(f"-{k}{cfg[k]:g}" for k in ("q_mul", "k_ramp", "cap", "min_q") if cfg.get(k))
    extra += "".join(f"-{k}" for k in ("sink", "lse") if cfg.get(k))
    return (
        f"b{cfg['b']}-q{lens(cfg['qo'])}-k{lens(cfg['kv'])}-h{cfg['hq']}x{cfg['hk']}"
        f"-d{cfg['d']}-{cfg['dtype']}-{mask}{win}{extra}"
    )


CASES = acc_suite()


@pytest.mark.parametrize("cfg", CASES, ids=[_case_id(c) for c in CASES])
def test_flydsl_varlen_accuracy(cfg):
    row = run_case(cfg, check_ref=True, perf=False)
    assert row["fly_ok"], {k: row.get(k) for k in ("ck_max", "ck_bad", "fly_max", "fly_bad", "fly_lse_max")}
