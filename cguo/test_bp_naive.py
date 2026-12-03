# SPDX-License-Identifier: MIT
"""Regression test: FlyDSL batch prefill vs fp32 reference (and CK's error level).

  pytest cguo/test_bp_naive.py -q
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_batch_prefill import acc_suite, run_case  # noqa: E402


def _case_id(cfg):
    lens = lambda x: str(x[0]) if len(set(x)) == 1 else f"{min(x)}-{max(x)}"  # noqa: E731
    mask = "causal" if cfg["causal"] else "full"
    extra = "".join(f"-{k}{cfg[k]:g}" for k in ("q_mul", "k_ramp") if k in cfg)
    return (
        f"b{cfg['b']}-q{lens(cfg['qo'])}-k{lens(cfg['kv'])}-h{cfg['hq']}x{cfg['hk']}"
        f"-d{cfg['d']}-p{cfg['page']}-{cfg['dtype']}-{mask}{extra}"
    )


CASES = acc_suite()


@pytest.mark.parametrize("cfg", CASES, ids=[_case_id(c) for c in CASES])
def test_flydsl_batch_prefill_accuracy(cfg):
    row = run_case(cfg, check_ref=True, perf=False)
    assert row["fly_ok"], {k: row[k] for k in ("ck_max", "ck_bad", "fly_max", "fly_bad")}
