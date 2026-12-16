# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
"""Planted defects that today's acceptance gates accept, and the gates that catch them.

Every test here asserts *both* halves of a claim:

1. a deliberately broken result passes the gate AITER ships today, and
2. the same broken result fails the gate this branch uses.

Asserting the first half matters as much as the second. It is what makes the
claim falsifiable, and it means that if the shipped gate is ever tightened
elsewhere, these tests fail and say so rather than quietly becoming vacuous.

Two escapes are covered, one per acceptance mechanism:

* ``test_mismatch_does_not_fail_the_process`` -- ``checkAllclose`` computes the
  verdict and returns it, so a wrong kernel exits 0 unless the test asserts.
* ``test_dropped_rows_pass_the_tuner_cosine_gate`` -- the tuner's whole-tensor
  score dilutes a defect confined to a few rows.

CPU only. No kernels, no GPU, no build. The a16w comparator test imports the
MoE tuner, which needs a built aiter, and skips where it cannot be imported.
"""

import os
import subprocess
import sys
from pathlib import Path

import torch

from aiter.test_common import as_rows, checkAllclose, worst_row_cos_diff

REPO_ROOT = Path(__file__).resolve().parents[1]

# The MoE tuner's acceptance threshold (COS_DIFF_THRESHOLD in
# csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py, which needs a GPU build to
# import).
COS_DIFF_THRESHOLD = 1e-1


def _whole(x, y):
    """The tuner's whole-tensor score on flattened tensors."""
    num = 2.0 * (x * y).sum().item()
    den = max((x * x + y * y).sum().item(), 1e-12)
    return 1.0 - num / den


# --------------------------------------------------------------------------
# Escape 1: a failing comparison does not fail the test.
# --------------------------------------------------------------------------

# A miniature op_test with the shape of a real one: build tensors, compare,
# fall off the end of the script. Every element is wrong by 10x.
_MINIATURE_OP_TEST = """
import torch
from aiter.test_common import {fn}

ref = torch.ones(64, 128)
out = ref * 10.0
{fn}(out, ref, msg="planted defect ")
print("op test body completed")
"""


def _run_miniature_op_test(fn):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-c", _MINIATURE_OP_TEST.format(fn=fn)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_mismatch_does_not_fail_the_process():
    """A kernel that is wrong in every element exits 0 under ``checkAllclose``
    and nonzero under ``assertAllclose``.

    ``checkAllclose`` prints ``failed!`` and returns the ratio; most op-test
    call sites discard it, so the only record of the failure is a log line.
    The exit code is the thing being measured, so both sides run as a
    subprocess.
    """
    stock = _run_miniature_op_test("checkAllclose")
    assert "op test body completed" in stock.stdout, stock.stderr
    assert (
        "failed!" in stock.stdout + stock.stderr
    ), "the comparison is expected to report the mismatch it then discards"
    assert stock.returncode == 0, (
        "the shipped behaviour is expected to exit 0 here; if this now fails, "
        "the escape has been fixed and this test should be retired"
    )

    gated = _run_miniature_op_test("assertAllclose")
    assert "op test body completed" not in gated.stdout
    assert gated.returncode != 0, gated.stdout + gated.stderr


def test_checkallclose_returns_the_ratio_to_the_tuner():
    """``printLog=False`` is the tuner asking for a number, not a verdict: an
    invalid candidate is rejected by its ratio while the search continues."""
    ref = torch.ones(64, 128)
    assert checkAllclose(ref * 10.0, ref, printLog=False) == 1.0


# --------------------------------------------------------------------------
# Escape 2: the tuner's cosine score dilutes a localised defect.
# --------------------------------------------------------------------------


def test_dropped_rows_pass_the_tuner_cosine_gate():
    """A kernel that drops 17% of its output rows passes the whole-tensor score.

    The tuner flattens both tensors into one long vector, so the energy of the
    correct rows pays for the missing ones. Zeroing a fraction ``f`` of rows
    scores ``f / (2 - f)``, which stays under the 0.1 threshold until ``f``
    reaches 18%.
    """
    g = torch.Generator().manual_seed(0)
    ref = torch.randn(512, 128, generator=g, dtype=torch.float64)
    # Equal row energy, so the dilution matches the closed form exactly.
    ref = ref / ref.norm(dim=1, keepdim=True)

    dropped = int(0.17 * ref.shape[0])
    out = ref.clone()
    out[:dropped] = 0.0

    f = dropped / ref.shape[0]
    whole = _whole(ref.flatten(), out.flatten())
    assert abs(whole - f / (2 - f)) < 1e-9, (whole, f / (2 - f))
    assert (
        whole < COS_DIFF_THRESHOLD
    ), f"expected the shipped metric to accept, got {whole}"

    worst = worst_row_cos_diff(ref, out)
    assert worst == 1.0, worst
    assert worst > COS_DIFF_THRESHOLD


def test_dropped_stage1_route_fails_the_row_score():
    """Fused stage 1 is ``[token, topk, inter]``. Dropping one route per token
    must fail the row score.

    Collapsing only the leading dimension scores each token. Zeroing one
    route of every token then scores ``1 / (2 * topk - 1)``, which at
    ``topk=8`` is 0.067: under the 0.1 gate, and the same number as the
    whole-tensor score. ``as_rows`` is what the tuner uses after decoding,
    and it keeps the last dimension, so that dropped route scores 1.
    """
    token, topk, inter = 32, 8, 64
    g = torch.Generator().manual_seed(4)
    ref = torch.randn(token, topk, inter, generator=g, dtype=torch.float64)
    ref = ref / ref.norm(dim=-1, keepdim=True)
    out = ref.clone()
    out[:, 0, :] = 0

    whole = _whole(ref.flatten(), out.flatten())
    token_score = 1.0 / (2 * topk - 1)
    assert abs(whole - token_score) < 1e-9, (whole, token_score)
    assert whole < COS_DIFF_THRESHOLD

    # One row per token, routes flattened in.
    collapsed = worst_row_cos_diff(ref.reshape(token, -1), out.reshape(token, -1))
    assert abs(collapsed - token_score) < 1e-9, collapsed
    assert collapsed < COS_DIFF_THRESHOLD

    rows = as_rows(ref)
    assert rows.shape == (token * topk, inter)
    assert as_rows(ref.reshape(token, -1)).shape == (token, topk * inter)
    assert as_rows(ref.reshape(-1)) is None

    worst = worst_row_cos_diff(rows, as_rows(out))
    assert worst == 1.0, worst
    assert worst > COS_DIFF_THRESHOLD


def test_rowwise_metric_accepts_a_uniformly_good_result():
    """Per-row scoring must not reject small errors spread over every row."""
    g = torch.Generator().manual_seed(1)
    ref = torch.randn(256, 64, generator=g, dtype=torch.float64)
    out = ref + torch.randn(256, 64, generator=g, dtype=torch.float64) * 1e-3

    assert _whole(ref.flatten(), out.flatten()) < COS_DIFF_THRESHOLD
    assert worst_row_cos_diff(ref, out) < COS_DIFF_THRESHOLD


def test_rowwise_metric_checks_valid_zero_routes_and_ignores_padding():
    """A real route that quantizes to all zeros is checked; padding is not.

    The sorted stage-1 reference marks padding rows NaN, and
    ``sorted_stage1_cosine_diff_compare`` keeps rows that are not all NaN
    before scoring. Skipping zero reference rows inside the metric as well
    would drop those valid routes a second time, so a kernel that wrote ones
    into a zero route would score 1/255 and pass.
    """
    valid_rows, padding_rows, cols = 128, 4, 32
    ref = torch.ones(valid_rows + padding_rows, cols, dtype=torch.float64)
    ref[0] = 0.0
    ref[valid_rows:] = float("nan")
    out = ref.clone()
    out[valid_rows:] = 7.0  # whatever the kernel leaves in padding

    def score(ref, out):
        # The caller's filter in sorted_stage1_cosine_diff_compare.
        valid = ~torch.isnan(ref.float()).all(dim=-1)
        return worst_row_cos_diff(ref[valid], out[valid])

    assert score(ref, out) == 0.0

    corrupted = out.clone()
    corrupted[0] = 1.0
    whole = _whole(ref[:valid_rows].flatten(), corrupted[:valid_rows].flatten())
    assert whole < COS_DIFF_THRESHOLD, whole
    assert score(ref, corrupted) == 1.0

    dropped = out.clone()
    dropped[1] = 0.0
    assert score(ref, dropped) == 1.0


# Run in a child process: importing the tuner needs a GPU and sets torch's
# default device for the rest of the process.
_A16W_SORTED_CASE = """
import sys
import torch

sys.path.insert(0, "csrc/ck_gemm_moe_2stages_codegen")
try:
    import gemm_moe_tune as tune
    import mxfp4_v2_tune_utils as v2
except (ImportError, OSError, RuntimeError) as exc:
    print(f"SKIP {exc}")
    sys.exit(0)
torch.set_default_device("cpu")

# Two tokens, topk=1, one route each, then two padding rows (token id 2).
token = 2
ref = v2.v2_stage1_sorted_ref(
    torch.tensor([[[0.0, 0.0]], [[1.0, 1.0]]]),
    torch.tensor([[0], [1]]),
    torch.tensor([0, 1, token, token], dtype=torch.int32),
    torch.tensor([0, 1, 1, 1], dtype=torch.int32),
    4,
    token=token,
    inter_dim=2,
    bm_s1=1,
    max_sorted=4,
    mark_padding=True,
)
out = torch.nan_to_num(ref, nan=7.0)  # whatever the kernel leaves in padding
corrupted = out.clone()
corrupted[0] = 7.0
dropped = out.clone()
dropped[1] = 0.0
for res in (out, corrupted, dropped):
    print("SCORE", tune._a16w_sorted_cos(ref, res, printLog=False))
"""


def test_a16w_sorted_compare_checks_valid_zero_routes_and_ignores_padding():
    """The a16w sorted stage-1 comparator scores a routed row whose reference
    is all zero, and ignores padding.

    It used to treat every all-zero reference row as padding, so a kernel that
    wrote [7, 7] into a valid zero route scored 0.0. The reference now marks
    rows without a route NaN, from the sorting metadata.
    """
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", _A16W_SORTED_CASE],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    lines = proc.stdout.splitlines()
    skip = [line for line in lines if line.startswith("SKIP ")]
    if skip:
        print(f"skip  a16w sorted compare: tuner not importable ({skip[0][5:]})")
        return
    scores = [float(line.split()[1]) for line in lines if line.startswith("SCORE ")]
    # clean, corrupted valid zero route, dropped nonzero route
    assert scores == [0.0, 1.0, 1.0], scores


def test_rowwise_metric_scores_low_magnitude_rows():
    """A wrong row far below the mean energy still fails."""
    g = torch.Generator().manual_seed(5)
    ref = torch.randn(64, 32, generator=g, dtype=torch.float64)
    ref[0] *= 1e-4
    out = ref.clone()
    out[0] = 0.0

    assert worst_row_cos_diff(ref, out) == 1.0


def test_rowwise_metric_accepts_an_identical_low_magnitude_row():
    """A correct row scores 0 however small it is, and a dropped one still
    scores 1.

    The score is scale-invariant. A fixed absolute floor on its denominator
    made a row of 1e-8 over 32 columns score 0.9936 against itself, which
    rejects a correct tuning candidate.
    """
    ref = torch.ones(128, 32, dtype=torch.float64)
    ref[0] = 1e-8

    assert worst_row_cos_diff(ref, ref.clone()) == 0.0

    dropped = ref.clone()
    dropped[0] = 0.0
    assert worst_row_cos_diff(ref, dropped) == 1.0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all acceptance-escape tests passed")
