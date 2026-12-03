# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
"""Planted defects that today's acceptance gates accept, and the gates that catch them.

Every test here asserts *both* halves of a claim:

1. a deliberately broken result passes the gate AITER ships today, and
2. the same broken result fails the gate this branch adds.

Asserting the first half matters as much as the second. It is what makes the
claim falsifiable, and it means that if the shipped gate is ever tightened
elsewhere, these tests fail and say so rather than quietly becoming vacuous.

Two escapes are covered, one per acceptance mechanism:

* ``test_mismatch_does_not_fail_the_process`` -- the verdict is computed and
  discarded, so a wrong kernel exits 0.
* ``test_dropped_rows_pass_the_tuner_cosine_gate`` -- the tuner's whole-tensor
  score dilutes a defect confined to a few rows.

CPU only. No kernels, no GPU, no build.
"""

import contextlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from aiter.test_common import (
    _STRICT_ALLCLOSE_ENV,
    _strict_allclose_default,
    checkAllclose,
)
from aiter.utility.cos_diff import (
    COS_DIFF_THRESHOLD,
    _whole,
    as_rows,
    combined_cos_diff,
    worst_row_cos_diff,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# What op_tests/test_moe.py compares against, before this branch.
SHIPPED_MOE_RTOL, SHIPPED_MOE_ATOL = 0.01, 100

# checkAllclose accepts up to this fraction of mismatching elements.
TOL_ERR_RATIO = 0.05


def _moe_like_reference(max_abs, rows=512, cols=128, seed=0):
    """bf16 activations whose largest magnitude is ``max_abs``."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, cols, generator=g, dtype=torch.float32)
    x = x / x.abs().max() * max_abs
    return x.to(torch.bfloat16)


# --------------------------------------------------------------------------
# Escape 1: a failing comparison does not fail the build.
# --------------------------------------------------------------------------

# A miniature op_test with the shape of a real one: build tensors, compare,
# fall off the end of the script. Every element is wrong by 10x.
_MINIATURE_OP_TEST = """
import torch
from aiter.test_common import checkAllclose

ref = torch.ones(64, 128)
out = ref * 10.0
checkAllclose(out, ref, msg="planted defect ")
print("op test body completed")
"""


def _run_miniature_op_test(strict):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["AITER_STRICT_ALLCLOSE"] = "1" if strict else "0"
    return subprocess.run(
        [sys.executable, "-c", _MINIATURE_OP_TEST],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_mismatch_does_not_fail_the_process():
    """A kernel that is wrong in every element still exits 0.

    This is the escape that makes the other two reachable: even when the
    comparison does print ``failed!``, nothing downstream observes it. The
    ``op_tests/test_*.py`` files CI collects hold hundreds of ``checkAllclose``
    call sites and no ``assertAllclose`` at all, and the overwhelming majority
    discard the returned ratio, so the only record of the failure is a line in
    a log that no CI job reads.

    Only the stock side needs a subprocess: the exit code is the thing being
    measured and it cannot be observed in-process. That strict mode raises is
    covered in-process by the next test.
    """
    stock = _run_miniature_op_test(strict=False)
    assert "op test body completed" in stock.stdout, stock.stderr
    assert (
        "failed!" in stock.stdout + stock.stderr
    ), "the comparison is expected to report the mismatch it then discards"
    assert stock.returncode == 0, (
        "the shipped behaviour is expected to exit 0 here; if this now fails, "
        "the escape has been fixed and this test should be retired"
    )


def test_strict_flag_raises_without_touching_the_call_site():
    """The same switch, in-process, via the explicit argument."""
    ref = torch.ones(64, 128)
    out = ref * 10.0

    # Default: returns the verdict instead of acting on it.
    assert checkAllclose(out, ref, printLog=False) == 1.0

    try:
        checkAllclose(out, ref, strict=True)
    except AssertionError:
        pass
    else:
        raise AssertionError("strict=True should have raised")


# A file that loops over shapes, as the real op_tests do. Every case is wrong,
# so a strict mode that stopped at the first one would report a single failure
# and never reach the summary line.
_LOOPING_OP_TEST = """
import torch
from aiter.test_common import checkAllclose

for shape in (8, 16, 32, 64):
    ref = torch.ones(shape)
    checkAllclose(ref * 10.0, ref, msg=f"shape={shape} ")

print("op test summary table")
"""


def _run_looping_op_test(strict_value):
    """Run the looping test as a real file, so argv[0] carries its name."""
    path = Path(tempfile.gettempdir()) / "test_aiter_strict_loop.py"
    path.write_text(_LOOPING_OP_TEST, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env.pop("AITER_STRICT_ALLCLOSE", None)
    # The CI runner exports this for the file it is running, i.e. this one. The
    # child is a different file and must be identified by its own argv[0].
    env.pop("AITER_TEST_FILE", None)
    if strict_value is not None:
        env["AITER_STRICT_ALLCLOSE"] = strict_value
    return subprocess.run(
        [sys.executable, str(path)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_strict_reports_every_failure_not_just_the_first():
    """Deferred failure: the file runs to the end, then the process fails.

    Raising at the first mismatch would hide the rest of a file that loops over
    shapes, so a survey of what fails today would undercount and fixing them
    would take one rerun per failure.

    ``sys.exit`` and ``raise SystemExit`` do not work from an atexit handler --
    both leave the exit code at 0 -- which is why the implementation uses
    ``os._exit`` after flushing.
    """
    r = _run_looping_op_test("test_aiter_strict_loop.py")
    out = r.stdout + r.stderr

    assert (
        r.returncode == 1
    ), f"expected a failing exit, got {r.returncode}: {out[-500:]}"
    assert out.count("failed!") == 4, "all four cases should have run and reported"
    assert "op test summary table" in out, "the file's own summary should still print"
    assert "4 comparison(s) failed" in out, "the summary should name the total"
    for shape in (8, 16, 32, 64):
        assert f"shape={shape}" in out, f"case {shape} missing from the report"


def test_strict_opt_in_leaves_other_files_alone():
    """The same looping file, with a different file named, is untouched."""
    r = _run_looping_op_test("test_some_other_file.py")
    out = r.stdout + r.stderr
    assert r.returncode == 0, out[-500:]
    assert out.count("failed!") == 4, "the comparisons still report as they do today"
    assert "comparison(s) failed" not in out


@contextlib.contextmanager
def _strict_selection(argv0, test_file=None):
    """Set the inputs that decide which file strict mode believes it is in, and
    restore them.

    AITER_TEST_FILE is always set or cleared explicitly. aiter_test.sh exports
    it for the file it runs, which is this one, so a test that only sets argv
    would otherwise be overridden by the runner's value in CI.
    """
    names = (_STRICT_ALLCLOSE_ENV, "AITER_TEST_FILE")
    saved_argv, saved_env = sys.argv, {k: os.environ.get(k) for k in names}
    try:
        sys.argv = [argv0]
        os.environ.pop(_STRICT_ALLCLOSE_ENV, None)
        os.environ.pop("AITER_TEST_FILE", None)
        if test_file is not None:
            os.environ["AITER_TEST_FILE"] = test_file
        yield
    finally:
        sys.argv = saved_argv
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_strict_opt_in_is_per_file():
    """The switch names the files it applies to, so adoption can be gradual.

    Enabling it everywhere at once would have turned 13 of 17 shards red on a
    recent green run, 79% of that in files whose own accuracy criterion had
    already passed. Naming files lets each one be gated when its tolerances are
    known to be right.

    Run by hand, so the file is identified by argv[0]; the runner's
    AITER_TEST_FILE is covered by the two tests after this one.
    """
    with _strict_selection("op_tests/test_mine.py"):
        for value, expected in (
            (None, False),
            ("", False),
            ("0", False),
            ("test_other.py", False),
            ("test_mine.py", True),
            ("test_other.py,test_mine.py", True),
            ("op_tests/test_mine.py", True),  # a path is matched by basename
            ("1", True),  # the blunt form, for surveying
        ):
            os.environ.pop(_STRICT_ALLCLOSE_ENV, None)
            if value is not None:
                os.environ[_STRICT_ALLCLOSE_ENV] = value
            assert _strict_allclose_default() is expected, value

        # A file not named by the switch keeps the shipped behaviour.
        os.environ[_STRICT_ALLCLOSE_ENV] = "test_other.py"
        assert checkAllclose(torch.ones(8) * 10.0, torch.ones(8), printLog=False) == 1.0


def test_strict_file_name_comes_from_the_runner_export():
    """aiter_test.sh exports AITER_TEST_FILE because under pytest or torchrun
    argv[0] is the launcher, not the test file. The export wins over argv[0]."""
    # Launcher in argv[0], the runner's export names the file: gated.
    with _strict_selection("/usr/bin/pytest", test_file="op_tests/test_mine.py"):
        os.environ[_STRICT_ALLCLOSE_ENV] = "test_mine.py"
        assert _strict_allclose_default() is True
        os.environ[_STRICT_ALLCLOSE_ENV] = "test_other.py"
        assert _strict_allclose_default() is False

    # The export wins even when argv[0] happens to name a gated file.
    with _strict_selection("op_tests/test_mine.py", test_file="op_tests/test_x.py"):
        os.environ[_STRICT_ALLCLOSE_ENV] = "test_mine.py"
        assert _strict_allclose_default() is False


def test_strict_file_name_falls_back_to_argv_without_the_export():
    """Run by hand there is no export, so argv[0] identifies the file. A
    launcher in argv[0] and no export names nothing, which is why the runner
    exports it."""
    with _strict_selection("op_tests/test_mine.py"):
        os.environ[_STRICT_ALLCLOSE_ENV] = "test_mine.py"
        assert _strict_allclose_default() is True

    with _strict_selection("/usr/bin/pytest"):
        os.environ[_STRICT_ALLCLOSE_ENV] = "test_mine.py"
        assert _strict_allclose_default() is False


def test_nan_hides_under_the_mismatch_ratio():
    """A ratio gate cannot see NaN, however much of the tensor is NaN.

    ``tol_err_ratio`` allows 5% of elements to miss. On a realistically sized
    MoE output that is 26,214 elements, so a kernel can emit that many NaNs and
    the comparison still reports a pass.
    """
    ref = _moe_like_reference(max_abs=1928.0, rows=128, cols=4096)
    poisoned = ref.clone()
    poisoned.view(-1)[: int(TOL_ERR_RATIO * ref.numel())] = float("nan")

    shipped = checkAllclose(
        poisoned, ref, rtol=SHIPPED_MOE_RTOL, atol=SHIPPED_MOE_ATOL, printLog=False
    )
    assert shipped <= TOL_ERR_RATIO, shipped

    try:
        checkAllclose(
            poisoned, ref, rtol=SHIPPED_MOE_RTOL, atol=SHIPPED_MOE_ATOL, strict=True
        )
    except AssertionError as exc:
        assert "non-finite" in str(exc), exc
    else:
        raise AssertionError("strict mode should reject NaN regardless of the ratio")


def test_matching_infs_never_reach_the_mismatch_count():
    """Inf is invisible to a ratio gate for a different reason than NaN.

    ``torch.isclose(inf, inf)`` is True, so a kernel that returns Inf wherever
    the reference is Inf produces no mismatching elements at all -- the ratio
    is 0 and the comparison reports ``passed~``. Nothing a ``tol_err_ratio``
    does can catch that, which is why strict mode tests finiteness before it
    looks at the mismatch count.
    """
    ref = _moe_like_reference(max_abs=1928.0, rows=64, cols=128)
    ref.view(-1)[:16] = float("inf")

    assert checkAllclose(ref.clone(), ref, printLog=False) == 0

    try:
        checkAllclose(ref.clone(), ref, strict=True)
    except AssertionError as exc:
        assert "non-finite" in str(exc), exc
    else:
        raise AssertionError("strict mode should reject matching Infs")


def test_strict_leaves_a_passing_comparison_alone():
    """Opt-in must not turn correct results into failures."""
    ref = torch.ones(64, 128)
    assert checkAllclose(ref, ref.clone(), strict=True) == 0


def test_strict_does_not_disturb_the_tuner_ranking_path():
    """``printLog=False`` is the autotuner asking for a number, not a verdict.

    Raising there would abort tuning instead of rejecting one candidate, so the
    environment switch deliberately does not reach it.
    """
    ref = torch.ones(64, 128)
    out = ref * 10.0
    os.environ["AITER_STRICT_ALLCLOSE"] = "1"
    try:
        assert checkAllclose(out, ref, printLog=False) == 1.0
    finally:
        os.environ.pop("AITER_STRICT_ALLCLOSE", None)


# --------------------------------------------------------------------------
# Escape 3: the tuner's cosine score dilutes a localised defect.
# --------------------------------------------------------------------------


def test_dropped_rows_pass_the_tuner_cosine_gate():
    """A kernel that drops 17% of its output rows is still selected as best.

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

    # The axis this used to score: one row per token, routes flattened in.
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


def test_rowwise_scoring_is_opt_in_and_can_only_tighten():
    """``combined_cos_diff`` is what the tuner calls; check the switch and the
    monotonicity it promises."""
    g = torch.Generator().manual_seed(3)
    ref = torch.randn(128, 32, generator=g, dtype=torch.float64)
    ref = ref / ref.norm(dim=1, keepdim=True)
    out = ref.clone()
    out[:16] = 0.0
    whole = _whole(ref.flatten(), out.flatten())

    os.environ.pop("AITER_MOE_COS_DIFF_ROWWISE", None)
    assert combined_cos_diff(ref, out, whole) == whole

    os.environ["AITER_MOE_COS_DIFF_ROWWISE"] = "1"
    try:
        tightened = combined_cos_diff(ref, out, whole)
        assert tightened == 1.0, tightened
        assert tightened >= whole
        # Mismatched shapes fall back rather than guessing a row axis.
        assert combined_cos_diff(ref, out[:, :16], whole) == whole
        assert combined_cos_diff(None, out, whole) == whole
    finally:
        os.environ.pop("AITER_MOE_COS_DIFF_ROWWISE", None)


def test_rowwise_metric_checks_valid_zero_routes_and_ignores_padding():
    """A real route that quantizes to all zeros is checked; padding is not.

    The sorted stage-1 reference marks padding rows NaN, and
    ``sorted_stage1_cosine_diff_compare`` keeps rows that are not all NaN
    before scoring. Skipping zero reference rows inside the metric as well
    dropped those valid routes a second time, so a kernel that wrote ones into
    a zero route scored 1/255 and passed.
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

    # Same through the entry point the tuner calls.
    os.environ["AITER_MOE_COS_DIFF_ROWWISE"] = "1"
    try:
        whole = _whole(ref.flatten(), ref.flatten())
        assert combined_cos_diff(ref, ref.clone(), whole) == 0.0
    finally:
        os.environ.pop("AITER_MOE_COS_DIFF_ROWWISE", None)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all acceptance-escape tests passed")
