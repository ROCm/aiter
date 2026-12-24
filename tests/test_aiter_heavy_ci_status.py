import importlib.util
from pathlib import Path


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / ".github"
    / "scripts"
    / "aiter_heavy_ci_status.py"
)
spec = importlib.util.spec_from_file_location("aiter_heavy_ci_status", MODULE_PATH)
aiter_heavy_ci_status = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(aiter_heavy_ci_status)


def test_triton_split_test_times_require_triton_tests():
    should_run, reason = aiter_heavy_ci_status.triton_tests_required(
        {}, [".github/split-test-times/triton.tsv"]
    )

    assert should_run is True
    assert reason == "matching-changed-files"


def test_aiter_split_test_times_do_not_require_triton_tests():
    should_run, reason = aiter_heavy_ci_status.triton_tests_required(
        {}, [".github/split-test-times/aiter.tsv"]
    )

    assert should_run is False
    assert reason == "no-triton-changes"
