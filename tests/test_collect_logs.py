"""CPU-only tests of .github/scripts/collect_logs.py, the step summary writer."""

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / ".github" / "scripts" / "collect_logs.py"

# What the workflow step appends to its summary before it runs the script.
HEADER = "Aiter Operator Tests Summary:\n"
BUDGET = 1000 * 1024  # GitHub's limit is 1024 KiB
PADDING = "x" * 200


def _table(name, rows):
    return [
        f"[aiter] {name} summary (markdown):",
        "|    | case | status |",
        "|---:|:-----|:-------|",
        *rows,
        "",
    ]


def _rows(count, status="PASS"):
    return [f"| {i} | {PADDING} | {status} |" for i in range(count)]


def _step_summary(tmp_path, log_lines, before=HEADER):
    """Run the script as the workflow does and return the step summary."""
    log = tmp_path / "latest_test.log"
    log.write_text("".join(f"{line}\n" for line in log_lines), encoding="utf-8")
    summary = tmp_path / "step_summary.md"
    summary.write_text(before, encoding="utf-8")
    with summary.open("ab") as out:
        subprocess.run(
            [sys.executable, str(SCRIPT), str(log)],
            stdout=out,
            env={**os.environ, "GITHUB_STEP_SUMMARY": str(summary)},
            check=True,
        )
    return summary.read_bytes()


def test_summary_under_the_limit_is_unchanged(tmp_path):
    log = [
        "Running test: op_tests/test_a.py",
        *_table("first", ["|  0 | a    | ✅     |"]),
        *_table("second", ["|  0 | b    | failed |"]),
        "❌ Test failed: op_tests/test_a.py",
        "Failed test files (shard 0):",
        "  op_tests/test_a.py",
    ]
    expected = (
        "Aiter Operator Tests Summary:\n"
        "[aiter] first summary (markdown):\n"
        "|    | case | status |\n"
        "|---:|:-----|:-------|\n"
        "|  0 | a    | ✅     |\n"
        "\n"
        "[aiter] second summary (markdown):\n"
        "|    | case | status |\n"
        "|---:|:-----|:-------|\n"
        "|  0 | b    | failed |\n"
    )
    assert _step_summary(tmp_path, log) == expected.encode()


def test_oversized_summary_is_bounded_and_keeps_failures(tmp_path):
    failing = [
        "| 1 | a | FAIL |",
        "| 2 | b | failed (nan) |",
        "| 3 | c | ❌ |",
        "| 4 | d | BUG |",
    ]
    log = [
        *_table("huge", _rows(15000)),  # about 3 MB
        *_table("small", ["| 0 | ok | PASS |"]),
        *_table("last", _rows(6000) + failing),  # failures come last
        "❌ Test failed: op_tests/test_a.py",
        "Failed test files (shard 1):",
        "  op_tests/test_a.py",
        "  test_mla.py -c 16384 -b 4",
    ]

    summary = _step_summary(tmp_path, log)

    assert len(summary) <= BUDGET
    text = summary.decode()
    assert text.startswith(HEADER)
    assert "2 failed test file(s), 4 failing table row(s)" in text
    assert "- `op_tests/test_a.py`\n- `test_mla.py -c 16384 -b 4`\n" in text
    assert "\n".join(failing) + "\n" in text
    assert "2 of 3 tables left out" in text
    assert "`latest_test.log`" in text
    # Only the small table is whole; of the others, only failing rows remain.
    assert "[aiter] huge summary" not in text
    assert text.count("| PASS |") == 1
    assert text.index("Failures first") < text.index("tables left out")
    assert text.index("tables left out") < text.index("[aiter] small summary")


def test_failures_over_the_limit_are_cut_and_counted(tmp_path):
    rows = _rows(15000, status="FAIL")  # about 3 MB of failing rows
    log = [
        *_table("broken", rows),
        "Failed test files (shard 0):",
        "  op_tests/test_b.py",
    ]

    summary = _step_summary(tmp_path, log)

    assert BUDGET - 512 < len(summary) <= BUDGET  # as many rows as fit
    text = summary.decode()
    assert "1 failed test file(s), 15000 failing table row(s)" in text
    assert "- `op_tests/test_b.py`" in text
    assert rows[0] in text
    assert rows[-1] not in text
    assert "1 of 1 tables left out" in text


def test_earlier_summary_content_counts_against_the_limit(tmp_path):
    before = HEADER + "e" * (900 * 1024) + "\n"
    log = [
        *_table("wide", _rows(1000)),  # about 200 KB: too much after `before`
        *_table("small", ["| 0 | ok | PASS |"]),
    ]

    summary = _step_summary(tmp_path, log, before=before)

    assert len(summary) <= BUDGET
    text = summary.decode()
    assert "1 of 2 tables left out" in text
    assert "[aiter] small summary" in text
    assert "Failures first" not in text


def test_status_lines_name_failures_when_the_run_stops_early(tmp_path):
    log = [
        *_table("huge", _rows(15000)),
        "❌ Test failed: op_tests/test_c.py",
        "✅ Test passed: op_tests/test_d.py",
        (
            "❌ Test failed (unexpected non-strict accuracy failures not in known "
            "allowlist): op_tests/test_e.py"
        ),
    ]

    text = _step_summary(tmp_path, log).decode()

    assert "2 failed test file(s), 0 failing table row(s)" in text
    assert "- `op_tests/test_c.py`\n- `op_tests/test_e.py`\n" in text
    assert "test_d.py" not in text
