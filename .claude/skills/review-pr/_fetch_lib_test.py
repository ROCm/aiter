# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""head_images (_fetch_lib.sh) maps `_scope.py head-images`' exit to the fetch's: 0 goes
on, 4 (git could not name the PR's files) goes on with a note and no head images, and
any other exit (a write that failed) stops the fetch."""
import pathlib
import subprocess

import pytest

HERE = pathlib.Path(__file__).resolve().parent


def head_images(tmp_path, exit_code):
    """head_images run against a _scope.py that only exits `exit_code`."""
    skills = tmp_path / "skills"
    (skills / "review-pr").mkdir(parents=True)
    (skills / "review-pr" / "_scope.py").write_text(f"import sys\nsys.exit({exit_code})\n")
    work = tmp_path / "work"
    work.mkdir()
    step = (
        f". {HERE / '_fetch_lib.sh'}\n"
        f"WORK={work} SKILLS_ROOT={skills}\n"
        "head_images\n"
    )
    return subprocess.run(["bash", "-c", step], capture_output=True, text=True)


@pytest.mark.parametrize(
    "exit_code, rc, said",
    [
        (0, 0, ""),
        (4, 0, "note: git could not name the PR's files; no head images for the agents"),
        (1, 1, "head images could not be written (exit 1)"),
        (3, 1, "head images could not be written (exit 3)"),
    ],
)
def test_head_images_goes_on_only_where_nothing_failed_to_write(
    tmp_path, exit_code, rc, said
):
    p = head_images(tmp_path, exit_code)
    assert p.returncode == rc
    assert p.stderr.strip() == said
