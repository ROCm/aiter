# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Legacy MoE dispatch must not change unless the golden snapshot is updated with it.

CPU only. Regenerate after an intentional change, and paste the changed keys it prints
into the PR:

    python tests/moe_dispatch/snapshot.py --update

NOTE: part of the aiter.moev2 migration (under active development, not graduated).
Please coordinate changes with the moev2 owners (@qli88). See aiter/moev2/README.md.
"""

import dataclasses
import os
import pathlib
import subprocess
import sys

_REPO = pathlib.Path(__file__).resolve().parents[1]
_SNAPSHOT = _REPO / "tests" / "moe_dispatch" / "snapshot.py"


def test_moe_metadata_defaults_are_frozen_snapshot_inputs():
    from aiter.moev2.execute.metadata import AsmMoeMode, MOEMetadata

    defaults = {
        field.name: field.default
        for field in dataclasses.fields(MOEMetadata)
        if field.default is not dataclasses.MISSING
    }
    assert defaults == {
        "run_1stage": False,
        "has_bias": False,
        "use_non_temporal_load": True,
        "fuse_quant": "",
        "stage2_has_bias": False,
        "flat": AsmMoeMode.SORTED,
        "output_aux": False,
        "prequant": True,
        "skip_inter_quant": False,
        "route_bucket": "",
        "expected_sorted_blocks": None,
        "min_sorted_blocks": None,
        "max_sorted_blocks": None,
        "full_impl": None,
    }


def test_snapshot_files_depend_on_their_content_only(tmp_path):
    from moe_dispatch import snapshot

    files = sorted(snapshot.GOLDEN_DIR.rglob("*.gz"))
    assert files
    for path in files:
        header = path.read_bytes()[:10]
        # Byte 3 holds the flags (0x08: a file name follows); bytes 4-7 the mtime.
        assert header[3] & 0x08 == 0 and header[4:8] == bytes(4), (
            f"{path.name}: gzip header carries a file name or mtime; rewrite it with "
            "tests/moe_dispatch/snapshot.py"
        )
    data = b'{"format": 1}\n'
    snapshot._write_gz(tmp_path / "a.jsonl.gz", data)
    snapshot._write_gz(tmp_path / "b.jsonl.gz.tmp", data)
    assert (tmp_path / "a.jsonl.gz").read_bytes() == (
        tmp_path / "b.jsonl.gz.tmp"
    ).read_bytes()


# Prints what each side reads from the swiglu_limit table in the snapshot harness:
# legacy's table file, v2's limit tags and the sha256 of the files they come from, and
# the limit keys of gfx950.
_LIMIT_TABLES = """
import json, sys

sys.path[:0] = sys.argv[1:3]
from moe_dispatch import snapshot

snapshot._setup()
from aiter.jit.core import AITER_CONFIGS
from aiter.moev2.dispatch import tuned_table
from moe_dispatch import arch_sim

legacy = AITER_CONFIGS.AITER_CONFIG_FMOE_SWIGLU_LIMIT_FILE
with arch_sim.simulated_arch("gfx950") as (gfx, cu_num):
    labels = [k.label() for k in snapshot.dispatch_keys(gfx, cu_num)]
    tags = sorted(tuned_table._default_limit())
print(json.dumps({
    "legacy": legacy,
    "legacy_text": open(legacy).read(),
    "tags": tags,
    "v2_sha256": tuned_table._shipped_limit()[1],
    "limit_keys": [label for label in labels if label.startswith("limit|")],
}))
"""


def test_both_sides_read_the_frozen_swiglu_limit_table():
    """Legacy reads the swiglu_limit table by default, for a SiLU limit: the harness
    gives legacy its frozen copy and v2 that copy's conversion, and the key grid has a
    key per row of it."""
    import csv
    import hashlib
    import io
    import json

    from moe_dispatch import snapshot

    result = subprocess.run(
        [sys.executable, "-c", _LIMIT_TABLES, str(_REPO / "tests"), str(_REPO)],
        cwd=_REPO,
        capture_output=True,
        text=True,
        check=True,
        timeout=900,
    )
    read = json.loads(result.stdout.splitlines()[-1])
    frozen = snapshot.read_input(snapshot.FROZEN_TABLES["swiglu_limit"]).decode()
    converted = snapshot.read_input(snapshot.FROZEN_CONVERTED["swiglu_limit"])
    assert pathlib.Path(read["legacy"]).name == snapshot.FROZEN_TABLES["swiglu_limit"]
    assert read["legacy_text"] == frozen
    assert read["v2_sha256"] == hashlib.sha256(converted).hexdigest()
    rows = list(csv.DictReader(io.StringIO(frozen)))
    tags = {r["_tag"] for r in rows if not r["_tag"].endswith(";flydsl_fallback")}
    assert read["tags"] == sorted(tags)
    gfx950 = [r for r in rows if r["gfx"] == "gfx950" and r["_tag"] in tags]
    assert gfx950 and len(set(read["limit_keys"])) == len(gfx950)
    limits = {r["_tag"].removeprefix("swiglu_limit=") for r in gfx950}
    assert {
        label.split("|limit=")[1].split("|")[0] for label in read["limit_keys"]
    } == limits


def test_legacy_dispatch_matches_golden_snapshot():
    result = subprocess.run(
        [sys.executable, str(_SNAPSHOT), "--check"],
        cwd=_REPO,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
    )
    lines = [ln for ln in result.stdout.splitlines() if not ln.startswith("[aiter]")]
    # A wide dispatch change lists ~30k keys per arch; the CLI prints them all.
    cap = 200
    if len(lines) > cap:
        more = f"... {len(lines) - cap} more lines"
        lines = lines[:cap] + [f"{more}: run tests/moe_dispatch/snapshot.py --check"]
    report = "\n".join(lines)
    assert result.returncode == 0, (
        f"{report}\n{result.stderr[-3000:]}\n"
        "Legacy MoE dispatch changed. If intended, run "
        "`python tests/moe_dispatch/snapshot.py --update` and paste the changes it "
        "prints into the PR."
    )
