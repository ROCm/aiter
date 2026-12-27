# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Reuse prebuilt aiter/jit modules from a compatible main wheel."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import zipfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


def get_json(url: str, *, token: str | None = None, timeout: int = 60):
    headers = {}
    if token:
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
    with urlopen(Request(url, headers=headers), timeout=timeout) as response:
        return json.load(response)


def download_json(url: str, out: Path) -> bool:
    try:
        with urlopen(url, timeout=60) as response:
            if response.status != 200:
                return False
            out.write_bytes(response.read())
        return True
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        code = getattr(exc, "code", "error")
        print(f"::notice::Could not download {url} ({code})")
        return False


def find_embedded_record(reuse_dir: Path) -> bool:
    api = os.environ["GITHUB_API_URL"]
    repo = os.environ["GITHUB_REPOSITORY"]
    token = os.environ["GH_TOKEN"]
    wanted = os.environ["BUILD_INPUT_HASH"]
    base = os.environ["PR_BASE_SHA"]
    pyver = os.environ["PYTHON_VERSION"]
    tag = "cp" + pyver.replace(".", "")
    index = os.environ["AITER_MAIN_WHEEL_INDEX"]

    runs = get_json(
        f"{api}/repos/{repo}/actions/workflows/aiter-test.yaml/runs"
        "?branch=main&event=push&status=success&per_page=50",
        token=token,
    ).get("workflow_runs", [])
    for run in runs:
        commit = run.get("head_sha")
        if not commit:
            continue
        try:
            cmp = get_json(f"{api}/repos/{repo}/compare/{commit}...{base}", token=token)
            if cmp.get("status") not in {"ahead", "identical"}:
                continue
            manifest = get_json(f"{index}/commits/{commit}/latest.json")
            wheel = manifest.get("wheels", {}).get(tag)
            if not isinstance(wheel, dict) or wheel.get("build_input_hash") != wanted:
                continue
            record = wheel.get("build_input_record")
            if record is None or record.get("wheel_name") != wheel.get("wheel_name"):
                continue
            record.update(
                wheel_url=wheel.get("wheel_url"),
                wheel_sha256=wheel.get("wheel_sha256"),
            )
            if not record.get("wheel_url") or not record.get("wheel_sha256"):
                continue
            (reuse_dir / "record.json").write_text(json.dumps(record, indent=2) + "\n")
            print(
                "Found reusable main wheel record from successful main run "
                f"{run['id']} at {commit}"
            )
            return True
        except (
            HTTPError,
            URLError,
            TimeoutError,
            OSError,
            ValueError,
            KeyError,
        ) as exc:
            print(f"::notice::Skipping main run {run.get('id')} ({commit[:8]}): {exc}")
    return False


def load_and_stage_record(reuse_dir: Path) -> tuple[dict, str]:
    record = json.loads((reuse_dir / "record.json").read_text())
    commit = str(record.get("commit", ""))
    if not re.fullmatch(r"[0-9a-f]{40}", commit) or not all(
        isinstance(record.get(k), dict) for k in ("env", "codegen")
    ):
        raise RuntimeError(
            f"Record has no valid commit, build environment or codegen digest: {commit!r}"
        )
    Path(".aiter-record-env.json").write_text(json.dumps(record["env"]))
    Path(".aiter-record-codegen.json").write_text(json.dumps(record["codegen"]))
    return record, commit


def validate_record_commit(commit: str) -> None:
    api = os.environ["GITHUB_API_URL"]
    repo = os.environ["GITHUB_REPOSITORY"]
    token = os.environ["GH_TOKEN"]
    status = ""
    try:
        status = get_json(
            f"{api}/repos/{repo}/compare/{commit}...main", token=token
        ).get("status", "")
    except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
        print(f"::notice::Could not compare {commit} against main: {exc}")
    if status not in {"ahead", "identical"}:
        raise RuntimeError(
            f"The record's commit {commit} is not on main ({status or 'unknown'})"
        )
    subprocess.run(
        ["git", "fetch", "-q", "--no-tags", "--depth=1", "origin", commit], check=True
    )


def validate_rehash(commit: str) -> None:
    Path(".aiter-record-rehash").unlink(missing_ok=True)
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--pull=never",
            "--network=none",
            "-v",
            f"{os.environ['GITHUB_WORKSPACE']}:/workspace",
            "-w",
            "/workspace",
            os.environ["DOCKER_IMAGE"],
            "bash",
            "-lc",
            (
                'git config --global --add safe.directory "*" && '
                'python3 .github/scripts/aiter_build_input_hash.py --rev "$1" '
                "--env .aiter-record-env.json --codegen .aiter-record-codegen.json "
                "> .aiter-record-rehash"
            ),
            "_",
            commit,
        ],
        check=False,
    )
    rehash = (
        Path(".aiter-record-rehash").read_text().strip()
        if Path(".aiter-record-rehash").is_file()
        else ""
    )
    if rehash != os.environ["BUILD_INPUT_HASH"]:
        raise RuntimeError(
            f"{commit} hashes to {rehash!r}, not {os.environ['BUILD_INPUT_HASH']}"
        )


def validate_and_extract_wheel(record: dict, reuse_dir: Path) -> str:
    index = os.environ["AITER_MAIN_WHEEL_INDEX"]
    want = os.environ["BUILD_INPUT_HASH"]
    tag = "cp" + os.environ["PYTHON_VERSION"].replace(".", "")
    archs = [a for a in os.environ["GPU_ARCHS"].split(";") if a]

    if record.get("build_input_hash") != want:
        raise RuntimeError(
            f"Record is for {record.get('build_input_hash')}, not {want}"
        )
    if record.get("python_tag") != tag:
        raise RuntimeError(f"Main wheel is {record.get('python_tag')}, not {tag}")
    built = record.get("gpu_archs") or []
    extra = [a for a in built if a not in archs]
    if (
        [a for a in built if a in archs] != archs
        or set(extra) - {"gfx942"}
        or built[-1] != archs[-1]
    ):
        raise RuntimeError(f"Main wheel targets {built}, this build {archs}")

    url, name, sha = record["wheel_url"], record["wheel_name"], record["wheel_sha256"]
    if (
        not re.fullmatch(r"amd_aiter-[A-Za-z0-9_.+-]+\.whl", name)
        or url != f"{index}/{quote(name, safe='')}"
        or not re.fullmatch(r"[0-9a-f]{64}", sha)
    ):
        raise RuntimeError(f"Unexpected record: {record}")
    print(f"Main wheel {name} from {record.get('commit')}")

    wheel = reuse_dir / name
    for attempt in range(3):
        try:
            with urlopen(url, timeout=600) as response, open(wheel, "wb") as f:
                shutil.copyfileobj(response, f, 1 << 20)
            break
        except OSError as exc:
            print(f"Download attempt {attempt + 1} failed: {exc}")
            if attempt == 2:
                raise
            time.sleep(10)

    digest = hashlib.sha256()
    with open(wheel, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != sha:
        raise RuntimeError(f"{name}: SHA-256 {digest.hexdigest()} != {sha}")

    with zipfile.ZipFile(wheel) as zf:
        kernels = [n for n in zf.namelist() if re.fullmatch(r"aiter/jit/[^/]+\.so", n)]
        if len(kernels) < 10:
            raise RuntimeError(f"{name} carries only {len(kernels)} compiled modules")
        for kernel in kernels:
            with zf.open(kernel) as src, open(
                reuse_dir / "so" / Path(kernel).name, "wb"
            ) as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
    print(f"Extracted {len(kernels)} compiled modules from {name}")
    return str(record.get("commit"))


def append(path: str, text: str) -> None:
    if path:
        with open(path, "a") as f:
            f.write(text)


def main() -> int:
    if list(Path("aiter/jit").glob("*.so")):
        print("::warning::aiter/jit already holds compiled modules; not reusing")
        return 1

    reuse_dir = Path(os.environ["RUNNER_TEMP"]) / "aiter-wheel-reuse"
    shutil.rmtree(reuse_dir, ignore_errors=True)
    shutil.rmtree(reuse_dir / "so", ignore_errors=True)
    (reuse_dir / "so").mkdir(parents=True)
    done = False
    try:
        url = (
            f"{os.environ['AITER_MAIN_WHEEL_INDEX']}/build-inputs/"
            f"{os.environ['BUILD_INPUT_HASH']}.json"
        )
        if not download_json(url, reuse_dir / "record.json"):
            print(
                "::notice::No indexed main wheel was found for these inputs "
                f"({os.environ['BUILD_INPUT_HASH']}); checking recent successful "
                f"main wheels before {os.environ['PR_BASE_SHA']}"
            )
            if not find_embedded_record(reuse_dir):
                print(
                    "::notice::No reusable main wheel record was found for these "
                    "inputs; running the full prebuild"
                )
                return 1

        record, commit = load_and_stage_record(reuse_dir)
        validate_record_commit(commit)
        try:
            validate_rehash(commit)
        finally:
            Path(".aiter-record-env.json").unlink(missing_ok=True)
            Path(".aiter-record-codegen.json").unlink(missing_ok=True)
            Path(".aiter-record-rehash").unlink(missing_ok=True)
        wheel_commit = validate_and_extract_wheel(record, reuse_dir)

        jit_dir = Path("aiter/jit")
        for so in sorted((reuse_dir / "so").glob("*.so")):
            shutil.copy2(so, jit_dir / so.name)
        reused = sorted(so.name for so in (reuse_dir / "so").glob("*.so"))
        Path(".aiter-reused-kernels.txt").write_text("\n".join(reused) + "\n")
        append(os.environ.get("GITHUB_OUTPUT", ""), "reused=true\n")
        append(
            os.environ.get("GITHUB_STEP_SUMMARY", ""),
            "## Aiter wheel\n\n"
            f"Reused {len(reused)} compiled modules of the main wheel built at "
            f"{wheel_commit}\n"
            f"from the same build inputs ({os.environ['BUILD_INPUT_HASH']}); "
            "the prebuild is skipped.\n"
            "To build from source, add the ci:full-build label, then push a commit.\n",
        )
        done = True
        return 0
    except (
        HTTPError,
        URLError,
        TimeoutError,
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
    ) as exc:
        print(f"::warning::{exc}; running the full prebuild")
        return 1
    finally:
        if not done:
            for so in Path("aiter/jit").glob("*.so"):
                so.unlink(missing_ok=True)
            Path(".aiter-reused-kernels.txt").unlink(missing_ok=True)
        shutil.rmtree(reuse_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
