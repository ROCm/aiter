# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Rebuild MORI's Q4 engine placement using its own installed build recipe.

No MORI installation is changed. The optional source build keeps the installed
CCO ABI and original engine policy unless the unique-comm profile enables it.
"""

import fcntl
import hashlib
import importlib.util
import json
import re
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

_PLACEMENT = """
  // EP4/Q4 creates three peer groups of four queues. Keep the packet ABI;
  // place the groups on disjoint engines, preserving the verified channel order.
  static std::atomic<unsigned> sequence{0};
  const char* setting = std::getenv("UNIQ_SDMA_ENGINE_POLICY");
  if (setting && std::atoi(setting) == 3) {
    unsigned ordinal = sequence.fetch_add(1);
    const unsigned group = (ordinal / 4) % 3, channel = ordinal % 4;
    if (engineId != channel)
      throw std::runtime_error("Unexpected MORI EP4/Q4 queue creation order");
    engineId = (group * 4 + channel + 4) % 16;
  }
  // Same Q4 creation order, queue bank and packet/signal ABI. This separate
  // policy only compares physical engine placement in the original domain.
  static std::atomic<unsigned> candidateSequence{0};
  if (setting && std::atoi(setting) == 4) {
    const unsigned ordinal = candidateSequence.fetch_add(1);
    const unsigned group = (ordinal / 4) % 3, channel = ordinal % 4;
    if (engineId != channel)
      throw std::runtime_error("Unexpected MORI EP4/Q4 candidate creation order");
    engineId = (channel * 4 + group + 0) % 16;
  }
"""


def build_sdma_cco():
    """Return an ABI-matched cached library, or None for a wheel-only MORI."""
    spec = importlib.util.find_spec("mori")
    if spec is None or spec.origin is None:
        return None
    root = next(
        (
            p
            for p in Path(spec.origin).parents
            if (p / "build/compile_commands.json").is_file()
        ),
        None,
    )
    if root is None:
        return None
    build = root / "build"
    commands = json.loads((build / "compile_commands.json").read_text())
    entry = next(
        (
            item
            for item in commands
            if item["file"].endswith("/transport/sdma/anvil.cpp")
        ),
        None,
    )
    if entry is None:
        raise RuntimeError("MORI build does not contain the SDMA queue implementation")
    compile_args = entry.get("arguments") or shlex.split(entry["command"])
    links = subprocess.check_output(
        ["ninja", "-C", str(build), "-t", "commands", "src/cco/libmori_cco.so"],
        text=True,
    )
    link_args = shlex.split(links.splitlines()[-1])
    if link_args[:2] == [":", "&&"]:
        link_args = link_args[2:]
    if link_args[-2:] == ["&&", ":"]:
        link_args = link_args[:-2]
    if "&&" in link_args or ";" in link_args:
        raise RuntimeError("Unsupported MORI linker wrapper")
    source = Path(entry["file"]).read_text()
    # Both installed MORI revisions have the same two-uint32_t constructor.
    # The first parameter was renamed without changing the queue or CCO ABI.
    constructors = list(re.finditer(
        r"SdmaQueue::SdmaQueue\(\s*uint32_t (?:localNodeId|hsakmtNodeId),"
        r"\s*uint32_t engineId\)\s*\{", source))
    if len(constructors) != 1:
        raise RuntimeError("Unsupported MORI SDMA constructor signature")
    anchor = constructors[0].group()
    source = "#include <atomic>\n" + source.replace(anchor, anchor + _PLACEMENT)
    archive = build / "src/application/libmori_application_static.a"
    installed = build / "src/cco/libmori_cco.so"
    key = hashlib.sha256(
        source.encode()
        + json.dumps([compile_args, link_args]).encode()
        + installed.read_bytes()
    ).hexdigest()[:20]
    cache = Path(tempfile.gettempdir()) / f"aiter_uniq_cco_{key}"
    cache.mkdir(exist_ok=True)
    output = cache / "libmori_cco.so"
    with (cache / "build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.is_file():
            return output
        cpp, obj, copied = (
            cache / "anvil.cpp",
            cache / "anvil.cpp.o",
            cache / archive.name,
        )
        temporary = cache / "libmori_cco.build.so"
        try:
            cpp.write_text(source)
            compile_args[compile_args.index("-o") + 1] = str(obj)
            compile_args[compile_args.index("-c") + 1] = str(cpp)
            subprocess.run(compile_args, cwd=entry["directory"], check=True)
            shutil.copy2(archive, copied)
            ar = Path(compile_args[0]).with_name("llvm-ar")
            subprocess.run(
                [str(ar) if ar.is_file() else "ar", "r", str(copied), str(obj)],
                check=True,
            )
            archive_arg = next(
                arg
                for arg in link_args
                if arg.endswith("/libmori_application_static.a")
            )
            link_args[link_args.index(archive_arg)] = str(copied)
            link_args[link_args.index("-o") + 1] = str(temporary)
            subprocess.run(link_args, cwd=build, check=True)
            temporary.replace(output)
        finally:
            for path in (cpp, obj, copied, temporary):
                path.unlink(missing_ok=True)
    return output
