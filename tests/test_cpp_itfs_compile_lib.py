# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""compile_lib reads the headers in place. The build folder holds no copies.

An include path can contain a space.
"""

import pathlib
import sys

from jinja2 import Template

_REPO = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from csrc.cpp_itfs import utils

_SRC = Template(
    '#include "forty.h"\n#include "two.h"\n'
    'extern "C" int {{func_name}}() { return FORTY + TWO; }\n'
)


def test_compile_lib_reads_headers_in_place(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "BUILD_DIR", str(tmp_path / "build"))
    include_dir = tmp_path / "include dir"
    include_dir.mkdir()
    (include_dir / "forty.h").write_text("#define FORTY 40\n")
    header = tmp_path / "two.h"
    header.write_text("#define TWO 2\n")

    func = utils.compile_template_op(
        _SRC,
        "probe",
        includes=[str(include_dir), str(header)],
        func_name="compile_lib_in_place_probe",
    )

    folder = tmp_path / "build" / "compile_lib_in_place_probe"
    assert not [p for p in folder.rglob("*") if p.suffix in (".h", ".hpp", ".cuh")]
    assert func() == 42
