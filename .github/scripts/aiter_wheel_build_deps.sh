#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Install the Python dependencies of the Aiter wheel build into the build
# container. aiter-test.yaml installs them before recording the build
# environment (aiter_build_env.py); aiter_wheel_build.sh skips the repeat
# install when the same long-lived build container already prepared them.
set -euo pipefail
pip install -r requirements.txt
pip install --upgrade pandas pyzmq einops numpy==1.26.2
pip install --upgrade "pybind11>=3.0.1"
pip install --upgrade "ninja>=1.11.1"
pip install --upgrade setuptools_scm
pip install tabulate
