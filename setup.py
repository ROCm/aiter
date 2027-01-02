# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import glob
import os
import re
import shutil
import subprocess
import sys

from setuptools import Distribution, setup
from setuptools.command.build_ext import build_ext

from aiter_worker_limits import (
    adopt_legacy_max_jobs,
    get_worker_count,
    split_worker_budget,
    worker_ceiling,
)

adopt_legacy_max_jobs()

this_dir = os.path.dirname(os.path.abspath(__file__))
OPT_COMPILER_CONFIG = os.path.join(this_dir, "aiter", "jit", "optCompilerConfig.json")
PACKAGE_NAME = "amd-aiter"

FLYDSL_VERSION = "flydsl==0.6.1"

BUILD_TARGET = os.environ.get("BUILD_TARGET", "auto")
PREBUILD_KERNELS = int(os.environ.get("PREBUILD_KERNELS", "0"))
# Opt-in: tag a wheel without compiled modules py3-none (see
# _python_agnostic_bdist_wheel). Unset, wheels are tagged as before.
AITER_PY3_WHEEL = os.environ.get("AITER_PY3_WHEEL", "0") == "1"
PRETUNE_MODULES = os.environ.get("PRETUNE_MODULES", "")
ENABLE_CK = int(os.environ.get("ENABLE_CK", "1"))
IS_WINDOWS = sys.platform == "win32"
# flydsl publishes Linux-only wheels.
FLYDSL_REQUIRES = [] if IS_WINDOWS else [FLYDSL_VERSION]
# Single skip-C++/HIP-build gate.
AITER_TRITON_ONLY = os.environ.get("AITER_TRITON_ONLY", "0") == "1"


def has_rocm_toolchain():
    """Whether a ROCm install the JIT can build against was found."""
    sys.path.insert(0, os.path.join(this_dir, "aiter", "jit", "utils"))
    from cpp_extension import IS_HIP_EXTENSION

    return IS_HIP_EXTENSION


# The HIP SDK is a separate, optional install on Windows, and a Triton-only
# install is the supported fallback without it. Linux keeps failing loudly
# instead, where ROCm is a hard prerequisite and its absence is a broken
# install.
if not AITER_TRITON_ONLY and IS_WINDOWS and not has_rocm_toolchain():
    print("No ROCm install found, building the Triton ops only", file=sys.stderr)
    AITER_TRITON_ONLY = True
if AITER_TRITON_ONLY:
    ENABLE_CK = False
    PREBUILD_KERNELS = False


def is_develop_mode():
    for arg in sys.argv:
        if arg == "develop" or "editable" in arg:
            return True
    return False


if not AITER_TRITON_ONLY and not IS_WINDOWS and is_develop_mode():
    try:
        from importlib.metadata import version as pkg_version

        from packaging.version import Version

        if Version(pkg_version("flydsl")) != Version(FLYDSL_VERSION.split("==")[1]):
            raise ImportError("version mismatch")
    except Exception:  # noqa: BLE001
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                FLYDSL_VERSION,
            ]
        )


def _is_triton_installed():
    from importlib.metadata import version as pkg_version

    for pkg in [
        "triton",
        "amd-triton",
        "pytorch-triton",
        "pytorch-triton-rocm",
        "triton-rocm",
    ]:
        try:
            return pkg, pkg_version(pkg)
        except Exception:  # noqa: BLE001,S110
            pass
    return None


def _run_install_triton():
    print("[aiter] Installing triton via .github/scripts/install_triton.sh")
    install_triton = os.path.join(this_dir, ".github", "scripts", "install_triton.sh")
    subprocess.check_call(["bash", install_triton])


AITER_USE_SYSTEM_TRITON = int(os.environ.get("AITER_USE_SYSTEM_TRITON", "0"))


def _torch_version_below(min_version):
    try:
        import torch
        from packaging.version import Version

        return Version(torch.__version__.split("+")[0].split("dev")[0]) < Version(
            min_version
        )
    except Exception:  # noqa: BLE001
        return False


_triton_info = _is_triton_installed()
if _torch_version_below("2.9.1"):
    print(
        f"[aiter] torch < 2.9.1 detected, triton reinstall skipped for compatibility"
        f"{f' (keeping {_triton_info[0]}=={_triton_info[1]})' if _triton_info else ''}."
    )
    print(
        "[aiter] To use aiter-compatible triton, please upgrade torch to 2.9.1 or later."
    )
elif sys.version_info < (3, 11):
    print(
        "[aiter] aiter's triton (3.9) needs Python 3.11 or newer; skipping the triton install"
        f"{f' (keeping {_triton_info[0]}=={_triton_info[1]})' if _triton_info else ''}."
    )
elif AITER_USE_SYSTEM_TRITON and _triton_info:
    print(
        f"[aiter] AITER_USE_SYSTEM_TRITON=1, keeping {_triton_info[0]}=={_triton_info[1]}."
    )
    print(
        "[aiter] To ensure compatibility, consider running .github/scripts/install_triton.sh."
    )
else:
    if _triton_info:
        print(
            f"[aiter] Replacing existing {_triton_info[0]}=={_triton_info[1]}"
            " with aiter-compatible triton"
            " (if needed, set AITER_USE_SYSTEM_TRITON=1 to keep your triton)"
        )
    try:
        _run_install_triton()
    except Exception:  # noqa: BLE001
        print("[aiter] Skipping triton install via .github/scripts/install_triton.sh")


def write_install_mode():
    """Write install_mode so core.py uses aiter_meta/ (install) vs repo root (develop).

    Called here so the file exists when setuptools resolves package_data,
    and again in build_ext.run() to ensure it's written for develop mode too.
    """
    mode = "develop" if is_develop_mode() else "install"
    with open("./aiter/install_mode", "w") as f:
        f.write(mode)


def prepare_packaging():
    """Copy source directories and create package metadata for non-editable installs."""
    if os.path.exists("aiter_meta") and os.path.isdir("aiter_meta"):
        shutil.rmtree("aiter_meta")
    if ENABLE_CK:
        shutil.copytree("3rdparty", "aiter_meta/3rdparty")
    else:
        os.makedirs("aiter_meta/3rdparty", exist_ok=True)
    if not AITER_TRITON_ONLY:
        shutil.copytree("hsa", "aiter_meta/hsa")
    else:
        os.makedirs("aiter_meta/hsa", exist_ok=True)
    shutil.copytree("gradlib", "aiter_meta/gradlib")
    # The .co files under csrc/opus_gemm/gen_co/<arch>/ ARE needed at runtime, so
    # csrc is copied wholesale -- but the asm/ dumps next to them are analysis
    # output (a couple of MB of .s/.dis per rebuild). Being .gitignored does
    # nothing here: this is a filesystem copy, so a tree that has ever run
    # build_co.py would otherwise ship them.
    shutil.copytree("csrc", "aiter_meta/csrc")
    for asm_dir in glob.glob("aiter_meta/csrc/opus_gemm/gen_co/**/asm", recursive=True):
        shutil.rmtree(asm_dir, ignore_errors=True)
    open("aiter_meta/__init__.py", "w").close()
    write_install_mode()


if is_develop_mode():
    packages = ["aiter", "aiter.plugin"]
    write_install_mode()
else:
    prepare_packaging()
    packages = ["aiter_meta", "aiter", "aiter.plugin"]


def _is_metadata_only():
    _skip = frozenset(
        {
            "egg_info",
            "dist_info",
            "clean",
            "--version",
            "--name",
            "--fullname",
            "--author",
            "--author-email",
            "--url",
            "--license",
            "--classifiers",
        }
    )
    return len(sys.argv) < 2 or sys.argv[1] in _skip


# Defer heavy imports until build time
if not _is_metadata_only() and not AITER_TRITON_ONLY:
    import json
    from concurrent.futures import ThreadPoolExecutor

    sys.path.insert(0, os.path.join(this_dir, "aiter"))
    from jit import core
    from jit.utils.cpp_extension import IS_HIP_EXTENSION

    # Determine build target
    if BUILD_TARGET == "auto":
        IS_ROCM = IS_HIP_EXTENSION
    elif BUILD_TARGET == "rocm":
        IS_ROCM = True
    else:
        IS_ROCM = False

    if not IS_ROCM:
        raise NotImplementedError("Only ROCM is supported")

    ck_dir = os.environ.get(
        "CK_DIR", os.path.join(this_dir, "3rdparty", "composable_kernel")
    )
    if ENABLE_CK:
        assert os.path.exists(ck_dir), (
            "CK is needed by aiter, please make sure clone by "
            '"git clone --recursive https://github.com/ROCm/aiter.git" or '
            '"git submodule sync ; git submodule update --init --recursive"'
        )


if PREBUILD_KERNELS != 0:
    has_torch = True
    try:
        import torch  # noqa: F401
    except Exception:  # noqa: BLE001
        has_torch = False

    if not has_torch:
        print(
            "[aiter] PREBUILD_KERNELS set but torch not installed, "
            "skip precompilation in this environment"
        )
    else:
        import traceback

        from jit.utils import arch_fallback, device_kernels, prebuild

        all_opts_args_build = prebuild.get_prebuild_args(
            PREBUILD_KERNELS, ENABLE_CK, ck_dir
        )

        bd = f"{core.get_user_jit_dir()}/build"

        shutil.rmtree(bd, ignore_errors=True)
        for f in [
            *glob.glob(f"{core.get_user_jit_dir()}/*.so"),
            *glob.glob(f"{core.this_dir}/{arch_fallback.RECORD_NAME}"),
        ]:
            try:
                os.remove(f)
            except Exception:  # noqa: BLE001,S110
                pass

        def build_one_module(one_opt_args):
            prebuild.build_one_module(one_opt_args, PREBUILD_KERNELS)

        # CK is not supported on gfx1250: build the CK modules for the other archs.
        archs = arch_fallback.split_archs(os.environ.get("GPU_ARCHS", "native"))
        ck_archs = core._ck_archs(archs)

        def archs_of(name):
            return ck_archs if prebuild.is_ck_module(name) else archs

        def build_env():
            return {
                **os.environ,
                "AITER_META_DIR": core.AITER_META_DIR,
                "CK_DIR": os.path.abspath(ck_dir),
                "ENABLE_CK": str(int(ENABLE_CK)),
                "PREBUILD_KERNELS": str(PREBUILD_KERNELS),
            }

        def try_build(one_opt_args):
            name = one_opt_args["md_name"]
            if archs_of(name) != archs:
                return arch_fallback.build_and_install(
                    name,
                    archs_of(name),
                    lambda *job: arch_fallback.build_in_subprocess(*job, build_env()),
                    core.get_user_jit_dir(),
                    core.JIT_LIB_EXT,
                )
            try:
                build_one_module(one_opt_args)
            except Exception:  # noqa: BLE001 -- retried per arch below
                return traceback.format_exc()
            return None

        # Split the *global* worker budget between the outer module pool and
        # each module's inner Ninja invocation. The work-capped budget is not
        # used here: with a short module list it would collapse the inner
        # budget to one job and strand most of the machine. The inner budget
        # travels through the shared worker-ceiling env var instead of a
        # build_module() argument.
        outer_workers, inner_workers = split_worker_budget(
            get_worker_count(), len(all_opts_args_build)
        )

        # --- FlyDSL AOT pre-compilation (opt-in, before CK) ---
        # By default the runtime replays GEMM / MoE / MegaMoE calls on first
        # use (aiter/aot/flydsl/call_warm_up.py); AITER_FLYDSL_AOT_PREBUILD_
        # {MEGA_MOE,MOE,GEMM}=1 replay them here.
        if not IS_WINDOWS:
            _prev_aot_import = os.environ.get("AITER_AOT_IMPORT")
            os.environ["AITER_AOT_IMPORT"] = "1"
            try:
                from aiter.aot.flydsl.common import run_aot

                flydsl_cache_dir = os.path.join(
                    this_dir, "aiter", "jit", "flydsl_cache"
                )
                run_aot(flydsl_cache_dir)
            finally:
                if _prev_aot_import is None:
                    os.environ.pop("AITER_AOT_IMPORT", None)
                else:
                    os.environ["AITER_AOT_IMPORT"] = _prev_aot_import

        # --- CK kernel builds ---
        with (
            worker_ceiling(inner_workers),
            ThreadPoolExecutor(max_workers=outer_workers) as executor,
        ):
            logs = list(executor.map(try_build, all_opts_args_build))
        failures = {
            args["md_name"]: log for args, log in zip(all_opts_args_build, logs) if log
        }

        # --- Rebuild modules without the archs they do not support ---
        def working_kernels(so_path):
            return sum(n for n, _ in device_kernels.count_kernels(so_path).values())

        # One arch leaves nothing to fall back to.
        fatal = sorted(name for name in failures if len(archs_of(name)) < 2)
        if fatal:
            logs = "\n".join(failures[name] for name in fatal)
            raise RuntimeError(f"{logs}\n[aiter] failed to build: {fatal}")
        empty = {}
        if len(archs) > 1:
            for args in all_opts_args_build:
                name = args["md_name"]
                if name in failures or len(archs_of(name)) < 2:
                    continue
                kernels = device_kernels.count_kernels(
                    f"{core.get_user_jit_dir()}/{name}{core.JIT_LIB_EXT}"
                )
                without = device_kernels.archs_without_kernels(
                    {a: kernels.get(a, (0, 0))[0] for a in archs_of(name)}
                )
                if without:
                    empty[name] = without
        if failures or empty:
            print(
                f"[aiter] {len(failures)} module(s) failed to build, "
                f"{len(empty)} have only empty kernels for an "
                "arch; rebuilding them for the archs they support",
                flush=True,
            )
            outer_workers, inner_workers = split_worker_budget(
                get_worker_count(), len(failures) * len(archs) + len(empty)
            )
            env = {**build_env(), "AITER_MAX_JOBS": str(inner_workers)}
            rebuilt = {}
            for group in [archs] if ck_archs in ([], archs) else [archs, ck_archs]:
                done = arch_fallback.rebuild_modules(
                    {n: log for n, log in failures.items() if archs_of(n) == group},
                    {n: bad for n, bad in empty.items() if archs_of(n) == group},
                    group,
                    lambda *job: arch_fallback.build_in_subprocess(*job, env),
                    working_kernels,
                    core.get_user_jit_dir(),
                    core.JIT_LIB_EXT,
                    outer_workers,
                    required=arch_fallback.split_archs(
                        os.environ.get("AITER_REQUIRED_ARCHS", "")
                    ),
                )
                rebuilt.update(done)
                print(arch_fallback.format_summary(done, group), flush=True)
            arch_fallback.write_record(rebuilt, core.this_dir)

        # Retune GEMM shapes on the live GPU after the main build phase.
        if PRETUNE_MODULES:
            from aiter.utility.pretune import run_pretune_modules

            cfg_path = OPT_COMPILER_CONFIG
            with open(cfg_path, "r", encoding="utf-8") as _f:
                _cfg = json.load(_f)
            run_pretune_modules(
                PRETUNE_MODULES,
                _cfg,
                core,
                build_one_module,
                csrc_dir=f"{this_dir}/csrc",
                repo_dir=this_dir,
            )


def _python_agnostic_bdist_wheel():
    """Return a bdist_wheel that tags wheels without compiled modules py3-none.

    Used only with AITER_PY3_WHEEL=1. A wheel without compiled modules carries
    only Python, C++/CK sources and ASM code objects, and every host module is
    JIT-built on first use against the running interpreter, so it is valid for
    any CPython 3 on the platform. The decision is made from the files staged
    for the wheel, not from PREBUILD_KERNELS: modules from a targeted prebuild,
    or JIT output left in aiter/jit/ by an in-tree run, are packaged too and
    keep the interpreter-specific tag.
    """
    try:
        from setuptools.command.bdist_wheel import bdist_wheel
    except ImportError:  # setuptools < 70.1
        from wheel.bdist_wheel import bdist_wheel

    # Compiled files: .so (also versioned, .so.N) on Linux; .pyd modules and
    # .dll libraries on Windows.
    compiled = re.compile(r"\.(so(\.\d+)*|pyd|dll)$")

    class PythonAgnosticBdistWheel(bdist_wheel):
        def get_tag(self):
            impl, abi, plat = super().get_tag()
            # bdist_wheel stages the wheel's files in bdist_dir before asking
            # for the tag; if they are not there, keep the interpreter tag.
            if not (self.bdist_dir and os.path.isdir(self.bdist_dir)):
                return impl, abi, plat
            for _, _, files in os.walk(self.bdist_dir):
                if any(compiled.search(name) for name in files):
                    return impl, abi, plat
            return "py3", "none", plat

    return PythonAgnosticBdistWheel


setup_requires = [
    "packaging",
    "psutil",
    "ninja",
    "setuptools_scm",
    "vcs_versioning",  # transitive dep of setuptools_scm>=10
]
if PREBUILD_KERNELS != 0:
    setup_requires.append("pandas")


class ForcePlatlibDistribution(Distribution):
    def has_ext_modules(self):
        return True


if AITER_TRITON_ONLY:
    install_requires = ["einops", "packaging", "psutil"]
else:
    install_requires = [
        "pybind11>=3.0.1",
        "ninja",
        "pandas",
        "einops",
        "psutil",
        "packaging",
        *FLYDSL_REQUIRES,
    ]

setup(
    name=PACKAGE_NAME,
    use_scm_version=True,
    packages=packages,
    py_modules=["aiter_worker_limits"],
    include_package_data=True,
    package_data={
        "": ["*"],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: BSD License",
        "Operating System :: Unix",
        "Operating System :: Microsoft :: Windows",
    ],
    cmdclass={
        "build_ext": build_ext,
        **({"bdist_wheel": _python_agnostic_bdist_wheel()} if AITER_PY3_WHEEL else {}),
    },
    # 3.8/3.9 have not actually worked for a long time: 81 modules already use
    # PEP 604 annotations (`X | None`) without `from __future__ import
    # annotations`, so they raise TypeError at import time on <3.10. Keep in sync
    # with `target-version` under [tool.ruff] in pyproject.toml.
    python_requires=">=3.10",
    install_requires=install_requires,
    extras_require={
        # Triton-based communication using Iris
        # Note: Iris is not available on PyPI and must be installed separately
        # Install with: pip install -r requirements-triton-comms.txt
        # (See requirements-triton-comms.txt for pinned Iris version)
        "triton_comms": [],
        # Offline IQ2R checkpoint tools (aiter.quantization.iq2r)
        "iq2r": ["safetensors"],
        # Install all optional dependencies
        "all": [],
    },
    setup_requires=setup_requires,
    distclass=ForcePlatlibDistribution,
)

if os.path.exists("aiter_meta") and os.path.isdir("aiter_meta"):
    shutil.rmtree("aiter_meta")
