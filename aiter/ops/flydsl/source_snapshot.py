# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The contents of each Python source as this process imported it.

``aiter/ops/flydsl/__init__.py`` installs this before it imports FlyDSL or any
kernel. A launch builds a missing FlyDSL AOT entry only if every declared
source it imported had the contents the entry's digest is made from
(``aot_cache._imported_unlike``): code imported before an edit (a git pull
under a running server) would otherwise be stored under the digest of the
edited file. A forked process inherits the record with the modules it holds.

Only contents are compared, never file times. A module in a directory of
declared aiter sources also runs from the very bytes that were hashed
(``_HashedLoader``): Python picks a ``.pyc`` by the source's mtime and size,
which a quick edit that keeps the size leaves stale. Elsewhere (FlyDSL,
modules imported before this), the ``.pyc`` Python picks is trusted.
"""

from __future__ import annotations

import _imp
import hashlib
import importlib.util
import marshal
import os
import sys
import sysconfig
import tempfile
from importlib.machinery import PathFinder, SourceFileLoader

# Real path of a source -> sha256 of its contents when this process imported it.
HASHES: dict = {}
# Sources imported again with other contents (a reload, or one file under two
# module names): modules that took names from the first import run it still.
CHANGED: set = set()
# The environment as install() found it, before FlyDSL and the kernels were
# imported: those that read a variable at import keep the value it had then.
ENV: dict = {}


def _roots() -> tuple:
    """The directories in aiter that declared sources are in: this one, and
    those of the declared files outside it (``aiter/aot/flydsl/sources.py``)."""
    from aiter.aot.flydsl.sources import AOT_CACHES, COMMON_SOURCES

    here = os.path.dirname(os.path.realpath(__file__))
    roots = {here}
    for sources in (
        COMMON_SOURCES,
        *(c.get("sources", ()) for c in AOT_CACHES.values()),
    ):
        for src in sources:
            path = os.path.realpath(os.path.join(here, src))
            roots.add(path if os.path.isdir(path) else os.path.dirname(path))
    return tuple(sorted(r + os.sep for r in roots))


def _library_roots() -> tuple:
    paths = sysconfig.get_paths()
    roots = set()
    for key in ("stdlib", "platstdlib", "purelib", "platlib"):
        if key in paths:
            roots.update(p + os.sep for p in (paths[key], os.path.realpath(paths[key])))
    return tuple(sorted(roots))


_ROOTS = _roots()
# aiter's other modules, and the installed libraries': not recorded.
_SKIPPED = (
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
    + os.sep,
    *_library_roots(),
)


def tracked(path: str) -> bool:
    """Whether a source at ``path`` is recorded: those in a directory of
    declared sources, FlyDSL's, and any outside aiter and the installed
    libraries (a test creating its own cache). Hashing every module aiter
    and torch import would cost tens of ms."""
    return (
        path.startswith(_ROOTS) or "/flydsl/" in path or not path.startswith(_SKIPPED)
    )


def _record(path: str) -> bytes | None:
    """Hash the source at ``path`` if it is tracked; return what was read."""
    # Most modules are the libraries': skipped before the costlier realpath,
    # but for aiter's, which may be linked in from a checkout.
    if not path.endswith(".py") or not (tracked(path) or "/aiter/" in path):
        return None
    path = os.path.realpath(path)
    if not tracked(path):
        return None
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        HASHES.pop(path, None)
        return None
    digest = hashlib.sha256(data).hexdigest()
    if HASHES.setdefault(path, digest) != digest:
        CHANGED.add(path)
        HASHES[path] = digest
    return data


# A .pyc whose header holds a hash of its source, checked at every import.
_CHECKED_HASH = 0b11


class _HashedLoader(SourceFileLoader):
    """Loads a module from the bytes ``_record`` hashed. Its ``.pyc`` is
    used only if it is a checked-hash one of these bytes; else the bytes are
    compiled and such a ``.pyc`` written, which Python's own loader checks
    by contents too."""

    def __init__(self, fullname, path, data):
        super().__init__(fullname, path)
        self._data = data

    def get_source(self, fullname):
        return importlib.util.decode_source(self._data)

    def get_code(self, fullname):
        source_hash = importlib.util.source_hash(self._data)
        pyc = importlib.util.cache_from_source(self.path)
        try:
            with open(pyc, "rb") as f:
                head = f.read(16)
                if (
                    head[:4] == importlib.util.MAGIC_NUMBER
                    and int.from_bytes(head[4:8], "little") == _CHECKED_HASH
                    and head[8:] == source_hash
                ):
                    code = marshal.loads(f.read())
                    # As Python's own loader: a copied tree keeps the path
                    # it was compiled at, which FlyDSL reads kernels from.
                    _imp._fix_co_filename(code, self.path)
                    return code
        except (OSError, ValueError, EOFError, TypeError):
            pass
        code = self.source_to_code(self._data, self.path)
        if not sys.dont_write_bytecode:
            header = (
                importlib.util.MAGIC_NUMBER
                + _CHECKED_HASH.to_bytes(4, "little")
                + source_hash
            )
            tmp = None
            try:
                os.makedirs(os.path.dirname(pyc), exist_ok=True)
                fd, tmp = tempfile.mkstemp(dir=os.path.dirname(pyc), suffix=".tmp")
                with os.fdopen(fd, "wb") as f:
                    f.write(header + marshal.dumps(code))
                # As Python's own loader: the source's mode, writable.
                os.chmod(tmp, (os.stat(self.path).st_mode & 0o777) | 0o200)
                os.replace(tmp, pyc)
            except OSError:  # a read-only install compiles at every import
                if tmp is not None:
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass
        return code


class _Recorder:
    """A meta path finder ahead of all others. It hashes the source
    ``PathFinder`` would load. A module in a directory of declared aiter
    sources is then loaded from those bytes (``_HashedLoader``); any other
    import goes on as before (pytest's assertion rewriting, for one, loads
    test modules itself). A reload finds the module again: it records the
    new contents, and the source in ``CHANGED``."""

    @staticmethod
    def find_spec(name, path=None, target=None):
        spec = PathFinder.find_spec(name, path, target)
        if spec is None or not spec.has_location or not spec.origin:
            return None
        data = _record(spec.origin)
        if (
            data is None
            or type(spec.loader) is not SourceFileLoader
            or not os.path.realpath(spec.origin).startswith(_ROOTS)
        ):
            return None
        spec.loader = _HashedLoader(name, spec.origin, data)
        return spec


def install() -> None:
    """Record every source imported from now on, the tracked ones already
    imported (their contents now, which ``import aiter`` read a moment ago:
    such a module ran from the ``.pyc`` Python picked), and the
    environment."""
    if any(isinstance(f, _Recorder) for f in sys.meta_path):
        return
    ENV.update(os.environ)
    for module in list(sys.modules.values()):
        f = getattr(module, "__file__", None)
        if isinstance(f, str):
            _record(f)
    sys.meta_path.insert(0, _Recorder())


def uninstall() -> None:
    """Stop recording imports (``aiter.ops.flydsl`` failed to import)."""
    sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, _Recorder)]
