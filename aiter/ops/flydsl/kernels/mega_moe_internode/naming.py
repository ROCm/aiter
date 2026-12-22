# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors
"""MegaMoEInternode kernel names.

A kernel name is the FlyDSL cache key, so it must change with every
compile-time parameter. The builders spell those out in a long ``key``
(shape, tiles, layout offsets, switches); the name keeps only a readable tag
list (shape and the main features, MegaMoEV2 style) plus a digest of the key:

    megamoe_internode_<kind>_<tag>_..._L<12 hex of sha1(key)>

``KERNEL_KEYS`` maps every name built in this process back to its key, for
checks that look for a parameter's fragment (test kernel-config guard).
"""

import hashlib

KERNEL_PREFIX = "megamoe_internode_"
KERNEL_KEYS: dict = {}


def make_kernel_name(kind: str, tags, key: str) -> str:
    """Readable ``tags`` (falsy entries and repeats dropped) + digest of ``key``."""
    tag = "_".join(dict.fromkeys(str(t) for t in tags if t))
    digest = hashlib.sha1(key.encode()).hexdigest()[:12]
    name = f"{KERNEL_PREFIX}{kind}_{tag + '_' if tag else ''}L{digest}"
    old = KERNEL_KEYS.setdefault(name, key)
    if old != key:  # 48-bit digest collision: never reuse another config's binary
        raise RuntimeError(f"kernel name collision {name}: {old} vs {key}")
    return name


__all__ = ["KERNEL_KEYS", "KERNEL_PREFIX", "make_kernel_name"]
