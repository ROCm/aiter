# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Find the archs for which a built module has only empty kernels.

Sources often guard a kernel body with an arch macro. Such a kernel compiles
for every arch, but on the other archs it returns without writing its output.
"""

import mmap
import struct

_BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
_SHT_SYMTAB, _SHT_DYNSYM = 2, 11
_STT_FUNC = 2
# s_endpgm and "s_trap 2" (__builtin_trap), on gfx9 and on gfx11 and later.
_END = (0xBF810000, 0xBFB00000, 0xBF920002, 0xBF900002)
# Code that preloads kernel arguments, which clang can put before the body.
_PRELOAD_BYTES = 256
# Largest empty body. On gfx1250 clang puts 28 bytes of setup before s_endpgm.
_EMPTY_BYTES = {"gfx1250": 32, "gfx1250-strict": 32}
_EMPTY_BYTES_DEFAULT = 8


def _is_empty(code: bytes, arch: str) -> bool:
    """Whether a kernel ends before it does any work."""
    limit = _EMPTY_BYTES.get(arch, _EMPTY_BYTES_DEFAULT)
    for start in (0, _PRELOAD_BYTES):
        if 4 <= len(code) - start <= limit:
            words = struct.unpack_from(f"<{(len(code) - start) // 4}I", code, start)
            return (words[-1] if limit > _EMPTY_BYTES_DEFAULT else words[0]) in _END
    return False


def _elf_kernels(elf: bytes, arch: str) -> dict[bytes, bool]:
    """Map each kernel of an AMDGPU code object to whether it does any work."""
    if elf[:4] != b"\x7fELF":
        return {}
    (sh_offset,) = struct.unpack_from("<Q", elf, 40)
    (sh_count,) = struct.unpack_from("<H", elf, 60)
    sections = [
        struct.unpack_from("<IIQQQQIIQQ", elf, sh_offset + 64 * i)
        for i in range(sh_count)
    ]
    descriptors = set()
    functions = {}
    for section in sections:
        if section[1] not in (_SHT_SYMTAB, _SHT_DYNSYM):
            continue
        names = sections[section[6]][4]
        for pos in range(section[4], section[4] + section[5], 24):
            name_pos, info, _, index, value, size = struct.unpack_from(
                "<IBBHQQ", elf, pos
            )
            if not 0 < index < sh_count:
                continue
            start = names + name_pos
            name = elf[start : elf.index(b"\0", start)]
            if name.endswith(b".kd"):
                descriptors.add(name[:-3])
            elif info & 15 == _STT_FUNC:
                offset = sections[index][4] + value - sections[index][3]
                functions[name] = elf[offset : offset + size]
    return {
        name: not _is_empty(functions[name], arch)
        for name in descriptors
        if name in functions
    }


def count_kernels(so_path: str) -> dict[str, tuple[int, int]]:
    """Return {arch: (working kernels, empty kernels)} of a built module."""
    kernels: dict[str, dict[bytes, bool]] = {}
    with (
        open(so_path, "rb") as f,
        mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as so,
    ):
        bundle = so.find(_BUNDLE_MAGIC)
        while bundle >= 0:
            pos = bundle + len(_BUNDLE_MAGIC)
            (entries,) = struct.unpack_from("<Q", so, pos)
            pos += 8
            # The magic can also occur as a plain string in host code.
            for _ in range(entries if entries < 256 else 0):
                offset, size, id_len = struct.unpack_from("<QQQ", so, pos)
                target = so[pos + 24 : pos + 24 + id_len].decode(errors="replace")
                pos += 24 + id_len
                if "amdgcn" in target:
                    arch = target.rsplit("--", 1)[-1].split(":", 1)[0]
                    code = so[bundle + offset : bundle + offset + size]
                    kernels.setdefault(arch, {}).update(_elf_kernels(code, arch))
            bundle = so.find(_BUNDLE_MAGIC, bundle + 1)
    return {
        arch: (sum(found.values()), len(found) - sum(found.values()))
        for arch, found in kernels.items()
    }


def archs_without_kernels(working: dict[str, int]) -> list[str]:
    """Return the archs with no working kernel, if another arch has one.

    A module with no kernel on any arch is host-only and supports them all.
    """
    if not any(working.values()):
        return []
    return [arch for arch, count in working.items() if count == 0]
