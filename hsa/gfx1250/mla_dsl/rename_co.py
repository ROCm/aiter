#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Copy an AMDGPU code object under another kernel name of the same length.

The QH96 qlen-4 row-packed objects (16mx24) were made from the qlen-5 ones
(16mx30) this way: FlyDSL builds the row-packed kernel the same for both.

  python rename_co.py SRC.co DST.co OLD NEW [--check-against REF.co]

Replaces OLD with NEW in every symbol name (.dynstr, .strtab, the metadata
note) and recomputes .hash and .gnu.hash for the renamed .dynsym. Code,
kernel descriptor and every offset stay as they are. --check-against compares
the symbol, string and hash sections with another object built for NEW.
"""
import argparse
import struct
import sys

SHT_HASH = 5
SHT_DYNSYM = 11
SHT_GNU_HASH = 0x6FFFFFF6


def sections(data):
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    out = []
    for i in range(shnum):
        name, typ, flags, addr, off, size, link, info, align, entsize = struct.unpack_from(
            "<IIQQQQIIQQ", data, shoff + i * shentsize)
        out.append(dict(name=name, type=typ, off=off, size=size, link=link, entsize=entsize))
    strtab = out[shstrndx]
    for s in out:
        end = data.index(b"\0", strtab["off"] + s["name"])
        s["sname"] = data[strtab["off"] + s["name"]:end].decode()
    return out


def dyn_names(data, secs):
    dynsym = next(s for s in secs if s["type"] == SHT_DYNSYM)
    dynstr = secs[dynsym["link"]]
    names = []
    for i in range(dynsym["size"] // 24):
        st_name, = struct.unpack_from("<I", data, dynsym["off"] + i * 24)
        end = data.index(b"\0", dynstr["off"] + st_name)
        names.append(data[dynstr["off"] + st_name:end])
    return names


def sysv_hash(name):
    h = 0
    for c in name:
        h = ((h << 4) + c) & 0xFFFFFFFF
        g = h & 0xF0000000
        if g:
            h ^= g >> 24
        h &= ~g & 0xFFFFFFFF
    return h


def gnu_hash(name):
    h = 5381
    for c in name:
        h = (h * 33 + c) & 0xFFFFFFFF
    return h


def rebuild_hashes(data, secs):
    names = dyn_names(data, secs)
    for s in secs:
        if s["type"] == SHT_HASH:
            nbucket, nchain = struct.unpack_from("<II", data, s["off"])
            assert nchain == len(names)
            buckets = [0] * nbucket
            chains = [0] * nchain
            for i in range(1, len(names)):  # head insertion, as lld does
                b = sysv_hash(names[i]) % nbucket
                chains[i] = buckets[b]
                buckets[b] = i
            struct.pack_into(f"<II{nbucket}I{nchain}I", data, s["off"], nbucket, nchain,
                             *buckets, *chains)
        elif s["type"] == SHT_GNU_HASH:
            nbuckets, symoffset, bloom_size, bloom_shift = struct.unpack_from("<IIII", data, s["off"])
            hashes = [gnu_hash(n) for n in names[symoffset:]]
            # The linker sorts hashed symbols by bucket; renaming must keep that order.
            order = [h % nbuckets for h in hashes]
            assert order == sorted(order), "renamed symbols change the bucket order"
            bloom = [0] * bloom_size
            for h in hashes:
                word = (h // 64) % bloom_size
                bloom[word] |= (1 << (h % 64)) | (1 << ((h >> bloom_shift) % 64))
            buckets = [0] * nbuckets
            for i, h in enumerate(hashes):
                b = h % nbuckets
                if buckets[b] == 0:
                    buckets[b] = i + symoffset
            chain = []
            for i, h in enumerate(hashes):
                last = i + 1 == len(hashes) or hashes[i + 1] % nbuckets != h % nbuckets
                chain.append((h & ~1) | (1 if last else 0))
            struct.pack_into(f"<IIII{bloom_size}Q{nbuckets}I{len(chain)}I", data, s["off"],
                             nbuckets, symoffset, bloom_size, bloom_shift, *bloom, *buckets, *chain)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("old")
    p.add_argument("new")
    p.add_argument("--check-against")
    a = p.parse_args()
    old, new = a.old.encode(), a.new.encode()
    assert len(old) == len(new)
    data = bytearray(open(a.src, "rb").read())
    secs = sections(data)
    # The source's own hashes must come out unchanged: checks the hash code.
    before = bytes(data)
    rebuild_hashes(data, secs)
    assert bytes(data) == before, "hash rebuild does not reproduce the source object"
    n = data.count(old)
    assert n > 0
    data = bytearray(bytes(data).replace(old, new))
    rebuild_hashes(data, secs)
    open(a.dst, "wb").write(data)
    print(f"{a.dst}: {n} renames", file=sys.stderr)
    if a.check_against:
        ref = open(a.check_against, "rb").read()
        rsecs = sections(ref)
        for name in (".dynsym", ".gnu.hash", ".hash", ".dynstr", ".strtab"):
            s = next(x for x in secs if x["sname"] == name)
            r = next(x for x in rsecs if x["sname"] == name)
            same = data[s["off"]:s["off"] + s["size"]] == ref[r["off"]:r["off"] + r["size"]]
            print(f"  {name}: {'same' if same else 'DIFFERS'} as {a.check_against}", file=sys.stderr)
            assert same or name == ".dynsym", name
        assert dyn_names(data, secs) == dyn_names(ref, rsecs)


if __name__ == "__main__":
    main()
