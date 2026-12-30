# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Independent value inputs and captured HIP launches for Lamport op tests."""

import ctypes
import re


def public_properties(device):
    import torch

    props = torch.cuda.get_device_properties(device)
    maximum = props.max_threads_per_multi_processor
    if maximum <= 0 or props.multi_processor_count <= 0:
        raise RuntimeError(
            "public resident-thread or multiprocessor attribute unavailable"
        )
    return {"cus": props.multi_processor_count, "threads": maximum}


def cpu_inputs(tp, rank, seed, elements, dtype, add=False, exceptional=False):
    import torch

    generator = torch.Generator(device="cpu").manual_seed(seed)
    inputs = (
        torch.randint(
            -16, 17, (tp, 1, elements), generator=generator, device="cpu"
        ).float()
        / 16
    ).to(dtype)
    others = (
        (
            torch.randint(
                -16, 17, (tp, 1, elements), generator=generator, device="cpu"
            ).float()
            / 16
        ).to(dtype)
        if add
        else None
    )
    if exceptional:
        inputs[0, 0, elements // 2] = float("nan")
    values = (inputs.float() + others.float()).to(dtype) if add else inputs
    result = values[0].float()
    for peer in range(1, tp):
        result = result + values[peer].float()
    return (
        inputs[rank].contiguous(),
        None if others is None else others[rank].contiguous(),
        result.to(dtype),
    )


def sample_plan(properties, cap, tp, bf16=True):
    """Use public residency bounds to force multi-tile work where possible."""

    def half(b):
        return max(p["cus"] * (p["threads"] // b) // 2 for p in properties)

    # The larger policy can fall back to half residency during initialization.
    # Bound both outcomes, without querying private compiled occupancy here.
    plain = (
        max(
            max(
                p["cus"] * max(0, p["threads"] // 512 - 1),
                p["cus"] * (p["threads"] // 512) // 2,
            )
            for p in properties
        )
        if tp == 2 and bf16
        else half(512)
    )
    family_min = 192 * 1024 + 1  # Existing add_threads 512-thread threshold.
    plans = []
    for name, bound, factor, maximum in (
        ("one-shot", plain, 1, cap),
        ("add", half(512), 1, cap),
        ("two-shot", half(512), tp, tp * cap),
    ):
        part = max(512 * (bound + 1) + 1, family_min)
        packs = part if factor == 1 else factor * part - 1
        extent = packs * 16
        guaranteed = extent <= maximum
        extent = min(extent, maximum)
        plans.append({"kind": name, "bytes": extent, "guaranteed": guaranteed})
    # End just short of the largest three-role split. The original kernel
    # can cover this in one pass when at least two blocks fit per CU.
    part = min(cap // 16, min(p["cus"] for p in properties) * 320)
    plans.extend(
        [
            {"kind": "split", "bytes": tp * cap - 16, "guaranteed": False},
            {"kind": "split3", "bytes": tp * part * 16 - 16, "guaranteed": False},
        ]
    )
    return plans


class KernelParams(ctypes.Structure):
    """hipKernelNodeParams from hip_runtime_api.h."""

    _fields_ = [
        ("block", ctypes.c_uint * 3),
        ("extra", ctypes.c_void_p),
        ("func", ctypes.c_void_p),
        ("grid", ctypes.c_uint * 3),
        ("args", ctypes.c_void_p),
        ("shared", ctypes.c_uint),
    ]


def hip_call(fn, *args):
    error = fn(*args)
    if error:
        raise RuntimeError(f"{fn.__name__} failed with HIP error {error}")


def captured_kernel(hip, stream):
    """Read the last node on this stream immediately after one direct call."""
    status = ctypes.c_int()
    dependencies = ctypes.POINTER(ctypes.c_void_p)()
    count = ctypes.c_size_t()
    hip_call(
        hip.hipStreamGetCaptureInfo_v2,
        ctypes.c_void_p(stream),
        ctypes.byref(status),
        ctypes.byref(ctypes.c_ulonglong()),
        ctypes.byref(ctypes.c_void_p()),
        ctypes.byref(dependencies),
        ctypes.byref(count),
    )
    assert count.value == 1, f"expected one capture dependency, got {count.value}"
    params = KernelParams()
    hip_call(
        hip.hipGraphKernelNodeGetParams,
        ctypes.c_void_p(dependencies[0]),
        ctypes.byref(params),
    )
    return params


def check_launch(hip, params, kind, size, tp, cus, bf16, guaranteed):
    """Check actual graph work against independently queried device residency."""
    import torch

    func = ctypes.c_void_p(params.func)
    hip.hipKernelNameRefByPtr.restype = ctypes.c_char_p
    raw = hip.hipKernelNameRefByPtr(func, None)
    assert raw, (kind, size, "missing captured kernel name")
    name = torch._C._demangle(raw.decode())
    one_shot = kind in ("one-shot", "add")
    assert f"lamport_ar_{1 if one_shot else 2}shot_gfx1250" in name, name
    roles = 1
    if not one_shot:
        match = re.search(r",\s*([123])\s*>", name)
        assert match, name
        roles = int(match[1])
        assert (roles > 1) == kind.startswith("split"), (kind, name)
        if kind == "split3":
            assert roles == 3, name

    assert tuple(params.block)[1:] == tuple(params.grid)[1:] == (1, 1), name
    threads = params.block[0]
    blocks = params.grid[0]
    active = ctypes.c_int()
    hip_call(
        hip.hipOccupancyMaxActiveBlocksPerMultiprocessor,
        ctypes.byref(active),
        func,
        threads,
        ctypes.c_size_t(params.shared),
    )
    resident = active.value * cus
    strided = "_strided" in name
    budget = resident // 2
    if (
        strided
        and kind == "one-shot"
        and tp == 2
        and bf16
        and threads == 512
        and active.value > 1
    ):
        budget = resident - cus
    assert 0 < blocks <= budget, (name, size, blocks, budget)
    # A short grid must visit more than one logical tile per block.
    covered = blocks * (threads // roles) * (1 if one_shot else tp) * 16
    if guaranteed:
        assert covered < size, (name, size, blocks, threads)
    if covered < size:
        assert strided, (name, size, blocks, threads)
    return covered < size
