# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Independent value inputs and public sample bounds for Lamport op tests."""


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
    """Construct value samples from public bounds; never assert a chosen grid."""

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
    extent = tp * cap - 16
    packs = extent // 16
    part = (packs + tp - 1) // tp
    split = []
    for p in properties:
        width = min(512, ((part + p["cus"] * 32 - 1) // (p["cus"] * 32)) * 32)
        roles = 3 if width <= 320 else 2
        split.append((part + width - 1) // width > half(roles * width))
    plans.append({"kind": "split", "bytes": extent, "guaranteed": all(split)})
    return plans
