# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Accuracy metrics for comparing kernel outputs."""

import math


def calc_diff(x, y):
    """Return one minus the symmetric normalized dot product."""
    x, y = x.double(), y.double()
    return float(1 - 2 * (x * y).sum() / (x * x + y * y).sum())


def sqnr_db(reference, actual):
    """Return the ratio of signal power to squared error in decibels."""
    reference = reference.double()
    error = reference - actual.double()
    signal_power = reference.square().mean().item()
    noise_power = error.square().mean().item()
    if noise_power == 0:
        return math.inf
    if signal_power == 0:
        return -math.inf
    return 10 * math.log10(signal_power / noise_power)
