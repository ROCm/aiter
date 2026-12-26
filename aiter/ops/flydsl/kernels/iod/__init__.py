# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 IOD-locality kernels: the phase probe ``aiter.ops.flydsl.iod_locality``
places weights by (``probe``) and the device helpers the GEMMs reading the
placed layout share (``device``)."""
