# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The GPU architectures moev2's paths and segments name, as `get_gfx_runtime` and
`MoeProblem.arch` spell them.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

GFX942 = "gfx942"
GFX950 = "gfx950"
GFX1201 = "gfx1201"
GFX1250 = "gfx1250"
GFX1250_STRICT = "gfx1250-strict"
# Legacy's gfx1250 branches take either name: gfx1250-strict (MI450 A0) runs the same
# functions (its fp4-activation calls run as a8w4 inside the grouped one).
GFX1250_FAMILY = (GFX1250, GFX1250_STRICT)
