# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The dispatch and combine stages, one module each.

``base`` says what a stage provides; ``recipe._stage_registry`` loads the
implementations only when needed, keeping shared types independent of mori.
"""
