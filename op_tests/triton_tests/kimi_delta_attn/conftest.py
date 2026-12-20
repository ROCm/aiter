# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import logging

import pytest

from aiter.ops.triton.utils._triton.arch_info import get_arch


@pytest.fixture(autouse=True)
def check_kda_warnings(caplog):
    def check(messages):
        misses = [
            message
            for message in messages
            if (
                "No tuned Triton" in message
                and "/attention/chunk_delta_attn/" in message.replace("\\", "/")
            )
            or "Unable to load tuned Triton config 'CHUNK_DELTA_ATTN'" in message
        ]
        assert not misses, "\n".join(misses)

    caplog.set_level(logging.WARNING, logger="AITER_TRITON")
    yield check
    if get_arch() in ("gfx950", "gfx1250", "gfx1250-strict"):
        check(
            record.getMessage()
            for phase in ("setup", "call")
            for record in caplog.get_records(phase)
        )
