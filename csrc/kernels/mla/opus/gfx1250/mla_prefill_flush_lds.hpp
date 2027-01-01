// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#include <opus/opus.hpp>

// gfx1250 erratum: a TDM store may read LDS from before ds_stores that s_wait_dscnt has already retired. An OR of 0
// from 6 lanes pushes them out. Expert scheduling drops the VALU -> LDS check, hence the s_wait_alu.
OPUS_D void flush_lds() {
    unsigned exec, zero;
    asm volatile("s_mov_b32 %0, exec_lo\n\t"
                 "s_mov_b32 exec_lo, 0x3f\n\t"
                 "v_mov_b32 %1, 0\n\t"
                 "s_wait_alu depctr_va_vdst(0)\n\t"
                 "ds_or_b32 %1, %1\n\t"
                 "s_mov_b32 exec_lo, %0\n\t"
                 "s_wait_dscnt 0x0"
                 : "=&s"(exec), "=&v"(zero) : : "memory");
}
