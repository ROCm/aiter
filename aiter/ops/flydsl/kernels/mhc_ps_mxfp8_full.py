# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Complete native PS with29 separate physical FlyDSL kernel arguments.

The generated mnemonic body is the implementation. No reference CO/SO is
imported, loaded, linked or called. CPU byte/ABI/prologue gates and GPU parity
remain mandatory; this template by itself carries no performance claim.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr.typing import T


HIDDEN = 5120
SPLITS = 16
TILE = 64
LDS_BYTES = 321536
LDS_ELEMENTS = LDS_BYTES // 2
PRIMARY_BASE = "mhc_ps_mxfp8_full_native_physical29_masked_preload_local_r7"

MAIN_FIELDS = (
    "residual", "sublayer", "post_mix", "comb_mix", "pre_mix", "fn_packed",
    "tokens", "split_arg", "residual_out", "post_out", "comb_out", "layer_input",
    "next_pre", "hc_scale", "hc_base", "norm_weight", "partials", "counters",
    "hidden_arg", "rms_eps", "pre_eps", "sinkhorn_eps", "post_mult", "norm_eps",
    "sinkhorn_repeat", "tail_token0", "quant_out", "quant_scale", "scale_row_major",
)
MAIN_FIELD_KINDS = (
    "pointer", "pointer", "pointer", "pointer", "pointer", "pointer", "int32_t",
    "int32_t", "pointer", "pointer", "pointer", "pointer", "pointer", "pointer",
    "pointer", "pointer", "pointer", "pointer", "int32_t", "float", "float",
    "float", "float", "float", "int32_t", "int32_t", "pointer", "pointer", "uint8_t",
)

MAIN_PHYSICAL_ARGUMENT_COUNT = 29
MAIN_KERNARG_BYTES = 192

NATIVE_CO_SHA256 = 'ea29f19f3c353c4c3ebc91bed1e3a76ca52797109544b07a8e6f06f59798a76b'
NATIVE_BODY_SHA256 = '1c1493672c3d707ef9adf6e07cda7bad58929f6e69eacce81508fe818005ef3d'
NATIVE_BODY_BYTES = 60988
ASM_BODY = r"""    s_version UC_VERSION_GFX12|UC_VERSION_W32_BIT
    s_and_b32 s1, s1, 0x1ffffff
    s_load_b64 s[32:33], s[0:1], 0x78
    s_load_b64 s[34:35], s[0:1], 0x8c
    s_load_b128 s[36:39], s[0:1], 0x94
    s_cmp_gt_u32 s14, 0
    s_cbranch_scc0 15235
    s_bfe_u32 s96, ttmp8, 0x50019
    s_lshl2_add_u32 s51, s96, 0x4e000
    s_set_vgpr_msb 0x80
    v_and_b32_e32 v253 , 31, v0
    s_set_vgpr_msb 0x8082
    v_lshl_or_b32 v253 , v253 , 8, s51
    s_mov_b32 s50, 16
    s_mov_b32 s51, 31
    s_set_vgpr_msb 0x828a
    v_cndmask_b32_e64 v254 , 0x80000, v253 , s50
    v_cndmask_b32_e64 v253 , 0x80000, v253 , s51
    s_nop 0
    s_set_vgpr_msb 0
    s_and_b32 s97, s96, 1
    s_lshl_b32 s98, s96, 4
    s_lshl_b32 s40, ttmp9, 6
    s_and_b32 s41, ttmp6, 15
    s_mul_i32 s43, s41, 0x280
    s_cmp_lt_u32 s40, s14
    s_cbranch_scc0 15207
    s_sub_co_u32 s42, s14, s40
    s_min_u32 s42, s42, 64
    v_nop
    v_nop
    s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2
    s_nop 0
    s_nop 0
    s_set_vgpr_msb 0
    s_mov_b32 s99, 0
    s_mov_b32 s100, 0x1e000
    s_cmp_eq_u32 s96, 1
    s_cselect_b32 s99, 0xf000, s99
    s_cselect_b32 s100, 0x39500, s100
    s_cmp_eq_u32 s96, 2
    s_cselect_b32 s99, 0x7800, s99
    s_cselect_b32 s100, 0x28500, s100
    s_cmp_eq_u32 s96, 3
    s_cselect_b32 s99, 0x16800, s99
    s_cselect_b32 s100, 0x43a00, s100
    s_mov_b64 s[54:55], s[12:13]
    s_mul_i32 s44, s41, 0x1e000
    s_mul_hi_u32 s45, s41, 0x1e000
    s_add_co_u32 s54, s54, s44
    s_add_co_ci_u32 s55, s55, s45
    s_mul_i32 s44, s96, 0xc00
    s_mul_hi_u32 s45, s96, 0xc00
    s_add_co_u32 s54, s54, s44
    s_add_co_ci_u32 s55, s55, s45
    s_and_b32 s55, s55, 0x1ffffff
    s_or_b32 s55, s55, 0x80000000
    s_mov_b32 s52, 1
    s_mov_b32 s53, s99
    s_mov_b32 s56, 0
    s_mov_b32 s57, 0xc000000
    s_mov_b32 s58, 0xa0000
    s_mov_b32 s59, 0xc000000
    s_mov_b32 s60, 10
    s_mov_b32 s61, 0x3000
    s_mov_b32 s62, 0
    s_mov_b32 s63, 0
    tensor_load_to_lds s[52:55], s[56:63]
    s_mul_i32 s44, s40, 0xa000
    s_mul_hi_u32 s45, s40, 0xa000
    s_add_co_u32 s2, s2, s44
    s_add_co_ci_u32 s3, s3, s45
    s_add_co_u32 s2, s2, s43
    s_add_co_ci_u32 s3, s3, 0
    s_mul_i32 s44, s96, 0x2800
    s_mul_hi_u32 s45, s96, 0x2800
    s_add_co_u32 s2, s2, s44
    s_add_co_ci_u32 s3, s3, s45
    s_and_b32 s3, s3, 0x1ffffff
    s_or_b32 s3, s3, 0x80000000
    s_mov_b64 s[54:55], s[2:3]
    s_mov_b32 s52, 1
    s_mov_b32 s53, s100
    s_mov_b32 s56, 0x90000
    s_mov_b32 s58, 0x10000
    s_mov_b32 s60, 1
    s_mov_b32 s61, 0x5000
    s_mov_b64 s[62:63], 0
    s_mov_b32 s57, 0x800000
    s_bitcmp1_b32 s2, 7
    s_cmov_b32 s57, 0x400000
    s_mov_b32 s59, s57
    s_mov_b32 s44, 0
    s_mov_b32 s45, 0x148
    s_mov_b32 s46, 0x5000
    s_sub_co_u32 s47, s42, 1
    s_lshl_b32 s47, s47, 16
    tensor_load_to_lds s[52:55], s[56:63], s[44:47], s[60:63]
    s_mov_b64 s[54:55], s[2:3]
    s_mov_b32 s52, 1
    s_mov_b32 s53, s100
    s_mov_b32 s57, 0x100
    s_bitcmp1_b32 s2, 7
    s_cmov_b32 s57, 0x80
    s_add_co_u32 s53, s53, s57
    s_add_co_u32 s54, s54, s57
    s_add_co_ci_u32 s55, s55, 0
    s_mov_b32 s57, 0x800000
    s_mov_b32 s59, s57
    s_mov_b32 s44, 0
    s_mov_b32 s45, 0x148
    s_mov_b32 s46, 0x5000
    s_sub_co_u32 s47, s42, 1
    s_lshl_b32 s47, s47, 16
    tensor_load_to_lds s[52:55], s[56:63], s[44:47], s[60:63]
    s_cmp_eq_u32 s96, 0
    s_cbranch_scc0 14
    v_nop
    v_nop
    s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 24, 1), 1
    s_nop 0
    s_get_pc_i64 s[80:81]
    s_prefetch_inst s[80:81], -0x2c4, null, 31
    s_prefetch_inst s[80:81], 0xd3c, null, 31
    s_prefetch_inst s[80:81], 0x1d3c, null, 31
    s_prefetch_inst s[80:81], 0x2d3c, null, 31
    s_set_vgpr_msb 0x80
    v_and_b32_e32 v212 , 31, v0
    s_wait_kmcnt 0x0
    s_cmp_gt_u32 s39, 0
    s_cbranch_scc0 15055
    s_set_vgpr_msb 0x8088
    v_lshrrev_b32_e32 v123 , 4, v212
    v_lshlrev_b32_e32 v123 , 4, v123
    s_add_co_u32 s72, s30, s43
    s_add_co_ci_u32 s73, s31, 0
    s_mov_b32 s44, 0x280
    s_and_b32 s73, s73, 0x1ffffff
    s_lshl_b32 s74, s44, 25
    s_or_b32 s73, s73, s74
    s_lshr_b32 s74, s44, 7
    s_mov_b32 s75, 0x4000
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x888a
    buffer_load_b128 v[0:3] , v123 , s[72:75], null offen
    buffer_load_b128 v[4:7] , v123 , s[72:75], null offen offset:32
    buffer_load_b128 v[8:11] , v123 , s[72:75], null offen offset:64
    buffer_load_b128 v[12:15] , v123 , s[72:75], null offen offset:96
    buffer_load_b128 v[16:19] , v123 , s[72:75], null offen offset:128
    buffer_load_b128 v[20:23] , v123 , s[72:75], null offen offset:160
    buffer_load_b128 v[24:27] , v123 , s[72:75], null offen offset:192
    buffer_load_b128 v[28:31] , v123 , s[72:75], null offen offset:224
    buffer_load_b128 v[32:35] , v123 , s[72:75], null offen offset:256
    buffer_load_b128 v[36:39] , v123 , s[72:75], null offen offset:288
    buffer_load_b128 v[40:43] , v123 , s[72:75], null offen offset:320
    buffer_load_b128 v[44:47] , v123 , s[72:75], null offen offset:352
    buffer_load_b128 v[48:51] , v123 , s[72:75], null offen offset:384
    buffer_load_b128 v[52:55] , v123 , s[72:75], null offen offset:416
    buffer_load_b128 v[56:59] , v123 , s[72:75], null offen offset:448
    buffer_load_b128 v[60:63] , v123 , s[72:75], null offen offset:480
    buffer_load_b128 v[64:67] , v123 , s[72:75], null offen offset:512
    buffer_load_b128 v[68:71] , v123 , s[72:75], null offen offset:544
    buffer_load_b128 v[72:75] , v123 , s[72:75], null offen offset:576
    buffer_load_b128 v[76:79] , v123 , s[72:75], null offen offset:608
    v_lshrrev_b32_e32 v211 , 2, v212
    v_and_b32_e32 v211 , 1, v211
    v_mul_u32_u24_e32 v211 , 3, v211
    v_xor_b32_e32 v208 , v212 , v211
    v_lshrrev_b32_e32 v211 , 1, v212
    v_and_b32_e32 v211 , 4, v211
    v_xor_b32_e32 v208 , v208 , v211
    v_add_nc_u32_e32 v209 , 8, v208
    v_add_nc_u32_e32 v211 , -16, v212
    v_cmp_lt_u32_e64 vcc_lo, v212 , 16
    v_cndmask_b32_e32 v209 , v211 , v209 , vcc_lo
    v_cmp_ge_u32_e64 vcc_lo, v212 , 24
    v_cndmask_b32_e32 v209 , v209 , v212 , vcc_lo
    v_lshlrev_b32_e32 v210 , 2, v209
    v_mov_b32_e32 v211 , 8
    v_cmp_ge_u32_e64 vcc_lo, v212 , 16
    v_cndmask_b32_e64 v211 , v211 , 0, vcc_lo
    v_cmp_ge_u32_e64 vcc_lo, v212 , 20
    v_cndmask_b32_e64 v211 , v211 , 4, vcc_lo
    s_wait_alu depctr_va_vdst(0)
    s_mov_b64 s[56:57], s[28:29]
    s_mov_b32 s44, 0x60
    s_and_b32 s57, s57, 0x1ffffff
    s_lshl_b32 s58, s44, 25
    s_or_b32 s57, s57, s58
    s_lshr_b32 s58, s44, 7
    s_mov_b32 s59, 0x4000
    buffer_load_b32 v131 , v210 , s[56:59], null offen
    s_mov_b64 s[56:57], s[26:27]
    s_mov_b32 s44, 12
    s_and_b32 s57, s57, 0x1ffffff
    s_lshl_b32 s58, s44, 25
    s_or_b32 s57, s57, s58
    s_lshr_b32 s58, s44, 7
    s_mov_b32 s59, 0x4000
    buffer_load_b32 v128 , v211 , s[56:59], null offen
    v_and_b32_e32 v213 , 15, v212
    v_add_nc_u32_e32 v213 , s98, v213
    v_lshrrev_b32_e32 v214 , 4, v212
    v_lshlrev_b32_e32 v214 , 4, v214
    v_mul_lo_u32 v215 , 0x2800, v213
    s_set_vgpr_msb 0x8a4a
    v_add_nc_u32_e32 v252 , v215 , v214
    s_set_vgpr_msb 0x4a8a
    v_lshlrev_b32_e32 v217 , 4, v213
    v_lshlrev_b32_e32 v218 , 6, v213
    s_mov_b64 s[68:69], s[4:5]
    s_mul_i32 s44, s40, 0x2800
    s_mul_hi_u32 s45, s40, 0x2800
    s_add_co_u32 s68, s68, s44
    s_add_co_ci_u32 s69, s69, s45
    s_add_co_u32 s68, s68, s43
    s_add_co_ci_u32 s69, s69, 0
    s_mul_i32 s44, s42, 0x2800
    s_sub_co_u32 s44, s44, s43
    s_and_b32 s69, s69, 0x1ffffff
    s_lshl_b32 s70, s44, 25
    s_or_b32 s69, s69, s70
    s_lshr_b32 s70, s44, 7
    s_mov_b32 s71, 0x4000
    s_wait_alu depctr_va_vdst(0)
    s_mov_b64 s[76:77], s[6:7]
    s_mul_i32 s44, s40, 16
    s_mul_hi_u32 s45, s40, 16
    s_add_co_u32 s76, s76, s44
    s_add_co_ci_u32 s77, s77, s45
    s_mul_i32 s44, s42, 16
    s_and_b32 s77, s77, 0x1ffffff
    s_lshl_b32 s78, s44, 25
    s_or_b32 s77, s77, s78
    s_lshr_b32 s78, s44, 7
    s_mov_b32 s79, 0x4000
    s_set_vgpr_msb 0x8a4a
    buffer_load_b128 v[180:183] , v217 , s[76:79], null offen
    s_mov_b64 s[76:77], s[8:9]
    s_mul_i32 s44, s40, 64
    s_mul_hi_u32 s45, s40, 64
    s_add_co_u32 s76, s76, s44
    s_add_co_ci_u32 s77, s77, s45
    s_mul_i32 s44, s42, 64
    s_and_b32 s77, s77, 0x1ffffff
    s_lshl_b32 s78, s44, 25
    s_or_b32 s77, s77, s78
    s_lshr_b32 s78, s44, 7
    s_mov_b32 s79, 0x4000
    buffer_load_b128 v[184:187] , v218 , s[76:79], null offen
    buffer_load_b128 v[188:191] , v218 , s[76:79], null offen offset:16
    buffer_load_b128 v[192:195] , v218 , s[76:79], null offen offset:32
    buffer_load_b128 v[196:199] , v218 , s[76:79], null offen offset:48
    s_mov_b64 s[76:77], s[10:11]
    s_mul_i32 s44, s40, 16
    s_mul_hi_u32 s45, s40, 16
    s_add_co_u32 s76, s76, s44
    s_add_co_ci_u32 s77, s77, s45
    s_mul_i32 s44, s42, 16
    s_and_b32 s77, s77, 0x1ffffff
    s_lshl_b32 s78, s44, 25
    s_or_b32 s77, s77, s78
    s_lshr_b32 s78, s44, 7
    s_mov_b32 s79, 0x4000
    buffer_load_b128 v[176:179] , v217 , s[76:79], null offen
    s_set_vgpr_msb 0x4a49
    buffer_load_b128 v[96:99] , v252 , s[68:71], null offen
    buffer_load_b128 v[100:103] , v252 , s[68:71], null offen offset:32
    buffer_load_b128 v[104:107] , v252 , s[68:71], null offen offset:64
    buffer_load_b128 v[108:111] , v252 , s[68:71], null offen offset:96
    buffer_load_b128 v[112:115] , v252 , s[68:71], null offen offset:128
    buffer_load_b128 v[116:119] , v252 , s[68:71], null offen offset:160
    buffer_load_b128 v[120:123] , v252 , s[68:71], null offen offset:192
    buffer_load_b128 v[124:127] , v252 , s[68:71], null offen offset:224
    buffer_load_b128 v[128:131] , v252 , s[68:71], null offen offset:256
    buffer_load_b128 v[132:135] , v252 , s[68:71], null offen offset:288
    s_set_vgpr_msb 0x49c9
    v_lshlrev_b32_e32 v136 , 2, v212
    v_and_b32_e32 v137 , 15, v212
    v_lshrrev_b32_e32 v135 , 4, v212
    s_set_vgpr_msb 0xc9cd
    v_lshlrev_b32_e32 v137 , 2, v137
    v_add_nc_u32_e32 v135 , s41, v135
    s_nop 0
    s_set_vgpr_msb 0
    s_set_vgpr_msb 0x8a
    v_cmp_lt_u32_e64 vcc_lo, v213 , s42
    s_wait_alu depctr_va_vcc(0)
    v_lshlrev_b32_e32 v215 , 4, v212
    s_cmp_eq_u32 s97, 1
    s_mov_b32 s50, 0
    s_cselect_b32 s50, 0xf000, s50
    s_set_vgpr_msb 0x8a4a
    v_add_nc_u32_e32 v220 , s50, v215
    s_cmp_eq_u32 s97, 1
    s_mov_b32 s50, 0xf000
    s_cselect_b32 s50, 0, s50
    v_add_nc_u32_e32 v221 , s50, v215
    s_cmp_eq_u32 s97, 1
    s_mov_b32 s50, 0x7800
    s_cselect_b32 s50, 0x16800, s50
    v_add_nc_u32_e32 v222 , s50, v215
    s_cmp_eq_u32 s97, 1
    s_mov_b32 s50, 0x16800
    s_cselect_b32 s50, 0x7800, s50
    v_add_nc_u32_e32 v223 , s50, v215
    s_set_vgpr_msb 0x4a8a
    v_mul_lo_u32 v215 , 0x290, v213
    v_add_nc_u32_e32 v215 , v215 , v214
    s_set_vgpr_msb 0x8a4a
    v_add_nc_u32_e32 v216 , 0x1e000, v215
    s_set_vgpr_msb 0x4a46
    v_cndmask_b32_e32 v216 , 0x80000, v216 , vcc_lo
    s_set_vgpr_msb 0x464a
    v_add_nc_u32_e32 v217 , 0x39500, v215
    s_set_vgpr_msb 0x4a46
    v_cndmask_b32_e32 v217 , 0x80000, v217 , vcc_lo
    s_set_vgpr_msb 0x464a
    v_add_nc_u32_e32 v218 , 0x28500, v215
    s_set_vgpr_msb 0x4a46
    v_cndmask_b32_e32 v218 , 0x80000, v218 , vcc_lo
    s_set_vgpr_msb 0x464a
    v_add_nc_u32_e32 v219 , 0x43a00, v215
    s_set_vgpr_msb 0x4a46
    v_cndmask_b32_e32 v219 , 0x80000, v219 , vcc_lo
    s_cmp_eq_u32 s97, 1
    s_mov_b32 s50, 0x1e000
    s_cselect_b32 s50, 0x39500, s50
    s_set_vgpr_msb 0x464a
    v_add_nc_u32_e32 v248 , s50, v215
    s_set_vgpr_msb 0x4a46
    v_cndmask_b32_e32 v248 , 0x80000, v248 , vcc_lo
    s_cmp_eq_u32 s97, 1
    s_mov_b32 s50, 0x39500
    s_cselect_b32 s50, 0x1e000, s50
    s_set_vgpr_msb 0x464a
    v_add_nc_u32_e32 v249 , s50, v215
    s_set_vgpr_msb 0x4a46
    v_cndmask_b32_e32 v249 , 0x80000, v249 , vcc_lo
    s_cmp_eq_u32 s97, 1
    s_mov_b32 s50, 0x28500
    s_cselect_b32 s50, 0x43a00, s50
    s_set_vgpr_msb 0x464a
    v_add_nc_u32_e32 v250 , s50, v215
    s_set_vgpr_msb 0x4a46
    v_cndmask_b32_e32 v250 , 0x80000, v250 , vcc_lo
    s_cmp_eq_u32 s97, 1
    s_mov_b32 s50, 0x43a00
    s_cselect_b32 s50, 0x28500, s50
    s_set_vgpr_msb 0x464a
    v_add_nc_u32_e32 v251 , s50, v215
    s_set_vgpr_msb 0x4a46
    v_cndmask_b32_e32 v251 , 0x80000, v251 , vcc_lo
    s_set_vgpr_msb 0x468a
    v_mul_lo_u32 v215 , 0x90, v213
    v_add_nc_u32_e32 v215 , v215 , v214
    v_add_nc_u32_e32 v215 , 0x32900, v215
    v_cndmask_b32_e32 v122 , 0x80000, v215 , vcc_lo
    s_set_vgpr_msb 0x8a4a
    v_mov_b32_e32 v200 , 0
    v_mov_b32_e32 v201 , 0
    v_mov_b32_e32 v202 , 0
    v_mov_b32_e32 v203 , 0
    v_mov_b32_e32 v204 , 0
    v_mov_b32_e32 v205 , 0
    v_mov_b32_e32 v206 , 0
    v_mov_b32_e32 v207 , 0
    v_mov_b32_e32 v208 , 0
    v_mov_b32_e32 v209 , 0
    v_mov_b32_e32 v210 , 0
    v_mov_b32_e32 v211 , 0
    v_mov_b32_e32 v212 , 0
    v_mov_b32_e32 v213 , 0
    v_mov_b32_e32 v214 , 0
    v_mov_b32_e32 v215 , 0
    v_mov_b32_e32 v253 , 0
    v_mov_b32_e32 v254 , 0
    s_mov_b64 s[66:67], s[16:17]
    s_mul_i32 s44, s40, 0xa000
    s_mul_hi_u32 s45, s40, 0xa000
    s_add_co_u32 s66, s66, s44
    s_add_co_ci_u32 s67, s67, s45
    s_add_co_u32 s66, s66, s43
    s_add_co_ci_u32 s67, s67, 0
    s_mul_i32 s44, s96, 0x2800
    s_mul_hi_u32 s45, s96, 0x2800
    s_add_co_u32 s66, s66, s44
    s_add_co_ci_u32 s67, s67, s45
    s_and_b32 s67, s67, 0x1ffffff
    s_or_b32 s67, s67, 0x80000000
    s_mov_b32 s64, 1
    s_mov_b32 s65, s100
    s_mov_b32 s56, 0x90000
    s_mov_b32 s57, 0x400000
    s_mov_b32 s58, 0x10000
    s_mov_b32 s59, 0x400000
    s_mov_b32 s60, 1
    s_mov_b32 s61, 0x5000
    s_mov_b32 s62, 0
    s_mov_b32 s63, 0
    s_mov_b32 s84, 0
    s_mov_b32 s85, 0x148
    s_mov_b32 s86, 0x5000
    s_sub_co_u32 s87, s42, 1
    s_lshl_b32 s87, s87, 16
    s_mov_b64 s[88:89], 0
    s_mov_b64 s[90:91], 0
    s_cmp_eq_u32 s96, 0
    s_cbranch_scc0 17
    s_get_pc_i64 s[80:81]
    s_prefetch_inst s[80:81], 0x3658, null, 31
    s_prefetch_inst s[80:81], 0x4658, null, 31
    s_prefetch_inst s[80:81], 0x5658, null, 31
    s_prefetch_inst s[80:81], 0x6658, null, 31
    s_prefetch_inst s[80:81], 0x7658, null, 31
    s_prefetch_inst s[80:81], 0x8658, null, 31
    s_prefetch_inst s[80:81], 0x9658, null, 31
    s_prefetch_inst s[80:81], 0xa658, null, 31
    s_wait_loadcnt 0xa
    s_nop 0
    s_set_vgpr_msb 0
    s_cmp_eq_u32 s97, 1
    s_cbranch_scc1 34
    s_set_vgpr_msb 1
    v_mov_b32_e32 v232, v176
    s_set_vgpr_msb 0x141
    v_mov_b32_e32 v224 , v180
    s_set_vgpr_msb 0x4101
    v_mov_b32_e32 v240, v184
    v_mov_b32_e32 v244, v188
    v_mov_b32_e32 v248, v192
    v_mov_b32_e32 v252, v196
    v_mov_b32_e32 v233, v177
    s_set_vgpr_msb 0x141
    v_mov_b32_e32 v225 , v181
    s_set_vgpr_msb 0x4101
    v_mov_b32_e32 v241, v185
    v_mov_b32_e32 v245, v189
    v_mov_b32_e32 v249, v193
    v_mov_b32_e32 v253, v197
    v_mov_b32_e32 v234, v178
    s_set_vgpr_msb 0x141
    v_mov_b32_e32 v226 , v182
    s_set_vgpr_msb 0x4101
    v_mov_b32_e32 v242, v186
    v_mov_b32_e32 v246, v190
    v_mov_b32_e32 v250, v194
    v_mov_b32_e32 v254, v198
    v_mov_b32_e32 v235, v179
    s_set_vgpr_msb 0x141
    v_mov_b32_e32 v227 , v183
    s_set_vgpr_msb 0x4101
    v_mov_b32_e32 v243, v187
    v_mov_b32_e32 v247, v191
    v_mov_b32_e32 v251, v195
    v_mov_b32_e32 v255, v199
    s_branch 33
    s_set_vgpr_msb 1
    v_mov_b32_e32 v232, v177
    s_set_vgpr_msb 0x141
    v_mov_b32_e32 v224 , v181
    s_set_vgpr_msb 0x4101
    v_mov_b32_e32 v240, v185
    v_mov_b32_e32 v244, v189
    v_mov_b32_e32 v248, v193
    v_mov_b32_e32 v252, v197
    v_mov_b32_e32 v233, v176
    s_set_vgpr_msb 0x141
    v_mov_b32_e32 v225 , v180
    s_set_vgpr_msb 0x4101
    v_mov_b32_e32 v241, v184
    v_mov_b32_e32 v245, v188
    v_mov_b32_e32 v249, v192
    v_mov_b32_e32 v253, v196
    v_mov_b32_e32 v234, v179
    s_set_vgpr_msb 0x141
    v_mov_b32_e32 v226 , v183
    s_set_vgpr_msb 0x4101
    v_mov_b32_e32 v242, v187
    v_mov_b32_e32 v246, v191
    v_mov_b32_e32 v250, v195
    v_mov_b32_e32 v254, v199
    v_mov_b32_e32 v235, v178
    s_set_vgpr_msb 0x141
    v_mov_b32_e32 v227 , v182
    s_set_vgpr_msb 0x4101
    v_mov_b32_e32 v243, v186
    v_mov_b32_e32 v247, v190
    v_mov_b32_e32 v251, v194
    v_mov_b32_e32 v255, v198
    s_wait_tensorcnt 0x0
    s_set_vgpr_msb 0x18a
    ds_store_b32 v253 , v253
    ds_load_b32 v255 , v254
    s_set_vgpr_msb 0x8a01
    s_wait_dscnt 0x0
    s_barrier_signal -1
    s_mov_b64 s[54:55], s[2:3]
    s_mov_b32 s52, 1
    s_mov_b32 s53, s100
    s_mov_b32 s57, 0x200
    s_bitcmp1_b32 s2, 7
    s_cmov_b32 s57, 0x180
    s_add_co_u32 s53, s53, s57
    s_add_co_u32 s54, s54, s57
    s_add_co_ci_u32 s55, s55, 0
    s_mov_b32 s57, 0x400000
    s_bitcmp1_b32 s2, 7
    s_cmov_b32 s57, 0x800000
    s_mov_b32 s59, s57
    s_mov_b32 s44, 0
    s_mov_b32 s45, 0x148
    s_mov_b32 s46, 0x5000
    s_sub_co_u32 s47, s42, 1
    s_lshl_b32 s47, s47, 16
    s_set_vgpr_msb 0x141
    buffer_load_b128 v[136:139] , v252 , s[68:71], null offen offset:320
    buffer_load_b128 v[140:143] , v252 , s[68:71], null offen offset:352
    buffer_load_b128 v[144:147] , v252 , s[68:71], null offen offset:384
    buffer_load_b128 v[148:151] , v252 , s[68:71], null offen offset:416
    buffer_load_b128 v[152:155] , v252 , s[68:71], null offen offset:448
    buffer_load_b128 v[156:159] , v252 , s[68:71], null offen offset:480
    buffer_load_b128 v[160:163] , v252 , s[68:71], null offen offset:512
    buffer_load_b128 v[164:167] , v252 , s[68:71], null offen offset:544
    buffer_load_b128 v[168:171] , v252 , s[68:71], null offen offset:576
    buffer_load_b128 v[172:175] , v252 , s[68:71], null offen offset:608
    s_add_co_u32 s102, s40, 0x400
    s_mov_b32 s103, 0
    s_cmp_lt_u32 s102, s14
    s_cbranch_scc0 2
    s_sub_co_u32 s103, s14, s102
    s_min_u32 s103, s103, 64
    s_cmp_eq_u32 s103, 0
    s_cbranch_scc1 3
    s_add_co_u32 s2, s2, 0x2800000
    s_add_co_ci_u32 s3, s3, 0
    s_barrier_wait 0xffff
    s_nop 0
    s_set_vgpr_msb 0
    s_set_vgpr_msb 0x41
    ds_load_b128 v[0:3] , v216
    ds_load_b128 v[4:7] , v216 offset:32
    ds_load_b128 v[8:11] , v217
    ds_load_b128 v[12:15] , v217 offset:32
    ds_load_b128 v[16:19] , v218
    ds_load_b128 v[20:23] , v218 offset:32
    ds_load_b128 v[24:27] , v219
    ds_load_b128 v[28:31] , v219 offset:32
    s_wait_alu depctr_vm_vsrc(0)
    s_set_vgpr_msb 0x4101
    ds_load_b128 v[0:3], v220
    ds_load_b128 v[4:7], v220 offset:512
    ds_load_b128 v[8:11], v220 offset:1024
    ds_load_b128 v[12:15], v220 offset:1536
    ds_load_b128 v[16:19], v220 offset:2048
    ds_load_b128 v[20:23], v220 offset:2560
    ds_load_b128 v[48:51], v222
    ds_load_b128 v[52:55], v222 offset:512
    ds_load_b128 v[56:59], v222 offset:1024
    ds_load_b128 v[60:63], v222 offset:1536
    ds_load_b128 v[64:67], v222 offset:2048
    ds_load_b128 v[68:71], v222 offset:2560
    ds_load_b128 v[24:27], v221
    ds_load_b128 v[28:31], v221 offset:512
    ds_load_b128 v[32:35], v221 offset:1024
    ds_load_b128 v[36:39], v221 offset:1536
    ds_load_b128 v[40:43], v221 offset:2048
    ds_load_b128 v[44:47], v221 offset:2560
    ds_load_b128 v[72:75], v223
    ds_load_b128 v[76:79], v223 offset:512
    ds_load_b128 v[80:83], v223 offset:1024
    ds_load_b128 v[84:87], v223 offset:1536
    ds_load_b128 v[88:91], v223 offset:2048
    ds_load_b128 v[92:95], v223 offset:2560
    tensor_load_to_lds s[52:55], s[56:63], s[44:47], s[60:63]
    s_mov_b32 s57, 0x400000
    s_mov_b32 s59, 0x400000
    s_wait_loadcnt 0x12
    s_wait_dscnt 0x18
    s_set_vgpr_msb 0x105
    v_fma_mix_f32_bf16 v196, v96 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v96 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v97 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v97 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v200, v98 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v98 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v99 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v99 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v204, v100 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v100 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v101 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v101 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v102 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v102 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v103 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v103 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v0 , v240, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v0 , v240, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v1 , v240, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v1 , v240, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v2 , v240, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v2 , v240, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v3 , v240, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v3 , v240, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v4 , v240, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v4 , v240, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v5 , v240, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v5 , v240, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v6 , v240, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v6 , v240, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v7 , v240, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v7 , v240, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v8 , v244, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v8 , v244, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v9 , v244, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v9 , v244, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v10 , v244, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v10 , v244, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v11 , v244, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v11 , v244, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v12 , v244, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v12 , v244, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v13 , v244, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v13 , v244, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v14 , v244, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v14 , v244, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v15 , v244, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v15 , v244, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v16 , v248, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v16 , v248, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v17 , v248, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v17 , v248, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v18 , v248, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v18 , v248, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v19 , v248, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v19 , v248, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v20 , v248, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v20 , v248, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v21 , v248, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v21 , v248, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v22 , v248, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v22 , v248, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v23 , v248, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v23 , v248, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v24 , v252, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v24 , v252, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v25 , v252, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v25 , v252, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v26 , v252, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v26 , v252, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v27 , v252, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v27 , v252, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v28 , v252, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v28 , v252, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v29 , v252, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v29 , v252, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v30 , v252, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v30 , v252, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v31 , v252, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v31 , v252, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_mul_f32 v[192:193] , v[196:197], v[196:197]
    v_pk_mul_f32 v[194:195] , v[198:199], v[198:199]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v64 , v196, v197
    v_cvt_pk_bf16_f32 v65 , v198, v199
    v_cvt_pk_bf16_f32 v66 , v200, v201
    v_cvt_pk_bf16_f32 v67 , v202, v203
    v_cvt_pk_bf16_f32 v68 , v204, v205
    v_cvt_pk_bf16_f32 v69 , v206, v207
    v_cvt_pk_bf16_f32 v70 , v208, v209
    v_cvt_pk_bf16_f32 v71 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v64 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v177 , v64 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v178 , v65 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v179 , v65 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v180 , v66 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v181 , v66 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v182 , v67 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v183 , v67 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v184 , v68 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v185 , v68 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v186 , v69 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v187 , v69 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v188 , v70 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v189 , v70 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v190 , v71 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v191 , v71 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x5155
    s_cmp_eq_u32 s96, 0
    s_cbranch_scc0 5
    s_get_pc_i64 s[80:81]
    s_prefetch_inst s[80:81], 0x39ec, null, 31
    s_prefetch_inst s[80:81], 0x49ec, null, 31
    s_wait_dscnt 0x12
    v_fma_mix_f32_bf16 v232, v96, v226, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v233, v96, v226, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v234, v97, v226, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v235, v97, v226, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[32:35], v216 offset:64
    v_fma_mix_f32_bf16 v236, v98, v226, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v237, v98, v226, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v238, v99, v226, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v239, v99, v226, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[36:39], v216 offset:96
    v_fma_mix_f32_bf16 v240, v100, v226, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v241, v100, v226, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v242, v101, v226, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v243, v101, v226, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v244, v102, v226, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v245, v102, v226, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v246, v103, v226, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v247, v103, v226, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v232 , v0 , v242, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v0 , v242, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v1 , v242, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v1 , v242, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[64:71] , v[0:7], v[200:207]
    ds_load_b128 v[40:43] , v217 offset:64
    v_fma_mix_f32_bf16 v236 , v2 , v242, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v2 , v242, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[44:47] , v217 offset:96
    v_fma_mix_f32_bf16 v238 , v3 , v242, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v3 , v242, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[64:71] , v[16:23], v[208:215]
    ds_load_b128 v[48:51] , v218 offset:64
    v_fma_mix_f32_bf16 v240 , v4 , v242, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v4 , v242, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[52:55] , v218 offset:96
    v_fma_mix_f32_bf16 v242 , v5 , v242, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v5 , v242, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[64:71] , v[8:15], v[200:207]
    ds_load_b128 v[56:59] , v219 offset:64
    v_fma_mix_f32_bf16 v244 , v6 , v242, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v6 , v242, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[60:63] , v219 offset:96
    v_fma_mix_f32_bf16 v246 , v7 , v242, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v7 , v242, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5155
    ds_store_b128 v248 , v[64:67]
    ds_store_b128 v248 , v[68:71] offset:32
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v232 , v8 , v246, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v8 , v246, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v9 , v246, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v9 , v246, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v10 , v246, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v10 , v246, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v11 , v246, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v11 , v246, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v12 , v246, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v12 , v246, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v13 , v246, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v13 , v246, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v14 , v246, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v14 , v246, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v15 , v246, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v15 , v246, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v232 , v16 , v250, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v16 , v250, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v17 , v250, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v17 , v250, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v18 , v250, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v18 , v250, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v19 , v250, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v19 , v250, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v20 , v250, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v20 , v250, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v21 , v250, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v21 , v250, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v22 , v250, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v22 , v250, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v23 , v250, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v23 , v250, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v232 , v24 , v254, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v24 , v254, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v25 , v254, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v25 , v254, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v26 , v254, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v26 , v254, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v27 , v254, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v27 , v254, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v28 , v254, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v28 , v254, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v29 , v254, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v29 , v254, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v30 , v254, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v30 , v254, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v31 , v254, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v31 , v254, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5155
    v_pk_fma_f32 v[192:193] , v[232:233] , v[232:233] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[234:235] , v[234:235] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[236:237] , v[236:237] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[238:239] , v[238:239] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[240:241] , v[240:241] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[242:243] , v[242:243] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[244:245] , v[244:245] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[246:247] , v[246:247] , v[194:195]
    v_cvt_pk_bf16_f32 v80 , v232 , v233
    v_cvt_pk_bf16_f32 v81 , v234 , v235
    v_cvt_pk_bf16_f32 v82 , v236 , v237
    v_cvt_pk_bf16_f32 v83 , v238 , v239
    v_cvt_pk_bf16_f32 v84 , v240 , v241
    v_cvt_pk_bf16_f32 v85 , v242 , v243
    v_cvt_pk_bf16_f32 v86 , v244 , v245
    v_cvt_pk_bf16_f32 v87 , v246 , v247
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v176 , v80 , v234, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v80 , v234, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v81 , v234, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v81 , v234, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v82 , v234, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v82 , v234, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v83 , v234, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v83 , v234, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v84 , v234, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v84 , v234, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v85 , v234, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v85 , v234, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v86 , v234, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v86 , v234, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v87 , v234, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v87 , v234, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_cmp_eq_u32 s96, 0
    s_cbranch_scc0 5
    s_get_pc_i64 s[80:81]
    s_prefetch_inst s[80:81], 0x55cc, null, 31
    s_prefetch_inst s[80:81], 0x65cc, null, 31
    s_wait_dscnt 0x16
    v_fma_mix_f32_bf16 v196, v96, v225, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v96, v225, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v97, v225, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v97, v225, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[96:99], v220 offset:3072
    v_fma_mix_f32_bf16 v200, v98, v225, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v98, v225, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v99, v225, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v99, v225, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[100:103], v220 offset:3584
    v_fma_mix_f32_bf16 v204, v100, v225, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v100, v225, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v101, v225, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v101, v225, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v102, v225, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v102, v225, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v103, v225, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v103, v225, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v0 , v241, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v0 , v241, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v1 , v241, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v1 , v241, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[80:87] , v[48:55], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[104:107], v220 offset:4096
    v_fma_mix_f32_bf16 v200, v2 , v241, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v2 , v241, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[108:111], v220 offset:4608
    v_fma_mix_f32_bf16 v202, v3 , v241, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v3 , v241, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[80:87] , v[64:71], v[208:215]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[112:115], v220 offset:5120
    v_fma_mix_f32_bf16 v204, v4 , v241, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v4 , v241, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[116:119], v220 offset:5632
    v_fma_mix_f32_bf16 v206, v5 , v241, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v5 , v241, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[80:87] , v[56:63], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[144:147], v222 offset:3072
    v_fma_mix_f32_bf16 v208, v6 , v241, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v6 , v241, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[148:151], v222 offset:3584
    v_fma_mix_f32_bf16 v210, v7 , v241, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v7 , v241, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v250 , v[80:83]
    ds_store_b128 v250 , v[84:87] offset:32
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v8 , v245, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v8 , v245, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v9 , v245, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v9 , v245, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v10 , v245, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v10 , v245, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v11 , v245, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v11 , v245, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v12 , v245, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v12 , v245, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v13 , v245, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v13 , v245, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v14 , v245, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v14 , v245, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v15 , v245, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v15 , v245, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v16 , v249, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v16 , v249, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v17 , v249, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v17 , v249, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v18 , v249, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v18 , v249, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v19 , v249, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v19 , v249, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v20 , v249, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v20 , v249, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v21 , v249, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v21 , v249, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v22 , v249, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v22 , v249, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v23 , v249, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v23 , v249, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v24 , v253, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v24 , v253, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v25 , v253, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v25 , v253, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v26 , v253, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v26 , v253, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v27 , v253, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v27 , v253, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v28 , v253, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v28 , v253, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v29 , v253, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v29 , v253, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v30 , v253, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v30 , v253, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v31 , v253, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v31 , v253, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_fma_f32 v[192:193] , v[196:197], v[196:197], v[192:193]
    v_pk_fma_f32 v[194:195] , v[198:199], v[198:199], v[194:195]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v72 , v196, v197
    v_cvt_pk_bf16_f32 v73 , v198, v199
    v_cvt_pk_bf16_f32 v74 , v200, v201
    v_cvt_pk_bf16_f32 v75 , v202, v203
    v_cvt_pk_bf16_f32 v76 , v204, v205
    v_cvt_pk_bf16_f32 v77 , v206, v207
    v_cvt_pk_bf16_f32 v78 , v208, v209
    v_cvt_pk_bf16_f32 v79 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v72 , v233, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v72 , v233, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v73 , v233, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v73 , v233, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v74 , v233, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v74 , v233, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v75 , v233, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v75 , v233, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v76 , v233, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v76 , v233, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v77 , v233, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v77 , v233, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v78 , v233, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v78 , v233, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v79 , v233, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v79 , v233, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_wait_dscnt 0x1a
    v_fma_mix_f32_bf16 v196, v96 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v96 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v97 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v97 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[152:155], v222 offset:4096
    v_fma_mix_f32_bf16 v200, v98 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v98 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v99 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v99 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[156:159], v222 offset:4608
    v_fma_mix_f32_bf16 v204, v100 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v100 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v101 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v101 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v102 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v102 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v103 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v103 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v0 , v243, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v0 , v243, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v1 , v243, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v1 , v243, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[72:79] , v[24:31], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[160:163], v222 offset:5120
    v_fma_mix_f32_bf16 v200, v2 , v243, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v2 , v243, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[164:167], v222 offset:5632
    v_fma_mix_f32_bf16 v202, v3 , v243, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v3 , v243, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[72:79] , v[40:47], v[208:215]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[120:123], v221 offset:3072
    v_fma_mix_f32_bf16 v204, v4 , v243, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v4 , v243, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[124:127], v221 offset:3584
    v_fma_mix_f32_bf16 v206, v5 , v243, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v5 , v243, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[72:79] , v[32:39], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[128:131], v221 offset:4096
    v_fma_mix_f32_bf16 v208, v6 , v243, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v6 , v243, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[132:135], v221 offset:4608
    v_fma_mix_f32_bf16 v210, v7 , v243, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v7 , v243, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v249 , v[72:75]
    ds_store_b128 v249 , v[76:79] offset:32
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v8 , v247, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v8 , v247, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v9 , v247, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v9 , v247, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v10 , v247, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v10 , v247, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v11 , v247, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v11 , v247, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v12 , v247, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v12 , v247, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v13 , v247, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v13 , v247, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v14 , v247, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v14 , v247, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v15 , v247, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v15 , v247, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v16 , v251, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v16 , v251, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v17 , v251, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v17 , v251, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v18 , v251, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v18 , v251, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v19 , v251, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v19 , v251, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v20 , v251, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v20 , v251, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v21 , v251, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v21 , v251, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v22 , v251, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v22 , v251, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v23 , v251, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v23 , v251, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v24 , v255, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v24 , v255, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v25 , v255, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v25 , v255, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v26 , v255, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v26 , v255, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v27 , v255, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v27 , v255, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v28 , v255, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v28 , v255, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v29 , v255, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v29 , v255, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v30 , v255, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v30 , v255, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v31 , v255, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v31 , v255, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_fma_f32 v[192:193] , v[196:197], v[196:197], v[192:193]
    v_pk_fma_f32 v[194:195] , v[198:199], v[198:199], v[194:195]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v88 , v196, v197
    v_cvt_pk_bf16_f32 v89 , v198, v199
    v_cvt_pk_bf16_f32 v90 , v200, v201
    v_cvt_pk_bf16_f32 v91 , v202, v203
    v_cvt_pk_bf16_f32 v92 , v204, v205
    v_cvt_pk_bf16_f32 v93 , v206, v207
    v_cvt_pk_bf16_f32 v94 , v208, v209
    v_cvt_pk_bf16_f32 v95 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v88 , v235, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v88 , v235, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v89 , v235, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v89 , v235, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v90 , v235, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v90 , v235, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v91 , v235, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v91 , v235, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v92 , v235, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v92 , v235, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v93 , v235, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v93 , v235, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v94 , v235, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v94 , v235, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v95 , v235, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v95 , v235, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_set_vgpr_msb 0x545
    v_cvt_pk_bf16_f32 v96 , v176 , v177
    v_cvt_pk_bf16_f32 v97 , v178 , v179
    v_cvt_pk_bf16_f32 v98 , v180 , v181
    v_cvt_pk_bf16_f32 v99 , v182 , v183
    v_cvt_pk_bf16_f32 v100 , v184 , v185
    v_cvt_pk_bf16_f32 v101 , v186 , v187
    v_cvt_pk_bf16_f32 v102 , v188 , v189
    v_cvt_pk_bf16_f32 v103 , v190 , v191
    v_add_f32_e32 v192 , v192 , v193
    v_add_f32_e32 v194 , v194 , v195
    v_add_f32_e32 v192 , v192 , v194
    v_add_f32_e32 v253 , v253 , v192
    s_wait_dscnt 0x14
    s_wait_loadcnt 0x10
    s_set_vgpr_msb 0x4505
    v_fma_mix_f32_bf16 v196, v104 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v104 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v105 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v105 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[136:139], v221 offset:5120
    v_fma_mix_f32_bf16 v200, v106 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v106 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v107 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v107 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[140:143], v221 offset:5632
    v_fma_mix_f32_bf16 v204, v108 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v108 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v109 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v109 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v110 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v110 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v111 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v111 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v32 , v240, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v32 , v240, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v33 , v240, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v33 , v240, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[88:95] , v[72:79], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[168:171], v223 offset:3072
    v_fma_mix_f32_bf16 v200, v34 , v240, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v34 , v240, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[172:175], v223 offset:3584
    v_fma_mix_f32_bf16 v202, v35 , v240, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v35 , v240, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[88:95] , v[88:95], v[208:215]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[176:179], v223 offset:4096
    v_fma_mix_f32_bf16 v204, v36 , v240, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v36 , v240, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[180:183], v223 offset:4608
    v_fma_mix_f32_bf16 v206, v37 , v240, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v37 , v240, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[88:95] , v[80:87], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[184:187], v223 offset:5120
    v_fma_mix_f32_bf16 v208, v38 , v240, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v38 , v240, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[188:191], v223 offset:5632
    v_fma_mix_f32_bf16 v210, v39 , v240, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v39 , v240, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v251 , v[88:91]
    ds_store_b128 v251 , v[92:95] offset:32
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v40 , v244, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v40 , v244, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v41 , v244, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v41 , v244, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v42 , v244, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v42 , v244, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v43 , v244, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v43 , v244, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v44 , v244, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v44 , v244, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v45 , v244, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v45 , v244, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v46 , v244, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v46 , v244, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v47 , v244, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v47 , v244, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v48 , v248, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v48 , v248, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v49 , v248, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v49 , v248, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v50 , v248, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v50 , v248, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v51 , v248, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v51 , v248, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v52 , v248, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v52 , v248, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v53 , v248, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v53 , v248, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v54 , v248, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v54 , v248, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v55 , v248, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v55 , v248, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v56 , v252, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v56 , v252, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v57 , v252, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v57 , v252, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v58 , v252, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v58 , v252, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v59 , v252, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v59 , v252, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v60 , v252, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v60 , v252, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v61 , v252, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v61 , v252, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v62 , v252, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v62 , v252, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v63 , v252, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v63 , v252, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_mul_f32 v[192:193] , v[196:197], v[196:197]
    v_pk_mul_f32 v[194:195] , v[198:199], v[198:199]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v64 , v196, v197
    v_cvt_pk_bf16_f32 v65 , v198, v199
    v_cvt_pk_bf16_f32 v66 , v200, v201
    v_cvt_pk_bf16_f32 v67 , v202, v203
    v_cvt_pk_bf16_f32 v68 , v204, v205
    v_cvt_pk_bf16_f32 v69 , v206, v207
    v_cvt_pk_bf16_f32 v70 , v208, v209
    v_cvt_pk_bf16_f32 v71 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v64 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v177 , v64 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v178 , v65 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v179 , v65 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v180 , v66 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v181 , v66 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v182 , v67 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v183 , v67 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v184 , v68 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v185 , v68 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v186 , v69 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v187 , v69 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v188 , v70 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v189 , v70 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v190 , v71 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v191 , v71 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x5155
    s_wait_dscnt 0x14
    v_fma_mix_f32_bf16 v232 , v104 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v233 , v104 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v234 , v105 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v235 , v105 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[0:3] , v216 offset:128
    v_fma_mix_f32_bf16 v236 , v106 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v237 , v106 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v238 , v107 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v239 , v107 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[4:7] , v216 offset:160
    v_fma_mix_f32_bf16 v240 , v108 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v241 , v108 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v242 , v109 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v243 , v109 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v244 , v110 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v245 , v110 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v246 , v111 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v247 , v111 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v232 , v32 , v242, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v32 , v242, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v33 , v242, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v33 , v242, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[64:71] , v[96:103], v[200:207]
    ds_load_b128 v[8:11] , v217 offset:128
    v_fma_mix_f32_bf16 v236 , v34 , v242, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v34 , v242, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[12:15] , v217 offset:160
    v_fma_mix_f32_bf16 v238 , v35 , v242, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v35 , v242, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[64:71] , v[112:119], v[208:215]
    ds_load_b128 v[16:19] , v218 offset:128
    v_fma_mix_f32_bf16 v240 , v36 , v242, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v36 , v242, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[20:23] , v218 offset:160
    v_fma_mix_f32_bf16 v242 , v37 , v242, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v37 , v242, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[64:71] , v[104:111], v[200:207]
    ds_load_b128 v[24:27] , v219 offset:128
    v_fma_mix_f32_bf16 v244 , v38 , v242, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v38 , v242, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[28:31] , v219 offset:160
    v_fma_mix_f32_bf16 v246 , v39 , v242, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v39 , v242, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5155
    ds_store_b128 v248 , v[64:67] offset:64
    ds_store_b128 v248 , v[68:71] offset:96
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v232 , v40 , v246, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v40 , v246, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v41 , v246, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v41 , v246, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v42 , v246, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v42 , v246, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v43 , v246, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v43 , v246, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v44 , v246, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v44 , v246, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v45 , v246, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v45 , v246, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v46 , v246, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v46 , v246, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v47 , v246, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v47 , v246, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v232 , v48 , v250, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v48 , v250, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v49 , v250, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v49 , v250, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v50 , v250, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v50 , v250, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v51 , v250, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v51 , v250, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v52 , v250, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v52 , v250, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v53 , v250, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v53 , v250, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v54 , v250, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v54 , v250, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v55 , v250, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v55 , v250, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v232 , v56 , v254, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v56 , v254, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v57 , v254, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v57 , v254, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v58 , v254, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v58 , v254, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v59 , v254, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v59 , v254, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v60 , v254, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v60 , v254, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v61 , v254, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v61 , v254, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v62 , v254, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v62 , v254, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v63 , v254, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v63 , v254, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5155
    v_pk_fma_f32 v[192:193] , v[232:233] , v[232:233] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[234:235] , v[234:235] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[236:237] , v[236:237] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[238:239] , v[238:239] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[240:241] , v[240:241] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[242:243] , v[242:243] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[244:245] , v[244:245] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[246:247] , v[246:247] , v[194:195]
    v_cvt_pk_bf16_f32 v80 , v232 , v233
    v_cvt_pk_bf16_f32 v81 , v234 , v235
    v_cvt_pk_bf16_f32 v82 , v236 , v237
    v_cvt_pk_bf16_f32 v83 , v238 , v239
    v_cvt_pk_bf16_f32 v84 , v240 , v241
    v_cvt_pk_bf16_f32 v85 , v242 , v243
    v_cvt_pk_bf16_f32 v86 , v244 , v245
    v_cvt_pk_bf16_f32 v87 , v246 , v247
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v176 , v80 , v234, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v80 , v234, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v81 , v234, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v81 , v234, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v82 , v234, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v82 , v234, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v83 , v234, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v83 , v234, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v84 , v234, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v84 , v234, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v85 , v234, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v85 , v234, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v86 , v234, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v86 , v234, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v87 , v234, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v87 , v234, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_wait_dscnt 0x14
    v_fma_mix_f32_bf16 v196, v104 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v104 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v105 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v105 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[0:3], v220 offset:6144
    v_fma_mix_f32_bf16 v200, v106 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v106 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v107 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v107 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[4:7], v220 offset:6656
    v_fma_mix_f32_bf16 v204, v108 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v108 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v109 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v109 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v110 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v110 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v111 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v111 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v32 , v241, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v32 , v241, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v33 , v241, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v33 , v241, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[80:87] , v[144:151], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[8:11], v220 offset:7168
    v_fma_mix_f32_bf16 v200, v34 , v241, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v34 , v241, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[12:15], v220 offset:7680
    v_fma_mix_f32_bf16 v202, v35 , v241, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v35 , v241, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[80:87] , v[160:167], v[208:215]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[16:19], v220 offset:8192
    v_fma_mix_f32_bf16 v204, v36 , v241, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v36 , v241, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[20:23], v220 offset:8704
    v_fma_mix_f32_bf16 v206, v37 , v241, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v37 , v241, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[80:87] , v[152:159], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[48:51], v222 offset:6144
    v_fma_mix_f32_bf16 v208, v38 , v241, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v38 , v241, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[52:55], v222 offset:6656
    v_fma_mix_f32_bf16 v210, v39 , v241, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v39 , v241, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v250 , v[80:83] offset:64
    ds_store_b128 v250 , v[84:87] offset:96
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v40 , v245, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v40 , v245, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v41 , v245, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v41 , v245, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v42 , v245, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v42 , v245, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v43 , v245, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v43 , v245, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v44 , v245, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v44 , v245, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v45 , v245, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v45 , v245, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v46 , v245, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v46 , v245, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v47 , v245, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v47 , v245, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v48 , v249, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v48 , v249, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v49 , v249, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v49 , v249, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v50 , v249, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v50 , v249, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v51 , v249, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v51 , v249, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v52 , v249, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v52 , v249, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v53 , v249, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v53 , v249, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v54 , v249, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v54 , v249, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v55 , v249, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v55 , v249, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v56 , v253, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v56 , v253, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v57 , v253, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v57 , v253, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v58 , v253, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v58 , v253, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v59 , v253, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v59 , v253, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v60 , v253, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v60 , v253, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v61 , v253, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v61 , v253, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v62 , v253, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v62 , v253, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v63 , v253, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v63 , v253, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_fma_f32 v[192:193] , v[196:197], v[196:197], v[192:193]
    v_pk_fma_f32 v[194:195] , v[198:199], v[198:199], v[194:195]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v72 , v196, v197
    v_cvt_pk_bf16_f32 v73 , v198, v199
    v_cvt_pk_bf16_f32 v74 , v200, v201
    v_cvt_pk_bf16_f32 v75 , v202, v203
    v_cvt_pk_bf16_f32 v76 , v204, v205
    v_cvt_pk_bf16_f32 v77 , v206, v207
    v_cvt_pk_bf16_f32 v78 , v208, v209
    v_cvt_pk_bf16_f32 v79 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v72 , v233, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v72 , v233, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v73 , v233, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v73 , v233, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v74 , v233, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v74 , v233, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v75 , v233, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v75 , v233, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v76 , v233, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v76 , v233, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v77 , v233, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v77 , v233, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v78 , v233, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v78 , v233, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v79 , v233, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v79 , v233, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_wait_dscnt 0x14
    v_fma_mix_f32_bf16 v196, v104 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v104 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v105 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v105 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[56:59], v222 offset:7168
    v_fma_mix_f32_bf16 v200, v106 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v106 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v107 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v107 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[60:63], v222 offset:7680
    v_fma_mix_f32_bf16 v204, v108 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v108 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v109 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v109 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v110 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v110 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v111 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v111 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v32 , v243, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v32 , v243, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v33 , v243, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v33 , v243, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[72:79] , v[120:127], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[64:67], v222 offset:8192
    v_fma_mix_f32_bf16 v200, v34 , v243, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v34 , v243, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[68:71], v222 offset:8704
    v_fma_mix_f32_bf16 v202, v35 , v243, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v35 , v243, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[72:79] , v[136:143], v[208:215]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[24:27], v221 offset:6144
    v_fma_mix_f32_bf16 v204, v36 , v243, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v36 , v243, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[28:31], v221 offset:6656
    v_fma_mix_f32_bf16 v206, v37 , v243, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v37 , v243, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[72:79] , v[128:135], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[32:35], v221 offset:7168
    v_fma_mix_f32_bf16 v208, v38 , v243, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v38 , v243, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[36:39], v221 offset:7680
    v_fma_mix_f32_bf16 v210, v39 , v243, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v39 , v243, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v249 , v[72:75] offset:64
    ds_store_b128 v249 , v[76:79] offset:96
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v40 , v247, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v40 , v247, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v41 , v247, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v41 , v247, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v42 , v247, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v42 , v247, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v43 , v247, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v43 , v247, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v44 , v247, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v44 , v247, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v45 , v247, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v45 , v247, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v46 , v247, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v46 , v247, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v47 , v247, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v47 , v247, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v48 , v251, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v48 , v251, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v49 , v251, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v49 , v251, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v50 , v251, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v50 , v251, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v51 , v251, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v51 , v251, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v52 , v251, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v52 , v251, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v53 , v251, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v53 , v251, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v54 , v251, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v54 , v251, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v55 , v251, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v55 , v251, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v56 , v255, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v56 , v255, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v57 , v255, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v57 , v255, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v58 , v255, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v58 , v255, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v59 , v255, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v59 , v255, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v60 , v255, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v60 , v255, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v61 , v255, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v61 , v255, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v62 , v255, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v62 , v255, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v63 , v255, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v63 , v255, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_fma_f32 v[192:193] , v[196:197], v[196:197], v[192:193]
    v_pk_fma_f32 v[194:195] , v[198:199], v[198:199], v[194:195]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v88 , v196, v197
    v_cvt_pk_bf16_f32 v89 , v198, v199
    v_cvt_pk_bf16_f32 v90 , v200, v201
    v_cvt_pk_bf16_f32 v91 , v202, v203
    v_cvt_pk_bf16_f32 v92 , v204, v205
    v_cvt_pk_bf16_f32 v93 , v206, v207
    v_cvt_pk_bf16_f32 v94 , v208, v209
    v_cvt_pk_bf16_f32 v95 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v88 , v235, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v88 , v235, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v89 , v235, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v89 , v235, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v90 , v235, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v90 , v235, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v91 , v235, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v91 , v235, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v92 , v235, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v92 , v235, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v93 , v235, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v93 , v235, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v94 , v235, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v94 , v235, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v95 , v235, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v95 , v235, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_set_vgpr_msb 0x545
    v_cvt_pk_bf16_f32 v104 , v176 , v177
    v_cvt_pk_bf16_f32 v105 , v178 , v179
    v_cvt_pk_bf16_f32 v106 , v180 , v181
    v_cvt_pk_bf16_f32 v107 , v182 , v183
    v_cvt_pk_bf16_f32 v108 , v184 , v185
    v_cvt_pk_bf16_f32 v109 , v186 , v187
    v_cvt_pk_bf16_f32 v110 , v188 , v189
    v_cvt_pk_bf16_f32 v111 , v190 , v191
    v_add_f32_e32 v192 , v192 , v193
    v_add_f32_e32 v194 , v194 , v195
    v_add_f32_e32 v192 , v192 , v194
    v_add_f32_e32 v253 , v253 , v192
    s_cmp_eq_u32 s96, 0
    s_cbranch_scc0 5
    s_get_pc_i64 s[80:81]
    s_prefetch_inst s[80:81], 0x5c70, null, 31
    s_prefetch_inst s[80:81], 0x6c70, null, 31
    s_wait_dscnt 0x14
    s_wait_loadcnt 0xe
    s_set_vgpr_msb 0x4505
    v_fma_mix_f32_bf16 v196, v112 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v112 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v113 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v113 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[40:43], v221 offset:8192
    v_fma_mix_f32_bf16 v200, v114 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v114 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v115 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v115 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[44:47], v221 offset:8704
    v_fma_mix_f32_bf16 v204, v116 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v116 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v117 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v117 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v118 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v118 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v119 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v119 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v0 , v240, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v0 , v240, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v1 , v240, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v1 , v240, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[88:95] , v[168:175], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[72:75], v223 offset:6144
    v_fma_mix_f32_bf16 v200, v2 , v240, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v2 , v240, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[76:79], v223 offset:6656
    v_fma_mix_f32_bf16 v202, v3 , v240, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v3 , v240, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[88:95] , v[184:191], v[208:215]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[80:83], v223 offset:7168
    v_fma_mix_f32_bf16 v204, v4 , v240, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v4 , v240, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[84:87], v223 offset:7680
    v_fma_mix_f32_bf16 v206, v5 , v240, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v5 , v240, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[88:95] , v[176:183], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[88:91], v223 offset:8192
    v_fma_mix_f32_bf16 v208, v6 , v240, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v6 , v240, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[92:95], v223 offset:8704
    v_fma_mix_f32_bf16 v210, v7 , v240, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v7 , v240, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v251 , v[88:91] offset:64
    ds_store_b128 v251 , v[92:95] offset:96
    s_set_vgpr_msb 0x58a
    ds_store_b32 v253 , v253
    ds_load_b32 v255 , v254
    s_set_vgpr_msb 0x8a05
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v8 , v244, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v8 , v244, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v9 , v244, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v9 , v244, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v10 , v244, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v10 , v244, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v11 , v244, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v11 , v244, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v12 , v244, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v12 , v244, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v13 , v244, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v13 , v244, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v14 , v244, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v14 , v244, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v15 , v244, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v15 , v244, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v16 , v248, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v16 , v248, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v17 , v248, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v17 , v248, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v18 , v248, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v18 , v248, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v19 , v248, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v19 , v248, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v20 , v248, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v20 , v248, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v21 , v248, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v21 , v248, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v22 , v248, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v22 , v248, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v23 , v248, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v23 , v248, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v24 , v252, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v24 , v252, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v25 , v252, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v25 , v252, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v26 , v252, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v26 , v252, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v27 , v252, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v27 , v252, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v28 , v252, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v28 , v252, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v29 , v252, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v29 , v252, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v30 , v252, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v30 , v252, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v31 , v252, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v31 , v252, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_mul_f32 v[192:193] , v[196:197], v[196:197]
    v_pk_mul_f32 v[194:195] , v[198:199], v[198:199]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v64 , v196, v197
    v_cvt_pk_bf16_f32 v65 , v198, v199
    v_cvt_pk_bf16_f32 v66 , v200, v201
    v_cvt_pk_bf16_f32 v67 , v202, v203
    v_cvt_pk_bf16_f32 v68 , v204, v205
    v_cvt_pk_bf16_f32 v69 , v206, v207
    v_cvt_pk_bf16_f32 v70 , v208, v209
    v_cvt_pk_bf16_f32 v71 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v64 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v177 , v64 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v178 , v65 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v179 , v65 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v180 , v66 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v181 , v66 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v182 , v67 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v183 , v67 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v184 , v68 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v185 , v68 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v186 , v69 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v187 , v69 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v188 , v70 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v189 , v70 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v190 , v71 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v191 , v71 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x5155
    v_fma_mix_f32_bf16 v196 , v96 , v96 , 0 op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v197 , v96 , v96 , 0 op_sel:[1,1,0] op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v198 , v97 , v97 , 0 op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v199 , v97 , v97 , 0 op_sel:[1,1,0] op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v196 , v98 , v98 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v98 , v98 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v198 , v99 , v99 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v99 , v99 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v196 , v100 , v100 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v100 , v100 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    s_wait_dscnt 0x0
    s_barrier_signal -1
    v_fma_mix_f32_bf16 v198 , v101 , v101 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v101 , v101 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v196 , v102 , v102 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v102 , v102 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v198 , v103 , v103 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v103 , v103 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_add_f32_e32 v196 , v196 , v197
    v_add_f32_e32 v198 , v198 , v199
    v_add_f32_e32 v196 , v196 , v198
    v_add_f32_e32 v254 , v254 , v196
    v_fma_mix_f32_bf16 v196 , v104 , v104 , 0 op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v197 , v104 , v104 , 0 op_sel:[1,1,0] op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v198 , v105 , v105 , 0 op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v199 , v105 , v105 , 0 op_sel:[1,1,0] op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v196 , v106 , v106 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v106 , v106 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v198 , v107 , v107 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v107 , v107 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v196 , v108 , v108 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v108 , v108 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v198 , v109 , v109 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v109 , v109 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v196 , v110 , v110 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v110 , v110 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v198 , v111 , v111 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v111 , v111 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_add_f32_e32 v196 , v196 , v197
    v_add_f32_e32 v198 , v198 , v199
    v_add_f32_e32 v196 , v196 , v198
    v_add_f32_e32 v254 , v254 , v196
    s_barrier_wait 0xffff
    tensor_store_from_lds s[64:67], s[56:63], s[84:87], s[88:91] th:TH_STORE_NT_WB
    s_add_co_u32 s65, s65, 0x80
    s_add_co_u32 s66, s66, 0x80
    s_add_co_ci_u32 s67, s67, 0
    s_wait_dscnt 0x14
    v_fma_mix_f32_bf16 v232 , v112 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v233 , v112 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v234 , v113 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v235 , v113 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[32:35] , v216 offset:192
    v_fma_mix_f32_bf16 v236 , v114 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v237 , v114 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v238 , v115 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v239 , v115 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[36:39] , v216 offset:224
    v_fma_mix_f32_bf16 v240 , v116 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v241 , v116 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v242 , v117 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v243 , v117 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v244 , v118 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v245 , v118 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v246 , v119 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v247 , v119 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v232 , v0 , v242, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v0 , v242, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v1 , v242, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v1 , v242, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[64:71] , v[0:7], v[200:207]
    ds_load_b128 v[40:43] , v217 offset:192
    v_fma_mix_f32_bf16 v236 , v2 , v242, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v2 , v242, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[44:47] , v217 offset:224
    v_fma_mix_f32_bf16 v238 , v3 , v242, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v3 , v242, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[64:71] , v[16:23], v[208:215]
    ds_load_b128 v[48:51] , v218 offset:192
    v_fma_mix_f32_bf16 v240 , v4 , v242, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v4 , v242, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[52:55] , v218 offset:224
    v_fma_mix_f32_bf16 v242 , v5 , v242, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v5 , v242, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[64:71] , v[8:15], v[200:207]
    ds_load_b128 v[56:59] , v219 offset:192
    v_fma_mix_f32_bf16 v244 , v6 , v242, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v6 , v242, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[60:63] , v219 offset:224
    v_fma_mix_f32_bf16 v246 , v7 , v242, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v7 , v242, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5155
    ds_store_b128 v248 , v[64:67] offset:128
    ds_store_b128 v248 , v[68:71] offset:160
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v232 , v8 , v246, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v8 , v246, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v9 , v246, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v9 , v246, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v10 , v246, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v10 , v246, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v11 , v246, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v11 , v246, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v12 , v246, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v12 , v246, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v13 , v246, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v13 , v246, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v14 , v246, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v14 , v246, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v15 , v246, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v15 , v246, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v232 , v16 , v250, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v16 , v250, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v17 , v250, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v17 , v250, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v18 , v250, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v18 , v250, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v19 , v250, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v19 , v250, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v20 , v250, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v20 , v250, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v21 , v250, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v21 , v250, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v22 , v250, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v22 , v250, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v23 , v250, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v23 , v250, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v232 , v24 , v254, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v24 , v254, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v25 , v254, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v25 , v254, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v26 , v254, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v26 , v254, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v27 , v254, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v27 , v254, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v28 , v254, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v28 , v254, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v29 , v254, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v29 , v254, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v30 , v254, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v30 , v254, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v31 , v254, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v31 , v254, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5155
    v_pk_fma_f32 v[192:193] , v[232:233] , v[232:233] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[234:235] , v[234:235] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[236:237] , v[236:237] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[238:239] , v[238:239] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[240:241] , v[240:241] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[242:243] , v[242:243] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[244:245] , v[244:245] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[246:247] , v[246:247] , v[194:195]
    v_cvt_pk_bf16_f32 v80 , v232 , v233
    v_cvt_pk_bf16_f32 v81 , v234 , v235
    v_cvt_pk_bf16_f32 v82 , v236 , v237
    v_cvt_pk_bf16_f32 v83 , v238 , v239
    v_cvt_pk_bf16_f32 v84 , v240 , v241
    v_cvt_pk_bf16_f32 v85 , v242 , v243
    v_cvt_pk_bf16_f32 v86 , v244 , v245
    v_cvt_pk_bf16_f32 v87 , v246 , v247
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v176 , v80 , v234, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v80 , v234, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v81 , v234, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v81 , v234, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v82 , v234, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v82 , v234, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v83 , v234, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v83 , v234, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v84 , v234, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v84 , v234, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v85 , v234, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v85 , v234, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v86 , v234, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v86 , v234, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v87 , v234, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v87 , v234, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_wait_dscnt 0x14
    v_fma_mix_f32_bf16 v196, v112 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v112 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v113 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v113 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[96:99], v220 offset:9216
    v_fma_mix_f32_bf16 v200, v114 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v114 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v115 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v115 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[100:103], v220 offset:9728
    v_fma_mix_f32_bf16 v204, v116 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v116 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v117 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v117 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v118 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v118 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v119 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v119 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v0 , v241, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v0 , v241, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v1 , v241, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v1 , v241, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[80:87] , v[48:55], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[104:107], v220 offset:10240
    v_fma_mix_f32_bf16 v200, v2 , v241, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v2 , v241, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[108:111], v220 offset:10752
    v_fma_mix_f32_bf16 v202, v3 , v241, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v3 , v241, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[80:87] , v[64:71], v[208:215]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[112:115], v220 offset:11264
    v_fma_mix_f32_bf16 v204, v4 , v241, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v4 , v241, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[116:119], v220 offset:11776
    v_fma_mix_f32_bf16 v206, v5 , v241, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v5 , v241, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[80:87] , v[56:63], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[144:147], v222 offset:9216
    v_fma_mix_f32_bf16 v208, v6 , v241, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v6 , v241, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[148:151], v222 offset:9728
    v_fma_mix_f32_bf16 v210, v7 , v241, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v7 , v241, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v250 , v[80:83] offset:128
    ds_store_b128 v250 , v[84:87] offset:160
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v8 , v245, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v8 , v245, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v9 , v245, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v9 , v245, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v10 , v245, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v10 , v245, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v11 , v245, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v11 , v245, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v12 , v245, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v12 , v245, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v13 , v245, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v13 , v245, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v14 , v245, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v14 , v245, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v15 , v245, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v15 , v245, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v16 , v249, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v16 , v249, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v17 , v249, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v17 , v249, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v18 , v249, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v18 , v249, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v19 , v249, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v19 , v249, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v20 , v249, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v20 , v249, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v21 , v249, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v21 , v249, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v22 , v249, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v22 , v249, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v23 , v249, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v23 , v249, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v24 , v253, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v24 , v253, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v25 , v253, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v25 , v253, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v26 , v253, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v26 , v253, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v27 , v253, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v27 , v253, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v28 , v253, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v28 , v253, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v29 , v253, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v29 , v253, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v30 , v253, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v30 , v253, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v31 , v253, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v31 , v253, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_fma_f32 v[192:193] , v[196:197], v[196:197], v[192:193]
    v_pk_fma_f32 v[194:195] , v[198:199], v[198:199], v[194:195]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v72 , v196, v197
    v_cvt_pk_bf16_f32 v73 , v198, v199
    v_cvt_pk_bf16_f32 v74 , v200, v201
    v_cvt_pk_bf16_f32 v75 , v202, v203
    v_cvt_pk_bf16_f32 v76 , v204, v205
    v_cvt_pk_bf16_f32 v77 , v206, v207
    v_cvt_pk_bf16_f32 v78 , v208, v209
    v_cvt_pk_bf16_f32 v79 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v72 , v233, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v72 , v233, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v73 , v233, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v73 , v233, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v74 , v233, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v74 , v233, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v75 , v233, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v75 , v233, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v76 , v233, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v76 , v233, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v77 , v233, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v77 , v233, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v78 , v233, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v78 , v233, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v79 , v233, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v79 , v233, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_wait_dscnt 0x14
    v_fma_mix_f32_bf16 v196, v112 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v112 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v113 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v113 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[152:155], v222 offset:10240
    v_fma_mix_f32_bf16 v200, v114 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v114 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v115 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v115 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[156:159], v222 offset:10752
    v_fma_mix_f32_bf16 v204, v116 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v116 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v117 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v117 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v118 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v118 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v119 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v119 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v0 , v243, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v0 , v243, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v1 , v243, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v1 , v243, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[72:79] , v[24:31], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[160:163], v222 offset:11264
    v_fma_mix_f32_bf16 v200, v2 , v243, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v2 , v243, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[164:167], v222 offset:11776
    v_fma_mix_f32_bf16 v202, v3 , v243, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v3 , v243, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[72:79] , v[40:47], v[208:215]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[120:123], v221 offset:9216
    v_fma_mix_f32_bf16 v204, v4 , v243, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v4 , v243, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[124:127], v221 offset:9728
    v_fma_mix_f32_bf16 v206, v5 , v243, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v5 , v243, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[72:79] , v[32:39], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[128:131], v221 offset:10240
    v_fma_mix_f32_bf16 v208, v6 , v243, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v6 , v243, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[132:135], v221 offset:10752
    v_fma_mix_f32_bf16 v210, v7 , v243, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v7 , v243, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v249 , v[72:75] offset:128
    ds_store_b128 v249 , v[76:79] offset:160
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v8 , v247, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v8 , v247, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v9 , v247, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v9 , v247, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v10 , v247, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v10 , v247, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v11 , v247, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v11 , v247, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v12 , v247, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v12 , v247, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v13 , v247, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v13 , v247, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v14 , v247, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v14 , v247, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v15 , v247, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v15 , v247, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v16 , v251, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v16 , v251, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v17 , v251, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v17 , v251, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v18 , v251, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v18 , v251, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v19 , v251, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v19 , v251, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v20 , v251, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v20 , v251, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v21 , v251, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v21 , v251, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v22 , v251, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v22 , v251, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v23 , v251, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v23 , v251, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v24 , v255, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v24 , v255, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v25 , v255, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v25 , v255, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v26 , v255, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v26 , v255, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v27 , v255, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v27 , v255, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v28 , v255, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v28 , v255, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v29 , v255, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v29 , v255, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v30 , v255, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v30 , v255, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v31 , v255, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v31 , v255, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_fma_f32 v[192:193] , v[196:197], v[196:197], v[192:193]
    v_pk_fma_f32 v[194:195] , v[198:199], v[198:199], v[194:195]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v88 , v196, v197
    v_cvt_pk_bf16_f32 v89 , v198, v199
    v_cvt_pk_bf16_f32 v90 , v200, v201
    v_cvt_pk_bf16_f32 v91 , v202, v203
    v_cvt_pk_bf16_f32 v92 , v204, v205
    v_cvt_pk_bf16_f32 v93 , v206, v207
    v_cvt_pk_bf16_f32 v94 , v208, v209
    v_cvt_pk_bf16_f32 v95 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v88 , v235, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v88 , v235, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v89 , v235, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v89 , v235, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v90 , v235, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v90 , v235, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v91 , v235, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v91 , v235, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v92 , v235, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v92 , v235, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v93 , v235, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v93 , v235, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v94 , v235, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v94 , v235, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v95 , v235, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v95 , v235, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_set_vgpr_msb 0x545
    v_cvt_pk_bf16_f32 v112 , v176 , v177
    v_cvt_pk_bf16_f32 v113 , v178 , v179
    v_cvt_pk_bf16_f32 v114 , v180 , v181
    v_cvt_pk_bf16_f32 v115 , v182 , v183
    v_cvt_pk_bf16_f32 v116 , v184 , v185
    v_cvt_pk_bf16_f32 v117 , v186 , v187
    v_cvt_pk_bf16_f32 v118 , v188 , v189
    v_cvt_pk_bf16_f32 v119 , v190 , v191
    v_add_f32_e32 v192 , v192 , v193
    v_add_f32_e32 v194 , v194 , v195
    v_add_f32_e32 v192 , v192 , v194
    v_add_f32_e32 v253 , v253 , v192
    s_wait_dscnt 0x14
    s_wait_loadcnt 0xc
    s_set_vgpr_msb 0x4505
    v_fma_mix_f32_bf16 v196, v120 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v120 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v121 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v121 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[136:139], v221 offset:11264
    v_fma_mix_f32_bf16 v200, v122 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v122 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v123 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v123 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[140:143], v221 offset:11776
    v_fma_mix_f32_bf16 v204, v124 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v124 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v125 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v125 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v126 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v126 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v127 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v127 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v32 , v240, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v32 , v240, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v33 , v240, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v33 , v240, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[88:95] , v[72:79], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[168:171], v223 offset:9216
    v_fma_mix_f32_bf16 v200, v34 , v240, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v34 , v240, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[172:175], v223 offset:9728
    v_fma_mix_f32_bf16 v202, v35 , v240, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v35 , v240, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[88:95] , v[88:95], v[208:215]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[176:179], v223 offset:10240
    v_fma_mix_f32_bf16 v204, v36 , v240, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v36 , v240, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[180:183], v223 offset:10752
    v_fma_mix_f32_bf16 v206, v37 , v240, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v37 , v240, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[88:95] , v[80:87], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[184:187], v223 offset:11264
    v_fma_mix_f32_bf16 v208, v38 , v240, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v38 , v240, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[188:191], v223 offset:11776
    v_fma_mix_f32_bf16 v210, v39 , v240, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v39 , v240, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v251 , v[88:91] offset:128
    ds_store_b128 v251 , v[92:95] offset:160
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v40 , v244, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v40 , v244, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v41 , v244, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v41 , v244, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v42 , v244, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v42 , v244, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v43 , v244, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v43 , v244, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v44 , v244, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v44 , v244, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v45 , v244, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v45 , v244, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v46 , v244, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v46 , v244, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v47 , v244, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v47 , v244, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v48 , v248, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v48 , v248, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v49 , v248, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v49 , v248, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v50 , v248, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v50 , v248, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v51 , v248, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v51 , v248, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v52 , v248, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v52 , v248, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v53 , v248, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v53 , v248, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v54 , v248, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v54 , v248, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v55 , v248, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v55 , v248, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v56 , v252, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v56 , v252, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v57 , v252, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v57 , v252, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v58 , v252, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v58 , v252, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v59 , v252, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v59 , v252, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v60 , v252, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v60 , v252, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v61 , v252, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v61 , v252, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v62 , v252, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v62 , v252, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v63 , v252, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v63 , v252, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_mul_f32 v[192:193] , v[196:197], v[196:197]
    v_pk_mul_f32 v[194:195] , v[198:199], v[198:199]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v64 , v196, v197
    v_cvt_pk_bf16_f32 v65 , v198, v199
    v_cvt_pk_bf16_f32 v66 , v200, v201
    v_cvt_pk_bf16_f32 v67 , v202, v203
    v_cvt_pk_bf16_f32 v68 , v204, v205
    v_cvt_pk_bf16_f32 v69 , v206, v207
    v_cvt_pk_bf16_f32 v70 , v208, v209
    v_cvt_pk_bf16_f32 v71 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v64 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v177 , v64 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v178 , v65 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v179 , v65 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v180 , v66 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v181 , v66 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v182 , v67 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v183 , v67 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v184 , v68 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v185 , v68 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v186 , v69 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v187 , v69 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v188 , v70 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v189 , v70 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v190 , v71 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v191 , v71 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x5155
    s_wait_dscnt 0x14
    v_fma_mix_f32_bf16 v232 , v120 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v233 , v120 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v234 , v121 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v235 , v121 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[0:3] , v216 offset:256
    v_fma_mix_f32_bf16 v236 , v122 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v237 , v122 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v238 , v123 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v239 , v123 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[4:7] , v216 offset:288
    v_fma_mix_f32_bf16 v240 , v124 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v241 , v124 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v242 , v125 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v243 , v125 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v244 , v126 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v245 , v126 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v246 , v127 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v247 , v127 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v232 , v32 , v242, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v32 , v242, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v33 , v242, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v33 , v242, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[64:71] , v[96:103], v[200:207]
    ds_load_b128 v[8:11] , v217 offset:256
    v_fma_mix_f32_bf16 v236 , v34 , v242, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v34 , v242, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[12:15] , v217 offset:288
    v_fma_mix_f32_bf16 v238 , v35 , v242, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v35 , v242, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[64:71] , v[112:119], v[208:215]
    ds_load_b128 v[16:19] , v218 offset:256
    v_fma_mix_f32_bf16 v240 , v36 , v242, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v36 , v242, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[20:23] , v218 offset:288
    v_fma_mix_f32_bf16 v242 , v37 , v242, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v37 , v242, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[64:71] , v[104:111], v[200:207]
    ds_load_b128 v[24:27] , v219 offset:256
    v_fma_mix_f32_bf16 v244 , v38 , v242, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v38 , v242, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[28:31] , v219 offset:288
    v_fma_mix_f32_bf16 v246 , v39 , v242, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v39 , v242, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5155
    ds_store_b128 v248 , v[64:67] offset:192
    ds_store_b128 v248 , v[68:71] offset:224
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v232 , v40 , v246, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v40 , v246, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v41 , v246, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v41 , v246, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v42 , v246, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v42 , v246, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v43 , v246, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v43 , v246, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v44 , v246, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v44 , v246, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v45 , v246, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v45 , v246, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v46 , v246, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v46 , v246, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v47 , v246, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v47 , v246, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v232 , v48 , v250, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v48 , v250, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v49 , v250, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v49 , v250, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v50 , v250, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v50 , v250, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v51 , v250, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v51 , v250, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v52 , v250, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v52 , v250, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v53 , v250, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v53 , v250, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v54 , v250, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v54 , v250, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v55 , v250, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v55 , v250, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v232 , v56 , v254, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v56 , v254, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v57 , v254, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v57 , v254, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v58 , v254, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v58 , v254, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v59 , v254, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v59 , v254, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v60 , v254, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v60 , v254, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v61 , v254, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v61 , v254, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v62 , v254, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v62 , v254, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v63 , v254, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v63 , v254, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5155
    v_pk_fma_f32 v[192:193] , v[232:233] , v[232:233] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[234:235] , v[234:235] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[236:237] , v[236:237] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[238:239] , v[238:239] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[240:241] , v[240:241] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[242:243] , v[242:243] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[244:245] , v[244:245] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[246:247] , v[246:247] , v[194:195]
    v_cvt_pk_bf16_f32 v80 , v232 , v233
    v_cvt_pk_bf16_f32 v81 , v234 , v235
    v_cvt_pk_bf16_f32 v82 , v236 , v237
    v_cvt_pk_bf16_f32 v83 , v238 , v239
    v_cvt_pk_bf16_f32 v84 , v240 , v241
    v_cvt_pk_bf16_f32 v85 , v242 , v243
    v_cvt_pk_bf16_f32 v86 , v244 , v245
    v_cvt_pk_bf16_f32 v87 , v246 , v247
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v176 , v80 , v234, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v80 , v234, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v81 , v234, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v81 , v234, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v82 , v234, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v82 , v234, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v83 , v234, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v83 , v234, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v84 , v234, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v84 , v234, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v85 , v234, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v85 , v234, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v86 , v234, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v86 , v234, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v87 , v234, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v87 , v234, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_wait_dscnt 0x14
    v_fma_mix_f32_bf16 v196, v120 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v120 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v121 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v121 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[0:3], v220 offset:12288
    v_fma_mix_f32_bf16 v200, v122 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v122 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v123 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v123 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[4:7], v220 offset:12800
    v_fma_mix_f32_bf16 v204, v124 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v124 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v125 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v125 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v126 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v126 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v127 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v127 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v32 , v241, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v32 , v241, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v33 , v241, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v33 , v241, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[80:87] , v[144:151], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[8:11], v220 offset:13312
    v_fma_mix_f32_bf16 v200, v34 , v241, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v34 , v241, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[12:15], v220 offset:13824
    v_fma_mix_f32_bf16 v202, v35 , v241, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v35 , v241, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[80:87] , v[160:167], v[208:215]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[16:19], v220 offset:14336
    v_fma_mix_f32_bf16 v204, v36 , v241, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v36 , v241, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[20:23], v220 offset:14848
    v_fma_mix_f32_bf16 v206, v37 , v241, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v37 , v241, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[80:87] , v[152:159], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[48:51], v222 offset:12288
    v_fma_mix_f32_bf16 v208, v38 , v241, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v38 , v241, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[52:55], v222 offset:12800
    v_fma_mix_f32_bf16 v210, v39 , v241, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v39 , v241, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v250 , v[80:83] offset:192
    ds_store_b128 v250 , v[84:87] offset:224
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v40 , v245, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v40 , v245, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v41 , v245, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v41 , v245, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v42 , v245, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v42 , v245, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v43 , v245, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v43 , v245, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v44 , v245, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v44 , v245, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v45 , v245, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v45 , v245, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v46 , v245, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v46 , v245, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v47 , v245, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v47 , v245, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v48 , v249, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v48 , v249, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v49 , v249, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v49 , v249, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v50 , v249, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v50 , v249, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v51 , v249, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v51 , v249, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v52 , v249, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v52 , v249, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v53 , v249, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v53 , v249, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v54 , v249, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v54 , v249, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v55 , v249, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v55 , v249, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v56 , v253, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v56 , v253, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v57 , v253, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v57 , v253, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v58 , v253, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v58 , v253, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v59 , v253, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v59 , v253, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v60 , v253, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v60 , v253, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v61 , v253, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v61 , v253, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v62 , v253, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v62 , v253, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v63 , v253, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v63 , v253, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_fma_f32 v[192:193] , v[196:197], v[196:197], v[192:193]
    v_pk_fma_f32 v[194:195] , v[198:199], v[198:199], v[194:195]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v72 , v196, v197
    v_cvt_pk_bf16_f32 v73 , v198, v199
    v_cvt_pk_bf16_f32 v74 , v200, v201
    v_cvt_pk_bf16_f32 v75 , v202, v203
    v_cvt_pk_bf16_f32 v76 , v204, v205
    v_cvt_pk_bf16_f32 v77 , v206, v207
    v_cvt_pk_bf16_f32 v78 , v208, v209
    v_cvt_pk_bf16_f32 v79 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v72 , v233, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v72 , v233, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v73 , v233, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v73 , v233, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v74 , v233, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v74 , v233, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v75 , v233, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v75 , v233, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v76 , v233, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v76 , v233, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v77 , v233, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v77 , v233, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v78 , v233, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v78 , v233, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v79 , v233, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v79 , v233, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_cmp_eq_u32 s96, 0
    s_cbranch_scc0 5
    s_get_pc_i64 s[80:81]
    s_prefetch_inst s[80:81], 0x5df8, null, 31
    s_prefetch_inst s[80:81], 0x6df8, null, 31
    s_wait_dscnt 0x14
    v_fma_mix_f32_bf16 v196, v120, v227, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v120, v227, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v121, v227, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v121, v227, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[56:59], v222 offset:13312
    v_fma_mix_f32_bf16 v200, v122, v227, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v122, v227, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v123, v227, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v123, v227, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[60:63], v222 offset:13824
    v_fma_mix_f32_bf16 v204, v124, v227, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v124, v227, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v125, v227, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v125, v227, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v126, v227, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v126, v227, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v127, v227, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v127, v227, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v32 , v243, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v32 , v243, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v33 , v243, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v33 , v243, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[72:79] , v[120:127], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[64:67], v222 offset:14336
    v_fma_mix_f32_bf16 v200, v34 , v243, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v34 , v243, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[68:71], v222 offset:14848
    v_fma_mix_f32_bf16 v202, v35 , v243, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v35 , v243, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[72:79] , v[136:143], v[208:215]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[24:27], v221 offset:12288
    v_fma_mix_f32_bf16 v204, v36 , v243, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v36 , v243, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[28:31], v221 offset:12800
    v_fma_mix_f32_bf16 v206, v37 , v243, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v37 , v243, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[72:79] , v[128:135], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[32:35], v221 offset:13312
    v_fma_mix_f32_bf16 v208, v38 , v243, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v38 , v243, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[36:39], v221 offset:13824
    v_fma_mix_f32_bf16 v210, v39 , v243, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v39 , v243, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v249 , v[72:75] offset:192
    ds_store_b128 v249 , v[76:79] offset:224
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v40 , v247, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v40 , v247, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v41 , v247, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v41 , v247, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v42 , v247, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v42 , v247, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v43 , v247, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v43 , v247, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v44 , v247, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v44 , v247, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v45 , v247, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v45 , v247, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v46 , v247, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v46 , v247, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v47 , v247, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v47 , v247, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v48 , v251, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v48 , v251, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v49 , v251, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v49 , v251, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v50 , v251, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v50 , v251, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v51 , v251, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v51 , v251, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v52 , v251, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v52 , v251, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v53 , v251, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v53 , v251, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v54 , v251, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v54 , v251, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v55 , v251, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v55 , v251, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v56 , v255, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v56 , v255, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v57 , v255, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v57 , v255, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v58 , v255, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v58 , v255, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v59 , v255, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v59 , v255, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v60 , v255, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v60 , v255, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v61 , v255, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v61 , v255, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v62 , v255, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v62 , v255, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v63 , v255, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v63 , v255, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_fma_f32 v[192:193] , v[196:197], v[196:197], v[192:193]
    v_pk_fma_f32 v[194:195] , v[198:199], v[198:199], v[194:195]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v88 , v196, v197
    v_cvt_pk_bf16_f32 v89 , v198, v199
    v_cvt_pk_bf16_f32 v90 , v200, v201
    v_cvt_pk_bf16_f32 v91 , v202, v203
    v_cvt_pk_bf16_f32 v92 , v204, v205
    v_cvt_pk_bf16_f32 v93 , v206, v207
    v_cvt_pk_bf16_f32 v94 , v208, v209
    v_cvt_pk_bf16_f32 v95 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v88 , v235, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v88 , v235, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v89 , v235, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v89 , v235, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v90 , v235, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v90 , v235, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v91 , v235, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v91 , v235, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v92 , v235, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v92 , v235, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v93 , v235, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v93 , v235, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v94 , v235, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v94 , v235, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v95 , v235, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v95 , v235, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_set_vgpr_msb 0x545
    v_cvt_pk_bf16_f32 v120 , v176 , v177
    v_cvt_pk_bf16_f32 v121 , v178 , v179
    v_cvt_pk_bf16_f32 v122 , v180 , v181
    v_cvt_pk_bf16_f32 v123 , v182 , v183
    v_cvt_pk_bf16_f32 v124 , v184 , v185
    v_cvt_pk_bf16_f32 v125 , v186 , v187
    v_cvt_pk_bf16_f32 v126 , v188 , v189
    v_cvt_pk_bf16_f32 v127 , v190 , v191
    v_add_f32_e32 v192 , v192 , v193
    v_add_f32_e32 v194 , v194 , v195
    v_add_f32_e32 v192 , v192 , v194
    v_add_f32_e32 v253 , v253 , v192
    s_wait_dscnt 0x14
    s_wait_loadcnt 0xa
    s_set_vgpr_msb 0x4505
    v_fma_mix_f32_bf16 v196, v128 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v128 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v129 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v129 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[40:43], v221 offset:14336
    v_fma_mix_f32_bf16 v200, v130 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v130 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v131 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v131 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[44:47], v221 offset:14848
    v_fma_mix_f32_bf16 v204, v132 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v132 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v133 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v133 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v134 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v134 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v135 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v135 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v0 , v240, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v0 , v240, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v1 , v240, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v1 , v240, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[88:95] , v[168:175], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[72:75], v223 offset:12288
    v_fma_mix_f32_bf16 v200, v2 , v240, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v2 , v240, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[76:79], v223 offset:12800
    v_fma_mix_f32_bf16 v202, v3 , v240, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v3 , v240, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[88:95] , v[184:191], v[208:215]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[80:83], v223 offset:13312
    v_fma_mix_f32_bf16 v204, v4 , v240, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v4 , v240, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[84:87], v223 offset:13824
    v_fma_mix_f32_bf16 v206, v5 , v240, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v5 , v240, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[88:95] , v[176:183], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[88:91], v223 offset:14336
    v_fma_mix_f32_bf16 v208, v6 , v240, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v6 , v240, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[92:95], v223 offset:14848
    v_fma_mix_f32_bf16 v210, v7 , v240, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v7 , v240, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v251 , v[88:91] offset:192
    ds_store_b128 v251 , v[92:95] offset:224
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v8 , v244, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v8 , v244, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v9 , v244, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v9 , v244, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v10 , v244, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v10 , v244, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v11 , v244, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v11 , v244, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v12 , v244, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v12 , v244, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v13 , v244, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v13 , v244, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v14 , v244, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v14 , v244, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v15 , v244, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v15 , v244, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v16 , v248, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v16 , v248, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v17 , v248, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v17 , v248, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v18 , v248, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v18 , v248, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v19 , v248, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v19 , v248, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v20 , v248, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v20 , v248, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v21 , v248, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v21 , v248, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v22 , v248, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v22 , v248, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v23 , v248, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v23 , v248, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v24 , v252, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v24 , v252, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v25 , v252, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v25 , v252, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v26 , v252, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v26 , v252, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v27 , v252, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v27 , v252, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v28 , v252, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v28 , v252, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v29 , v252, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v29 , v252, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v30 , v252, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v30 , v252, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v31 , v252, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v31 , v252, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_mul_f32 v[192:193] , v[196:197], v[196:197]
    v_pk_mul_f32 v[194:195] , v[198:199], v[198:199]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v64 , v196, v197
    v_cvt_pk_bf16_f32 v65 , v198, v199
    v_cvt_pk_bf16_f32 v66 , v200, v201
    v_cvt_pk_bf16_f32 v67 , v202, v203
    v_cvt_pk_bf16_f32 v68 , v204, v205
    v_cvt_pk_bf16_f32 v69 , v206, v207
    v_cvt_pk_bf16_f32 v70 , v208, v209
    v_cvt_pk_bf16_f32 v71 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v64 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v177 , v64 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v178 , v65 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v179 , v65 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v180 , v66 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v181 , v66 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v182 , v67 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v183 , v67 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v184 , v68 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v185 , v68 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v186 , v69 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v187 , v69 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v188 , v70 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v189 , v70 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v190 , v71 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v191 , v71 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x5155
    v_fma_mix_f32_bf16 v196 , v112 , v112 , 0 op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v197 , v112 , v112 , 0 op_sel:[1,1,0] op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v198 , v113 , v113 , 0 op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v199 , v113 , v113 , 0 op_sel:[1,1,0] op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v196 , v114 , v114 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v114 , v114 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v198 , v115 , v115 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v115 , v115 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v196 , v116 , v116 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v116 , v116 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    s_wait_tensorcnt 0x0
    s_set_vgpr_msb 0x559a
    ds_store_b32 v253 , v253
    ds_load_b32 v255 , v254
    s_set_vgpr_msb 0x9a55
    s_wait_dscnt 0x0
    s_barrier_signal -1
    v_fma_mix_f32_bf16 v198 , v117 , v117 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v117 , v117 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v196 , v118 , v118 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v118 , v118 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v198 , v119 , v119 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v119 , v119 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_add_f32_e32 v196 , v196 , v197
    v_add_f32_e32 v198 , v198 , v199
    v_add_f32_e32 v196 , v196 , v198
    v_add_f32_e32 v254 , v254 , v196
    v_fma_mix_f32_bf16 v196 , v120 , v120 , 0 op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v197 , v120 , v120 , 0 op_sel:[1,1,0] op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v198 , v121 , v121 , 0 op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v199 , v121 , v121 , 0 op_sel:[1,1,0] op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v196 , v122 , v122 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v122 , v122 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v198 , v123 , v123 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v123 , v123 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v196 , v124 , v124 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v124 , v124 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v198 , v125 , v125 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v125 , v125 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v196 , v126 , v126 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v126 , v126 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v198 , v127 , v127 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v127 , v127 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_add_f32_e32 v196 , v196 , v197
    v_add_f32_e32 v198 , v198 , v199
    v_add_f32_e32 v196 , v196 , v198
    v_add_f32_e32 v254 , v254 , v196
    s_barrier_wait 0xffff
    tensor_store_from_lds s[64:67], s[56:63], s[84:87], s[88:91] th:TH_STORE_NT_WB
    s_add_co_u32 s65, s65, 0x80
    s_add_co_u32 s66, s66, 0x80
    s_add_co_ci_u32 s67, s67, 0
    s_wait_dscnt 0x14
    v_fma_mix_f32_bf16 v232 , v128 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v233 , v128 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v234 , v129 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v235 , v129 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[32:35] , v216 offset:320
    v_fma_mix_f32_bf16 v236 , v130 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v237 , v130 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v238 , v131 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v239 , v131 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[36:39] , v216 offset:352
    v_fma_mix_f32_bf16 v240 , v132 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v241 , v132 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v242 , v133 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v243 , v133 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v244 , v134 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v245 , v134 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v246 , v135 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v247 , v135 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v232 , v0 , v242, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v0 , v242, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v1 , v242, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v1 , v242, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[64:71] , v[0:7], v[200:207]
    ds_load_b128 v[40:43] , v217 offset:320
    v_fma_mix_f32_bf16 v236 , v2 , v242, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v2 , v242, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[44:47] , v217 offset:352
    v_fma_mix_f32_bf16 v238 , v3 , v242, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v3 , v242, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[64:71] , v[16:23], v[208:215]
    ds_load_b128 v[48:51] , v218 offset:320
    v_fma_mix_f32_bf16 v240 , v4 , v242, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v4 , v242, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[52:55] , v218 offset:352
    v_fma_mix_f32_bf16 v242 , v5 , v242, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v5 , v242, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[64:71] , v[8:15], v[200:207]
    ds_load_b128 v[56:59] , v219 offset:320
    v_fma_mix_f32_bf16 v244 , v6 , v242, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v6 , v242, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[60:63] , v219 offset:352
    v_fma_mix_f32_bf16 v246 , v7 , v242, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v7 , v242, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5155
    ds_store_b128 v248 , v[64:67] offset:256
    ds_store_b128 v248 , v[68:71] offset:288
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v232 , v8 , v246, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v8 , v246, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v9 , v246, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v9 , v246, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v10 , v246, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v10 , v246, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v11 , v246, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v11 , v246, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v12 , v246, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v12 , v246, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v13 , v246, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v13 , v246, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v14 , v246, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v14 , v246, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v15 , v246, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v15 , v246, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v232 , v16 , v250, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v16 , v250, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v17 , v250, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v17 , v250, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v18 , v250, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v18 , v250, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v19 , v250, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v19 , v250, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v20 , v250, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v20 , v250, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v21 , v250, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v21 , v250, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v22 , v250, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v22 , v250, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v23 , v250, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v23 , v250, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v232 , v24 , v254, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v24 , v254, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v25 , v254, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v25 , v254, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v26 , v254, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v26 , v254, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v27 , v254, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v27 , v254, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v28 , v254, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v28 , v254, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v29 , v254, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v29 , v254, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v30 , v254, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v30 , v254, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v31 , v254, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v31 , v254, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5155
    v_pk_fma_f32 v[192:193] , v[232:233] , v[232:233] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[234:235] , v[234:235] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[236:237] , v[236:237] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[238:239] , v[238:239] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[240:241] , v[240:241] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[242:243] , v[242:243] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[244:245] , v[244:245] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[246:247] , v[246:247] , v[194:195]
    v_cvt_pk_bf16_f32 v80 , v232 , v233
    v_cvt_pk_bf16_f32 v81 , v234 , v235
    v_cvt_pk_bf16_f32 v82 , v236 , v237
    v_cvt_pk_bf16_f32 v83 , v238 , v239
    v_cvt_pk_bf16_f32 v84 , v240 , v241
    v_cvt_pk_bf16_f32 v85 , v242 , v243
    v_cvt_pk_bf16_f32 v86 , v244 , v245
    v_cvt_pk_bf16_f32 v87 , v246 , v247
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v176 , v80 , v234, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v80 , v234, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v81 , v234, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v81 , v234, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v82 , v234, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v82 , v234, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v83 , v234, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v83 , v234, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v84 , v234, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v84 , v234, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v85 , v234, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v85 , v234, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v86 , v234, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v86 , v234, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v87 , v234, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v87 , v234, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_wait_dscnt 0x14
    v_fma_mix_f32_bf16 v196, v128 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v128 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v129 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v129 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[96:99], v220 offset:15360
    v_fma_mix_f32_bf16 v200, v130 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v130 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v131 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v131 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[100:103], v220 offset:15872
    v_fma_mix_f32_bf16 v204, v132 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v132 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v133 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v133 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v134 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v134 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v135 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v135 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v0 , v241, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v0 , v241, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v1 , v241, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v1 , v241, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[80:87] , v[48:55], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[104:107], v220 offset:16384
    v_fma_mix_f32_bf16 v200, v2 , v241, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v2 , v241, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[108:111], v220 offset:16896
    v_fma_mix_f32_bf16 v202, v3 , v241, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v3 , v241, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[80:87] , v[64:71], v[208:215]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[112:115], v220 offset:17408
    v_fma_mix_f32_bf16 v204, v4 , v241, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v4 , v241, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[116:119], v220 offset:17920
    v_fma_mix_f32_bf16 v206, v5 , v241, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v5 , v241, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[80:87] , v[56:63], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[144:147], v222 offset:15360
    v_fma_mix_f32_bf16 v208, v6 , v241, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v6 , v241, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[148:151], v222 offset:15872
    v_fma_mix_f32_bf16 v210, v7 , v241, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v7 , v241, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v250 , v[80:83] offset:256
    ds_store_b128 v250 , v[84:87] offset:288
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v8 , v245, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v8 , v245, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v9 , v245, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v9 , v245, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v10 , v245, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v10 , v245, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v11 , v245, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v11 , v245, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v12 , v245, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v12 , v245, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v13 , v245, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v13 , v245, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v14 , v245, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v14 , v245, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v15 , v245, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v15 , v245, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v16 , v249, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v16 , v249, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v17 , v249, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v17 , v249, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v18 , v249, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v18 , v249, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v19 , v249, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v19 , v249, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v20 , v249, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v20 , v249, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v21 , v249, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v21 , v249, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v22 , v249, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v22 , v249, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v23 , v249, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v23 , v249, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v24 , v253, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v24 , v253, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v25 , v253, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v25 , v253, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v26 , v253, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v26 , v253, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v27 , v253, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v27 , v253, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v28 , v253, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v28 , v253, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v29 , v253, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v29 , v253, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v30 , v253, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v30 , v253, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v31 , v253, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v31 , v253, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_fma_f32 v[192:193] , v[196:197], v[196:197], v[192:193]
    v_pk_fma_f32 v[194:195] , v[198:199], v[198:199], v[194:195]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v72 , v196, v197
    v_cvt_pk_bf16_f32 v73 , v198, v199
    v_cvt_pk_bf16_f32 v74 , v200, v201
    v_cvt_pk_bf16_f32 v75 , v202, v203
    v_cvt_pk_bf16_f32 v76 , v204, v205
    v_cvt_pk_bf16_f32 v77 , v206, v207
    v_cvt_pk_bf16_f32 v78 , v208, v209
    v_cvt_pk_bf16_f32 v79 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v72 , v233, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v72 , v233, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v73 , v233, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v73 , v233, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v74 , v233, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v74 , v233, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v75 , v233, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v75 , v233, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v76 , v233, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v76 , v233, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v77 , v233, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v77 , v233, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v78 , v233, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v78 , v233, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v79 , v233, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v79 , v233, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_wait_dscnt 0x14
    v_fma_mix_f32_bf16 v196, v128 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v128 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v129 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v129 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[152:155], v222 offset:16384
    v_fma_mix_f32_bf16 v200, v130 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v130 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v131 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v131 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[156:159], v222 offset:16896
    v_fma_mix_f32_bf16 v204, v132 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v132 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v133 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v133 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v134 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v134 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v135 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v135 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v0 , v243, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v0 , v243, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v1 , v243, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v1 , v243, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[72:79] , v[24:31], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[160:163], v222 offset:17408
    v_fma_mix_f32_bf16 v200, v2 , v243, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v2 , v243, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[164:167], v222 offset:17920
    v_fma_mix_f32_bf16 v202, v3 , v243, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v3 , v243, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[72:79] , v[40:47], v[208:215]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[120:123], v221 offset:15360
    v_fma_mix_f32_bf16 v204, v4 , v243, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v4 , v243, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[124:127], v221 offset:15872
    v_fma_mix_f32_bf16 v206, v5 , v243, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v5 , v243, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[72:79] , v[32:39], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[128:131], v221 offset:16384
    v_fma_mix_f32_bf16 v208, v6 , v243, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v6 , v243, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[132:135], v221 offset:16896
    v_fma_mix_f32_bf16 v210, v7 , v243, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v7 , v243, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v249 , v[72:75] offset:256
    ds_store_b128 v249 , v[76:79] offset:288
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v8 , v247, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v8 , v247, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v9 , v247, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v9 , v247, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v10 , v247, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v10 , v247, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v11 , v247, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v11 , v247, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v12 , v247, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v12 , v247, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v13 , v247, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v13 , v247, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v14 , v247, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v14 , v247, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v15 , v247, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v15 , v247, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v16 , v251, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v16 , v251, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v17 , v251, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v17 , v251, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v18 , v251, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v18 , v251, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v19 , v251, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v19 , v251, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v20 , v251, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v20 , v251, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v21 , v251, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v21 , v251, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v22 , v251, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v22 , v251, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v23 , v251, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v23 , v251, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v24 , v255, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v24 , v255, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v25 , v255, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v25 , v255, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v26 , v255, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v26 , v255, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v27 , v255, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v27 , v255, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v28 , v255, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v28 , v255, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v29 , v255, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v29 , v255, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v30 , v255, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v30 , v255, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v31 , v255, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v31 , v255, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_fma_f32 v[192:193] , v[196:197], v[196:197], v[192:193]
    v_pk_fma_f32 v[194:195] , v[198:199], v[198:199], v[194:195]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v88 , v196, v197
    v_cvt_pk_bf16_f32 v89 , v198, v199
    v_cvt_pk_bf16_f32 v90 , v200, v201
    v_cvt_pk_bf16_f32 v91 , v202, v203
    v_cvt_pk_bf16_f32 v92 , v204, v205
    v_cvt_pk_bf16_f32 v93 , v206, v207
    v_cvt_pk_bf16_f32 v94 , v208, v209
    v_cvt_pk_bf16_f32 v95 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v88 , v235, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v88 , v235, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v89 , v235, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v89 , v235, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v90 , v235, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v90 , v235, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v91 , v235, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v91 , v235, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v92 , v235, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v92 , v235, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v93 , v235, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v93 , v235, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v94 , v235, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v94 , v235, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v95 , v235, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v95 , v235, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_set_vgpr_msb 0x545
    v_cvt_pk_bf16_f32 v128 , v176 , v177
    v_cvt_pk_bf16_f32 v129 , v178 , v179
    v_cvt_pk_bf16_f32 v130 , v180 , v181
    v_cvt_pk_bf16_f32 v131 , v182 , v183
    v_cvt_pk_bf16_f32 v132 , v184 , v185
    v_cvt_pk_bf16_f32 v133 , v186 , v187
    v_cvt_pk_bf16_f32 v134 , v188 , v189
    v_cvt_pk_bf16_f32 v135 , v190 , v191
    v_add_f32_e32 v192 , v192 , v193
    v_add_f32_e32 v194 , v194 , v195
    v_add_f32_e32 v192 , v192 , v194
    v_add_f32_e32 v253 , v253 , v192
    s_wait_dscnt 0x14
    s_wait_loadcnt 0x8
    s_set_vgpr_msb 0x4505
    v_fma_mix_f32_bf16 v196, v136 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v136 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v137 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v137 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[136:139], v221 offset:17408
    v_fma_mix_f32_bf16 v200, v138 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v138 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v139 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v139 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[140:143], v221 offset:17920
    v_fma_mix_f32_bf16 v204, v140 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v140 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v141 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v141 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v142 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v142 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v143 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v143 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v32 , v240, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v32 , v240, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v33 , v240, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v33 , v240, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[88:95] , v[72:79], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[168:171], v223 offset:15360
    v_fma_mix_f32_bf16 v200, v34 , v240, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v34 , v240, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[172:175], v223 offset:15872
    v_fma_mix_f32_bf16 v202, v35 , v240, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v35 , v240, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[88:95] , v[88:95], v[208:215]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[176:179], v223 offset:16384
    v_fma_mix_f32_bf16 v204, v36 , v240, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v36 , v240, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[180:183], v223 offset:16896
    v_fma_mix_f32_bf16 v206, v37 , v240, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v37 , v240, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[88:95] , v[80:87], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[184:187], v223 offset:17408
    v_fma_mix_f32_bf16 v208, v38 , v240, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v38 , v240, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[188:191], v223 offset:17920
    v_fma_mix_f32_bf16 v210, v39 , v240, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v39 , v240, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v251 , v[88:91] offset:256
    ds_store_b128 v251 , v[92:95] offset:288
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v40 , v244, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v40 , v244, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v41 , v244, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v41 , v244, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v42 , v244, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v42 , v244, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v43 , v244, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v43 , v244, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v44 , v244, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v44 , v244, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v45 , v244, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v45 , v244, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v46 , v244, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v46 , v244, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v47 , v244, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v47 , v244, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v48 , v248, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v48 , v248, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v49 , v248, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v49 , v248, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v50 , v248, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v50 , v248, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v51 , v248, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v51 , v248, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v52 , v248, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v52 , v248, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v53 , v248, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v53 , v248, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v54 , v248, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v54 , v248, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v55 , v248, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v55 , v248, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v56 , v252, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v56 , v252, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v57 , v252, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v57 , v252, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v58 , v252, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v58 , v252, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v59 , v252, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v59 , v252, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v60 , v252, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v60 , v252, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v61 , v252, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v61 , v252, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v62 , v252, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v62 , v252, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v63 , v252, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v63 , v252, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_mul_f32 v[192:193] , v[196:197], v[196:197]
    v_pk_mul_f32 v[194:195] , v[198:199], v[198:199]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v64 , v196, v197
    v_cvt_pk_bf16_f32 v65 , v198, v199
    v_cvt_pk_bf16_f32 v66 , v200, v201
    v_cvt_pk_bf16_f32 v67 , v202, v203
    v_cvt_pk_bf16_f32 v68 , v204, v205
    v_cvt_pk_bf16_f32 v69 , v206, v207
    v_cvt_pk_bf16_f32 v70 , v208, v209
    v_cvt_pk_bf16_f32 v71 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v64 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v177 , v64 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v178 , v65 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v179 , v65 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v180 , v66 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v181 , v66 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v182 , v67 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v183 , v67 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v184 , v68 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v185 , v68 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v186 , v69 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v187 , v69 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v188 , v70 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v189 , v70 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v190 , v71 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v191 , v71 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x5155
    s_wait_dscnt 0x14
    v_fma_mix_f32_bf16 v232 , v136 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v233 , v136 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v234 , v137 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v235 , v137 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[0:3] , v216 offset:384
    v_fma_mix_f32_bf16 v236 , v138 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v237 , v138 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v238 , v139 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v239 , v139 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[4:7] , v216 offset:416
    v_fma_mix_f32_bf16 v240 , v140 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v241 , v140 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v242 , v141 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v243 , v141 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v244 , v142 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v245 , v142 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v246 , v143 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v247 , v143 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v232 , v32 , v242, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v32 , v242, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v33 , v242, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v33 , v242, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[64:71] , v[96:103], v[200:207]
    ds_load_b128 v[8:11] , v217 offset:384
    v_fma_mix_f32_bf16 v236 , v34 , v242, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v34 , v242, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[12:15] , v217 offset:416
    v_fma_mix_f32_bf16 v238 , v35 , v242, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v35 , v242, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[64:71] , v[112:119], v[208:215]
    ds_load_b128 v[16:19] , v218 offset:384
    v_fma_mix_f32_bf16 v240 , v36 , v242, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v36 , v242, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[20:23] , v218 offset:416
    v_fma_mix_f32_bf16 v242 , v37 , v242, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v37 , v242, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[64:71] , v[104:111], v[200:207]
    ds_load_b128 v[24:27] , v219 offset:384
    v_fma_mix_f32_bf16 v244 , v38 , v242, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v38 , v242, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[28:31] , v219 offset:416
    v_fma_mix_f32_bf16 v246 , v39 , v242, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v39 , v242, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5155
    ds_store_b128 v248 , v[64:67] offset:320
    ds_store_b128 v248 , v[68:71] offset:352
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v232 , v40 , v246, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v40 , v246, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v41 , v246, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v41 , v246, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v42 , v246, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v42 , v246, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v43 , v246, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v43 , v246, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v44 , v246, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v44 , v246, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v45 , v246, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v45 , v246, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v46 , v246, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v46 , v246, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v47 , v246, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v47 , v246, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v232 , v48 , v250, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v48 , v250, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v49 , v250, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v49 , v250, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v50 , v250, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v50 , v250, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v51 , v250, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v51 , v250, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v52 , v250, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v52 , v250, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v53 , v250, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v53 , v250, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v54 , v250, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v54 , v250, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v55 , v250, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v55 , v250, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v232 , v56 , v254, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v56 , v254, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v57 , v254, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v57 , v254, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v58 , v254, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v58 , v254, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v59 , v254, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v59 , v254, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v60 , v254, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v60 , v254, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v61 , v254, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v61 , v254, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v62 , v254, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v62 , v254, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v63 , v254, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v63 , v254, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5155
    v_pk_fma_f32 v[192:193] , v[232:233] , v[232:233] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[234:235] , v[234:235] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[236:237] , v[236:237] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[238:239] , v[238:239] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[240:241] , v[240:241] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[242:243] , v[242:243] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[244:245] , v[244:245] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[246:247] , v[246:247] , v[194:195]
    v_cvt_pk_bf16_f32 v80 , v232 , v233
    v_cvt_pk_bf16_f32 v81 , v234 , v235
    v_cvt_pk_bf16_f32 v82 , v236 , v237
    v_cvt_pk_bf16_f32 v83 , v238 , v239
    v_cvt_pk_bf16_f32 v84 , v240 , v241
    v_cvt_pk_bf16_f32 v85 , v242 , v243
    v_cvt_pk_bf16_f32 v86 , v244 , v245
    v_cvt_pk_bf16_f32 v87 , v246 , v247
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v176 , v80 , v234, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v80 , v234, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v81 , v234, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v81 , v234, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v82 , v234, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v82 , v234, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v83 , v234, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v83 , v234, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v84 , v234, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v84 , v234, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v85 , v234, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v85 , v234, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v86 , v234, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v86 , v234, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v87 , v234, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v87 , v234, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_cmp_eq_u32 s96, 0
    s_cbranch_scc0 5
    s_get_pc_i64 s[80:81]
    s_prefetch_inst s[80:81], 0x5f28, null, 31
    s_prefetch_inst s[80:81], 0x6f28, null, 31
    s_wait_dscnt 0x14
    v_fma_mix_f32_bf16 v196, v136, v225, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v136, v225, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v137, v225, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v137, v225, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[0:3], v220 offset:18432
    v_fma_mix_f32_bf16 v200, v138, v225, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v138, v225, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v139, v225, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v139, v225, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[4:7], v220 offset:18944
    v_fma_mix_f32_bf16 v204, v140, v225, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v140, v225, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v141, v225, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v141, v225, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v142, v225, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v142, v225, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v143, v225, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v143, v225, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v32 , v241, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v32 , v241, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v33 , v241, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v33 , v241, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[80:87] , v[144:151], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[8:11], v220 offset:19456
    v_fma_mix_f32_bf16 v200, v34 , v241, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v34 , v241, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[12:15], v220 offset:19968
    v_fma_mix_f32_bf16 v202, v35 , v241, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v35 , v241, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[80:87] , v[160:167], v[208:215]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[16:19], v220 offset:20480
    v_fma_mix_f32_bf16 v204, v36 , v241, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v36 , v241, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[20:23], v220 offset:20992
    v_fma_mix_f32_bf16 v206, v37 , v241, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v37 , v241, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[80:87] , v[152:159], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[48:51], v222 offset:18432
    v_fma_mix_f32_bf16 v208, v38 , v241, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v38 , v241, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[52:55], v222 offset:18944
    v_fma_mix_f32_bf16 v210, v39 , v241, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v39 , v241, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v250 , v[80:83] offset:320
    ds_store_b128 v250 , v[84:87] offset:352
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v40 , v245, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v40 , v245, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v41 , v245, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v41 , v245, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v42 , v245, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v42 , v245, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v43 , v245, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v43 , v245, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v44 , v245, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v44 , v245, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v45 , v245, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v45 , v245, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v46 , v245, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v46 , v245, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v47 , v245, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v47 , v245, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v48 , v249, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v48 , v249, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v49 , v249, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v49 , v249, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v50 , v249, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v50 , v249, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v51 , v249, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v51 , v249, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v52 , v249, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v52 , v249, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v53 , v249, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v53 , v249, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v54 , v249, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v54 , v249, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v55 , v249, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v55 , v249, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v56 , v253, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v56 , v253, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v57 , v253, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v57 , v253, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v58 , v253, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v58 , v253, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v59 , v253, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v59 , v253, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v60 , v253, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v60 , v253, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v61 , v253, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v61 , v253, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v62 , v253, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v62 , v253, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v63 , v253, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v63 , v253, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_fma_f32 v[192:193] , v[196:197], v[196:197], v[192:193]
    v_pk_fma_f32 v[194:195] , v[198:199], v[198:199], v[194:195]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v72 , v196, v197
    v_cvt_pk_bf16_f32 v73 , v198, v199
    v_cvt_pk_bf16_f32 v74 , v200, v201
    v_cvt_pk_bf16_f32 v75 , v202, v203
    v_cvt_pk_bf16_f32 v76 , v204, v205
    v_cvt_pk_bf16_f32 v77 , v206, v207
    v_cvt_pk_bf16_f32 v78 , v208, v209
    v_cvt_pk_bf16_f32 v79 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v72 , v233, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v72 , v233, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v73 , v233, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v73 , v233, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v74 , v233, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v74 , v233, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v75 , v233, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v75 , v233, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v76 , v233, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v76 , v233, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v77 , v233, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v77 , v233, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v78 , v233, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v78 , v233, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v79 , v233, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v79 , v233, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_wait_dscnt 0x14
    v_fma_mix_f32_bf16 v196, v136 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v136 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v137 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v137 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[56:59], v222 offset:19456
    v_fma_mix_f32_bf16 v200, v138 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v138 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v139 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v139 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[60:63], v222 offset:19968
    v_fma_mix_f32_bf16 v204, v140 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v140 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v141 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v141 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v142 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v142 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v143 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v143 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v32 , v243, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v32 , v243, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v33 , v243, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v33 , v243, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[72:79] , v[120:127], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[64:67], v222 offset:20480
    v_fma_mix_f32_bf16 v200, v34 , v243, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v34 , v243, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[68:71], v222 offset:20992
    v_fma_mix_f32_bf16 v202, v35 , v243, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v35 , v243, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[72:79] , v[136:143], v[208:215]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[24:27], v221 offset:18432
    v_fma_mix_f32_bf16 v204, v36 , v243, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v36 , v243, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[28:31], v221 offset:18944
    v_fma_mix_f32_bf16 v206, v37 , v243, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v37 , v243, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[72:79] , v[128:135], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[32:35], v221 offset:19456
    v_fma_mix_f32_bf16 v208, v38 , v243, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v38 , v243, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[36:39], v221 offset:19968
    v_fma_mix_f32_bf16 v210, v39 , v243, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v39 , v243, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v249 , v[72:75] offset:320
    ds_store_b128 v249 , v[76:79] offset:352
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v40 , v247, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v40 , v247, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v41 , v247, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v41 , v247, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v42 , v247, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v42 , v247, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v43 , v247, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v43 , v247, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v44 , v247, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v44 , v247, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v45 , v247, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v45 , v247, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v46 , v247, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v46 , v247, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v47 , v247, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v47 , v247, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v48 , v251, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v48 , v251, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v49 , v251, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v49 , v251, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v50 , v251, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v50 , v251, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v51 , v251, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v51 , v251, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v52 , v251, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v52 , v251, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v53 , v251, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v53 , v251, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v54 , v251, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v54 , v251, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v55 , v251, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v55 , v251, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v56 , v255, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v56 , v255, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v57 , v255, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v57 , v255, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v58 , v255, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v58 , v255, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v59 , v255, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v59 , v255, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v60 , v255, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v60 , v255, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v61 , v255, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v61 , v255, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v62 , v255, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v62 , v255, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v63 , v255, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v63 , v255, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_fma_f32 v[192:193] , v[196:197], v[196:197], v[192:193]
    v_pk_fma_f32 v[194:195] , v[198:199], v[198:199], v[194:195]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v88 , v196, v197
    v_cvt_pk_bf16_f32 v89 , v198, v199
    v_cvt_pk_bf16_f32 v90 , v200, v201
    v_cvt_pk_bf16_f32 v91 , v202, v203
    v_cvt_pk_bf16_f32 v92 , v204, v205
    v_cvt_pk_bf16_f32 v93 , v206, v207
    v_cvt_pk_bf16_f32 v94 , v208, v209
    v_cvt_pk_bf16_f32 v95 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v88 , v235, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v88 , v235, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v89 , v235, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v89 , v235, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v90 , v235, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v90 , v235, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v91 , v235, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v91 , v235, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v92 , v235, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v92 , v235, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v93 , v235, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v93 , v235, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v94 , v235, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v94 , v235, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v95 , v235, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v95 , v235, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_set_vgpr_msb 0x545
    v_cvt_pk_bf16_f32 v136 , v176 , v177
    v_cvt_pk_bf16_f32 v137 , v178 , v179
    v_cvt_pk_bf16_f32 v138 , v180 , v181
    v_cvt_pk_bf16_f32 v139 , v182 , v183
    v_cvt_pk_bf16_f32 v140 , v184 , v185
    v_cvt_pk_bf16_f32 v141 , v186 , v187
    v_cvt_pk_bf16_f32 v142 , v188 , v189
    v_cvt_pk_bf16_f32 v143 , v190 , v191
    v_add_f32_e32 v192 , v192 , v193
    v_add_f32_e32 v194 , v194 , v195
    v_add_f32_e32 v192 , v192 , v194
    v_add_f32_e32 v253 , v253 , v192
    s_wait_dscnt 0x14
    s_wait_loadcnt 0x6
    s_set_vgpr_msb 0x4505
    v_fma_mix_f32_bf16 v196, v144 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v144 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v145 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v145 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[40:43], v221 offset:20480
    v_fma_mix_f32_bf16 v200, v146 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v146 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v147 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v147 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[44:47], v221 offset:20992
    v_fma_mix_f32_bf16 v204, v148 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v148 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v149 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v149 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v150 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v150 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v151 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v151 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v0 , v240, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v0 , v240, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v1 , v240, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v1 , v240, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[88:95] , v[168:175], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[72:75], v223 offset:18432
    v_fma_mix_f32_bf16 v200, v2 , v240, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v2 , v240, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[76:79], v223 offset:18944
    v_fma_mix_f32_bf16 v202, v3 , v240, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v3 , v240, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[88:95] , v[184:191], v[208:215]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[80:83], v223 offset:19456
    v_fma_mix_f32_bf16 v204, v4 , v240, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v4 , v240, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[84:87], v223 offset:19968
    v_fma_mix_f32_bf16 v206, v5 , v240, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v5 , v240, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[88:95] , v[176:183], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[88:91], v223 offset:20480
    v_fma_mix_f32_bf16 v208, v6 , v240, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v6 , v240, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[92:95], v223 offset:20992
    v_fma_mix_f32_bf16 v210, v7 , v240, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v7 , v240, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v251 , v[88:91] offset:320
    ds_store_b128 v251 , v[92:95] offset:352
    s_set_vgpr_msb 0x58a
    ds_store_b32 v253 , v253
    ds_load_b32 v255 , v254
    s_set_vgpr_msb 0x8a05
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v8 , v244, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v8 , v244, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v9 , v244, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v9 , v244, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v10 , v244, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v10 , v244, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v11 , v244, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v11 , v244, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v12 , v244, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v12 , v244, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v13 , v244, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v13 , v244, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v14 , v244, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v14 , v244, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v15 , v244, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v15 , v244, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v16 , v248, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v16 , v248, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v17 , v248, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v17 , v248, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v18 , v248, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v18 , v248, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v19 , v248, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v19 , v248, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v20 , v248, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v20 , v248, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v21 , v248, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v21 , v248, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v22 , v248, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v22 , v248, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v23 , v248, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v23 , v248, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v24 , v252, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v24 , v252, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v25 , v252, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v25 , v252, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v26 , v252, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v26 , v252, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v27 , v252, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v27 , v252, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v28 , v252, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v28 , v252, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v29 , v252, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v29 , v252, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v30 , v252, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v30 , v252, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v31 , v252, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v31 , v252, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_mul_f32 v[192:193] , v[196:197], v[196:197]
    v_pk_mul_f32 v[194:195] , v[198:199], v[198:199]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v64 , v196, v197
    v_cvt_pk_bf16_f32 v65 , v198, v199
    v_cvt_pk_bf16_f32 v66 , v200, v201
    v_cvt_pk_bf16_f32 v67 , v202, v203
    v_cvt_pk_bf16_f32 v68 , v204, v205
    v_cvt_pk_bf16_f32 v69 , v206, v207
    v_cvt_pk_bf16_f32 v70 , v208, v209
    v_cvt_pk_bf16_f32 v71 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v64 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v177 , v64 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v178 , v65 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v179 , v65 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v180 , v66 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v181 , v66 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v182 , v67 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v183 , v67 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v184 , v68 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v185 , v68 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v186 , v69 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v187 , v69 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v188 , v70 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v189 , v70 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v190 , v71 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v191 , v71 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x5155
    v_fma_mix_f32_bf16 v196 , v128 , v128 , 0 op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v197 , v128 , v128 , 0 op_sel:[1,1,0] op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v198 , v129 , v129 , 0 op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v199 , v129 , v129 , 0 op_sel:[1,1,0] op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v196 , v130 , v130 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v130 , v130 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v198 , v131 , v131 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v131 , v131 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v196 , v132 , v132 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v132 , v132 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    s_wait_dscnt 0x0
    s_barrier_signal -1
    v_fma_mix_f32_bf16 v198 , v133 , v133 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v133 , v133 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v196 , v134 , v134 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v134 , v134 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v198 , v135 , v135 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v135 , v135 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_add_f32_e32 v196 , v196 , v197
    v_add_f32_e32 v198 , v198 , v199
    v_add_f32_e32 v196 , v196 , v198
    v_add_f32_e32 v254 , v254 , v196
    v_fma_mix_f32_bf16 v196 , v136 , v136 , 0 op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v197 , v136 , v136 , 0 op_sel:[1,1,0] op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v198 , v137 , v137 , 0 op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v199 , v137 , v137 , 0 op_sel:[1,1,0] op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v196 , v138 , v138 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v138 , v138 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v198 , v139 , v139 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v139 , v139 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v196 , v140 , v140 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v140 , v140 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v198 , v141 , v141 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v141 , v141 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v196 , v142 , v142 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v142 , v142 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v198 , v143 , v143 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v143 , v143 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_add_f32_e32 v196 , v196 , v197
    v_add_f32_e32 v198 , v198 , v199
    v_add_f32_e32 v196 , v196 , v198
    v_add_f32_e32 v254 , v254 , v196
    s_barrier_wait 0xffff
    tensor_store_from_lds s[64:67], s[56:63], s[84:87], s[88:91] th:TH_STORE_NT_WB
    s_add_co_u32 s65, s65, 0x80
    s_add_co_u32 s66, s66, 0x80
    s_add_co_ci_u32 s67, s67, 0
    s_wait_dscnt 0x14
    v_fma_mix_f32_bf16 v232 , v144 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v233 , v144 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v234 , v145 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v235 , v145 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[32:35] , v216 offset:448
    v_fma_mix_f32_bf16 v236 , v146 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v237 , v146 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v238 , v147 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v239 , v147 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[36:39] , v216 offset:480
    v_fma_mix_f32_bf16 v240 , v148 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v241 , v148 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v242 , v149 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v243 , v149 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v244 , v150 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v245 , v150 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v246 , v151 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v247 , v151 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v232 , v0 , v242, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v0 , v242, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v1 , v242, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v1 , v242, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[64:71] , v[0:7], v[200:207]
    ds_load_b128 v[40:43] , v217 offset:448
    v_fma_mix_f32_bf16 v236 , v2 , v242, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v2 , v242, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[44:47] , v217 offset:480
    v_fma_mix_f32_bf16 v238 , v3 , v242, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v3 , v242, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[64:71] , v[16:23], v[208:215]
    ds_load_b128 v[48:51] , v218 offset:448
    v_fma_mix_f32_bf16 v240 , v4 , v242, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v4 , v242, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[52:55] , v218 offset:480
    v_fma_mix_f32_bf16 v242 , v5 , v242, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v5 , v242, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[64:71] , v[8:15], v[200:207]
    ds_load_b128 v[56:59] , v219 offset:448
    v_fma_mix_f32_bf16 v244 , v6 , v242, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v6 , v242, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[60:63] , v219 offset:480
    v_fma_mix_f32_bf16 v246 , v7 , v242, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v7 , v242, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5155
    ds_store_b128 v248 , v[64:67] offset:384
    ds_store_b128 v248 , v[68:71] offset:416
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v232 , v8 , v246, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v8 , v246, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v9 , v246, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v9 , v246, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v10 , v246, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v10 , v246, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v11 , v246, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v11 , v246, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v12 , v246, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v12 , v246, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v13 , v246, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v13 , v246, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v14 , v246, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v14 , v246, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v15 , v246, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v15 , v246, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v232 , v16 , v250, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v16 , v250, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v17 , v250, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v17 , v250, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v18 , v250, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v18 , v250, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v19 , v250, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v19 , v250, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v20 , v250, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v20 , v250, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v21 , v250, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v21 , v250, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v22 , v250, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v22 , v250, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v23 , v250, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v23 , v250, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v232 , v24 , v254, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v24 , v254, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v25 , v254, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v25 , v254, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v26 , v254, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v26 , v254, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v27 , v254, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v27 , v254, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v28 , v254, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v28 , v254, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v29 , v254, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v29 , v254, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v30 , v254, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v30 , v254, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v31 , v254, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v31 , v254, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5155
    v_pk_fma_f32 v[192:193] , v[232:233] , v[232:233] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[234:235] , v[234:235] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[236:237] , v[236:237] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[238:239] , v[238:239] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[240:241] , v[240:241] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[242:243] , v[242:243] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[244:245] , v[244:245] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[246:247] , v[246:247] , v[194:195]
    v_cvt_pk_bf16_f32 v80 , v232 , v233
    v_cvt_pk_bf16_f32 v81 , v234 , v235
    v_cvt_pk_bf16_f32 v82 , v236 , v237
    v_cvt_pk_bf16_f32 v83 , v238 , v239
    v_cvt_pk_bf16_f32 v84 , v240 , v241
    v_cvt_pk_bf16_f32 v85 , v242 , v243
    v_cvt_pk_bf16_f32 v86 , v244 , v245
    v_cvt_pk_bf16_f32 v87 , v246 , v247
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v176 , v80 , v234, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v80 , v234, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v81 , v234, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v81 , v234, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v82 , v234, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v82 , v234, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v83 , v234, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v83 , v234, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v84 , v234, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v84 , v234, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v85 , v234, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v85 , v234, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v86 , v234, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v86 , v234, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v87 , v234, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v87 , v234, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_wait_dscnt 0x14
    v_fma_mix_f32_bf16 v196, v144 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v144 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v145 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v145 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[96:99], v220 offset:21504
    v_fma_mix_f32_bf16 v200, v146 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v146 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v147 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v147 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[100:103], v220 offset:22016
    v_fma_mix_f32_bf16 v204, v148 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v148 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v149 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v149 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v150 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v150 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v151 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v151 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v0 , v241, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v0 , v241, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v1 , v241, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v1 , v241, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[80:87] , v[48:55], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[104:107], v220 offset:22528
    v_fma_mix_f32_bf16 v200, v2 , v241, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v2 , v241, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[108:111], v220 offset:23040
    v_fma_mix_f32_bf16 v202, v3 , v241, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v3 , v241, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[80:87] , v[64:71], v[208:215]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[112:115], v220 offset:23552
    v_fma_mix_f32_bf16 v204, v4 , v241, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v4 , v241, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[116:119], v220 offset:24064
    v_fma_mix_f32_bf16 v206, v5 , v241, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v5 , v241, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[80:87] , v[56:63], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[144:147], v222 offset:21504
    v_fma_mix_f32_bf16 v208, v6 , v241, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v6 , v241, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[148:151], v222 offset:22016
    v_fma_mix_f32_bf16 v210, v7 , v241, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v7 , v241, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v250 , v[80:83] offset:384
    ds_store_b128 v250 , v[84:87] offset:416
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v8 , v245, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v8 , v245, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v9 , v245, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v9 , v245, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v10 , v245, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v10 , v245, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v11 , v245, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v11 , v245, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v12 , v245, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v12 , v245, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v13 , v245, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v13 , v245, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v14 , v245, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v14 , v245, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v15 , v245, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v15 , v245, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v16 , v249, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v16 , v249, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v17 , v249, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v17 , v249, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v18 , v249, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v18 , v249, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v19 , v249, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v19 , v249, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v20 , v249, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v20 , v249, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v21 , v249, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v21 , v249, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v22 , v249, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v22 , v249, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v23 , v249, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v23 , v249, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v24 , v253, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v24 , v253, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v25 , v253, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v25 , v253, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v26 , v253, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v26 , v253, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v27 , v253, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v27 , v253, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v28 , v253, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v28 , v253, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v29 , v253, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v29 , v253, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v30 , v253, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v30 , v253, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v31 , v253, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v31 , v253, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_fma_f32 v[192:193] , v[196:197], v[196:197], v[192:193]
    v_pk_fma_f32 v[194:195] , v[198:199], v[198:199], v[194:195]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v72 , v196, v197
    v_cvt_pk_bf16_f32 v73 , v198, v199
    v_cvt_pk_bf16_f32 v74 , v200, v201
    v_cvt_pk_bf16_f32 v75 , v202, v203
    v_cvt_pk_bf16_f32 v76 , v204, v205
    v_cvt_pk_bf16_f32 v77 , v206, v207
    v_cvt_pk_bf16_f32 v78 , v208, v209
    v_cvt_pk_bf16_f32 v79 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v72 , v233, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v72 , v233, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v73 , v233, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v73 , v233, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v74 , v233, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v74 , v233, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v75 , v233, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v75 , v233, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v76 , v233, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v76 , v233, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v77 , v233, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v77 , v233, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v78 , v233, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v78 , v233, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v79 , v233, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v79 , v233, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_wait_dscnt 0x14
    v_fma_mix_f32_bf16 v196, v144 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v144 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v145 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v145 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[152:155], v222 offset:22528
    v_fma_mix_f32_bf16 v200, v146 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v146 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v147 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v147 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[156:159], v222 offset:23040
    v_fma_mix_f32_bf16 v204, v148 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v148 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v149 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v149 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v150 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v150 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v151 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v151 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v0 , v243, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v0 , v243, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v1 , v243, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v1 , v243, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[72:79] , v[24:31], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[160:163], v222 offset:23552
    v_fma_mix_f32_bf16 v200, v2 , v243, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v2 , v243, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[164:167], v222 offset:24064
    v_fma_mix_f32_bf16 v202, v3 , v243, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v3 , v243, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[72:79] , v[40:47], v[208:215]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[120:123], v221 offset:21504
    v_fma_mix_f32_bf16 v204, v4 , v243, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v4 , v243, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[124:127], v221 offset:22016
    v_fma_mix_f32_bf16 v206, v5 , v243, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v5 , v243, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[72:79] , v[32:39], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[128:131], v221 offset:22528
    v_fma_mix_f32_bf16 v208, v6 , v243, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v6 , v243, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[132:135], v221 offset:23040
    v_fma_mix_f32_bf16 v210, v7 , v243, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v7 , v243, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v249 , v[72:75] offset:384
    ds_store_b128 v249 , v[76:79] offset:416
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v8 , v247, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v8 , v247, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v9 , v247, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v9 , v247, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v10 , v247, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v10 , v247, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v11 , v247, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v11 , v247, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v12 , v247, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v12 , v247, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v13 , v247, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v13 , v247, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v14 , v247, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v14 , v247, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v15 , v247, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v15 , v247, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v16 , v251, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v16 , v251, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v17 , v251, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v17 , v251, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v18 , v251, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v18 , v251, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v19 , v251, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v19 , v251, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v20 , v251, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v20 , v251, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v21 , v251, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v21 , v251, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v22 , v251, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v22 , v251, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v23 , v251, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v23 , v251, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v24 , v255, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v24 , v255, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v25 , v255, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v25 , v255, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v26 , v255, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v26 , v255, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v27 , v255, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v27 , v255, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v28 , v255, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v28 , v255, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v29 , v255, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v29 , v255, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v30 , v255, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v30 , v255, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v31 , v255, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v31 , v255, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_fma_f32 v[192:193] , v[196:197], v[196:197], v[192:193]
    v_pk_fma_f32 v[194:195] , v[198:199], v[198:199], v[194:195]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v88 , v196, v197
    v_cvt_pk_bf16_f32 v89 , v198, v199
    v_cvt_pk_bf16_f32 v90 , v200, v201
    v_cvt_pk_bf16_f32 v91 , v202, v203
    v_cvt_pk_bf16_f32 v92 , v204, v205
    v_cvt_pk_bf16_f32 v93 , v206, v207
    v_cvt_pk_bf16_f32 v94 , v208, v209
    v_cvt_pk_bf16_f32 v95 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v88 , v235, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v88 , v235, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v89 , v235, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v89 , v235, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v90 , v235, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v90 , v235, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v91 , v235, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v91 , v235, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v92 , v235, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v92 , v235, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v93 , v235, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v93 , v235, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v94 , v235, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v94 , v235, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v95 , v235, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v95 , v235, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_set_vgpr_msb 0x545
    v_cvt_pk_bf16_f32 v144 , v176 , v177
    v_cvt_pk_bf16_f32 v145 , v178 , v179
    v_cvt_pk_bf16_f32 v146 , v180 , v181
    v_cvt_pk_bf16_f32 v147 , v182 , v183
    v_cvt_pk_bf16_f32 v148 , v184 , v185
    v_cvt_pk_bf16_f32 v149 , v186 , v187
    v_cvt_pk_bf16_f32 v150 , v188 , v189
    v_cvt_pk_bf16_f32 v151 , v190 , v191
    v_add_f32_e32 v192 , v192 , v193
    v_add_f32_e32 v194 , v194 , v195
    v_add_f32_e32 v192 , v192 , v194
    v_add_f32_e32 v253 , v253 , v192
    s_wait_dscnt 0x14
    s_wait_loadcnt 0x4
    s_set_vgpr_msb 0x4505
    v_fma_mix_f32_bf16 v196, v152 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v152 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v153 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v153 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[136:139], v221 offset:23552
    v_fma_mix_f32_bf16 v200, v154 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v154 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v155 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v155 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[140:143], v221 offset:24064
    v_fma_mix_f32_bf16 v204, v156 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v156 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v157 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v157 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v158 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v158 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v159 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v159 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v32 , v240, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v32 , v240, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v33 , v240, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v33 , v240, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[88:95] , v[72:79], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[168:171], v223 offset:21504
    v_fma_mix_f32_bf16 v200, v34 , v240, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v34 , v240, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[172:175], v223 offset:22016
    v_fma_mix_f32_bf16 v202, v35 , v240, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v35 , v240, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[88:95] , v[88:95], v[208:215]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[176:179], v223 offset:22528
    v_fma_mix_f32_bf16 v204, v36 , v240, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v36 , v240, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[180:183], v223 offset:23040
    v_fma_mix_f32_bf16 v206, v37 , v240, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v37 , v240, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[88:95] , v[80:87], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[184:187], v223 offset:23552
    v_fma_mix_f32_bf16 v208, v38 , v240, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v38 , v240, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[188:191], v223 offset:24064
    v_fma_mix_f32_bf16 v210, v39 , v240, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v39 , v240, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v251 , v[88:91] offset:384
    ds_store_b128 v251 , v[92:95] offset:416
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v40 , v244, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v40 , v244, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v41 , v244, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v41 , v244, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v42 , v244, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v42 , v244, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v43 , v244, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v43 , v244, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v44 , v244, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v44 , v244, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v45 , v244, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v45 , v244, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v46 , v244, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v46 , v244, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v47 , v244, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v47 , v244, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v48 , v248, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v48 , v248, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v49 , v248, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v49 , v248, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v50 , v248, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v50 , v248, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v51 , v248, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v51 , v248, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v52 , v248, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v52 , v248, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v53 , v248, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v53 , v248, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v54 , v248, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v54 , v248, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v55 , v248, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v55 , v248, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v56 , v252, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v56 , v252, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v57 , v252, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v57 , v252, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v58 , v252, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v58 , v252, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v59 , v252, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v59 , v252, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v60 , v252, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v60 , v252, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v61 , v252, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v61 , v252, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v62 , v252, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v62 , v252, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v63 , v252, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v63 , v252, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_mul_f32 v[192:193] , v[196:197], v[196:197]
    v_pk_mul_f32 v[194:195] , v[198:199], v[198:199]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v64 , v196, v197
    v_cvt_pk_bf16_f32 v65 , v198, v199
    v_cvt_pk_bf16_f32 v66 , v200, v201
    v_cvt_pk_bf16_f32 v67 , v202, v203
    v_cvt_pk_bf16_f32 v68 , v204, v205
    v_cvt_pk_bf16_f32 v69 , v206, v207
    v_cvt_pk_bf16_f32 v70 , v208, v209
    v_cvt_pk_bf16_f32 v71 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v64 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v177 , v64 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v178 , v65 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v179 , v65 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v180 , v66 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v181 , v66 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v182 , v67 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v183 , v67 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v184 , v68 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v185 , v68 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v186 , v69 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v187 , v69 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v188 , v70 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v189 , v70 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v190 , v71 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v191 , v71 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x5155
    s_wait_dscnt 0x14
    v_fma_mix_f32_bf16 v232 , v152 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v233 , v152 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v234 , v153 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v235 , v153 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[0:3] , v216 offset:512
    v_fma_mix_f32_bf16 v236 , v154 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v237 , v154 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v238 , v155 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v239 , v155 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[4:7] , v216 offset:544
    v_fma_mix_f32_bf16 v240 , v156 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v241 , v156 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v242 , v157 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v243 , v157 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v244 , v158 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v245 , v158 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v246 , v159 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v247 , v159 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v232 , v32 , v242, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v32 , v242, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v33 , v242, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v33 , v242, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[64:71] , v[96:103], v[200:207]
    ds_load_b128 v[8:11] , v217 offset:512
    v_fma_mix_f32_bf16 v236 , v34 , v242, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v34 , v242, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[12:15] , v217 offset:544
    v_fma_mix_f32_bf16 v238 , v35 , v242, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v35 , v242, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[64:71] , v[112:119], v[208:215]
    ds_load_b128 v[16:19] , v218 offset:512
    v_fma_mix_f32_bf16 v240 , v36 , v242, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v36 , v242, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[20:23] , v218 offset:544
    v_fma_mix_f32_bf16 v242 , v37 , v242, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v37 , v242, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[64:71] , v[104:111], v[200:207]
    ds_load_b128 v[24:27] , v219 offset:512
    v_fma_mix_f32_bf16 v244 , v38 , v242, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v38 , v242, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[28:31] , v219 offset:544
    v_fma_mix_f32_bf16 v246 , v39 , v242, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v39 , v242, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5155
    ds_store_b128 v248 , v[64:67] offset:448
    ds_store_b128 v248 , v[68:71] offset:480
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v232 , v40 , v246, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v40 , v246, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v41 , v246, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v41 , v246, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v42 , v246, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v42 , v246, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v43 , v246, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v43 , v246, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v44 , v246, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v44 , v246, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v45 , v246, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v45 , v246, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v46 , v246, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v46 , v246, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v47 , v246, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v47 , v246, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v232 , v48 , v250, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v48 , v250, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v49 , v250, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v49 , v250, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v50 , v250, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v50 , v250, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v51 , v250, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v51 , v250, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v52 , v250, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v52 , v250, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v53 , v250, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v53 , v250, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v54 , v250, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v54 , v250, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v55 , v250, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v55 , v250, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v232 , v56 , v254, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v56 , v254, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v57 , v254, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v57 , v254, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v58 , v254, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v58 , v254, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v59 , v254, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v59 , v254, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v60 , v254, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v60 , v254, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v61 , v254, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v61 , v254, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v62 , v254, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v62 , v254, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v63 , v254, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v63 , v254, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5155
    v_pk_fma_f32 v[192:193] , v[232:233] , v[232:233] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[234:235] , v[234:235] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[236:237] , v[236:237] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[238:239] , v[238:239] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[240:241] , v[240:241] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[242:243] , v[242:243] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[244:245] , v[244:245] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[246:247] , v[246:247] , v[194:195]
    v_cvt_pk_bf16_f32 v80 , v232 , v233
    v_cvt_pk_bf16_f32 v81 , v234 , v235
    v_cvt_pk_bf16_f32 v82 , v236 , v237
    v_cvt_pk_bf16_f32 v83 , v238 , v239
    v_cvt_pk_bf16_f32 v84 , v240 , v241
    v_cvt_pk_bf16_f32 v85 , v242 , v243
    v_cvt_pk_bf16_f32 v86 , v244 , v245
    v_cvt_pk_bf16_f32 v87 , v246 , v247
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v176 , v80 , v234, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v80 , v234, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v81 , v234, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v81 , v234, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v82 , v234, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v82 , v234, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v83 , v234, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v83 , v234, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v84 , v234, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v84 , v234, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v85 , v234, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v85 , v234, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v86 , v234, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v86 , v234, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v87 , v234, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v87 , v234, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_cmp_eq_u32 s96, 0
    s_cbranch_scc0 3
    s_get_pc_i64 s[80:81]
    s_prefetch_inst s[80:81], 0x5c40, null, 10
    s_wait_dscnt 0x14
    v_fma_mix_f32_bf16 v196, v152, v225, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v152, v225, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v153, v225, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v153, v225, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[0:3], v220 offset:24576
    v_fma_mix_f32_bf16 v200, v154, v225, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v154, v225, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v155, v225, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v155, v225, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[4:7], v220 offset:25088
    v_fma_mix_f32_bf16 v204, v156, v225, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v156, v225, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v157, v225, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v157, v225, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v158, v225, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v158, v225, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v159, v225, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v159, v225, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v32 , v241, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v32 , v241, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v33 , v241, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v33 , v241, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[80:87] , v[144:151], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[8:11], v220 offset:25600
    v_fma_mix_f32_bf16 v200, v34 , v241, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v34 , v241, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[12:15], v220 offset:26112
    v_fma_mix_f32_bf16 v202, v35 , v241, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v35 , v241, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[80:87] , v[160:167], v[208:215]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[16:19], v220 offset:26624
    v_fma_mix_f32_bf16 v204, v36 , v241, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v36 , v241, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[20:23], v220 offset:27136
    v_fma_mix_f32_bf16 v206, v37 , v241, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v37 , v241, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[80:87] , v[152:159], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[48:51], v222 offset:24576
    v_fma_mix_f32_bf16 v208, v38 , v241, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v38 , v241, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[52:55], v222 offset:25088
    v_fma_mix_f32_bf16 v210, v39 , v241, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v39 , v241, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v250 , v[80:83] offset:448
    ds_store_b128 v250 , v[84:87] offset:480
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v40 , v245, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v40 , v245, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v41 , v245, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v41 , v245, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v42 , v245, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v42 , v245, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v43 , v245, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v43 , v245, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v44 , v245, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v44 , v245, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v45 , v245, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v45 , v245, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v46 , v245, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v46 , v245, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v47 , v245, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v47 , v245, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v48 , v249, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v48 , v249, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v49 , v249, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v49 , v249, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v50 , v249, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v50 , v249, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v51 , v249, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v51 , v249, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v52 , v249, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v52 , v249, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v53 , v249, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v53 , v249, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v54 , v249, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v54 , v249, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v55 , v249, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v55 , v249, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v56 , v253, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v56 , v253, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v57 , v253, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v57 , v253, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v58 , v253, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v58 , v253, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v59 , v253, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v59 , v253, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v60 , v253, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v60 , v253, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v61 , v253, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v61 , v253, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v62 , v253, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v62 , v253, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v63 , v253, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v63 , v253, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_fma_f32 v[192:193] , v[196:197], v[196:197], v[192:193]
    v_pk_fma_f32 v[194:195] , v[198:199], v[198:199], v[194:195]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v72 , v196, v197
    v_cvt_pk_bf16_f32 v73 , v198, v199
    v_cvt_pk_bf16_f32 v74 , v200, v201
    v_cvt_pk_bf16_f32 v75 , v202, v203
    v_cvt_pk_bf16_f32 v76 , v204, v205
    v_cvt_pk_bf16_f32 v77 , v206, v207
    v_cvt_pk_bf16_f32 v78 , v208, v209
    v_cvt_pk_bf16_f32 v79 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v72 , v233, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v72 , v233, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v73 , v233, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v73 , v233, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v74 , v233, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v74 , v233, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v75 , v233, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v75 , v233, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v76 , v233, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v76 , v233, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v77 , v233, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v77 , v233, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v78 , v233, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v78 , v233, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v79 , v233, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v79 , v233, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_wait_dscnt 0x14
    v_fma_mix_f32_bf16 v196, v152 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v152 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v153 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v153 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[56:59], v222 offset:25600
    v_fma_mix_f32_bf16 v200, v154 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v154 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v155 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v155 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[60:63], v222 offset:26112
    v_fma_mix_f32_bf16 v204, v156 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v156 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v157 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v157 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v158 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v158 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v159 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v159 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v32 , v243, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v32 , v243, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v33 , v243, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v33 , v243, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[72:79] , v[120:127], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[64:67], v222 offset:26624
    v_fma_mix_f32_bf16 v200, v34 , v243, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v34 , v243, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[68:71], v222 offset:27136
    v_fma_mix_f32_bf16 v202, v35 , v243, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v35 , v243, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[72:79] , v[136:143], v[208:215]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[24:27], v221 offset:24576
    v_fma_mix_f32_bf16 v204, v36 , v243, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v36 , v243, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[28:31], v221 offset:25088
    v_fma_mix_f32_bf16 v206, v37 , v243, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v37 , v243, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[72:79] , v[128:135], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[32:35], v221 offset:25600
    v_fma_mix_f32_bf16 v208, v38 , v243, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v38 , v243, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[36:39], v221 offset:26112
    v_fma_mix_f32_bf16 v210, v39 , v243, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v39 , v243, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v249 , v[72:75] offset:448
    ds_store_b128 v249 , v[76:79] offset:480
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v40 , v247, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v40 , v247, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v41 , v247, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v41 , v247, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v42 , v247, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v42 , v247, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v43 , v247, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v43 , v247, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v44 , v247, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v44 , v247, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v45 , v247, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v45 , v247, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v46 , v247, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v46 , v247, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v47 , v247, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v47 , v247, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v48 , v251, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v48 , v251, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v49 , v251, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v49 , v251, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v50 , v251, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v50 , v251, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v51 , v251, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v51 , v251, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v52 , v251, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v52 , v251, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v53 , v251, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v53 , v251, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v54 , v251, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v54 , v251, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v55 , v251, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v55 , v251, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v56 , v255, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v56 , v255, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v57 , v255, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v57 , v255, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v58 , v255, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v58 , v255, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v59 , v255, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v59 , v255, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v60 , v255, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v60 , v255, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v61 , v255, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v61 , v255, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v62 , v255, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v62 , v255, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v63 , v255, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v63 , v255, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_fma_f32 v[192:193] , v[196:197], v[196:197], v[192:193]
    v_pk_fma_f32 v[194:195] , v[198:199], v[198:199], v[194:195]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v88 , v196, v197
    v_cvt_pk_bf16_f32 v89 , v198, v199
    v_cvt_pk_bf16_f32 v90 , v200, v201
    v_cvt_pk_bf16_f32 v91 , v202, v203
    v_cvt_pk_bf16_f32 v92 , v204, v205
    v_cvt_pk_bf16_f32 v93 , v206, v207
    v_cvt_pk_bf16_f32 v94 , v208, v209
    v_cvt_pk_bf16_f32 v95 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v88 , v235, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v88 , v235, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v89 , v235, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v89 , v235, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v90 , v235, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v90 , v235, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v91 , v235, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v91 , v235, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v92 , v235, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v92 , v235, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v93 , v235, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v93 , v235, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v94 , v235, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v94 , v235, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v95 , v235, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v95 , v235, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_set_vgpr_msb 0x545
    v_cvt_pk_bf16_f32 v152 , v176 , v177
    v_cvt_pk_bf16_f32 v153 , v178 , v179
    v_cvt_pk_bf16_f32 v154 , v180 , v181
    v_cvt_pk_bf16_f32 v155 , v182 , v183
    v_cvt_pk_bf16_f32 v156 , v184 , v185
    v_cvt_pk_bf16_f32 v157 , v186 , v187
    v_cvt_pk_bf16_f32 v158 , v188 , v189
    v_cvt_pk_bf16_f32 v159 , v190 , v191
    v_add_f32_e32 v192 , v192 , v193
    v_add_f32_e32 v194 , v194 , v195
    v_add_f32_e32 v192 , v192 , v194
    v_add_f32_e32 v253 , v253 , v192
    s_wait_dscnt 0x14
    s_wait_loadcnt 0x2
    s_set_vgpr_msb 0x4505
    v_fma_mix_f32_bf16 v196, v160 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v160 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v161 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v161 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[40:43], v221 offset:26624
    v_fma_mix_f32_bf16 v200, v162 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v162 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v163 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v163 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[44:47], v221 offset:27136
    v_fma_mix_f32_bf16 v204, v164 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v164 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v165 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v165 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v166 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v166 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v167 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v167 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v0 , v240, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v0 , v240, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v1 , v240, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v1 , v240, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[88:95] , v[168:175], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[72:75], v223 offset:24576
    v_fma_mix_f32_bf16 v200, v2 , v240, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v2 , v240, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[76:79], v223 offset:25088
    v_fma_mix_f32_bf16 v202, v3 , v240, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v3 , v240, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[88:95] , v[184:191], v[208:215]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[80:83], v223 offset:25600
    v_fma_mix_f32_bf16 v204, v4 , v240, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v4 , v240, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[84:87], v223 offset:26112
    v_fma_mix_f32_bf16 v206, v5 , v240, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v5 , v240, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[88:95] , v[176:183], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[88:91], v223 offset:26624
    v_fma_mix_f32_bf16 v208, v6 , v240, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v6 , v240, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[92:95], v223 offset:27136
    v_fma_mix_f32_bf16 v210, v7 , v240, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v7 , v240, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v251 , v[88:91] offset:448
    ds_store_b128 v251 , v[92:95] offset:480
    s_set_vgpr_msb 0x58a
    ds_store_b32 v253 , v253
    ds_load_b32 v255 , v254
    s_set_vgpr_msb 0x8a05
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v8 , v244, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v8 , v244, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v9 , v244, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v9 , v244, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v10 , v244, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v10 , v244, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v11 , v244, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v11 , v244, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v12 , v244, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v12 , v244, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v13 , v244, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v13 , v244, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v14 , v244, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v14 , v244, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v15 , v244, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v15 , v244, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v16 , v248, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v16 , v248, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v17 , v248, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v17 , v248, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v18 , v248, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v18 , v248, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v19 , v248, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v19 , v248, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v20 , v248, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v20 , v248, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v21 , v248, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v21 , v248, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v22 , v248, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v22 , v248, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v23 , v248, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v23 , v248, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v24 , v252, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v24 , v252, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v25 , v252, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v25 , v252, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v26 , v252, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v26 , v252, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v27 , v252, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v27 , v252, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v28 , v252, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v28 , v252, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v29 , v252, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v29 , v252, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v30 , v252, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v30 , v252, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v31 , v252, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v31 , v252, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_mul_f32 v[192:193] , v[196:197], v[196:197]
    v_pk_mul_f32 v[194:195] , v[198:199], v[198:199]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v64 , v196, v197
    v_cvt_pk_bf16_f32 v65 , v198, v199
    v_cvt_pk_bf16_f32 v66 , v200, v201
    v_cvt_pk_bf16_f32 v67 , v202, v203
    v_cvt_pk_bf16_f32 v68 , v204, v205
    v_cvt_pk_bf16_f32 v69 , v206, v207
    v_cvt_pk_bf16_f32 v70 , v208, v209
    v_cvt_pk_bf16_f32 v71 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v64 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v177 , v64 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v178 , v65 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v179 , v65 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v180 , v66 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v181 , v66 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v182 , v67 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v183 , v67 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v184 , v68 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v185 , v68 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v186 , v69 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v187 , v69 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v188 , v70 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v189 , v70 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v190 , v71 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v191 , v71 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x5155
    v_fma_mix_f32_bf16 v196 , v144 , v144 , 0 op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v197 , v144 , v144 , 0 op_sel:[1,1,0] op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v198 , v145 , v145 , 0 op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v199 , v145 , v145 , 0 op_sel:[1,1,0] op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v196 , v146 , v146 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v146 , v146 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v198 , v147 , v147 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v147 , v147 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v196 , v148 , v148 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v148 , v148 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    s_wait_dscnt 0x0
    s_barrier_signal -1
    v_fma_mix_f32_bf16 v198 , v149 , v149 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v149 , v149 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v196 , v150 , v150 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v150 , v150 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v198 , v151 , v151 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v151 , v151 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_add_f32_e32 v196 , v196 , v197
    v_add_f32_e32 v198 , v198 , v199
    v_add_f32_e32 v196 , v196 , v198
    v_add_f32_e32 v254 , v254 , v196
    v_fma_mix_f32_bf16 v196 , v152 , v152 , 0 op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v197 , v152 , v152 , 0 op_sel:[1,1,0] op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v198 , v153 , v153 , 0 op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v199 , v153 , v153 , 0 op_sel:[1,1,0] op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v196 , v154 , v154 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v154 , v154 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v198 , v155 , v155 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v155 , v155 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v196 , v156 , v156 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v156 , v156 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v198 , v157 , v157 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v157 , v157 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v196 , v158 , v158 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v158 , v158 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v198 , v159 , v159 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v159 , v159 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_add_f32_e32 v196 , v196 , v197
    v_add_f32_e32 v198 , v198 , v199
    v_add_f32_e32 v196 , v196 , v198
    v_add_f32_e32 v254 , v254 , v196
    s_barrier_wait 0xffff
    tensor_store_from_lds s[64:67], s[56:63], s[84:87], s[88:91] th:TH_STORE_NT_WB
    s_add_co_u32 s65, s65, 0x80
    s_add_co_u32 s66, s66, 0x80
    s_add_co_ci_u32 s67, s67, 0
    s_wait_dscnt 0x14
    v_fma_mix_f32_bf16 v232 , v160 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v233 , v160 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v234 , v161 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v235 , v161 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[32:35] , v216 offset:576
    v_fma_mix_f32_bf16 v236 , v162 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v237 , v162 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v238 , v163 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v239 , v163 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[36:39] , v216 offset:608
    v_fma_mix_f32_bf16 v240 , v164 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v241 , v164 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v242 , v165 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v243 , v165 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v244 , v166 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v245 , v166 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v246 , v167 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v247 , v167 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v232 , v0 , v242, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v0 , v242, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v1 , v242, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v1 , v242, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[64:71] , v[0:7], v[200:207]
    ds_load_b128 v[40:43] , v217 offset:576
    v_fma_mix_f32_bf16 v236 , v2 , v242, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v2 , v242, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[44:47] , v217 offset:608
    v_fma_mix_f32_bf16 v238 , v3 , v242, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v3 , v242, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[64:71] , v[16:23], v[208:215]
    ds_load_b128 v[48:51] , v218 offset:576
    v_fma_mix_f32_bf16 v240 , v4 , v242, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v4 , v242, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[52:55] , v218 offset:608
    v_fma_mix_f32_bf16 v242 , v5 , v242, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v5 , v242, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[64:71] , v[8:15], v[200:207]
    ds_load_b128 v[56:59] , v219 offset:576
    v_fma_mix_f32_bf16 v244 , v6 , v242, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v6 , v242, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[60:63] , v219 offset:608
    v_fma_mix_f32_bf16 v246 , v7 , v242, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v7 , v242, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5155
    ds_store_b128 v248 , v[64:67] offset:512
    ds_store_b128 v248 , v[68:71] offset:544
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v232 , v8 , v246, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v8 , v246, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v9 , v246, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v9 , v246, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v10 , v246, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v10 , v246, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v11 , v246, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v11 , v246, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v12 , v246, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v12 , v246, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v13 , v246, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v13 , v246, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v14 , v246, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v14 , v246, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v15 , v246, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v15 , v246, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v232 , v16 , v250, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v16 , v250, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v17 , v250, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v17 , v250, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v18 , v250, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v18 , v250, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v19 , v250, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v19 , v250, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v20 , v250, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v20 , v250, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v21 , v250, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v21 , v250, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v22 , v250, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v22 , v250, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v23 , v250, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v23 , v250, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v232 , v24 , v254, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v24 , v254, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v25 , v254, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v25 , v254, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v26 , v254, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v26 , v254, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v27 , v254, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v27 , v254, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v28 , v254, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v28 , v254, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v29 , v254, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v29 , v254, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v30 , v254, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v30 , v254, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v31 , v254, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v31 , v254, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5155
    v_pk_fma_f32 v[192:193] , v[232:233] , v[232:233] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[234:235] , v[234:235] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[236:237] , v[236:237] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[238:239] , v[238:239] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[240:241] , v[240:241] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[242:243] , v[242:243] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[244:245] , v[244:245] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[246:247] , v[246:247] , v[194:195]
    v_cvt_pk_bf16_f32 v80 , v232 , v233
    v_cvt_pk_bf16_f32 v81 , v234 , v235
    v_cvt_pk_bf16_f32 v82 , v236 , v237
    v_cvt_pk_bf16_f32 v83 , v238 , v239
    v_cvt_pk_bf16_f32 v84 , v240 , v241
    v_cvt_pk_bf16_f32 v85 , v242 , v243
    v_cvt_pk_bf16_f32 v86 , v244 , v245
    v_cvt_pk_bf16_f32 v87 , v246 , v247
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v176 , v80 , v234, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v80 , v234, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v81 , v234, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v81 , v234, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v82 , v234, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v82 , v234, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v83 , v234, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v83 , v234, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v84 , v234, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v84 , v234, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v85 , v234, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v85 , v234, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v86 , v234, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v86 , v234, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v87 , v234, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v87 , v234, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_wait_dscnt 0x14
    v_fma_mix_f32_bf16 v196, v160 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v160 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v161 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v161 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[96:99], v220 offset:27648
    v_fma_mix_f32_bf16 v200, v162 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v162 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v163 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v163 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[100:103], v220 offset:28160
    v_fma_mix_f32_bf16 v204, v164 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v164 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v165 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v165 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v166 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v166 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v167 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v167 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v0 , v241, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v0 , v241, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v1 , v241, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v1 , v241, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[80:87] , v[48:55], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[104:107], v220 offset:28672
    v_fma_mix_f32_bf16 v200, v2 , v241, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v2 , v241, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[108:111], v220 offset:29184
    v_fma_mix_f32_bf16 v202, v3 , v241, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v3 , v241, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[80:87] , v[64:71], v[208:215]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[112:115], v220 offset:29696
    v_fma_mix_f32_bf16 v204, v4 , v241, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v4 , v241, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[116:119], v220 offset:30208
    v_fma_mix_f32_bf16 v206, v5 , v241, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v5 , v241, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[80:87] , v[56:63], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[144:147], v222 offset:27648
    v_fma_mix_f32_bf16 v208, v6 , v241, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v6 , v241, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[148:151], v222 offset:28160
    v_fma_mix_f32_bf16 v210, v7 , v241, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v7 , v241, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v250 , v[80:83] offset:512
    ds_store_b128 v250 , v[84:87] offset:544
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v8 , v245, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v8 , v245, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v9 , v245, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v9 , v245, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v10 , v245, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v10 , v245, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v11 , v245, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v11 , v245, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v12 , v245, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v12 , v245, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v13 , v245, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v13 , v245, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v14 , v245, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v14 , v245, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v15 , v245, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v15 , v245, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v16 , v249, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v16 , v249, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v17 , v249, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v17 , v249, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v18 , v249, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v18 , v249, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v19 , v249, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v19 , v249, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v20 , v249, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v20 , v249, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v21 , v249, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v21 , v249, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v22 , v249, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v22 , v249, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v23 , v249, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v23 , v249, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v24 , v253, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v24 , v253, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v25 , v253, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v25 , v253, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v26 , v253, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v26 , v253, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v27 , v253, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v27 , v253, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v28 , v253, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v28 , v253, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v29 , v253, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v29 , v253, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v30 , v253, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v30 , v253, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v31 , v253, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v31 , v253, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_fma_f32 v[192:193] , v[196:197], v[196:197], v[192:193]
    v_pk_fma_f32 v[194:195] , v[198:199], v[198:199], v[194:195]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v72 , v196, v197
    v_cvt_pk_bf16_f32 v73 , v198, v199
    v_cvt_pk_bf16_f32 v74 , v200, v201
    v_cvt_pk_bf16_f32 v75 , v202, v203
    v_cvt_pk_bf16_f32 v76 , v204, v205
    v_cvt_pk_bf16_f32 v77 , v206, v207
    v_cvt_pk_bf16_f32 v78 , v208, v209
    v_cvt_pk_bf16_f32 v79 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v72 , v233, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v72 , v233, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v73 , v233, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v73 , v233, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v74 , v233, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v74 , v233, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v75 , v233, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v75 , v233, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v76 , v233, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v76 , v233, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v77 , v233, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v77 , v233, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v78 , v233, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v78 , v233, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v79 , v233, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v79 , v233, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_wait_dscnt 0x14
    v_fma_mix_f32_bf16 v196, v160 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v160 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v161 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v161 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[152:155], v222 offset:28672
    v_fma_mix_f32_bf16 v200, v162 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v162 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v163 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v163 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[156:159], v222 offset:29184
    v_fma_mix_f32_bf16 v204, v164 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v164 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v165 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v165 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v166 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v166 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v167 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v167 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v0 , v243, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v0 , v243, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v1 , v243, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v1 , v243, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[72:79] , v[24:31], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[160:163], v222 offset:29696
    v_fma_mix_f32_bf16 v200, v2 , v243, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v2 , v243, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[164:167], v222 offset:30208
    v_fma_mix_f32_bf16 v202, v3 , v243, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v3 , v243, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[72:79] , v[40:47], v[208:215]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[120:123], v221 offset:27648
    v_fma_mix_f32_bf16 v204, v4 , v243, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v4 , v243, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[124:127], v221 offset:28160
    v_fma_mix_f32_bf16 v206, v5 , v243, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v5 , v243, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[72:79] , v[32:39], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[128:131], v221 offset:28672
    v_fma_mix_f32_bf16 v208, v6 , v243, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v6 , v243, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[132:135], v221 offset:29184
    v_fma_mix_f32_bf16 v210, v7 , v243, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v7 , v243, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v249 , v[72:75] offset:512
    ds_store_b128 v249 , v[76:79] offset:544
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v8 , v247, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v8 , v247, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v9 , v247, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v9 , v247, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v10 , v247, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v10 , v247, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v11 , v247, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v11 , v247, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v12 , v247, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v12 , v247, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v13 , v247, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v13 , v247, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v14 , v247, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v14 , v247, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v15 , v247, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v15 , v247, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v16 , v251, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v16 , v251, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v17 , v251, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v17 , v251, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v18 , v251, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v18 , v251, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v19 , v251, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v19 , v251, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v20 , v251, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v20 , v251, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v21 , v251, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v21 , v251, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v22 , v251, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v22 , v251, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v23 , v251, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v23 , v251, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v24 , v255, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v24 , v255, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v25 , v255, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v25 , v255, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v26 , v255, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v26 , v255, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v27 , v255, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v27 , v255, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v28 , v255, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v28 , v255, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v29 , v255, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v29 , v255, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v30 , v255, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v30 , v255, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v31 , v255, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v31 , v255, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_fma_f32 v[192:193] , v[196:197], v[196:197], v[192:193]
    v_pk_fma_f32 v[194:195] , v[198:199], v[198:199], v[194:195]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v88 , v196, v197
    v_cvt_pk_bf16_f32 v89 , v198, v199
    v_cvt_pk_bf16_f32 v90 , v200, v201
    v_cvt_pk_bf16_f32 v91 , v202, v203
    v_cvt_pk_bf16_f32 v92 , v204, v205
    v_cvt_pk_bf16_f32 v93 , v206, v207
    v_cvt_pk_bf16_f32 v94 , v208, v209
    v_cvt_pk_bf16_f32 v95 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v88 , v235, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v88 , v235, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v89 , v235, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v89 , v235, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v90 , v235, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v90 , v235, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v91 , v235, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v91 , v235, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v92 , v235, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v92 , v235, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v93 , v235, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v93 , v235, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v94 , v235, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v94 , v235, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v95 , v235, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v95 , v235, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_set_vgpr_msb 0x545
    v_cvt_pk_bf16_f32 v160 , v176 , v177
    v_cvt_pk_bf16_f32 v161 , v178 , v179
    v_cvt_pk_bf16_f32 v162 , v180 , v181
    v_cvt_pk_bf16_f32 v163 , v182 , v183
    v_cvt_pk_bf16_f32 v164 , v184 , v185
    v_cvt_pk_bf16_f32 v165 , v186 , v187
    v_cvt_pk_bf16_f32 v166 , v188 , v189
    v_cvt_pk_bf16_f32 v167 , v190 , v191
    v_add_f32_e32 v192 , v192 , v193
    v_add_f32_e32 v194 , v194 , v195
    v_add_f32_e32 v192 , v192 , v194
    v_add_f32_e32 v253 , v253 , v192
    s_wait_dscnt 0x14
    s_wait_loadcnt 0x0
    s_set_vgpr_msb 0x4505
    v_fma_mix_f32_bf16 v196, v168 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v168 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v169 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v169 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[136:139], v221 offset:29696
    v_fma_mix_f32_bf16 v200, v170 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v170 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v171 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v171 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    ds_load_b128 v[140:143], v221 offset:30208
    v_fma_mix_f32_bf16 v204, v172 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v172 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v173 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v173 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v174 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v174 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v175 , v224 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v175 , v224 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v32 , v240, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v32 , v240, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v33 , v240, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v33 , v240, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[88:95] , v[72:79], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[168:171], v223 offset:27648
    v_fma_mix_f32_bf16 v200, v34 , v240, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v34 , v240, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[172:175], v223 offset:28160
    v_fma_mix_f32_bf16 v202, v35 , v240, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v35 , v240, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[88:95] , v[88:95], v[208:215]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[176:179], v223 offset:28672
    v_fma_mix_f32_bf16 v204, v36 , v240, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v36 , v240, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[180:183], v223 offset:29184
    v_fma_mix_f32_bf16 v206, v37 , v240, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v37 , v240, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[88:95] , v[80:87], v[200:207]
    s_set_vgpr_msb 0x5101
    ds_load_b128 v[184:187], v223 offset:29696
    v_fma_mix_f32_bf16 v208, v38 , v240, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v38 , v240, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    ds_load_b128 v[188:191], v223 offset:30208
    v_fma_mix_f32_bf16 v210, v39 , v240, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v39 , v240, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v251 , v[88:91] offset:512
    ds_store_b128 v251 , v[92:95] offset:544
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v40 , v244, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v40 , v244, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v41 , v244, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v41 , v244, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v42 , v244, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v42 , v244, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v43 , v244, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v43 , v244, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v44 , v244, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v44 , v244, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v45 , v244, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v45 , v244, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v46 , v244, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v46 , v244, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v47 , v244, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v47 , v244, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v48 , v248, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v48 , v248, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v49 , v248, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v49 , v248, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v50 , v248, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v50 , v248, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v51 , v248, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v51 , v248, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v52 , v248, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v52 , v248, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v53 , v248, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v53 , v248, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v54 , v248, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v54 , v248, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v55 , v248, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v55 , v248, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v56 , v252, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v56 , v252, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v57 , v252, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v57 , v252, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v58 , v252, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v58 , v252, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v59 , v252, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v59 , v252, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v60 , v252, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v60 , v252, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v61 , v252, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v61 , v252, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v62 , v252, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v62 , v252, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v63 , v252, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v63 , v252, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_mul_f32 v[192:193] , v[196:197], v[196:197]
    v_pk_mul_f32 v[194:195] , v[198:199], v[198:199]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v64 , v196, v197
    v_cvt_pk_bf16_f32 v65 , v198, v199
    v_cvt_pk_bf16_f32 v66 , v200, v201
    v_cvt_pk_bf16_f32 v67 , v202, v203
    v_cvt_pk_bf16_f32 v68 , v204, v205
    v_cvt_pk_bf16_f32 v69 , v206, v207
    v_cvt_pk_bf16_f32 v70 , v208, v209
    v_cvt_pk_bf16_f32 v71 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v64 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v177 , v64 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v178 , v65 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v179 , v65 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v180 , v66 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v181 , v66 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v182 , v67 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v183 , v67 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v184 , v68 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v185 , v68 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v186 , v69 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v187 , v69 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v188 , v70 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v189 , v70 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v190 , v71 , v232, 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v191 , v71 , v232, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x5155
    s_wait_dscnt 0x14
    v_fma_mix_f32_bf16 v232 , v168 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v233 , v168 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v234 , v169 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v235 , v169 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v236 , v170 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v237 , v170 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v238 , v171 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v239 , v171 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v240 , v172 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v241 , v172 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v242 , v173 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v243 , v173 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v244 , v174 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v245 , v174 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v246 , v175 , v226 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v247 , v175 , v226 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v232 , v32 , v242, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v32 , v242, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v33 , v242, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v33 , v242, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[64:71] , v[96:103], v[200:207]
    v_fma_mix_f32_bf16 v236 , v34 , v242, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v34 , v242, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v35 , v242, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v35 , v242, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[64:71] , v[112:119], v[208:215]
    v_fma_mix_f32_bf16 v240 , v36 , v242, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v36 , v242, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v37 , v242, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v37 , v242, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[64:71] , v[104:111], v[200:207]
    v_fma_mix_f32_bf16 v244 , v38 , v242, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v38 , v242, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v39 , v242, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v39 , v242, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5155
    ds_store_b128 v248 , v[64:67] offset:576
    ds_store_b128 v248 , v[68:71] offset:608
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v232 , v40 , v246, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v40 , v246, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v41 , v246, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v41 , v246, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v42 , v246, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v42 , v246, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v43 , v246, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v43 , v246, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v44 , v246, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v44 , v246, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v45 , v246, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v45 , v246, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v46 , v246, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v46 , v246, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v47 , v246, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v47 , v246, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v232 , v48 , v250, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v48 , v250, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v49 , v250, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v49 , v250, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v50 , v250, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v50 , v250, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v51 , v250, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v51 , v250, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v52 , v250, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v52 , v250, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v53 , v250, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v53 , v250, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v54 , v250, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v54 , v250, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v55 , v250, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v55 , v250, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v232 , v56 , v254, v232 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v233 , v56 , v254, v233 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v234 , v57 , v254, v234 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v235 , v57 , v254, v235 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v236 , v58 , v254, v236 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v237 , v58 , v254, v237 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v238 , v59 , v254, v238 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v239 , v59 , v254, v239 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v240 , v60 , v254, v240 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v241 , v60 , v254, v241 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v242 , v61 , v254, v242 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v243 , v61 , v254, v243 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v244 , v62 , v254, v244 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v245 , v62 , v254, v245 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v246 , v63 , v254, v246 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v247 , v63 , v254, v247 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5155
    v_pk_fma_f32 v[192:193] , v[232:233] , v[232:233] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[234:235] , v[234:235] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[236:237] , v[236:237] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[238:239] , v[238:239] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[240:241] , v[240:241] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[242:243] , v[242:243] , v[194:195]
    v_pk_fma_f32 v[192:193] , v[244:245] , v[244:245] , v[192:193]
    v_pk_fma_f32 v[194:195] , v[246:247] , v[246:247] , v[194:195]
    v_cvt_pk_bf16_f32 v80 , v232 , v233
    v_cvt_pk_bf16_f32 v81 , v234 , v235
    v_cvt_pk_bf16_f32 v82 , v236 , v237
    v_cvt_pk_bf16_f32 v83 , v238 , v239
    v_cvt_pk_bf16_f32 v84 , v240 , v241
    v_cvt_pk_bf16_f32 v85 , v242 , v243
    v_cvt_pk_bf16_f32 v86 , v244 , v245
    v_cvt_pk_bf16_f32 v87 , v246 , v247
    s_set_vgpr_msb 0x5551
    v_fma_mix_f32_bf16 v176 , v80 , v234, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v80 , v234, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v81 , v234, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v81 , v234, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v82 , v234, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v82 , v234, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v83 , v234, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v83 , v234, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v84 , v234, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v84 , v234, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v85 , v234, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v85 , v234, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v86 , v234, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v86 , v234, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v87 , v234, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v87 , v234, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_wait_dscnt 0xc
    v_fma_mix_f32_bf16 v196, v168 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v168 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v169 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v169 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v200, v170 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v170 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v171 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v171 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v204, v172 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v172 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v173 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v173 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v174 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v174 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v175 , v225 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v175 , v225 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v32 , v241, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v32 , v241, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v33 , v241, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v33 , v241, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[80:87] , v[144:151], v[200:207]
    s_set_vgpr_msb 0x5101
    v_fma_mix_f32_bf16 v200, v34 , v241, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v34 , v241, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v35 , v241, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v35 , v241, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[80:87] , v[160:167], v[208:215]
    s_set_vgpr_msb 0x5101
    v_fma_mix_f32_bf16 v204, v36 , v241, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v36 , v241, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v37 , v241, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v37 , v241, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[80:87] , v[152:159], v[200:207]
    s_set_vgpr_msb 0x5101
    v_fma_mix_f32_bf16 v208, v38 , v241, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v38 , v241, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v39 , v241, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v39 , v241, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v250 , v[80:83] offset:576
    ds_store_b128 v250 , v[84:87] offset:608
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v40 , v245, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v40 , v245, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v41 , v245, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v41 , v245, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v42 , v245, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v42 , v245, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v43 , v245, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v43 , v245, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v44 , v245, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v44 , v245, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v45 , v245, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v45 , v245, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v46 , v245, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v46 , v245, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v47 , v245, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v47 , v245, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v48 , v249, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v48 , v249, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v49 , v249, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v49 , v249, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v50 , v249, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v50 , v249, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v51 , v249, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v51 , v249, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v52 , v249, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v52 , v249, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v53 , v249, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v53 , v249, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v54 , v249, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v54 , v249, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v55 , v249, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v55 , v249, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v56 , v253, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v56 , v253, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v57 , v253, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v57 , v253, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v58 , v253, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v58 , v253, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v59 , v253, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v59 , v253, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v60 , v253, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v60 , v253, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v61 , v253, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v61 , v253, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v62 , v253, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v62 , v253, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v63 , v253, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v63 , v253, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_fma_f32 v[192:193] , v[196:197], v[196:197], v[192:193]
    v_pk_fma_f32 v[194:195] , v[198:199], v[198:199], v[194:195]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v72 , v196, v197
    v_cvt_pk_bf16_f32 v73 , v198, v199
    v_cvt_pk_bf16_f32 v74 , v200, v201
    v_cvt_pk_bf16_f32 v75 , v202, v203
    v_cvt_pk_bf16_f32 v76 , v204, v205
    v_cvt_pk_bf16_f32 v77 , v206, v207
    v_cvt_pk_bf16_f32 v78 , v208, v209
    v_cvt_pk_bf16_f32 v79 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v72 , v233, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v72 , v233, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v73 , v233, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v73 , v233, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v74 , v233, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v74 , v233, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v75 , v233, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v75 , v233, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v76 , v233, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v76 , v233, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v77 , v233, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v77 , v233, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v78 , v233, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v78 , v233, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v79 , v233, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v79 , v233, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5105
    s_wait_dscnt 0x4
    v_fma_mix_f32_bf16 v196, v168 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v197, v168 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v198, v169 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v199, v169 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v200, v170 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v201, v170 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v202, v171 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v203, v171 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v204, v172 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v205, v172 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v206, v173 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v207, v173 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v208, v174 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v209, v174 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v210, v175 , v227 , 0 op_sel_hi:[1,0,1]
    v_fma_mix_f32_bf16 v211, v175 , v227 , 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v32 , v243, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v32 , v243, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v33 , v243, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v33 , v243, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[72:79] , v[120:127], v[200:207]
    s_set_vgpr_msb 0x5101
    v_fma_mix_f32_bf16 v200, v34 , v243, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v34 , v243, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v35 , v243, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v35 , v243, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[72:79] , v[136:143], v[208:215]
    s_set_vgpr_msb 0x5101
    v_fma_mix_f32_bf16 v204, v36 , v243, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v36 , v243, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v37 , v243, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v37 , v243, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x151
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[72:79] , v[128:135], v[200:207]
    s_set_vgpr_msb 0x5101
    v_fma_mix_f32_bf16 v208, v38 , v243, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v38 , v243, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v39 , v243, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v39 , v243, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x105
    ds_store_b128 v249 , v[72:75] offset:576
    ds_store_b128 v249 , v[76:79] offset:608
    s_set_vgpr_msb 0x501
    v_fma_mix_f32_bf16 v196, v40 , v247, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v40 , v247, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v41 , v247, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v41 , v247, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v42 , v247, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v42 , v247, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v43 , v247, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v43 , v247, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v44 , v247, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v44 , v247, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v45 , v247, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v45 , v247, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v46 , v247, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v46 , v247, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v47 , v247, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v47 , v247, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v48 , v251, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v48 , v251, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v49 , v251, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v49 , v251, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v50 , v251, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v50 , v251, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v51 , v251, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v51 , v251, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v52 , v251, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v52 , v251, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v53 , v251, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v53 , v251, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v54 , v251, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v54 , v251, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v55 , v251, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v55 , v251, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v196, v56 , v255, v196 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v197, v56 , v255, v197 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v198, v57 , v255, v198 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v199, v57 , v255, v199 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v200, v58 , v255, v200 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v201, v58 , v255, v201 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v202, v59 , v255, v202 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v203, v59 , v255, v203 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v204, v60 , v255, v204 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v205, v60 , v255, v205 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v206, v61 , v255, v206 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v207, v61 , v255, v207 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v208, v62 , v255, v208 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v209, v62 , v255, v209 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v210, v63 , v255, v210 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v211, v63 , v255, v211 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x150
    v_pk_fma_f32 v[192:193] , v[196:197], v[196:197], v[192:193]
    v_pk_fma_f32 v[194:195] , v[198:199], v[198:199], v[194:195]
    v_pk_fma_f32 v[192:193] , v[200:201], v[200:201], v[192:193]
    v_pk_fma_f32 v[194:195] , v[202:203], v[202:203], v[194:195]
    v_pk_fma_f32 v[192:193] , v[204:205], v[204:205], v[192:193]
    v_pk_fma_f32 v[194:195] , v[206:207], v[206:207], v[194:195]
    v_pk_fma_f32 v[192:193] , v[208:209], v[208:209], v[192:193]
    v_pk_fma_f32 v[194:195] , v[210:211], v[210:211], v[194:195]
    v_cvt_pk_bf16_f32 v88 , v196, v197
    v_cvt_pk_bf16_f32 v89 , v198, v199
    v_cvt_pk_bf16_f32 v90 , v200, v201
    v_cvt_pk_bf16_f32 v91 , v202, v203
    v_cvt_pk_bf16_f32 v92 , v204, v205
    v_cvt_pk_bf16_f32 v93 , v206, v207
    v_cvt_pk_bf16_f32 v94 , v208, v209
    v_cvt_pk_bf16_f32 v95 , v210, v211
    s_set_vgpr_msb 0x5051
    v_fma_mix_f32_bf16 v176 , v88 , v235, v176 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v177 , v88 , v235, v177 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v178 , v89 , v235, v178 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v179 , v89 , v235, v179 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v180 , v90 , v235, v180 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v181 , v90 , v235, v181 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v182 , v91 , v235, v182 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v183 , v91 , v235, v183 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v184 , v92 , v235, v184 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v185 , v92 , v235, v185 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v186 , v93 , v235, v186 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v187 , v93 , v235, v187 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v188 , v94 , v235, v188 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v189 , v94 , v235, v189 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v190 , v95 , v235, v190 op_sel_hi:[1,0,0]
    v_fma_mix_f32_bf16 v191 , v95 , v235, v191 op_sel:[1,0,0] op_sel_hi:[1,0,0]
    s_set_vgpr_msb 0x5155
    v_cvt_pk_bf16_f32 v168 , v176 , v177
    v_cvt_pk_bf16_f32 v169 , v178 , v179
    v_cvt_pk_bf16_f32 v170 , v180 , v181
    v_cvt_pk_bf16_f32 v171 , v182 , v183
    v_cvt_pk_bf16_f32 v172 , v184 , v185
    v_cvt_pk_bf16_f32 v173 , v186 , v187
    v_cvt_pk_bf16_f32 v174 , v188 , v189
    v_cvt_pk_bf16_f32 v175 , v190 , v191
    v_add_f32_e32 v192 , v192 , v193
    v_add_f32_e32 v194 , v194 , v195
    v_add_f32_e32 v192 , v192 , v194
    v_add_f32_e32 v253 , v253 , v192
    s_wait_dscnt 0x6
    s_set_vgpr_msb 0x5551
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[88:95] , v[168:175], v[200:207]
    v_wmma_f32_16x16x32_bf16 v[208:215] , v[88:95] , v[184:191], v[208:215]
    v_wmma_f32_16x16x32_bf16 v[200:207] , v[88:95] , v[176:183], v[200:207]
    s_set_vgpr_msb 0x5155
    ds_store_b128 v251 , v[88:91] offset:576
    ds_store_b128 v251 , v[92:95] offset:608
    s_wait_alu depctr_va_vdst(0) depctr_vm_vsrc(0)
    s_nop 0
    s_set_vgpr_msb 0
    s_set_vgpr_msb 0xc0
    v_mov_b32_e32 v52 , 0
    v_mov_b32_e32 v53 , 0
    v_mov_b32_e32 v54 , 0
    v_mov_b32_e32 v55 , 0
    s_set_vgpr_msb 0xc0c8
    v_and_b32_e32 v40 , 15, v212
    s_set_vgpr_msb 0xc8cc
    v_lshlrev_b32_e32 v40 , 2, v40
    s_set_vgpr_msb 0xccc8
    v_lshrrev_b32_e32 v41 , 4, v212
    s_set_vgpr_msb 0xc8cc
    v_lshlrev_b32_e32 v41 , 3, v41
    v_add_nc_u32_e32 v41 , s98, v41
    v_lshlrev_b32_e32 v41 , 7, v41
    s_set_vgpr_msb 0xcccf
    v_add_nc_u32_e32 v48 , v40 , v41
    v_add_nc_u32_e32 v48 , 0x32c00, v48
    s_set_vgpr_msb 0xcfcb
    v_lshlrev_b32_e32 v49 , 7, v213
    s_set_vgpr_msb 0xcbcf
    v_add_nc_u32_e32 v49 , 0x32c60, v49
    s_set_vgpr_msb 0xcfce
    v_cmp_lt_u32_e64 vcc_lo, v212 , 16
    v_cndmask_b32_e32 v49 , 0x80000, v49 , vcc_lo
    v_add_nc_u32_e32 v56 , 64, v48
    s_set_vgpr_msb 0xceca
    v_and_b32_e32 v41 , 8, v212
    s_set_vgpr_msb 0xcacb
    v_cmp_eq_u32_e64 vcc_lo, v41 , 0
    s_set_vgpr_msb 0xcbcf
    v_cndmask_b32_e32 v56 , 0x80000, v56 , vcc_lo
    s_lshl_b32 s50, s98, 7
    s_set_vgpr_msb 0xcfcb
    v_lshlrev_b32_e32 v51 , 4, v212
    s_set_vgpr_msb 0xcbcf
    v_add_nc_u32_e32 v51 , s50, v51
    v_add_nc_u32_e32 v50 , 0x32c00, v51
    s_set_vgpr_msb 0xcf55
    v_fma_mix_f32_bf16 v196 , v160 , v160 , 0 op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v197 , v160 , v160 , 0 op_sel:[1,1,0] op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v198 , v161 , v161 , 0 op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v199 , v161 , v161 , 0 op_sel:[1,1,0] op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v196 , v162 , v162 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v162 , v162 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v198 , v163 , v163 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v163 , v163 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v196 , v164 , v164 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v164 , v164 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    s_wait_dscnt 0x0
    s_barrier_signal -1
    v_fma_mix_f32_bf16 v198 , v165 , v165 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v165 , v165 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v196 , v166 , v166 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v166 , v166 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v198 , v167 , v167 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v167 , v167 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_add_f32_e32 v196 , v196 , v197
    v_add_f32_e32 v198 , v198 , v199
    v_add_f32_e32 v196 , v196 , v198
    v_add_f32_e32 v254 , v254 , v196
    v_fma_mix_f32_bf16 v196 , v168 , v168 , 0 op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v197 , v168 , v168 , 0 op_sel:[1,1,0] op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v198 , v169 , v169 , 0 op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v199 , v169 , v169 , 0 op_sel:[1,1,0] op_sel_hi:[1,1,1]
    v_fma_mix_f32_bf16 v196 , v170 , v170 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v170 , v170 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v198 , v171 , v171 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v171 , v171 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v196 , v172 , v172 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v172 , v172 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v198 , v173 , v173 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v173 , v173 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v196 , v174 , v174 , v196 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v197 , v174 , v174 , v197 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v198 , v175 , v175 , v198 op_sel_hi:[1,1,0]
    v_fma_mix_f32_bf16 v199 , v175 , v175 , v199 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    v_add_f32_e32 v196 , v196 , v197
    v_add_f32_e32 v198 , v198 , v199
    v_add_f32_e32 v196 , v196 , v198
    v_add_f32_e32 v254 , v254 , v196
    s_barrier_wait 0xffff
    s_wait_alu depctr_vm_vsrc(0)
    s_set_vgpr_msb 0x55d5
    v_mov_b32_dpp v40 , v208 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41 , v209 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42 , v210 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43 , v211 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v44 , v212 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v45 , v213 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v46 , v214 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v47 , v215 row_xmask:8 row_mask:0xf bank_mask:0xf
    s_set_vgpr_msb 0xd55d
    v_add_f32_e32 v208 , v208 , v40
    v_add_f32_e32 v209 , v209 , v41
    v_add_f32_e32 v210 , v210 , v42
    v_add_f32_e32 v211 , v211 , v43
    v_add_f32_e32 v212 , v212 , v44
    v_add_f32_e32 v213 , v213 , v45
    v_add_f32_e32 v214 , v214 , v46
    v_add_f32_e32 v215 , v215 , v47
    s_mov_b32 s50, 0x76543210
    s_mov_b32 s51, 0xfedcba98
    s_set_vgpr_msb 0x5ddd
    v_permlanex16_b32 v40 , v253 , s50, s51
    v_permlanex16_b32 v41 , v254 , s50, s51
    s_set_vgpr_msb 0xdd5d
    v_add_f32_e32 v253 , v253 , v40
    v_add_f32_e32 v254 , v254 , v41
    s_set_vgpr_msb 0x5ddd
    v_mov_b32_e32 v138 , v254
    s_set_vgpr_msb 0xdd99
    v_add_nc_u32_e32 v219 , -16, v212
    v_add_nc_u32_e32 v220 , 0xffffffec, v212
    v_lshlrev_b32_e32 v219 , 2, v219
    v_lshlrev_b32_e32 v220 , 2, v220
    v_lshlrev_b32_e32 v221 , 2, v208
    s_set_vgpr_msb 0x9997
    ds_store_b32 v48 , v200
    ds_store_b32 v48 , v201 offset:128
    ds_store_b32 v48 , v202 offset:256
    ds_store_b32 v48 , v203 offset:384
    ds_store_b32 v48 , v204 offset:512
    ds_store_b32 v48 , v205 offset:640
    ds_store_b32 v48 , v206 offset:768
    ds_store_b32 v48 , v207 offset:896
    s_wait_alu depctr_va_vdst(5)
    ds_store_b32 v56 , v208
    ds_store_b32 v56 , v209 offset:128
    ds_store_b32 v56 , v210 offset:256
    ds_store_b32 v56 , v211 offset:384
    ds_store_b32 v56 , v212 offset:512
    ds_store_b32 v56 , v213 offset:640
    ds_store_b32 v56 , v214 offset:768
    ds_store_b32 v56 , v215 offset:896
    ds_store_b32 v49 , v253
    ds_store_b32 v49 , v254 offset:4
    s_set_vgpr_msb 0x979f
    ds_store_b64 v49 , v[52:53] offset:8
    ds_store_b128 v49 , v[52:55] offset:16
    s_set_vgpr_msb 0x9f9a
    ds_store_b32 v253 , v253
    ds_load_b32 v255 , v254
    s_set_vgpr_msb 0x9a9f
    s_min_u32 s50, s42, s98
    s_sub_co_u32 s50, s42, s50
    s_min_u32 s50, s50, 16
    s_lshl_b32 s46, s50, 2
    s_mov_b64 s[60:61], s[32:33]
    s_mul_i32 s44, s14, 0x800
    s_mul_hi_u32 s45, s14, 0x800
    s_add_co_u32 s60, s60, s44
    s_add_co_ci_u32 s61, s61, s45
    s_lshr_b32 s47, s14, 6
    s_mul_i32 s47, s47, s98
    s_mul_i32 s44, s47, 64
    s_mul_hi_u32 s45, s47, 64
    s_add_co_u32 s60, s60, s44
    s_add_co_ci_u32 s61, s61, s45
    s_and_b32 s47, s14, 63
    s_min_u32 s47, s47, s98
    s_mul_i32 s44, s47, 64
    s_mul_hi_u32 s45, s47, 64
    s_add_co_u32 s60, s60, s44
    s_add_co_ci_u32 s61, s61, s45
    s_mul_i32 s44, s40, 16
    s_mul_hi_u32 s45, s40, 16
    s_add_co_u32 s60, s60, s44
    s_add_co_ci_u32 s61, s61, s45
    s_mul_i32 s44, s46, s41
    s_add_co_u32 s56, s60, s44
    s_add_co_ci_u32 s57, s61, 0
    s_and_b32 s57, s57, 0x1ffffff
    s_lshl_b32 s58, s46, 25
    s_or_b32 s57, s57, s58
    s_lshr_b32 s58, s46, 7
    s_mov_b32 s59, 0x4000
    s_set_vgpr_msb 0x9fdf
    buffer_store_b32 v138 , v136 , s[56:59], null offen scope:SCOPE_SE
    s_mov_b64 s[64:65], s[32:33]
    s_mul_i32 s44, s40, 0x80
    s_mul_hi_u32 s45, s40, 0x80
    s_add_co_u32 s64, s64, s44
    s_add_co_ci_u32 s65, s65, s45
    s_mov_b32 s46, s14
    s_mov_b32 s47, 0
    s_lshl_b64 s[46:47], s[46:47], 7
    s_mov_b64 s[52:53], s[64:65]
    s_mul_i32 s44, s14, s41
    s_mul_hi_u32 s45, s14, s41
    s_lshl_b64 s[44:45], s[44:45], 7
    s_add_co_u32 s64, s64, s44
    s_add_co_ci_u32 s65, s65, s45
    s_mov_b64 s[48:49], s[64:65]
    s_wait_dscnt 0x0
    ds_load_b128 v[0:3] , v50
    ds_load_b128 v[4:7] , v50 offset:512
    ds_load_b128 v[8:11] , v50 offset:1024
    ds_load_b128 v[12:15] , v50 offset:1536
    s_lshl_b32 s44, s42, 7
    s_and_b32 s49, s49, 0x1ffffff
    s_lshl_b32 s50, s44, 25
    s_or_b32 s49, s49, s50
    s_lshr_b32 s50, s44, 7
    s_mov_b32 s51, 0x4000
    s_set_vgpr_msb 0xdf97
    v_lshlrev_b32_e32 v80 , 16, v96
    v_and_b32_e32 v81 , 0xffff0000, v96
    v_lshlrev_b32_e32 v82 , 16, v97
    v_and_b32_e32 v83 , 0xffff0000, v97
    v_lshlrev_b32_e32 v84 , 16, v98
    v_and_b32_e32 v85 , 0xffff0000, v98
    v_lshlrev_b32_e32 v86 , 16, v99
    v_and_b32_e32 v87 , 0xffff0000, v99
    v_lshlrev_b32_e32 v88 , 16, v100
    v_and_b32_e32 v89 , 0xffff0000, v100
    v_lshlrev_b32_e32 v90 , 16, v101
    v_and_b32_e32 v91 , 0xffff0000, v101
    v_lshlrev_b32_e32 v92 , 16, v102
    v_and_b32_e32 v93 , 0xffff0000, v102
    v_lshlrev_b32_e32 v94 , 16, v103
    v_and_b32_e32 v95 , 0xffff0000, v103
    s_set_vgpr_msb 0x979b
    v_lshlrev_b32_e32 v96 , 16, v0
    v_and_b32_e32 v97 , 0xffff0000, v0
    v_lshlrev_b32_e32 v98 , 16, v1
    v_and_b32_e32 v99 , 0xffff0000, v1
    v_lshlrev_b32_e32 v100 , 16, v2
    v_and_b32_e32 v101 , 0xffff0000, v2
    v_lshlrev_b32_e32 v102 , 16, v3
    v_and_b32_e32 v103 , 0xffff0000, v3
    v_lshlrev_b32_e32 v104 , 16, v4
    v_and_b32_e32 v105 , 0xffff0000, v4
    v_lshlrev_b32_e32 v106 , 16, v5
    v_and_b32_e32 v107 , 0xffff0000, v5
    v_lshlrev_b32_e32 v108 , 16, v6
    v_and_b32_e32 v109 , 0xffff0000, v6
    v_lshlrev_b32_e32 v110 , 16, v7
    v_and_b32_e32 v111 , 0xffff0000, v7
    s_wait_dscnt 0x0
    s_set_vgpr_msb 0x9bdb
    buffer_store_b128 v[0:3] , v51 , s[48:51], null offen scope:SCOPE_SE
    buffer_store_b128 v[4:7] , v51 , s[48:51], null offen offset:512 scope:SCOPE_SE
    buffer_store_b128 v[8:11] , v51 , s[48:51], null offen offset:1024 scope:SCOPE_SE
    buffer_store_b128 v[12:15] , v51 , s[48:51], null offen offset:1536 scope:SCOPE_SE
    s_add_co_u32 s66, s64, s46
    s_add_co_ci_u32 s67, s65, s47
    s_cmp_eq_u32 s41, 15
    s_cselect_b64 s[66:67], s[52:53], s[66:67]
    s_add_co_u32 s68, s66, s46
    s_add_co_ci_u32 s69, s67, s47
    s_cmp_eq_u32 s41, 14
    s_cselect_b64 s[68:69], s[52:53], s[68:69]
    s_add_co_u32 s70, s68, s46
    s_add_co_ci_u32 s71, s69, s47
    s_cmp_eq_u32 s41, 13
    s_cselect_b64 s[70:71], s[52:53], s[70:71]
    s_add_co_u32 s72, s70, s46
    s_add_co_ci_u32 s73, s71, s47
    s_cmp_eq_u32 s41, 12
    s_cselect_b64 s[72:73], s[52:53], s[72:73]
    s_add_co_u32 s74, s72, s46
    s_add_co_ci_u32 s75, s73, s47
    s_cmp_eq_u32 s41, 11
    s_cselect_b64 s[74:75], s[52:53], s[74:75]
    s_add_co_u32 s76, s74, s46
    s_add_co_ci_u32 s77, s75, s47
    s_cmp_eq_u32 s41, 10
    s_cselect_b64 s[76:77], s[52:53], s[76:77]
    s_add_co_u32 s78, s76, s46
    s_add_co_ci_u32 s79, s77, s47
    s_cmp_eq_u32 s41, 9
    s_cselect_b64 s[78:79], s[52:53], s[78:79]
    s_add_co_u32 s80, s78, s46
    s_add_co_ci_u32 s81, s79, s47
    s_cmp_eq_u32 s41, 8
    s_cselect_b64 s[80:81], s[52:53], s[80:81]
    s_add_co_u32 s82, s80, s46
    s_add_co_ci_u32 s83, s81, s47
    s_cmp_eq_u32 s41, 7
    s_cselect_b64 s[82:83], s[52:53], s[82:83]
    s_add_co_u32 s84, s82, s46
    s_add_co_ci_u32 s85, s83, s47
    s_cmp_eq_u32 s41, 6
    s_cselect_b64 s[84:85], s[52:53], s[84:85]
    s_add_co_u32 s86, s84, s46
    s_add_co_ci_u32 s87, s85, s47
    s_cmp_eq_u32 s41, 5
    s_cselect_b64 s[86:87], s[52:53], s[86:87]
    s_add_co_u32 s88, s86, s46
    s_add_co_ci_u32 s89, s87, s47
    s_cmp_eq_u32 s41, 4
    s_cselect_b64 s[88:89], s[52:53], s[88:89]
    s_add_co_u32 s90, s88, s46
    s_add_co_ci_u32 s91, s89, s47
    s_cmp_eq_u32 s41, 3
    s_cselect_b64 s[90:91], s[52:53], s[90:91]
    s_add_co_u32 s92, s90, s46
    s_add_co_ci_u32 s93, s91, s47
    s_cmp_eq_u32 s41, 2
    s_cselect_b64 s[92:93], s[52:53], s[92:93]
    s_add_co_u32 s94, s92, s46
    s_add_co_ci_u32 s95, s93, s47
    s_cmp_eq_u32 s41, 1
    s_cselect_b64 s[94:95], s[52:53], s[94:95]
    s_min_u32 s50, s42, s98
    s_sub_co_u32 s50, s42, s50
    s_min_u32 s50, s50, 16
    s_lshl_b32 s46, s50, 2
    s_set_vgpr_msb 0xdbdf
    v_add_nc_u32_e32 v120 , 0, v135
    v_add_nc_u32_e32 v121 , 2, v135
    v_add_nc_u32_e32 v122 , 4, v135
    v_add_nc_u32_e32 v123 , 6, v135
    v_add_nc_u32_e32 v124 , 8, v135
    v_add_nc_u32_e32 v125 , 10, v135
    v_add_nc_u32_e32 v126 , 12, v135
    v_add_nc_u32_e32 v127 , 14, v135
    v_and_b32_e32 v120 , 15, v120
    v_and_b32_e32 v121 , 15, v121
    v_and_b32_e32 v122 , 15, v122
    v_and_b32_e32 v123 , 15, v123
    v_and_b32_e32 v124 , 15, v124
    v_and_b32_e32 v125 , 15, v125
    v_and_b32_e32 v126 , 15, v126
    v_and_b32_e32 v127 , 15, v127
    v_mul_lo_u32 v120 , s46, v120
    v_mul_lo_u32 v121 , s46, v121
    v_mul_lo_u32 v122 , s46, v122
    v_mul_lo_u32 v123 , s46, v123
    v_mul_lo_u32 v124 , s46, v124
    v_mul_lo_u32 v125 , s46, v125
    v_mul_lo_u32 v126 , s46, v126
    v_mul_lo_u32 v127 , s46, v127
    v_add_nc_u32_e32 v120 , v120 , v137
    v_add_nc_u32_e32 v121 , v121 , v137
    v_add_nc_u32_e32 v122 , v122 , v137
    v_add_nc_u32_e32 v123 , v123 , v137
    v_add_nc_u32_e32 v124 , v124 , v137
    v_add_nc_u32_e32 v125 , v125 , v137
    v_add_nc_u32_e32 v126 , v126 , v137
    v_add_nc_u32_e32 v127 , v127 , v137
    v_cmp_lt_u32_e64 vcc_lo, v137 , s46
    v_cndmask_b32_e32 v120 , -4, v120 , vcc_lo
    v_cndmask_b32_e32 v121 , -4, v121 , vcc_lo
    v_cndmask_b32_e32 v122 , -4, v122 , vcc_lo
    v_cndmask_b32_e32 v123 , -4, v123 , vcc_lo
    v_cndmask_b32_e32 v124 , -4, v124 , vcc_lo
    v_cndmask_b32_e32 v125 , -4, v125 , vcc_lo
    v_cndmask_b32_e32 v126 , -4, v126 , vcc_lo
    v_cndmask_b32_e32 v127 , -4, v127 , vcc_lo
    s_add_co_u32 s101, s98, s41
    s_lshl_b32 s50, s101, 7
    s_set_vgpr_msb 0xdfdb
    v_add_nc_u32_e32 v60 , s50, v210
    v_lshrrev_b32_e32 v104 , 4, v212
    v_and_b32_e32 v105 , 15, v212
    v_and_b32_e32 v106 , 7, v212
    v_and_b32_e32 v107 , 8, v212
    s_set_vgpr_msb 0xdbdf
    v_add_nc_u32_e32 v104 , s98, v104
    v_lshlrev_b32_e32 v105 , 4, v105
    v_lshlrev_b32_e32 v106 , 4, v106
    v_lshrrev_b32_e32 v107 , 3, v107
    v_mul_lo_u32 v108 , 0x2800, v104
    v_mul_lo_u32 v109 , 0x90, v104
    v_mul_lo_u32 v110 , 0x2404, v107
    v_mul_lo_u32 v107 , 0x2400, v107
    v_add_nc_u32_e32 v106 , v106 , v107
    v_add_nc_u32_e32 v110 , v109 , v110
    v_add_nc_u32_e32 v105 , 0, v105
    v_add_nc_u32_e32 v106 , 0x32900, v106
    v_add_nc_u32_e32 v64 , v108 , v105
    v_add_nc_u32_e32 v84 , v109 , v106
    v_add_nc_u32_e32 v142 , 0x32980, v110
    v_add_nc_u32_e32 v65 , 0x5000, v64
    v_add_nc_u32_e32 v85 , 0x120, v84
    v_add_nc_u32_e32 v66 , 0xa000, v64
    v_add_nc_u32_e32 v86 , 0x240, v84
    v_add_nc_u32_e32 v67 , 0xf000, v64
    v_add_nc_u32_e32 v87 , 0x360, v84
    v_add_nc_u32_e32 v68 , 0x14000, v64
    v_add_nc_u32_e32 v88 , 0x480, v84
    v_add_nc_u32_e32 v69 , 0x19000, v64
    v_add_nc_u32_e32 v89 , 0x5a0, v84
    v_add_nc_u32_e32 v70 , 0x1e000, v64
    v_add_nc_u32_e32 v90 , 0x6c0, v84
    v_add_nc_u32_e32 v71 , 0x23000, v64
    v_add_nc_u32_e32 v91 , 0x7e0, v84
    v_lshrrev_b32_e32 v139 , 1, v64
    s_set_vgpr_msb 0xdfdb
    v_lshrrev_b32_e32 v104 , 4, v212
    v_and_b32_e32 v105 , 15, v212
    v_and_b32_e32 v106 , 7, v212
    v_and_b32_e32 v107 , 8, v212
    s_set_vgpr_msb 0xdbdf
    v_add_nc_u32_e32 v104 , s98, v104
    v_lshlrev_b32_e32 v105 , 4, v105
    v_lshlrev_b32_e32 v106 , 4, v106
    v_lshrrev_b32_e32 v107 , 3, v107
    v_mul_lo_u32 v108 , 0x2800, v104
    v_mul_lo_u32 v109 , 0x90, v104
    v_mul_lo_u32 v110 , 0xffffb7f8, v107
    v_mul_lo_u32 v107 , 0xffffb800, v107
    v_add_nc_u32_e32 v106 , v106 , v107
    v_add_nc_u32_e32 v110 , v109 , v110
    v_add_nc_u32_e32 v105 , 0x100, v105
    v_add_nc_u32_e32 v106 , 0x37100, v106
    v_add_nc_u32_e32 v72 , v108 , v105
    v_add_nc_u32_e32 v92 , v109 , v106
    v_add_nc_u32_e32 v143 , 0x37188, v110
    v_add_nc_u32_e32 v73 , 0x5000, v72
    v_add_nc_u32_e32 v93 , 0x120, v92
    v_add_nc_u32_e32 v74 , 0xa000, v72
    v_add_nc_u32_e32 v94 , 0x240, v92
    v_add_nc_u32_e32 v75 , 0xf000, v72
    v_add_nc_u32_e32 v95 , 0x360, v92
    v_add_nc_u32_e32 v76 , 0x14000, v72
    v_add_nc_u32_e32 v96 , 0x480, v92
    v_add_nc_u32_e32 v77 , 0x19000, v72
    v_add_nc_u32_e32 v97 , 0x5a0, v92
    v_add_nc_u32_e32 v78 , 0x1e000, v72
    v_add_nc_u32_e32 v98 , 0x6c0, v92
    v_add_nc_u32_e32 v79 , 0x23000, v72
    v_add_nc_u32_e32 v99 , 0x7e0, v92
    v_lshrrev_b32_e32 v140 , 1, v72
    s_set_vgpr_msb 0xdfdb
    v_lshrrev_b32_e32 v104 , 3, v212
    v_and_b32_e32 v105 , 7, v212
    v_and_b32_e32 v106 , 7, v212
    v_and_b32_e32 v107 , 8, v212
    s_set_vgpr_msb 0xdbdf
    v_add_nc_u32_e32 v104 , s98, v104
    v_lshlrev_b32_e32 v105 , 4, v105
    v_lshlrev_b32_e32 v106 , 4, v106
    v_lshrrev_b32_e32 v107 , 3, v107
    v_mul_lo_u32 v108 , 0x2800, v104
    v_mul_lo_u32 v109 , 0x90, v104
    v_mov_b32_e32 v110 , v109
    v_add_nc_u32_e32 v105 , 0x200, v105
    v_add_nc_u32_e32 v106 , 0x34d00, v106
    v_add_nc_u32_e32 v80 , v108 , v105
    v_add_nc_u32_e32 v100 , v109 , v106
    v_add_nc_u32_e32 v144 , 0x34d84, v110
    v_add_nc_u32_e32 v81 , 0xa000, v80
    v_add_nc_u32_e32 v101 , 0x240, v100
    v_add_nc_u32_e32 v82 , 0x14000, v80
    v_add_nc_u32_e32 v102 , 0x480, v100
    v_add_nc_u32_e32 v83 , 0x1e000, v80
    v_add_nc_u32_e32 v103 , 0x6c0, v100
    v_lshrrev_b32_e32 v141 , 1, v80
    s_set_vgpr_msb 0xdfdb
    v_mul_lo_u32 v145 , 0xa0, v212
    v_and_b32_e32 v147 , 4, v212
    s_set_vgpr_msb 0xdbdf
    v_lshlrev_b32_e32 v147 , 1, v147
    v_sub_nc_u32_e32 v147 , 23, v147
    s_set_vgpr_msb 0xdfde
    v_cmp_lt_u32_e64 vcc_lo, v212 , 16
    s_set_vgpr_msb 0xdeda
    v_cndmask_b32_e32 v146 , 0x80000, v122 , vcc_lo
    s_cmp_eq_u32 s103, 0
    s_cbranch_scc1 39
    v_cmp_lt_u32_e64 vcc_lo, v213, s103
    s_set_vgpr_msb 0xda5a
    v_mov_b32_e32 v200 , 0
    v_mov_b32_e32 v201 , 0
    v_mov_b32_e32 v202 , 0
    v_mov_b32_e32 v203 , 0
    v_mov_b32_e32 v204 , 0
    v_mov_b32_e32 v205 , 0
    v_mov_b32_e32 v206 , 0
    v_mov_b32_e32 v207 , 0
    v_mov_b32_e32 v208 , 0
    v_mov_b32_e32 v209 , 0
    v_mov_b32_e32 v210 , 0
    v_mov_b32_e32 v211 , 0
    v_mov_b32_e32 v212 , 0
    v_mov_b32_e32 v213 , 0
    v_mov_b32_e32 v214 , 0
    v_mov_b32_e32 v215 , 0
    v_mov_b32_e32 v253 , 0
    v_mov_b32_e32 v254 , 0
    s_wait_alu depctr_va_vcc(0)
    s_set_vgpr_msb 0x5a56
    v_cndmask_b32_e32 v216 , 0x80000, v216 , vcc_lo
    v_cndmask_b32_e32 v248 , 0x80000, v248 , vcc_lo
    v_cndmask_b32_e32 v217 , 0x80000, v217 , vcc_lo
    v_cndmask_b32_e32 v249 , 0x80000, v249 , vcc_lo
    v_cndmask_b32_e32 v218 , 0x80000, v218 , vcc_lo
    v_cndmask_b32_e32 v250 , 0x80000, v250 , vcc_lo
    v_cndmask_b32_e32 v219 , 0x80000, v219 , vcc_lo
    v_cndmask_b32_e32 v251 , 0x80000, v251 , vcc_lo
    s_mov_b64 s[54:55], s[16:17]
    s_mul_i32 s44, s40, 0xa000
    s_mul_hi_u32 s45, s40, 0xa000
    s_add_co_u32 s54, s54, s44
    s_add_co_ci_u32 s55, s55, s45
    s_add_co_u32 s54, s54, s43
    s_add_co_ci_u32 s55, s55, 0
    s_mul_i32 s44, s96, 0x2800
    s_mul_hi_u32 s45, s96, 0x2800
    s_add_co_u32 s54, s54, s44
    s_add_co_ci_u32 s55, s55, s45
    s_and_b32 s55, s55, 0x1ffffff
    s_or_b32 s55, s55, 0x80000000
    s_mov_b32 s52, 1
    s_mov_b32 s53, s100
    s_add_co_u32 s53, s53, 0x200
    s_add_co_u32 s54, s54, 0x200
    s_add_co_ci_u32 s55, s55, 0
    s_mov_b32 s56, 0x90000
    s_mov_b32 s57, 0x400000
    s_mov_b32 s58, 0x10000
    s_mov_b32 s59, 0x400000
    s_mov_b32 s60, 1
    s_mov_b32 s61, 0x5000
    s_mov_b32 s62, 0
    s_mov_b32 s63, 0
    s_mov_b32 s44, 0
    s_mov_b32 s45, 0x148
    s_mov_b32 s46, 0x5000
    s_sub_co_u32 s47, s42, 1
    s_lshl_b32 s47, s47, 16
    s_nop 0
    s_set_vgpr_msb 0
    s_wait_storecnt 0x0
    s_wait_alu depctr_vm_vsrc(0)
    s_barrier_signal -1
    s_barrier_wait 0xffff
    s_cmp_eq_u32 s96, 0
    s_cbranch_scc0 1
    s_barrier_signal -3
    s_barrier_wait 0xfffd
    tensor_store_from_lds s[52:55], s[56:63], s[44:47], s[60:63] th:TH_STORE_NT_WB
    s_cmp_eq_u32 s103, 0
    s_cbranch_scc1 48
    s_mov_b64 s[54:55], s[2:3]
    s_mov_b32 s52, 1
    s_mov_b32 s53, s100
    s_mov_b32 s57, 0x800000
    s_bitcmp1_b32 s2, 7
    s_cmov_b32 s57, 0x400000
    s_mov_b32 s59, s57
    s_mov_b32 s44, 0
    s_mov_b32 s45, 0x148
    s_mov_b32 s46, 0x5000
    s_sub_co_u32 s47, s103, 1
    s_lshl_b32 s47, s47, 16
    s_bitcmp1_b32 s2, 7
    s_cbranch_scc1 2
    s_wait_tensorcnt 0x1
    s_branch 1
    s_wait_tensorcnt 0x2
    tensor_load_to_lds s[52:55], s[56:63], s[44:47], s[60:63]
    s_mov_b64 s[54:55], s[2:3]
    s_mov_b32 s52, 1
    s_mov_b32 s53, s100
    s_mov_b32 s57, 0x100
    s_bitcmp1_b32 s2, 7
    s_cmov_b32 s57, 0x80
    s_add_co_u32 s53, s53, s57
    s_add_co_u32 s54, s54, s57
    s_add_co_ci_u32 s55, s55, 0
    s_mov_b32 s57, 0x800000
    s_mov_b32 s59, s57
    s_mov_b32 s44, 0
    s_mov_b32 s45, 0x148
    s_mov_b32 s46, 0x5000
    s_sub_co_u32 s47, s103, 1
    s_lshl_b32 s47, s47, 16
    tensor_load_to_lds s[52:55], s[56:63], s[44:47], s[60:63]
    s_cmp_lt_u32 s101, s42
    s_cbranch_scc0 68
    s_mov_b32 s54, s42
    s_mov_b32 s55, 0x4000
    s_mov_b64 s[52:53], s[64:65]
    s_set_vgpr_msb 0xc3
    buffer_load_b32 v0 , v60 , s[52:55], null offen scope:SCOPE_SE
    s_mov_b64 s[52:53], s[66:67]
    buffer_load_b32 v1 , v60 , s[52:55], null offen scope:SCOPE_SE
    s_mov_b64 s[52:53], s[68:69]
    buffer_load_b32 v2 , v60 , s[52:55], null offen scope:SCOPE_SE
    s_mov_b64 s[52:53], s[70:71]
    buffer_load_b32 v3 , v60 , s[52:55], null offen scope:SCOPE_SE
    s_mov_b64 s[52:53], s[72:73]
    buffer_load_b32 v4 , v60 , s[52:55], null offen scope:SCOPE_SE
    s_mov_b64 s[52:53], s[74:75]
    buffer_load_b32 v5 , v60 , s[52:55], null offen scope:SCOPE_SE
    s_mov_b64 s[52:53], s[76:77]
    buffer_load_b32 v6 , v60 , s[52:55], null offen scope:SCOPE_SE
    s_mov_b64 s[52:53], s[78:79]
    buffer_load_b32 v7 , v60 , s[52:55], null offen scope:SCOPE_SE
    s_mov_b64 s[52:53], s[80:81]
    buffer_load_b32 v8 , v60 , s[52:55], null offen scope:SCOPE_SE
    s_mov_b64 s[52:53], s[82:83]
    buffer_load_b32 v9 , v60 , s[52:55], null offen scope:SCOPE_SE
    s_mov_b64 s[52:53], s[84:85]
    buffer_load_b32 v10 , v60 , s[52:55], null offen scope:SCOPE_SE
    s_mov_b64 s[52:53], s[86:87]
    buffer_load_b32 v11 , v60 , s[52:55], null offen scope:SCOPE_SE
    s_mov_b64 s[52:53], s[88:89]
    buffer_load_b32 v12 , v60 , s[52:55], null offen scope:SCOPE_SE
    s_mov_b64 s[52:53], s[90:91]
    buffer_load_b32 v13 , v60 , s[52:55], null offen scope:SCOPE_SE
    s_mov_b64 s[52:53], s[92:93]
    buffer_load_b32 v14 , v60 , s[52:55], null offen scope:SCOPE_SE
    s_mov_b64 s[52:53], s[94:95]
    buffer_load_b32 v15 , v60 , s[52:55], null offen scope:SCOPE_SE
    s_nop 0
    s_set_vgpr_msb 0
    s_load_b128 s[84:87], s[0:1], 0xa8
    s_min_u32 s50, s42, s98
    s_sub_co_u32 s50, s42, s50
    s_min_u32 s50, s50, 16
    s_lshl_b32 s46, s50, 2
    s_mov_b64 s[60:61], s[32:33]
    s_mul_i32 s44, s14, 0x800
    s_mul_hi_u32 s45, s14, 0x800
    s_add_co_u32 s60, s60, s44
    s_add_co_ci_u32 s61, s61, s45
    s_lshr_b32 s47, s14, 6
    s_mul_i32 s47, s47, s98
    s_mul_i32 s44, s47, 64
    s_mul_hi_u32 s45, s47, 64
    s_add_co_u32 s60, s60, s44
    s_add_co_ci_u32 s61, s61, s45
    s_and_b32 s47, s14, 63
    s_min_u32 s47, s47, s98
    s_mul_i32 s44, s47, 64
    s_mul_hi_u32 s45, s47, 64
    s_add_co_u32 s60, s60, s44
    s_add_co_ci_u32 s61, s61, s45
    s_mul_i32 s44, s40, 16
    s_mul_hi_u32 s45, s40, 16
    s_add_co_u32 s60, s60, s44
    s_add_co_ci_u32 s61, s61, s45
    s_mov_b64 s[56:57], s[60:61]
    s_lshl_b32 s44, s46, 4
    s_and_b32 s57, s57, 0x1ffffff
    s_lshl_b32 s58, s44, 25
    s_or_b32 s57, s57, s58
    s_lshr_b32 s58, s44, 7
    s_mov_b32 s59, 0x4000
    s_set_vgpr_msb 0xc3
    buffer_load_b32 v112 , v120 , s[56:59], null offen scope:SCOPE_SE
    buffer_load_b32 v113 , v121 , s[56:59], null offen scope:SCOPE_SE
    buffer_load_b32 v116 , v124 , s[56:59], null offen scope:SCOPE_SE
    buffer_load_b32 v117 , v125 , s[56:59], null offen scope:SCOPE_SE
    buffer_load_b32 v114 , v122 , s[56:59], null offen scope:SCOPE_SE
    buffer_load_b32 v115 , v123 , s[56:59], null offen scope:SCOPE_SE
    buffer_load_b32 v118 , v126 , s[56:59], null offen scope:SCOPE_SE
    buffer_load_b32 v119 , v127 , s[56:59], null offen scope:SCOPE_SE
    s_mov_b32 s76, 0x76543210
    s_mov_b32 s77, 0xfedcba98
    s_cmp_lt_u32 s101, s42
    s_cbranch_scc0 42
    s_cmp_eq_u32 s103, 0
    s_cbranch_scc1 40
    s_add_co_u32 s50, s40, s101
    s_mov_b64 s[64:65], s[24:25]
    s_mul_i32 s44, s50, 16
    s_mul_hi_u32 s45, s50, 16
    s_add_co_u32 s64, s64, s44
    s_add_co_ci_u32 s65, s65, s45
    s_mov_b32 s44, 16
    s_and_b32 s65, s65, 0x1ffffff
    s_lshl_b32 s66, s44, 25
    s_or_b32 s65, s65, s66
    s_lshr_b32 s66, s44, 7
    s_mov_b32 s67, 0x4000
    s_mov_b64 s[68:69], s[18:19]
    s_mul_i32 s44, s50, 16
    s_mul_hi_u32 s45, s50, 16
    s_add_co_u32 s68, s68, s44
    s_add_co_ci_u32 s69, s69, s45
    s_mov_b32 s44, 16
    s_and_b32 s69, s69, 0x1ffffff
    s_lshl_b32 s70, s44, 25
    s_or_b32 s69, s69, s70
    s_lshr_b32 s70, s44, 7
    s_mov_b32 s71, 0x4000
    s_mov_b64 s[72:73], s[20:21]
    s_mul_i32 s44, s50, 64
    s_mul_hi_u32 s45, s50, 64
    s_add_co_u32 s72, s72, s44
    s_add_co_ci_u32 s73, s73, s45
    s_mov_b32 s44, 64
    s_and_b32 s73, s73, 0x1ffffff
    s_lshl_b32 s74, s44, 25
    s_or_b32 s73, s73, s74
    s_lshr_b32 s74, s44, 7
    s_mov_b32 s75, 0x4000
    s_mov_b64 s[88:89], s[22:23]
    s_mul_i32 s44, s40, 0x2800
    s_mul_hi_u32 s45, s40, 0x2800
    s_add_co_u32 s88, s88, s44
    s_add_co_ci_u32 s89, s89, s45
    s_add_co_u32 s88, s88, s43
    s_add_co_ci_u32 s89, s89, 0
    s_mul_i32 s44, s42, 0x2800
    s_sub_co_u32 s44, s44, s43
    s_and_b32 s89, s89, 0x1ffffff
    s_lshl_b32 s90, s44, 25
    s_or_b32 s89, s89, s90
    s_lshr_b32 s90, s44, 7
    s_mov_b32 s91, 0x4000
    s_nop 0
    s_set_vgpr_msb 0
    s_cmp_lt_u32 s101, s42
    s_cbranch_scc0 136
    s_wait_loadcnt 0xe
    s_set_vgpr_msb 0xcf
    v_pk_add_f32 v[32:33] , v[0:1] , v[8:9]
    s_wait_loadcnt 0xc
    v_pk_add_f32 v[34:35] , v[2:3] , v[10:11]
    s_wait_loadcnt 0xa
    v_pk_add_f32 v[36:37] , v[4:5] , v[12:13]
    s_wait_loadcnt 0x8
    v_pk_add_f32 v[38:39] , v[6:7] , v[14:15]
    v_pk_add_f32 v[32:33] , v[32:33] , v[36:37]
    v_pk_add_f32 v[34:35] , v[34:35] , v[38:39]
    v_pk_add_f32 v[32:33] , v[32:33] , v[34:35]
    s_set_vgpr_msb 0xcf8f
    v_add_f32_e32 v160 , v32 , v33
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x8f8e
    v_readlane_b32 s55, v160 , 24
    s_wait_alu depctr_va_sdst(0)
    v_mov_b32_e32 v192 , s55
    s_set_vgpr_msb 0x8e8a
    v_mul_f32_e32 v192 , 0x384ccccd, v192
    v_add_f32_e32 v192 , s34, v192
    v_rsq_f32_e32 v192 , v192
    s_wait_alu depctr_va_vdst(0)
    v_readfirstlane_b32 s55, v192
    s_wait_alu depctr_va_sdst(0)
    v_mul_f32_e32 v160 , s55, v160
    v_mul_f32_e32 v160 , v160 , v128
    v_add_f32_e32 v160 , v160 , v131
    v_mul_f32_e32 v155 , 0xbfb8aa3b, v160
    v_exp_f32_e32 v155 , v155
    v_add_f32_e32 v155 , 1.0, v155
    v_rcp_f32_e32 v155 , v155
    v_add_f32_e32 v156 , s35, v155
    v_mul_f32_e32 v157 , s37, v155
    v_max_num_f32_dpp v193 , v160 , v160 row_xmask:1 row_mask:0xf bank_mask:0xf
    v_max_num_f32_dpp v193 , v193 , v193 row_xmask:2 row_mask:0xf bank_mask:0xf
    v_sub_f32_e32 v160 , v160 , v193
    v_mul_f32_e32 v160 , 0x3fb8aa3b, v160
    v_exp_f32_e32 v160 , v160
    v_nop
    v_add_f32_dpp v193 , v160 , v160 row_xmask:1 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v193 , v193 , v193 row_xmask:2 row_mask:0xf bank_mask:0xf
    v_rcp_f32_e32 v193 , v193
    v_mul_f32_e32 v160 , v160 , v193
    v_add_f32_e32 v160 , s36, v160
    v_add_f32_dpp v193 , v160 , v160 row_xmask:7 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v193 , v193 , v193 row_xmask:15 row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v193 , s36, v193
    v_rcp_f32_e32 v193 , v193
    v_mul_f32_e32 v160 , v160 , v193
    s_mov_b32 s95, 1
    s_cmp_eq_u32 s103, 0
    s_cbranch_scc1 65
    s_nop 0
    s_set_vgpr_msb 0
    s_set_vgpr_msb 0xaa
    s_add_co_u32 s44, s95, 1
    s_cmp_ge_u32 s44, s39
    s_cbranch_scc1 30
    v_add_f32_dpp v193, v160, v160 row_xmask:1 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v193, v193, v193 row_xmask:2 row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v193, s36, v193
    v_rcp_f32_e32 v193, v193
    v_mul_f32_e32 v160, v160, v193
    v_add_f32_dpp v193, v160, v160 row_xmask:7 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v193, v193, v193 row_xmask:15 row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v193, s36, v193
    v_rcp_f32_e32 v193, v193
    v_mul_f32_e32 v160, v160, v193
    v_add_f32_dpp v193, v160, v160 row_xmask:1 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v193, v193, v193 row_xmask:2 row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v193, s36, v193
    v_rcp_f32_e32 v193, v193
    v_mul_f32_e32 v160, v160, v193
    v_add_f32_dpp v193, v160, v160 row_xmask:7 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v193, v193, v193 row_xmask:15 row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v193, s36, v193
    v_rcp_f32_e32 v193, v193
    v_mul_f32_e32 v160, v160, v193
    s_add_co_u32 s95, s95, 2
    s_branch -33
    s_cmp_ge_u32 s95, s39
    s_cbranch_scc1 15
    v_add_f32_dpp v193, v160, v160 row_xmask:1 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v193, v193, v193 row_xmask:2 row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v193, s36, v193
    v_rcp_f32_e32 v193, v193
    v_mul_f32_e32 v160, v160, v193
    v_add_f32_dpp v193, v160, v160 row_xmask:7 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v193, v193, v193 row_xmask:15 row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v193, s36, v193
    v_rcp_f32_e32 v193, v193
    v_mul_f32_e32 v160, v160, v193
    s_add_co_u32 s95, s95, 1
    buffer_store_b32 v156, v219, s[64:67], null offen th:TH_STORE_HT
    buffer_store_b32 v157, v220, s[68:71], null offen th:TH_STORE_HT
    s_wait_alu depctr_va_vdst(0)
    buffer_store_b32 v160, v221, s[72:75], null offen th:TH_STORE_HT
    s_cmp_eq_u32 s103, 0
    s_cbranch_scc1 2226
    s_nop 0
    s_set_vgpr_msb 0
    s_wait_loadcnt 0x4
    s_set_vgpr_msb 0xcf
    v_pk_add_f32 v[128:129] , v[112:113] , v[116:117]
    s_wait_loadcnt 0x0
    v_pk_add_f32 v[130:131] , v[114:115] , v[118:119]
    v_pk_add_f32 v[128:129] , v[128:129] , v[130:131]
    v_add_f32_e32 v128 , v128 , v129
    v_permlanex16_b32 v132 , v128 , s76, s77
    s_set_vgpr_msb 0xcf8f
    v_add_f32_e32 v120 , v128 , v132
    s_set_vgpr_msb 0x8f8b
    v_mul_f32_e32 v120 , 0x394ccccd, v120
    v_add_f32_e32 v120 , s38, v120
    s_set_vgpr_msb 0x8b8a
    v_rsq_f32_e32 v120 , v120
    s_cmp_eq_u32 s96, 0
    s_cbranch_scc0 16
    s_get_pc_i64 s[80:81]
    s_cmp_eq_u32 s103, 0
    s_cbranch_scc1 9
    s_prefetch_inst s[80:81], -0xc0d0, null, 31
    s_prefetch_inst s[80:81], -0xb0d0, null, 31
    s_prefetch_inst s[80:81], -0xa0d0, null, 31
    s_prefetch_inst s[80:81], -0x90d0, null, 31
    s_branch 4
    s_prefetch_inst s[80:81], -0xcbd0, null, 31
    s_prefetch_inst s[80:81], -0xbbd0, null, 31
    v_mov_b32_e32 v121, v120
    s_set_vgpr_msb 0x8a4a
    s_cmp_eq_u32 s103, 0
    s_cbranch_scc1 76
    s_mov_b64 s[68:69], s[4:5]
    s_mul_i32 s44, s102, 0x2800
    s_mul_hi_u32 s45, s102, 0x2800
    s_add_co_u32 s68, s68, s44
    s_add_co_ci_u32 s69, s69, s45
    s_add_co_u32 s68, s68, s43
    s_add_co_ci_u32 s69, s69, 0
    s_mul_i32 s44, s103, 0x2800
    s_sub_co_u32 s44, s44, s43
    s_and_b32 s69, s69, 0x1ffffff
    s_lshl_b32 s70, s44, 25
    s_or_b32 s69, s69, s70
    s_lshr_b32 s70, s44, 7
    s_mov_b32 s71, 0x4000
    s_mov_b64 s[76:77], s[6:7]
    s_mul_i32 s44, s102, 16
    s_mul_hi_u32 s45, s102, 16
    s_add_co_u32 s76, s76, s44
    s_add_co_ci_u32 s77, s77, s45
    s_mul_i32 s44, s103, 16
    s_and_b32 s77, s77, 0x1ffffff
    s_lshl_b32 s78, s44, 25
    s_or_b32 s77, s77, s78
    s_lshr_b32 s78, s44, 7
    s_mov_b32 s79, 0x4000
    buffer_load_b128 v[180:183], v217, s[76:79], null offen
    s_mov_b64 s[76:77], s[8:9]
    s_mul_i32 s44, s102, 64
    s_mul_hi_u32 s45, s102, 64
    s_add_co_u32 s76, s76, s44
    s_add_co_ci_u32 s77, s77, s45
    s_mul_i32 s44, s103, 64
    s_and_b32 s77, s77, 0x1ffffff
    s_lshl_b32 s78, s44, 25
    s_or_b32 s77, s77, s78
    s_lshr_b32 s78, s44, 7
    s_mov_b32 s79, 0x4000
    buffer_load_b128 v[184:187], v218, s[76:79], null offen
    buffer_load_b128 v[188:191], v218, s[76:79], null offen offset:16
    buffer_load_b128 v[192:195], v218, s[76:79], null offen offset:32
    buffer_load_b128 v[196:199], v218, s[76:79], null offen offset:48
    s_mov_b64 s[76:77], s[10:11]
    s_mul_i32 s44, s102, 16
    s_mul_hi_u32 s45, s102, 16
    s_add_co_u32 s76, s76, s44
    s_add_co_ci_u32 s77, s77, s45
    s_mul_i32 s44, s103, 16
    s_and_b32 s77, s77, 0x1ffffff
    s_lshl_b32 s78, s44, 25
    s_or_b32 s77, s77, s78
    s_lshr_b32 s78, s44, 7
    s_mov_b32 s79, 0x4000
    buffer_load_b128 v[176:179], v217, s[76:79], null offen
    s_wait_kmcnt 0x0
    s_mov_b64 s[72:73], s[84:85]
    s_mov_b64 s[84:85], s[86:87]
    s_mul_i32 s44, s40, 0xa0
    s_mul_hi_u32 s45, s40, 0xa0
    s_add_co_u32 s84, s84, s44
    s_add_co_ci_u32 s85, s85, s45
    s_mul_i32 s44, s98, 0xa0
    s_mul_hi_u32 s45, s98, 0xa0
    s_add_co_u32 s84, s84, s44
    s_add_co_ci_u32 s85, s85, s45
    s_mul_i32 s44, s41, 10
    s_mul_hi_u32 s45, s41, 10
    s_add_co_u32 s84, s84, s44
    s_add_co_ci_u32 s85, s85, s45
    s_sub_co_i32 s44, s42, s98
    s_max_i32 s44, s44, 0
    s_min_u32 s44, s44, 16
    s_mul_i32 s44, s44, 0xa0
    s_sub_co_i32 s44, s44, 0x96
    s_max_i32 s44, s44, 0
    s_and_b32 s85, s85, 0x1ffffff
    s_lshl_b32 s86, s44, 25
    s_or_b32 s85, s85, s86
    s_lshr_b32 s86, s44, 7
    s_mov_b32 s87, 0x4000
    s_mov_b64 s[72:73], s[72:73]
    s_mul_i32 s44, s40, 0x1400
    s_mul_hi_u32 s45, s40, 0x1400
    s_add_co_u32 s72, s72, s44
    s_add_co_ci_u32 s73, s73, s45
    s_mul_i32 s44, s41, 0x140
    s_mul_hi_u32 s45, s41, 0x140
    s_add_co_u32 s72, s72, s44
    s_add_co_ci_u32 s73, s73, s45
    s_mul_i32 s44, s42, 0x1400
    s_mul_i32 s45, s41, 0x140
    s_sub_co_u32 s44, s44, s45
    s_and_b32 s73, s73, 0x1ffffff
    s_lshl_b32 s74, s44, 25
    s_or_b32 s73, s73, s74
    s_lshr_b32 s74, s44, 7
    s_mov_b32 s75, 0x4000
    s_mov_b32 s50, 0x76543210
    s_mov_b32 s51, 0xfedcba98
    s_set_vgpr_msb 0x4a8a
    v_pk_mul_f32 v[80:81] , v[80:81] , v[120:121]
    v_pk_mul_f32 v[82:83] , v[82:83] , v[120:121]
    v_pk_mul_f32 v[84:85] , v[84:85] , v[120:121]
    v_pk_mul_f32 v[86:87] , v[86:87] , v[120:121]
    v_pk_mul_f32 v[88:89] , v[88:89] , v[120:121]
    v_pk_mul_f32 v[90:91] , v[90:91] , v[120:121]
    v_pk_mul_f32 v[92:93] , v[92:93] , v[120:121]
    v_pk_mul_f32 v[94:95] , v[94:95] , v[120:121]
    v_pk_mul_f32 v[80:81] , v[80:81] , v[96:97]
    v_pk_mul_f32 v[82:83] , v[82:83] , v[98:99]
    v_pk_mul_f32 v[84:85] , v[84:85] , v[100:101]
    v_pk_mul_f32 v[86:87] , v[86:87] , v[102:103]
    v_pk_mul_f32 v[88:89] , v[88:89] , v[104:105]
    v_pk_mul_f32 v[90:91] , v[90:91] , v[106:107]
    v_pk_mul_f32 v[92:93] , v[92:93] , v[108:109]
    v_pk_mul_f32 v[94:95] , v[94:95] , v[110:111]
    s_set_vgpr_msb 0x8a4a
    v_cvt_pk_bf16_f32 v96 , v80 , v81
    s_set_vgpr_msb 0x4aaa
    v_max3_num_f32 v112 , |v80 |, |v81 |, |v82 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v97 , v82 , v83
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v113 , |v83 |, |v84 |, |v85 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v98 , v84 , v85
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v114 , |v86 |, |v87 |, |v88 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v99 , v86 , v87
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v115 , |v89 |, |v90 |, |v91 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v100 , v88 , v89
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v116 , |v92 |, |v93 |, |v94 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v101 , v90 , v91
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v117 , v112 , v113 , v114
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v102 , v92 , v93
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v118 , v115 , v116 , |v95 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v103 , v94 , v95
    s_set_vgpr_msb 0x6aaa
    v_max_num_f32_e32 v112 , v117 , v118
    v_cvt_pk_bf16_f32 v112 , v112 , v112
    v_lshlrev_b32_e32 v112 , 16, v112
    v_permlanex16_b32 v113 , v112 , s50, s51
    v_max_num_f32_e32 v112 , v112 , v113
    v_max_num_f32_e32 v112 , 0x2edbe6ff, v112
    v_mul_f32_e32 v124 , 0x3b124925, v112
    v_add_nc_u32_e32 v124 , 0x7fffff, v124
    v_lshrrev_b32_e32 v124 , 23, v124
    v_max_u32_e32 v124 , 1, v124
    s_set_vgpr_msb 0xaa2a
    v_min_u32_e32 v140, 0xfe, v124
    s_set_vgpr_msb 0x2aa6
    v_lshlrev_b32_e32 v80 , 16, v104
    v_and_b32_e32 v81 , 0xffff0000, v104
    v_lshlrev_b32_e32 v82 , 16, v105
    v_and_b32_e32 v83 , 0xffff0000, v105
    v_lshlrev_b32_e32 v84 , 16, v106
    v_and_b32_e32 v85 , 0xffff0000, v106
    v_lshlrev_b32_e32 v86 , 16, v107
    v_and_b32_e32 v87 , 0xffff0000, v107
    v_lshlrev_b32_e32 v88 , 16, v108
    v_and_b32_e32 v89 , 0xffff0000, v108
    v_lshlrev_b32_e32 v90 , 16, v109
    v_and_b32_e32 v91 , 0xffff0000, v109
    v_lshlrev_b32_e32 v92 , 16, v110
    v_and_b32_e32 v93 , 0xffff0000, v110
    v_lshlrev_b32_e32 v94 , 16, v111
    v_and_b32_e32 v95 , 0xffff0000, v111
    s_set_vgpr_msb 0xa6aa
    v_lshlrev_b32_e32 v96 , 16, v8
    v_and_b32_e32 v97 , 0xffff0000, v8
    v_lshlrev_b32_e32 v98 , 16, v9
    v_and_b32_e32 v99 , 0xffff0000, v9
    v_lshlrev_b32_e32 v100 , 16, v10
    v_and_b32_e32 v101 , 0xffff0000, v10
    v_lshlrev_b32_e32 v102 , 16, v11
    v_and_b32_e32 v103 , 0xffff0000, v11
    v_lshlrev_b32_e32 v104 , 16, v12
    v_and_b32_e32 v105 , 0xffff0000, v12
    v_lshlrev_b32_e32 v106 , 16, v13
    v_and_b32_e32 v107 , 0xffff0000, v13
    v_lshlrev_b32_e32 v108 , 16, v14
    v_and_b32_e32 v109 , 0xffff0000, v14
    v_lshlrev_b32_e32 v110 , 16, v15
    v_and_b32_e32 v111 , 0xffff0000, v15
    s_wait_alu depctr_va_vdst(14)
    s_set_vgpr_msb 0xaaa6
    ds_store_b128 v122 , v[96:99]
    ds_store_b128 v122 , v[100:103] offset:32
    s_set_vgpr_msb 0xa6aa
    v_pk_mul_f32 v[80:81] , v[80:81] , v[120:121]
    v_pk_mul_f32 v[82:83] , v[82:83] , v[120:121]
    v_pk_mul_f32 v[84:85] , v[84:85] , v[120:121]
    v_pk_mul_f32 v[86:87] , v[86:87] , v[120:121]
    v_pk_mul_f32 v[88:89] , v[88:89] , v[120:121]
    v_pk_mul_f32 v[90:91] , v[90:91] , v[120:121]
    v_pk_mul_f32 v[92:93] , v[92:93] , v[120:121]
    v_pk_mul_f32 v[94:95] , v[94:95] , v[120:121]
    v_pk_mul_f32 v[80:81] , v[80:81] , v[96:97]
    v_pk_mul_f32 v[82:83] , v[82:83] , v[98:99]
    v_pk_mul_f32 v[84:85] , v[84:85] , v[100:101]
    v_pk_mul_f32 v[86:87] , v[86:87] , v[102:103]
    v_pk_mul_f32 v[88:89] , v[88:89] , v[104:105]
    v_pk_mul_f32 v[90:91] , v[90:91] , v[106:107]
    v_pk_mul_f32 v[92:93] , v[92:93] , v[108:109]
    v_pk_mul_f32 v[94:95] , v[94:95] , v[110:111]
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v104 , v80 , v81
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v112 , |v80 |, |v81 |, |v82 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v105 , v82 , v83
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v113 , |v83 |, |v84 |, |v85 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v106 , v84 , v85
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v114 , |v86 |, |v87 |, |v88 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v107 , v86 , v87
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v115 , |v89 |, |v90 |, |v91 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v108 , v88 , v89
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v116 , |v92 |, |v93 |, |v94 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v109 , v90 , v91
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v117 , v112 , v113 , v114
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v110 , v92 , v93
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v118 , v115 , v116 , |v95 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v111 , v94 , v95
    s_set_vgpr_msb 0x6aaa
    v_max_num_f32_e32 v112 , v117 , v118
    v_cvt_pk_bf16_f32 v112 , v112 , v112
    v_lshlrev_b32_e32 v112 , 16, v112
    v_permlanex16_b32 v113 , v112 , s50, s51
    v_max_num_f32_e32 v112 , v112 , v113
    v_max_num_f32_e32 v112 , 0x2edbe6ff, v112
    v_mul_f32_e32 v124 , 0x3b124925, v112
    v_add_nc_u32_e32 v124 , 0x7fffff, v124
    v_lshrrev_b32_e32 v124 , 23, v124
    v_max_u32_e32 v124 , 1, v124
    v_min_u32_e32 v124 , 0xfe, v124
    s_set_vgpr_msb 0xaa0a
    v_lshl_or_b32 v140, v124 , 8, v140
    s_set_vgpr_msb 0xa86
    v_lshlrev_b32_e32 v80 , 16, v112
    v_and_b32_e32 v81 , 0xffff0000, v112
    v_lshlrev_b32_e32 v82 , 16, v113
    v_and_b32_e32 v83 , 0xffff0000, v113
    v_lshlrev_b32_e32 v84 , 16, v114
    v_and_b32_e32 v85 , 0xffff0000, v114
    v_lshlrev_b32_e32 v86 , 16, v115
    v_and_b32_e32 v87 , 0xffff0000, v115
    v_lshlrev_b32_e32 v88 , 16, v116
    v_and_b32_e32 v89 , 0xffff0000, v116
    v_lshlrev_b32_e32 v90 , 16, v117
    v_and_b32_e32 v91 , 0xffff0000, v117
    v_lshlrev_b32_e32 v92 , 16, v118
    v_and_b32_e32 v93 , 0xffff0000, v118
    v_lshlrev_b32_e32 v94 , 16, v119
    v_and_b32_e32 v95 , 0xffff0000, v119
    s_set_vgpr_msb 0x868a
    v_lshlrev_b32_e32 v96 , 16, v16
    v_and_b32_e32 v97 , 0xffff0000, v16
    v_lshlrev_b32_e32 v98 , 16, v17
    v_and_b32_e32 v99 , 0xffff0000, v17
    v_lshlrev_b32_e32 v100 , 16, v18
    v_and_b32_e32 v101 , 0xffff0000, v18
    v_lshlrev_b32_e32 v102 , 16, v19
    v_and_b32_e32 v103 , 0xffff0000, v19
    v_lshlrev_b32_e32 v104 , 16, v20
    v_and_b32_e32 v105 , 0xffff0000, v20
    v_lshlrev_b32_e32 v106 , 16, v21
    v_and_b32_e32 v107 , 0xffff0000, v21
    v_lshlrev_b32_e32 v108 , 16, v22
    v_and_b32_e32 v109 , 0xffff0000, v22
    v_lshlrev_b32_e32 v110 , 16, v23
    v_and_b32_e32 v111 , 0xffff0000, v23
    s_wait_alu depctr_va_vdst(14)
    s_set_vgpr_msb 0x8a86
    ds_store_b128 v122 , v[104:107] offset:64
    ds_store_b128 v122 , v[108:111] offset:96
    s_set_vgpr_msb 0x8683
    ds_store_b32 v146 , v140 offset:128
    s_set_vgpr_msb 0x8303
    buffer_store_b16 v140, v145 , s[84:87], null offen
    s_set_vgpr_msb 0x38a
    v_pk_mul_f32 v[80:81] , v[80:81] , v[120:121]
    v_pk_mul_f32 v[82:83] , v[82:83] , v[120:121]
    v_pk_mul_f32 v[84:85] , v[84:85] , v[120:121]
    v_pk_mul_f32 v[86:87] , v[86:87] , v[120:121]
    v_pk_mul_f32 v[88:89] , v[88:89] , v[120:121]
    v_pk_mul_f32 v[90:91] , v[90:91] , v[120:121]
    v_pk_mul_f32 v[92:93] , v[92:93] , v[120:121]
    v_pk_mul_f32 v[94:95] , v[94:95] , v[120:121]
    v_pk_mul_f32 v[80:81] , v[80:81] , v[96:97]
    v_pk_mul_f32 v[82:83] , v[82:83] , v[98:99]
    v_pk_mul_f32 v[84:85] , v[84:85] , v[100:101]
    v_pk_mul_f32 v[86:87] , v[86:87] , v[102:103]
    v_pk_mul_f32 v[88:89] , v[88:89] , v[104:105]
    v_pk_mul_f32 v[90:91] , v[90:91] , v[106:107]
    v_pk_mul_f32 v[92:93] , v[92:93] , v[108:109]
    v_pk_mul_f32 v[94:95] , v[94:95] , v[110:111]
    s_set_vgpr_msb 0x8a4a
    v_cvt_pk_bf16_f32 v112 , v80 , v81
    s_set_vgpr_msb 0x4aaa
    v_max3_num_f32 v112 , |v80 |, |v81 |, |v82 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v113 , v82 , v83
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v113 , |v83 |, |v84 |, |v85 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v114 , v84 , v85
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v114 , |v86 |, |v87 |, |v88 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v115 , v86 , v87
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v115 , |v89 |, |v90 |, |v91 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v116 , v88 , v89
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v116 , |v92 |, |v93 |, |v94 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v117 , v90 , v91
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v117 , v112 , v113 , v114
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v118 , v92 , v93
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v118 , v115 , v116 , |v95 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v119 , v94 , v95
    s_set_vgpr_msb 0x6aaa
    v_max_num_f32_e32 v112 , v117 , v118
    v_cvt_pk_bf16_f32 v112 , v112 , v112
    v_lshlrev_b32_e32 v112 , 16, v112
    v_permlanex16_b32 v113 , v112 , s50, s51
    v_max_num_f32_e32 v112 , v112 , v113
    v_max_num_f32_e32 v112 , 0x2edbe6ff, v112
    v_mul_f32_e32 v124 , 0x3b124925, v112
    v_add_nc_u32_e32 v124 , 0x7fffff, v124
    v_lshrrev_b32_e32 v124 , 23, v124
    v_max_u32_e32 v124 , 1, v124
    s_set_vgpr_msb 0xaa2a
    v_min_u32_e32 v141, 0xfe, v124
    s_set_vgpr_msb 0x2aa6
    v_lshlrev_b32_e32 v80 , 16, v120
    v_and_b32_e32 v81 , 0xffff0000, v120
    v_lshlrev_b32_e32 v82 , 16, v121
    v_and_b32_e32 v83 , 0xffff0000, v121
    v_lshlrev_b32_e32 v84 , 16, v122
    v_and_b32_e32 v85 , 0xffff0000, v122
    v_lshlrev_b32_e32 v86 , 16, v123
    v_and_b32_e32 v87 , 0xffff0000, v123
    v_lshlrev_b32_e32 v88 , 16, v124
    v_and_b32_e32 v89 , 0xffff0000, v124
    v_lshlrev_b32_e32 v90 , 16, v125
    v_and_b32_e32 v91 , 0xffff0000, v125
    v_lshlrev_b32_e32 v92 , 16, v126
    v_and_b32_e32 v93 , 0xffff0000, v126
    v_lshlrev_b32_e32 v94 , 16, v127
    v_and_b32_e32 v95 , 0xffff0000, v127
    s_set_vgpr_msb 0xa6aa
    v_lshlrev_b32_e32 v96 , 16, v24
    v_and_b32_e32 v97 , 0xffff0000, v24
    v_lshlrev_b32_e32 v98 , 16, v25
    v_and_b32_e32 v99 , 0xffff0000, v25
    v_lshlrev_b32_e32 v100 , 16, v26
    v_and_b32_e32 v101 , 0xffff0000, v26
    v_lshlrev_b32_e32 v102 , 16, v27
    v_and_b32_e32 v103 , 0xffff0000, v27
    v_lshlrev_b32_e32 v104 , 16, v28
    v_and_b32_e32 v105 , 0xffff0000, v28
    v_lshlrev_b32_e32 v106 , 16, v29
    v_and_b32_e32 v107 , 0xffff0000, v29
    v_lshlrev_b32_e32 v108 , 16, v30
    v_and_b32_e32 v109 , 0xffff0000, v30
    v_lshlrev_b32_e32 v110 , 16, v31
    v_and_b32_e32 v111 , 0xffff0000, v31
    s_wait_alu depctr_va_vdst(14)
    s_set_vgpr_msb 0xaaa6
    ds_store_b128 v122 , v[112:115] offset:9216
    ds_store_b128 v122 , v[116:119] offset:9248
    s_set_vgpr_msb 0xa6aa
    v_pk_mul_f32 v[80:81] , v[80:81] , v[120:121]
    v_pk_mul_f32 v[82:83] , v[82:83] , v[120:121]
    v_pk_mul_f32 v[84:85] , v[84:85] , v[120:121]
    v_pk_mul_f32 v[86:87] , v[86:87] , v[120:121]
    v_pk_mul_f32 v[88:89] , v[88:89] , v[120:121]
    v_pk_mul_f32 v[90:91] , v[90:91] , v[120:121]
    v_pk_mul_f32 v[92:93] , v[92:93] , v[120:121]
    v_pk_mul_f32 v[94:95] , v[94:95] , v[120:121]
    v_pk_mul_f32 v[80:81] , v[80:81] , v[96:97]
    v_pk_mul_f32 v[82:83] , v[82:83] , v[98:99]
    v_pk_mul_f32 v[84:85] , v[84:85] , v[100:101]
    v_pk_mul_f32 v[86:87] , v[86:87] , v[102:103]
    v_pk_mul_f32 v[88:89] , v[88:89] , v[104:105]
    v_pk_mul_f32 v[90:91] , v[90:91] , v[106:107]
    v_pk_mul_f32 v[92:93] , v[92:93] , v[108:109]
    v_pk_mul_f32 v[94:95] , v[94:95] , v[110:111]
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v120 , v80 , v81
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v112 , |v80 |, |v81 |, |v82 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v121 , v82 , v83
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v113 , |v83 |, |v84 |, |v85 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v122 , v84 , v85
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v114 , |v86 |, |v87 |, |v88 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v123 , v86 , v87
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v115 , |v89 |, |v90 |, |v91 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v124 , v88 , v89
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v116 , |v92 |, |v93 |, |v94 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v125 , v90 , v91
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v117 , v112 , v113 , v114
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v126 , v92 , v93
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v118 , v115 , v116 , |v95 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v127 , v94 , v95
    s_set_vgpr_msb 0x6aaa
    v_max_num_f32_e32 v112 , v117 , v118
    v_cvt_pk_bf16_f32 v112 , v112 , v112
    v_lshlrev_b32_e32 v112 , 16, v112
    v_permlanex16_b32 v113 , v112 , s50, s51
    v_max_num_f32_e32 v112 , v112 , v113
    v_max_num_f32_e32 v112 , 0x2edbe6ff, v112
    v_mul_f32_e32 v124 , 0x3b124925, v112
    v_add_nc_u32_e32 v124 , 0x7fffff, v124
    v_lshrrev_b32_e32 v124 , 23, v124
    v_max_u32_e32 v124 , 1, v124
    v_min_u32_e32 v124 , 0xfe, v124
    s_set_vgpr_msb 0xaa0a
    v_lshl_or_b32 v141, v124 , 8, v141
    s_set_vgpr_msb 0xa86
    v_lshlrev_b32_e32 v80 , 16, v128
    v_and_b32_e32 v81 , 0xffff0000, v128
    v_lshlrev_b32_e32 v82 , 16, v129
    v_and_b32_e32 v83 , 0xffff0000, v129
    v_lshlrev_b32_e32 v84 , 16, v130
    v_and_b32_e32 v85 , 0xffff0000, v130
    v_lshlrev_b32_e32 v86 , 16, v131
    v_and_b32_e32 v87 , 0xffff0000, v131
    v_lshlrev_b32_e32 v88 , 16, v132
    v_and_b32_e32 v89 , 0xffff0000, v132
    v_lshlrev_b32_e32 v90 , 16, v133
    v_and_b32_e32 v91 , 0xffff0000, v133
    v_lshlrev_b32_e32 v92 , 16, v134
    v_and_b32_e32 v93 , 0xffff0000, v134
    v_lshlrev_b32_e32 v94 , 16, v135
    v_and_b32_e32 v95 , 0xffff0000, v135
    s_set_vgpr_msb 0x868a
    v_lshlrev_b32_e32 v96 , 16, v32
    v_and_b32_e32 v97 , 0xffff0000, v32
    v_lshlrev_b32_e32 v98 , 16, v33
    v_and_b32_e32 v99 , 0xffff0000, v33
    v_lshlrev_b32_e32 v100 , 16, v34
    v_and_b32_e32 v101 , 0xffff0000, v34
    v_lshlrev_b32_e32 v102 , 16, v35
    v_and_b32_e32 v103 , 0xffff0000, v35
    v_lshlrev_b32_e32 v104 , 16, v36
    v_and_b32_e32 v105 , 0xffff0000, v36
    v_lshlrev_b32_e32 v106 , 16, v37
    v_and_b32_e32 v107 , 0xffff0000, v37
    v_lshlrev_b32_e32 v108 , 16, v38
    v_and_b32_e32 v109 , 0xffff0000, v38
    v_lshlrev_b32_e32 v110 , 16, v39
    v_and_b32_e32 v111 , 0xffff0000, v39
    s_wait_alu depctr_va_vdst(14)
    s_set_vgpr_msb 0x8a86
    ds_store_b128 v122 , v[120:123] offset:9280
    ds_store_b128 v122 , v[124:127] offset:9312
    s_set_vgpr_msb 0x8683
    ds_store_b32 v146 , v141 offset:9348
    s_set_vgpr_msb 0x8303
    buffer_store_b16 v141, v145 , s[84:87], null offen offset:2
    s_set_vgpr_msb 0x38a
    v_pk_mul_f32 v[80:81] , v[80:81] , v[120:121]
    v_pk_mul_f32 v[82:83] , v[82:83] , v[120:121]
    v_pk_mul_f32 v[84:85] , v[84:85] , v[120:121]
    v_pk_mul_f32 v[86:87] , v[86:87] , v[120:121]
    v_pk_mul_f32 v[88:89] , v[88:89] , v[120:121]
    v_pk_mul_f32 v[90:91] , v[90:91] , v[120:121]
    v_pk_mul_f32 v[92:93] , v[92:93] , v[120:121]
    v_pk_mul_f32 v[94:95] , v[94:95] , v[120:121]
    v_pk_mul_f32 v[80:81] , v[80:81] , v[96:97]
    v_pk_mul_f32 v[82:83] , v[82:83] , v[98:99]
    v_pk_mul_f32 v[84:85] , v[84:85] , v[100:101]
    v_pk_mul_f32 v[86:87] , v[86:87] , v[102:103]
    v_pk_mul_f32 v[88:89] , v[88:89] , v[104:105]
    v_pk_mul_f32 v[90:91] , v[90:91] , v[106:107]
    v_pk_mul_f32 v[92:93] , v[92:93] , v[108:109]
    v_pk_mul_f32 v[94:95] , v[94:95] , v[110:111]
    s_set_vgpr_msb 0x8a4a
    v_cvt_pk_bf16_f32 v128 , v80 , v81
    s_set_vgpr_msb 0x4aaa
    v_max3_num_f32 v112 , |v80 |, |v81 |, |v82 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v129 , v82 , v83
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v113 , |v83 |, |v84 |, |v85 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v130 , v84 , v85
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v114 , |v86 |, |v87 |, |v88 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v131 , v86 , v87
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v115 , |v89 |, |v90 |, |v91 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v132 , v88 , v89
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v116 , |v92 |, |v93 |, |v94 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v133 , v90 , v91
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v117 , v112 , v113 , v114
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v134 , v92 , v93
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v118 , v115 , v116 , |v95 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v135 , v94 , v95
    s_set_vgpr_msb 0x6aaa
    v_max_num_f32_e32 v112 , v117 , v118
    v_cvt_pk_bf16_f32 v112 , v112 , v112
    v_lshlrev_b32_e32 v112 , 16, v112
    v_permlanex16_b32 v113 , v112 , s50, s51
    v_max_num_f32_e32 v112 , v112 , v113
    v_max_num_f32_e32 v112 , 0x2edbe6ff, v112
    v_mul_f32_e32 v124 , 0x3b124925, v112
    v_add_nc_u32_e32 v124 , 0x7fffff, v124
    v_lshrrev_b32_e32 v124 , 23, v124
    v_max_u32_e32 v124 , 1, v124
    s_set_vgpr_msb 0xaa2a
    v_min_u32_e32 v142, 0xfe, v124
    s_set_vgpr_msb 0x2aa6
    v_lshlrev_b32_e32 v80 , 16, v136
    v_and_b32_e32 v81 , 0xffff0000, v136
    v_lshlrev_b32_e32 v82 , 16, v137
    v_and_b32_e32 v83 , 0xffff0000, v137
    v_lshlrev_b32_e32 v84 , 16, v138
    v_and_b32_e32 v85 , 0xffff0000, v138
    v_lshlrev_b32_e32 v86 , 16, v139
    v_and_b32_e32 v87 , 0xffff0000, v139
    v_lshlrev_b32_e32 v88 , 16, v140
    v_and_b32_e32 v89 , 0xffff0000, v140
    v_lshlrev_b32_e32 v90 , 16, v141
    v_and_b32_e32 v91 , 0xffff0000, v141
    v_lshlrev_b32_e32 v92 , 16, v142
    v_and_b32_e32 v93 , 0xffff0000, v142
    v_lshlrev_b32_e32 v94 , 16, v143
    v_and_b32_e32 v95 , 0xffff0000, v143
    s_set_vgpr_msb 0xa6aa
    v_lshlrev_b32_e32 v96 , 16, v40
    v_and_b32_e32 v97 , 0xffff0000, v40
    v_lshlrev_b32_e32 v98 , 16, v41
    v_and_b32_e32 v99 , 0xffff0000, v41
    v_lshlrev_b32_e32 v100 , 16, v42
    v_and_b32_e32 v101 , 0xffff0000, v42
    v_lshlrev_b32_e32 v102 , 16, v43
    v_and_b32_e32 v103 , 0xffff0000, v43
    v_lshlrev_b32_e32 v104 , 16, v44
    v_and_b32_e32 v105 , 0xffff0000, v44
    v_lshlrev_b32_e32 v106 , 16, v45
    v_and_b32_e32 v107 , 0xffff0000, v45
    v_lshlrev_b32_e32 v108 , 16, v46
    v_and_b32_e32 v109 , 0xffff0000, v46
    v_lshlrev_b32_e32 v110 , 16, v47
    v_and_b32_e32 v111 , 0xffff0000, v47
    s_wait_alu depctr_va_vdst(14)
    s_set_vgpr_msb 0xaaa6
    ds_store_b128 v122 , v[128:131] offset:18432
    ds_store_b128 v122 , v[132:135] offset:18464
    s_wait_dscnt 0x2
    s_set_vgpr_msb 0xa665
    s_cmp_eq_u32 s103, 0
    s_cbranch_scc1 24
    buffer_load_b128 v[96:99], v252, s[68:71], null offen
    buffer_load_b128 v[100:103], v252, s[68:71], null offen offset:32
    buffer_load_b128 v[104:107], v252, s[68:71], null offen offset:64
    buffer_load_b128 v[108:111], v252, s[68:71], null offen offset:96
    buffer_load_b128 v[112:115], v252, s[68:71], null offen offset:128
    buffer_load_b128 v[116:119], v252, s[68:71], null offen offset:160
    buffer_load_b128 v[120:123], v252, s[68:71], null offen offset:192
    buffer_load_b128 v[124:127], v252, s[68:71], null offen offset:224
    s_set_vgpr_msb 0x6527
    ds_load_b128 v[0:3], v84
    ds_load_b32 v120, v142
    s_set_vgpr_msb 0x27aa
    v_pk_mul_f32 v[80:81] , v[80:81] , v[120:121]
    s_set_vgpr_msb 0xaa2b
    ds_load_b128 v[4:7], v85
    ds_load_b32 v121, v142 offset:288
    s_set_vgpr_msb 0x2baa
    v_pk_mul_f32 v[82:83] , v[82:83] , v[120:121]
    s_set_vgpr_msb 0xaa2b
    ds_load_b128 v[8:11], v86
    ds_load_b32 v122, v142 offset:576
    s_set_vgpr_msb 0x2baa
    v_pk_mul_f32 v[84:85] , v[84:85] , v[120:121]
    s_set_vgpr_msb 0xaa2b
    ds_load_b128 v[12:15], v87
    ds_load_b32 v123, v142 offset:864
    s_set_vgpr_msb 0x2baa
    v_pk_mul_f32 v[86:87] , v[86:87] , v[120:121]
    s_set_vgpr_msb 0xaa2b
    ds_load_b128 v[16:19], v88
    ds_load_b32 v124, v142 offset:1152
    s_set_vgpr_msb 0x2baa
    v_pk_mul_f32 v[88:89] , v[88:89] , v[120:121]
    s_set_vgpr_msb 0xaa2b
    ds_load_b128 v[20:23], v89
    ds_load_b32 v125, v142 offset:1440
    s_set_vgpr_msb 0x2baa
    v_pk_mul_f32 v[90:91] , v[90:91] , v[120:121]
    s_set_vgpr_msb 0xaa2b
    ds_load_b128 v[24:27], v90
    ds_load_b32 v126, v142 offset:1728
    s_set_vgpr_msb 0x2baa
    v_pk_mul_f32 v[92:93] , v[92:93] , v[120:121]
    s_set_vgpr_msb 0xaa2b
    ds_load_b128 v[28:31], v91
    ds_load_b32 v127, v142 offset:2016
    s_set_vgpr_msb 0x2baa
    v_pk_mul_f32 v[94:95] , v[94:95] , v[120:121]
    v_pk_mul_f32 v[80:81] , v[80:81] , v[96:97]
    v_pk_mul_f32 v[82:83] , v[82:83] , v[98:99]
    v_pk_mul_f32 v[84:85] , v[84:85] , v[100:101]
    v_pk_mul_f32 v[86:87] , v[86:87] , v[102:103]
    v_pk_mul_f32 v[88:89] , v[88:89] , v[104:105]
    v_pk_mul_f32 v[90:91] , v[90:91] , v[106:107]
    v_pk_mul_f32 v[92:93] , v[92:93] , v[108:109]
    v_pk_mul_f32 v[94:95] , v[94:95] , v[110:111]
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v136 , v80 , v81
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v112 , |v80 |, |v81 |, |v82 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v137 , v82 , v83
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v113 , |v83 |, |v84 |, |v85 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v138 , v84 , v85
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v114 , |v86 |, |v87 |, |v88 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v139 , v86 , v87
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v115 , |v89 |, |v90 |, |v91 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v140 , v88 , v89
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v116 , |v92 |, |v93 |, |v94 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v141 , v90 , v91
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v117 , v112 , v113 , v114
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v142 , v92 , v93
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v118 , v115 , v116 , |v95 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v143 , v94 , v95
    s_set_vgpr_msb 0x6aaa
    v_max_num_f32_e32 v112 , v117 , v118
    v_cvt_pk_bf16_f32 v112 , v112 , v112
    v_lshlrev_b32_e32 v112 , 16, v112
    v_permlanex16_b32 v113 , v112 , s50, s51
    v_max_num_f32_e32 v112 , v112 , v113
    v_max_num_f32_e32 v112 , 0x2edbe6ff, v112
    v_mul_f32_e32 v124 , 0x3b124925, v112
    v_add_nc_u32_e32 v124 , 0x7fffff, v124
    v_lshrrev_b32_e32 v124 , 23, v124
    v_max_u32_e32 v124 , 1, v124
    v_min_u32_e32 v124 , 0xfe, v124
    s_set_vgpr_msb 0xaa0a
    v_lshl_or_b32 v142, v124 , 8, v142
    s_set_vgpr_msb 0xa86
    v_lshlrev_b32_e32 v80 , 16, v144
    v_and_b32_e32 v81 , 0xffff0000, v144
    v_lshlrev_b32_e32 v82 , 16, v145
    v_and_b32_e32 v83 , 0xffff0000, v145
    v_lshlrev_b32_e32 v84 , 16, v146
    v_and_b32_e32 v85 , 0xffff0000, v146
    v_lshlrev_b32_e32 v86 , 16, v147
    v_and_b32_e32 v87 , 0xffff0000, v147
    v_lshlrev_b32_e32 v88 , 16, v148
    v_and_b32_e32 v89 , 0xffff0000, v148
    v_lshlrev_b32_e32 v90 , 16, v149
    v_and_b32_e32 v91 , 0xffff0000, v149
    v_lshlrev_b32_e32 v92 , 16, v150
    v_and_b32_e32 v93 , 0xffff0000, v150
    v_lshlrev_b32_e32 v94 , 16, v151
    v_and_b32_e32 v95 , 0xffff0000, v151
    s_set_vgpr_msb 0x868a
    v_lshlrev_b32_e32 v96 , 16, v48
    v_and_b32_e32 v97 , 0xffff0000, v48
    v_lshlrev_b32_e32 v98 , 16, v49
    v_and_b32_e32 v99 , 0xffff0000, v49
    v_lshlrev_b32_e32 v100 , 16, v50
    v_and_b32_e32 v101 , 0xffff0000, v50
    v_lshlrev_b32_e32 v102 , 16, v51
    v_and_b32_e32 v103 , 0xffff0000, v51
    v_lshlrev_b32_e32 v104 , 16, v52
    v_and_b32_e32 v105 , 0xffff0000, v52
    v_lshlrev_b32_e32 v106 , 16, v53
    v_and_b32_e32 v107 , 0xffff0000, v53
    v_lshlrev_b32_e32 v108 , 16, v54
    v_and_b32_e32 v109 , 0xffff0000, v54
    v_lshlrev_b32_e32 v110 , 16, v55
    v_and_b32_e32 v111 , 0xffff0000, v55
    s_wait_alu depctr_va_vdst(14)
    s_set_vgpr_msb 0x8a86
    ds_store_b128 v122 , v[136:139] offset:18496
    ds_store_b128 v122 , v[140:143] offset:18528
    s_set_vgpr_msb 0x8683
    ds_store_b32 v146 , v142 offset:18568
    s_set_vgpr_msb 0x8303
    buffer_store_b16 v142, v145 , s[84:87], null offen offset:4
    s_wait_dscnt 0x3
    s_set_vgpr_msb 0x341
    s_cmp_eq_u32 s103, 0
    s_cbranch_scc1 6
    buffer_load_b128 v[128:131], v252, s[68:71], null offen offset:256
    buffer_load_b128 v[132:135], v252, s[68:71], null offen offset:288
    s_set_vgpr_msb 0x4103
    v_lshlrev_b32_e32 v120, v147 , v120
    v_lshlrev_b32_e32 v121, v147 , v121
    v_lshlrev_b32_e32 v122, v147 , v122
    v_lshlrev_b32_e32 v123, v147 , v123
    v_lshlrev_b32_e32 v124, v147 , v124
    v_lshlrev_b32_e32 v125, v147 , v125
    v_lshlrev_b32_e32 v126, v147 , v126
    v_lshlrev_b32_e32 v127, v147 , v127
    s_set_vgpr_msb 0x300
    v_cvt_scalef32_pk8_fp8_bf16 v[80:81], v[0:3], v120
    v_cvt_scalef32_pk8_fp8_bf16 v[82:83], v[4:7], v121
    v_cvt_scalef32_pk8_fp8_bf16 v[84:85], v[8:11], v122
    v_cvt_scalef32_pk8_fp8_bf16 v[86:87], v[12:15], v123
    v_cvt_scalef32_pk8_fp8_bf16 v[88:89], v[16:19], v124
    v_cvt_scalef32_pk8_fp8_bf16 v[90:91], v[20:23], v125
    v_cvt_scalef32_pk8_fp8_bf16 v[92:93], v[24:27], v126
    v_cvt_scalef32_pk8_fp8_bf16 v[94:95], v[28:31], v127
    s_set_vgpr_msb 3
    buffer_store_b128 v[0:3], v64 , s[88:91], null offen th:TH_STORE_NT_WB scope:SCOPE_SE
    buffer_store_b128 v[4:7], v65 , s[88:91], null offen th:TH_STORE_NT_WB scope:SCOPE_SE
    buffer_store_b128 v[8:11], v66 , s[88:91], null offen th:TH_STORE_NT_WB scope:SCOPE_SE
    buffer_store_b128 v[12:15], v67 , s[88:91], null offen th:TH_STORE_NT_WB scope:SCOPE_SE
    buffer_store_b128 v[16:19], v68 , s[88:91], null offen th:TH_STORE_NT_WB scope:SCOPE_SE
    buffer_store_b128 v[20:23], v69 , s[88:91], null offen th:TH_STORE_NT_WB scope:SCOPE_SE
    buffer_store_b128 v[24:27], v70 , s[88:91], null offen th:TH_STORE_NT_WB scope:SCOPE_SE
    buffer_store_b128 v[28:31], v71 , s[88:91], null offen th:TH_STORE_NT_WB scope:SCOPE_SE
    s_set_vgpr_msb 0x38a
    v_pk_mul_f32 v[80:81] , v[80:81] , v[120:121]
    v_pk_mul_f32 v[82:83] , v[82:83] , v[120:121]
    v_pk_mul_f32 v[84:85] , v[84:85] , v[120:121]
    v_pk_mul_f32 v[86:87] , v[86:87] , v[120:121]
    v_pk_mul_f32 v[88:89] , v[88:89] , v[120:121]
    v_pk_mul_f32 v[90:91] , v[90:91] , v[120:121]
    v_pk_mul_f32 v[92:93] , v[92:93] , v[120:121]
    v_pk_mul_f32 v[94:95] , v[94:95] , v[120:121]
    v_pk_mul_f32 v[80:81] , v[80:81] , v[96:97]
    v_pk_mul_f32 v[82:83] , v[82:83] , v[98:99]
    v_pk_mul_f32 v[84:85] , v[84:85] , v[100:101]
    v_pk_mul_f32 v[86:87] , v[86:87] , v[102:103]
    v_pk_mul_f32 v[88:89] , v[88:89] , v[104:105]
    v_pk_mul_f32 v[90:91] , v[90:91] , v[106:107]
    v_pk_mul_f32 v[92:93] , v[92:93] , v[108:109]
    v_pk_mul_f32 v[94:95] , v[94:95] , v[110:111]
    s_set_vgpr_msb 0x8a4a
    v_cvt_pk_bf16_f32 v144 , v80 , v81
    s_set_vgpr_msb 0x4aaa
    v_max3_num_f32 v112 , |v80 |, |v81 |, |v82 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v145 , v82 , v83
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v113 , |v83 |, |v84 |, |v85 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v146 , v84 , v85
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v114 , |v86 |, |v87 |, |v88 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v147 , v86 , v87
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v115 , |v89 |, |v90 |, |v91 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v148 , v88 , v89
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v116 , |v92 |, |v93 |, |v94 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v149 , v90 , v91
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v117 , v112 , v113 , v114
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v150 , v92 , v93
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v118 , v115 , v116 , |v95 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v151 , v94 , v95
    s_set_vgpr_msb 0x6aaa
    v_max_num_f32_e32 v112 , v117 , v118
    v_cvt_pk_bf16_f32 v112 , v112 , v112
    v_lshlrev_b32_e32 v112 , 16, v112
    v_permlanex16_b32 v113 , v112 , s50, s51
    v_max_num_f32_e32 v112 , v112 , v113
    v_max_num_f32_e32 v112 , 0x2edbe6ff, v112
    v_mul_f32_e32 v124 , 0x3b124925, v112
    v_add_nc_u32_e32 v124 , 0x7fffff, v124
    v_lshrrev_b32_e32 v124 , 23, v124
    v_max_u32_e32 v124 , 1, v124
    s_set_vgpr_msb 0xaa2a
    v_min_u32_e32 v143, 0xfe, v124
    s_set_vgpr_msb 0x2aa6
    v_lshlrev_b32_e32 v80 , 16, v152
    v_and_b32_e32 v81 , 0xffff0000, v152
    v_lshlrev_b32_e32 v82 , 16, v153
    v_and_b32_e32 v83 , 0xffff0000, v153
    v_lshlrev_b32_e32 v84 , 16, v154
    v_and_b32_e32 v85 , 0xffff0000, v154
    v_lshlrev_b32_e32 v86 , 16, v155
    v_and_b32_e32 v87 , 0xffff0000, v155
    v_lshlrev_b32_e32 v88 , 16, v156
    v_and_b32_e32 v89 , 0xffff0000, v156
    v_lshlrev_b32_e32 v90 , 16, v157
    v_and_b32_e32 v91 , 0xffff0000, v157
    v_lshlrev_b32_e32 v92 , 16, v158
    v_and_b32_e32 v93 , 0xffff0000, v158
    v_lshlrev_b32_e32 v94 , 16, v159
    v_and_b32_e32 v95 , 0xffff0000, v159
    s_set_vgpr_msb 0xa6aa
    v_lshlrev_b32_e32 v96 , 16, v56
    v_and_b32_e32 v97 , 0xffff0000, v56
    v_lshlrev_b32_e32 v98 , 16, v57
    v_and_b32_e32 v99 , 0xffff0000, v57
    v_lshlrev_b32_e32 v100 , 16, v58
    v_and_b32_e32 v101 , 0xffff0000, v58
    v_lshlrev_b32_e32 v102 , 16, v59
    v_and_b32_e32 v103 , 0xffff0000, v59
    v_lshlrev_b32_e32 v104 , 16, v60
    v_and_b32_e32 v105 , 0xffff0000, v60
    v_lshlrev_b32_e32 v106 , 16, v61
    v_and_b32_e32 v107 , 0xffff0000, v61
    v_lshlrev_b32_e32 v108 , 16, v62
    v_and_b32_e32 v109 , 0xffff0000, v62
    v_lshlrev_b32_e32 v110 , 16, v63
    v_and_b32_e32 v111 , 0xffff0000, v63
    s_wait_alu depctr_va_vdst(14)
    s_set_vgpr_msb 0xaaa6
    ds_store_b128 v122 , v[144:147]
    ds_store_b128 v122 , v[148:151] offset:32
    s_set_vgpr_msb 0xa627
    buffer_store_b64 v[80:81], v139 , s[72:75], null offen
    buffer_store_b64 v[82:83], v139 , s[72:75], null offen offset:10240
    buffer_store_b64 v[84:85], v139 , s[72:75], null offen offset:20480
    buffer_store_b64 v[86:87], v139 , s[72:75], null offen offset:30720
    buffer_store_b64 v[88:89], v139 , s[72:75], null offen offset:40960
    buffer_store_b64 v[90:91], v139 , s[72:75], null offen offset:51200
    buffer_store_b64 v[92:93], v139 , s[72:75], null offen offset:61440
    buffer_store_b64 v[94:95], v139 , s[72:75], null offen offset:71680
    s_set_vgpr_msb 0x27aa
    v_pk_mul_f32 v[80:81] , v[80:81] , v[120:121]
    v_pk_mul_f32 v[82:83] , v[82:83] , v[120:121]
    v_pk_mul_f32 v[84:85] , v[84:85] , v[120:121]
    v_pk_mul_f32 v[86:87] , v[86:87] , v[120:121]
    v_pk_mul_f32 v[88:89] , v[88:89] , v[120:121]
    v_pk_mul_f32 v[90:91] , v[90:91] , v[120:121]
    v_pk_mul_f32 v[92:93] , v[92:93] , v[120:121]
    v_pk_mul_f32 v[94:95] , v[94:95] , v[120:121]
    v_pk_mul_f32 v[80:81] , v[80:81] , v[96:97]
    v_pk_mul_f32 v[82:83] , v[82:83] , v[98:99]
    v_pk_mul_f32 v[84:85] , v[84:85] , v[100:101]
    v_pk_mul_f32 v[86:87] , v[86:87] , v[102:103]
    v_pk_mul_f32 v[88:89] , v[88:89] , v[104:105]
    v_pk_mul_f32 v[90:91] , v[90:91] , v[106:107]
    v_pk_mul_f32 v[92:93] , v[92:93] , v[108:109]
    v_pk_mul_f32 v[94:95] , v[94:95] , v[110:111]
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v152 , v80 , v81
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v112 , |v80 |, |v81 |, |v82 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v153 , v82 , v83
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v113 , |v83 |, |v84 |, |v85 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v154 , v84 , v85
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v114 , |v86 |, |v87 |, |v88 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v155 , v86 , v87
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v115 , |v89 |, |v90 |, |v91 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v156 , v88 , v89
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v116 , |v92 |, |v93 |, |v94 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v157 , v90 , v91
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v117 , v112 , v113 , v114
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v158 , v92 , v93
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v118 , v115 , v116 , |v95 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v159 , v94 , v95
    s_set_vgpr_msb 0x6aaa
    v_max_num_f32_e32 v112 , v117 , v118
    v_cvt_pk_bf16_f32 v112 , v112 , v112
    v_lshlrev_b32_e32 v112 , 16, v112
    v_permlanex16_b32 v113 , v112 , s50, s51
    v_max_num_f32_e32 v112 , v112 , v113
    v_max_num_f32_e32 v112 , 0x2edbe6ff, v112
    v_mul_f32_e32 v124 , 0x3b124925, v112
    v_add_nc_u32_e32 v124 , 0x7fffff, v124
    v_lshrrev_b32_e32 v124 , 23, v124
    v_max_u32_e32 v124 , 1, v124
    v_min_u32_e32 v124 , 0xfe, v124
    s_set_vgpr_msb 0xaa0a
    v_lshl_or_b32 v143, v124 , 8, v143
    s_set_vgpr_msb 0xa86
    v_lshlrev_b32_e32 v80 , 16, v160
    v_and_b32_e32 v81 , 0xffff0000, v160
    v_lshlrev_b32_e32 v82 , 16, v161
    v_and_b32_e32 v83 , 0xffff0000, v161
    v_lshlrev_b32_e32 v84 , 16, v162
    v_and_b32_e32 v85 , 0xffff0000, v162
    v_lshlrev_b32_e32 v86 , 16, v163
    v_and_b32_e32 v87 , 0xffff0000, v163
    v_lshlrev_b32_e32 v88 , 16, v164
    v_and_b32_e32 v89 , 0xffff0000, v164
    v_lshlrev_b32_e32 v90 , 16, v165
    v_and_b32_e32 v91 , 0xffff0000, v165
    v_lshlrev_b32_e32 v92 , 16, v166
    v_and_b32_e32 v93 , 0xffff0000, v166
    v_lshlrev_b32_e32 v94 , 16, v167
    v_and_b32_e32 v95 , 0xffff0000, v167
    s_set_vgpr_msb 0x868a
    v_lshlrev_b32_e32 v96 , 16, v64
    v_and_b32_e32 v97 , 0xffff0000, v64
    v_lshlrev_b32_e32 v98 , 16, v65
    v_and_b32_e32 v99 , 0xffff0000, v65
    v_lshlrev_b32_e32 v100 , 16, v66
    v_and_b32_e32 v101 , 0xffff0000, v66
    v_lshlrev_b32_e32 v102 , 16, v67
    v_and_b32_e32 v103 , 0xffff0000, v67
    v_lshlrev_b32_e32 v104 , 16, v68
    v_and_b32_e32 v105 , 0xffff0000, v68
    v_lshlrev_b32_e32 v106 , 16, v69
    v_and_b32_e32 v107 , 0xffff0000, v69
    v_lshlrev_b32_e32 v108 , 16, v70
    v_and_b32_e32 v109 , 0xffff0000, v70
    v_lshlrev_b32_e32 v110 , 16, v71
    v_and_b32_e32 v111 , 0xffff0000, v71
    s_wait_alu depctr_va_vdst(14)
    s_set_vgpr_msb 0x8a86
    ds_store_b128 v122 , v[152:155] offset:64
    ds_store_b128 v122 , v[156:159] offset:96
    s_set_vgpr_msb 0x8683
    ds_store_b32 v146 , v143 offset:128
    s_set_vgpr_msb 0x8303
    buffer_store_b16 v143, v145 , s[84:87], null offen offset:6
    s_set_vgpr_msb 0x38a
    v_pk_mul_f32 v[80:81] , v[80:81] , v[120:121]
    v_pk_mul_f32 v[82:83] , v[82:83] , v[120:121]
    v_pk_mul_f32 v[84:85] , v[84:85] , v[120:121]
    v_pk_mul_f32 v[86:87] , v[86:87] , v[120:121]
    v_pk_mul_f32 v[88:89] , v[88:89] , v[120:121]
    v_pk_mul_f32 v[90:91] , v[90:91] , v[120:121]
    v_pk_mul_f32 v[92:93] , v[92:93] , v[120:121]
    v_pk_mul_f32 v[94:95] , v[94:95] , v[120:121]
    v_pk_mul_f32 v[80:81] , v[80:81] , v[96:97]
    v_pk_mul_f32 v[82:83] , v[82:83] , v[98:99]
    v_pk_mul_f32 v[84:85] , v[84:85] , v[100:101]
    v_pk_mul_f32 v[86:87] , v[86:87] , v[102:103]
    v_pk_mul_f32 v[88:89] , v[88:89] , v[104:105]
    v_pk_mul_f32 v[90:91] , v[90:91] , v[106:107]
    v_pk_mul_f32 v[92:93] , v[92:93] , v[108:109]
    v_pk_mul_f32 v[94:95] , v[94:95] , v[110:111]
    s_set_vgpr_msb 0x8a4a
    v_cvt_pk_bf16_f32 v160 , v80 , v81
    s_set_vgpr_msb 0x4aaa
    v_max3_num_f32 v112 , |v80 |, |v81 |, |v82 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v161 , v82 , v83
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v113 , |v83 |, |v84 |, |v85 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v162 , v84 , v85
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v114 , |v86 |, |v87 |, |v88 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v163 , v86 , v87
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v115 , |v89 |, |v90 |, |v91 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v164 , v88 , v89
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v116 , |v92 |, |v93 |, |v94 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v165 , v90 , v91
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v117 , v112 , v113 , v114
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v166 , v92 , v93
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v118 , v115 , v116 , |v95 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v167 , v94 , v95
    s_set_vgpr_msb 0x6aaa
    v_max_num_f32_e32 v112 , v117 , v118
    v_cvt_pk_bf16_f32 v112 , v112 , v112
    v_lshlrev_b32_e32 v112 , 16, v112
    v_permlanex16_b32 v113 , v112 , s50, s51
    v_max_num_f32_e32 v112 , v112 , v113
    v_max_num_f32_e32 v112 , 0x2edbe6ff, v112
    v_mul_f32_e32 v124 , 0x3b124925, v112
    v_add_nc_u32_e32 v124 , 0x7fffff, v124
    v_lshrrev_b32_e32 v124 , 23, v124
    v_max_u32_e32 v124 , 1, v124
    s_set_vgpr_msb 0xaa2a
    v_min_u32_e32 v144, 0xfe, v124
    s_set_vgpr_msb 0x2aa6
    v_lshlrev_b32_e32 v80 , 16, v168
    v_and_b32_e32 v81 , 0xffff0000, v168
    v_lshlrev_b32_e32 v82 , 16, v169
    v_and_b32_e32 v83 , 0xffff0000, v169
    v_lshlrev_b32_e32 v84 , 16, v170
    v_and_b32_e32 v85 , 0xffff0000, v170
    v_lshlrev_b32_e32 v86 , 16, v171
    v_and_b32_e32 v87 , 0xffff0000, v171
    v_lshlrev_b32_e32 v88 , 16, v172
    v_and_b32_e32 v89 , 0xffff0000, v172
    v_lshlrev_b32_e32 v90 , 16, v173
    v_and_b32_e32 v91 , 0xffff0000, v173
    v_lshlrev_b32_e32 v92 , 16, v174
    v_and_b32_e32 v93 , 0xffff0000, v174
    v_lshlrev_b32_e32 v94 , 16, v175
    v_and_b32_e32 v95 , 0xffff0000, v175
    s_set_vgpr_msb 0xa6aa
    v_lshlrev_b32_e32 v96 , 16, v72
    v_and_b32_e32 v97 , 0xffff0000, v72
    v_lshlrev_b32_e32 v98 , 16, v73
    v_and_b32_e32 v99 , 0xffff0000, v73
    v_lshlrev_b32_e32 v100 , 16, v74
    v_and_b32_e32 v101 , 0xffff0000, v74
    v_lshlrev_b32_e32 v102 , 16, v75
    v_and_b32_e32 v103 , 0xffff0000, v75
    v_lshlrev_b32_e32 v104 , 16, v76
    v_and_b32_e32 v105 , 0xffff0000, v76
    v_lshlrev_b32_e32 v106 , 16, v77
    v_and_b32_e32 v107 , 0xffff0000, v77
    v_lshlrev_b32_e32 v108 , 16, v78
    v_and_b32_e32 v109 , 0xffff0000, v78
    v_lshlrev_b32_e32 v110 , 16, v79
    v_and_b32_e32 v111 , 0xffff0000, v79
    s_wait_alu depctr_va_vdst(14)
    s_set_vgpr_msb 0xaaa6
    ds_store_b128 v122 , v[160:163] offset:9216
    ds_store_b128 v122 , v[164:167] offset:9248
    s_wait_dscnt 0x2
    s_set_vgpr_msb 0xa627
    ds_load_b128 v[32:35], v92
    ds_load_b32 v128, v143
    s_set_vgpr_msb 0x27aa
    v_pk_mul_f32 v[80:81] , v[80:81] , v[120:121]
    s_set_vgpr_msb 0xaa2b
    ds_load_b128 v[36:39], v93
    ds_load_b32 v129, v143 offset:288
    s_set_vgpr_msb 0x2baa
    v_pk_mul_f32 v[82:83] , v[82:83] , v[120:121]
    s_set_vgpr_msb 0xaa2b
    ds_load_b128 v[40:43], v94
    ds_load_b32 v130, v143 offset:576
    s_set_vgpr_msb 0x2baa
    v_pk_mul_f32 v[84:85] , v[84:85] , v[120:121]
    v_pk_mul_f32 v[86:87] , v[86:87] , v[120:121]
    s_set_vgpr_msb 0xaa2b
    ds_load_b128 v[44:47], v95
    ds_load_b32 v131, v143 offset:864
    s_set_vgpr_msb 0x2baa
    v_pk_mul_f32 v[88:89] , v[88:89] , v[120:121]
    s_set_vgpr_msb 0xaa2b
    ds_load_b128 v[48:51], v96
    ds_load_b32 v132, v143 offset:1152
    s_set_vgpr_msb 0x2baa
    v_pk_mul_f32 v[90:91] , v[90:91] , v[120:121]
    s_set_vgpr_msb 0xaa2b
    ds_load_b128 v[52:55], v97
    ds_load_b32 v133, v143 offset:1440
    s_set_vgpr_msb 0x2baa
    v_pk_mul_f32 v[92:93] , v[92:93] , v[120:121]
    v_pk_mul_f32 v[94:95] , v[94:95] , v[120:121]
    v_pk_mul_f32 v[80:81] , v[80:81] , v[96:97]
    v_pk_mul_f32 v[82:83] , v[82:83] , v[98:99]
    v_pk_mul_f32 v[84:85] , v[84:85] , v[100:101]
    v_pk_mul_f32 v[86:87] , v[86:87] , v[102:103]
    v_pk_mul_f32 v[88:89] , v[88:89] , v[104:105]
    v_pk_mul_f32 v[90:91] , v[90:91] , v[106:107]
    v_pk_mul_f32 v[92:93] , v[92:93] , v[108:109]
    v_pk_mul_f32 v[94:95] , v[94:95] , v[110:111]
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v168 , v80 , v81
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v112 , |v80 |, |v81 |, |v82 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v169 , v82 , v83
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v113 , |v83 |, |v84 |, |v85 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v170 , v84 , v85
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v114 , |v86 |, |v87 |, |v88 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v171 , v86 , v87
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v115 , |v89 |, |v90 |, |v91 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v172 , v88 , v89
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v116 , |v92 |, |v93 |, |v94 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v173 , v90 , v91
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v117 , v112 , v113 , v114
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v174 , v92 , v93
    s_set_vgpr_msb 0x6aaa
    v_max3_num_f32 v118 , v115 , v116 , |v95 |
    s_set_vgpr_msb 0xaa6a
    v_cvt_pk_bf16_f32 v175 , v94 , v95
    s_set_vgpr_msb 0x6aaa
    v_max_num_f32_e32 v112 , v117 , v118
    v_cvt_pk_bf16_f32 v112 , v112 , v112
    v_lshlrev_b32_e32 v112 , 16, v112
    v_permlanex16_b32 v113 , v112 , s50, s51
    v_max_num_f32_e32 v112 , v112 , v113
    v_max_num_f32_e32 v112 , 0x2edbe6ff, v112
    v_mul_f32_e32 v124 , 0x3b124925, v112
    v_add_nc_u32_e32 v124 , 0x7fffff, v124
    v_lshrrev_b32_e32 v124 , 23, v124
    v_max_u32_e32 v124 , 1, v124
    v_min_u32_e32 v124 , 0xfe, v124
    s_set_vgpr_msb 0xaa0a
    v_lshl_or_b32 v144, v124 , 8, v144
    s_wait_alu depctr_va_vdst(1)
    s_set_vgpr_msb 0xa06
    ds_store_b128 v122 , v[168:171] offset:9280
    ds_store_b128 v122 , v[172:175] offset:9312
    s_wait_dscnt 0x2
    s_set_vgpr_msb 0x603
    v_lshlrev_b32_e32 v128, v147 , v128
    v_lshlrev_b32_e32 v129, v147 , v129
    v_lshlrev_b32_e32 v130, v147 , v130
    v_lshlrev_b32_e32 v131, v147 , v131
    v_lshlrev_b32_e32 v132, v147 , v132
    v_lshlrev_b32_e32 v133, v147 , v133
    s_set_vgpr_msb 0x300
    v_cvt_scalef32_pk8_fp8_bf16 v[96:97], v[32:35], v128
    v_cvt_scalef32_pk8_fp8_bf16 v[98:99], v[36:39], v129
    v_cvt_scalef32_pk8_fp8_bf16 v[100:101], v[40:43], v130
    v_cvt_scalef32_pk8_fp8_bf16 v[102:103], v[44:47], v131
    v_cvt_scalef32_pk8_fp8_bf16 v[104:105], v[48:51], v132
    v_cvt_scalef32_pk8_fp8_bf16 v[106:107], v[52:55], v133
    s_wait_alu depctr_va_vdst(12)
    s_set_vgpr_msb 3
    ds_store_b32 v146 , v144 offset:9348
    buffer_store_b16 v144, v145 , s[84:87], null offen offset:8
    ds_load_b128 v[56:59], v98
    ds_load_b32 v134, v143 offset:1728
    ds_load_b128 v[60:63], v99
    ds_load_b32 v135, v143 offset:2016
    s_wait_dscnt 0x4
    ds_load_b128 v[64:67], v100
    ds_load_b32 v136, v144
    ds_load_b128 v[68:71], v101
    ds_load_b32 v137, v144 offset:576
    ds_load_b128 v[72:75], v102
    ds_load_b32 v138, v144 offset:1152
    ds_load_b128 v[76:79], v103
    ds_load_b32 v139, v144 offset:1728
    s_wait_dscnt 0x8
    v_lshlrev_b32_e32 v134, v147 , v134
    v_lshlrev_b32_e32 v135, v147 , v135
    s_set_vgpr_msb 0x300
    v_cvt_scalef32_pk8_fp8_bf16 v[108:109], v[56:59], v134
    v_cvt_scalef32_pk8_fp8_bf16 v[110:111], v[60:63], v135
    s_set_vgpr_msb 3
    buffer_store_b128 v[32:35], v72 , s[88:91], null offen th:TH_STORE_NT_WB scope:SCOPE_SE
    buffer_store_b128 v[36:39], v73 , s[88:91], null offen th:TH_STORE_NT_WB scope:SCOPE_SE
    buffer_store_b128 v[40:43], v74 , s[88:91], null offen th:TH_STORE_NT_WB scope:SCOPE_SE
    buffer_store_b128 v[44:47], v75 , s[88:91], null offen th:TH_STORE_NT_WB scope:SCOPE_SE
    buffer_store_b128 v[48:51], v76 , s[88:91], null offen th:TH_STORE_NT_WB scope:SCOPE_SE
    buffer_store_b128 v[52:55], v77 , s[88:91], null offen th:TH_STORE_NT_WB scope:SCOPE_SE
    buffer_store_b128 v[56:59], v78 , s[88:91], null offen th:TH_STORE_NT_WB scope:SCOPE_SE
    buffer_store_b128 v[60:63], v79 , s[88:91], null offen th:TH_STORE_NT_WB scope:SCOPE_SE
    s_cmp_eq_u32 s103, 0
    s_cbranch_scc1 122
    s_mov_b32 s40, s102
    s_mov_b32 s42, s103
    s_set_vgpr_msb 0x302
    v_cmp_lt_u32_e64 vcc_lo, v213 , s42
    s_mov_b64 s[66:67], s[16:17]
    s_mul_i32 s44, s40, 0xa000
    s_mul_hi_u32 s45, s40, 0xa000
    s_add_co_u32 s66, s66, s44
    s_add_co_ci_u32 s67, s67, s45
    s_add_co_u32 s66, s66, s43
    s_add_co_ci_u32 s67, s67, 0
    s_mul_i32 s44, s96, 0x2800
    s_mul_hi_u32 s45, s96, 0x2800
    s_add_co_u32 s66, s66, s44
    s_add_co_ci_u32 s67, s67, s45
    s_and_b32 s67, s67, 0x1ffffff
    s_or_b32 s67, s67, 0x80000000
    s_mov_b32 s64, 1
    s_mov_b32 s65, s100
    s_mov_b32 s56, 0x90000
    s_mov_b32 s57, 0x400000
    s_mov_b32 s58, 0x10000
    s_mov_b32 s59, 0x400000
    s_mov_b32 s60, 1
    s_mov_b32 s61, 0x5000
    s_mov_b32 s62, 0
    s_mov_b32 s63, 0
    s_mov_b32 s84, 0
    s_mov_b32 s85, 0x148
    s_mov_b32 s86, 0x5000
    s_sub_co_u32 s87, s42, 1
    s_lshl_b32 s87, s87, 16
    s_wait_alu depctr_va_vcc(0)
    s_set_vgpr_msb 0x28a
    v_cndmask_b32_e32 v122 , 0x80000, v122 , vcc_lo
    s_wait_loadcnt 0xa
    s_nop 0
    s_set_vgpr_msb 0
    s_cmp_eq_u32 s97, 1
    s_cbranch_scc1 34
    s_set_vgpr_msb 1
    v_mov_b32_e32 v232, v176
    s_set_vgpr_msb 0x141
    v_mov_b32_e32 v224 , v180
    s_set_vgpr_msb 0x4101
    v_mov_b32_e32 v240, v184
    v_mov_b32_e32 v244, v188
    v_mov_b32_e32 v248, v192
    v_mov_b32_e32 v252, v196
    v_mov_b32_e32 v233, v177
    s_set_vgpr_msb 0x141
    v_mov_b32_e32 v225 , v181
    s_set_vgpr_msb 0x4101
    v_mov_b32_e32 v241, v185
    v_mov_b32_e32 v245, v189
    v_mov_b32_e32 v249, v193
    v_mov_b32_e32 v253, v197
    v_mov_b32_e32 v234, v178
    s_set_vgpr_msb 0x141
    v_mov_b32_e32 v226 , v182
    s_set_vgpr_msb 0x4101
    v_mov_b32_e32 v242, v186
    v_mov_b32_e32 v246, v190
    v_mov_b32_e32 v250, v194
    v_mov_b32_e32 v254, v198
    v_mov_b32_e32 v235, v179
    s_set_vgpr_msb 0x141
    v_mov_b32_e32 v227 , v183
    s_set_vgpr_msb 0x4101
    v_mov_b32_e32 v243, v187
    v_mov_b32_e32 v247, v191
    v_mov_b32_e32 v251, v195
    v_mov_b32_e32 v255, v199
    s_branch 33
    s_set_vgpr_msb 1
    v_mov_b32_e32 v232, v177
    s_set_vgpr_msb 0x141
    v_mov_b32_e32 v224 , v181
    s_set_vgpr_msb 0x4101
    v_mov_b32_e32 v240, v185
    v_mov_b32_e32 v244, v189
    v_mov_b32_e32 v248, v193
    v_mov_b32_e32 v252, v197
    v_mov_b32_e32 v233, v176
    s_set_vgpr_msb 0x141
    v_mov_b32_e32 v225 , v180
    s_set_vgpr_msb 0x4101
    v_mov_b32_e32 v241, v184
    v_mov_b32_e32 v245, v188
    v_mov_b32_e32 v249, v192
    v_mov_b32_e32 v253, v196
    v_mov_b32_e32 v234, v179
    s_set_vgpr_msb 0x141
    v_mov_b32_e32 v226 , v183
    s_set_vgpr_msb 0x4101
    v_mov_b32_e32 v242, v187
    v_mov_b32_e32 v246, v191
    v_mov_b32_e32 v250, v195
    v_mov_b32_e32 v254, v199
    v_mov_b32_e32 v235, v178
    s_set_vgpr_msb 0x141
    v_mov_b32_e32 v227 , v182
    s_set_vgpr_msb 0x4101
    v_mov_b32_e32 v243, v186
    v_mov_b32_e32 v247, v190
    v_mov_b32_e32 v251, v194
    v_mov_b32_e32 v255, v198
    s_nop 0
    s_set_vgpr_msb 0
    s_wait_dscnt 0x0
    s_set_vgpr_msb 3
    v_lshlrev_b32_e32 v136, v147 , v136
    v_lshlrev_b32_e32 v137, v147 , v137
    v_lshlrev_b32_e32 v138, v147 , v138
    v_lshlrev_b32_e32 v139, v147 , v139
    s_set_vgpr_msb 0x300
    v_cvt_scalef32_pk8_fp8_bf16 v[112:113], v[64:67], v136
    v_cvt_scalef32_pk8_fp8_bf16 v[114:115], v[68:71], v137
    v_cvt_scalef32_pk8_fp8_bf16 v[116:117], v[72:75], v138
    v_cvt_scalef32_pk8_fp8_bf16 v[118:119], v[76:79], v139
    s_wait_alu depctr_va_vdst(4)
    s_set_vgpr_msb 3
    buffer_store_b64 v[96:97], v140 , s[72:75], null offen
    buffer_store_b64 v[98:99], v140 , s[72:75], null offen offset:10240
    buffer_store_b64 v[100:101], v140 , s[72:75], null offen offset:20480
    buffer_store_b64 v[102:103], v140 , s[72:75], null offen offset:30720
    buffer_store_b64 v[104:105], v140 , s[72:75], null offen offset:40960
    buffer_store_b64 v[106:107], v140 , s[72:75], null offen offset:51200
    buffer_store_b64 v[108:109], v140 , s[72:75], null offen offset:61440
    buffer_store_b64 v[110:111], v140 , s[72:75], null offen offset:71680
    buffer_store_b128 v[64:67], v80 , s[88:91], null offen th:TH_STORE_NT_WB scope:SCOPE_SE
    buffer_store_b128 v[68:71], v81 , s[88:91], null offen th:TH_STORE_NT_WB scope:SCOPE_SE
    buffer_store_b128 v[72:75], v82 , s[88:91], null offen th:TH_STORE_NT_WB scope:SCOPE_SE
    buffer_store_b128 v[76:79], v83 , s[88:91], null offen th:TH_STORE_NT_WB scope:SCOPE_SE
    s_wait_alu depctr_va_vdst(0)
    buffer_store_b64 v[112:113], v141 , s[72:75], null offen
    buffer_store_b64 v[114:115], v141 , s[72:75], null offen offset:20480
    buffer_store_b64 v[116:117], v141 , s[72:75], null offen offset:40960
    buffer_store_b64 v[118:119], v141 , s[72:75], null offen offset:61440
    s_nop 0
    s_set_vgpr_msb 0
    s_cmp_eq_u32 s103, 0
    s_cbranch_scc1 3
    s_mov_b64 s[88:89], 0
    s_mov_b64 s[90:91], 0
    s_branch -14496
    s_cmp_lt_u32 s101, s42
    s_cbranch_scc0 41
    s_add_co_u32 s50, s40, s101
    s_mov_b64 s[64:65], s[24:25]
    s_mul_i32 s44, s50, 16
    s_mul_hi_u32 s45, s50, 16
    s_add_co_u32 s64, s64, s44
    s_add_co_ci_u32 s65, s65, s45
    s_mov_b32 s44, 16
    s_and_b32 s65, s65, 0x1ffffff
    s_lshl_b32 s66, s44, 25
    s_or_b32 s65, s65, s66
    s_lshr_b32 s66, s44, 7
    s_mov_b32 s67, 0x4000
    s_mov_b64 s[68:69], s[18:19]
    s_mul_i32 s44, s50, 16
    s_mul_hi_u32 s45, s50, 16
    s_add_co_u32 s68, s68, s44
    s_add_co_ci_u32 s69, s69, s45
    s_mov_b32 s44, 16
    s_and_b32 s69, s69, 0x1ffffff
    s_lshl_b32 s70, s44, 25
    s_or_b32 s69, s69, s70
    s_lshr_b32 s70, s44, 7
    s_mov_b32 s71, 0x4000
    s_mov_b64 s[72:73], s[20:21]
    s_mul_i32 s44, s50, 64
    s_mul_hi_u32 s45, s50, 64
    s_add_co_u32 s72, s72, s44
    s_add_co_ci_u32 s73, s73, s45
    s_mov_b32 s44, 64
    s_and_b32 s73, s73, 0x1ffffff
    s_lshl_b32 s74, s44, 25
    s_or_b32 s73, s73, s74
    s_lshr_b32 s74, s44, 7
    s_mov_b32 s75, 0x4000
    s_branch -2291
    s_wait_idle
    s_endpgm
"""










def _kernarg_pointer():
    owner = ir.InsertionPoint.current.block.owner
    assert owner.operation.name == "gpu.func"
    assert len(owner.regions[0].blocks[0].arguments) == 29
    # Match the native preload: 16 visible fields occupy DWORD0..29.
    # Keep the remaining 13 fields in their original kernarg offsets.
    owner.attributes['arg_attrs'] = ir.ArrayAttr.get([
        ir.DictAttr.get({'llvm.inreg': ir.UnitAttr.get()}) if i < 16
        else ir.DictAttr.get({}) for i in range(29)])
    # Select the native denormal mode in the compiler descriptor.
    owner.attributes['llvm.denormal_fpenv'] = ir.Attribute.parse(
        '#llvm.denormal_fpenv<default_output_mode = preservesign, '
        'default_input_mode = preservesign, float_output_mode = preservesign, '
        'float_input_mode = preservesign>')
    # Preserve the stock pipeline and all existing target options.
    gpu_module = owner.operation.parent
    assert gpu_module.name == 'gpu.module'
    targets = []
    for attribute in ir.ArrayAttr(gpu_module.attributes['targets']):
        text = str(attribute)
        assert text.startswith('#rocdl.target<') and 'gfx1250' in text
        assert 'triple =' not in text, text
        text = text.replace('<', '<triple = "amdgpu12.50-amd-amdhsa", ', 1)
        targets.append(ir.Attribute.parse(text))
    gpu_module.attributes['targets'] = ir.ArrayAttr.get(targets)
    pointer = llvm.call_intrinsic(ir.Type.parse("!llvm.ptr<4>"),
                                  "llvm.amdgcn.kernarg.segment.ptr", [], [], [])
    return llvm.PtrToIntOp(T.i64, pointer).result


# A terminal body may mutate these real live-ins. Tied early-clobber outputs
# prevent a compiler value from being assumed unchanged. High-bank scratch has
# no live SSA value after the ASM; its fixed output reserves the native bank.
CONSTRAINTS = ",".join(
    ["=&{s[0:1]}", "=&{v0}"]
    + ["=&{s["+str(x)+":"+str(x+1)+"]}" for x in range(2, 14, 2)]
    + ["=&{s14}", "=&{s15}"]
    + ["=&{s["+str(x)+":"+str(x+1)+"]}" for x in range(16, 32, 2)]
    + ["=&{s104}", "=&{V[924:927]}"]
    + [str(x) for x in range(19)]
    + ["~{s"+str(x)+"}" for x in range(32, 104)]
    + ["~{v"+str(x)+"}" for x in range(1, 256)]
    + ["~{scc}", "~{vcc}", "~{exec}", "~{memory}"]
)
RESULT_TYPE = '!llvm.struct<(i64, i32, i64, i64, i64, i64, i64, i64, i32, i32, i64, i64, i64, i64, i64, i64, i64, i64, i32, vector<4xi32>)>'


def _pointer_bits(value):
    return fx.Int64(fx.ptrtoint(value)).ir_value()


# Native PS has FP_ROUND=0/FP_DENORM=0. Explicit state initialization avoids
# inheriting a different compiler descriptor float mode. These are ISA state
# instructions, not descriptor-byte patches (CDNA5 ISA7.2.4).
# The intact native body normalizes s1 before its first explicit load.
# The state-only prefix does not read s1, so it needs no duplicate mask.
PREFIX_LINES = []
# Hardware native kernarg preload maps raw DWORD0..29 into s2..31. Rebuild that
# exact live-in map from the actual kernarg pointer; no field is reinterpreted.
# REPLAY_MODE may change after S_WAIT_IDLE (SH#65 section6.9). Keep
# a separate NOP before bank reset (CDNA5 ISA5.7.2). Alignment adds
# only non-memory NOPs after the reset; the full native body is intact.
PREFIX_LINES += ["s_wait_idle",
                 "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 25, 1), 0",
                 "s_nop 0", "s_set_vgpr_msb 0"]
ASM_PREFIX = "\n".join(PREFIX_LINES) + "\n"
# The largest native prefetch ends at body+61568; the intact body is
# 60988B. This suffix supplies the required580B after its S_ENDPGM.
ASM_SUFFIX = ".rept 145\ns_code_end\n.endr\n"


@cache
def build_main_full_physical29(device, width=HIDDEN, repeats=20,
                              quantize=False, has_post=True, identity_pre=False,
                              native_hip=False, max_clusters=16):
    """Preserve the full ASM PS physical29 caller signature and geometry."""
    assert width == HIDDEN and repeats == 20
    assert quantize and has_post and not identity_pre and not native_hip
    assert max_clusters == 16
    assert 's_clause' not in ASM_BODY

    @fx.struct
    class Scratch:
        values: fx.Array[fx.BFloat16, LDS_ELEMENTS, 16]

    @flyc.kernel(known_block_size=(128, 1, 1))
    def mhc_ps_mxfp8_full_native_physical29_masked_preload_local_r7(
        residual: fx.Pointer,
        sublayer: fx.Pointer,
        post_mix: fx.Pointer,
        comb_mix: fx.Pointer,
        pre_mix: fx.Pointer,
        fn_packed: fx.Pointer,
        tokens: fx.Int32,
        split_arg: fx.Int32,
        residual_out: fx.Pointer,
        post_out: fx.Pointer,
        comb_out: fx.Pointer,
        layer_input: fx.Pointer,
        next_pre: fx.Pointer,
        hc_scale: fx.Pointer,
        hc_base: fx.Pointer,
        norm_weight: fx.Pointer,
        partials: fx.Pointer,
        counters: fx.Pointer,
        hidden_arg: fx.Int32,
        rms_eps: fx.Float32,
        pre_eps: fx.Float32,
        sinkhorn_eps: fx.Float32,
        post_mult: fx.Float32,
        norm_eps: fx.Float32,
        sinkhorn_repeat: fx.Int32,
        tail_token0: fx.Int32,
        quant_out: fx.Pointer,
        quant_scale: fx.Pointer,
        scale_row_major: fx.Uint8,
    ):
        raw_kernarg = _kernarg_pointer()
        thread_x = fx.Int32(fx.thread_idx.x).ir_value()
        shared = fx.SharedAllocator().allocate(Scratch)
        tile = shared.values.peek().view(fx.make_layout(LDS_ELEMENTS, 1))
        pointer = fx.to_llvm_ptr(fx.add_offset(fx.get_iter(tile), 0))
        shared_address = llvm.PtrToIntOp(T.i32, pointer).result
        # The fixed high output preserves the native 928-VGPR allocation.
        llvm.inline_asm(
            ir.Type.parse(RESULT_TYPE),
            [raw_kernarg, thread_x,
             _pointer_bits(residual), _pointer_bits(sublayer), _pointer_bits(post_mix),
             _pointer_bits(comb_mix), _pointer_bits(pre_mix), _pointer_bits(fn_packed),
             tokens.ir_value(), split_arg.ir_value(), _pointer_bits(residual_out),
             _pointer_bits(post_out), _pointer_bits(comb_out), _pointer_bits(layer_input),
             _pointer_bits(next_pre), _pointer_bits(hc_scale), _pointer_bits(hc_base),
             _pointer_bits(norm_weight), shared_address],
            ASM_PREFIX + "s_branch .L_p046_ps_body\n.p2align 7\n"
            ".L_p046_ps_body:\n" + ASM_BODY + "\n" + ASM_SUFFIX,
            CONSTRAINTS,
            has_side_effects=True,
        )

    @flyc.jit
    def launch_asm(
        residual: fx.Pointer,
        sublayer: fx.Pointer,
        post_mix: fx.Pointer,
        comb_mix: fx.Pointer,
        pre_mix: fx.Pointer,
        fn_packed: fx.Pointer,
        tokens: fx.Int32,
        split_arg: fx.Int32,
        residual_out: fx.Pointer,
        post_out: fx.Pointer,
        comb_out: fx.Pointer,
        layer_input: fx.Pointer,
        next_pre: fx.Pointer,
        hc_scale: fx.Pointer,
        hc_base: fx.Pointer,
        norm_weight: fx.Pointer,
        partials: fx.Pointer,
        counters: fx.Pointer,
        hidden_arg: fx.Int32,
        rms_eps: fx.Float32,
        pre_eps: fx.Float32,
        sinkhorn_eps: fx.Float32,
        post_mult: fx.Float32,
        norm_eps: fx.Float32,
        sinkhorn_repeat: fx.Int32,
        tail_token0: fx.Int32,
        quant_out: fx.Pointer,
        quant_scale: fx.Pointer,
        scale_row_major: fx.Uint8,
        stream: fx.Stream,
    ):
        clusters = fx.min((tokens + TILE - 1) // TILE, fx.Int32(max_clusters))
        mhc_ps_mxfp8_full_native_physical29_masked_preload_local_r7(
            residual, sublayer, post_mix, comb_mix, pre_mix,
            fn_packed, tokens, split_arg, residual_out, post_out,
            comb_out, layer_input, next_pre, hc_scale, hc_base,
            norm_weight, partials, counters, hidden_arg, rms_eps,
            pre_eps, sinkhorn_eps, post_mult, norm_eps, sinkhorn_repeat,
            tail_token0, quant_out, quant_scale, scale_row_major,
        ).launch(
            grid=(clusters * SPLITS, 1, 1), block=(128, 1, 1),
            cluster=(SPLITS, 1, 1), stream=stream)

    launch_asm.native_geometry = "native/tile64/block128/cluster16/persistent16/global-token-partials"
    launch_asm.native_overlap_implemented = True
    launch_asm.max_clusters = max_clusters
    launch_asm.rms_uses_rounded_post = False
    launch_asm.main_logical_fields = 29
    launch_asm.main_physical_arguments = 29
    launch_asm.main_argument_passing = "separate/physical29"
    launch_asm.expected_main_kernarg_bytes = 192
    launch_asm.main_record_layout = "natural/physical29/192B/align8/i8_at184/tail7"
    return launch_asm


# Preserve the private factory compatibility name; it always selects physical29.
build_main_full_packed192 = build_main_full_physical29
