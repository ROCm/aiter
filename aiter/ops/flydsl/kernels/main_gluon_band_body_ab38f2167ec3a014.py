# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Complete frozen main assembler, independently compiled by FlyDSL."""

NATIVE_BODY = r"""
s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 25, 1), 1
s_mov_b64 s[64:65], 0
v_nop
global_prefetch_b8 v0, s[64:65] scope:SCOPE_SE
s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2
s_mov_b32 s35, s8
s_mov_b32 s17, s11
s_mov_b32 s25, s12
s_mov_b32 s34, s9
s_mov_b32 s8, s13
s_add_co_i32 s0, s35, 63
s_bfe_u32 s67, ttmp8, 0x50019
s_ashr_i32 s1, s0, 31
s_abs_i32 s9, ttmp9
s_lshr_b32 s1, s1, 26
s_mov_b32 s59, 0
s_add_co_i32 s1, s0, s1
s_mov_b32 s0, 1
s_ashr_i32 s1, s1, 6
s_mov_b32 s16, 16
s_abs_i32 s11, s1
s_mov_b32 s12, 0x7510000
s_cvt_f32_u32 s13, s11
s_xor_b32 s14, ttmp9, s1
s_sub_co_i32 s15, 0, s11
s_ashr_i32 s21, s14, 31
v_s_rcp_f32 s13, s13
v_lshlrev_b32_e32 v1, 8, v0
s_set_vgpr_msb 64
v_and_b32_e32 v1 /*v257*/, 16, v0
s_set_vgpr_msb 0x4000
v_lshl_or_b32 v0, s67, 12, v0
s_set_vgpr_msb 64
v_and_b32_e32 v2 /*v258*/, 0xf00, v1
s_set_vgpr_msb 0x4010
s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
v_and_or_b32 v0, 0x1010, v0, v2 /*v258*/
v_lshrrev_b32_e32 v1, 4, v0
s_mul_f32 s13, s13, 0x4f7ffffe
s_mov_b32 s14, s17
s_mov_b32 s19, s59
s_mov_b32 s24, 32
s_cvt_u32_f32 s13, s13
s_mov_b32 s22, s25
s_mov_b32 s31, s59
s_mov_b32 s36, s0
s_mul_i32 s15, s15, s13
s_mov_b32 s20, s12
s_mul_hi_u32 s15, s13, s15
s_mov_b32 s27, s59
s_add_co_i32 s13, s13, s15
s_mov_b32 s52, s0
s_mul_hi_u32 s13, s9, s13
s_mov_b32 s40, s0
s_mul_i32 s15, s13, s11
s_add_co_i32 s18, s13, 1
s_sub_co_i32 s9, s9, s15
s_mov_b32 s44, s0
s_sub_co_i32 s15, s9, s11
s_cmp_ge_u32 s9, s11
s_mov_b32 s48, s0
s_cselect_b32 s13, s18, s13
s_cselect_b32 s9, s15, s9
s_add_co_i32 s15, s13, 1
s_cmp_ge_u32 s9, s11
s_mov_b32 s28, s0
s_cselect_b32 s9, s15, s13
s_ashr_i32 s11, s17, 31
s_xor_b32 s9, s9, s21
s_and_b32 s18, s11, 0xffff
s_sub_co_i32 s9, s9, s21
s_mov_b32 s15, s18
s_mul_i32 s1, s9, s1
s_max_i32 s62, s10, 0
s_sub_co_i32 s66, ttmp9, s1
s_and_b32 s21, s67, 3
s_lshl_b32 s60, s66, 6
s_lshl_b32 s33, s21, 4
s_mul_i32 s38, s60, s17
s_sub_co_i32 s1, s35, s60
s_ashr_i32 s39, s38, 31
s_max_i32 s63, s1, 0
s_lshl_b64 s[38:39], s[38:39], 1
s_lshr_b64 s[42:43], s[62:63], 16
s_add_nc_u64 s[46:47], s[2:3], s[38:39]
s_and_b32 s11, s42, 0x7fff
s_bitset1_b32 s47, 31
s_lshr_b32 s1, s42, 16
s_and_b32 s61, s63, 0x7fff0000
s_mul_i32 s57, s21, 0x880
s_or_b32 s2, s1, s61
s_lshl1_add_u32 s1, s57, 0x21ff0
s_sub_co_i32 s2, s2, s33
s_lshl_b32 s58, s21, 5
s_max_i32 s23, s2, 0
s_mul_u64 s[64:65], s[14:15], s[58:59]
s_lshl_b32 s13, s62, 16
s_add_nc_u64 s[2:3], s[46:47], s[64:65]
s_lshl_b32 s14, s23, 16
s_lshr_b32 s15, s23, 16
s_or_b32 s14, s14, s11
s_bitset1_b32 s15, 23
s_lshl_b32 s56, s9, 7
tensor_load_to_lds s[0:3], s[12:19]
v_and_b32_e32 v1, 0x1f0, v1
s_set_vgpr_msb 0x1040
s_delay_alu instid0(VALU_DEP_1)
v_add_nc_u32_e32 v0 /*v256*/, v1, v0
s_mul_i32 s2, s56, s25
s_sub_co_i32 s11, s34, s56
s_ashr_i32 s3, s2, 31
s_ashr_i32 s9, s25, 31
s_lshl_b64 s[2:3], s[2:3], 1
s_and_b32 s26, s9, 0xffff
s_add_nc_u64 s[4:5], s[4:5], s[2:3]
s_mov_b32 s23, s26
s_bitset1_b32 s5, 31
s_max_i32 s3, s11, 0
s_mov_b32 s2, s62
s_and_b32 s29, s3, 0x7fff0000
s_lshr_b64 s[2:3], s[2:3], 16
s_mul_i32 s9, s21, 0x1100
s_and_b32 s41, s2, 0x7fff
s_lshr_b32 s2, s2, 16
s_lshl1_add_u32 s37, s9, 0
s_or_b32 s2, s2, s29
s_lshl_b32 s30, s21, 6
s_sub_co_i32 s21, s2, s58
s_mul_u64 s[2:3], s[22:23], s[30:31]
s_max_i32 s21, s21, 0
s_add_nc_u64 s[38:39], s[4:5], s[2:3]
s_lshl_b32 s22, s21, 16
s_lshr_b32 s21, s21, 16
s_or_b32 s22, s22, s41
s_or_b32 s23, s21, 0x800000
s_mov_b32 s21, s13
s_add_nc_u64 s[30:31], s[46:47], 0x100
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[20:27]
s_set_vgpr_msb 0x4044
v_add_nc_u32_e32 v12 /*v268*/, 0, v0 /*v256*/
s_add_co_i32 s53, s1, 0x4400
s_add_nc_u64 s[54:55], s[30:31], s[64:65]
s_add_nc_u64 s[4:5], s[4:5], 0x100
s_wait_tensorcnt 0xa
tensor_load_to_lds s[52:55], s[12:19]
s_add_co_i32 s41, s37, 0x8800
s_add_nc_u64 s[42:43], s[4:5], s[2:3]
s_add_nc_u64 s[30:31], s[30:31], 0x100
s_wait_tensorcnt 0xa
tensor_load_to_lds s[40:43], s[20:27]
s_add_co_i32 s45, s1, 0x8800
s_add_nc_u64 s[46:47], s[30:31], s[64:65]
s_add_nc_u64 s[4:5], s[4:5], 0x100
s_wait_tensorcnt 0xa
tensor_load_to_lds s[44:47], s[12:19]
s_add_co_i32 s49, s37, 0x11000
s_add_nc_u64 s[50:51], s[4:5], s[2:3]
s_lshl_b32 s29, s67, 11
s_wait_tensorcnt 0xa
tensor_load_to_lds s[48:51], s[20:27]
s_wait_tensorcnt 0x4
s_barrier_signal -1
s_and_b32 s43, s29, 0x1000
s_add_nc_u64 s[40:41], s[30:31], 0x100
s_add_co_i32 s29, s1, 0xcc00
s_add_nc_u64 s[30:31], s[40:41], s[64:65]
s_add_co_i32 s45, s10, 0x7f
s_and_b32 s42, s11, 0xffff0000
s_ashr_i32 s38, s45, 31
s_add_nc_u64 s[4:5], s[4:5], 0x100
s_set_vgpr_msb 0x4405
v_or3_b32 v0, v2 /*v258*/, v1 /*v257*/, s43
s_set_vgpr_msb 0x500
s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)
v_lshrrev_b32_e32 v1, 4, v0
s_lshr_b32 s38, s38, 25
v_and_b32_e32 v1, 0x1f0, v1
s_add_co_i32 s38, s45, s38
s_add_co_i32 s37, s37, 0x19800
s_ashr_i32 s44, s38, 7
s_add_nc_u64 s[38:39], s[4:5], s[2:3]
s_set_vgpr_msb 64
v_add_nc_u32_e32 v3 /*v259*/, v1, v0
s_add_nc_u64 s[4:5], s[4:5], 0x100
s_add_nc_u64 s[40:41], s[40:41], 0x100
s_cmp_lt_i32 s45, 0x300
s_set_vgpr_msb 0x4005
v_add_nc_u32_e32 v0, 0x21ff0, v3 /*v259*/
v_add3_u32 v208, 0, v3 /*v259*/, 0x263f0
s_barrier_wait -1
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[2:5], v12 /*v268*/
ds_load_b128 v[6:9], v12 /*v268*/ offset:32
s_set_vgpr_msb 0x541
ds_load_b128 v[4:7] /*v[260:263]*/, v12 /*v268*/ offset:64
ds_load_b128 v[8:11] /*v[264:267]*/, v12 /*v268*/ offset:96
s_set_vgpr_msb 0x4101
ds_load_b128 v[64:67], v12 /*v268*/ offset:128
ds_load_b128 v[68:71], v12 /*v268*/ offset:160
ds_load_b128 v[88:91], v12 /*v268*/ offset:192
ds_load_b128 v[92:95], v12 /*v268*/ offset:224
ds_load_b128 v[72:75], v12 /*v268*/ offset:8704
s_set_vgpr_msb 0x100
ds_load_b128 v[10:13], v0
ds_load_b128 v[14:17], v0 offset:32
s_set_vgpr_msb 1
ds_load_b128 v[76:79], v12 /*v268*/ offset:8736
ds_load_b128 v[80:83], v12 /*v268*/ offset:17408
ds_load_b128 v[84:87], v12 /*v268*/ offset:17440
ds_load_b128 v[96:99], v12 /*v268*/ offset:26112
ds_load_b128 v[100:103], v12 /*v268*/ offset:26144
s_set_vgpr_msb 0x100
ds_load_b128 v[104:107], v0 offset:8704
ds_load_b128 v[108:111], v0 offset:8736
ds_load_b128 v[112:115], v0 offset:64
ds_load_b128 v[116:119], v0 offset:96
ds_load_b128 v[120:123], v0 offset:128
ds_load_b128 v[124:127], v0 offset:160
ds_load_b128 v[160:163], v0 offset:192
ds_load_b128 v[164:167], v0 offset:224
ds_load_b128 v[128:131], v0 offset:8768
ds_load_b128 v[132:135], v0 offset:8800
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[56:63], v[2:9], v[10:17], 0
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[48:55], v[72:79], v[10:17], 0
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[40:47], v[80:87], v[10:17], 0
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[24:31], v[96:103], v[10:17], 0
s_wait_alu depctr_va_vdst(3)
s_set_vgpr_msb 1
ds_load_b128 v[136:139], v12 /*v268*/ offset:8768
ds_load_b128 v[140:143], v12 /*v268*/ offset:8800
ds_load_b128 v[144:147], v12 /*v268*/ offset:17472
ds_load_b128 v[148:151], v12 /*v268*/ offset:17504
ds_load_b128 v[152:155], v12 /*v268*/ offset:26176
ds_load_b128 v[156:159], v12 /*v268*/ offset:26208
s_set_vgpr_msb 0x100
ds_load_b128 v[168:171], v0 offset:8832
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[16:23], v[2:9], v[104:111], 0
ds_load_b128 v[172:175], v0 offset:8864
ds_load_b128 v[176:179], v0 offset:8896
ds_load_b128 v[180:183], v0 offset:8928
s_set_vgpr_msb 1
ds_load_b128 v[184:187], v12 /*v268*/ offset:8832
ds_load_b128 v[188:191], v12 /*v268*/ offset:8864
ds_load_b128 v[192:195], v12 /*v268*/ offset:8896
ds_load_b128 v[196:199], v12 /*v268*/ offset:8928
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[32:39], v[72:79], v[104:111], 0
s_wait_alu depctr_va_vdst(0)
s_set_vgpr_msb 1
ds_load_b128 v[72:75], v12 /*v268*/ offset:17536
ds_load_b128 v[76:79], v12 /*v268*/ offset:17568
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[8:15], v[80:87], v[104:111], 0
s_wait_alu depctr_vm_vsrc(6)
v_wmma_f32_16x16x32_bf16 v[0:7], v[96:103], v[104:111], 0
s_set_vgpr_msb 1
s_wait_dscnt 0x16
v_wmma_f32_16x16x32_bf16 v[56:63], v[4:11] /*v[260:267]*/, v[112:119], v[56:63]
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[16:23], v[4:11] /*v[260:267]*/, v[128:135], v[16:23]
s_set_vgpr_msb 0x100
s_delay_alu instid0(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[56:63], v[64:71], v[120:127], v[56:63]
s_wait_alu depctr_va_vdst(3)
s_set_vgpr_msb 1
ds_load_b128 v[96:99], v12 /*v268*/ offset:17600
ds_load_b128 v[100:103], v12 /*v268*/ offset:17632
ds_load_b128 v[80:83], v12 /*v268*/ offset:26240
s_set_vgpr_msb 0x100
s_wait_dscnt 0x11
v_wmma_f32_16x16x32_bf16 v[48:55], v[136:143], v[112:119], v[48:55]
s_set_vgpr_msb 1
ds_load_b128 v[84:87], v12 /*v268*/ offset:26272
ds_load_b128 v[200:203], v12 /*v268*/ offset:26304
ds_load_b128 v[204:207], v12 /*v268*/ offset:26336
tensor_load_to_lds s[28:31], s[12:19]
s_set_vgpr_msb 0x100
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[40:47], v[144:151], v[112:119], v[40:47]
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[20:27]
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[24:31], v[152:159], v[112:119], v[24:31]
v_wmma_f32_16x16x32_bf16 v[32:39], v[136:143], v[128:135], v[32:39]
v_wmma_f32_16x16x32_bf16 v[8:15], v[144:151], v[128:135], v[8:15]
v_wmma_f32_16x16x32_bf16 v[0:7], v[152:159], v[128:135], v[0:7]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[48:55], v[184:191], v[120:127], v[48:55]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[40:47], v[72:79], v[120:127], v[40:47]
s_wait_tensorcnt 0x4
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[24:31], v[80:87], v[120:127], v[24:31]
v_wmma_f32_16x16x32_bf16 v[16:23], v[64:71], v[168:175], v[16:23]
v_wmma_f32_16x16x32_bf16 v[32:39], v[184:191], v[168:175], v[32:39]
v_wmma_f32_16x16x32_bf16 v[8:15], v[72:79], v[168:175], v[8:15]
s_barrier_wait -1
v_wmma_f32_16x16x32_bf16 v[0:7], v[80:87], v[168:175], v[0:7]
ds_load_b128 v[104:107], v208
ds_load_b128 v[108:111], v208 offset:32
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[80:83], v208 offset:64
ds_load_b128 v[84:87], v208 offset:96
ds_load_b128 v[136:139], v208 offset:128
ds_load_b128 v[140:143], v208 offset:160
ds_load_b128 v[72:75], v208 offset:192
v_wmma_f32_16x16x32_bf16 v[56:63], v[88:95], v[160:167], v[56:63]
ds_load_b128 v[76:79], v208 offset:224
ds_load_b128 v[128:131], v208 offset:8704
ds_load_b128 v[132:135], v208 offset:8736
ds_load_b128 v[144:147], v208 offset:8768
ds_load_b128 v[148:151], v208 offset:8800
ds_load_b128 v[152:155], v208 offset:8832
ds_load_b128 v[156:159], v208 offset:8864
v_wmma_f32_16x16x32_bf16 v[48:55], v[192:199], v[160:167], v[48:55]
ds_load_b128 v[64:67], v208 offset:8896
ds_load_b128 v[68:71], v208 offset:8928
v_wmma_f32_16x16x32_bf16 v[40:47], v[96:103], v[160:167], v[40:47]
v_wmma_f32_16x16x32_bf16 v[24:31], v[200:207], v[160:167], v[24:31]
v_wmma_f32_16x16x32_bf16 v[16:23], v[88:95], v[176:183], v[16:23]
v_wmma_f32_16x16x32_bf16 v[32:39], v[192:199], v[176:183], v[32:39]
v_wmma_f32_16x16x32_bf16 v[8:15], v[96:103], v[176:183], v[8:15]
s_set_vgpr_msb 1
ds_load_b128 v[168:171], v12 /*v268*/ offset:34816
ds_load_b128 v[172:175], v12 /*v268*/ offset:34848
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[160:163], v12 /*v268*/ offset:34880
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[0:7], v[200:207], v[176:183], v[0:7]
s_set_vgpr_msb 1
ds_load_b128 v[164:167], v12 /*v268*/ offset:34912
s_wait_alu depctr_vm_vsrc(4)
ds_load_b128 v[208:211], v12 /*v268*/ offset:34944
ds_load_b128 v[212:215], v12 /*v268*/ offset:34976
ds_load_b128 v[120:123], v12 /*v268*/ offset:35008
ds_load_b128 v[124:127], v12 /*v268*/ offset:35040
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[176:179], v12 /*v268*/ offset:43520
ds_load_b128 v[180:183], v12 /*v268*/ offset:43552
ds_load_b128 v[224:227], v12 /*v268*/ offset:43584
ds_load_b128 v[228:231], v12 /*v268*/ offset:43616
ds_load_b128 v[200:203], v12 /*v268*/ offset:43648
ds_load_b128 v[204:207], v12 /*v268*/ offset:43680
ds_load_b128 v[112:115], v12 /*v268*/ offset:43712
ds_load_b128 v[116:119], v12 /*v268*/ offset:43744
ds_load_b128 v[184:187], v12 /*v268*/ offset:52224
ds_load_b128 v[188:191], v12 /*v268*/ offset:52256
ds_load_b128 v[232:235], v12 /*v268*/ offset:52288
ds_load_b128 v[236:239], v12 /*v268*/ offset:52320
ds_load_b128 v[216:219], v12 /*v268*/ offset:52352
ds_load_b128 v[220:223], v12 /*v268*/ offset:52384
ds_load_b128 v[96:99], v12 /*v268*/ offset:52416
ds_load_b128 v[100:103], v12 /*v268*/ offset:52448
ds_load_b128 v[192:195], v12 /*v268*/ offset:60928
ds_load_b128 v[196:199], v12 /*v268*/ offset:60960
ds_load_b128 v[240:243], v12 /*v268*/ offset:60992
ds_load_b128 v[244:247], v12 /*v268*/ offset:61024
ds_load_b128 v[248:251], v12 /*v268*/ offset:61056
ds_load_b128 v[252:255], v12 /*v268*/ offset:61088
ds_load_b128 v[88:91], v12 /*v268*/ offset:61120
ds_load_b128 v[92:95], v12 /*v268*/ offset:61152
s_set_vgpr_msb 0x100
s_cbranch_scc1 .Lp0103_gluon_band_bb0_4
s_lshr_b64 s[22:23], s[10:11], 16
s_mov_b32 s27, 0
s_lshl_b32 s21, s10, 16
s_mov_b32 s20, s12
s_max_i32 s0, s44, 6
s_mov_b32 s36, 2
s_mov_b32 s28, 1
s_lshr_b32 s23, s22, 16
s_lshl_b32 s22, s22, 16
s_sub_co_i32 s37, 0, s0
s_or_b32 s23, s23, s42
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_max_i32 s23, s23, 0
s_lshr_b64 s[30:31], s[22:23], 16
s_and_b32 s22, s23, 0x7fff0000
s_and_b32 s23, s30, 0x7fff
s_lshr_b32 s29, s30, 16
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_or_b32 s29, s29, s22
s_sub_co_i32 s22, s29, s58
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_max_i32 s22, s22, 0
s_lshl_b32 s29, s22, 16
s_lshr_b32 s30, s22, 16
s_or_b32 s22, s29, s23
s_or_b32 s23, s30, 0x800000
s_wait_dscnt 0x0
.Lp0103_gluon_band_bb0_2:
s_wait_dscnt 0x2c
v_wmma_f32_16x16x32_bf16 v[56:63], v[168:175], v[104:111], v[56:63]
s_add_nc_u64 s[30:31], s[40:41], s[64:65]
s_add_co_i32 s29, s36, 2
s_and_b32 s38, s36, 3
s_and_b32 s29, s29, 3
s_lshl_b32 s39, s38, 14
s_lshl_b32 s45, s29, 14
s_lshl_b32 s46, s29, 10
s_wait_dscnt 0x2a
v_wmma_f32_16x16x32_bf16 v[48:55], v[176:183], v[104:111], v[48:55]
s_add_co_i32 s45, s45, 0x21ff0
s_lshl_b32 s47, s29, 15
s_add_co_i32 s45, s45, s46
s_lshl_b32 s46, s29, 11
s_lshl1_add_u32 s29, s57, s45
s_add_co_i32 s47, s47, s46
s_add_co_i32 s39, s39, 0x21ff0
s_wait_dscnt 0x28
v_wmma_f32_16x16x32_bf16 v[40:47], v[184:191], v[104:111], v[40:47]
s_lshl_b32 s45, s38, 10
s_lshl_b32 s46, s38, 15
s_wait_alu depctr_vm_vsrc(0)
s_set_vgpr_msb 0x50
v_add3_u32 v4 /*v260*/, s39, s45, v3 /*v259*/
s_set_vgpr_msb 0x5000
s_wait_dscnt 0x26
v_wmma_f32_16x16x32_bf16 v[24:31], v[192:199], v[104:111], v[24:31]
s_lshl_b32 s38, s38, 11
s_add_nc_u64 s[40:41], s[40:41], 0x100
s_set_vgpr_msb 0x50
v_add3_u32 v5 /*v261*/, s46, s38, v0 /*v256*/
s_set_vgpr_msb 0x5000
s_wait_dscnt 0x24
v_wmma_f32_16x16x32_bf16 v[16:23], v[168:175], v[128:135], v[16:23]
s_add_co_i32 s36, s36, 1
v_wmma_f32_16x16x32_bf16 v[32:39], v[176:183], v[128:135], v[32:39]
s_add_co_i32 s38, s37, s36
v_wmma_f32_16x16x32_bf16 v[8:15], v[184:191], v[128:135], v[8:15]
v_wmma_f32_16x16x32_bf16 v[0:7], v[192:199], v[128:135], v[0:7]
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[56:63], v[160:167], v[80:87], v[56:63]
v_wmma_f32_16x16x32_bf16 v[48:55], v[224:231], v[80:87], v[48:55]
v_wmma_f32_16x16x32_bf16 v[40:47], v[232:239], v[80:87], v[40:47]
v_wmma_f32_16x16x32_bf16 v[24:31], v[240:247], v[80:87], v[24:31]
s_barrier_wait -1
tensor_load_to_lds s[28:31], s[12:19]
v_wmma_f32_16x16x32_bf16 v[16:23], v[160:167], v[144:151], v[16:23]
s_add_nc_u64 s[30:31], s[4:5], s[2:3]
v_wmma_f32_16x16x32_bf16 v[32:39], v[224:231], v[144:151], v[32:39]
s_lshl1_add_u32 s29, s9, s47
s_add_nc_u64 s[4:5], s[4:5], 0x100
s_wait_tensorcnt 0xa
tensor_load_to_lds s[28:31], s[20:27]
v_wmma_f32_16x16x32_bf16 v[8:15], v[232:239], v[144:151], v[8:15]
s_wait_tensorcnt 0x4
s_barrier_signal -1
s_cmp_lg_u32 s38, -3
v_wmma_f32_16x16x32_bf16 v[0:7], v[240:247], v[144:151], v[0:7]
v_wmma_f32_16x16x32_bf16 v[56:63], v[208:215], v[136:143], v[56:63]
v_wmma_f32_16x16x32_bf16 v[48:55], v[200:207], v[136:143], v[48:55]
v_wmma_f32_16x16x32_bf16 v[40:47], v[216:223], v[136:143], v[40:47]
v_wmma_f32_16x16x32_bf16 v[24:31], v[248:255], v[136:143], v[24:31]
s_barrier_wait -1
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 1
ds_load_b128 v[104:107], v4 /*v260*/
ds_load_b128 v[108:111], v4 /*v260*/ offset:32
ds_load_b128 v[168:171], v5 /*v261*/
ds_load_b128 v[172:175], v5 /*v261*/ offset:32
ds_load_b128 v[176:179], v5 /*v261*/ offset:8704
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[16:23], v[208:215], v[152:159], v[16:23]
s_set_vgpr_msb 1
ds_load_b128 v[180:183], v5 /*v261*/ offset:8736
s_wait_alu depctr_va_vdst(14)
ds_load_b128 v[184:187], v5 /*v261*/ offset:17408
ds_load_b128 v[188:191], v5 /*v261*/ offset:17440
s_wait_alu depctr_va_vdst(13)
ds_load_b128 v[192:195], v5 /*v261*/ offset:26112
ds_load_b128 v[196:199], v5 /*v261*/ offset:26144
ds_load_b128 v[128:131], v4 /*v260*/ offset:8704
ds_load_b128 v[132:135], v4 /*v260*/ offset:8736
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[32:39], v[200:207], v[152:159], v[32:39]
s_wait_alu depctr_va_vdst(10)
s_set_vgpr_msb 1
ds_load_b128 v[80:83], v4 /*v260*/ offset:64
ds_load_b128 v[84:87], v4 /*v260*/ offset:96
s_wait_alu depctr_va_vdst(9)
ds_load_b128 v[160:163], v5 /*v261*/ offset:64
ds_load_b128 v[164:167], v5 /*v261*/ offset:96
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[8:15], v[216:223], v[152:159], v[8:15]
v_wmma_f32_16x16x32_bf16 v[0:7], v[248:255], v[152:159], v[0:7]
v_wmma_f32_16x16x32_bf16 v[56:63], v[120:127], v[72:79], v[56:63]
v_wmma_f32_16x16x32_bf16 v[48:55], v[112:119], v[72:79], v[48:55]
v_wmma_f32_16x16x32_bf16 v[40:47], v[96:103], v[72:79], v[40:47]
v_wmma_f32_16x16x32_bf16 v[24:31], v[88:95], v[72:79], v[24:31]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 1
ds_load_b128 v[224:227], v5 /*v261*/ offset:8768
ds_load_b128 v[228:231], v5 /*v261*/ offset:8800
s_wait_alu depctr_va_vdst(13)
ds_load_b128 v[232:235], v5 /*v261*/ offset:17472
ds_load_b128 v[236:239], v5 /*v261*/ offset:17504
s_wait_alu depctr_va_vdst(12)
ds_load_b128 v[240:243], v5 /*v261*/ offset:26176
ds_load_b128 v[244:247], v5 /*v261*/ offset:26208
ds_load_b128 v[144:147], v4 /*v260*/ offset:8768
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[16:23], v[120:127], v[64:71], v[16:23]
s_set_vgpr_msb 1
ds_load_b128 v[148:151], v4 /*v260*/ offset:8800
s_wait_alu depctr_va_vdst(9)
ds_load_b128 v[136:139], v4 /*v260*/ offset:128
ds_load_b128 v[140:143], v4 /*v260*/ offset:160
s_wait_alu depctr_va_vdst(8)
ds_load_b128 v[208:211], v5 /*v261*/ offset:128
ds_load_b128 v[212:215], v5 /*v261*/ offset:160
s_wait_alu depctr_va_vdst(7)
ds_load_b128 v[200:203], v5 /*v261*/ offset:8832
ds_load_b128 v[204:207], v5 /*v261*/ offset:8864
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[32:39], v[112:119], v[64:71], v[32:39]
s_wait_alu depctr_va_vdst(7)
s_set_vgpr_msb 1
ds_load_b128 v[216:219], v5 /*v261*/ offset:17536
ds_load_b128 v[220:223], v5 /*v261*/ offset:17568
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[8:15], v[96:103], v[64:71], v[8:15]
v_wmma_f32_16x16x32_bf16 v[0:7], v[88:95], v[64:71], v[0:7]
s_wait_alu depctr_va_vdst(8)
s_set_vgpr_msb 1
ds_load_b128 v[248:251], v5 /*v261*/ offset:26240
ds_load_b128 v[252:255], v5 /*v261*/ offset:26272
ds_load_b128 v[152:155], v4 /*v260*/ offset:8832
ds_load_b128 v[156:159], v4 /*v260*/ offset:8864
s_wait_alu depctr_va_vdst(4)
ds_load_b128 v[72:75], v4 /*v260*/ offset:192
ds_load_b128 v[76:79], v4 /*v260*/ offset:224
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[120:123], v5 /*v261*/ offset:192
ds_load_b128 v[124:127], v5 /*v261*/ offset:224
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[112:115], v5 /*v261*/ offset:8896
ds_load_b128 v[116:119], v5 /*v261*/ offset:8928
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[96:99], v5 /*v261*/ offset:17600
ds_load_b128 v[100:103], v5 /*v261*/ offset:17632
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[88:91], v5 /*v261*/ offset:26304
ds_load_b128 v[92:95], v5 /*v261*/ offset:26336
ds_load_b128 v[64:67], v4 /*v260*/ offset:8896
ds_load_b128 v[68:71], v4 /*v260*/ offset:8928
s_set_vgpr_msb 0x100
s_cbranch_scc1 .Lp0103_gluon_band_bb0_2
s_add_co_i32 s12, s36, 2
s_add_co_i32 s0, s0, -4
s_and_b32 s20, s12, 3
s_branch .Lp0103_gluon_band_bb0_5
.Lp0103_gluon_band_bb0_4:
s_mov_b32 s20, s59
.Lp0103_gluon_band_bb0_5:
s_wait_dscnt 0x0
s_barrier_signal -1
s_lshl_b32 s12, s67, 5
v_wmma_f32_16x16x32_bf16 v[56:63], v[168:175], v[104:111], v[56:63]
s_lshl_b32 s13, s44, 7
s_set_vgpr_msb 0x55
v_and_or_b32 v1 /*v257*/, s12, 32, v1 /*v257*/
s_delay_alu instid0(VALU_DEP_1)
v_or3_b32 v1 /*v257*/, v1 /*v257*/, v2 /*v258*/, s43
s_set_vgpr_msb 0x5500
v_wmma_f32_16x16x32_bf16 v[48:55], v[176:183], v[104:111], v[48:55]
s_set_vgpr_msb 0x44
s_delay_alu instid0(VALU_DEP_1)
v_lshrrev_b32_e32 v2 /*v258*/, 4, v1 /*v257*/
s_set_vgpr_msb 0x4400
v_wmma_f32_16x16x32_bf16 v[40:47], v[184:191], v[104:111], v[40:47]
s_mov_b32 s16, 16
s_set_vgpr_msb 0x44
v_and_b32_e32 v2 /*v258*/, 0x1f0, v2 /*v258*/
s_lshl_b32 s14, s20, 14
s_mov_b32 s19, 0
s_lshl_b32 s15, s20, 10
s_add_nc_u64 s[30:31], s[40:41], s[64:65]
s_mov_b32 s28, 1
s_set_vgpr_msb 0x4400
v_wmma_f32_16x16x32_bf16 v[24:31], v[192:199], v[104:111], v[24:31]
s_mov_b32 s12, 0x7510000
s_set_vgpr_msb 0x54
v_add3_u32 v1 /*v257*/, 0, v1 /*v257*/, v2 /*v258*/
s_add_co_i32 s21, s0, 1
s_and_b32 s22, s0, 3
s_and_b32 s21, s21, 3
s_xor_b32 s22, s22, 2
s_lshl_b32 s23, s21, 14
s_set_vgpr_msb 0x5400
v_wmma_f32_16x16x32_bf16 v[16:23], v[168:175], v[128:135], v[16:23]
s_barrier_wait -1
s_add_co_i32 s23, s23, 0x21ff0
s_lshl_b32 s24, s21, 10
s_sub_co_i32 s10, s10, s13
s_set_vgpr_msb 0x50
v_add3_u32 v2 /*v258*/, s23, s24, v3 /*v259*/
s_set_vgpr_msb 0x5000
v_wmma_f32_16x16x32_bf16 v[32:39], v[176:183], v[128:135], v[32:39]
s_lshl_b32 s13, s21, 15
v_wmma_f32_16x16x32_bf16 v[8:15], v[184:191], v[128:135], v[8:15]
s_lshl_b32 s21, s21, 11
s_addk_co_i32 s10, 0x80
s_wait_alu depctr_vm_vsrc(0)
s_set_vgpr_msb 0x50
v_add3_u32 v4 /*v260*/, s13, s21, v0 /*v256*/
s_set_vgpr_msb 0x5000
v_wmma_f32_16x16x32_bf16 v[0:7], v[192:199], v[128:135], v[0:7]
s_lshl_b32 s13, s22, 14
s_lshl_b32 s21, s22, 10
s_add_co_i32 s13, s13, 0x21ff0
s_add_co_i32 s14, s14, 0x21ff0
v_wmma_f32_16x16x32_bf16 v[56:63], v[160:167], v[80:87], v[56:63]
s_add_co_i32 s23, s14, s15
s_set_vgpr_msb 0x50
v_add3_u32 v5 /*v261*/, s13, s21, v3 /*v259*/
s_set_vgpr_msb 0x5000
v_wmma_f32_16x16x32_bf16 v[48:55], v[224:231], v[80:87], v[48:55]
s_lshl_b32 s13, s22, 15
s_lshl_b32 s14, s22, 11
s_max_i32 s62, s10, 0
s_set_vgpr_msb 0x50
v_add3_u32 v6 /*v262*/, s13, s14, v0 /*v256*/
s_set_vgpr_msb 0x5000
v_wmma_f32_16x16x32_bf16 v[40:47], v[232:239], v[80:87], v[40:47]
s_add_co_i32 s0, s0, -1
v_wmma_f32_16x16x32_bf16 v[24:31], v[240:247], v[80:87], v[24:31]
s_and_b32 s0, s0, 3
s_lshr_b64 s[14:15], s[62:63], 16
s_lshl_b32 s13, s0, 14
s_lshl_b32 s15, s0, 10
s_add_co_i32 s13, s13, 0x21ff0
s_and_b32 s21, s14, 0x7fff
s_lshr_b32 s14, s14, 16
v_wmma_f32_16x16x32_bf16 v[16:23], v[160:167], v[144:151], v[16:23]
s_or_b32 s14, s14, s61
s_set_vgpr_msb 0x50
v_add3_u32 v3 /*v259*/, s13, s15, v3 /*v259*/
s_set_vgpr_msb 0x5000
v_wmma_f32_16x16x32_bf16 v[32:39], v[224:231], v[144:151], v[32:39]
s_lshl_b32 s13, s0, 15
s_lshl_b32 s0, s0, 11
s_lshl1_add_u32 s29, s57, s23
s_set_vgpr_msb 0x50
v_add3_u32 v0 /*v256*/, s13, s0, v0 /*v256*/
s_set_vgpr_msb 0x5000
v_wmma_f32_16x16x32_bf16 v[8:15], v[232:239], v[144:151], v[8:15]
s_sub_co_i32 s0, s14, s33
v_wmma_f32_16x16x32_bf16 v[0:7], v[240:247], v[144:151], v[0:7]
s_max_i32 s0, s0, 0
s_lshl_b32 s13, s62, 16
s_lshl_b32 s14, s0, 16
s_lshr_b32 s0, s0, 16
s_or_b32 s14, s14, s21
s_or_b32 s15, s0, 0x800000
s_lshl_b32 s0, s20, 15
v_wmma_f32_16x16x32_bf16 v[56:63], v[208:215], v[136:143], v[56:63]
s_lshl_b32 s20, s20, 11
tensor_load_to_lds s[28:31], s[12:19]
v_wmma_f32_16x16x32_bf16 v[48:55], v[200:207], v[136:143], v[48:55]
s_mov_b32 s24, 32
s_lshr_b64 s[14:15], s[10:11], 16
s_add_co_i32 s0, s0, s20
s_lshr_b32 s11, s14, 16
s_and_b32 s10, s10, 0xffff
v_wmma_f32_16x16x32_bf16 v[40:47], v[216:223], v[136:143], v[40:47]
s_or_b32 s11, s11, s42
s_lshl_b32 s13, s14, 16
s_max_i32 s11, s11, 0
s_or_b32 s13, s13, s10
s_and_b32 s17, s11, 0x7fff0000
s_max_i32 s10, s13, 0
s_lshl1_add_u32 s29, s9, s0
v_wmma_f32_16x16x32_bf16 v[24:31], v[248:255], v[136:143], v[24:31]
s_lshr_b64 s[14:15], s[10:11], 16
s_add_nc_u64 s[30:31], s[4:5], s[2:3]
s_and_b32 s0, s14, 0x7fff
s_lshr_b32 s2, s14, 16
s_lshl_b32 s21, s10, 16
s_or_b32 s2, s2, s17
s_ashr_i32 s4, s8, 31
v_wmma_f32_16x16x32_bf16 v[16:23], v[208:215], v[152:159], v[16:23]
s_sub_co_i32 s2, s2, s58
s_bitset1_b32 s7, 31
s_max_i32 s2, s2, 0
s_mov_b32 s20, s12
s_lshl_b32 s3, s2, 16
s_lshr_b32 s2, s2, 16
s_or_b32 s22, s3, s0
v_wmma_f32_16x16x32_bf16 v[32:39], v[200:207], v[152:159], v[32:39]
s_or_b32 s23, s2, 0x800000
s_lshr_b64 s[2:3], s[34:35], 16
s_and_b32 s0, s35, 0xffff0000
s_mov_b32 s27, s19
s_ashr_i32 s61, s60, 31
s_wait_tensorcnt 0xa
tensor_load_to_lds s[28:31], s[20:27]
v_wmma_f32_16x16x32_bf16 v[8:15], v[216:223], v[152:159], v[8:15]
s_wait_tensorcnt 0x4
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[0:7], v[248:255], v[152:159], v[0:7]
s_ashr_i32 s57, s56, 31
s_and_b32 s9, s4, 0xffff
s_lshr_b32 s3, s2, 16
s_mul_u64 s[4:5], s[8:9], s[60:61]
s_or_b32 s3, s3, s0
s_mul_u64 s[10:11], s[8:9], s[58:59]
s_add_nc_u64 s[4:5], s[4:5], s[56:57]
v_wmma_f32_16x16x32_bf16 v[56:63], v[120:127], v[72:79], v[56:63]
s_sub_co_i32 s0, s3, s60
s_lshl_b64 s[4:5], s[4:5], 1
s_max_i32 s0, s0, 0
s_add_nc_u64 s[4:5], s[4:5], s[6:7]
s_mov_b32 s17, s8
s_cmp_gt_i32 s66, -1
s_add_nc_u64 s[30:31], s[4:5], s[10:11]
v_wmma_f32_16x16x32_bf16 v[48:55], v[112:119], v[72:79], v[48:55]
s_mov_b32 s18, s9
s_cselect_b32 s3, s0, 0
s_and_b32 s0, s34, 0xffff
s_lshl_b32 s2, s2, 16
s_delay_alu instid0(SALU_CYCLE_1) | instskip(SKIP_2) | instid1(SALU_CYCLE_1)
s_or_b32 s2, s2, s0
v_wmma_f32_16x16x32_bf16 v[40:47], v[96:103], v[72:79], v[40:47]
s_sub_co_i32 s0, s2, s56
s_max_i32 s0, s0, 0
s_cmp_gt_i32 s56, -1
s_cselect_b32 s2, s0, 0
s_and_b32 s4, s3, 0x7fff0000
v_wmma_f32_16x16x32_bf16 v[24:31], v[88:95], v[72:79], v[24:31]
s_add_co_i32 s29, s1, 0xfffde010
s_barrier_wait -1
s_wait_alu depctr_va_vdst(0)
s_set_vgpr_msb 1
ds_load_b128 v[72:75], v2 /*v258*/
s_lshr_b64 s[0:1], s[2:3], 16
s_and_b32 s1, s2, 0xffff
ds_load_b128 v[76:79], v2 /*v258*/ offset:32
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[16:23], v[120:127], v[64:71], v[16:23]
s_lshl_b32 s2, s0, 16
s_lshr_b32 s0, s0, 16
s_set_vgpr_msb 1
ds_load_b128 v[80:83], v4 /*v260*/
ds_load_b128 v[84:87], v4 /*v260*/ offset:32
s_or_b32 s2, s2, s1
s_or_b32 s0, s0, s4
ds_load_b128 v[104:107], v4 /*v260*/ offset:8704
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[32:39], v[112:119], v[64:71], v[32:39]
s_sub_co_i32 s0, s0, s33
s_min_u32 s1, s2, 0x80
s_set_vgpr_msb 1
ds_load_b128 v[108:111], v4 /*v260*/ offset:8736
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[112:115], v4 /*v260*/ offset:17408
s_max_i32 s0, s0, 0
s_lshl_b32 s13, s1, 16
ds_load_b128 v[116:119], v4 /*v260*/ offset:17440
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[8:15], v[96:103], v[64:71], v[8:15]
s_lshl_b32 s14, s0, 16
s_lshr_b32 s0, s0, 16
s_wait_alu depctr_va_vdst(0)
s_set_vgpr_msb 1
ds_load_b128 v[96:99], v4 /*v260*/ offset:26112
ds_load_b128 v[100:103], v4 /*v260*/ offset:26144
s_or_b32 s15, s0, 0x880000
ds_load_b128 v[120:123], v2 /*v258*/ offset:8704
ds_load_b128 v[124:127], v2 /*v258*/ offset:8736
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[0:7], v[88:95], v[64:71], v[0:7]
s_wait_alu depctr_va_vdst(0)
s_set_vgpr_msb 1
ds_load_b128 v[64:67], v2 /*v258*/ offset:64
ds_load_b128 v[68:71], v2 /*v258*/ offset:96
ds_load_b128 v[88:91], v4 /*v260*/ offset:64
ds_load_b128 v[92:95], v4 /*v260*/ offset:96
ds_load_b128 v[128:131], v2 /*v258*/ offset:128
ds_load_b128 v[132:135], v2 /*v258*/ offset:160
ds_load_b128 v[136:139], v2 /*v258*/ offset:192
s_set_vgpr_msb 0x100
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[56:63], v[80:87], v[72:79], v[56:63]
s_set_vgpr_msb 1
ds_load_b128 v[144:147], v4 /*v260*/ offset:8768
ds_load_b128 v[148:151], v4 /*v260*/ offset:8800
ds_load_b128 v[140:143], v2 /*v258*/ offset:224
s_set_vgpr_msb 0x100
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[48:55], v[104:111], v[72:79], v[48:55]
s_set_vgpr_msb 1
ds_load_b128 v[152:155], v4 /*v260*/ offset:17472
ds_load_b128 v[156:159], v4 /*v260*/ offset:17504
ds_load_b128 v[160:163], v2 /*v258*/ offset:8768
s_set_vgpr_msb 0x100
s_wait_dscnt 0x11
v_wmma_f32_16x16x32_bf16 v[40:47], v[112:119], v[72:79], v[40:47]
s_set_vgpr_msb 1
ds_load_b128 v[168:171], v4 /*v260*/ offset:26176
ds_load_b128 v[172:175], v4 /*v260*/ offset:26208
ds_load_b128 v[164:167], v2 /*v258*/ offset:8800
ds_load_b128 v[176:179], v2 /*v258*/ offset:8832
ds_load_b128 v[180:183], v2 /*v258*/ offset:8864
s_set_vgpr_msb 0x100
s_wait_dscnt 0x14
v_wmma_f32_16x16x32_bf16 v[24:31], v[96:103], v[72:79], v[24:31]
s_wait_alu depctr_va_vdst(0)
s_set_vgpr_msb 1
ds_load_b128 v[72:75], v2 /*v258*/ offset:8896
ds_load_b128 v[76:79], v2 /*v258*/ offset:8928
ds_load_b128 v[184:187], v4 /*v260*/ offset:128
ds_load_b128 v[188:191], v4 /*v260*/ offset:160
ds_load_b128 v[192:195], v4 /*v260*/ offset:192
s_set_vgpr_msb 0x100
s_wait_dscnt 0x17
v_wmma_f32_16x16x32_bf16 v[16:23], v[80:87], v[120:127], v[16:23]
v_wmma_f32_16x16x32_bf16 v[32:39], v[104:111], v[120:127], v[32:39]
v_wmma_f32_16x16x32_bf16 v[8:15], v[112:119], v[120:127], v[8:15]
v_wmma_f32_16x16x32_bf16 v[0:7], v[96:103], v[120:127], v[0:7]
s_set_vgpr_msb 1
ds_load_b128 v[196:199], v4 /*v260*/ offset:224
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[80:83], v4 /*v260*/ offset:8832
ds_load_b128 v[84:87], v4 /*v260*/ offset:8864
s_set_vgpr_msb 0x100
s_wait_dscnt 0x16
v_wmma_f32_16x16x32_bf16 v[56:63], v[88:95], v[64:71], v[56:63]
s_wait_alu depctr_va_vdst(1)
s_set_vgpr_msb 1
ds_load_b128 v[96:99], v4 /*v260*/ offset:8896
ds_load_b128 v[100:103], v4 /*v260*/ offset:8928
ds_load_b128 v[104:107], v4 /*v260*/ offset:17536
s_set_vgpr_msb 0x100
s_wait_dscnt 0x14
v_wmma_f32_16x16x32_bf16 v[48:55], v[144:151], v[64:71], v[48:55]
s_set_vgpr_msb 1
ds_load_b128 v[108:111], v4 /*v260*/ offset:17568
ds_load_b128 v[112:115], v4 /*v260*/ offset:17600
ds_load_b128 v[116:119], v4 /*v260*/ offset:17632
s_set_vgpr_msb 0x100
s_wait_dscnt 0x14
v_wmma_f32_16x16x32_bf16 v[40:47], v[152:159], v[64:71], v[40:47]
s_set_vgpr_msb 1
ds_load_b128 v[120:123], v4 /*v260*/ offset:26240
ds_load_b128 v[124:127], v4 /*v260*/ offset:26272
ds_load_b128 v[200:203], v4 /*v260*/ offset:26304
ds_load_b128 v[204:207], v4 /*v260*/ offset:26336
s_set_vgpr_msb 0x100
s_wait_dscnt 0x15
v_wmma_f32_16x16x32_bf16 v[24:31], v[168:175], v[64:71], v[24:31]
s_wait_dscnt 0x14
v_wmma_f32_16x16x32_bf16 v[16:23], v[88:95], v[160:167], v[16:23]
v_wmma_f32_16x16x32_bf16 v[32:39], v[144:151], v[160:167], v[32:39]
v_wmma_f32_16x16x32_bf16 v[8:15], v[152:159], v[160:167], v[8:15]
v_wmma_f32_16x16x32_bf16 v[0:7], v[168:175], v[160:167], v[0:7]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[56:63], v[184:191], v[128:135], v[56:63]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[48:55], v[80:87], v[128:135], v[48:55]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[40:47], v[104:111], v[128:135], v[40:47]
s_wait_tensorcnt 0x2
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[24:31], v[120:127], v[128:135], v[24:31]
v_wmma_f32_16x16x32_bf16 v[16:23], v[184:191], v[176:183], v[16:23]
v_wmma_f32_16x16x32_bf16 v[32:39], v[80:87], v[176:183], v[32:39]
v_wmma_f32_16x16x32_bf16 v[8:15], v[104:111], v[176:183], v[8:15]
s_barrier_wait -1
v_wmma_f32_16x16x32_bf16 v[0:7], v[120:127], v[176:183], v[0:7]
s_wait_alu depctr_va_vdst(12)
s_set_vgpr_msb 1
ds_load_b128 v[64:67], v5 /*v261*/
ds_load_b128 v[68:71], v5 /*v261*/ offset:32
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[80:83], v6 /*v262*/
ds_load_b128 v[84:87], v6 /*v262*/ offset:32
ds_load_b128 v[88:91], v5 /*v261*/ offset:64
ds_load_b128 v[92:95], v5 /*v261*/ offset:96
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[104:107], v5 /*v261*/ offset:128
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[56:63], v[192:199], v[136:143], v[56:63]
s_wait_alu depctr_va_vdst(1)
s_set_vgpr_msb 1
ds_load_b128 v[120:123], v6 /*v262*/ offset:8704
ds_load_b128 v[124:127], v6 /*v262*/ offset:8736
ds_load_b128 v[108:111], v5 /*v261*/ offset:160
ds_load_b128 v[128:131], v5 /*v261*/ offset:192
ds_load_b128 v[132:135], v5 /*v261*/ offset:224
ds_load_b128 v[144:147], v5 /*v261*/ offset:8704
ds_load_b128 v[148:151], v5 /*v261*/ offset:8736
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[48:55], v[96:103], v[136:143], v[48:55]
s_set_vgpr_msb 1
ds_load_b128 v[152:155], v6 /*v262*/ offset:17408
ds_load_b128 v[156:159], v6 /*v262*/ offset:17440
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[40:47], v[112:119], v[136:143], v[40:47]
v_wmma_f32_16x16x32_bf16 v[24:31], v[200:207], v[136:143], v[24:31]
v_wmma_f32_16x16x32_bf16 v[16:23], v[192:199], v[72:79], v[16:23]
v_wmma_f32_16x16x32_bf16 v[32:39], v[96:103], v[72:79], v[32:39]
v_wmma_f32_16x16x32_bf16 v[8:15], v[112:119], v[72:79], v[8:15]
s_wait_alu depctr_va_vdst(1)
s_set_vgpr_msb 1
ds_load_b128 v[96:99], v6 /*v262*/ offset:26112
ds_load_b128 v[100:103], v6 /*v262*/ offset:26144
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[112:115], v5 /*v261*/ offset:8768
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[0:7], v[200:207], v[72:79], v[0:7]
s_wait_alu depctr_va_vdst(0)
s_set_vgpr_msb 1
ds_load_b128 v[72:75], v6 /*v262*/ offset:64
ds_load_b128 v[76:79], v6 /*v262*/ offset:96
ds_load_b128 v[116:119], v5 /*v261*/ offset:8800
ds_load_b128 v[136:139], v5 /*v261*/ offset:8832
ds_load_b128 v[140:143], v5 /*v261*/ offset:8864
ds_load_b128 v[160:163], v5 /*v261*/ offset:8896
ds_load_b128 v[164:167], v5 /*v261*/ offset:8928
s_set_vgpr_msb 0x100
s_wait_dscnt 0x16
v_wmma_f32_16x16x32_bf16 v[56:63], v[80:87], v[64:71], v[56:63]
s_set_vgpr_msb 1
ds_load_b128 v[168:171], v6 /*v262*/ offset:8768
ds_load_b128 v[172:175], v6 /*v262*/ offset:8800
ds_load_b128 v[176:179], v6 /*v262*/ offset:128
ds_load_b128 v[180:183], v6 /*v262*/ offset:160
ds_load_b128 v[184:187], v6 /*v262*/ offset:192
ds_load_b128 v[188:191], v6 /*v262*/ offset:224
s_set_vgpr_msb 0x100
s_wait_dscnt 0x17
v_wmma_f32_16x16x32_bf16 v[48:55], v[120:127], v[64:71], v[48:55]
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[40:47], v[152:159], v[64:71], v[40:47]
v_wmma_f32_16x16x32_bf16 v[16:23], v[80:87], v[144:151], v[16:23]
v_wmma_f32_16x16x32_bf16 v[32:39], v[120:127], v[144:151], v[32:39]
v_wmma_f32_16x16x32_bf16 v[8:15], v[152:159], v[144:151], v[8:15]
s_wait_alu depctr_va_vdst(2)
s_set_vgpr_msb 1
ds_load_b128 v[80:83], v6 /*v262*/ offset:17472
ds_load_b128 v[84:87], v6 /*v262*/ offset:17504
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[120:123], v6 /*v262*/ offset:26176
s_set_vgpr_msb 0x100
s_wait_dscnt 0x11
v_wmma_f32_16x16x32_bf16 v[24:31], v[96:103], v[64:71], v[24:31]
s_set_vgpr_msb 1
ds_load_b128 v[124:127], v6 /*v262*/ offset:26208
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[64:67], v6 /*v262*/ offset:8832
ds_load_b128 v[68:71], v6 /*v262*/ offset:8864
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[0:7], v[96:103], v[144:151], v[0:7]
s_wait_alu depctr_va_vdst(0)
s_set_vgpr_msb 1
ds_load_b128 v[96:99], v6 /*v262*/ offset:8896
ds_load_b128 v[100:103], v6 /*v262*/ offset:8928
ds_load_b128 v[144:147], v6 /*v262*/ offset:17536
ds_load_b128 v[148:151], v6 /*v262*/ offset:17568
ds_load_b128 v[152:155], v6 /*v262*/ offset:17600
ds_load_b128 v[156:159], v6 /*v262*/ offset:17632
ds_load_b128 v[192:195], v6 /*v262*/ offset:26240
s_set_vgpr_msb 0x100
s_wait_dscnt 0x18
v_wmma_f32_16x16x32_bf16 v[56:63], v[72:79], v[88:95], v[56:63]
s_set_vgpr_msb 1
ds_load_b128 v[196:199], v6 /*v262*/ offset:26272
ds_load_b128 v[200:203], v6 /*v262*/ offset:26304
ds_load_b128 v[204:207], v6 /*v262*/ offset:26336
s_set_vgpr_msb 0x100
s_wait_dscnt 0x14
v_wmma_f32_16x16x32_bf16 v[48:55], v[168:175], v[88:95], v[48:55]
v_wmma_f32_16x16x32_bf16 v[16:23], v[72:79], v[112:119], v[16:23]
v_wmma_f32_16x16x32_bf16 v[32:39], v[168:175], v[112:119], v[32:39]
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[56:63], v[176:183], v[104:111], v[56:63]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[40:47], v[80:87], v[88:95], v[40:47]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[24:31], v[120:127], v[88:95], v[24:31]
v_wmma_f32_16x16x32_bf16 v[8:15], v[80:87], v[112:119], v[8:15]
s_wait_tensorcnt 0x0
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[0:7], v[120:127], v[112:119], v[0:7]
v_wmma_f32_16x16x32_bf16 v[48:55], v[64:71], v[104:111], v[48:55]
v_wmma_f32_16x16x32_bf16 v[40:47], v[144:151], v[104:111], v[40:47]
v_wmma_f32_16x16x32_bf16 v[24:31], v[192:199], v[104:111], v[24:31]
s_barrier_wait -1
v_wmma_f32_16x16x32_bf16 v[16:23], v[176:183], v[136:143], v[16:23]
s_wait_alu depctr_va_vdst(10)
s_set_vgpr_msb 1
ds_load_b128 v[72:75], v3 /*v259*/
ds_load_b128 v[76:79], v3 /*v259*/ offset:32
s_wait_alu depctr_va_vdst(5)
ds_load_b128 v[80:83], v3 /*v259*/ offset:64
ds_load_b128 v[84:87], v3 /*v259*/ offset:96
ds_load_b128 v[88:91], v3 /*v259*/ offset:128
ds_load_b128 v[92:95], v3 /*v259*/ offset:160
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[104:107], v3 /*v259*/ offset:192
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[32:39], v[64:71], v[136:143], v[32:39]
s_set_vgpr_msb 1
ds_load_b128 v[108:111], v3 /*v259*/ offset:224
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[64:67], v0 /*v256*/
ds_load_b128 v[68:71], v0 /*v256*/ offset:32
ds_load_b128 v[112:115], v0 /*v256*/ offset:64
ds_load_b128 v[116:119], v0 /*v256*/ offset:96
ds_load_b128 v[120:123], v0 /*v256*/ offset:128
ds_load_b128 v[124:127], v0 /*v256*/ offset:160
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[8:15], v[144:151], v[136:143], v[8:15]
s_wait_alu depctr_va_vdst(0)
s_set_vgpr_msb 1
ds_load_b128 v[144:147], v0 /*v256*/ offset:192
ds_load_b128 v[148:151], v0 /*v256*/ offset:224
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[0:7], v[192:199], v[136:143], v[0:7]
v_wmma_f32_16x16x32_bf16 v[56:63], v[184:191], v[128:135], v[56:63]
v_wmma_f32_16x16x32_bf16 v[48:55], v[96:103], v[128:135], v[48:55]
v_wmma_f32_16x16x32_bf16 v[40:47], v[152:159], v[128:135], v[40:47]
v_wmma_f32_16x16x32_bf16 v[24:31], v[200:207], v[128:135], v[24:31]
s_wait_alu depctr_va_vdst(0)
s_set_vgpr_msb 1
ds_load_b128 v[128:131], v0 /*v256*/ offset:8704
ds_load_b128 v[132:135], v0 /*v256*/ offset:8736
ds_load_b128 v[136:139], v0 /*v256*/ offset:8768
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[16:23], v[184:191], v[160:167], v[16:23]
s_set_vgpr_msb 1
ds_load_b128 v[140:143], v0 /*v256*/ offset:8800
ds_load_b128 v[168:171], v0 /*v256*/ offset:8832
ds_load_b128 v[172:175], v0 /*v256*/ offset:8864
ds_load_b128 v[176:179], v0 /*v256*/ offset:8896
ds_load_b128 v[180:183], v0 /*v256*/ offset:8928
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[184:187], v0 /*v256*/ offset:17408
ds_load_b128 v[188:191], v0 /*v256*/ offset:17440
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[32:39], v[96:103], v[160:167], v[32:39]
s_wait_alu depctr_va_vdst(0)
s_set_vgpr_msb 1
ds_load_b128 v[96:99], v0 /*v256*/ offset:26112
ds_load_b128 v[100:103], v0 /*v256*/ offset:26144
ds_load_b128 v[192:195], v3 /*v259*/ offset:8704
ds_load_b128 v[196:199], v3 /*v259*/ offset:8736
ds_load_b128 v[208:211], v3 /*v259*/ offset:8768
ds_load_b128 v[212:215], v3 /*v259*/ offset:8800
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[8:15], v[152:159], v[160:167], v[8:15]
v_wmma_f32_16x16x32_bf16 v[0:7], v[200:207], v[160:167], v[0:7]
s_wait_dscnt 0x16
v_wmma_f32_16x16x32_bf16 v[56:63], v[64:71], v[72:79], v[56:63]
s_wait_dscnt 0x14
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[56:63], v[112:119], v[80:87], v[56:63]
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[56:63], v[120:127], v[88:95], v[56:63]
s_wait_alu depctr_va_vdst(4)
s_set_vgpr_msb 1
ds_load_b128 v[152:155], v3 /*v259*/ offset:8832
ds_load_b128 v[156:159], v3 /*v259*/ offset:8864
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[160:163], v3 /*v259*/ offset:8896
s_set_vgpr_msb 0x100
s_wait_dscnt 0x11
v_wmma_f32_16x16x32_bf16 v[48:55], v[128:135], v[72:79], v[48:55]
s_set_vgpr_msb 1
ds_load_b128 v[200:203], v0 /*v256*/ offset:17472
ds_load_b128 v[204:207], v0 /*v256*/ offset:17504
ds_load_b128 v[164:167], v3 /*v259*/ offset:8928
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[56:63], v[144:151], v[104:111], v[56:63]
s_set_vgpr_msb 1
ds_load_b128 v[216:219], v0 /*v256*/ offset:17536
ds_load_b128 v[220:223], v0 /*v256*/ offset:17568
ds_load_b128 v[224:227], v0 /*v256*/ offset:17600
ds_load_b128 v[228:231], v0 /*v256*/ offset:17632
ds_load_b128 v[232:235], v0 /*v256*/ offset:26176
ds_load_b128 v[236:239], v0 /*v256*/ offset:26208
ds_load_b128 v[240:243], v0 /*v256*/ offset:26240
s_set_vgpr_msb 0x100
s_wait_dscnt 0x13
v_wmma_f32_16x16x32_bf16 v[40:47], v[184:191], v[72:79], v[40:47]
v_nop
v_nop
v_nop
v_cvt_pk_bf16_f32 v248, v56, v57
v_cvt_pk_bf16_f32 v249, v58, v59
s_set_vgpr_msb 1
ds_load_b128 v[244:247], v0 /*v256*/ offset:26272
s_set_vgpr_msb 0x100
v_cvt_pk_bf16_f32 v250, v60, v61
s_wait_alu depctr_va_vdst(1)
s_set_vgpr_msb 1
ds_load_b128 v[56:59], v0 /*v256*/ offset:26304
s_set_vgpr_msb 0x100
s_wait_dscnt 0x13
v_wmma_f32_16x16x32_bf16 v[24:31], v[96:103], v[72:79], v[24:31]
v_cvt_pk_bf16_f32 v251, v62, v63
s_wait_alu depctr_va_vdst(0)
s_set_vgpr_msb 1
ds_load_b128 v[60:63], v0 /*v256*/ offset:26336
s_set_vgpr_msb 0x100
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[16:23], v[64:71], v[192:199], v[16:23]
v_wmma_f32_16x16x32_bf16 v[32:39], v[128:135], v[192:199], v[32:39]
v_wmma_f32_16x16x32_bf16 v[8:15], v[184:191], v[192:199], v[8:15]
v_wmma_f32_16x16x32_bf16 v[0:7], v[96:103], v[192:199], v[0:7]
v_wmma_f32_16x16x32_bf16 v[48:55], v[136:143], v[80:87], v[48:55]
s_wait_dscnt 0xb
v_wmma_f32_16x16x32_bf16 v[40:47], v[200:207], v[80:87], v[40:47]
s_wait_dscnt 0x4
v_wmma_f32_16x16x32_bf16 v[24:31], v[232:239], v[80:87], v[24:31]
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[16:23], v[112:119], v[208:215], v[16:23]
v_wmma_f32_16x16x32_bf16 v[32:39], v[136:143], v[208:215], v[32:39]
v_wmma_f32_16x16x32_bf16 v[8:15], v[200:207], v[208:215], v[8:15]
v_wmma_f32_16x16x32_bf16 v[0:7], v[232:239], v[208:215], v[0:7]
v_wmma_f32_16x16x32_bf16 v[48:55], v[168:175], v[88:95], v[48:55]
s_barrier_wait -1
s_wait_alu depctr_va_vdst(11)
s_set_vgpr_msb 1
ds_store_b128 v1 /*v257*/, v[248:251]
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[40:47], v[216:223], v[88:95], v[40:47]
v_wmma_f32_16x16x32_bf16 v[24:31], v[240:247], v[88:95], v[24:31]
v_wmma_f32_16x16x32_bf16 v[16:23], v[120:127], v[152:159], v[16:23]
v_wmma_f32_16x16x32_bf16 v[32:39], v[168:175], v[152:159], v[32:39]
v_wmma_f32_16x16x32_bf16 v[8:15], v[216:223], v[152:159], v[8:15]
v_wmma_f32_16x16x32_bf16 v[0:7], v[240:247], v[152:159], v[0:7]
v_wmma_f32_16x16x32_bf16 v[48:55], v[176:183], v[104:111], v[48:55]
v_wmma_f32_16x16x32_bf16 v[40:47], v[224:231], v[104:111], v[40:47]
v_nop
v_nop
v_nop
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v48, v48, v49
v_cvt_pk_bf16_f32 v49, v50, v51
s_delay_alu instid0(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v50, v52, v53
v_cvt_pk_bf16_f32 v51, v54, v55
v_wmma_f32_16x16x32_bf16 v[24:31], v[56:63], v[104:111], v[24:31]
v_cvt_pk_bf16_f32 v40, v40, v41
v_cvt_pk_bf16_f32 v41, v42, v43
v_cvt_pk_bf16_f32 v42, v44, v45
v_cvt_pk_bf16_f32 v43, v46, v47
v_wmma_f32_16x16x32_bf16 v[16:23], v[144:151], v[160:167], v[16:23]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v24, v24, v25
v_cvt_pk_bf16_f32 v25, v26, v27
v_cvt_pk_bf16_f32 v26, v28, v29
v_cvt_pk_bf16_f32 v27, v30, v31
v_wmma_f32_16x16x32_bf16 v[32:39], v[176:183], v[160:167], v[32:39]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v16, v16, v17
v_cvt_pk_bf16_f32 v17, v18, v19
v_cvt_pk_bf16_f32 v18, v20, v21
v_cvt_pk_bf16_f32 v19, v22, v23
v_wmma_f32_16x16x32_bf16 v[8:15], v[224:231], v[160:167], v[8:15]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v20, v32, v33
v_cvt_pk_bf16_f32 v21, v34, v35
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 1
ds_store_b128 v1 /*v257*/, v[48:51] offset:64
s_set_vgpr_msb 0x100
v_cvt_pk_bf16_f32 v22, v36, v37
v_cvt_pk_bf16_f32 v23, v38, v39
v_wmma_f32_16x16x32_bf16 v[0:7], v[56:63], v[160:167], v[0:7]
v_cvt_pk_bf16_f32 v8, v8, v9
v_cvt_pk_bf16_f32 v9, v10, v11
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 1
ds_store_b128 v1 /*v257*/, v[40:43] offset:128
s_set_vgpr_msb 0x100
v_cvt_pk_bf16_f32 v10, v12, v13
v_cvt_pk_bf16_f32 v11, v14, v15
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 1
ds_store_b128 v1 /*v257*/, v[24:27] offset:192
s_set_vgpr_msb 0x100
v_cvt_pk_bf16_f32 v0, v0, v1
v_cvt_pk_bf16_f32 v1, v2, v3
v_cvt_pk_bf16_f32 v2, v4, v5
v_cvt_pk_bf16_f32 v3, v6, v7
s_wait_alu depctr_va_vdst(13)
s_set_vgpr_msb 1
ds_store_b128 v1 /*v257*/, v[16:19] offset:8704
s_wait_alu depctr_va_vdst(4)
ds_store_b128 v1 /*v257*/, v[8:11] offset:8832
ds_store_b128 v1 /*v257*/, v[20:23] offset:8768
s_wait_alu depctr_va_vdst(0)
ds_store_b128 v1 /*v257*/, v[0:3] offset:8896
s_wait_dscnt 0x0
s_barrier_signal -1
s_barrier_wait -1
tensor_store_from_lds s[28:31], s[12:19]
s_wait_tensorcnt 0x0
s_barrier_signal -1
s_barrier_wait -1
s_endpgm
"""
