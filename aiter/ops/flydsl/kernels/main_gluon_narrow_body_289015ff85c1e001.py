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
s_mov_b32 s25, s11
s_mov_b32 s17, s12
s_mov_b32 s34, s9
s_mov_b32 s8, s13
s_add_co_i32 s0, s35, 15
s_abs_i32 s9, ttmp9
s_ashr_i32 s1, s0, 31
s_mov_b32 s27, 0
s_lshr_b32 s1, s1, 28
s_mov_b32 s36, 1
s_add_co_i32 s0, s0, s1
s_mov_b32 s24, 16
s_ashr_i32 s11, s0, 4
s_mov_b32 s20, 0x7d10000
s_abs_i32 s13, s11
s_xor_b32 s0, ttmp9, s11
s_cvt_f32_u32 s1, s13
s_ashr_i32 s14, s0, 31
s_sub_co_i32 s0, 0, s13
s_mov_b32 s37, s27
v_s_rcp_f32 s1, s1
s_set_vgpr_msb 64
v_and_b32_e32 v11 /*v267*/, 15, v0
v_and_b32_e32 v9 /*v265*/, 16, v0
s_set_vgpr_msb 0x4044
s_delay_alu instid0(VALU_DEP_2)
v_lshlrev_b32_e32 v10 /*v266*/, 4, v11 /*v267*/
s_set_vgpr_msb 0x4411
s_delay_alu instid0(VALU_DEP_2)
v_lshl_or_b32 v0, v11 /*v267*/, 10, v9 /*v265*/
s_set_vgpr_msb 0x1144
s_delay_alu instid0(VALU_DEP_1)
v_add_nc_u32_e32 v8 /*v264*/, v0, v10 /*v266*/
s_mul_f32 s1, s1, 0x4f7ffffe
s_mov_b32 s49, 0x144f0
s_mov_b32 s45, 0x185f0
s_mov_b32 s41, 0x1c6f0
s_cvt_u32_f32 s15, s1
s_mov_b32 s1, 0x207f0
s_mov_b32 s48, s36
s_mov_b32 s12, s20
s_mul_i32 s0, s0, s15
s_mov_b32 s16, s24
s_mul_hi_u32 s0, s15, s0
s_mov_b32 s19, s27
s_add_co_i32 s15, s15, s0
s_mov_b32 s44, s36
s_mul_hi_u32 s15, s9, s15
s_mov_b32 s40, s36
s_mul_i32 s0, s15, s13
s_add_co_i32 s18, s15, 1
s_sub_co_i32 s9, s9, s0
s_mov_b32 s0, s36
s_sub_co_i32 s21, s9, s13
s_cmp_ge_u32 s9, s13
s_mov_b32 s29, 0x248f0
s_cselect_b32 s15, s18, s15
s_cselect_b32 s9, s21, s9
s_add_co_i32 s18, s15, 1
s_cmp_ge_u32 s9, s13
s_mov_b32 s28, s36
s_cselect_b32 s9, s18, s15
s_ashr_i32 s13, s25, 31
s_max_i32 s56, s10, 0
s_xor_b32 s9, s9, s14
s_and_b32 s26, s13, 0xffff
s_sub_co_i32 s9, s9, s14
s_lshl_b32 s21, s56, 16
s_mul_i32 s11, s9, s11
s_ashr_i32 s13, s17, 31
s_sub_co_i32 s33, ttmp9, s11
s_lshl_b32 s52, s9, 4
s_lshl_b32 s54, s33, 4
s_mul_i32 s14, s52, s17
s_mul_i32 s22, s54, s25
s_sub_co_i32 s9, s35, s54
s_ashr_i32 s23, s22, 31
s_max_i32 s57, s9, 0
s_lshl_b64 s[30:31], s[22:23], 1
s_lshr_b64 s[22:23], s[56:57], 16
s_add_nc_u64 s[38:39], s[2:3], s[30:31]
s_lshr_b32 s2, s57, 16
s_bitset1_b32 s39, 31
s_or_b32 s23, s2, 0x2000000
s_ashr_i32 s15, s14, 31
tensor_load_to_lds s[36:39], s[20:27]
s_set_vgpr_msb 0x4404
v_add_nc_u32_e32 v124, 0, v8 /*v264*/
v_add_nc_u32_e32 v168, 0x144f0, v8 /*v264*/
s_set_vgpr_msb 0x444
v_add_nc_u32_e32 v12 /*v268*/, 0x185f0, v8 /*v264*/
s_set_vgpr_msb 0x4400
s_delay_alu instid0(VALU_DEP_2)
v_add_nc_u32_e32 v200, 0xfffebb10, v168
s_lshl_b64 s[2:3], s[14:15], 1
s_sub_co_i32 s11, s34, s52
s_add_nc_u64 s[50:51], s[4:5], s[2:3]
s_and_b32 s18, s13, 0xffff
s_bitset1_b32 s51, 31
s_max_i32 s3, s11, 0
s_mov_b32 s2, s56
s_lshr_b32 s4, s3, 16
s_lshr_b64 s[14:15], s[2:3], 16
s_or_b32 s15, s4, 0x2000000
s_mov_b32 s13, s21
s_add_nc_u64 s[38:39], s[38:39], 0x400
s_wait_tensorcnt 0xa
tensor_load_to_lds s[48:51], s[12:19]
s_movk_i32 s37, 0x4100
s_add_nc_u64 s[46:47], s[50:51], 0x400
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[20:27]
s_wait_tensorcnt 0xa
tensor_load_to_lds s[44:47], s[12:19]
s_add_nc_u64 s[38:39], s[38:39], 0x400
s_mov_b32 s37, 0x8200
s_add_nc_u64 s[42:43], s[46:47], 0x400
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[20:27]
s_wait_tensorcnt 0xa
tensor_load_to_lds s[40:43], s[12:19]
s_add_nc_u64 s[38:39], s[38:39], 0x400
s_mov_b32 s37, 0xc300
s_add_nc_u64 s[2:3], s[42:43], 0x400
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[20:27]
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[12:19]
s_wait_tensorcnt 0x6
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[8:11], v124
ds_load_b128 v[12:15], v124 offset:32
ds_load_b128 v[16:19], v168
ds_load_b128 v[20:23], v168 offset:32
ds_load_b128 v[24:27], v124 offset:64
ds_load_b128 v[28:31], v124 offset:96
ds_load_b128 v[32:35], v168 offset:64
ds_load_b128 v[36:39], v168 offset:96
ds_load_b128 v[40:43], v124 offset:128
ds_load_b128 v[44:47], v124 offset:160
ds_load_b128 v[48:51], v124 offset:192
ds_load_b128 v[52:55], v124 offset:224
ds_load_b128 v[56:59], v124 offset:256
ds_load_b128 v[60:63], v124 offset:288
ds_load_b128 v[64:67], v124 offset:320
ds_load_b128 v[68:71], v124 offset:352
s_add_nc_u64 s[38:39], s[38:39], 0x400
s_mov_b32 s37, 0x10400
s_add_nc_u64 s[30:31], s[2:3], 0x400
s_add_co_i32 s0, s10, 0x1ff
s_and_b32 s4, s11, 0xffff0000
s_ashr_i32 s1, s0, 31
s_add_nc_u64 s[2:3], s[38:39], 0x400
s_lshr_b32 s1, s1, 23
s_add_nc_u64 s[42:43], s[30:31], 0x400
s_add_co_i32 s1, s0, s1
s_delay_alu instid0(SALU_CYCLE_1)
s_ashr_i32 s5, s1, 9
s_cmp_lt_i32 s0, 0xe00
ds_load_b128 v[72:75], v124 offset:384
ds_load_b128 v[76:79], v124 offset:416
ds_load_b128 v[80:83], v124 offset:448
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[0:7], v[16:23], v[8:15], 0
s_wait_dscnt 0xb
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[32:39], v[24:31], v[0:7]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[8:11], v168 offset:128
ds_load_b128 v[12:15], v168 offset:160
ds_load_b128 v[16:19], v168 offset:192
ds_load_b128 v[20:23], v168 offset:224
ds_load_b128 v[84:87], v124 offset:480
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[24:27], v124 offset:512
ds_load_b128 v[28:31], v124 offset:544
ds_load_b128 v[32:35], v124 offset:576
ds_load_b128 v[36:39], v124 offset:608
ds_load_b128 v[88:91], v124 offset:640
ds_load_b128 v[92:95], v124 offset:672
ds_load_b128 v[96:99], v124 offset:704
ds_load_b128 v[100:103], v124 offset:736
ds_load_b128 v[104:107], v124 offset:768
ds_load_b128 v[108:111], v124 offset:800
ds_load_b128 v[112:115], v124 offset:832
ds_load_b128 v[116:119], v124 offset:864
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[0:7], v[8:15], v[40:47], v[0:7]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[8:11], v168 offset:256
ds_load_b128 v[12:15], v168 offset:288
ds_load_b128 v[40:43], v124 offset:896
ds_load_b128 v[44:47], v124 offset:928
ds_load_b128 v[120:123], v124 offset:960
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[124:127], v124 offset:992
ds_load_b128 v[128:131], v168 offset:320
s_wait_dscnt 0x14
v_wmma_f32_16x16x32_bf16 v[0:7], v[16:23], v[48:55], v[0:7]
ds_load_b128 v[132:135], v168 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[16:19], v168 offset:384
ds_load_b128 v[20:23], v168 offset:416
ds_load_b128 v[48:51], v168 offset:448
ds_load_b128 v[52:55], v168 offset:480
ds_load_b128 v[136:139], v168 offset:512
ds_load_b128 v[140:143], v168 offset:544
ds_load_b128 v[144:147], v168 offset:576
ds_load_b128 v[148:151], v168 offset:608
ds_load_b128 v[152:155], v168 offset:640
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[0:7], v[8:15], v[56:63], v[0:7]
ds_load_b128 v[156:159], v168 offset:672
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[8:11], v168 offset:704
ds_load_b128 v[12:15], v168 offset:736
ds_load_b128 v[56:59], v168 offset:768
ds_load_b128 v[60:63], v168 offset:800
ds_load_b128 v[160:163], v168 offset:832
ds_load_b128 v[164:167], v168 offset:864
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[0:7], v[128:135], v[64:71], v[0:7]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[64:67], v168 offset:896
ds_load_b128 v[68:71], v168 offset:928
ds_load_b128 v[184:187], v168 offset:960
ds_load_b128 v[188:191], v168 offset:992
tensor_load_to_lds s[36:39], s[20:27]
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[0:7], v[16:23], v[72:79], v[0:7]
s_wait_tensorcnt 0xa
tensor_load_to_lds s[28:31], s[12:19]
s_wait_dscnt 0x10
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[48:55], v[80:87], v[0:7]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[0:7], v[136:143], v[24:31], v[0:7]
s_wait_dscnt 0xc
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[144:151], v[32:39], v[0:7]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[0:7], v[152:159], v[88:95], v[0:7]
s_wait_dscnt 0x8
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[8:15], v[96:103], v[0:7]
s_wait_tensorcnt 0x6
s_wait_dscnt 0x0
ds_load_b128 v[176:179], v200 offset:16640
ds_load_b128 v[180:183], v200 offset:16672
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[144:147], v200 offset:16704
ds_load_b128 v[148:151], v200 offset:16736
v_wmma_f32_16x16x32_bf16 v[0:7], v[56:63], v[104:111], v[0:7]
ds_load_b128 v[128:131], v200 offset:16768
ds_load_b128 v[132:135], v200 offset:16800
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[96:99], v200 offset:16832
ds_load_b128 v[100:103], v200 offset:16864
ds_load_b128 v[192:195], v200 offset:16896
ds_load_b128 v[196:199], v200 offset:16928
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[168:171], v200 offset:16960
v_wmma_f32_16x16x32_bf16 v[0:7], v[160:167], v[112:119], v[0:7]
ds_load_b128 v[172:175], v200 offset:16992
ds_load_b128 v[136:139], v200 offset:17024
ds_load_b128 v[140:143], v200 offset:17056
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[104:107], v200 offset:17088
ds_load_b128 v[108:111], v200 offset:17120
v_wmma_f32_16x16x32_bf16 v[0:7], v[64:71], v[40:47], v[0:7]
v_wmma_f32_16x16x32_bf16 v[0:7], v[184:191], v[120:127], v[0:7]
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[160:163], v200 offset:17152
ds_load_b128 v[164:167], v200 offset:17184
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[120:123], v200 offset:17216
ds_load_b128 v[124:127], v200 offset:17248
ds_load_b128 v[88:91], v200 offset:17280
ds_load_b128 v[92:95], v200 offset:17312
ds_load_b128 v[72:75], v200 offset:17344
ds_load_b128 v[76:79], v200 offset:17376
ds_load_b128 v[48:51], v200 offset:17408
ds_load_b128 v[52:55], v200 offset:17440
ds_load_b128 v[40:43], v200 offset:17472
ds_load_b128 v[44:47], v200 offset:17504
ds_load_b128 v[16:19], v200 offset:17536
ds_load_b128 v[20:23], v200 offset:17568
ds_load_b128 v[8:11], v200 offset:17600
ds_load_b128 v[12:15], v200 offset:17632
s_set_vgpr_msb 1
ds_load_b128 v[248:251], v12 /*v268*/
ds_load_b128 v[252:255], v12 /*v268*/ offset:32
ds_load_b128 v[240:243], v12 /*v268*/ offset:64
ds_load_b128 v[244:247], v12 /*v268*/ offset:96
ds_load_b128 v[216:219], v12 /*v268*/ offset:128
ds_load_b128 v[220:223], v12 /*v268*/ offset:160
ds_load_b128 v[208:211], v12 /*v268*/ offset:192
ds_load_b128 v[212:215], v12 /*v268*/ offset:224
s_set_vgpr_msb 0x141
ds_load_b128 v[0:3] /*v[256:259]*/, v12 /*v268*/ offset:256
ds_load_b128 v[4:7] /*v[260:263]*/, v12 /*v268*/ offset:288
s_set_vgpr_msb 0x4101
ds_load_b128 v[232:235], v12 /*v268*/ offset:320
ds_load_b128 v[236:239], v12 /*v268*/ offset:352
ds_load_b128 v[224:227], v12 /*v268*/ offset:384
ds_load_b128 v[228:231], v12 /*v268*/ offset:416
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[200:203], v12 /*v268*/ offset:448
ds_load_b128 v[204:207], v12 /*v268*/ offset:480
ds_load_b128 v[184:187], v12 /*v268*/ offset:512
ds_load_b128 v[188:191], v12 /*v268*/ offset:544
ds_load_b128 v[152:155], v12 /*v268*/ offset:576
ds_load_b128 v[156:159], v12 /*v268*/ offset:608
ds_load_b128 v[112:115], v12 /*v268*/ offset:640
ds_load_b128 v[116:119], v12 /*v268*/ offset:672
ds_load_b128 v[80:83], v12 /*v268*/ offset:704
ds_load_b128 v[84:87], v12 /*v268*/ offset:736
ds_load_b128 v[64:67], v12 /*v268*/ offset:768
ds_load_b128 v[68:71], v12 /*v268*/ offset:800
ds_load_b128 v[56:59], v12 /*v268*/ offset:832
ds_load_b128 v[60:63], v12 /*v268*/ offset:864
ds_load_b128 v[32:35], v12 /*v268*/ offset:896
ds_load_b128 v[36:39], v12 /*v268*/ offset:928
ds_load_b128 v[24:27], v12 /*v268*/ offset:960
ds_load_b128 v[28:31], v12 /*v268*/ offset:992
s_set_vgpr_msb 0x100
s_cbranch_scc1 .Lp0103_gluon_band_bb0_4
s_lshr_b64 s[14:15], s[10:11], 16
s_mov_b32 s19, 0
s_lshl_b32 s13, s10, 16
s_mov_b32 s12, s20
s_mov_b32 s16, s24
s_max_i32 s1, s5, 7
s_mov_b32 s9, 5
s_mov_b32 s0, 1
s_lshr_b32 s15, s14, 16
s_lshl_b32 s30, s14, 16
s_add_co_i32 s36, s1, -5
s_mov_b32 s28, s0
s_or_b32 s15, s15, s4
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_max_i32 s31, s15, 0
s_lshr_b64 s[14:15], s[30:31], 16
s_lshr_b32 s1, s31, 16
s_delay_alu instid0(SALU_CYCLE_1)
s_or_b32 s15, s1, 0x2000000
s_wait_dscnt 0x0
.Lp0103_gluon_band_bb0_2:
s_wait_dscnt 0x3c
v_wmma_f32_16x16x32_bf16 v[0:7], v[248:255], v[176:183], v[0:7]
s_mul_hi_u32 s1, s9, 0xcccccccd
s_add_co_i32 s28, s28, 1
s_lshr_b32 s1, s1, 2
s_mul_hi_u32 s29, s28, 0xcccccccd
s_mul_i32 s1, s1, 5
s_lshr_b32 s29, s29, 2
s_sub_co_i32 s1, s9, s1
s_wait_dscnt 0x38
v_wmma_f32_16x16x32_bf16 v[0:7], v[240:247], v[144:151], v[0:7]
s_mulk_i32 s1, 0x4100
s_mul_i32 s29, s29, 5
s_add_co_i32 s41, s1, 0x144f0
s_sub_co_i32 s29, s28, s29
s_mov_b32 s40, s0
s_mulk_i32 s29, 0x4100
s_add_co_i32 s9, s9, 1
s_wait_dscnt 0x34
v_wmma_f32_16x16x32_bf16 v[0:7], v[216:223], v[128:135], v[0:7]
s_cmp_lg_u32 s28, s36
s_wait_alu depctr_vm_vsrc(0)
s_set_vgpr_msb 0x54
v_add3_u32 v12 /*v268*/, 0, s29, v8 /*v264*/
s_delay_alu instid0(VALU_DEP_1)
v_add_nc_u32_e32 v13 /*v269*/, 0x144f0, v12 /*v268*/
s_set_vgpr_msb 0x5400
s_wait_dscnt 0x30
v_wmma_f32_16x16x32_bf16 v[0:7], v[208:215], v[96:103], v[0:7]
s_set_vgpr_msb 1
s_wait_dscnt 0x2c
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[0:7] /*v[256:263]*/, v[192:199], v[0:7]
s_set_vgpr_msb 0x100
s_wait_dscnt 0x28
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[232:239], v[168:175], v[0:7]
s_wait_dscnt 0x24
v_wmma_f32_16x16x32_bf16 v[0:7], v[224:231], v[136:143], v[0:7]
s_wait_dscnt 0x20
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_4) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[200:207], v[104:111], v[0:7]
s_wait_dscnt 0x0
tensor_load_to_lds s[0:3], s[20:27]
s_wait_tensorcnt 0xa
tensor_load_to_lds s[40:43], s[12:19]
v_wmma_f32_16x16x32_bf16 v[0:7], v[184:191], v[160:167], v[0:7]
s_wait_tensorcnt 0x6
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[152:159], v[120:127], v[0:7]
s_add_nc_u64 s[2:3], s[2:3], 0x400
s_wait_alu depctr_va_vdst(6)
s_set_vgpr_msb 1
ds_load_b128 v[176:179], v12 /*v268*/
ds_load_b128 v[180:183], v12 /*v268*/ offset:32
s_add_nc_u64 s[42:43], s[42:43], 0x400
ds_load_b128 v[248:251], v13 /*v269*/
ds_load_b128 v[252:255], v13 /*v269*/ offset:32
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[0:7], v[112:119], v[88:95], v[0:7]
s_set_vgpr_msb 1
ds_load_b128 v[144:147], v12 /*v268*/ offset:64
ds_load_b128 v[148:151], v12 /*v268*/ offset:96
ds_load_b128 v[240:243], v13 /*v269*/ offset:64
ds_load_b128 v[244:247], v13 /*v269*/ offset:96
ds_load_b128 v[128:131], v12 /*v268*/ offset:128
ds_load_b128 v[132:135], v12 /*v268*/ offset:160
ds_load_b128 v[216:219], v13 /*v269*/ offset:128
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[0:7], v[80:87], v[72:79], v[0:7]
s_set_vgpr_msb 1
ds_load_b128 v[220:223], v13 /*v269*/ offset:160
ds_load_b128 v[96:99], v12 /*v268*/ offset:192
ds_load_b128 v[100:103], v12 /*v268*/ offset:224
ds_load_b128 v[208:211], v13 /*v269*/ offset:192
ds_load_b128 v[212:215], v13 /*v269*/ offset:224
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[0:7], v[64:71], v[48:55], v[0:7]
v_wmma_f32_16x16x32_bf16 v[0:7], v[56:63], v[40:47], v[0:7]
v_wmma_f32_16x16x32_bf16 v[0:7], v[32:39], v[16:23], v[0:7]
v_wmma_f32_16x16x32_bf16 v[0:7], v[24:31], v[8:15], v[0:7]
s_wait_alu depctr_va_vdst(11)
s_set_vgpr_msb 1
ds_load_b128 v[192:195], v12 /*v268*/ offset:256
ds_load_b128 v[196:199], v12 /*v268*/ offset:288
s_set_vgpr_msb 0x141
ds_load_b128 v[0:3] /*v[256:259]*/, v13 /*v269*/ offset:256
ds_load_b128 v[4:7] /*v[260:263]*/, v13 /*v269*/ offset:288
s_wait_alu depctr_va_vdst(10)
s_set_vgpr_msb 0x4101
ds_load_b128 v[168:171], v12 /*v268*/ offset:320
ds_load_b128 v[172:175], v12 /*v268*/ offset:352
ds_load_b128 v[232:235], v13 /*v269*/ offset:320
ds_load_b128 v[236:239], v13 /*v269*/ offset:352
s_wait_alu depctr_va_vdst(9)
ds_load_b128 v[136:139], v12 /*v268*/ offset:384
ds_load_b128 v[140:143], v12 /*v268*/ offset:416
ds_load_b128 v[224:227], v13 /*v269*/ offset:384
ds_load_b128 v[228:231], v13 /*v269*/ offset:416
s_wait_alu depctr_va_vdst(8)
ds_load_b128 v[104:107], v12 /*v268*/ offset:448
ds_load_b128 v[108:111], v12 /*v268*/ offset:480
ds_load_b128 v[200:203], v13 /*v269*/ offset:448
ds_load_b128 v[204:207], v13 /*v269*/ offset:480
s_wait_alu depctr_va_vdst(7)
ds_load_b128 v[160:163], v12 /*v268*/ offset:512
ds_load_b128 v[164:167], v12 /*v268*/ offset:544
ds_load_b128 v[184:187], v13 /*v269*/ offset:512
ds_load_b128 v[188:191], v13 /*v269*/ offset:544
s_wait_alu depctr_va_vdst(6)
ds_load_b128 v[120:123], v12 /*v268*/ offset:576
ds_load_b128 v[124:127], v12 /*v268*/ offset:608
ds_load_b128 v[152:155], v13 /*v269*/ offset:576
ds_load_b128 v[156:159], v13 /*v269*/ offset:608
s_wait_alu depctr_va_vdst(5)
ds_load_b128 v[88:91], v12 /*v268*/ offset:640
ds_load_b128 v[92:95], v12 /*v268*/ offset:672
ds_load_b128 v[112:115], v13 /*v269*/ offset:640
ds_load_b128 v[116:119], v13 /*v269*/ offset:672
s_wait_alu depctr_va_vdst(4)
ds_load_b128 v[72:75], v12 /*v268*/ offset:704
ds_load_b128 v[76:79], v12 /*v268*/ offset:736
ds_load_b128 v[80:83], v13 /*v269*/ offset:704
ds_load_b128 v[84:87], v13 /*v269*/ offset:736
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[48:51], v12 /*v268*/ offset:768
ds_load_b128 v[52:55], v12 /*v268*/ offset:800
ds_load_b128 v[64:67], v13 /*v269*/ offset:768
ds_load_b128 v[68:71], v13 /*v269*/ offset:800
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[40:43], v12 /*v268*/ offset:832
ds_load_b128 v[44:47], v12 /*v268*/ offset:864
ds_load_b128 v[56:59], v13 /*v269*/ offset:832
ds_load_b128 v[60:63], v13 /*v269*/ offset:864
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[16:19], v12 /*v268*/ offset:896
ds_load_b128 v[20:23], v12 /*v268*/ offset:928
ds_load_b128 v[32:35], v13 /*v269*/ offset:896
ds_load_b128 v[36:39], v13 /*v269*/ offset:928
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[8:11], v12 /*v268*/ offset:960
ds_load_b128 v[12:15], v12 /*v268*/ offset:992
ds_load_b128 v[24:27], v13 /*v269*/ offset:960
ds_load_b128 v[28:31], v13 /*v269*/ offset:992
s_set_vgpr_msb 0x100
s_cbranch_scc1 .Lp0103_gluon_band_bb0_2
s_mul_hi_u32 s0, s9, 0xcccccccd
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_lshr_b32 s0, s0, 2
s_mul_i32 s0, s0, 5
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_sub_co_i32 s0, s9, s0
s_lshl_b32 s27, s0, 13
.Lp0103_gluon_band_bb0_4:
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[0:7], v[248:255], v[176:183], v[0:7]
v_nop
v_nop
v_nop
v_nop
s_set_vgpr_msb 1
v_lshl_add_u32 v176, v11 /*v267*/, 5, 0
s_lshl_b32 s1, s5, 9
s_mov_b32 s28, 16
s_lshr_b32 s5, s27, 6
s_mov_b32 s31, 0
s_mov_b32 s0, 1
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[0:7], v[240:247], v[144:151], v[0:7]
s_mov_b32 s24, 0x7d10000
s_set_vgpr_msb 20
v_add3_u32 v176, v176, v9 /*v265*/, v10 /*v266*/
s_sub_co_i32 s1, s10, s1
s_mov_b32 s29, s25
s_mov_b32 s30, s26
s_add_co_i32 s10, s1, 0x200
s_add_co_i32 s5, s5, s27
s_set_vgpr_msb 0x1400
v_wmma_f32_16x16x32_bf16 v[0:7], v[216:223], v[128:135], v[0:7]
s_lshl1_add_u32 s1, s5, 0
s_max_i32 s56, s10, 0
s_lshr_b64 s[12:13], s[10:11], 16
s_lshr_b64 s[26:27], s[56:57], 16
s_lshl_b32 s25, s56, 16
s_lshr_b32 s5, s12, 16
s_and_b32 s9, s10, 0xffff
v_wmma_f32_16x16x32_bf16 v[0:7], v[208:215], v[96:103], v[0:7]
s_mov_b32 s27, s23
s_or_b32 s5, s5, s4
tensor_load_to_lds s[0:3], s[24:31]
s_set_vgpr_msb 1
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[0:7] /*v[256:263]*/, v[192:199], v[0:7]
s_add_co_i32 s1, s1, 0x144f0
s_max_i32 s5, s5, 0
s_lshl_b32 s2, s12, 16
s_lshr_b32 s3, s5, 16
s_set_vgpr_msb 0x100
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[232:239], v[168:175], v[0:7]
s_or_b32 s2, s2, s9
s_add_co_i32 s9, s36, 1
s_max_i32 s4, s2, 0
s_mov_b32 s2, s42
s_lshr_b64 s[26:27], s[4:5], 16
s_lshl_b32 s25, s4, 16
s_or_b32 s27, s3, 0x2000000
v_wmma_f32_16x16x32_bf16 v[0:7], v[224:231], v[136:143], v[0:7]
s_mov_b32 s3, s43
s_mul_hi_u32 s4, s9, 0xcccccccd
s_add_co_i32 s5, s36, 2
s_mov_b32 s29, s17
s_mov_b32 s30, s18
s_lshr_b32 s4, s4, 2
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[24:31]
v_wmma_f32_16x16x32_bf16 v[0:7], v[200:207], v[104:111], v[0:7]
s_wait_tensorcnt 0x6
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[184:191], v[160:167], v[0:7]
s_mul_i32 s4, s4, 5
s_add_co_i32 s1, s36, 3
s_sub_co_i32 s2, s9, s4
s_add_co_i32 s3, s36, 4
s_mulk_i32 s2, 0x4100
s_mul_hi_u32 s4, s5, 0xcccccccd
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[152:159], v[120:127], v[0:7]
s_lshr_b32 s4, s4, 2
s_set_vgpr_msb 16
v_add3_u32 v128, 0, s2, v8 /*v264*/
s_delay_alu instid0(VALU_DEP_1)
v_add_nc_u32_e32 v168, 0x144f0, v128
s_set_vgpr_msb 0x1000
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[112:119], v[88:95], v[0:7]
s_mul_i32 s4, s4, 5
s_ashr_i32 s2, s8, 31
s_sub_co_i32 s4, s5, s4
s_bitset1_b32 s7, 31
s_mulk_i32 s4, 0x4100
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[80:87], v[72:79], v[0:7]
s_mul_hi_u32 s5, s1, 0xcccccccd
s_set_vgpr_msb 16
v_add3_u32 v169, 0, s4, v8 /*v264*/
s_delay_alu instid0(VALU_DEP_1)
v_add_nc_u32_e32 v177, 0x144f0, v169
s_set_vgpr_msb 0x1000
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[64:71], v[48:55], v[0:7]
s_lshr_b32 s9, s5, 2
s_lshr_b64 s[4:5], s[34:35], 16
s_mul_i32 s9, s9, 5
s_and_b32 s5, s35, 0xffff0000
s_sub_co_i32 s1, s1, s9
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[56:63], v[40:47], v[0:7]
s_mulk_i32 s1, 0x4100
s_mul_hi_u32 s9, s3, 0xcccccccd
s_set_vgpr_msb 16
v_add3_u32 v178, 0, s1, v8 /*v264*/
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[40:43], v128
ds_load_b128 v[44:47], v128 offset:32
ds_load_b128 v[48:51], v128 offset:64
ds_load_b128 v[52:55], v128 offset:96
s_set_vgpr_msb 0x1000
v_wmma_f32_16x16x32_bf16 v[0:7], v[32:39], v[16:23], v[0:7]
v_add_nc_u32_e32 v179, 0x144f0, v178
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[16:19], v168
ds_load_b128 v[20:23], v168 offset:32
s_lshr_b32 s1, s9, 2
s_ashr_i32 s55, s54, 31
ds_load_b128 v[32:35], v128 offset:128
v_wmma_f32_16x16x32_bf16 v[0:7], v[24:31], v[8:15], v[0:7]
s_mul_i32 s1, s1, 5
s_ashr_i32 s53, s52, 31
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[8:11], v168 offset:64
ds_load_b128 v[12:15], v168 offset:96
s_sub_co_i32 s1, s3, s1
s_and_b32 s9, s2, 0xffff
ds_load_b128 v[36:39], v128 offset:160
ds_load_b128 v[24:27], v128 offset:192
ds_load_b128 v[28:31], v128 offset:224
ds_load_b128 v[56:59], v128 offset:256
ds_load_b128 v[60:63], v128 offset:288
ds_load_b128 v[64:67], v128 offset:320
ds_load_b128 v[68:71], v128 offset:352
s_mul_i32 s10, s1, 0x4100
s_lshr_b32 s1, s4, 16
s_mul_u64 s[2:3], s[8:9], s[54:55]
s_or_b32 s1, s1, s5
s_add_nc_u64 s[2:3], s[2:3], s[52:53]
s_sub_co_i32 s1, s1, s54
s_lshl_b64 s[2:3], s[2:3], 1
s_max_i32 s5, s1, 0
s_cmp_gt_i32 s33, -1
s_add_nc_u64 s[2:3], s[2:3], s[6:7]
s_mov_b32 s1, s31
s_mov_b32 s24, 0x6910000
s_mov_b32 s29, s8
s_mov_b32 s30, s9
s_cselect_b32 s5, s5, 0
s_and_b32 s6, s34, 0xffff
s_lshl_b32 s4, s4, 16
s_set_vgpr_msb 16
v_add3_u32 v180, 0, s10, v8 /*v264*/
s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(SALU_CYCLE_1)
v_add_nc_u32_e32 v181, 0x144f0, v180
s_or_b32 s4, s4, s6
s_sub_co_i32 s4, s4, s52
s_delay_alu instid0(SALU_CYCLE_1)
s_max_i32 s4, s4, 0
s_cmp_gt_i32 s52, -1
s_cselect_b32 s4, s4, 0
ds_load_b128 v[72:75], v128 offset:384
ds_load_b128 v[76:79], v128 offset:416
ds_load_b128 v[80:83], v128 offset:448
ds_load_b128 v[84:87], v128 offset:480
s_lshr_b32 s8, s5, 16
s_lshr_b64 s[6:7], s[4:5], 16
s_and_b32 s4, s4, 0xffff
ds_load_b128 v[88:91], v128 offset:512
s_set_vgpr_msb 0x1000
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[0:7], v[16:23], v[40:47], v[0:7]
s_or_b32 s27, s8, 0x180000
s_lshl_b32 s5, s6, 16
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[16:19], v168 offset:128
ds_load_b128 v[20:23], v168 offset:160
s_and_b32 s26, s6, 0xffff0000
s_or_b32 s5, s5, s4
ds_load_b128 v[92:95], v128 offset:544
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[0:7], v[8:15], v[48:55], v[0:7]
s_min_u32 s4, s5, 16
s_delay_alu instid0(SALU_CYCLE_1)
s_lshl_b32 s25, s4, 16
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[8:11], v168 offset:192
ds_load_b128 v[12:15], v168 offset:224
ds_load_b128 v[40:43], v128 offset:576
ds_load_b128 v[44:47], v128 offset:608
ds_load_b128 v[48:51], v128 offset:640
ds_load_b128 v[52:55], v128 offset:672
ds_load_b128 v[96:99], v128 offset:704
ds_load_b128 v[100:103], v128 offset:736
ds_load_b128 v[104:107], v128 offset:768
ds_load_b128 v[108:111], v128 offset:800
ds_load_b128 v[112:115], v128 offset:832
ds_load_b128 v[116:119], v128 offset:864
ds_load_b128 v[120:123], v128 offset:896
ds_load_b128 v[124:127], v128 offset:928
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[0:7], v[16:23], v[32:39], v[0:7]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[16:19], v168 offset:256
ds_load_b128 v[20:23], v168 offset:288
ds_load_b128 v[32:35], v128 offset:960
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[0:7], v[8:15], v[24:31], v[0:7]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[8:11], v168 offset:320
ds_load_b128 v[12:15], v168 offset:352
ds_load_b128 v[36:39], v128 offset:992
ds_load_b128 v[24:27], v168 offset:384
ds_load_b128 v[28:31], v168 offset:416
s_wait_alu depctr_vm_vsrc(2)
ds_load_b128 v[128:131], v168 offset:448
ds_load_b128 v[132:135], v168 offset:480
ds_load_b128 v[136:139], v168 offset:512
ds_load_b128 v[140:143], v168 offset:544
ds_load_b128 v[144:147], v168 offset:576
ds_load_b128 v[148:151], v168 offset:608
ds_load_b128 v[152:155], v168 offset:640
ds_load_b128 v[156:159], v168 offset:672
ds_load_b128 v[160:163], v168 offset:704
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[0:7], v[16:23], v[56:63], v[0:7]
ds_load_b128 v[164:167], v168 offset:736
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[16:19], v168 offset:768
ds_load_b128 v[20:23], v168 offset:800
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[0:7], v[8:15], v[64:71], v[0:7]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[8:11], v168 offset:832
ds_load_b128 v[12:15], v168 offset:864
ds_load_b128 v[56:59], v168 offset:896
ds_load_b128 v[60:63], v168 offset:928
ds_load_b128 v[64:67], v168 offset:960
ds_load_b128 v[68:71], v168 offset:992
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[0:7], v[24:31], v[72:79], v[0:7]
s_wait_dscnt 0x10
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[128:135], v[80:87], v[0:7]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[0:7], v[136:143], v[88:95], v[0:7]
s_wait_dscnt 0xc
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[144:151], v[40:47], v[0:7]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[0:7], v[152:159], v[48:55], v[0:7]
s_wait_dscnt 0x8
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[160:167], v[96:103], v[0:7]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[0:7], v[16:23], v[104:111], v[0:7]
s_wait_tensorcnt 0x4
s_wait_dscnt 0x0
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[16:19], v169
ds_load_b128 v[20:23], v169 offset:32
ds_load_b128 v[24:27], v169 offset:64
ds_load_b128 v[28:31], v169 offset:96
v_wmma_f32_16x16x32_bf16 v[0:7], v[8:15], v[112:119], v[0:7]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[8:11], v169 offset:128
ds_load_b128 v[12:15], v169 offset:160
ds_load_b128 v[40:43], v169 offset:192
ds_load_b128 v[44:47], v169 offset:224
ds_load_b128 v[48:51], v169 offset:256
ds_load_b128 v[52:55], v169 offset:288
ds_load_b128 v[72:75], v169 offset:320
v_wmma_f32_16x16x32_bf16 v[0:7], v[56:63], v[120:127], v[0:7]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[56:59], v177
ds_load_b128 v[60:63], v177 offset:32
ds_load_b128 v[76:79], v169 offset:352
ds_load_b128 v[80:83], v169 offset:384
ds_load_b128 v[84:87], v169 offset:416
v_wmma_f32_16x16x32_bf16 v[0:7], v[64:71], v[32:39], v[0:7]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[32:35], v177 offset:64
ds_load_b128 v[36:39], v177 offset:96
ds_load_b128 v[64:67], v169 offset:448
ds_load_b128 v[68:71], v169 offset:480
ds_load_b128 v[88:91], v169 offset:512
ds_load_b128 v[92:95], v169 offset:544
ds_load_b128 v[96:99], v169 offset:576
ds_load_b128 v[100:103], v169 offset:608
ds_load_b128 v[104:107], v169 offset:640
ds_load_b128 v[108:111], v169 offset:672
ds_load_b128 v[112:115], v169 offset:704
ds_load_b128 v[116:119], v169 offset:736
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[0:7], v[56:63], v[16:23], v[0:7]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[16:19], v177 offset:128
ds_load_b128 v[20:23], v177 offset:160
ds_load_b128 v[56:59], v169 offset:768
ds_load_b128 v[60:63], v169 offset:800
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[0:7], v[32:39], v[24:31], v[0:7]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[24:27], v177 offset:192
ds_load_b128 v[28:31], v177 offset:224
ds_load_b128 v[32:35], v169 offset:832
ds_load_b128 v[36:39], v169 offset:864
ds_load_b128 v[120:123], v169 offset:896
ds_load_b128 v[124:127], v169 offset:928
ds_load_b128 v[128:131], v169 offset:960
ds_load_b128 v[132:135], v169 offset:992
ds_load_b128 v[136:139], v177 offset:256
ds_load_b128 v[140:143], v177 offset:288
ds_load_b128 v[144:147], v177 offset:320
ds_load_b128 v[148:151], v177 offset:352
ds_load_b128 v[152:155], v177 offset:384
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[0:7], v[16:23], v[8:15], v[0:7]
ds_load_b128 v[156:159], v177 offset:416
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[8:11], v177 offset:448
ds_load_b128 v[12:15], v177 offset:480
ds_load_b128 v[16:19], v177 offset:512
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[0:7], v[24:31], v[40:47], v[0:7]
ds_load_b128 v[20:23], v177 offset:544
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[24:27], v177 offset:576
ds_load_b128 v[28:31], v177 offset:608
ds_load_b128 v[40:43], v177 offset:640
ds_load_b128 v[44:47], v177 offset:672
ds_load_b128 v[160:163], v177 offset:704
ds_load_b128 v[164:167], v177 offset:736
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[0:7], v[136:143], v[48:55], v[0:7]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[48:51], v177 offset:768
ds_load_b128 v[52:55], v177 offset:800
ds_load_b128 v[136:139], v177 offset:832
ds_load_b128 v[140:143], v177 offset:864
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[168:171], v177 offset:896
s_wait_dscnt 0x11
v_wmma_f32_16x16x32_bf16 v[0:7], v[144:151], v[72:79], v[0:7]
s_wait_dscnt 0xf
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[152:159], v[80:87], v[0:7]
ds_load_b128 v[172:175], v177 offset:928
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[72:75], v177 offset:960
ds_load_b128 v[76:79], v177 offset:992
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[0:7], v[8:15], v[64:71], v[0:7]
s_wait_dscnt 0xe
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[16:23], v[88:95], v[0:7]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[0:7], v[24:31], v[96:103], v[0:7]
s_wait_dscnt 0xa
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[40:47], v[104:111], v[0:7]
s_wait_dscnt 0x8
v_wmma_f32_16x16x32_bf16 v[0:7], v[160:167], v[112:119], v[0:7]
s_wait_dscnt 0x6
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[48:55], v[56:63], v[0:7]
s_wait_dscnt 0x4
v_wmma_f32_16x16x32_bf16 v[0:7], v[136:143], v[32:39], v[0:7]
s_wait_tensorcnt 0x2
s_wait_dscnt 0x0
s_wait_alu depctr_va_vdst(6)
ds_load_b128 v[8:11], v178
ds_load_b128 v[12:15], v178 offset:32
s_wait_alu depctr_va_vdst(5)
ds_load_b128 v[16:19], v178 offset:64
ds_load_b128 v[20:23], v178 offset:96
v_wmma_f32_16x16x32_bf16 v[0:7], v[168:175], v[120:127], v[0:7]
s_wait_alu depctr_va_vdst(5)
ds_load_b128 v[24:27], v179
ds_load_b128 v[28:31], v179 offset:32
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[32:35], v178 offset:128
ds_load_b128 v[36:39], v178 offset:160
ds_load_b128 v[40:43], v178 offset:192
ds_load_b128 v[44:47], v178 offset:224
ds_load_b128 v[48:51], v178 offset:256
v_wmma_f32_16x16x32_bf16 v[0:7], v[72:79], v[128:135], v[0:7]
ds_load_b128 v[56:59], v179 offset:64
ds_load_b128 v[60:63], v179 offset:96
ds_load_b128 v[52:55], v178 offset:288
ds_load_b128 v[64:67], v178 offset:320
ds_load_b128 v[68:71], v178 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[72:75], v178 offset:384
ds_load_b128 v[76:79], v178 offset:416
ds_load_b128 v[80:83], v178 offset:448
ds_load_b128 v[84:87], v178 offset:480
ds_load_b128 v[88:91], v178 offset:512
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[0:7], v[24:31], v[8:15], v[0:7]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[8:11], v179 offset:128
ds_load_b128 v[12:15], v179 offset:160
ds_load_b128 v[92:95], v178 offset:544
ds_load_b128 v[24:27], v178 offset:576
ds_load_b128 v[28:31], v178 offset:608
ds_load_b128 v[96:99], v178 offset:640
ds_load_b128 v[100:103], v178 offset:672
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[0:7], v[56:63], v[16:23], v[0:7]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[16:19], v179 offset:192
ds_load_b128 v[20:23], v179 offset:224
ds_load_b128 v[56:59], v178 offset:704
ds_load_b128 v[60:63], v178 offset:736
ds_load_b128 v[104:107], v178 offset:768
ds_load_b128 v[108:111], v178 offset:800
ds_load_b128 v[112:115], v178 offset:832
ds_load_b128 v[116:119], v178 offset:864
ds_load_b128 v[120:123], v178 offset:896
ds_load_b128 v[124:127], v178 offset:928
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[0:7], v[8:15], v[32:39], v[0:7]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[8:11], v179 offset:256
ds_load_b128 v[12:15], v179 offset:288
ds_load_b128 v[32:35], v178 offset:960
ds_load_b128 v[36:39], v178 offset:992
ds_load_b128 v[128:131], v179 offset:320
ds_load_b128 v[132:135], v179 offset:352
ds_load_b128 v[136:139], v179 offset:384
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[0:7], v[16:23], v[40:47], v[0:7]
ds_load_b128 v[140:143], v179 offset:416
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[16:19], v179 offset:448
ds_load_b128 v[20:23], v179 offset:480
ds_load_b128 v[40:43], v179 offset:512
ds_load_b128 v[44:47], v179 offset:544
ds_load_b128 v[144:147], v179 offset:576
ds_load_b128 v[148:151], v179 offset:608
ds_load_b128 v[152:155], v179 offset:640
ds_load_b128 v[156:159], v179 offset:672
ds_load_b128 v[160:163], v179 offset:704
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[0:7], v[8:15], v[48:55], v[0:7]
ds_load_b128 v[164:167], v179 offset:736
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[8:11], v179 offset:768
ds_load_b128 v[12:15], v179 offset:800
ds_load_b128 v[48:51], v179 offset:832
ds_load_b128 v[52:55], v179 offset:864
ds_load_b128 v[168:171], v179 offset:896
ds_load_b128 v[172:175], v179 offset:928
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[0:7], v[128:135], v[64:71], v[0:7]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[64:67], v179 offset:960
ds_load_b128 v[68:71], v179 offset:992
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[0:7], v[136:143], v[72:79], v[0:7]
s_wait_dscnt 0x10
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[16:23], v[80:87], v[0:7]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[0:7], v[40:47], v[88:95], v[0:7]
s_wait_dscnt 0xc
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[144:151], v[24:31], v[0:7]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[0:7], v[152:159], v[96:103], v[0:7]
s_wait_dscnt 0x8
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[160:167], v[56:63], v[0:7]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[0:7], v[8:15], v[104:111], v[0:7]
s_wait_tensorcnt 0x0
s_wait_dscnt 0x0
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[8:11], v180
ds_load_b128 v[12:15], v180 offset:32
ds_load_b128 v[16:19], v180 offset:64
ds_load_b128 v[20:23], v180 offset:96
v_wmma_f32_16x16x32_bf16 v[0:7], v[48:55], v[112:119], v[0:7]
ds_load_b128 v[24:27], v180 offset:128
ds_load_b128 v[28:31], v180 offset:160
ds_load_b128 v[40:43], v180 offset:192
ds_load_b128 v[44:47], v180 offset:224
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[48:51], v180 offset:256
ds_load_b128 v[52:55], v180 offset:288
ds_load_b128 v[56:59], v180 offset:320
v_wmma_f32_16x16x32_bf16 v[0:7], v[168:175], v[120:127], v[0:7]
ds_load_b128 v[72:75], v181
ds_load_b128 v[76:79], v181 offset:32
ds_load_b128 v[60:63], v180 offset:352
ds_load_b128 v[80:83], v180 offset:384
ds_load_b128 v[84:87], v180 offset:416
v_wmma_f32_16x16x32_bf16 v[0:7], v[64:71], v[32:39], v[0:7]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[32:35], v181 offset:64
ds_load_b128 v[36:39], v181 offset:96
ds_load_b128 v[64:67], v180 offset:448
ds_load_b128 v[68:71], v180 offset:480
ds_load_b128 v[88:91], v180 offset:512
ds_load_b128 v[92:95], v180 offset:544
ds_load_b128 v[96:99], v180 offset:576
ds_load_b128 v[100:103], v180 offset:608
ds_load_b128 v[104:107], v180 offset:640
ds_load_b128 v[108:111], v180 offset:672
ds_load_b128 v[112:115], v180 offset:704
ds_load_b128 v[116:119], v180 offset:736
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[0:7], v[72:79], v[8:15], v[0:7]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[8:11], v181 offset:128
ds_load_b128 v[12:15], v181 offset:160
ds_load_b128 v[72:75], v180 offset:768
ds_load_b128 v[76:79], v180 offset:800
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[0:7], v[32:39], v[16:23], v[0:7]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[16:19], v181 offset:192
ds_load_b128 v[20:23], v181 offset:224
ds_load_b128 v[32:35], v180 offset:832
ds_load_b128 v[36:39], v180 offset:864
ds_load_b128 v[120:123], v180 offset:896
ds_load_b128 v[124:127], v180 offset:928
ds_load_b128 v[128:131], v180 offset:960
ds_load_b128 v[132:135], v180 offset:992
ds_load_b128 v[136:139], v181 offset:256
ds_load_b128 v[140:143], v181 offset:288
ds_load_b128 v[144:147], v181 offset:320
ds_load_b128 v[148:151], v181 offset:352
ds_load_b128 v[152:155], v181 offset:384
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[0:7], v[8:15], v[24:31], v[0:7]
ds_load_b128 v[156:159], v181 offset:416
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[8:11], v181 offset:448
ds_load_b128 v[12:15], v181 offset:480
ds_load_b128 v[24:27], v181 offset:512
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[0:7], v[16:23], v[40:47], v[0:7]
ds_load_b128 v[28:31], v181 offset:544
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[16:19], v181 offset:576
ds_load_b128 v[20:23], v181 offset:608
ds_load_b128 v[40:43], v181 offset:640
ds_load_b128 v[44:47], v181 offset:672
ds_load_b128 v[160:163], v181 offset:704
ds_load_b128 v[164:167], v181 offset:736
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[0:7], v[136:143], v[48:55], v[0:7]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[48:51], v181 offset:768
ds_load_b128 v[52:55], v181 offset:800
ds_load_b128 v[136:139], v181 offset:832
ds_load_b128 v[140:143], v181 offset:864
ds_load_b128 v[168:171], v181 offset:896
s_wait_dscnt 0x11
v_wmma_f32_16x16x32_bf16 v[0:7], v[144:151], v[56:63], v[0:7]
s_wait_dscnt 0xf
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[152:159], v[80:87], v[0:7]
ds_load_b128 v[172:175], v181 offset:928
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[56:59], v181 offset:960
ds_load_b128 v[60:63], v181 offset:992
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[0:7], v[8:15], v[64:71], v[0:7]
s_wait_dscnt 0xe
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[24:31], v[88:95], v[0:7]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[0:7], v[16:23], v[96:103], v[0:7]
s_wait_dscnt 0xa
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[40:47], v[104:111], v[0:7]
s_wait_dscnt 0x8
v_wmma_f32_16x16x32_bf16 v[0:7], v[160:167], v[112:119], v[0:7]
s_wait_dscnt 0x6
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[48:55], v[72:79], v[0:7]
s_wait_dscnt 0x4
v_wmma_f32_16x16x32_bf16 v[0:7], v[136:143], v[32:39], v[0:7]
s_wait_dscnt 0x0
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[0:7], v[168:175], v[120:127], v[0:7]
v_wmma_f32_16x16x32_bf16 v[0:7], v[56:63], v[128:135], v[0:7]
v_nop
v_nop
v_nop
v_nop
s_delay_alu instid0(TRANS32_DEP_1) | instskip(NEXT) | instid1(TRANS32_DEP_1)
v_cvt_pk_bf16_f32 v0, v0, v1
v_cvt_pk_bf16_f32 v1, v2, v3
s_delay_alu instid0(TRANS32_DEP_1)
v_cvt_pk_bf16_f32 v2, v4, v5
v_cvt_pk_bf16_f32 v3, v6, v7
s_wait_alu depctr_va_vdst(0)
ds_store_b128 v176, v[0:3]
s_wait_dscnt 0x0
tensor_store_from_lds s[0:3], s[24:31]
s_wait_tensorcnt 0x0
s_endpgm
"""
