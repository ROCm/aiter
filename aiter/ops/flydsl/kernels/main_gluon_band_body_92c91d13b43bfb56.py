# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Complete frozen main assembler, independently compiled by FlyDSL."""

NATIVE_BODY = r"""
s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 25, 1), 1
s_mov_b64 s[64:65], 0
v_nop
global_prefetch_b8 v0, s[64:65] scope:SCOPE_SE
s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2
s_mov_b32 s25, s11
s_mov_b32 s34, s13
s_mov_b32 s41, s12
s_add_co_i32 s1, s8, 15
s_abs_i32 s11, ttmp9
s_ashr_i32 s0, s1, 31
s_mov_b32 s27, 0
s_lshr_b32 s12, s0, 28
s_mov_b32 s0, 1
s_add_co_i32 s1, s1, s12
s_mov_b32 s24, 16
s_ashr_i32 s14, s1, 4
s_mov_b32 s20, 0x7d10000
s_abs_i32 s15, s14
s_xor_b32 s1, ttmp9, s14
s_cvt_f32_u32 s12, s15
s_ashr_i32 s18, s1, 31
s_sub_co_i32 s16, 0, s15
s_mov_b32 s1, s27
v_s_rcp_f32 s12, s12
v_and_b32_e32 v1, 16, v0
s_delay_alu instid0(TRANS32_DEP_1)
s_mul_f32 s12, s12, 0x4f7ffffe
s_mov_b32 s45, 0x144f0
s_mov_b32 s29, 0x185f0
s_mov_b32 s17, 0x1c6f0
s_cvt_u32_f32 s12, s12
s_mov_b32 s13, 0x207f0
s_mov_b32 s44, s0
s_mov_b32 s36, s20
s_mul_i32 s16, s16, s12
s_mov_b32 s40, s24
s_mul_hi_u32 s16, s12, s16
s_mov_b32 s43, s27
s_add_co_i32 s12, s12, s16
s_mov_b32 s28, s0
s_mul_hi_u32 s19, s11, s12
s_mov_b32 s16, s0
s_mul_i32 s12, s19, s15
s_add_co_i32 s21, s19, 1
s_sub_co_i32 s11, s11, s12
s_mov_b32 s12, s0
s_sub_co_i32 s22, s11, s15
s_cmp_ge_u32 s11, s15
s_cselect_b32 s19, s21, s19
s_cselect_b32 s11, s22, s11
s_add_co_i32 s21, s19, 1
s_cmp_ge_u32 s11, s15
s_cselect_b32 s11, s21, s19
s_ashr_i32 s15, s25, 31
s_max_i32 s52, s10, 0
s_xor_b32 s11, s11, s18
s_and_b32 s26, s15, 0xffff
s_sub_co_i32 s11, s11, s18
s_lshl_b32 s21, s52, 16
s_mul_i32 s14, s11, s14
s_ashr_i32 s15, s41, 31
s_sub_co_i32 s14, ttmp9, s14
s_add_co_i32 s33, s10, 0x1ff
s_lshl_b32 s48, s14, 4
s_and_b32 s42, s15, 0xffff
s_mul_i32 s14, s48, s25
s_sub_co_i32 s18, s8, s48
s_ashr_i32 s15, s14, 31
s_max_i32 s53, s18, 0
s_lshl_b64 s[14:15], s[14:15], 1
s_lshr_b64 s[22:23], s[52:53], 16
s_add_nc_u64 s[2:3], s[2:3], s[14:15]
s_lshr_b32 s14, s53, 16
s_bitset1_b32 s3, 31
s_or_b32 s23, s14, 0x2000000
s_mov_b32 s14, s52
tensor_load_to_lds s[0:3], s[20:27]
s_lshl_b32 s50, s11, 4
s_mov_b32 s37, s21
s_mul_i32 s18, s50, s41
s_sub_co_i32 s11, s9, s50
s_ashr_i32 s19, s18, 31
s_max_i32 s15, s11, 0
s_lshl_b64 s[18:19], s[18:19], 1
s_lshr_b64 s[38:39], s[14:15], 16
s_add_nc_u64 s[46:47], s[4:5], s[18:19]
s_lshr_b32 s1, s15, 16
s_bitset1_b32 s47, 31
s_or_b32 s39, s1, 0x2000000
s_ashr_i32 s4, s33, 31
s_wait_tensorcnt 0xa
tensor_load_to_lds s[44:47], s[36:43]
s_add_nc_u64 s[2:3], s[2:3], 0x400
s_movk_i32 s1, 0x4100
s_lshr_b32 s4, s4, 23
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[20:27]
s_add_nc_u64 s[30:31], s[46:47], 0x400
s_add_co_i32 s5, s33, s4
s_wait_tensorcnt 0xa
tensor_load_to_lds s[28:31], s[36:43]
s_add_nc_u64 s[2:3], s[2:3], 0x400
s_mov_b32 s1, 0x8200
s_add_nc_u64 s[18:19], s[30:31], 0x400
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[20:27]
s_wait_tensorcnt 0xa
tensor_load_to_lds s[16:19], s[36:43]
s_add_nc_u64 s[2:3], s[2:3], 0x400
s_mov_b32 s1, 0xc300
s_cmp_gt_i32 s33, 0xbff
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[20:27]
s_add_nc_u64 s[14:15], s[18:19], 0x400
s_add_nc_u64 s[30:31], s[2:3], 0x400
s_wait_tensorcnt 0xa
tensor_load_to_lds s[12:15], s[36:43]
s_add_nc_u64 s[2:3], s[14:15], 0x400
s_cbranch_scc1 .Lp0103_gluon_band_bb0_2
v_and_b32_e32 v10, 16, v0
s_mov_b32 s0, 0
s_branch .Lp0103_gluon_band_bb0_3
.Lp0103_gluon_band_bb0_2:
s_mov_b32 s0, -1
.Lp0103_gluon_band_bb0_3:
s_and_b32 s4, s11, 0xffff0000
s_ashr_i32 s5, s5, 9
s_and_b32 s0, s0, exec_lo
s_cselect_b32 s0, 1, 0
s_delay_alu instid0(SALU_CYCLE_1)
s_cmp_lg_u32 s0, 1
s_cbranch_scc1 .Lp0103_gluon_band_bb0_7
v_dual_mov_b32 v2, 0 :: v_dual_lshlrev_b32 v3, 10, v0
s_mov_b32 s40, 16
s_lshr_b64 s[0:1], s[10:11], 16
s_mov_b32 s43, 0
s_lshl_b32 s37, s10, 16
s_mov_b32 s36, 0x7d10000
s_max_i32 s13, s5, 6
s_mov_b32 s12, 4
s_mov_b32 s28, 1
s_lshr_b32 s1, s0, 16
s_lshl_b32 s0, s0, 16
s_add_co_i32 s13, s13, -5
s_mov_b32 s14, s43
s_or_b32 s1, s1, s4
v_and_b32_e32 v10, 0x3c00, v3
s_max_i32 s1, s1, 0
v_dual_mov_b32 v3, v2 :: v_dual_mov_b32 v4, v2
v_dual_mov_b32 v5, v2 :: v_dual_mov_b32 v6, v2
v_dual_mov_b32 v7, v2 :: v_dual_mov_b32 v8, v2
v_mov_b32_e32 v9, v2
v_or_b32_e32 v11, v10, v1
s_lshr_b64 s[38:39], s[0:1], 16
v_lshrrev_b32_e32 v10, 6, v10
s_lshr_b32 s0, s1, 16
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(VALU_DEP_1)
s_or_b32 s39, s0, 0x2000000
v_add_nc_u32_e32 v10, v11, v10
.Lp0103_gluon_band_bb0_5:
s_mul_hi_u32 s1, s12, 0xcccccccd
s_mov_b32 s0, s28
s_lshr_b32 s1, s1, 2
s_mul_hi_u32 s15, s14, 0xcccccccd
s_mul_i32 s1, s1, 5
s_lshr_b32 s15, s15, 2
s_sub_co_i32 s1, s12, s1
s_mul_i32 s15, s15, 5
s_mul_i32 s29, s1, 0x4100
s_sub_co_i32 s15, s14, s15
s_wait_tensorcnt 0xa
tensor_load_to_lds s[28:31], s[20:27]
s_add_co_i32 s1, s29, 0x144f0
s_mulk_i32 s15, 0x4100
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[36:43]
v_add3_u32 v11, 0, s15, v10
s_wait_alu depctr_vm_vsrc(0)
v_nop
s_delay_alu instid0(VALU_DEP_2)
v_add_nc_u32_e32 v184, 0x144f0, v11
s_wait_tensorcnt 0x8
s_add_co_i32 s12, s12, 1
s_add_co_i32 s14, s14, 1
s_add_nc_u64 s[30:31], s[30:31], 0x400
s_cmp_lg_u32 s14, s13
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[12:15], v11
ds_load_b128 v[16:19], v11 offset:32
ds_load_b128 v[20:23], v11 offset:64
ds_load_b128 v[24:27], v11 offset:96
ds_load_b128 v[28:31], v11 offset:128
ds_load_b128 v[36:39], v184
ds_load_b128 v[40:43], v184 offset:32
ds_load_b128 v[44:47], v184 offset:64
ds_load_b128 v[48:51], v184 offset:96
ds_load_b128 v[32:35], v11 offset:160
ds_load_b128 v[52:55], v11 offset:192
ds_load_b128 v[56:59], v11 offset:224
ds_load_b128 v[60:63], v11 offset:256
ds_load_b128 v[64:67], v11 offset:288
ds_load_b128 v[68:71], v11 offset:320
ds_load_b128 v[72:75], v11 offset:352
s_add_nc_u64 s[2:3], s[2:3], 0x400
ds_load_b128 v[76:79], v11 offset:384
ds_load_b128 v[80:83], v11 offset:416
ds_load_b128 v[84:87], v11 offset:448
ds_load_b128 v[88:91], v11 offset:480
ds_load_b128 v[92:95], v11 offset:512
ds_load_b128 v[96:99], v11 offset:544
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[36:43], v[12:19], v[2:9]
s_wait_dscnt 0xd
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[44:51], v[20:27], v[2:9]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[100:103], v184 offset:128
ds_load_b128 v[104:107], v184 offset:160
ds_load_b128 v[12:15], v184 offset:192
ds_load_b128 v[16:19], v184 offset:224
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[20:23], v11 offset:576
ds_load_b128 v[24:27], v11 offset:608
ds_load_b128 v[36:39], v11 offset:640
ds_load_b128 v[40:43], v11 offset:672
ds_load_b128 v[44:47], v11 offset:704
ds_load_b128 v[48:51], v11 offset:736
ds_load_b128 v[108:111], v11 offset:768
ds_load_b128 v[112:115], v11 offset:800
ds_load_b128 v[116:119], v11 offset:832
ds_load_b128 v[120:123], v11 offset:864
ds_load_b128 v[124:127], v11 offset:896
ds_load_b128 v[128:131], v11 offset:928
ds_load_b128 v[132:135], v11 offset:960
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[100:107], v[28:35], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[28:31], v184 offset:256
ds_load_b128 v[32:35], v184 offset:288
ds_load_b128 v[136:139], v11 offset:992
ds_load_b128 v[100:103], v184 offset:320
ds_load_b128 v[104:107], v184 offset:352
ds_load_b128 v[140:143], v184 offset:384
ds_load_b128 v[144:147], v184 offset:416
s_wait_dscnt 0x14
v_wmma_f32_16x16x32_bf16 v[2:9], v[12:19], v[52:59], v[2:9]
ds_load_b128 v[148:151], v184 offset:448
ds_load_b128 v[152:155], v184 offset:480
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[12:15], v184 offset:512
ds_load_b128 v[16:19], v184 offset:544
ds_load_b128 v[52:55], v184 offset:576
ds_load_b128 v[56:59], v184 offset:608
ds_load_b128 v[156:159], v184 offset:640
ds_load_b128 v[160:163], v184 offset:672
ds_load_b128 v[164:167], v184 offset:704
ds_load_b128 v[168:171], v184 offset:736
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[28:35], v[60:67], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[28:31], v184 offset:768
ds_load_b128 v[32:35], v184 offset:800
ds_load_b128 v[60:63], v184 offset:832
ds_load_b128 v[64:67], v184 offset:864
ds_load_b128 v[172:175], v184 offset:896
ds_load_b128 v[176:179], v184 offset:928
ds_load_b128 v[180:183], v184 offset:960
s_wait_dscnt 0x13
v_wmma_f32_16x16x32_bf16 v[2:9], v[100:107], v[68:75], v[2:9]
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[184:187], v184 offset:992
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[140:147], v[76:83], v[2:9]
s_wait_dscnt 0x10
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[148:155], v[84:91], v[2:9]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[12:19], v[92:99], v[2:9]
s_wait_dscnt 0xc
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[52:59], v[20:27], v[2:9]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[2:9], v[156:163], v[36:43], v[2:9]
s_wait_dscnt 0x8
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[164:171], v[44:51], v[2:9]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[2:9], v[28:35], v[108:115], v[2:9]
s_wait_dscnt 0x4
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[60:67], v[116:123], v[2:9]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[2:9], v[172:179], v[124:131], v[2:9]
s_wait_dscnt 0x0
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[180:187], v[132:139], v[2:9]
s_cbranch_scc1 .Lp0103_gluon_band_bb0_5
s_mul_hi_u32 s0, s12, 0xcccccccd
s_mov_b32 s27, s13
s_lshr_b32 s0, s0, 2
v_mov_b32_e32 v10, v1
s_mul_i32 s0, s0, 5
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_sub_co_i32 s0, s12, s0
s_lshl_b32 s0, s0, 13
s_branch .Lp0103_gluon_band_bb0_8
.Lp0103_gluon_band_bb0_7:
v_mov_b32_e32 v9, 0
s_mov_b32 s0, 0x8000
s_delay_alu instid0(VALU_DEP_1)
v_dual_mov_b32 v8, v9 :: v_dual_mov_b32 v7, v9
v_dual_mov_b32 v6, v9 :: v_dual_mov_b32 v5, v9
v_dual_mov_b32 v4, v9 :: v_dual_mov_b32 v3, v9
v_mov_b32_e32 v2, v9
.Lp0103_gluon_band_bb0_8:
s_lshl_b32 s1, s5, 9
s_mov_b32 s16, 16
s_lshr_b32 s5, s0, 6
s_mov_b32 s19, 0
s_mov_b32 s28, 1
s_mov_b32 s12, 0x7d10000
s_mov_b32 s17, s25
s_mov_b32 s18, s26
s_sub_co_i32 s1, s10, s1
s_add_co_i32 s5, s5, s0
s_add_co_i32 s10, s1, 0x200
s_lshl1_add_u32 s29, s5, 0
s_max_i32 s52, s10, 0
s_lshr_b64 s[20:21], s[10:11], 16
s_lshr_b64 s[14:15], s[52:53], 16
s_lshl_b32 s13, s52, 16
s_mov_b32 s15, s23
s_lshr_b32 s1, s20, 16
s_wait_tensorcnt 0xa
tensor_load_to_lds s[28:31], s[12:19]
v_dual_lshrrev_b32 v1, 1, v10 :: v_dual_bitop2_b32 v0, 15, v0 bitop3:0x40
s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_2) | instid1(VALU_DEP_4)
v_mul_lo_u32 v11, s34, v0
v_lshl_or_b32 v10, v0, 10, v10
v_or_b32_e32 v12, s48, v0
v_or_b32_e32 v13, s50, v1
s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)
v_add_lshl_u32 v1, v11, v1, 1
v_lshl_add_u32 v0, v0, 4, v10
s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)
v_cmp_gt_i32_e32 vcc_lo, s8, v12
v_cmp_gt_i32_e64 s0, s9, v13
s_and_b32 vcc_lo, vcc_lo, s0
s_add_co_i32 s29, s29, 0x144f0
s_or_b32 s1, s1, s4
s_and_b32 s0, s10, 0xffff
s_max_i32 s1, s1, 0
s_lshl_b32 s4, s20, 16
s_mov_b32 s30, s2
s_or_b32 s4, s4, s0
s_mov_b32 s31, s3
s_max_i32 s0, s4, 0
s_lshr_b32 s2, s1, 16
s_lshr_b64 s[14:15], s[0:1], 16
s_lshl_b32 s13, s0, 16
s_or_b32 s15, s2, 0x2000000
s_mov_b32 s17, s41
s_mov_b32 s18, s42
s_mul_hi_u32 s0, s27, 0xcccccccd
s_wait_tensorcnt 0xa
tensor_load_to_lds s[28:31], s[12:19]
v_cndmask_b32_e32 v186, 0x80000000, v1, vcc_lo
s_wait_tensorcnt 0x8
s_lshr_b32 s0, s0, 2
s_add_co_i32 s1, s27, 1
s_mul_i32 s0, s0, 5
s_mul_hi_u32 s2, s1, 0xcccccccd
s_sub_co_i32 s0, s27, s0
s_lshr_b32 s2, s2, 2
s_mulk_i32 s0, 0x4100
s_mul_i32 s2, s2, 5
s_add_co_i32 s3, s27, 2
s_sub_co_i32 s1, s1, s2
s_add_co_i32 s2, s27, 3
s_mulk_i32 s1, 0x4100
s_mul_hi_u32 s4, s3, 0xcccccccd
s_add_co_i32 s5, s27, 4
s_lshr_b32 s4, s4, 2
s_ashr_i32 s49, s48, 31
s_mul_i32 s4, s4, 5
s_ashr_i32 s35, s34, 31
s_sub_co_i32 s3, s3, s4
s_ashr_i32 s51, s50, 31
s_mulk_i32 s3, 0x4100
s_mul_hi_u32 s4, s2, 0xcccccccd
s_mul_hi_u32 s8, s5, 0xcccccccd
v_add3_u32 v1, 0, s0, v0
v_add3_u32 v178, 0, s1, v0
v_add3_u32 v187, 0, s3, v0
s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_3)
v_add_nc_u32_e32 v179, 0x144f0, v1
v_add_nc_u32_e32 v182, 0x144f0, v178
s_delay_alu instid0(VALU_DEP_3)
v_add_nc_u32_e32 v188, 0x144f0, v187
s_lshr_b32 s0, s4, 2
s_lshr_b32 s1, s8, 2
s_mul_i32 s0, s0, 5
s_mul_i32 s1, s1, 5
s_sub_co_i32 s0, s2, s0
s_sub_co_i32 s1, s5, s1
s_mulk_i32 s0, 0x4100
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v1
ds_load_b128 v[14:17], v1 offset:32
ds_load_b128 v[18:21], v1 offset:64
ds_load_b128 v[26:29], v179
ds_load_b128 v[30:33], v179 offset:32
ds_load_b128 v[22:25], v1 offset:96
ds_load_b128 v[34:37], v179 offset:64
ds_load_b128 v[38:41], v179 offset:96
ds_load_b128 v[42:45], v1 offset:128
ds_load_b128 v[46:49], v1 offset:160
ds_load_b128 v[50:53], v1 offset:192
ds_load_b128 v[54:57], v1 offset:224
ds_load_b128 v[58:61], v1 offset:256
ds_load_b128 v[62:65], v1 offset:288
ds_load_b128 v[66:69], v1 offset:320
ds_load_b128 v[70:73], v1 offset:352
v_add3_u32 v189, 0, s0, v0
s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_3) | instid1(VALU_DEP_1)
v_add_nc_u32_e32 v190, 0x144f0, v189
s_mul_i32 s2, s1, 0x4100
s_mul_u64 s[0:1], s[48:49], s[34:35]
v_add3_u32 v0, 0, s2, v0
v_add_nc_u32_e32 v191, 0x144f0, v0
s_lshl_b64 s[2:3], s[50:51], 1
s_lshl_b64 s[0:1], s[0:1], 1
s_mov_b32 s18, 0xffffff
s_add_nc_u64 s[0:1], s[6:7], s[0:1]
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_add_nc_u64 s[0:1], s[0:1], s[2:3]
s_or_b64 s[16:17], s[0:1], 0xfc00000000000000
ds_load_b128 v[74:77], v1 offset:384
ds_load_b128 v[78:81], v1 offset:416
ds_load_b128 v[82:85], v1 offset:448
ds_load_b128 v[86:89], v1 offset:480
ds_load_b128 v[90:93], v1 offset:512
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[10:17], v[2:9]
s_wait_dscnt 0xd
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[18:25], v[2:9]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[10:13], v179 offset:128
ds_load_b128 v[14:17], v179 offset:160
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v179 offset:192
ds_load_b128 v[22:25], v179 offset:224
ds_load_b128 v[94:97], v1 offset:544
ds_load_b128 v[26:29], v1 offset:576
ds_load_b128 v[30:33], v1 offset:608
ds_load_b128 v[34:37], v1 offset:640
ds_load_b128 v[38:41], v1 offset:672
ds_load_b128 v[98:101], v1 offset:704
ds_load_b128 v[102:105], v1 offset:736
ds_load_b128 v[106:109], v1 offset:768
ds_load_b128 v[110:113], v1 offset:800
ds_load_b128 v[114:117], v1 offset:832
ds_load_b128 v[118:121], v1 offset:864
ds_load_b128 v[122:125], v1 offset:896
ds_load_b128 v[126:129], v1 offset:928
ds_load_b128 v[130:133], v1 offset:960
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[42:49], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v179 offset:256
ds_load_b128 v[14:17], v179 offset:288
ds_load_b128 v[134:137], v1 offset:992
ds_load_b128 v[42:45], v179 offset:320
ds_load_b128 v[46:49], v179 offset:352
ds_load_b128 v[138:141], v179 offset:384
ds_load_b128 v[142:145], v179 offset:416
s_wait_dscnt 0x15
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[50:57], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v179 offset:448
ds_load_b128 v[22:25], v179 offset:480
ds_load_b128 v[50:53], v179 offset:512
ds_load_b128 v[54:57], v179 offset:544
ds_load_b128 v[146:149], v179 offset:576
ds_load_b128 v[150:153], v179 offset:608
ds_load_b128 v[154:157], v179 offset:640
ds_load_b128 v[158:161], v179 offset:672
ds_load_b128 v[162:165], v179 offset:704
ds_load_b128 v[166:169], v179 offset:736
ds_load_b128 v[170:173], v179 offset:768
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[58:65], v[2:9]
ds_load_b128 v[174:177], v179 offset:800
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v179 offset:832
ds_load_b128 v[14:17], v179 offset:864
ds_load_b128 v[58:61], v179 offset:896
ds_load_b128 v[62:65], v179 offset:928
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[42:49], v[66:73], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[42:45], v179 offset:960
ds_load_b128 v[46:49], v179 offset:992
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[138:145], v[74:81], v[2:9]
s_wait_dscnt 0x10
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[82:89], v[2:9]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[50:57], v[90:97], v[2:9]
s_wait_dscnt 0xc
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[146:153], v[26:33], v[2:9]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[2:9], v[154:161], v[34:41], v[2:9]
s_wait_dscnt 0x8
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[162:169], v[98:105], v[2:9]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[2:9], v[170:177], v[106:113], v[2:9]
s_wait_tensorcnt 0x6
s_wait_dscnt 0x0
s_wait_alu depctr_va_vdst(5)
ds_load_b128 v[18:21], v178
ds_load_b128 v[22:25], v178 offset:32
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[26:29], v178 offset:64
ds_load_b128 v[30:33], v178 offset:96
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[114:121], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v178 offset:128
ds_load_b128 v[14:17], v178 offset:160
ds_load_b128 v[34:37], v178 offset:192
ds_load_b128 v[38:41], v178 offset:224
ds_load_b128 v[50:53], v178 offset:256
ds_load_b128 v[54:57], v178 offset:288
ds_load_b128 v[66:69], v178 offset:320
v_wmma_f32_16x16x32_bf16 v[2:9], v[58:65], v[122:129], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[58:61], v182
ds_load_b128 v[62:65], v182 offset:32
ds_load_b128 v[70:73], v178 offset:352
ds_load_b128 v[74:77], v178 offset:384
ds_load_b128 v[78:81], v178 offset:416
v_wmma_f32_16x16x32_bf16 v[2:9], v[42:49], v[130:137], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[42:45], v182 offset:64
ds_load_b128 v[46:49], v182 offset:96
ds_load_b128 v[82:85], v178 offset:448
ds_load_b128 v[86:89], v178 offset:480
ds_load_b128 v[90:93], v178 offset:512
ds_load_b128 v[94:97], v178 offset:544
ds_load_b128 v[98:101], v178 offset:576
ds_load_b128 v[102:105], v178 offset:608
ds_load_b128 v[106:109], v178 offset:640
ds_load_b128 v[110:113], v178 offset:672
ds_load_b128 v[114:117], v178 offset:704
ds_load_b128 v[118:121], v178 offset:736
ds_load_b128 v[122:125], v178 offset:768
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[58:65], v[18:25], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v182 offset:128
ds_load_b128 v[22:25], v182 offset:160
ds_load_b128 v[126:129], v178 offset:800
ds_load_b128 v[58:61], v178 offset:832
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[42:49], v[26:33], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v182 offset:192
ds_load_b128 v[30:33], v182 offset:224
ds_load_b128 v[62:65], v178 offset:864
ds_load_b128 v[42:45], v178 offset:896
ds_load_b128 v[46:49], v178 offset:928
ds_load_b128 v[130:133], v178 offset:960
ds_load_b128 v[134:137], v178 offset:992
ds_load_b128 v[138:141], v182 offset:256
ds_load_b128 v[142:145], v182 offset:288
ds_load_b128 v[146:149], v182 offset:320
ds_load_b128 v[150:153], v182 offset:352
ds_load_b128 v[154:157], v182 offset:384
ds_load_b128 v[158:161], v182 offset:416
ds_load_b128 v[162:165], v182 offset:448
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[10:17], v[2:9]
ds_load_b128 v[166:169], v182 offset:480
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v182 offset:512
ds_load_b128 v[14:17], v182 offset:544
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[34:41], v[2:9]
ds_load_b128 v[18:21], v182 offset:576
ds_load_b128 v[22:25], v182 offset:608
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v182 offset:640
ds_load_b128 v[30:33], v182 offset:672
ds_load_b128 v[34:37], v182 offset:704
ds_load_b128 v[38:41], v182 offset:736
ds_load_b128 v[170:173], v182 offset:768
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[138:145], v[50:57], v[2:9]
ds_load_b128 v[174:177], v182 offset:800
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[50:53], v182 offset:832
ds_load_b128 v[54:57], v182 offset:864
ds_load_b128 v[138:141], v182 offset:896
ds_load_b128 v[142:145], v182 offset:928
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[178:181], v182 offset:960
s_wait_dscnt 0x13
v_wmma_f32_16x16x32_bf16 v[2:9], v[146:153], v[66:73], v[2:9]
s_wait_dscnt 0x11
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[154:161], v[74:81], v[2:9]
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[162:169], v[82:89], v[2:9]
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[182:185], v182 offset:992
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[90:97], v[2:9]
s_wait_dscnt 0xc
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[98:105], v[2:9]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[106:113], v[2:9]
s_wait_dscnt 0x8
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[114:121], v[2:9]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[2:9], v[170:177], v[122:129], v[2:9]
s_wait_dscnt 0x4
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[50:57], v[58:65], v[2:9]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[2:9], v[138:145], v[42:49], v[2:9]
s_wait_tensorcnt 0x4
s_wait_dscnt 0x0
s_wait_alu depctr_va_vdst(6)
ds_load_b128 v[10:13], v187
ds_load_b128 v[14:17], v187 offset:32
s_wait_alu depctr_va_vdst(5)
ds_load_b128 v[18:21], v188
ds_load_b128 v[22:25], v188 offset:32
v_wmma_f32_16x16x32_bf16 v[2:9], v[178:185], v[130:137], v[2:9]
s_wait_alu depctr_va_vdst(5)
ds_load_b128 v[26:29], v187 offset:64
ds_load_b128 v[30:33], v187 offset:96
s_wait_alu depctr_va_vdst(4)
ds_load_b128 v[34:37], v188 offset:64
ds_load_b128 v[38:41], v188 offset:96
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[42:45], v187 offset:128
ds_load_b128 v[46:49], v187 offset:160
ds_load_b128 v[50:53], v187 offset:192
ds_load_b128 v[54:57], v187 offset:224
ds_load_b128 v[58:61], v187 offset:256
ds_load_b128 v[62:65], v187 offset:288
ds_load_b128 v[66:69], v187 offset:320
ds_load_b128 v[70:73], v187 offset:352
ds_load_b128 v[74:77], v187 offset:384
ds_load_b128 v[78:81], v187 offset:416
ds_load_b128 v[82:85], v187 offset:448
ds_load_b128 v[86:89], v187 offset:480
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[10:17], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v188 offset:128
ds_load_b128 v[14:17], v188 offset:160
ds_load_b128 v[18:21], v187 offset:512
ds_load_b128 v[22:25], v187 offset:544
ds_load_b128 v[90:93], v187 offset:576
s_wait_dscnt 0x11
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[26:33], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v188 offset:192
ds_load_b128 v[30:33], v188 offset:224
ds_load_b128 v[94:97], v187 offset:608
ds_load_b128 v[34:37], v187 offset:640
ds_load_b128 v[38:41], v187 offset:672
ds_load_b128 v[98:101], v187 offset:704
ds_load_b128 v[102:105], v187 offset:736
ds_load_b128 v[106:109], v187 offset:768
ds_load_b128 v[110:113], v187 offset:800
ds_load_b128 v[114:117], v187 offset:832
ds_load_b128 v[118:121], v187 offset:864
ds_load_b128 v[122:125], v187 offset:896
ds_load_b128 v[126:129], v187 offset:928
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[42:49], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v188 offset:256
ds_load_b128 v[14:17], v188 offset:288
ds_load_b128 v[42:45], v187 offset:960
ds_load_b128 v[46:49], v187 offset:992
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[50:57], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v188 offset:320
ds_load_b128 v[30:33], v188 offset:352
ds_load_b128 v[50:53], v188 offset:384
ds_load_b128 v[54:57], v188 offset:416
ds_load_b128 v[130:133], v188 offset:448
ds_load_b128 v[134:137], v188 offset:480
ds_load_b128 v[138:141], v188 offset:512
ds_load_b128 v[142:145], v188 offset:544
ds_load_b128 v[146:149], v188 offset:576
ds_load_b128 v[150:153], v188 offset:608
ds_load_b128 v[154:157], v188 offset:640
ds_load_b128 v[158:161], v188 offset:672
ds_load_b128 v[162:165], v188 offset:704
ds_load_b128 v[166:169], v188 offset:736
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[58:65], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v188 offset:768
ds_load_b128 v[14:17], v188 offset:800
ds_load_b128 v[58:61], v188 offset:832
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[66:73], v[2:9]
ds_load_b128 v[62:65], v188 offset:864
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v188 offset:896
ds_load_b128 v[30:33], v188 offset:928
ds_load_b128 v[66:69], v188 offset:960
ds_load_b128 v[70:73], v188 offset:992
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[50:57], v[74:81], v[2:9]
s_wait_dscnt 0x10
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[82:89], v[2:9]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[138:145], v[18:25], v[2:9]
s_wait_dscnt 0xc
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[146:153], v[90:97], v[2:9]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[2:9], v[154:161], v[34:41], v[2:9]
s_wait_dscnt 0x8
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[162:169], v[98:105], v[2:9]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[106:113], v[2:9]
s_wait_dscnt 0x4
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[58:65], v[114:121], v[2:9]
s_wait_tensorcnt 0x2
s_wait_dscnt 0x0
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[10:13], v189
ds_load_b128 v[14:17], v189 offset:32
ds_load_b128 v[18:21], v189 offset:64
ds_load_b128 v[22:25], v189 offset:96
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[122:129], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v190
ds_load_b128 v[30:33], v190 offset:32
ds_load_b128 v[34:37], v189 offset:128
ds_load_b128 v[38:41], v189 offset:160
ds_load_b128 v[50:53], v189 offset:192
ds_load_b128 v[54:57], v189 offset:224
ds_load_b128 v[58:61], v189 offset:256
v_wmma_f32_16x16x32_bf16 v[2:9], v[66:73], v[42:49], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[42:45], v190 offset:64
ds_load_b128 v[46:49], v190 offset:96
ds_load_b128 v[62:65], v189 offset:288
ds_load_b128 v[66:69], v189 offset:320
ds_load_b128 v[70:73], v189 offset:352
ds_load_b128 v[74:77], v189 offset:384
ds_load_b128 v[78:81], v189 offset:416
ds_load_b128 v[82:85], v189 offset:448
ds_load_b128 v[86:89], v189 offset:480
ds_load_b128 v[90:93], v189 offset:512
ds_load_b128 v[94:97], v189 offset:544
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[10:17], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v190 offset:128
ds_load_b128 v[14:17], v190 offset:160
ds_load_b128 v[26:29], v189 offset:576
ds_load_b128 v[30:33], v189 offset:608
ds_load_b128 v[98:101], v189 offset:640
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[42:49], v[18:25], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v190 offset:192
ds_load_b128 v[22:25], v190 offset:224
ds_load_b128 v[102:105], v189 offset:672
ds_load_b128 v[42:45], v189 offset:704
ds_load_b128 v[46:49], v189 offset:736
ds_load_b128 v[106:109], v189 offset:768
ds_load_b128 v[110:113], v189 offset:800
ds_load_b128 v[114:117], v189 offset:832
ds_load_b128 v[118:121], v189 offset:864
ds_load_b128 v[122:125], v189 offset:896
ds_load_b128 v[126:129], v189 offset:928
ds_load_b128 v[130:133], v189 offset:960
ds_load_b128 v[134:137], v189 offset:992
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[34:41], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v190 offset:256
ds_load_b128 v[14:17], v190 offset:288
ds_load_b128 v[34:37], v190 offset:320
ds_load_b128 v[38:41], v190 offset:352
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[50:57], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v190 offset:384
ds_load_b128 v[22:25], v190 offset:416
ds_load_b128 v[50:53], v190 offset:448
ds_load_b128 v[54:57], v190 offset:480
ds_load_b128 v[138:141], v190 offset:512
ds_load_b128 v[142:145], v190 offset:544
ds_load_b128 v[146:149], v190 offset:576
ds_load_b128 v[150:153], v190 offset:608
ds_load_b128 v[154:157], v190 offset:640
ds_load_b128 v[158:161], v190 offset:672
ds_load_b128 v[162:165], v190 offset:704
ds_load_b128 v[166:169], v190 offset:736
ds_load_b128 v[170:173], v190 offset:768
ds_load_b128 v[174:177], v190 offset:800
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[58:65], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v190 offset:832
ds_load_b128 v[14:17], v190 offset:864
ds_load_b128 v[58:61], v190 offset:896
s_wait_dscnt 0x11
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[66:73], v[2:9]
ds_load_b128 v[62:65], v190 offset:928
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[34:37], v190 offset:960
ds_load_b128 v[38:41], v190 offset:992
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[74:81], v[2:9]
s_wait_dscnt 0x10
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[50:57], v[82:89], v[2:9]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[138:145], v[90:97], v[2:9]
s_wait_dscnt 0xc
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[146:153], v[26:33], v[2:9]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[2:9], v[154:161], v[98:105], v[2:9]
s_wait_dscnt 0x8
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[162:169], v[42:49], v[2:9]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[2:9], v[170:177], v[106:113], v[2:9]
s_wait_tensorcnt 0x0
s_wait_dscnt 0x0
s_wait_alu depctr_va_vdst(6)
ds_load_b128 v[18:21], v0
ds_load_b128 v[22:25], v0 offset:32
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[26:29], v0 offset:64
ds_load_b128 v[30:33], v0 offset:96
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[114:121], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v0 offset:128
ds_load_b128 v[14:17], v0 offset:160
ds_load_b128 v[42:45], v0 offset:192
ds_load_b128 v[46:49], v0 offset:224
ds_load_b128 v[50:53], v0 offset:256
ds_load_b128 v[54:57], v0 offset:288
ds_load_b128 v[66:69], v0 offset:320
v_wmma_f32_16x16x32_bf16 v[2:9], v[58:65], v[122:129], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[58:61], v191
ds_load_b128 v[62:65], v191 offset:32
ds_load_b128 v[70:73], v0 offset:352
ds_load_b128 v[74:77], v0 offset:384
ds_load_b128 v[78:81], v0 offset:416
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[130:137], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[34:37], v191 offset:64
ds_load_b128 v[38:41], v191 offset:96
ds_load_b128 v[82:85], v0 offset:448
ds_load_b128 v[86:89], v0 offset:480
ds_load_b128 v[90:93], v0 offset:512
ds_load_b128 v[94:97], v0 offset:544
ds_load_b128 v[98:101], v0 offset:576
ds_load_b128 v[102:105], v0 offset:608
ds_load_b128 v[106:109], v0 offset:640
ds_load_b128 v[110:113], v0 offset:672
ds_load_b128 v[114:117], v0 offset:704
ds_load_b128 v[118:121], v0 offset:736
ds_load_b128 v[122:125], v0 offset:768
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[58:65], v[18:25], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v191 offset:128
ds_load_b128 v[22:25], v191 offset:160
ds_load_b128 v[126:129], v0 offset:800
ds_load_b128 v[58:61], v0 offset:832
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[26:33], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v191 offset:192
ds_load_b128 v[30:33], v191 offset:224
ds_load_b128 v[62:65], v0 offset:864
ds_load_b128 v[34:37], v0 offset:896
ds_load_b128 v[38:41], v0 offset:928
ds_load_b128 v[130:133], v0 offset:960
ds_load_b128 v[134:137], v0 offset:992
ds_load_b128 v[138:141], v191 offset:256
ds_load_b128 v[142:145], v191 offset:288
ds_load_b128 v[146:149], v191 offset:320
ds_load_b128 v[150:153], v191 offset:352
ds_load_b128 v[154:157], v191 offset:384
ds_load_b128 v[158:161], v191 offset:416
ds_load_b128 v[162:165], v191 offset:448
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[10:17], v[2:9]
ds_load_b128 v[166:169], v191 offset:480
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v191 offset:512
ds_load_b128 v[14:17], v191 offset:544
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[42:49], v[2:9]
ds_load_b128 v[18:21], v191 offset:576
ds_load_b128 v[22:25], v191 offset:608
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v191 offset:640
ds_load_b128 v[30:33], v191 offset:672
ds_load_b128 v[42:45], v191 offset:704
ds_load_b128 v[46:49], v191 offset:736
ds_load_b128 v[170:173], v191 offset:768
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[138:145], v[50:57], v[2:9]
ds_load_b128 v[174:177], v191 offset:800
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[50:53], v191 offset:832
ds_load_b128 v[54:57], v191 offset:864
ds_load_b128 v[138:141], v191 offset:896
ds_load_b128 v[142:145], v191 offset:928
ds_load_b128 v[178:181], v191 offset:960
s_wait_dscnt 0x13
v_wmma_f32_16x16x32_bf16 v[2:9], v[146:153], v[66:73], v[2:9]
s_wait_dscnt 0x11
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[154:161], v[74:81], v[2:9]
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[162:169], v[82:89], v[2:9]
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[182:185], v191 offset:992
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[90:97], v[2:9]
s_wait_dscnt 0xc
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[98:105], v[2:9]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[106:113], v[2:9]
s_wait_dscnt 0x8
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[42:49], v[114:121], v[2:9]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[2:9], v[170:177], v[122:129], v[2:9]
s_wait_dscnt 0x4
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[50:57], v[58:65], v[2:9]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[2:9], v[138:145], v[34:41], v[2:9]
s_wait_dscnt 0x0
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_4) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[178:185], v[130:137], v[2:9]
v_nop
v_nop
v_nop
v_nop
v_cvt_pk_bf16_f32 v0, v2, v3
s_delay_alu instid0(TRANS32_DEP_1) | instskip(NEXT) | instid1(TRANS32_DEP_1)
v_cvt_pk_bf16_f32 v1, v4, v5
v_cvt_pk_bf16_f32 v2, v6, v7
v_cvt_pk_bf16_f32 v3, v8, v9
s_wait_alu depctr_va_vdst(0)
buffer_store_b128 v[0:3], v186, s[16:19], null offen
s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
s_endpgm
"""
