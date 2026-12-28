# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Complete frozen main assembler, independently compiled by FlyDSL."""

NATIVE_BODY = r"""
s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 25, 1), 1
s_mov_b64 s[64:65], 0
v_nop
global_prefetch_b8 v0, s[64:65] scope:SCOPE_SE
s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2
s_mov_b32 s29, s11
s_mov_b32 s34, s13
s_mov_b32 s21, s12
s_add_co_i32 s0, s8, 15
s_abs_i32 s11, ttmp9
s_ashr_i32 s1, s0, 31
s_mov_b32 s31, 0
s_lshr_b32 s1, s1, 28
s_mov_b32 s12, 1
s_add_co_i32 s0, s0, s1
s_mov_b32 s28, 16
s_ashr_i32 s0, s0, 4
s_mov_b32 s13, 0x18bf0
s_abs_i32 s14, s0
s_mov_b32 s24, 0x7910000
s_cvt_f32_u32 s1, s14
s_xor_b32 s15, ttmp9, s0
s_sub_co_i32 s16, 0, s14
s_ashr_i32 s15, s15, 31
v_s_rcp_f32 s1, s1
v_and_b32_e32 v1, 16, v0
s_delay_alu instid0(TRANS32_DEP_1)
s_mul_f32 s1, s1, 0x4f7ffffe
s_mov_b32 s33, 5
s_mov_b32 s20, 32
s_movk_i32 s45, 0x4200
s_cvt_u32_f32 s17, s1
s_mov_b32 s41, 0x8400
s_mov_b32 s37, 0xc600
s_mov_b32 s1, 0x10800
s_mul_i32 s16, s16, s17
s_mov_b32 s48, s12
s_mul_hi_u32 s16, s17, s16
s_mov_b32 s49, s31
s_add_co_i32 s17, s17, s16
s_mov_b32 s16, s24
s_mul_hi_u32 s17, s11, s17
s_mov_b32 s23, s31
s_mul_i32 s18, s17, s14
s_add_co_i32 s19, s17, 1
s_sub_co_i32 s11, s11, s18
s_mov_b32 s44, s12
s_sub_co_i32 s18, s11, s14
s_cmp_ge_u32 s11, s14
s_mov_b32 s40, s12
s_cselect_b32 s17, s19, s17
s_cselect_b32 s11, s18, s11
s_add_co_i32 s18, s17, 1
s_cmp_ge_u32 s11, s14
s_mov_b32 s36, s12
s_cselect_b32 s11, s18, s17
s_ashr_i32 s14, s29, 31
s_xor_b32 s11, s11, s15
s_and_b32 s30, s14, 0xffff
s_sub_co_i32 s11, s11, s15
s_max_i32 s56, s10, 0
s_mul_i32 s0, s11, s0
s_lshl_b32 s25, s56, 16
s_sub_co_i32 s14, ttmp9, s0
s_mov_b32 s0, s12
s_lshl_b32 s52, s14, 4
s_ashr_i32 s17, s21, 31
s_mul_i32 s14, s52, s29
s_sub_co_i32 s18, s8, s52
s_ashr_i32 s15, s14, 31
s_max_i32 s57, s18, 0
s_lshl_b64 s[14:15], s[14:15], 1
s_lshr_b64 s[26:27], s[56:57], 16
s_add_nc_u64 s[14:15], s[2:3], s[14:15]
s_lshr_b32 s2, s57, 16
s_bitset1_b32 s15, 31
s_or_b32 s27, s2, 0x1000000
s_add_co_i32 s35, s10, 0xff
tensor_load_to_lds s[12:15], s[24:31]
s_and_b32 s22, s17, 0xffff
s_mov_b32 s2, s56
s_lshl_b32 s54, s11, 5
s_mov_b32 s17, s25
s_mul_i32 s18, s54, s21
s_sub_co_i32 s11, s9, s54
s_ashr_i32 s19, s18, 31
s_max_i32 s3, s11, 0
s_lshl_b64 s[38:39], s[18:19], 1
s_lshr_b64 s[18:19], s[2:3], 16
s_add_nc_u64 s[50:51], s[4:5], s[38:39]
s_lshr_b32 s2, s3, 16
s_bitset1_b32 s51, 31
s_or_b32 s19, s2, 0x1000000
s_ashr_i32 s2, s35, 31
s_wait_tensorcnt 0xa
tensor_load_to_lds s[48:51], s[16:23]
s_add_nc_u64 s[14:15], s[14:15], 0x200
s_mov_b32 s13, 0x1acf0
s_lshr_b32 s2, s2, 24
s_wait_tensorcnt 0xa
tensor_load_to_lds s[12:15], s[24:31]
s_add_nc_u64 s[46:47], s[50:51], 0x200
s_add_co_i32 s4, s35, s2
s_wait_tensorcnt 0xa
tensor_load_to_lds s[44:47], s[16:23]
s_add_nc_u64 s[14:15], s[14:15], 0x200
s_mov_b32 s13, 0x1cdf0
s_add_nc_u64 s[42:43], s[46:47], 0x200
s_wait_tensorcnt 0xa
tensor_load_to_lds s[12:15], s[24:31]
s_wait_tensorcnt 0xa
tensor_load_to_lds s[40:43], s[16:23]
s_add_nc_u64 s[14:15], s[14:15], 0x200
s_mov_b32 s13, 0x1eef0
s_cmp_gt_i32 s35, 0x6ff
s_wait_tensorcnt 0xa
tensor_load_to_lds s[12:15], s[24:31]
s_add_nc_u64 s[38:39], s[42:43], 0x200
s_add_nc_u64 s[14:15], s[14:15], 0x200
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[16:23]
s_mov_b32 s13, 0x20ff0
s_add_nc_u64 s[2:3], s[38:39], 0x200
s_wait_tensorcnt 0xa
tensor_load_to_lds s[12:15], s[24:31]
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[16:23]
s_add_nc_u64 s[2:3], s[2:3], 0x200
s_add_nc_u64 s[38:39], s[14:15], 0x200
s_cbranch_scc1 .Lp0103_gluon_band_bb0_2
v_and_b32_e32 v18, 16, v0
s_mov_b32 s0, 0
s_branch .Lp0103_gluon_band_bb0_3
.Lp0103_gluon_band_bb0_2:
s_mov_b32 s0, -1
.Lp0103_gluon_band_bb0_3:
s_and_b32 s5, s11, 0xffff0000
s_ashr_i32 s12, s4, 8
s_and_b32 s0, s0, exec_lo
s_cselect_b32 s0, 1, 0
v_mov_b32_e32 v17, 0
s_cmp_lg_u32 s0, 1
s_cbranch_scc1 .Lp0103_gluon_band_bb0_7
v_dual_mov_b32 v2, 0 :: v_dual_lshlrev_b32 v3, 9, v0
s_lshr_b64 s[0:1], s[10:11], 16
s_mov_b32 s23, 0
s_lshl_b32 s17, s10, 16
s_mov_b32 s16, 0x7910000
s_mov_b32 s13, 5
s_max_i32 s1, s12, 7
s_mov_b32 s36, 1
s_lshr_b32 s15, s0, 16
s_lshl_b32 s0, s0, 16
s_add_co_i32 s4, s1, -6
s_mov_b32 s14, s23
s_or_b32 s15, s15, s5
v_and_b32_e32 v18, 0x1e00, v3
s_max_i32 s1, s15, 0
v_dual_mov_b32 v3, v2 :: v_dual_mov_b32 v4, v2
v_dual_mov_b32 v5, v2 :: v_dual_mov_b32 v6, v2
v_dual_mov_b32 v7, v2 :: v_dual_mov_b32 v8, v2
v_dual_mov_b32 v9, v2 :: v_dual_mov_b32 v10, v2
v_dual_mov_b32 v11, v2 :: v_dual_mov_b32 v12, v2
v_dual_mov_b32 v13, v2 :: v_dual_mov_b32 v14, v2
v_dual_mov_b32 v15, v2 :: v_dual_mov_b32 v16, v2
v_mov_b32_e32 v17, v2
v_or_b32_e32 v19, v18, v1
s_lshr_b64 s[18:19], s[0:1], 16
v_lshrrev_b32_e32 v18, 5, v18
s_lshr_b32 s0, s1, 16
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(VALU_DEP_1)
s_or_b32 s19, s0, 0x1000000
v_add_nc_u32_e32 v18, v19, v18
.Lp0103_gluon_band_bb0_5:
s_mul_hi_u32 s1, s13, 0xaaaaaaab
s_mov_b32 s0, s36
s_lshr_b32 s1, s1, 2
s_mul_hi_u32 s15, s14, 0xaaaaaaab
s_mul_i32 s1, s1, 6
s_lshr_b32 s15, s15, 2
s_sub_co_i32 s1, s13, s1
s_mul_i32 s15, s15, 6
s_lshl_b32 s33, s1, 13
s_lshl_b32 s35, s1, 8
s_add_co_i32 s33, s33, 0x18bf0
s_sub_co_i32 s15, s14, s15
s_add_co_i32 s37, s33, s35
s_lshl_b32 s33, s1, 14
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[24:31]
s_lshl_b32 s1, s1, 9
s_lshl_b32 s35, s15, 14
s_add_co_i32 s1, s33, s1
s_lshl_b32 s33, s15, 9
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[16:23]
v_add3_u32 v19, s35, s33, v18
s_wait_tensorcnt 0xa
s_lshl_b32 s0, s15, 13
s_lshl_b32 s1, s15, 8
s_add_co_i32 s0, s0, 0x18bf0
s_add_co_i32 s13, s13, 1
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[20:23], v19
ds_load_b128 v[24:27], v19 offset:32
ds_load_b128 v[28:31], v19 offset:64
ds_load_b128 v[32:35], v19 offset:96
ds_load_b128 v[36:39], v19 offset:128
ds_load_b128 v[40:43], v19 offset:160
ds_load_b128 v[44:47], v19 offset:192
ds_load_b128 v[48:51], v19 offset:224
ds_load_b128 v[52:55], v19 offset:256
ds_load_b128 v[56:59], v19 offset:288
ds_load_b128 v[60:63], v19 offset:320
ds_load_b128 v[64:67], v19 offset:352
ds_load_b128 v[68:71], v19 offset:384
ds_load_b128 v[72:75], v19 offset:416
ds_load_b128 v[76:79], v19 offset:448
ds_load_b128 v[80:83], v19 offset:480
s_add_co_i32 s14, s14, 1
s_add_nc_u64 s[38:39], s[38:39], 0x200
s_cmp_lg_u32 s14, s4
s_wait_alu depctr_vm_vsrc(6)
v_nop
v_add3_u32 v160, s0, s1, v18
s_add_nc_u64 s[2:3], s[2:3], 0x200
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[84:87], v160
ds_load_b128 v[88:91], v160 offset:32
ds_load_b128 v[92:95], v19 offset:8448
ds_load_b128 v[96:99], v19 offset:8480
ds_load_b128 v[100:103], v160 offset:64
ds_load_b128 v[104:107], v160 offset:96
ds_load_b128 v[108:111], v19 offset:8512
ds_load_b128 v[112:115], v19 offset:8544
ds_load_b128 v[116:119], v19 offset:8576
ds_load_b128 v[120:123], v19 offset:8608
ds_load_b128 v[124:127], v19 offset:8640
ds_load_b128 v[128:131], v19 offset:8672
ds_load_b128 v[132:135], v19 offset:8704
ds_load_b128 v[136:139], v19 offset:8736
ds_load_b128 v[140:143], v19 offset:8768
ds_load_b128 v[144:147], v19 offset:8800
ds_load_b128 v[148:151], v19 offset:8832
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[20:27], v[84:91], v[2:9]
s_wait_dscnt 0xd
v_wmma_f32_16x16x32_bf16 v[10:17], v[92:99], v[84:91], v[10:17]
s_wait_dscnt 0xb
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[28:35], v[100:107], v[2:9]
s_wait_dscnt 0x9
v_wmma_f32_16x16x32_bf16 v[10:17], v[108:115], v[100:107], v[10:17]
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[20:23], v160 offset:128
ds_load_b128 v[24:27], v160 offset:160
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[28:31], v160 offset:192
ds_load_b128 v[32:35], v160 offset:224
ds_load_b128 v[152:155], v19 offset:8864
ds_load_b128 v[84:87], v19 offset:8896
ds_load_b128 v[88:91], v19 offset:8928
ds_load_b128 v[92:95], v160 offset:256
ds_load_b128 v[96:99], v160 offset:288
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[100:103], v160 offset:320
ds_load_b128 v[104:107], v160 offset:352
ds_load_b128 v[108:111], v160 offset:384
ds_load_b128 v[112:115], v160 offset:416
ds_load_b128 v[156:159], v160 offset:448
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[160:163], v160 offset:480
s_wait_dscnt 0xd
v_wmma_f32_16x16x32_bf16 v[2:9], v[36:43], v[20:27], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[116:123], v[20:27], v[10:17]
s_wait_dscnt 0xb
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[44:51], v[28:35], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[124:131], v[28:35], v[10:17]
s_wait_dscnt 0x6
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[52:59], v[92:99], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[132:139], v[92:99], v[10:17]
s_wait_dscnt 0x4
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[60:67], v[100:107], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[140:147], v[100:107], v[10:17]
s_wait_dscnt 0x2
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[68:75], v[108:115], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[148:155], v[108:115], v[10:17]
s_wait_dscnt 0x0
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[76:83], v[156:163], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[84:91], v[156:163], v[10:17]
s_cbranch_scc1 .Lp0103_gluon_band_bb0_5
s_mul_hi_u32 s0, s13, 0xaaaaaaab
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_lshr_b32 s0, s0, 2
s_mul_i32 s0, s0, 6
s_delay_alu instid0(SALU_CYCLE_1)
s_sub_co_i32 s33, s13, s0
s_branch .Lp0103_gluon_band_bb0_8
.Lp0103_gluon_band_bb0_7:
s_delay_alu instid0(VALU_DEP_1)
v_dual_mov_b32 v16, v17 :: v_dual_mov_b32 v15, v17
v_dual_mov_b32 v14, v17 :: v_dual_mov_b32 v13, v17
v_dual_mov_b32 v12, v17 :: v_dual_mov_b32 v11, v17
v_dual_mov_b32 v10, v17 :: v_dual_mov_b32 v9, v17
v_dual_mov_b32 v8, v17 :: v_dual_mov_b32 v7, v17
v_dual_mov_b32 v6, v17 :: v_dual_mov_b32 v5, v17
v_dual_mov_b32 v4, v17 :: v_dual_mov_b32 v3, v17
v_dual_mov_b32 v2, v17 :: v_dual_mov_b32 v1, v18
s_mov_b32 s4, s31
.Lp0103_gluon_band_bb0_8:
s_lshl_b32 s0, s12, 8
s_mov_b32 s16, 16
s_lshl_b32 s1, s33, 13
s_mov_b32 s19, 0
s_lshl_b32 s13, s33, 8
s_mov_b32 s36, 1
s_mov_b32 s12, 0x7910000
s_mov_b32 s17, s29
s_mov_b32 s18, s30
s_sub_co_i32 s0, s10, s0
s_add_co_i32 s1, s1, 0x18bf0
s_add_co_i32 s10, s0, 0x100
s_add_co_i32 s37, s1, s13
s_max_i32 s56, s10, 0
s_lshl_b32 s20, s33, 14
s_lshr_b64 s[14:15], s[56:57], 16
s_lshl_b32 s13, s56, 16
s_mov_b32 s15, s27
s_lshl_b32 s23, s33, 9
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[12:19]
v_dual_lshrrev_b32 v186, 1, v1 :: v_dual_bitop2_b32 v0, 15, v0 bitop3:0x40
s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_2) | instid1(VALU_DEP_4)
v_mul_lo_u32 v187, s34, v0
v_lshl_or_b32 v1, v0, 9, v1
v_or_b32_e32 v188, s52, v0
v_or_b32_e32 v189, s54, v186
s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)
v_add_lshl_u32 v186, v187, v186, 1
v_lshl_add_u32 v0, v0, 4, v1
s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)
v_cmp_gt_i32_e32 vcc_lo, s8, v188
v_cmp_gt_i32_e64 s0, s9, v189
s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_1)
v_dual_add_nc_u32 v187, 32, v186 :: v_dual_bitop2_b32 v1, 16, v189 bitop3:0x54
v_cmp_gt_i32_e64 s1, s9, v1
s_and_b32 s0, vcc_lo, s0
s_lshr_b64 s[8:9], s[10:11], 16
s_add_co_i32 s37, s20, s23
s_lshr_b32 s9, s8, 16
s_and_b32 s10, s10, 0xffff
s_or_b32 s9, s9, s5
s_lshl_b32 s5, s8, 16
s_max_i32 s9, s9, 0
s_or_b32 s5, s5, s10
s_mov_b32 s38, s2
s_max_i32 s8, s5, 0
s_mov_b32 s39, s3
s_lshr_b64 s[14:15], s[8:9], 16
s_lshl_b32 s13, s8, 16
s_lshr_b32 s2, s9, 16
s_mov_b32 s16, 32
s_or_b32 s15, s2, 0x1000000
s_mov_b32 s17, s21
s_mov_b32 s18, s22
s_mul_hi_u32 s2, s4, 0xaaaaaaab
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[12:19]
v_cndmask_b32_e64 v194, 0x80000000, v186, s0
s_wait_tensorcnt 0xa
s_and_b32 vcc_lo, vcc_lo, s1
s_lshr_b32 s0, s2, 2
s_add_co_i32 s1, s4, 1
s_mul_i32 s0, s0, 6
s_add_co_i32 s2, s4, 2
s_sub_co_i32 s0, s4, s0
s_add_co_i32 s5, s4, 3
s_lshl_b32 s3, s0, 13
s_lshl_b32 s8, s0, 8
s_add_co_i32 s9, s3, 0x18bf0
s_lshl_b32 s10, s0, 14
s_lshl_b32 s11, s0, 9
s_mul_hi_u32 s0, s1, 0xaaaaaaab
s_add_co_i32 s12, s4, 4
s_lshr_b32 s0, s0, 2
s_add_co_i32 s4, s4, 5
s_mul_i32 s0, s0, 6
s_ashr_i32 s53, s52, 31
s_sub_co_i32 s0, s1, s0
s_ashr_i32 s35, s34, 31
s_lshl_b32 s1, s0, 13
s_lshl_b32 s13, s0, 8
s_add_co_i32 s14, s1, 0x18bf0
s_lshl_b32 s15, s0, 14
s_lshl_b32 s16, s0, 9
s_mul_hi_u32 s0, s2, 0xaaaaaaab
s_ashr_i32 s55, s54, 31
s_lshr_b32 s0, s0, 2
s_mul_hi_u32 s1, s5, 0xaaaaaaab
s_mul_i32 s0, s0, 6
s_mul_hi_u32 s17, s12, 0xaaaaaaab
s_sub_co_i32 s0, s2, s0
s_mul_hi_u32 s18, s4, 0xaaaaaaab
s_lshl_b32 s2, s0, 13
s_lshl_b32 s20, s0, 8
s_add_co_i32 s21, s2, 0x18bf0
s_lshl_b32 s22, s0, 14
s_lshl_b32 s23, s0, 9
s_lshr_b32 s2, s1, 2
s_mul_u64 s[0:1], s[52:53], s[34:35]
s_mul_i32 s24, s2, 6
s_lshl_b64 s[2:3], s[54:55], 1
s_sub_co_i32 s5, s5, s24
s_lshr_b32 s17, s17, 2
s_lshl_b32 s24, s5, 13
s_lshl_b32 s25, s5, 8
s_add_co_i32 s24, s24, 0x18bf0
s_lshl_b32 s26, s5, 14
s_lshl_b32 s5, s5, 9
s_mul_i32 s17, s17, 6
s_lshr_b32 s18, s18, 2
s_sub_co_i32 s12, s12, s17
v_add3_u32 v1, s9, s8, v0
v_add3_u32 v186, s10, s11, v0
v_add3_u32 v188, s14, s13, v0
v_add3_u32 v189, s15, s16, v0
v_add3_u32 v190, s21, s20, v0
v_add3_u32 v191, s22, s23, v0
v_add3_u32 v192, s24, s25, v0
v_add3_u32 v193, s26, s5, v0
v_cndmask_b32_e32 v195, 0x80000000, v187, vcc_lo
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v1
s_lshl_b32 s5, s12, 13
s_lshl_b32 s8, s12, 8
s_add_co_i32 s5, s5, 0x18bf0
ds_load_b128 v[22:25], v1 offset:32
ds_load_b128 v[26:29], v186
ds_load_b128 v[30:33], v186 offset:32
ds_load_b128 v[34:37], v186 offset:8448
ds_load_b128 v[38:41], v186 offset:8480
ds_load_b128 v[42:45], v1 offset:64
ds_load_b128 v[46:49], v1 offset:96
ds_load_b128 v[50:53], v186 offset:64
ds_load_b128 v[54:57], v186 offset:96
ds_load_b128 v[58:61], v1 offset:128
ds_load_b128 v[62:65], v1 offset:160
ds_load_b128 v[66:69], v1 offset:192
ds_load_b128 v[70:73], v1 offset:224
ds_load_b128 v[74:77], v1 offset:256
ds_load_b128 v[78:81], v1 offset:288
v_add3_u32 v187, s5, s8, v0
s_lshl_b32 s5, s12, 14
s_lshl_b32 s8, s12, 9
s_mul_i32 s18, s18, 6
v_add3_u32 v196, s5, s8, v0
s_sub_co_i32 s4, s4, s18
s_lshl_b64 s[0:1], s[0:1], 1
s_lshl_b32 s5, s4, 13
s_lshl_b32 s8, s4, 8
s_add_co_i32 s5, s5, 0x18bf0
s_lshl_b32 s9, s4, 14
v_add3_u32 v197, s5, s8, v0
s_lshl_b32 s4, s4, 9
s_add_nc_u64 s[0:1], s[6:7], s[0:1]
v_add3_u32 v0, s9, s4, v0
ds_load_b128 v[82:85], v1 offset:320
ds_load_b128 v[86:89], v1 offset:352
ds_load_b128 v[90:93], v1 offset:384
ds_load_b128 v[94:97], v1 offset:416
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[18:25], v[2:9]
s_add_nc_u64 s[0:1], s[0:1], s[2:3]
s_mov_b32 s18, 0xffffff
s_or_b64 s[16:17], s[0:1], 0xfc00000000000000
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[10:17], v[34:41], v[18:25], v[10:17]
s_wait_dscnt 0xa
s_delay_alu instid0(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[50:57], v[42:49], v[2:9]
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[98:101], v186 offset:8512
ds_load_b128 v[102:105], v186 offset:8544
ds_load_b128 v[106:109], v186 offset:128
ds_load_b128 v[110:113], v186 offset:160
ds_load_b128 v[114:117], v186 offset:8576
ds_load_b128 v[118:121], v186 offset:8608
ds_load_b128 v[122:125], v1 offset:448
ds_load_b128 v[126:129], v1 offset:480
ds_load_b128 v[130:133], v186 offset:192
ds_load_b128 v[134:137], v186 offset:224
ds_load_b128 v[138:141], v186 offset:256
ds_load_b128 v[142:145], v186 offset:288
ds_load_b128 v[146:149], v186 offset:320
ds_load_b128 v[150:153], v186 offset:352
ds_load_b128 v[154:157], v186 offset:384
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[158:161], v186 offset:416
ds_load_b128 v[162:165], v186 offset:448
ds_load_b128 v[166:169], v186 offset:480
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[10:17], v[98:105], v[42:49], v[10:17]
ds_load_b128 v[170:173], v186 offset:8640
ds_load_b128 v[174:177], v186 offset:8672
ds_load_b128 v[178:181], v186 offset:8704
ds_load_b128 v[182:185], v186 offset:8736
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[18:21], v186 offset:8768
ds_load_b128 v[22:25], v186 offset:8800
ds_load_b128 v[26:29], v186 offset:8832
s_wait_dscnt 0x15
v_wmma_f32_16x16x32_bf16 v[2:9], v[106:113], v[58:65], v[2:9]
ds_load_b128 v[30:33], v186 offset:8864
ds_load_b128 v[34:37], v186 offset:8896
ds_load_b128 v[38:41], v186 offset:8928
s_wait_dscnt 0x16
v_wmma_f32_16x16x32_bf16 v[10:17], v[114:121], v[58:65], v[10:17]
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[66:73], v[2:9]
s_wait_dscnt 0x10
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[138:145], v[74:81], v[2:9]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[146:153], v[82:89], v[2:9]
s_wait_dscnt 0xc
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[154:161], v[90:97], v[2:9]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[2:9], v[162:169], v[122:129], v[2:9]
s_wait_dscnt 0x8
v_wmma_f32_16x16x32_bf16 v[10:17], v[170:177], v[66:73], v[10:17]
s_wait_tensorcnt 0x8
s_wait_dscnt 0x0
s_wait_alu depctr_va_vdst(8)
ds_load_b128 v[42:45], v188
ds_load_b128 v[46:49], v188 offset:32
ds_load_b128 v[50:53], v188 offset:64
ds_load_b128 v[54:57], v188 offset:96
v_wmma_f32_16x16x32_bf16 v[10:17], v[178:185], v[74:81], v[10:17]
s_wait_alu depctr_va_vdst(7)
ds_load_b128 v[58:61], v188 offset:128
ds_load_b128 v[62:65], v188 offset:160
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[66:69], v188 offset:192
ds_load_b128 v[70:73], v188 offset:224
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[74:77], v188 offset:256
ds_load_b128 v[78:81], v188 offset:288
ds_load_b128 v[98:101], v188 offset:320
v_wmma_f32_16x16x32_bf16 v[10:17], v[18:25], v[82:89], v[10:17]
ds_load_b128 v[102:105], v188 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v188 offset:384
ds_load_b128 v[22:25], v188 offset:416
ds_load_b128 v[82:85], v188 offset:448
ds_load_b128 v[86:89], v188 offset:480
v_wmma_f32_16x16x32_bf16 v[10:17], v[26:33], v[90:97], v[10:17]
v_wmma_f32_16x16x32_bf16 v[10:17], v[34:41], v[122:129], v[10:17]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[26:29], v189
ds_load_b128 v[30:33], v189 offset:32
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[34:37], v189 offset:8448
ds_load_b128 v[38:41], v189 offset:8480
ds_load_b128 v[90:93], v189 offset:64
ds_load_b128 v[94:97], v189 offset:96
ds_load_b128 v[106:109], v189 offset:128
ds_load_b128 v[110:113], v189 offset:160
ds_load_b128 v[114:117], v189 offset:192
ds_load_b128 v[118:121], v189 offset:224
ds_load_b128 v[122:125], v189 offset:256
ds_load_b128 v[126:129], v189 offset:288
ds_load_b128 v[130:133], v189 offset:320
ds_load_b128 v[134:137], v189 offset:352
ds_load_b128 v[138:141], v189 offset:384
ds_load_b128 v[142:145], v189 offset:416
ds_load_b128 v[146:149], v189 offset:448
ds_load_b128 v[150:153], v189 offset:480
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[42:49], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v189 offset:8512
ds_load_b128 v[30:33], v189 offset:8544
ds_load_b128 v[154:157], v189 offset:8576
ds_load_b128 v[158:161], v189 offset:8608
ds_load_b128 v[162:165], v189 offset:8640
ds_load_b128 v[166:169], v189 offset:8672
ds_load_b128 v[170:173], v189 offset:8704
s_wait_dscnt 0x15
v_wmma_f32_16x16x32_bf16 v[10:17], v[34:41], v[42:49], v[10:17]
ds_load_b128 v[174:177], v189 offset:8736
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[34:37], v189 offset:8768
ds_load_b128 v[38:41], v189 offset:8800
ds_load_b128 v[42:45], v189 offset:8832
ds_load_b128 v[46:49], v189 offset:8864
ds_load_b128 v[178:181], v189 offset:8896
ds_load_b128 v[182:185], v189 offset:8928
s_wait_dscnt 0x1a
v_wmma_f32_16x16x32_bf16 v[2:9], v[90:97], v[50:57], v[2:9]
s_wait_dscnt 0x18
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[106:113], v[58:65], v[2:9]
s_wait_dscnt 0x16
v_wmma_f32_16x16x32_bf16 v[2:9], v[114:121], v[66:73], v[2:9]
s_wait_dscnt 0x14
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[122:129], v[74:81], v[2:9]
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[98:105], v[2:9]
s_wait_dscnt 0x10
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_3) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[138:145], v[18:25], v[2:9]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[10:17], v[26:33], v[50:57], v[10:17]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[10:17], v[154:161], v[58:65], v[10:17]
s_wait_tensorcnt 0x6
s_wait_dscnt 0x0
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[26:29], v190
ds_load_b128 v[30:33], v190 offset:32
ds_load_b128 v[50:53], v190 offset:64
ds_load_b128 v[54:57], v190 offset:96
v_wmma_f32_16x16x32_bf16 v[10:17], v[162:169], v[66:73], v[10:17]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[58:61], v190 offset:128
ds_load_b128 v[62:65], v190 offset:160
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[66:69], v190 offset:192
ds_load_b128 v[70:73], v190 offset:224
ds_load_b128 v[90:93], v190 offset:256
ds_load_b128 v[94:97], v190 offset:288
ds_load_b128 v[106:109], v190 offset:320
v_wmma_f32_16x16x32_bf16 v[10:17], v[170:177], v[74:81], v[10:17]
ds_load_b128 v[110:113], v190 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[74:77], v190 offset:384
ds_load_b128 v[78:81], v190 offset:416
ds_load_b128 v[114:117], v190 offset:448
ds_load_b128 v[118:121], v190 offset:480
v_wmma_f32_16x16x32_bf16 v[10:17], v[34:41], v[98:105], v[10:17]
v_wmma_f32_16x16x32_bf16 v[10:17], v[42:49], v[18:25], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[146:153], v[82:89], v[2:9]
s_delay_alu instid0(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[178:185], v[82:89], v[10:17]
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[18:21], v191
ds_load_b128 v[22:25], v191 offset:32
ds_load_b128 v[34:37], v191 offset:8448
ds_load_b128 v[38:41], v191 offset:8480
ds_load_b128 v[42:45], v191 offset:64
ds_load_b128 v[46:49], v191 offset:96
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[82:85], v191 offset:128
ds_load_b128 v[86:89], v191 offset:160
ds_load_b128 v[98:101], v191 offset:192
ds_load_b128 v[102:105], v191 offset:224
ds_load_b128 v[122:125], v191 offset:256
ds_load_b128 v[126:129], v191 offset:288
ds_load_b128 v[130:133], v191 offset:320
ds_load_b128 v[134:137], v191 offset:352
ds_load_b128 v[138:141], v191 offset:384
ds_load_b128 v[142:145], v191 offset:416
ds_load_b128 v[146:149], v191 offset:448
ds_load_b128 v[150:153], v191 offset:480
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[26:33], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v191 offset:8512
ds_load_b128 v[22:25], v191 offset:8544
ds_load_b128 v[154:157], v191 offset:8576
ds_load_b128 v[158:161], v191 offset:8608
ds_load_b128 v[162:165], v191 offset:8640
ds_load_b128 v[166:169], v191 offset:8672
ds_load_b128 v[170:173], v191 offset:8704
s_wait_dscnt 0x15
v_wmma_f32_16x16x32_bf16 v[10:17], v[34:41], v[26:33], v[10:17]
ds_load_b128 v[174:177], v191 offset:8736
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v191 offset:8768
ds_load_b128 v[30:33], v191 offset:8800
ds_load_b128 v[34:37], v191 offset:8832
ds_load_b128 v[38:41], v191 offset:8864
ds_load_b128 v[178:181], v191 offset:8896
ds_load_b128 v[182:185], v191 offset:8928
s_wait_dscnt 0x1a
v_wmma_f32_16x16x32_bf16 v[2:9], v[42:49], v[50:57], v[2:9]
s_wait_dscnt 0x18
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[82:89], v[58:65], v[2:9]
s_wait_dscnt 0x16
v_wmma_f32_16x16x32_bf16 v[2:9], v[98:105], v[66:73], v[2:9]
s_wait_dscnt 0x14
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[122:129], v[90:97], v[2:9]
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[106:113], v[2:9]
s_wait_dscnt 0x10
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_3) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[138:145], v[74:81], v[2:9]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[10:17], v[18:25], v[50:57], v[10:17]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[10:17], v[154:161], v[58:65], v[10:17]
s_wait_tensorcnt 0x4
s_wait_dscnt 0x0
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[18:21], v192
ds_load_b128 v[22:25], v192 offset:32
ds_load_b128 v[42:45], v192 offset:64
ds_load_b128 v[46:49], v192 offset:96
v_wmma_f32_16x16x32_bf16 v[10:17], v[162:169], v[66:73], v[10:17]
ds_load_b128 v[50:53], v192 offset:128
ds_load_b128 v[54:57], v192 offset:160
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[58:61], v192 offset:192
ds_load_b128 v[62:65], v192 offset:224
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[66:69], v192 offset:256
ds_load_b128 v[70:73], v192 offset:288
ds_load_b128 v[82:85], v192 offset:320
v_wmma_f32_16x16x32_bf16 v[10:17], v[170:177], v[90:97], v[10:17]
ds_load_b128 v[86:89], v192 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[90:93], v192 offset:384
ds_load_b128 v[94:97], v192 offset:416
ds_load_b128 v[98:101], v192 offset:448
ds_load_b128 v[102:105], v192 offset:480
v_wmma_f32_16x16x32_bf16 v[10:17], v[26:33], v[106:113], v[10:17]
v_wmma_f32_16x16x32_bf16 v[10:17], v[34:41], v[74:81], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[146:153], v[114:121], v[2:9]
s_delay_alu instid0(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[178:185], v[114:121], v[10:17]
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[26:29], v193
ds_load_b128 v[30:33], v193 offset:32
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[34:37], v193 offset:8448
ds_load_b128 v[38:41], v193 offset:8480
ds_load_b128 v[74:77], v193 offset:64
ds_load_b128 v[78:81], v193 offset:96
ds_load_b128 v[106:109], v193 offset:128
ds_load_b128 v[110:113], v193 offset:160
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[114:117], v193 offset:192
ds_load_b128 v[118:121], v193 offset:224
ds_load_b128 v[122:125], v193 offset:256
ds_load_b128 v[126:129], v193 offset:288
ds_load_b128 v[130:133], v193 offset:320
ds_load_b128 v[134:137], v193 offset:352
ds_load_b128 v[138:141], v193 offset:384
ds_load_b128 v[142:145], v193 offset:416
ds_load_b128 v[146:149], v193 offset:448
ds_load_b128 v[150:153], v193 offset:480
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[18:25], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v193 offset:8512
ds_load_b128 v[30:33], v193 offset:8544
ds_load_b128 v[154:157], v193 offset:8576
ds_load_b128 v[158:161], v193 offset:8608
ds_load_b128 v[162:165], v193 offset:8640
ds_load_b128 v[166:169], v193 offset:8672
ds_load_b128 v[170:173], v193 offset:8704
s_wait_dscnt 0x15
v_wmma_f32_16x16x32_bf16 v[10:17], v[34:41], v[18:25], v[10:17]
ds_load_b128 v[174:177], v193 offset:8736
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v193 offset:8768
ds_load_b128 v[22:25], v193 offset:8800
ds_load_b128 v[34:37], v193 offset:8832
ds_load_b128 v[38:41], v193 offset:8864
ds_load_b128 v[178:181], v193 offset:8896
ds_load_b128 v[182:185], v193 offset:8928
s_wait_dscnt 0x1a
v_wmma_f32_16x16x32_bf16 v[2:9], v[74:81], v[42:49], v[2:9]
s_wait_dscnt 0x18
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[106:113], v[50:57], v[2:9]
s_wait_dscnt 0x16
v_wmma_f32_16x16x32_bf16 v[2:9], v[114:121], v[58:65], v[2:9]
s_wait_dscnt 0x14
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[122:129], v[66:73], v[2:9]
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[82:89], v[2:9]
s_wait_dscnt 0x10
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_3) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[138:145], v[90:97], v[2:9]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[10:17], v[26:33], v[42:49], v[10:17]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[10:17], v[154:161], v[50:57], v[10:17]
s_wait_tensorcnt 0x2
s_wait_dscnt 0x0
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[26:29], v187
ds_load_b128 v[30:33], v187 offset:32
ds_load_b128 v[42:45], v187 offset:64
ds_load_b128 v[46:49], v187 offset:96
v_wmma_f32_16x16x32_bf16 v[10:17], v[162:169], v[58:65], v[10:17]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[50:53], v187 offset:128
ds_load_b128 v[54:57], v187 offset:160
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[58:61], v187 offset:192
ds_load_b128 v[62:65], v187 offset:224
ds_load_b128 v[74:77], v187 offset:256
ds_load_b128 v[78:81], v187 offset:288
ds_load_b128 v[106:109], v187 offset:320
v_wmma_f32_16x16x32_bf16 v[10:17], v[170:177], v[66:73], v[10:17]
ds_load_b128 v[110:113], v187 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[66:69], v187 offset:384
ds_load_b128 v[70:73], v187 offset:416
ds_load_b128 v[114:117], v187 offset:448
ds_load_b128 v[118:121], v187 offset:480
v_wmma_f32_16x16x32_bf16 v[10:17], v[18:25], v[82:89], v[10:17]
v_wmma_f32_16x16x32_bf16 v[10:17], v[34:41], v[90:97], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[146:153], v[98:105], v[2:9]
s_delay_alu instid0(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[178:185], v[98:105], v[10:17]
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[18:21], v196
ds_load_b128 v[22:25], v196 offset:32
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[34:37], v196 offset:8448
ds_load_b128 v[38:41], v196 offset:8480
ds_load_b128 v[82:85], v196 offset:64
ds_load_b128 v[86:89], v196 offset:96
ds_load_b128 v[90:93], v196 offset:128
ds_load_b128 v[94:97], v196 offset:160
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[98:101], v196 offset:192
ds_load_b128 v[102:105], v196 offset:224
ds_load_b128 v[122:125], v196 offset:256
ds_load_b128 v[126:129], v196 offset:288
ds_load_b128 v[130:133], v196 offset:320
ds_load_b128 v[134:137], v196 offset:352
ds_load_b128 v[138:141], v196 offset:384
ds_load_b128 v[142:145], v196 offset:416
ds_load_b128 v[146:149], v196 offset:448
ds_load_b128 v[150:153], v196 offset:480
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[26:33], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v196 offset:8512
ds_load_b128 v[22:25], v196 offset:8544
ds_load_b128 v[154:157], v196 offset:8576
ds_load_b128 v[158:161], v196 offset:8608
ds_load_b128 v[162:165], v196 offset:8640
ds_load_b128 v[166:169], v196 offset:8672
ds_load_b128 v[170:173], v196 offset:8704
s_wait_dscnt 0x15
v_wmma_f32_16x16x32_bf16 v[10:17], v[34:41], v[26:33], v[10:17]
ds_load_b128 v[174:177], v196 offset:8736
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v196 offset:8768
ds_load_b128 v[30:33], v196 offset:8800
ds_load_b128 v[34:37], v196 offset:8832
ds_load_b128 v[38:41], v196 offset:8864
ds_load_b128 v[178:181], v196 offset:8896
ds_load_b128 v[182:185], v196 offset:8928
s_wait_dscnt 0x1a
v_wmma_f32_16x16x32_bf16 v[2:9], v[82:89], v[42:49], v[2:9]
s_wait_dscnt 0x18
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[90:97], v[50:57], v[2:9]
s_wait_dscnt 0x16
v_wmma_f32_16x16x32_bf16 v[2:9], v[98:105], v[58:65], v[2:9]
s_wait_dscnt 0x14
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[122:129], v[74:81], v[2:9]
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[106:113], v[2:9]
s_wait_dscnt 0x10
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_3) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[138:145], v[66:73], v[2:9]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[10:17], v[18:25], v[42:49], v[10:17]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[10:17], v[154:161], v[50:57], v[10:17]
s_wait_tensorcnt 0x0
s_wait_dscnt 0x0
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[18:21], v197
ds_load_b128 v[22:25], v197 offset:32
ds_load_b128 v[42:45], v197 offset:64
ds_load_b128 v[46:49], v197 offset:96
v_wmma_f32_16x16x32_bf16 v[10:17], v[162:169], v[58:65], v[10:17]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[50:53], v197 offset:128
ds_load_b128 v[54:57], v197 offset:160
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[58:61], v197 offset:192
ds_load_b128 v[62:65], v197 offset:224
ds_load_b128 v[82:85], v197 offset:256
ds_load_b128 v[86:89], v197 offset:288
ds_load_b128 v[90:93], v197 offset:320
v_wmma_f32_16x16x32_bf16 v[10:17], v[170:177], v[74:81], v[10:17]
ds_load_b128 v[94:97], v197 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[74:77], v197 offset:384
ds_load_b128 v[78:81], v197 offset:416
ds_load_b128 v[98:101], v197 offset:448
ds_load_b128 v[102:105], v197 offset:480
v_wmma_f32_16x16x32_bf16 v[10:17], v[26:33], v[106:113], v[10:17]
v_wmma_f32_16x16x32_bf16 v[10:17], v[34:41], v[66:73], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[146:153], v[114:121], v[2:9]
s_delay_alu instid0(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[178:185], v[114:121], v[10:17]
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[26:29], v0
ds_load_b128 v[30:33], v0 offset:32
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[34:37], v0 offset:64
ds_load_b128 v[38:41], v0 offset:96
ds_load_b128 v[66:69], v0 offset:128
ds_load_b128 v[70:73], v0 offset:160
ds_load_b128 v[106:109], v0 offset:192
ds_load_b128 v[110:113], v0 offset:224
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[114:117], v0 offset:256
ds_load_b128 v[118:121], v0 offset:288
ds_load_b128 v[122:125], v0 offset:320
ds_load_b128 v[126:129], v0 offset:352
ds_load_b128 v[130:133], v0 offset:384
ds_load_b128 v[134:137], v0 offset:416
ds_load_b128 v[138:141], v0 offset:448
ds_load_b128 v[142:145], v0 offset:480
ds_load_b128 v[146:149], v0 offset:8448
ds_load_b128 v[150:153], v0 offset:8480
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[18:25], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v0 offset:8512
ds_load_b128 v[30:33], v0 offset:8544
ds_load_b128 v[154:157], v0 offset:8576
ds_load_b128 v[158:161], v0 offset:8608
ds_load_b128 v[162:165], v0 offset:8640
ds_load_b128 v[166:169], v0 offset:8672
ds_load_b128 v[170:173], v0 offset:8704
s_wait_dscnt 0x15
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[42:49], v[2:9]
ds_load_b128 v[174:177], v0 offset:8736
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[34:37], v0 offset:8768
ds_load_b128 v[38:41], v0 offset:8800
ds_load_b128 v[178:181], v0 offset:8832
ds_load_b128 v[182:185], v0 offset:8864
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[186:189], v0 offset:8896
ds_load_b128 v[190:193], v0 offset:8928
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[10:17], v[146:153], v[18:25], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[66:73], v[50:57], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[106:113], v[58:65], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[114:121], v[82:89], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[122:129], v[90:97], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[74:81], v[2:9]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[10:17], v[26:33], v[42:49], v[10:17]
s_wait_dscnt 0xa
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[10:17], v[154:161], v[50:57], v[10:17]
s_wait_dscnt 0x8
v_wmma_f32_16x16x32_bf16 v[10:17], v[162:169], v[58:65], v[10:17]
s_wait_dscnt 0x6
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[10:17], v[170:177], v[82:89], v[10:17]
s_wait_dscnt 0x4
v_wmma_f32_16x16x32_bf16 v[10:17], v[34:41], v[90:97], v[10:17]
s_wait_dscnt 0x2
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_2) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[178:185], v[74:81], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[138:145], v[98:105], v[2:9]
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[10:17], v[186:193], v[98:105], v[10:17]
s_wait_alu depctr_vm_vsrc(0)
v_nop
v_nop
v_nop
s_delay_alu instid0(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v0, v2, v3
v_cvt_pk_bf16_f32 v1, v4, v5
v_cvt_pk_bf16_f32 v2, v6, v7
v_cvt_pk_bf16_f32 v3, v8, v9
v_cvt_pk_bf16_f32 v4, v10, v11
v_cvt_pk_bf16_f32 v5, v12, v13
v_cvt_pk_bf16_f32 v6, v14, v15
v_cvt_pk_bf16_f32 v7, v16, v17
s_wait_alu depctr_va_vdst(4)
buffer_store_b128 v[0:3], v194, s[16:19], null offen
s_wait_alu depctr_va_vdst(0)
buffer_store_b128 v[4:7], v195, s[16:19], null offen
s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
s_endpgm
"""
