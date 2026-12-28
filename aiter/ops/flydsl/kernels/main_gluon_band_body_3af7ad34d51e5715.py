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
s_add_co_i32 s1, s8, 31
s_abs_i32 s11, ttmp9
s_ashr_i32 s0, s1, 31
s_mov_b32 s31, 0
s_lshr_b32 s12, s0, 27
s_mov_b32 s0, 1
s_add_co_i32 s1, s1, s12
s_mov_b32 s28, 32
s_ashr_i32 s14, s1, 5
s_mov_b32 s24, 0x7910000
s_abs_i32 s15, s14
s_xor_b32 s1, ttmp9, s14
s_cvt_f32_u32 s12, s15
s_ashr_i32 s17, s1, 31
s_sub_co_i32 s16, 0, s15
s_mov_b32 s1, s31
v_s_rcp_f32 s12, s12
v_and_b32_e32 v1, 16, v0
s_delay_alu instid0(TRANS32_DEP_1)
s_mul_f32 s12, s12, 0x4f7ffffe
s_mov_b32 s33, 4
s_mov_b32 s20, 16
s_mov_b32 s45, 0x149f0
s_cvt_u32_f32 s12, s12
s_mov_b32 s41, 0x16af0
s_mov_b32 s37, 0x18bf0
s_mov_b32 s13, 0x1acf0
s_mul_i32 s16, s16, s12
s_mov_b32 s44, s0
s_mul_hi_u32 s18, s12, s16
s_mov_b32 s16, s24
s_add_co_i32 s12, s12, s18
s_mov_b32 s23, s31
s_mul_hi_u32 s18, s11, s12
s_mov_b32 s40, s0
s_mul_i32 s12, s18, s15
s_add_co_i32 s19, s18, 1
s_sub_co_i32 s11, s11, s12
s_mov_b32 s36, s0
s_sub_co_i32 s22, s11, s15
s_cmp_ge_u32 s11, s15
s_mov_b32 s12, s0
s_cselect_b32 s18, s19, s18
s_cselect_b32 s11, s22, s11
s_add_co_i32 s19, s18, 1
s_cmp_ge_u32 s11, s15
s_cselect_b32 s11, s19, s18
s_ashr_i32 s15, s29, 31
s_max_i32 s52, s10, 0
s_xor_b32 s11, s11, s17
s_and_b32 s30, s15, 0xffff
s_sub_co_i32 s11, s11, s17
s_lshl_b32 s25, s52, 16
s_mul_i32 s14, s11, s14
s_ashr_i32 s15, s21, 31
s_sub_co_i32 s14, ttmp9, s14
s_add_co_i32 s35, s10, 0xff
s_lshl_b32 s48, s14, 5
s_and_b32 s22, s15, 0xffff
s_mul_i32 s14, s48, s29
s_sub_co_i32 s17, s8, s48
s_ashr_i32 s15, s14, 31
s_max_i32 s53, s17, 0
s_lshl_b64 s[14:15], s[14:15], 1
s_lshr_b64 s[26:27], s[52:53], 16
s_add_nc_u64 s[2:3], s[2:3], s[14:15]
s_lshr_b32 s14, s53, 16
s_bitset1_b32 s3, 31
s_or_b32 s27, s14, 0x1000000
s_mov_b32 s14, s52
tensor_load_to_lds s[0:3], s[24:31]
s_lshl_b32 s50, s11, 4
s_mov_b32 s17, s25
s_mul_i32 s18, s50, s21
s_sub_co_i32 s11, s9, s50
s_ashr_i32 s19, s18, 31
s_max_i32 s15, s11, 0
s_lshl_b64 s[38:39], s[18:19], 1
s_lshr_b64 s[18:19], s[14:15], 16
s_add_nc_u64 s[46:47], s[4:5], s[38:39]
s_lshr_b32 s1, s15, 16
s_bitset1_b32 s47, 31
s_or_b32 s19, s1, 0x1000000
s_ashr_i32 s4, s35, 31
s_wait_tensorcnt 0xa
tensor_load_to_lds s[44:47], s[16:23]
s_add_nc_u64 s[2:3], s[2:3], 0x200
s_movk_i32 s1, 0x4200
s_lshr_b32 s4, s4, 24
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[24:31]
s_add_nc_u64 s[42:43], s[46:47], 0x200
s_add_co_i32 s5, s35, s4
s_wait_tensorcnt 0xa
tensor_load_to_lds s[40:43], s[16:23]
s_add_nc_u64 s[2:3], s[2:3], 0x200
s_mov_b32 s1, 0x8400
s_add_nc_u64 s[38:39], s[42:43], 0x200
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[24:31]
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[16:23]
s_add_nc_u64 s[2:3], s[2:3], 0x200
s_mov_b32 s1, 0xc600
s_cmp_gt_i32 s35, 0x5ff
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[24:31]
s_add_nc_u64 s[14:15], s[38:39], 0x200
s_add_nc_u64 s[38:39], s[2:3], 0x200
s_wait_tensorcnt 0xa
tensor_load_to_lds s[12:15], s[16:23]
s_add_nc_u64 s[2:3], s[14:15], 0x200
s_cbranch_scc1 .Lp0103_gluon_band_bb0_2
v_and_b32_e32 v18, 16, v0
s_mov_b32 s0, 0
s_branch .Lp0103_gluon_band_bb0_3
.Lp0103_gluon_band_bb0_2:
s_mov_b32 s0, -1
.Lp0103_gluon_band_bb0_3:
s_and_b32 s4, s11, 0xffff0000
s_ashr_i32 s12, s5, 8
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
s_max_i32 s1, s12, 6
s_mov_b32 s13, 4
s_mov_b32 s36, 1
s_lshr_b32 s15, s0, 16
s_lshl_b32 s0, s0, 16
s_add_co_i32 s5, s1, -5
s_mov_b32 s14, s23
s_or_b32 s15, s15, s4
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
s_mul_hi_u32 s1, s13, 0xcccccccd
s_mov_b32 s0, s36
s_lshr_b32 s1, s1, 2
s_mul_hi_u32 s15, s14, 0xcccccccd
s_mul_i32 s1, s1, 5
s_lshr_b32 s15, s15, 2
s_sub_co_i32 s1, s13, s1
s_mul_i32 s15, s15, 5
s_lshl_b32 s33, s1, 14
s_lshl_b32 s35, s1, 9
s_sub_co_i32 s15, s14, s15
s_add_co_i32 s37, s33, s35
s_lshl_b32 s33, s1, 13
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[24:31]
s_add_co_i32 s33, s33, 0x149f0
s_lshl_b32 s1, s1, 8
s_lshl_b32 s35, s15, 14
s_add_co_i32 s1, s33, s1
s_lshl_b32 s33, s15, 9
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[16:23]
v_add3_u32 v19, s35, s33, v18
s_wait_tensorcnt 0x8
s_lshl_b32 s0, s15, 13
s_lshl_b32 s1, s15, 8
s_add_co_i32 s0, s0, 0x149f0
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
s_cmp_lg_u32 s14, s5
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
v_wmma_f32_16x16x32_bf16 v[2:9], v[84:91], v[20:27], v[2:9]
s_wait_dscnt 0xd
v_wmma_f32_16x16x32_bf16 v[10:17], v[84:91], v[92:99], v[10:17]
s_wait_dscnt 0xb
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[100:107], v[28:35], v[2:9]
s_wait_dscnt 0x9
v_wmma_f32_16x16x32_bf16 v[10:17], v[100:107], v[108:115], v[10:17]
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
v_wmma_f32_16x16x32_bf16 v[2:9], v[20:27], v[36:43], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[20:27], v[116:123], v[10:17]
s_wait_dscnt 0xb
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[28:35], v[44:51], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[28:35], v[124:131], v[10:17]
s_wait_dscnt 0x6
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[92:99], v[52:59], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[92:99], v[132:139], v[10:17]
s_wait_dscnt 0x4
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[100:107], v[60:67], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[100:107], v[140:147], v[10:17]
s_wait_dscnt 0x2
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[108:115], v[68:75], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[108:115], v[148:155], v[10:17]
s_wait_dscnt 0x0
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[156:163], v[76:83], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[156:163], v[84:91], v[10:17]
s_cbranch_scc1 .Lp0103_gluon_band_bb0_5
s_mul_hi_u32 s0, s13, 0xcccccccd
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_lshr_b32 s0, s0, 2
s_mul_i32 s0, s0, 5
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
s_mov_b32 s5, s31
.Lp0103_gluon_band_bb0_8:
s_lshl_b32 s0, s12, 8
s_lshl_b32 s1, s33, 14
s_mov_b32 s19, 0
s_lshl_b32 s13, s33, 9
s_mov_b32 s36, 1
s_mov_b32 s16, 32
s_mov_b32 s12, 0x7910000
s_mov_b32 s17, s29
s_mov_b32 s18, s30
s_sub_co_i32 s0, s10, s0
s_add_co_i32 s37, s1, s13
s_add_co_i32 s10, s0, 0x100
s_mov_b32 s20, 16
s_max_i32 s52, s10, 0
s_lshl_b32 s23, s33, 13
s_lshr_b64 s[14:15], s[52:53], 16
s_lshl_b32 s13, s52, 16
s_mov_b32 s15, s27
s_lshl_b32 s24, s33, 8
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[12:19]
v_dual_lshrrev_b32 v18, 1, v1 :: v_dual_bitop2_b32 v0, 15, v0 bitop3:0x40
s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_2)
v_lshl_or_b32 v1, v0, 9, v1
v_mad_u32 v19, s34, v0, v18
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_3)
v_lshl_add_u32 v1, v0, 4, v1
v_or_b32_e32 v0, s48, v0
v_dual_lshlrev_b32 v20, 1, v19 :: v_dual_bitop2_b32 v18, s50, v18 bitop3:0x54
s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)
v_cmp_gt_i32_e32 vcc_lo, s8, v0
v_cmp_gt_i32_e64 s0, s9, v18
v_or_b32_e32 v0, 16, v0
s_delay_alu instid0(VALU_DEP_1)
v_cmp_gt_i32_e64 s1, s8, v0
s_and_b32 vcc_lo, vcc_lo, s0
s_lshr_b64 s[8:9], s[10:11], 16
s_add_co_i32 s9, s23, 0x149f0
s_lshr_b32 s11, s8, 16
s_add_co_i32 s37, s9, s24
s_or_b32 s11, s11, s4
s_and_b32 s4, s10, 0xffff
s_max_i32 s9, s11, 0
s_lshl_b32 s8, s8, 16
s_mov_b32 s38, s2
s_or_b32 s8, s8, s4
s_mov_b32 s39, s3
s_max_i32 s8, s8, 0
s_lshr_b32 s2, s9, 16
s_lshr_b64 s[14:15], s[8:9], 16
s_lshl_b32 s13, s8, 16
s_or_b32 s15, s2, 0x1000000
s_mov_b32 s16, s20
s_mov_b32 s17, s21
s_mov_b32 s18, s22
s_mul_hi_u32 s2, s5, 0xcccccccd
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[12:19]
v_cndmask_b32_e32 v186, 0x80000000, v20, vcc_lo
s_wait_tensorcnt 0x8
s_lshl_b32 s8, s34, 4
s_lshr_b32 s2, s2, 2
s_add_co_i32 s9, s5, 1
s_mul_i32 s2, s2, 5
s_add_co_i32 s10, s5, 2
s_sub_co_i32 s2, s5, s2
s_add_co_i32 s11, s5, 3
s_lshl_b32 s12, s2, 14
s_lshl_b32 s13, s2, 9
s_lshl_b32 s3, s2, 13
s_lshl_b32 s14, s2, 8
s_add_co_i32 s15, s3, 0x149f0
s_add_co_i32 s16, s5, 4
s_ashr_i32 s49, s48, 31
s_ashr_i32 s35, s34, 31
s_ashr_i32 s51, s50, 31
s_mul_hi_u32 s17, s9, 0xcccccccd
s_mul_hi_u32 s18, s10, 0xcccccccd
s_mul_hi_u32 s20, s11, 0xcccccccd
s_mul_hi_u32 s21, s16, 0xcccccccd
s_mul_u64 s[2:3], s[48:49], s[34:35]
s_lshl_b64 s[4:5], s[50:51], 1
s_lshr_b32 s17, s17, 2
s_lshr_b32 s18, s18, 2
s_lshr_b32 s20, s20, 2
s_lshr_b32 s21, s21, 2
s_mul_i32 s17, s17, 5
s_mul_i32 s18, s18, 5
s_mul_i32 s20, s20, 5
s_mul_i32 s21, s21, 5
s_lshl_b64 s[2:3], s[2:3], 1
s_sub_co_i32 s9, s9, s17
s_sub_co_i32 s10, s10, s18
v_add3_u32 v0, s12, s13, v1
v_add3_u32 v187, s15, s14, v1
v_add_lshl_u32 v18, v19, s8, 1
s_and_b32 vcc_lo, s1, s0
s_lshl_b32 s0, s9, 14
s_delay_alu instid0(VALU_DEP_1)
v_cndmask_b32_e32 v188, 0x80000000, v18, vcc_lo
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v0
ds_load_b128 v[22:25], v0 offset:32
ds_load_b128 v[26:29], v187
ds_load_b128 v[30:33], v187 offset:32
ds_load_b128 v[34:37], v0 offset:8448
ds_load_b128 v[38:41], v0 offset:8480
s_lshl_b32 s1, s9, 9
ds_load_b128 v[42:45], v0 offset:64
ds_load_b128 v[46:49], v0 offset:96
ds_load_b128 v[50:53], v187 offset:64
ds_load_b128 v[54:57], v187 offset:96
ds_load_b128 v[58:61], v0 offset:128
ds_load_b128 v[62:65], v0 offset:160
ds_load_b128 v[66:69], v0 offset:192
ds_load_b128 v[70:73], v0 offset:224
ds_load_b128 v[74:77], v0 offset:256
ds_load_b128 v[78:81], v0 offset:288
v_add3_u32 v189, s0, s1, v1
s_lshl_b32 s0, s9, 13
s_lshl_b32 s1, s9, 8
s_add_co_i32 s0, s0, 0x149f0
s_lshl_b32 s8, s10, 14
v_add3_u32 v190, s0, s1, v1
s_lshl_b32 s0, s10, 9
s_lshl_b32 s1, s10, 13
v_add3_u32 v191, s8, s0, v1
s_add_co_i32 s0, s1, 0x149f0
s_lshl_b32 s1, s10, 8
s_sub_co_i32 s8, s11, s20
v_add3_u32 v192, s0, s1, v1
ds_load_b128 v[82:85], v0 offset:320
ds_load_b128 v[86:89], v0 offset:352
s_lshl_b32 s0, s8, 14
s_lshl_b32 s1, s8, 9
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[18:25], v[2:9]
s_lshl_b32 s9, s8, 13
v_add3_u32 v193, s0, s1, v1
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[10:17], v[26:33], v[34:41], v[10:17]
s_add_co_i32 s0, s9, 0x149f0
s_lshl_b32 s1, s8, 8
s_sub_co_i32 s8, s16, s21
v_add3_u32 v194, s0, s1, v1
s_wait_dscnt 0x8
v_wmma_f32_16x16x32_bf16 v[2:9], v[50:57], v[42:49], v[2:9]
s_lshl_b32 s0, s8, 14
s_lshl_b32 s1, s8, 9
s_wait_alu depctr_va_vdst(4)
ds_load_b128 v[90:93], v0 offset:8512
ds_load_b128 v[94:97], v0 offset:8544
ds_load_b128 v[98:101], v187 offset:128
ds_load_b128 v[102:105], v187 offset:160
ds_load_b128 v[106:109], v0 offset:8576
ds_load_b128 v[110:113], v0 offset:8608
ds_load_b128 v[114:117], v0 offset:384
ds_load_b128 v[118:121], v0 offset:416
ds_load_b128 v[122:125], v0 offset:448
ds_load_b128 v[126:129], v0 offset:480
ds_load_b128 v[130:133], v0 offset:8640
ds_load_b128 v[134:137], v0 offset:8672
ds_load_b128 v[138:141], v0 offset:8704
ds_load_b128 v[142:145], v0 offset:8736
v_add3_u32 v195, s0, s1, v1
s_lshl_b32 s0, s8, 13
s_lshl_b32 s1, s8, 8
s_add_co_i32 s0, s0, 0x149f0
ds_load_b128 v[146:149], v0 offset:8768
ds_load_b128 v[150:153], v0 offset:8800
v_add3_u32 v1, s0, s1, v1
s_add_nc_u64 s[0:1], s[6:7], s[2:3]
s_mov_b32 s18, 0xffffff
s_add_nc_u64 s[0:1], s[0:1], s[4:5]
s_delay_alu instid0(SALU_CYCLE_1)
s_or_b64 s[16:17], s[0:1], 0xfc00000000000000
ds_load_b128 v[154:157], v0 offset:8832
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[158:161], v0 offset:8864
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[10:17], v[50:57], v[90:97], v[10:17]
ds_load_b128 v[162:165], v187 offset:192
ds_load_b128 v[166:169], v187 offset:224
ds_load_b128 v[170:173], v0 offset:8896
ds_load_b128 v[174:177], v0 offset:8928
ds_load_b128 v[178:181], v187 offset:256
ds_load_b128 v[182:185], v187 offset:288
ds_load_b128 v[18:21], v187 offset:320
s_wait_dscnt 0x15
v_wmma_f32_16x16x32_bf16 v[2:9], v[98:105], v[58:65], v[2:9]
ds_load_b128 v[22:25], v187 offset:352
s_wait_alu depctr_va_vdst(6)
ds_load_b128 v[26:29], v187 offset:384
ds_load_b128 v[30:33], v187 offset:416
ds_load_b128 v[34:37], v187 offset:448
ds_load_b128 v[38:41], v187 offset:480
s_wait_dscnt 0x18
v_wmma_f32_16x16x32_bf16 v[10:17], v[98:105], v[106:113], v[10:17]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[2:9], v[162:169], v[66:73], v[2:9]
s_delay_alu instid0(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[162:169], v[130:137], v[10:17]
s_wait_tensorcnt 0x6
s_wait_dscnt 0x0
s_wait_alu depctr_va_vdst(7)
ds_load_b128 v[42:45], v189
ds_load_b128 v[46:49], v189 offset:32
s_wait_alu depctr_va_vdst(4)
ds_load_b128 v[50:53], v189 offset:64
ds_load_b128 v[54:57], v189 offset:96
v_wmma_f32_16x16x32_bf16 v[2:9], v[178:185], v[74:81], v[2:9]
s_wait_alu depctr_va_vdst(4)
ds_load_b128 v[58:61], v189 offset:128
ds_load_b128 v[62:65], v189 offset:160
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[66:69], v189 offset:192
ds_load_b128 v[70:73], v189 offset:224
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[74:77], v189 offset:256
ds_load_b128 v[78:81], v189 offset:288
ds_load_b128 v[90:93], v189 offset:320
v_wmma_f32_16x16x32_bf16 v[10:17], v[178:185], v[138:145], v[10:17]
ds_load_b128 v[94:97], v189 offset:352
ds_load_b128 v[98:101], v189 offset:384
ds_load_b128 v[102:105], v189 offset:416
ds_load_b128 v[106:109], v189 offset:448
ds_load_b128 v[110:113], v189 offset:480
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[82:89], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[18:25], v[146:153], v[10:17]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[114:121], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[26:33], v[154:161], v[10:17]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[122:129], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[34:41], v[170:177], v[10:17]
s_wait_alu depctr_va_vdst(4)
ds_load_b128 v[18:21], v190
ds_load_b128 v[22:25], v190 offset:32
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[26:29], v189 offset:8448
ds_load_b128 v[30:33], v189 offset:8480
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[34:37], v190 offset:64
ds_load_b128 v[38:41], v190 offset:96
ds_load_b128 v[82:85], v189 offset:8512
ds_load_b128 v[86:89], v189 offset:8544
ds_load_b128 v[114:117], v189 offset:8576
ds_load_b128 v[118:121], v189 offset:8608
ds_load_b128 v[122:125], v189 offset:8640
ds_load_b128 v[126:129], v189 offset:8672
ds_load_b128 v[130:133], v189 offset:8704
ds_load_b128 v[134:137], v189 offset:8736
ds_load_b128 v[138:141], v189 offset:8768
ds_load_b128 v[142:145], v189 offset:8800
ds_load_b128 v[146:149], v189 offset:8832
ds_load_b128 v[150:153], v189 offset:8864
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[42:49], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[42:45], v189 offset:8896
ds_load_b128 v[46:49], v189 offset:8928
ds_load_b128 v[154:157], v190 offset:128
ds_load_b128 v[158:161], v190 offset:160
ds_load_b128 v[162:165], v190 offset:192
ds_load_b128 v[166:169], v190 offset:224
ds_load_b128 v[170:173], v190 offset:256
s_wait_dscnt 0x15
v_wmma_f32_16x16x32_bf16 v[10:17], v[18:25], v[26:33], v[10:17]
ds_load_b128 v[174:177], v190 offset:288
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v190 offset:320
ds_load_b128 v[22:25], v190 offset:352
ds_load_b128 v[26:29], v190 offset:384
ds_load_b128 v[30:33], v190 offset:416
ds_load_b128 v[178:181], v190 offset:448
ds_load_b128 v[182:185], v190 offset:480
s_wait_dscnt 0x1a
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[50:57], v[2:9]
s_wait_dscnt 0x18
v_wmma_f32_16x16x32_bf16 v[10:17], v[34:41], v[82:89], v[10:17]
s_wait_dscnt 0xa
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[154:161], v[58:65], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[154:161], v[114:121], v[10:17]
s_wait_tensorcnt 0x4
s_wait_dscnt 0x0
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[34:37], v191
ds_load_b128 v[38:41], v191 offset:32
ds_load_b128 v[50:53], v191 offset:64
ds_load_b128 v[54:57], v191 offset:96
v_wmma_f32_16x16x32_bf16 v[2:9], v[162:169], v[66:73], v[2:9]
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[58:61], v191 offset:128
ds_load_b128 v[62:65], v191 offset:160
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[66:69], v191 offset:192
ds_load_b128 v[70:73], v191 offset:224
ds_load_b128 v[82:85], v191 offset:256
ds_load_b128 v[86:89], v191 offset:288
ds_load_b128 v[114:117], v191 offset:320
v_wmma_f32_16x16x32_bf16 v[10:17], v[162:169], v[122:129], v[10:17]
ds_load_b128 v[118:121], v191 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[122:125], v191 offset:384
ds_load_b128 v[126:129], v191 offset:416
ds_load_b128 v[154:157], v191 offset:448
ds_load_b128 v[158:161], v191 offset:480
v_wmma_f32_16x16x32_bf16 v[2:9], v[170:177], v[74:81], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[170:177], v[130:137], v[10:17]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[90:97], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[18:25], v[138:145], v[10:17]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[98:105], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[26:33], v[146:153], v[10:17]
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[18:21], v192
ds_load_b128 v[22:25], v192 offset:32
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v191 offset:8448
ds_load_b128 v[30:33], v191 offset:8480
ds_load_b128 v[74:77], v191 offset:8512
ds_load_b128 v[78:81], v191 offset:8544
ds_load_b128 v[90:93], v191 offset:8576
v_wmma_f32_16x16x32_bf16 v[2:9], v[178:185], v[106:113], v[2:9]
ds_load_b128 v[94:97], v191 offset:8608
ds_load_b128 v[98:101], v191 offset:8640
ds_load_b128 v[102:105], v191 offset:8672
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[106:109], v191 offset:8704
ds_load_b128 v[110:113], v191 offset:8736
ds_load_b128 v[130:133], v191 offset:8768
ds_load_b128 v[134:137], v191 offset:8800
v_wmma_f32_16x16x32_bf16 v[10:17], v[178:185], v[42:49], v[10:17]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[42:45], v192 offset:64
ds_load_b128 v[46:49], v192 offset:96
ds_load_b128 v[138:141], v191 offset:8832
ds_load_b128 v[142:145], v191 offset:8864
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[34:41], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[34:37], v191 offset:8896
ds_load_b128 v[38:41], v191 offset:8928
ds_load_b128 v[146:149], v192 offset:128
ds_load_b128 v[150:153], v192 offset:160
ds_load_b128 v[162:165], v192 offset:192
s_wait_dscnt 0x13
v_wmma_f32_16x16x32_bf16 v[10:17], v[18:25], v[26:33], v[10:17]
ds_load_b128 v[166:169], v192 offset:224
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v192 offset:256
ds_load_b128 v[22:25], v192 offset:288
ds_load_b128 v[26:29], v192 offset:320
ds_load_b128 v[30:33], v192 offset:352
ds_load_b128 v[170:173], v192 offset:384
ds_load_b128 v[174:177], v192 offset:416
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[42:49], v[50:57], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[50:53], v192 offset:448
ds_load_b128 v[54:57], v192 offset:480
v_wmma_f32_16x16x32_bf16 v[10:17], v[42:49], v[74:81], v[10:17]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[2:9], v[146:153], v[58:65], v[2:9]
s_delay_alu instid0(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[146:153], v[90:97], v[10:17]
s_wait_tensorcnt 0x2
s_wait_dscnt 0x0
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[42:45], v193
ds_load_b128 v[46:49], v193 offset:32
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[58:61], v193 offset:64
ds_load_b128 v[62:65], v193 offset:96
v_wmma_f32_16x16x32_bf16 v[2:9], v[162:169], v[66:73], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[66:69], v193 offset:128
ds_load_b128 v[70:73], v193 offset:160
ds_load_b128 v[74:77], v193 offset:192
ds_load_b128 v[78:81], v193 offset:224
ds_load_b128 v[90:93], v193 offset:256
ds_load_b128 v[94:97], v193 offset:288
ds_load_b128 v[146:149], v193 offset:320
v_wmma_f32_16x16x32_bf16 v[10:17], v[162:169], v[98:105], v[10:17]
ds_load_b128 v[150:153], v193 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[98:101], v193 offset:384
ds_load_b128 v[102:105], v193 offset:416
ds_load_b128 v[162:165], v193 offset:448
ds_load_b128 v[166:169], v193 offset:480
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[82:89], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[18:25], v[106:113], v[10:17]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[114:121], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[26:33], v[130:137], v[10:17]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[170:177], v[122:129], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[170:177], v[138:145], v[10:17]
s_wait_alu depctr_va_vdst(4)
ds_load_b128 v[18:21], v194
ds_load_b128 v[22:25], v194 offset:32
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[26:29], v193 offset:8448
ds_load_b128 v[30:33], v193 offset:8480
ds_load_b128 v[82:85], v193 offset:8512
ds_load_b128 v[86:89], v193 offset:8544
ds_load_b128 v[106:109], v193 offset:8576
v_wmma_f32_16x16x32_bf16 v[2:9], v[50:57], v[154:161], v[2:9]
ds_load_b128 v[110:113], v193 offset:8608
ds_load_b128 v[114:117], v193 offset:8640
ds_load_b128 v[118:121], v193 offset:8672
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[122:125], v193 offset:8704
ds_load_b128 v[126:129], v193 offset:8736
ds_load_b128 v[130:133], v193 offset:8768
ds_load_b128 v[134:137], v193 offset:8800
v_wmma_f32_16x16x32_bf16 v[10:17], v[50:57], v[34:41], v[10:17]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[34:37], v194 offset:64
ds_load_b128 v[38:41], v194 offset:96
ds_load_b128 v[50:53], v193 offset:8832
ds_load_b128 v[54:57], v193 offset:8864
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[42:49], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[42:45], v193 offset:8896
ds_load_b128 v[46:49], v193 offset:8928
ds_load_b128 v[138:141], v194 offset:128
ds_load_b128 v[142:145], v194 offset:160
ds_load_b128 v[154:157], v194 offset:192
s_wait_dscnt 0x13
v_wmma_f32_16x16x32_bf16 v[10:17], v[18:25], v[26:33], v[10:17]
ds_load_b128 v[158:161], v194 offset:224
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v194 offset:256
ds_load_b128 v[22:25], v194 offset:288
ds_load_b128 v[26:29], v194 offset:320
ds_load_b128 v[30:33], v194 offset:352
ds_load_b128 v[170:173], v194 offset:384
ds_load_b128 v[174:177], v194 offset:416
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[58:65], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[58:61], v194 offset:448
ds_load_b128 v[62:65], v194 offset:480
v_wmma_f32_16x16x32_bf16 v[10:17], v[34:41], v[82:89], v[10:17]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[2:9], v[138:145], v[66:73], v[2:9]
s_delay_alu instid0(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[138:145], v[106:113], v[10:17]
s_wait_tensorcnt 0x0
s_wait_dscnt 0x0
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[34:37], v1
ds_load_b128 v[38:41], v1 offset:32
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[66:69], v1 offset:64
ds_load_b128 v[70:73], v1 offset:96
v_wmma_f32_16x16x32_bf16 v[2:9], v[154:161], v[74:81], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[74:77], v1 offset:128
ds_load_b128 v[78:81], v1 offset:160
ds_load_b128 v[82:85], v1 offset:192
ds_load_b128 v[86:89], v1 offset:224
ds_load_b128 v[106:109], v1 offset:256
ds_load_b128 v[110:113], v1 offset:288
ds_load_b128 v[138:141], v1 offset:320
v_wmma_f32_16x16x32_bf16 v[10:17], v[154:161], v[114:121], v[10:17]
ds_load_b128 v[142:145], v1 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[114:117], v1 offset:384
ds_load_b128 v[118:121], v1 offset:416
ds_load_b128 v[154:157], v1 offset:448
ds_load_b128 v[158:161], v1 offset:480
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[90:97], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[18:25], v[122:129], v[10:17]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[146:153], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[26:33], v[130:137], v[10:17]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[170:177], v[98:105], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[170:177], v[50:57], v[10:17]
s_wait_alu depctr_va_vdst(4)
ds_load_b128 v[18:21], v195
ds_load_b128 v[22:25], v195 offset:32
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[26:29], v195 offset:64
ds_load_b128 v[30:33], v195 offset:96
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[50:53], v195 offset:128
ds_load_b128 v[54:57], v195 offset:160
ds_load_b128 v[90:93], v195 offset:192
v_wmma_f32_16x16x32_bf16 v[2:9], v[58:65], v[162:169], v[2:9]
ds_load_b128 v[94:97], v195 offset:224
ds_load_b128 v[98:101], v195 offset:256
ds_load_b128 v[102:105], v195 offset:288
ds_load_b128 v[122:125], v195 offset:320
ds_load_b128 v[126:129], v195 offset:352
ds_load_b128 v[130:133], v195 offset:384
ds_load_b128 v[134:137], v195 offset:416
v_wmma_f32_16x16x32_bf16 v[10:17], v[58:65], v[42:49], v[10:17]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[42:45], v195 offset:448
ds_load_b128 v[46:49], v195 offset:480
ds_load_b128 v[58:61], v195 offset:8448
ds_load_b128 v[62:65], v195 offset:8480
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[18:25], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v195 offset:8512
ds_load_b128 v[22:25], v195 offset:8544
ds_load_b128 v[146:149], v195 offset:8576
ds_load_b128 v[150:153], v195 offset:8608
ds_load_b128 v[162:165], v195 offset:8640
s_wait_dscnt 0x13
v_wmma_f32_16x16x32_bf16 v[2:9], v[66:73], v[26:33], v[2:9]
ds_load_b128 v[166:169], v195 offset:8672
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v195 offset:8704
ds_load_b128 v[30:33], v195 offset:8736
ds_load_b128 v[170:173], v195 offset:8768
ds_load_b128 v[174:177], v195 offset:8800
ds_load_b128 v[178:181], v195 offset:8832
ds_load_b128 v[182:185], v195 offset:8864
s_wait_dscnt 0x18
v_wmma_f32_16x16x32_bf16 v[2:9], v[74:81], v[50:57], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[50:53], v195 offset:8896
ds_load_b128 v[54:57], v195 offset:8928
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[10:17], v[34:41], v[58:65], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[82:89], v[90:97], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[106:113], v[98:105], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[138:145], v[122:129], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[114:121], v[130:137], v[2:9]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[10:17], v[66:73], v[18:25], v[10:17]
s_wait_dscnt 0xa
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[10:17], v[74:81], v[146:153], v[10:17]
s_wait_dscnt 0x8
v_wmma_f32_16x16x32_bf16 v[10:17], v[82:89], v[162:169], v[10:17]
s_wait_dscnt 0x6
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[10:17], v[106:113], v[26:33], v[10:17]
s_wait_dscnt 0x4
v_wmma_f32_16x16x32_bf16 v[10:17], v[138:145], v[170:177], v[10:17]
s_wait_dscnt 0x2
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_2) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[114:121], v[178:185], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[154:161], v[42:49], v[2:9]
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[10:17], v[154:161], v[50:57], v[10:17]
s_wait_alu depctr_vm_vsrc(6)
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
buffer_store_b128 v[0:3], v186, s[16:19], null offen
s_wait_alu depctr_va_vdst(0)
buffer_store_b128 v[4:7], v188, s[16:19], null offen
s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
s_endpgm
"""
