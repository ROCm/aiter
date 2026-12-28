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
s_mov_b32 s17, s12
s_add_co_i32 s0, s8, 15
s_abs_i32 s11, ttmp9
s_ashr_i32 s1, s0, 31
s_mov_b32 s27, 0
s_lshr_b32 s1, s1, 28
s_mov_b32 s28, 1
s_add_co_i32 s0, s0, s1
s_mov_b32 s24, 16
s_ashr_i32 s13, s0, 4
s_mov_b32 s20, 0x7910000
s_abs_i32 s0, s13
s_xor_b32 s1, ttmp9, s13
s_cvt_f32_u32 s12, s0
s_ashr_i32 s14, s1, 31
s_sub_co_i32 s15, 0, s0
s_mov_b32 s29, s27
v_s_rcp_f32 s1, s12
v_and_b32_e32 v1, 16, v0
s_delay_alu instid0(TRANS32_DEP_1)
s_mul_f32 s1, s1, 0x4f7ffffe
s_mov_b32 s49, 0xc5f0
s_mov_b32 s45, 0xe6f0
s_mov_b32 s41, 0x107f0
s_cvt_u32_f32 s18, s1
s_mov_b32 s37, 0x128f0
s_mov_b32 s1, 0x149f0
s_mov_b32 s48, s28
s_mul_i32 s15, s15, s18
s_mov_b32 s12, s20
s_mul_hi_u32 s15, s18, s15
s_mov_b32 s16, s24
s_add_co_i32 s18, s18, s15
s_mov_b32 s19, s27
s_mul_hi_u32 s15, s11, s18
s_mov_b32 s44, s28
s_mul_i32 s18, s15, s0
s_add_co_i32 s21, s15, 1
s_sub_co_i32 s11, s11, s18
s_mov_b32 s40, s28
s_sub_co_i32 s18, s11, s0
s_cmp_ge_u32 s11, s0
s_mov_b32 s36, s28
s_cselect_b32 s15, s21, s15
s_cselect_b32 s11, s18, s11
s_add_co_i32 s18, s15, 1
s_cmp_ge_u32 s11, s0
s_mov_b32 s0, s28
s_cselect_b32 s11, s18, s15
s_ashr_i32 s15, s25, 31
s_max_i32 s56, s10, 0
s_xor_b32 s11, s11, s14
s_and_b32 s26, s15, 0xffff
s_sub_co_i32 s11, s11, s14
s_lshl_b32 s21, s56, 16
s_mul_i32 s13, s11, s13
s_ashr_i32 s14, s17, 31
s_sub_co_i32 s13, ttmp9, s13
s_add_co_i32 s35, s10, 0xff
s_lshl_b32 s52, s13, 4
s_and_b32 s18, s14, 0xffff
s_mul_i32 s14, s52, s25
s_sub_co_i32 s13, s8, s52
s_ashr_i32 s15, s14, 31
s_max_i32 s57, s13, 0
s_lshl_b64 s[14:15], s[14:15], 1
s_lshr_b64 s[22:23], s[56:57], 16
s_add_nc_u64 s[30:31], s[2:3], s[14:15]
s_lshr_b32 s2, s57, 16
s_bitset1_b32 s31, 31
s_or_b32 s23, s2, 0x1000000
s_mov_b32 s2, s56
tensor_load_to_lds s[28:31], s[20:27]
s_lshl_b32 s54, s11, 4
s_mov_b32 s13, s21
s_mul_i32 s14, s54, s17
s_sub_co_i32 s11, s9, s54
s_ashr_i32 s15, s14, 31
s_max_i32 s3, s11, 0
s_lshl_b64 s[38:39], s[14:15], 1
s_lshr_b64 s[14:15], s[2:3], 16
s_add_nc_u64 s[50:51], s[4:5], s[38:39]
s_lshr_b32 s2, s3, 16
s_bitset1_b32 s51, 31
s_or_b32 s15, s2, 0x1000000
s_ashr_i32 s2, s35, 31
s_wait_tensorcnt 0xa
tensor_load_to_lds s[48:51], s[12:19]
s_add_nc_u64 s[30:31], s[30:31], 0x200
s_movk_i32 s29, 0x2100
s_lshr_b32 s2, s2, 24
s_wait_tensorcnt 0xa
tensor_load_to_lds s[28:31], s[20:27]
s_add_nc_u64 s[46:47], s[50:51], 0x200
s_add_co_i32 s4, s35, s2
s_wait_tensorcnt 0xa
tensor_load_to_lds s[44:47], s[12:19]
s_add_nc_u64 s[30:31], s[30:31], 0x200
s_movk_i32 s29, 0x4200
s_add_nc_u64 s[42:43], s[46:47], 0x200
s_wait_tensorcnt 0xa
tensor_load_to_lds s[28:31], s[20:27]
s_wait_tensorcnt 0xa
tensor_load_to_lds s[40:43], s[12:19]
s_add_nc_u64 s[30:31], s[30:31], 0x200
s_movk_i32 s29, 0x6300
s_cmp_gt_i32 s35, 0x6ff
s_wait_tensorcnt 0xa
tensor_load_to_lds s[28:31], s[20:27]
s_add_nc_u64 s[38:39], s[42:43], 0x200
s_add_nc_u64 s[30:31], s[30:31], 0x200
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[12:19]
s_mov_b32 s29, 0x8400
s_add_nc_u64 s[2:3], s[38:39], 0x200
s_wait_tensorcnt 0xa
tensor_load_to_lds s[28:31], s[20:27]
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[12:19]
s_add_nc_u64 s[2:3], s[2:3], 0x200
s_add_nc_u64 s[38:39], s[30:31], 0x200
s_cbranch_scc1 .Lp0103_gluon_band_bb0_2
v_and_b32_e32 v2, 16, v0
s_mov_b32 s0, 0
s_branch .Lp0103_gluon_band_bb0_3
.Lp0103_gluon_band_bb0_2:
s_mov_b32 s0, -1
.Lp0103_gluon_band_bb0_3:
s_and_b32 s5, s11, 0xffff0000
s_ashr_i32 s33, s4, 8
s_and_b32 s0, s0, exec_lo
s_cselect_b32 s0, 1, 0
s_delay_alu instid0(SALU_CYCLE_1)
s_cmp_lg_u32 s0, 1
s_cbranch_scc1 .Lp0103_gluon_band_bb0_8
s_mov_b32 s16, 16
s_lshr_b64 s[0:1], s[10:11], 16
s_mov_b32 s19, 0
s_lshl_b32 s13, s10, 16
s_mov_b32 s12, 0x7910000
s_max_i32 s40, s33, 7
s_lshr_b32 s1, s0, 16
s_lshl_b32 s0, s0, 16
s_add_co_i32 s4, s40, -6
s_or_b32 s1, s1, s5
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_max_i32 s1, s1, 0
s_lshr_b64 s[14:15], s[0:1], 16
s_lshr_b32 s0, s1, 16
s_delay_alu instid0(SALU_CYCLE_1)
s_or_b32 s15, s0, 0x1000000
s_cmp_lt_i32 s35, 0x800
s_cbranch_scc1 .Lp0103_gluon_band_bb0_9
v_dual_mov_b32 v2, 0 :: v_dual_bitop2_b32 v3, 15, v0 bitop3:0x40
s_and_b32 s35, s4, -2
s_mov_b32 s42, 5
s_mov_b32 s41, 0
s_delay_alu instid0(VALU_DEP_1)
v_mad_u32_u24 v10, 0x210, v3, v1
v_dual_mov_b32 v3, v2 :: v_dual_mov_b32 v4, v2
s_mov_b32 s43, 0xa500
v_mov_b32_e32 v5, v2
s_mov_b32 s44, 0x16af0
v_mov_b32_e32 v6, v2
s_mov_b32 s45, 0xc600
v_mov_b32_e32 v7, v2
s_mov_b32 s46, 6
v_mov_b32_e32 v8, v2
s_mov_b32 s47, 0x18bf0
v_mov_b32_e32 v9, v2
s_mov_b32 s36, 1
.Lp0103_gluon_band_bb0_6:
s_mul_hi_u32 s0, s42, 0xaaaaaaab
s_delay_alu instid0(SALU_CYCLE_1)
s_lshr_b32 s0, s0, 2
s_mul_hi_u32 s28, s41, 0xaaaaaaab
s_mul_i32 s1, s0, 0xc600
s_mov_b32 s0, s36
s_sub_co_i32 s37, s43, s1
s_sub_co_i32 s1, s44, s1
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[20:27]
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[12:19]
s_wait_tensorcnt 0xa
s_lshr_b32 s0, s28, 2
s_mul_hi_u32 s1, s46, 0xaaaaaaab
s_mul_i32 s0, s0, 0xc600
s_lshr_b32 s1, s1, 2
s_add_nc_u64 s[38:39], s[38:39], 0x200
s_mul_i32 s1, s1, 0xc600
s_add_nc_u64 s[30:31], s[2:3], 0x200
s_sub_co_i32 s37, s45, s1
s_mov_b32 s28, s36
s_add_co_i32 s42, s42, 2
s_add_co_i32 s41, s41, 2
s_add_co_i32 s46, s46, 2
s_sub_co_i32 s29, s47, s1
s_addk_co_i32 s43, 0x4200
s_addk_co_i32 s44, 0x4200
s_addk_co_i32 s45, 0x4200
s_wait_alu depctr_vm_vsrc(0)
v_subrev_nc_u32_e32 v11, s0, v10
v_add_nc_u32_e32 v10, 0x4200, v10
s_delay_alu instid0(VALU_DEP_2)
v_add_nc_u32_e32 v11, 0, v11
s_addk_co_i32 s47, 0x4200
s_cmp_lg_u32 s35, s41
s_add_nc_u64 s[2:3], s[30:31], 0x200
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[12:15], v11
ds_load_b128 v[16:19], v11 offset:32
ds_load_b128 v[20:23], v11 offset:50672
ds_load_b128 v[24:27], v11 offset:50704
ds_load_b128 v[28:31], v11 offset:64
ds_load_b128 v[32:35], v11 offset:96
ds_load_b128 v[36:39], v11 offset:50736
ds_load_b128 v[40:43], v11 offset:50768
ds_load_b128 v[44:47], v11 offset:128
ds_load_b128 v[48:51], v11 offset:160
ds_load_b128 v[52:55], v11 offset:192
ds_load_b128 v[56:59], v11 offset:224
ds_load_b128 v[60:63], v11 offset:256
ds_load_b128 v[64:67], v11 offset:288
ds_load_b128 v[68:71], v11 offset:320
ds_load_b128 v[72:75], v11 offset:352
ds_load_b128 v[76:79], v11 offset:384
ds_load_b128 v[80:83], v11 offset:416
ds_load_b128 v[84:87], v11 offset:448
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[20:27], v[12:19], v[2:9]
s_wait_dscnt 0xb
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[36:43], v[28:35], v[2:9]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[12:15], v11 offset:50800
ds_load_b128 v[16:19], v11 offset:50832
ds_load_b128 v[20:23], v11 offset:50864
ds_load_b128 v[24:27], v11 offset:50896
ds_load_b128 v[88:91], v11 offset:480
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[28:31], v11 offset:50928
ds_load_b128 v[32:35], v11 offset:50960
ds_load_b128 v[36:39], v11 offset:50992
ds_load_b128 v[40:43], v11 offset:51024
ds_load_b128 v[92:95], v11 offset:51056
ds_load_b128 v[96:99], v11 offset:51088
ds_load_b128 v[100:103], v11 offset:51120
ds_load_b128 v[104:107], v11 offset:51152
s_wait_dscnt 0xb
v_wmma_f32_16x16x32_bf16 v[2:9], v[12:19], v[44:51], v[2:9]
s_wait_dscnt 0x9
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_2) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[20:27], v[52:59], v[2:9]
s_wait_dscnt 0x0
tensor_load_to_lds s[36:39], s[20:27]
v_wmma_f32_16x16x32_bf16 v[2:9], v[28:35], v[60:67], v[2:9]
s_wait_tensorcnt 0xa
tensor_load_to_lds s[28:31], s[12:19]
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[36:43], v[68:75], v[2:9]
s_wait_tensorcnt 0xa
s_add_nc_u64 s[38:39], s[38:39], 0x200
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[12:15], v11 offset:8448
v_wmma_f32_16x16x32_bf16 v[2:9], v[92:99], v[76:83], v[2:9]
ds_load_b128 v[16:19], v11 offset:8480
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[20:23], v11 offset:59120
ds_load_b128 v[24:27], v11 offset:59152
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[28:31], v11 offset:8512
ds_load_b128 v[32:35], v11 offset:8544
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[36:39], v11 offset:8576
ds_load_b128 v[40:43], v11 offset:8608
v_wmma_f32_16x16x32_bf16 v[2:9], v[100:107], v[84:91], v[2:9]
ds_load_b128 v[44:47], v11 offset:59184
ds_load_b128 v[48:51], v11 offset:59216
ds_load_b128 v[52:55], v11 offset:8640
ds_load_b128 v[56:59], v11 offset:8672
ds_load_b128 v[60:63], v11 offset:8704
ds_load_b128 v[64:67], v11 offset:8736
ds_load_b128 v[68:71], v11 offset:8768
ds_load_b128 v[72:75], v11 offset:8800
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[76:79], v11 offset:8832
ds_load_b128 v[80:83], v11 offset:8864
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[84:87], v11 offset:8896
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[20:27], v[12:19], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[12:15], v11 offset:59248
ds_load_b128 v[16:19], v11 offset:59280
ds_load_b128 v[88:91], v11 offset:8928
ds_load_b128 v[20:23], v11 offset:59312
ds_load_b128 v[24:27], v11 offset:59344
ds_load_b128 v[92:95], v11 offset:59376
ds_load_b128 v[96:99], v11 offset:59408
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[44:51], v[28:35], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[28:31], v11 offset:59440
ds_load_b128 v[32:35], v11 offset:59472
ds_load_b128 v[44:47], v11 offset:59504
ds_load_b128 v[48:51], v11 offset:59536
ds_load_b128 v[100:103], v11 offset:59568
ds_load_b128 v[104:107], v11 offset:59600
s_wait_dscnt 0xb
v_wmma_f32_16x16x32_bf16 v[2:9], v[12:19], v[36:43], v[2:9]
s_wait_dscnt 0x8
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[20:27], v[52:59], v[2:9]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[2:9], v[92:99], v[60:67], v[2:9]
s_wait_dscnt 0x4
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[28:35], v[68:75], v[2:9]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[2:9], v[44:51], v[76:83], v[2:9]
s_wait_dscnt 0x0
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[100:107], v[84:91], v[2:9]
s_cbranch_scc1 .Lp0103_gluon_band_bb0_6
s_add_co_i32 s28, s41, 5
s_bitcmp1_b32 s40, 0
s_cselect_b32 s0, -1, 0
s_delay_alu instid0(SALU_CYCLE_1)
s_and_b32 vcc_lo, exec_lo, s0
s_cbranch_vccnz .Lp0103_gluon_band_bb0_10
s_branch .Lp0103_gluon_band_bb0_11
.Lp0103_gluon_band_bb0_8:
v_dual_mov_b32 v9, 0 :: v_dual_mov_b32 v1, v2
s_movk_i32 s0, 0x5000
s_mov_b32 s4, s27
s_delay_alu instid0(VALU_DEP_1)
v_dual_mov_b32 v8, v9 :: v_dual_mov_b32 v7, v9
v_dual_mov_b32 v6, v9 :: v_dual_mov_b32 v5, v9
v_dual_mov_b32 v4, v9 :: v_dual_mov_b32 v3, v9
v_mov_b32_e32 v2, v9
s_branch .Lp0103_gluon_band_bb0_12
.Lp0103_gluon_band_bb0_9:
v_mov_b32_e32 v9, 0
s_mov_b32 s28, 5
s_mov_b32 s35, s19
s_delay_alu instid0(VALU_DEP_1)
v_dual_mov_b32 v8, v9 :: v_dual_mov_b32 v7, v9
v_dual_mov_b32 v6, v9 :: v_dual_mov_b32 v5, v9
v_dual_mov_b32 v4, v9 :: v_dual_mov_b32 v3, v9
v_mov_b32_e32 v2, v9
s_cbranch_execz .Lp0103_gluon_band_bb0_11
.Lp0103_gluon_band_bb0_10:
s_mul_hi_u32 s0, s28, 0xaaaaaaab
s_mov_b32 s36, 1
s_lshr_b32 s1, s0, 2
s_mov_b32 s0, s36
s_mul_i32 s1, s1, 6
s_mul_hi_u32 s29, s35, 0xaaaaaaab
s_sub_co_i32 s1, s28, s1
s_lshr_b32 s29, s29, 2
s_mul_i32 s37, s1, 0x2100
v_lshlrev_b32_e32 v10, 9, v0
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[20:27]
s_delay_alu instid0(VALU_DEP_1)
v_and_b32_e32 v10, 0x1e00, v10
s_add_co_i32 s1, s37, 0xc5f0
s_mul_i32 s29, s29, 6
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[12:19]
s_wait_alu depctr_vm_vsrc(0)
v_dual_lshrrev_b32 v10, 5, v10 :: v_dual_bitop2_b32 v11, v10, v1 bitop3:0x54
s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_2) | instid1(SALU_CYCLE_1)
v_add_nc_u32_e32 v10, v11, v10
s_wait_tensorcnt 0xa
s_sub_co_i32 s0, s35, s29
s_mulk_i32 s0, 0x2100
s_add_co_i32 s28, s28, 1
v_add3_u32 v102, 0, s0, v10
s_add_nc_u64 s[38:39], s[38:39], 0x200
s_add_nc_u64 s[2:3], s[2:3], 0x200
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v102
ds_load_b128 v[14:17], v102 offset:32
ds_load_b128 v[18:21], v102 offset:50672
ds_load_b128 v[22:25], v102 offset:50704
ds_load_b128 v[26:29], v102 offset:64
ds_load_b128 v[30:33], v102 offset:96
ds_load_b128 v[34:37], v102 offset:50736
ds_load_b128 v[38:41], v102 offset:50768
ds_load_b128 v[42:45], v102 offset:128
ds_load_b128 v[46:49], v102 offset:160
ds_load_b128 v[50:53], v102 offset:192
ds_load_b128 v[54:57], v102 offset:224
ds_load_b128 v[58:61], v102 offset:256
ds_load_b128 v[62:65], v102 offset:288
ds_load_b128 v[66:69], v102 offset:320
ds_load_b128 v[70:73], v102 offset:352
ds_load_b128 v[74:77], v102 offset:384
ds_load_b128 v[78:81], v102 offset:416
ds_load_b128 v[82:85], v102 offset:448
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[10:17], v[2:9]
s_wait_dscnt 0xb
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[26:33], v[2:9]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[10:13], v102 offset:50800
ds_load_b128 v[14:17], v102 offset:50832
ds_load_b128 v[18:21], v102 offset:50864
ds_load_b128 v[22:25], v102 offset:50896
ds_load_b128 v[86:89], v102 offset:480
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v102 offset:50928
ds_load_b128 v[30:33], v102 offset:50960
ds_load_b128 v[34:37], v102 offset:50992
ds_load_b128 v[38:41], v102 offset:51024
ds_load_b128 v[90:93], v102 offset:51056
ds_load_b128 v[94:97], v102 offset:51088
ds_load_b128 v[98:101], v102 offset:51120
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[102:105], v102 offset:51152
s_wait_dscnt 0xb
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[42:49], v[2:9]
s_wait_dscnt 0x9
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[50:57], v[2:9]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[58:65], v[2:9]
s_wait_dscnt 0x4
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[66:73], v[2:9]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[2:9], v[90:97], v[74:81], v[2:9]
s_wait_dscnt 0x0
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[98:105], v[82:89], v[2:9]
.Lp0103_gluon_band_bb0_11:
s_mul_hi_u32 s0, s28, 0xaaaaaaab
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_lshr_b32 s0, s0, 2
s_mul_i32 s0, s0, 6
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_sub_co_i32 s0, s28, s0
s_lshl_b32 s0, s0, 12
.Lp0103_gluon_band_bb0_12:
s_lshl_b32 s1, s33, 8
s_mov_b32 s28, 16
s_lshr_b32 s12, s0, 5
s_mov_b32 s31, 0
s_mov_b32 s36, 1
s_mov_b32 s24, 0x7910000
s_mov_b32 s29, s25
s_mov_b32 s30, s26
s_sub_co_i32 s1, s10, s1
s_add_co_i32 s12, s12, s0
s_add_co_i32 s10, s1, 0x100
s_lshl1_add_u32 s37, s12, 0
s_max_i32 s56, s10, 0
s_lshr_b64 s[12:13], s[10:11], 16
s_lshr_b64 s[26:27], s[56:57], 16
s_lshl_b32 s25, s56, 16
s_mov_b32 s27, s23
s_lshr_b32 s1, s12, 16
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[24:31]
v_dual_lshrrev_b32 v10, 1, v1 :: v_dual_bitop2_b32 v0, 15, v0 bitop3:0x40
s_wait_alu depctr_vm_vsrc(0)
s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_3) | instid1(VALU_DEP_4)
v_mul_lo_u32 v11, s34, v0
v_lshl_or_b32 v1, v0, 9, v1
v_or_b32_e32 v12, s52, v0
v_or_b32_e32 v13, s54, v10
v_add_lshl_u32 v10, v11, v10, 1
s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)
v_lshl_add_u32 v0, v0, 4, v1
v_cmp_gt_i32_e32 vcc_lo, s8, v12
s_delay_alu instid0(VALU_DEP_4)
v_cmp_gt_i32_e64 s0, s9, v13
s_and_b32 vcc_lo, vcc_lo, s0
s_add_co_i32 s37, s37, 0xc5f0
s_or_b32 s1, s1, s5
s_and_b32 s0, s10, 0xffff
s_max_i32 s1, s1, 0
s_lshl_b32 s5, s12, 16
s_mov_b32 s38, s2
s_or_b32 s5, s5, s0
s_mov_b32 s39, s3
s_max_i32 s0, s5, 0
s_lshr_b32 s2, s1, 16
s_lshr_b64 s[26:27], s[0:1], 16
s_lshl_b32 s25, s0, 16
s_or_b32 s27, s2, 0x1000000
s_mov_b32 s29, s17
s_mov_b32 s30, s18
s_mul_hi_u32 s0, s4, 0xaaaaaaab
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[24:31]
v_cndmask_b32_e32 v138, 0x80000000, v10, vcc_lo
s_wait_tensorcnt 0xa
s_lshr_b32 s0, s0, 2
s_add_co_i32 s1, s4, 1
s_mul_i32 s0, s0, 6
s_mul_hi_u32 s2, s1, 0xaaaaaaab
s_sub_co_i32 s0, s4, s0
s_lshr_b32 s2, s2, 2
s_mul_i32 s5, s0, 0x2100
s_mul_i32 s2, s2, 6
s_add_co_i32 s0, s4, 2
s_sub_co_i32 s1, s1, s2
s_add_co_i32 s2, s4, 3
s_mul_i32 s8, s1, 0x2100
s_mul_hi_u32 s1, s0, 0xaaaaaaab
s_add_co_i32 s9, s4, 4
s_lshr_b32 s1, s1, 2
s_add_co_i32 s4, s4, 5
s_mul_i32 s1, s1, 6
s_ashr_i32 s53, s52, 31
s_sub_co_i32 s0, s0, s1
s_ashr_i32 s35, s34, 31
s_mul_i32 s10, s0, 0x2100
s_mul_hi_u32 s0, s2, 0xaaaaaaab
s_ashr_i32 s55, s54, 31
s_lshr_b32 s0, s0, 2
s_mul_hi_u32 s3, s9, 0xaaaaaaab
s_mul_i32 s0, s0, 6
s_mul_hi_u32 s11, s4, 0xaaaaaaab
s_sub_co_i32 s2, s2, s0
s_mul_u64 s[0:1], s[52:53], s[34:35]
s_mul_i32 s12, s2, 0x2100
s_lshr_b32 s13, s3, 2
s_lshl_b64 s[2:3], s[54:55], 1
s_mul_i32 s13, s13, 6
s_lshr_b32 s11, s11, 2
v_add3_u32 v1, 0, s5, v0
v_add3_u32 v134, 0, s8, v0
v_add3_u32 v139, 0, s10, v0
v_add3_u32 v140, 0, s12, v0
s_sub_co_i32 s5, s9, s13
s_mul_i32 s11, s11, 6
s_mulk_i32 s5, 0x2100
s_sub_co_i32 s4, s4, s11
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v1
ds_load_b128 v[14:17], v1 offset:32
ds_load_b128 v[18:21], v1 offset:50672
ds_load_b128 v[22:25], v1 offset:50704
ds_load_b128 v[26:29], v1 offset:64
ds_load_b128 v[30:33], v1 offset:96
ds_load_b128 v[34:37], v1 offset:50736
ds_load_b128 v[38:41], v1 offset:50768
ds_load_b128 v[42:45], v1 offset:128
ds_load_b128 v[46:49], v1 offset:160
ds_load_b128 v[50:53], v1 offset:192
ds_load_b128 v[54:57], v1 offset:224
ds_load_b128 v[58:61], v1 offset:256
ds_load_b128 v[62:65], v1 offset:288
ds_load_b128 v[66:69], v1 offset:320
ds_load_b128 v[70:73], v1 offset:352
v_add3_u32 v141, 0, s5, v0
s_mulk_i32 s4, 0x2100
s_lshl_b64 s[0:1], s[0:1], 1
v_add3_u32 v0, 0, s4, v0
s_add_nc_u64 s[0:1], s[6:7], s[0:1]
s_mov_b32 s30, 0xffffff
s_add_nc_u64 s[0:1], s[0:1], s[2:3]
s_delay_alu instid0(SALU_CYCLE_1)
s_or_b64 s[28:29], s[0:1], 0xfc00000000000000
ds_load_b128 v[74:77], v1 offset:384
ds_load_b128 v[78:81], v1 offset:416
ds_load_b128 v[82:85], v1 offset:448
ds_load_b128 v[86:89], v1 offset:480
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[10:17], v[2:9]
s_wait_dscnt 0xc
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[26:33], v[2:9]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[10:13], v1 offset:50800
ds_load_b128 v[14:17], v1 offset:50832
ds_load_b128 v[18:21], v1 offset:50864
ds_load_b128 v[22:25], v1 offset:50896
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v1 offset:50928
ds_load_b128 v[30:33], v1 offset:50960
ds_load_b128 v[34:37], v1 offset:50992
ds_load_b128 v[38:41], v1 offset:51024
ds_load_b128 v[90:93], v1 offset:51056
ds_load_b128 v[94:97], v1 offset:51088
ds_load_b128 v[98:101], v1 offset:51120
ds_load_b128 v[102:105], v1 offset:51152
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[42:49], v[2:9]
s_wait_dscnt 0x8
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[50:57], v[2:9]
s_wait_tensorcnt 0x8
s_wait_dscnt 0x0
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[10:13], v134
ds_load_b128 v[14:17], v134 offset:32
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v134 offset:64
ds_load_b128 v[22:25], v134 offset:96
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[58:65], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v134 offset:128
ds_load_b128 v[30:33], v134 offset:160
ds_load_b128 v[42:45], v134 offset:192
ds_load_b128 v[46:49], v134 offset:224
ds_load_b128 v[50:53], v134 offset:256
ds_load_b128 v[54:57], v134 offset:288
ds_load_b128 v[58:61], v134 offset:320
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[66:73], v[2:9]
ds_load_b128 v[62:65], v134 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[34:37], v134 offset:384
ds_load_b128 v[38:41], v134 offset:416
ds_load_b128 v[66:69], v134 offset:448
ds_load_b128 v[70:73], v134 offset:480
v_wmma_f32_16x16x32_bf16 v[2:9], v[90:97], v[74:81], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[98:105], v[82:89], v[2:9]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[74:77], v134 offset:50672
ds_load_b128 v[78:81], v134 offset:50704
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[82:85], v134 offset:50736
ds_load_b128 v[86:89], v134 offset:50768
ds_load_b128 v[90:93], v134 offset:50800
ds_load_b128 v[94:97], v134 offset:50832
ds_load_b128 v[98:101], v134 offset:50864
ds_load_b128 v[102:105], v134 offset:50896
ds_load_b128 v[106:109], v134 offset:50928
ds_load_b128 v[110:113], v134 offset:50960
ds_load_b128 v[114:117], v134 offset:50992
ds_load_b128 v[118:121], v134 offset:51024
ds_load_b128 v[122:125], v134 offset:51056
ds_load_b128 v[126:129], v134 offset:51088
ds_load_b128 v[130:133], v134 offset:51120
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[134:137], v134 offset:51152
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[74:81], v[10:17], v[2:9]
s_wait_dscnt 0xc
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[82:89], v[18:25], v[2:9]
s_wait_tensorcnt 0x6
s_wait_dscnt 0x0
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[10:13], v139
ds_load_b128 v[14:17], v139 offset:32
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v139 offset:64
ds_load_b128 v[22:25], v139 offset:96
v_wmma_f32_16x16x32_bf16 v[2:9], v[90:97], v[26:33], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v139 offset:128
ds_load_b128 v[30:33], v139 offset:160
ds_load_b128 v[74:77], v139 offset:192
ds_load_b128 v[78:81], v139 offset:224
ds_load_b128 v[82:85], v139 offset:256
ds_load_b128 v[86:89], v139 offset:288
ds_load_b128 v[90:93], v139 offset:320
v_wmma_f32_16x16x32_bf16 v[2:9], v[98:105], v[42:49], v[2:9]
ds_load_b128 v[94:97], v139 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[42:45], v139 offset:384
ds_load_b128 v[46:49], v139 offset:416
ds_load_b128 v[98:101], v139 offset:448
ds_load_b128 v[102:105], v139 offset:480
v_wmma_f32_16x16x32_bf16 v[2:9], v[106:113], v[50:57], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[114:121], v[58:65], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[122:129], v[34:41], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[66:73], v[2:9]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[34:37], v139 offset:50672
ds_load_b128 v[38:41], v139 offset:50704
ds_load_b128 v[50:53], v139 offset:50736
ds_load_b128 v[54:57], v139 offset:50768
ds_load_b128 v[58:61], v139 offset:50800
ds_load_b128 v[62:65], v139 offset:50832
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[66:69], v139 offset:50864
ds_load_b128 v[70:73], v139 offset:50896
ds_load_b128 v[106:109], v139 offset:50928
ds_load_b128 v[110:113], v139 offset:50960
ds_load_b128 v[114:117], v139 offset:50992
ds_load_b128 v[118:121], v139 offset:51024
ds_load_b128 v[122:125], v139 offset:51056
ds_load_b128 v[126:129], v139 offset:51088
ds_load_b128 v[130:133], v139 offset:51120
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[134:137], v139 offset:51152
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[10:17], v[2:9]
s_wait_dscnt 0xc
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[50:57], v[18:25], v[2:9]
s_wait_tensorcnt 0x4
s_wait_dscnt 0x0
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[10:13], v140
ds_load_b128 v[14:17], v140 offset:32
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v140 offset:64
ds_load_b128 v[22:25], v140 offset:96
v_wmma_f32_16x16x32_bf16 v[2:9], v[58:65], v[26:33], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v140 offset:128
ds_load_b128 v[30:33], v140 offset:160
ds_load_b128 v[34:37], v140 offset:192
ds_load_b128 v[38:41], v140 offset:224
ds_load_b128 v[50:53], v140 offset:256
ds_load_b128 v[54:57], v140 offset:288
ds_load_b128 v[58:61], v140 offset:320
v_wmma_f32_16x16x32_bf16 v[2:9], v[66:73], v[74:81], v[2:9]
ds_load_b128 v[62:65], v140 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[66:69], v140 offset:384
ds_load_b128 v[70:73], v140 offset:416
ds_load_b128 v[74:77], v140 offset:448
ds_load_b128 v[78:81], v140 offset:480
v_wmma_f32_16x16x32_bf16 v[2:9], v[106:113], v[82:89], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[114:121], v[90:97], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[122:129], v[42:49], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[98:105], v[2:9]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[42:45], v140 offset:50672
ds_load_b128 v[46:49], v140 offset:50704
ds_load_b128 v[82:85], v140 offset:50736
ds_load_b128 v[86:89], v140 offset:50768
ds_load_b128 v[90:93], v140 offset:50800
ds_load_b128 v[94:97], v140 offset:50832
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[98:101], v140 offset:50864
ds_load_b128 v[102:105], v140 offset:50896
ds_load_b128 v[106:109], v140 offset:50928
ds_load_b128 v[110:113], v140 offset:50960
ds_load_b128 v[114:117], v140 offset:50992
ds_load_b128 v[118:121], v140 offset:51024
ds_load_b128 v[122:125], v140 offset:51056
ds_load_b128 v[126:129], v140 offset:51088
ds_load_b128 v[130:133], v140 offset:51120
ds_load_b128 v[134:137], v140 offset:51152
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[42:49], v[10:17], v[2:9]
s_wait_dscnt 0xc
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[82:89], v[18:25], v[2:9]
s_wait_tensorcnt 0x2
s_wait_dscnt 0x0
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[10:13], v141
ds_load_b128 v[14:17], v141 offset:32
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v141 offset:64
ds_load_b128 v[22:25], v141 offset:96
v_wmma_f32_16x16x32_bf16 v[2:9], v[90:97], v[26:33], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v141 offset:128
ds_load_b128 v[30:33], v141 offset:160
ds_load_b128 v[42:45], v141 offset:192
ds_load_b128 v[46:49], v141 offset:224
ds_load_b128 v[82:85], v141 offset:256
ds_load_b128 v[86:89], v141 offset:288
ds_load_b128 v[90:93], v141 offset:320
v_wmma_f32_16x16x32_bf16 v[2:9], v[98:105], v[34:41], v[2:9]
ds_load_b128 v[94:97], v141 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[34:37], v141 offset:384
ds_load_b128 v[38:41], v141 offset:416
ds_load_b128 v[98:101], v141 offset:448
ds_load_b128 v[102:105], v141 offset:480
v_wmma_f32_16x16x32_bf16 v[2:9], v[106:113], v[50:57], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[114:121], v[58:65], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[122:129], v[66:73], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[74:81], v[2:9]
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[50:53], v141 offset:50672
ds_load_b128 v[54:57], v141 offset:50704
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[58:61], v141 offset:50736
ds_load_b128 v[62:65], v141 offset:50768
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[66:69], v141 offset:50800
ds_load_b128 v[70:73], v141 offset:50832
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[74:77], v141 offset:50864
ds_load_b128 v[78:81], v141 offset:50896
ds_load_b128 v[106:109], v141 offset:50928
ds_load_b128 v[110:113], v141 offset:50960
ds_load_b128 v[114:117], v141 offset:50992
ds_load_b128 v[118:121], v141 offset:51024
ds_load_b128 v[122:125], v141 offset:51056
ds_load_b128 v[126:129], v141 offset:51088
ds_load_b128 v[130:133], v141 offset:51120
ds_load_b128 v[134:137], v141 offset:51152
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[50:57], v[10:17], v[2:9]
s_wait_dscnt 0xc
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[58:65], v[18:25], v[2:9]
s_wait_tensorcnt 0x0
s_wait_dscnt 0x0
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[10:13], v0
ds_load_b128 v[14:17], v0 offset:32
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v0 offset:64
ds_load_b128 v[22:25], v0 offset:96
v_wmma_f32_16x16x32_bf16 v[2:9], v[66:73], v[26:33], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v0 offset:128
ds_load_b128 v[30:33], v0 offset:160
ds_load_b128 v[50:53], v0 offset:192
ds_load_b128 v[54:57], v0 offset:224
ds_load_b128 v[58:61], v0 offset:256
ds_load_b128 v[62:65], v0 offset:288
ds_load_b128 v[66:69], v0 offset:320
v_wmma_f32_16x16x32_bf16 v[2:9], v[74:81], v[42:49], v[2:9]
ds_load_b128 v[70:73], v0 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[42:45], v0 offset:384
ds_load_b128 v[46:49], v0 offset:416
ds_load_b128 v[74:77], v0 offset:448
ds_load_b128 v[78:81], v0 offset:480
v_wmma_f32_16x16x32_bf16 v[2:9], v[106:113], v[82:89], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[114:121], v[90:97], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[122:129], v[34:41], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[98:105], v[2:9]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[34:37], v0 offset:50672
ds_load_b128 v[38:41], v0 offset:50704
ds_load_b128 v[82:85], v0 offset:50736
ds_load_b128 v[86:89], v0 offset:50768
ds_load_b128 v[90:93], v0 offset:50800
ds_load_b128 v[94:97], v0 offset:50832
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[98:101], v0 offset:50864
ds_load_b128 v[102:105], v0 offset:50896
ds_load_b128 v[106:109], v0 offset:50928
ds_load_b128 v[110:113], v0 offset:50960
ds_load_b128 v[114:117], v0 offset:50992
ds_load_b128 v[118:121], v0 offset:51024
ds_load_b128 v[122:125], v0 offset:51056
ds_load_b128 v[126:129], v0 offset:51088
ds_load_b128 v[130:133], v0 offset:51120
ds_load_b128 v[134:137], v0 offset:51152
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[10:17], v[2:9]
s_wait_dscnt 0xc
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[82:89], v[18:25], v[2:9]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[2:9], v[90:97], v[26:33], v[2:9]
s_wait_dscnt 0x8
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[98:105], v[50:57], v[2:9]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[2:9], v[106:113], v[58:65], v[2:9]
s_wait_dscnt 0x4
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[114:121], v[66:73], v[2:9]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[2:9], v[122:129], v[42:49], v[2:9]
s_wait_dscnt 0x0
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[74:81], v[2:9]
s_wait_alu depctr_vm_vsrc(0)
v_nop
v_nop
v_nop
v_nop
s_delay_alu instid0(TRANS32_DEP_1) | instskip(NEXT) | instid1(TRANS32_DEP_1)
v_cvt_pk_bf16_f32 v0, v2, v3
v_cvt_pk_bf16_f32 v1, v4, v5
v_cvt_pk_bf16_f32 v2, v6, v7
v_cvt_pk_bf16_f32 v3, v8, v9
s_wait_alu depctr_va_vdst(0)
buffer_store_b128 v[0:3], v138, s[28:31], null offen
s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
s_endpgm
"""
