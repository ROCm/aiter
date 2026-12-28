# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Complete frozen main assembler, independently compiled by FlyDSL."""

NATIVE_BODY = r"""
s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 25, 1), 1
s_mov_b64 s[64:65], 0
v_nop
global_prefetch_b8 v0, s[64:65] scope:SCOPE_SE
s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2
s_mov_b32 s17, s11
s_mov_b32 s34, s13
s_mov_b32 s25, s12
s_add_co_i32 s0, s8, 15
s_bfe_u32 s33, ttmp8, 0x50019
s_ashr_i32 s1, s0, 31
s_abs_i32 s11, ttmp9
s_lshr_b32 s1, s1, 28
s_mov_b32 s19, 0
s_add_co_i32 s1, s0, s1
s_mov_b32 s0, 1
s_ashr_i32 s1, s1, 4
s_mov_b32 s16, 8
s_abs_i32 s13, s1
s_mov_b32 s12, 0x7d10000
s_cvt_f32_u32 s14, s13
s_xor_b32 s15, ttmp9, s1
s_sub_co_i32 s18, 0, s13
s_ashr_i32 s15, s15, 31
v_s_rcp_f32 s14, s14
v_and_b32_e32 v1, 16, v0
s_mul_f32 s20, s14, 0x4f7ffffe
s_mov_b32 s14, s17
s_mov_b32 s49, s19
s_mov_b32 s24, 16
s_cvt_u32_f32 s21, s20
s_mov_b32 s56, 3
s_mov_b32 s22, s25
s_mov_b32 s31, s19
s_mul_i32 s18, s18, s21
s_mov_b32 s20, s12
s_mul_hi_u32 s18, s21, s18
s_mov_b32 s27, s19
s_add_co_i32 s21, s21, s18
s_mov_b32 s40, s0
s_mul_hi_u32 s18, s11, s21
s_mov_b32 s36, s0
s_mul_i32 s21, s18, s13
s_add_co_i32 s23, s18, 1
s_sub_co_i32 s11, s11, s21
s_mov_b32 s28, s0
s_sub_co_i32 s21, s11, s13
s_cmp_ge_u32 s11, s13
s_cselect_b32 s18, s23, s18
s_cselect_b32 s11, s21, s11
s_add_co_i32 s21, s18, 1
s_cmp_ge_u32 s11, s13
s_cselect_b32 s11, s21, s18
s_ashr_i32 s13, s17, 31
s_max_i32 s50, s10, 0
s_and_b32 s21, s33, 1
s_xor_b32 s11, s11, s15
s_and_b32 s18, s13, 0xffff
s_sub_co_i32 s11, s11, s15
s_mov_b32 s15, s18
s_mul_i32 s1, s11, s1
s_lshl_b32 s35, s21, 3
s_sub_co_i32 s1, ttmp9, s1
s_mul_i32 s45, s21, 0x1040
s_lshl_b32 s44, s1, 4
s_lshl1_add_u32 s29, s45, 0
s_mul_i32 s38, s44, s17
s_sub_co_i32 s1, s8, s44
s_ashr_i32 s39, s38, 31
s_max_i32 s51, s1, 0
s_lshl_b64 s[38:39], s[38:39], 1
s_lshr_b64 s[42:43], s[50:51], 16
s_add_nc_u64 s[38:39], s[2:3], s[38:39]
s_and_b32 s23, s42, 0x7fff
s_bitset1_b32 s39, 31
s_lshr_b32 s2, s42, 16
s_and_b32 s47, s51, 0x7fff0000
s_add_co_i32 s1, s29, 0x207f0
s_or_b32 s2, s2, s47
s_lshl_b32 s48, s21, 4
s_sub_co_i32 s2, s2, s35
s_mul_u64 s[52:53], s[14:15], s[48:49]
s_max_i32 s14, s2, 0
s_add_nc_u64 s[2:3], s[38:39], s[52:53]
s_lshl_b32 s13, s50, 16
s_lshl_b32 s15, s14, 16
s_lshr_b32 s26, s14, 16
s_or_b32 s14, s15, s23
s_or_b32 s15, s26, 0x2000000
s_ashr_i32 s23, s25, 31
tensor_load_to_lds s[0:3], s[12:19]
s_lshl_b32 s46, s11, 5
s_and_b32 s26, s23, 0xffff
s_mul_i32 s2, s46, s25
s_sub_co_i32 s11, s9, s46
s_ashr_i32 s3, s2, 31
s_mov_b32 s23, s26
s_lshl_b64 s[2:3], s[2:3], 1
s_max_i32 s43, s11, 0
s_add_nc_u64 s[54:55], s[4:5], s[2:3]
s_mov_b32 s42, s50
s_bitset1_b32 s55, 31
s_lshr_b64 s[2:3], s[42:43], 16
s_and_b32 s1, s43, 0x7fff0000
s_and_b32 s37, s2, 0x7fff
s_lshr_b32 s2, s2, 16
s_mul_i32 s49, s21, 0x2080
s_or_b32 s2, s2, s1
s_lshl1_add_u32 s1, s49, 0
s_sub_co_i32 s2, s2, s48
s_lshl_b32 s30, s21, 5
s_max_i32 s21, s2, 0
s_mul_u64 s[4:5], s[22:23], s[30:31]
s_lshl_b32 s22, s21, 16
s_add_nc_u64 s[2:3], s[54:55], s[4:5]
s_or_b32 s22, s22, s37
s_lshr_b32 s23, s21, 16
s_mov_b32 s21, s13
s_bitset1_b32 s23, 25
s_add_co_i32 s50, s10, 0x1ff
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[20:27]
s_add_nc_u64 s[2:3], s[38:39], 0x400
s_add_co_i32 s41, s29, 0x248f0
s_add_nc_u64 s[42:43], s[2:3], s[52:53]
s_ashr_i32 s30, s50, 31
s_wait_tensorcnt 0xa
tensor_load_to_lds s[40:43], s[12:19]
s_add_nc_u64 s[40:41], s[54:55], 0x400
s_add_co_i32 s37, s1, 0x8200
s_add_nc_u64 s[38:39], s[40:41], s[4:5]
s_lshr_b32 s30, s30, 23
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[20:27]
s_add_co_i32 s29, s29, 0x289f0
s_add_nc_u64 s[38:39], s[2:3], 0x400
s_add_co_i32 s36, s50, s30
s_add_nc_u64 s[30:31], s[38:39], s[52:53]
s_add_nc_u64 s[40:41], s[40:41], 0x400
s_wait_tensorcnt 0xa
tensor_load_to_lds s[28:31], s[12:19]
s_add_co_i32 s1, s1, 0x10400
s_add_nc_u64 s[2:3], s[40:41], s[4:5]
s_add_nc_u64 s[28:29], s[40:41], 0x400
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[20:27]
s_add_nc_u64 s[30:31], s[38:39], 0x400
s_cmp_gt_i32 s50, 0x9ff
s_cbranch_scc1 .Lp0103_gluon_band_bb0_2
s_lshl_b32 s0, s33, 14
v_and_b32_e32 v11, 16, v0
s_and_b32 s1, s0, 0x4000
s_mov_b32 s0, 0
v_mov_b32_e32 v10, s1
s_branch .Lp0103_gluon_band_bb0_3
.Lp0103_gluon_band_bb0_2:
s_mov_b32 s0, -1
.Lp0103_gluon_band_bb0_3:
s_and_b32 s37, s11, 0xffff0000
s_ashr_i32 s38, s36, 9
s_and_b32 s0, s0, exec_lo
s_cselect_b32 s0, 1, 0
v_mov_b32_e32 v9, 0
s_cmp_lg_u32 s0, 1
s_cbranch_scc1 .Lp0103_gluon_band_bb0_7
s_lshr_b64 s[2:3], s[10:11], 16
s_mov_b32 s27, 0
s_lshl_b32 s21, s10, 16
s_mov_b32 s20, 0x7d10000
s_lshl_b32 s1, s33, 14
s_max_i32 s3, s38, 5
s_mov_b32 s0, 1
s_lshr_b32 s22, s2, 16
s_lshl_b32 s2, s2, 16
s_and_b32 s39, s1, 0x4000
s_add_co_i32 s36, s3, -4
v_lshlrev_b32_e32 v3, 10, v0
s_mov_b32 s40, s27
s_or_b32 s22, s22, s37
v_mov_b32_e32 v2, 0
s_max_i32 s3, s22, 0
v_and_b32_e32 v11, 0x3c00, v3
s_lshr_b64 s[22:23], s[2:3], 16
s_and_b32 s1, s3, 0x7fff0000
s_and_b32 s2, s22, 0x7fff
s_lshr_b32 s3, s22, 16
v_mov_b32_e32 v3, v2
s_or_b32 s3, s3, s1
v_mov_b32_e32 v4, v2
s_sub_co_i32 s1, s3, s48
v_mov_b32_e32 v5, v2
s_max_i32 s1, s1, 0
v_dual_mov_b32 v6, v2 :: v_dual_mov_b32 v7, v2
v_dual_mov_b32 v8, v2 :: v_dual_mov_b32 v9, v2
v_or_b32_e32 v10, v11, v1
s_lshl_b32 s3, s1, 16
v_lshrrev_b32_e32 v11, 6, v11
s_lshr_b32 s1, s1, 16
s_or_b32 s22, s3, s2
v_or_b32_e32 v12, s39, v10
v_lshrrev_b32_e32 v13, 6, v12
s_or_b32 s23, s1, 0x2000000
.Lp0103_gluon_band_bb0_5:
s_barrier_signal -1
s_add_nc_u64 s[2:3], s[30:31], s[52:53]
s_add_co_i32 s1, s40, -1
s_and_b32 s41, s40, 3
s_and_b32 s1, s1, 3
s_lshl_b32 s42, s41, 14
s_lshl_b32 s43, s1, 14
s_lshl_b32 s50, s1, 8
s_add_co_i32 s43, s43, 0x207f0
s_lshl_b32 s54, s1, 15
s_add_co_i32 s43, s43, s50
s_lshl_b32 s50, s1, 9
s_lshl1_add_u32 s1, s45, s43
s_add_co_i32 s54, s54, s50
s_add_co_i32 s42, s42, 0x207f0
s_lshl_b32 s43, s41, 8
s_lshl_b32 s50, s41, 15
s_add_co_i32 s42, s42, s43
s_lshl_b32 s41, s41, 9
s_add_nc_u64 s[30:31], s[30:31], 0x400
s_wait_alu depctr_vm_vsrc(6)
v_nop
v_nop
v_nop
v_nop
v_add3_u32 v130, s42, v10, v11
s_add_co_i32 s50, s50, s41
s_add_co_i32 s40, s40, 1
s_wait_alu depctr_vm_vsrc(0)
v_add3_u32 v182, s50, v12, v13
s_barrier_wait -1
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[12:19]
s_add_nc_u64 s[2:3], s[28:29], s[4:5]
s_lshl1_add_u32 s1, s49, s54
s_add_nc_u64 s[28:29], s[28:29], 0x400
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[20:27]
s_wait_tensorcnt 0x6
s_barrier_signal -1
s_cmp_lg_u32 s36, s40
s_barrier_wait -1
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[14:17], v130
ds_load_b128 v[18:21], v130 offset:32
ds_load_b128 v[22:25], v182
ds_load_b128 v[26:29], v182 offset:32
ds_load_b128 v[30:33], v130 offset:64
ds_load_b128 v[34:37], v130 offset:96
ds_load_b128 v[38:41], v182 offset:64
ds_load_b128 v[42:45], v182 offset:96
ds_load_b128 v[46:49], v130 offset:128
ds_load_b128 v[50:53], v130 offset:160
ds_load_b128 v[54:57], v130 offset:192
ds_load_b128 v[58:61], v130 offset:224
ds_load_b128 v[62:65], v130 offset:256
ds_load_b128 v[66:69], v130 offset:288
ds_load_b128 v[70:73], v130 offset:320
ds_load_b128 v[74:77], v130 offset:352
ds_load_b128 v[78:81], v130 offset:384
ds_load_b128 v[82:85], v130 offset:416
ds_load_b128 v[86:89], v130 offset:448
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[22:29], v[14:21], v[2:9]
s_wait_dscnt 0xb
v_wmma_f32_16x16x32_bf16 v[2:9], v[38:45], v[30:37], v[2:9]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[14:17], v182 offset:128
ds_load_b128 v[18:21], v182 offset:160
ds_load_b128 v[22:25], v182 offset:192
ds_load_b128 v[26:29], v182 offset:224
ds_load_b128 v[90:93], v130 offset:480
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[30:33], v130 offset:512
ds_load_b128 v[34:37], v130 offset:544
ds_load_b128 v[38:41], v130 offset:576
ds_load_b128 v[42:45], v130 offset:608
ds_load_b128 v[94:97], v130 offset:640
ds_load_b128 v[98:101], v130 offset:672
ds_load_b128 v[102:105], v130 offset:704
ds_load_b128 v[106:109], v130 offset:736
ds_load_b128 v[110:113], v130 offset:768
ds_load_b128 v[114:117], v130 offset:800
ds_load_b128 v[118:121], v130 offset:832
ds_load_b128 v[122:125], v130 offset:864
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[14:21], v[46:53], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[14:17], v182 offset:256
ds_load_b128 v[18:21], v182 offset:288
ds_load_b128 v[46:49], v130 offset:896
ds_load_b128 v[50:53], v130 offset:928
ds_load_b128 v[126:129], v130 offset:960
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[130:133], v130 offset:992
ds_load_b128 v[134:137], v182 offset:320
s_wait_dscnt 0x14
v_wmma_f32_16x16x32_bf16 v[2:9], v[22:29], v[54:61], v[2:9]
ds_load_b128 v[138:141], v182 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[22:25], v182 offset:384
ds_load_b128 v[26:29], v182 offset:416
ds_load_b128 v[54:57], v182 offset:448
ds_load_b128 v[58:61], v182 offset:480
ds_load_b128 v[142:145], v182 offset:512
ds_load_b128 v[146:149], v182 offset:544
ds_load_b128 v[150:153], v182 offset:576
ds_load_b128 v[154:157], v182 offset:608
ds_load_b128 v[158:161], v182 offset:640
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[14:21], v[62:69], v[2:9]
ds_load_b128 v[162:165], v182 offset:672
ds_load_b128 v[166:169], v182 offset:704
ds_load_b128 v[170:173], v182 offset:736
ds_load_b128 v[174:177], v182 offset:768
ds_load_b128 v[178:181], v182 offset:800
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[14:17], v182 offset:832
ds_load_b128 v[18:21], v182 offset:864
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[134:141], v[70:77], v[2:9]
ds_load_b128 v[62:65], v182 offset:896
ds_load_b128 v[66:69], v182 offset:928
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[70:73], v182 offset:960
ds_load_b128 v[74:77], v182 offset:992
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[22:29], v[78:85], v[2:9]
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[54:61], v[86:93], v[2:9]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[142:149], v[30:37], v[2:9]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[2:9], v[150:157], v[38:45], v[2:9]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[2:9], v[158:165], v[94:101], v[2:9]
s_wait_dscnt 0x8
v_wmma_f32_16x16x32_bf16 v[2:9], v[166:173], v[102:109], v[2:9]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[2:9], v[174:181], v[110:117], v[2:9]
s_wait_dscnt 0x4
v_wmma_f32_16x16x32_bf16 v[2:9], v[14:21], v[118:125], v[2:9]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[2:9], v[62:69], v[46:53], v[2:9]
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[2:9], v[70:77], v[126:133], v[2:9]
s_cbranch_scc1 .Lp0103_gluon_band_bb0_5
s_add_co_i32 s0, s40, -1
v_mov_b32_e32 v10, s39
s_and_b32 s56, s0, 3
s_branch .Lp0103_gluon_band_bb0_8
.Lp0103_gluon_band_bb0_7:
v_dual_mov_b32 v8, v9 :: v_dual_mov_b32 v7, v9
v_dual_mov_b32 v6, v9 :: v_dual_mov_b32 v5, v9
v_dual_mov_b32 v4, v9 :: v_dual_mov_b32 v3, v9
v_dual_mov_b32 v2, v9 :: v_dual_mov_b32 v1, v11
s_mov_b32 s36, s19
.Lp0103_gluon_band_bb0_8:
s_barrier_signal -1
s_lshl_b32 s1, s38, 9
s_lshl_b32 s13, s56, 14
s_mov_b32 s19, 0
s_mov_b32 s16, 8
s_lshl_b32 s14, s56, 8
s_add_nc_u64 s[2:3], s[30:31], s[52:53]
s_mov_b32 s0, 1
s_mov_b32 s12, 0x7d10000
s_sub_co_i32 s1, s10, s1
s_add_co_i32 s13, s13, 0x207f0
s_add_co_i32 s10, s1, 0x200
s_add_co_i32 s13, s13, s14
s_max_i32 s50, s10, 0
s_lshl1_add_u32 s1, s45, s13
s_lshr_b64 s[14:15], s[50:51], 16
s_lshl_b32 s13, s50, 16
s_and_b32 s15, s14, 0x7fff
s_lshr_b32 s14, s14, 16
s_mov_b32 s22, 16
s_or_b32 s14, s14, s47
s_lshl_b32 s23, s56, 15
s_sub_co_i32 s14, s14, s35
s_lshl_b32 s24, s56, 9
s_max_i32 s14, s14, 0
s_and_b32 s27, s36, 3
s_lshl_b32 s20, s14, 16
s_lshr_b32 s21, s14, 16
s_or_b32 s14, s20, s15
s_or_b32 s15, s21, 0x2000000
s_lshr_b64 s[20:21], s[10:11], 16
s_add_co_i32 s23, s23, s24
s_lshr_b32 s11, s20, 16
s_and_b32 s10, s10, 0xffff
s_or_b32 s11, s11, s37
s_barrier_wait -1
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[12:19]
v_and_b32_e32 v0, 15, v0
v_mul_lo_u32 v11, s34, v0
v_lshl_or_b32 v12, v0, 10, v1
v_or_b32_e32 v13, s44, v0
v_lshl_add_u32 v0, v0, 4, v12
v_or_b32_e32 v10, v12, v10
v_cmp_gt_i32_e32 vcc_lo, s8, v13
v_lshrrev_b32_e32 v12, 6, v10
v_add_nc_u32_e32 v106, v12, v10
s_lshl_b32 s8, s33, 5
s_max_i32 s11, s11, 0
s_lshl_b32 s1, s20, 16
s_and_b32 s14, s11, 0x7fff0000
s_or_b32 s2, s1, s10
s_lshl1_add_u32 s1, s49, s23
s_max_i32 s10, s2, 0
s_add_nc_u64 s[2:3], s[28:29], s[4:5]
s_lshr_b64 s[4:5], s[10:11], 16
s_lshl_b32 s13, s10, 16
s_and_b32 s5, s4, 0x7fff
s_lshr_b32 s4, s4, 16
s_mov_b32 s16, s22
s_or_b32 s4, s4, s14
s_mov_b32 s17, s25
s_sub_co_i32 s4, s4, s48
s_mov_b32 s18, s26
s_max_i32 s4, s4, 0
s_lshl_b32 s10, s27, 14
s_lshl_b32 s11, s4, 16
s_lshr_b32 s4, s4, 16
s_or_b32 s14, s11, s5
s_or_b32 s15, s4, 0x2000000
s_add_co_i32 s4, s10, 0x207f0
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[12:19]
v_and_or_b32 v1, s8, 32, v1
v_lshrrev_b32_e32 v1, 1, v1
s_lshl_b32 s0, s27, 8
s_wait_tensorcnt 0x6
s_barrier_signal -1
s_lshl_b32 s1, s27, 15
s_lshl_b32 s2, s27, 9
s_add_co_i32 s3, s36, 1
s_add_co_i32 s5, s36, -1
s_ashr_i32 s45, s44, 31
s_ashr_i32 s35, s34, 31
s_ashr_i32 s47, s46, 31
s_and_b32 s3, s3, 3
s_xor_b32 s8, s27, 2
s_and_b32 s5, s5, 3
v_add3_u32 v126, s4, s0, v0
v_add3_u32 v166, s1, s2, v106
v_or_b32_e32 v10, s46, v1
v_add_lshl_u32 v1, v11, v1, 1
v_cmp_gt_i32_e64 s0, s9, v10
s_barrier_wait -1
s_and_b32 vcc_lo, vcc_lo, s0
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v126
ds_load_b128 v[14:17], v126 offset:32
ds_load_b128 v[18:21], v166
ds_load_b128 v[22:25], v166 offset:32
ds_load_b128 v[26:29], v126 offset:64
ds_load_b128 v[30:33], v126 offset:96
ds_load_b128 v[34:37], v166 offset:64
ds_load_b128 v[38:41], v166 offset:96
ds_load_b128 v[42:45], v126 offset:128
ds_load_b128 v[46:49], v126 offset:160
ds_load_b128 v[50:53], v126 offset:192
ds_load_b128 v[54:57], v126 offset:224
ds_load_b128 v[58:61], v126 offset:256
ds_load_b128 v[62:65], v126 offset:288
ds_load_b128 v[66:69], v126 offset:320
ds_load_b128 v[70:73], v126 offset:352
v_cndmask_b32_e32 v170, 0x80000000, v1, vcc_lo
s_lshl_b32 s0, s3, 14
s_lshl_b32 s1, s3, 8
s_add_co_i32 s0, s0, 0x207f0
s_lshl_b32 s2, s8, 14
v_add3_u32 v1, s0, s1, v0
s_lshl_b32 s0, s3, 15
s_lshl_b32 s1, s3, 9
s_add_co_i32 s2, s2, 0x207f0
v_add3_u32 v171, s0, s1, v106
s_lshl_b32 s0, s8, 8
s_lshl_b32 s1, s5, 14
v_add3_u32 v172, s2, s0, v0
ds_load_b128 v[74:77], v126 offset:384
s_lshl_b32 s0, s8, 15
s_lshl_b32 s2, s8, 9
s_wait_dscnt 0xd
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[10:17], v[2:9]
s_add_co_i32 s4, s1, 0x207f0
v_add3_u32 v173, s0, s2, v106
s_wait_dscnt 0x9
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[26:33], v[2:9]
s_lshl_b32 s8, s5, 8
s_mul_u64 s[0:1], s[44:45], s[34:35]
s_lshl_b64 s[2:3], s[46:47], 1
v_add3_u32 v0, s4, s8, v0
s_lshl_b32 s4, s5, 15
s_lshl_b32 s5, s5, 9
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[10:13], v166 offset:128
ds_load_b128 v[14:17], v166 offset:160
ds_load_b128 v[18:21], v166 offset:192
ds_load_b128 v[22:25], v166 offset:224
ds_load_b128 v[78:81], v126 offset:416
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[26:29], v126 offset:448
ds_load_b128 v[30:33], v126 offset:480
ds_load_b128 v[34:37], v126 offset:512
ds_load_b128 v[38:41], v126 offset:544
ds_load_b128 v[82:85], v126 offset:576
ds_load_b128 v[86:89], v126 offset:608
ds_load_b128 v[90:93], v126 offset:640
ds_load_b128 v[94:97], v126 offset:672
ds_load_b128 v[98:101], v126 offset:704
ds_load_b128 v[102:105], v126 offset:736
v_add3_u32 v174, s4, s5, v106
s_lshl_b64 s[0:1], s[0:1], 1
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[106:109], v126 offset:768
s_add_nc_u64 s[0:1], s[6:7], s[0:1]
s_mov_b32 s18, 0xffffff
s_add_nc_u64 s[0:1], s[0:1], s[2:3]
s_or_b64 s[16:17], s[0:1], 0xfc00000000000000
ds_load_b128 v[110:113], v126 offset:800
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[42:49], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v166 offset:256
ds_load_b128 v[14:17], v166 offset:288
ds_load_b128 v[42:45], v126 offset:832
ds_load_b128 v[46:49], v126 offset:864
ds_load_b128 v[114:117], v126 offset:896
ds_load_b128 v[118:121], v126 offset:928
ds_load_b128 v[122:125], v126 offset:960
s_wait_dscnt 0x14
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[50:57], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v166 offset:320
ds_load_b128 v[22:25], v166 offset:352
s_wait_alu depctr_vm_vsrc(2)
ds_load_b128 v[126:129], v126 offset:992
ds_load_b128 v[50:53], v166 offset:384
ds_load_b128 v[54:57], v166 offset:416
ds_load_b128 v[130:133], v166 offset:448
ds_load_b128 v[134:137], v166 offset:480
ds_load_b128 v[138:141], v166 offset:512
ds_load_b128 v[142:145], v166 offset:544
ds_load_b128 v[146:149], v166 offset:576
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[58:65], v[2:9]
ds_load_b128 v[150:153], v166 offset:608
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v166 offset:640
ds_load_b128 v[14:17], v166 offset:672
ds_load_b128 v[58:61], v166 offset:704
ds_load_b128 v[62:65], v166 offset:736
ds_load_b128 v[154:157], v166 offset:768
ds_load_b128 v[158:161], v166 offset:800
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[66:73], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v166 offset:832
ds_load_b128 v[22:25], v166 offset:864
ds_load_b128 v[66:69], v166 offset:896
ds_load_b128 v[70:73], v166 offset:928
ds_load_b128 v[162:165], v166 offset:960
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[166:169], v166 offset:992
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[50:57], v[74:81], v[2:9]
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[26:33], v[2:9]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[138:145], v[34:41], v[2:9]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[2:9], v[146:153], v[82:89], v[2:9]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[90:97], v[2:9]
s_wait_tensorcnt 0x4
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[2:9], v[58:65], v[98:105], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[154:161], v[106:113], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[42:49], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[66:73], v[114:121], v[2:9]
s_barrier_wait -1
v_wmma_f32_16x16x32_bf16 v[2:9], v[162:169], v[122:129], v[2:9]
s_wait_alu depctr_va_vdst(5)
ds_load_b128 v[10:13], v1
ds_load_b128 v[14:17], v1 offset:32
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[18:21], v171
ds_load_b128 v[22:25], v171 offset:32
ds_load_b128 v[26:29], v1 offset:64
ds_load_b128 v[30:33], v1 offset:96
ds_load_b128 v[34:37], v171 offset:64
ds_load_b128 v[38:41], v171 offset:96
ds_load_b128 v[42:45], v1 offset:128
ds_load_b128 v[46:49], v1 offset:160
ds_load_b128 v[50:53], v1 offset:192
ds_load_b128 v[54:57], v1 offset:224
ds_load_b128 v[58:61], v1 offset:256
ds_load_b128 v[62:65], v1 offset:288
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[66:69], v1 offset:320
ds_load_b128 v[70:73], v1 offset:352
ds_load_b128 v[74:77], v1 offset:384
ds_load_b128 v[78:81], v1 offset:416
ds_load_b128 v[82:85], v1 offset:448
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[10:17], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v171 offset:128
ds_load_b128 v[14:17], v171 offset:160
ds_load_b128 v[86:89], v1 offset:480
ds_load_b128 v[18:21], v1 offset:512
ds_load_b128 v[22:25], v1 offset:544
ds_load_b128 v[90:93], v1 offset:576
ds_load_b128 v[94:97], v1 offset:608
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[26:33], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v171 offset:192
ds_load_b128 v[30:33], v171 offset:224
ds_load_b128 v[34:37], v1 offset:640
ds_load_b128 v[38:41], v1 offset:672
ds_load_b128 v[98:101], v1 offset:704
ds_load_b128 v[102:105], v1 offset:736
ds_load_b128 v[106:109], v1 offset:768
ds_load_b128 v[110:113], v1 offset:800
ds_load_b128 v[114:117], v1 offset:832
ds_load_b128 v[118:121], v1 offset:864
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[42:49], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v171 offset:256
ds_load_b128 v[14:17], v171 offset:288
ds_load_b128 v[42:45], v1 offset:896
ds_load_b128 v[46:49], v1 offset:928
ds_load_b128 v[122:125], v1 offset:960
ds_load_b128 v[126:129], v1 offset:992
ds_load_b128 v[130:133], v171 offset:320
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[50:57], v[2:9]
ds_load_b128 v[134:137], v171 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v171 offset:384
ds_load_b128 v[30:33], v171 offset:416
ds_load_b128 v[50:53], v171 offset:448
ds_load_b128 v[54:57], v171 offset:480
ds_load_b128 v[138:141], v171 offset:512
ds_load_b128 v[142:145], v171 offset:544
ds_load_b128 v[146:149], v171 offset:576
ds_load_b128 v[150:153], v171 offset:608
ds_load_b128 v[154:157], v171 offset:640
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[58:65], v[2:9]
ds_load_b128 v[158:161], v171 offset:672
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v171 offset:704
ds_load_b128 v[14:17], v171 offset:736
ds_load_b128 v[58:61], v171 offset:768
ds_load_b128 v[62:65], v171 offset:800
ds_load_b128 v[162:165], v171 offset:832
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[166:169], v171 offset:864
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[66:73], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[66:69], v171 offset:896
ds_load_b128 v[70:73], v171 offset:928
ds_load_b128 v[130:133], v171 offset:960
ds_load_b128 v[134:137], v171 offset:992
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[74:81], v[2:9]
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[50:57], v[82:89], v[2:9]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[138:145], v[18:25], v[2:9]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[2:9], v[146:153], v[90:97], v[2:9]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[2:9], v[154:161], v[34:41], v[2:9]
s_wait_dscnt 0x8
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[98:105], v[2:9]
s_wait_tensorcnt 0x2
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[2:9], v[58:65], v[106:113], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[162:169], v[114:121], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[66:73], v[42:49], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[122:129], v[2:9]
s_barrier_wait -1
s_wait_alu depctr_va_vdst(4)
ds_load_b128 v[10:13], v172
ds_load_b128 v[14:17], v172 offset:32
ds_load_b128 v[18:21], v173
ds_load_b128 v[22:25], v173 offset:32
ds_load_b128 v[26:29], v172 offset:64
ds_load_b128 v[30:33], v172 offset:96
ds_load_b128 v[34:37], v173 offset:64
ds_load_b128 v[38:41], v173 offset:96
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[42:45], v172 offset:128
ds_load_b128 v[46:49], v172 offset:160
ds_load_b128 v[50:53], v172 offset:192
ds_load_b128 v[54:57], v172 offset:224
ds_load_b128 v[58:61], v172 offset:256
ds_load_b128 v[62:65], v172 offset:288
ds_load_b128 v[66:69], v172 offset:320
ds_load_b128 v[70:73], v172 offset:352
ds_load_b128 v[74:77], v172 offset:384
ds_load_b128 v[78:81], v172 offset:416
ds_load_b128 v[82:85], v172 offset:448
ds_load_b128 v[86:89], v172 offset:480
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[10:17], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v173 offset:128
ds_load_b128 v[14:17], v173 offset:160
ds_load_b128 v[18:21], v172 offset:512
ds_load_b128 v[22:25], v172 offset:544
ds_load_b128 v[90:93], v172 offset:576
ds_load_b128 v[94:97], v172 offset:608
ds_load_b128 v[98:101], v172 offset:640
s_wait_dscnt 0x13
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[26:33], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v173 offset:192
ds_load_b128 v[30:33], v173 offset:224
ds_load_b128 v[102:105], v172 offset:672
ds_load_b128 v[34:37], v172 offset:704
ds_load_b128 v[38:41], v172 offset:736
ds_load_b128 v[106:109], v172 offset:768
ds_load_b128 v[110:113], v172 offset:800
ds_load_b128 v[114:117], v172 offset:832
ds_load_b128 v[118:121], v172 offset:864
ds_load_b128 v[122:125], v172 offset:896
ds_load_b128 v[126:129], v172 offset:928
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[42:49], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v173 offset:256
ds_load_b128 v[14:17], v173 offset:288
ds_load_b128 v[42:45], v172 offset:960
ds_load_b128 v[46:49], v172 offset:992
ds_load_b128 v[130:133], v173 offset:320
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[50:57], v[2:9]
ds_load_b128 v[134:137], v173 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v173 offset:384
ds_load_b128 v[30:33], v173 offset:416
ds_load_b128 v[50:53], v173 offset:448
ds_load_b128 v[54:57], v173 offset:480
ds_load_b128 v[138:141], v173 offset:512
ds_load_b128 v[142:145], v173 offset:544
ds_load_b128 v[146:149], v173 offset:576
ds_load_b128 v[150:153], v173 offset:608
ds_load_b128 v[154:157], v173 offset:640
ds_load_b128 v[158:161], v173 offset:672
ds_load_b128 v[162:165], v173 offset:704
ds_load_b128 v[166:169], v173 offset:736
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[58:65], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v173 offset:768
ds_load_b128 v[14:17], v173 offset:800
ds_load_b128 v[58:61], v173 offset:832
ds_load_b128 v[62:65], v173 offset:864
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[66:73], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[66:69], v173 offset:896
ds_load_b128 v[70:73], v173 offset:928
ds_load_b128 v[130:133], v173 offset:960
ds_load_b128 v[134:137], v173 offset:992
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[74:81], v[2:9]
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[50:57], v[82:89], v[2:9]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[138:145], v[18:25], v[2:9]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[2:9], v[146:153], v[90:97], v[2:9]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[2:9], v[154:161], v[98:105], v[2:9]
s_wait_dscnt 0x8
v_wmma_f32_16x16x32_bf16 v[2:9], v[162:169], v[34:41], v[2:9]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[106:113], v[2:9]
s_wait_dscnt 0x4
v_wmma_f32_16x16x32_bf16 v[2:9], v[58:65], v[114:121], v[2:9]
s_wait_tensorcnt 0x0
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[2:9], v[66:73], v[122:129], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[42:49], v[2:9]
s_barrier_wait -1
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[10:13], v0
ds_load_b128 v[14:17], v0 offset:32
ds_load_b128 v[18:21], v174
ds_load_b128 v[22:25], v174 offset:32
ds_load_b128 v[26:29], v0 offset:64
ds_load_b128 v[30:33], v0 offset:96
ds_load_b128 v[34:37], v174 offset:64
ds_load_b128 v[38:41], v174 offset:96
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[42:45], v0 offset:128
ds_load_b128 v[46:49], v0 offset:160
ds_load_b128 v[50:53], v0 offset:192
ds_load_b128 v[54:57], v0 offset:224
ds_load_b128 v[58:61], v0 offset:256
ds_load_b128 v[62:65], v0 offset:288
ds_load_b128 v[66:69], v0 offset:320
ds_load_b128 v[70:73], v0 offset:352
ds_load_b128 v[74:77], v0 offset:384
ds_load_b128 v[78:81], v0 offset:416
ds_load_b128 v[82:85], v0 offset:448
ds_load_b128 v[86:89], v0 offset:480
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[10:17], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v174 offset:128
ds_load_b128 v[14:17], v174 offset:160
ds_load_b128 v[18:21], v0 offset:512
ds_load_b128 v[22:25], v0 offset:544
ds_load_b128 v[90:93], v0 offset:576
ds_load_b128 v[94:97], v0 offset:608
ds_load_b128 v[98:101], v0 offset:640
s_wait_dscnt 0x13
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[26:33], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v174 offset:192
ds_load_b128 v[30:33], v174 offset:224
ds_load_b128 v[102:105], v0 offset:672
ds_load_b128 v[34:37], v0 offset:704
ds_load_b128 v[38:41], v0 offset:736
ds_load_b128 v[106:109], v0 offset:768
ds_load_b128 v[110:113], v0 offset:800
ds_load_b128 v[114:117], v0 offset:832
ds_load_b128 v[118:121], v0 offset:864
ds_load_b128 v[122:125], v0 offset:896
ds_load_b128 v[126:129], v0 offset:928
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[42:49], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v174 offset:256
ds_load_b128 v[14:17], v174 offset:288
ds_load_b128 v[42:45], v0 offset:960
ds_load_b128 v[46:49], v0 offset:992
ds_load_b128 v[130:133], v174 offset:320
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[50:57], v[2:9]
ds_load_b128 v[134:137], v174 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v174 offset:384
ds_load_b128 v[30:33], v174 offset:416
ds_load_b128 v[50:53], v174 offset:448
ds_load_b128 v[54:57], v174 offset:480
ds_load_b128 v[138:141], v174 offset:512
ds_load_b128 v[142:145], v174 offset:544
ds_load_b128 v[146:149], v174 offset:576
ds_load_b128 v[150:153], v174 offset:608
ds_load_b128 v[154:157], v174 offset:640
ds_load_b128 v[158:161], v174 offset:672
ds_load_b128 v[162:165], v174 offset:704
ds_load_b128 v[166:169], v174 offset:736
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[58:65], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v174 offset:768
ds_load_b128 v[14:17], v174 offset:800
ds_load_b128 v[58:61], v174 offset:832
ds_load_b128 v[62:65], v174 offset:864
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[66:73], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[66:69], v174 offset:896
ds_load_b128 v[70:73], v174 offset:928
ds_load_b128 v[130:133], v174 offset:960
ds_load_b128 v[134:137], v174 offset:992
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[74:81], v[2:9]
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[50:57], v[82:89], v[2:9]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[138:145], v[18:25], v[2:9]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[2:9], v[146:153], v[90:97], v[2:9]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[2:9], v[154:161], v[98:105], v[2:9]
s_wait_dscnt 0x8
v_wmma_f32_16x16x32_bf16 v[2:9], v[162:169], v[34:41], v[2:9]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[106:113], v[2:9]
s_wait_dscnt 0x4
v_wmma_f32_16x16x32_bf16 v[2:9], v[58:65], v[114:121], v[2:9]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[2:9], v[66:73], v[122:129], v[2:9]
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[42:49], v[2:9]
s_wait_alu depctr_vm_vsrc(6)
v_nop
v_nop
v_nop
v_nop
v_cvt_pk_bf16_f32 v0, v2, v3
v_cvt_pk_bf16_f32 v1, v4, v5
v_cvt_pk_bf16_f32 v2, v6, v7
v_cvt_pk_bf16_f32 v3, v8, v9
s_wait_alu depctr_va_vdst(0)
buffer_store_b128 v[0:3], v170, s[16:19], null offen
s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
s_endpgm
"""
