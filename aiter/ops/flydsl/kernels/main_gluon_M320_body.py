# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Complete frozen main assembler, independently compiled by FlyDSL."""

NATIVE_BODY = r"""
s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 25, 1), 1
s_mov_b64 s[64:65], 0
v_nop
global_prefetch_b8 v0, s[64:65] scope:SCOPE_SE
s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2
s_mov_b32 s21, s11
s_mov_b32 s34, s13
s_mov_b32 s29, s12
s_add_co_i32 s0, s8, 63
s_bfe_u32 s35, ttmp8, 0x50019
s_ashr_i32 s1, s0, 31
s_abs_i32 s11, ttmp9
s_lshr_b32 s1, s1, 26
s_mov_b32 s23, 0
s_add_co_i32 s1, s0, s1
s_mov_b32 s0, 1
s_ashr_i32 s1, s1, 6
s_mov_b32 s20, 16
s_abs_i32 s13, s1
s_mov_b32 s16, 0x7510000
s_cvt_f32_u32 s12, s13
s_mov_b32 s18, s21
s_mov_b32 s15, s23
s_xor_b32 s14, ttmp9, s1
v_s_rcp_f32 s12, s12
v_and_b32_e32 v1, 16, v0
s_ashr_i32 s14, s14, 31
s_delay_alu instid0(TRANS32_DEP_1)
s_mul_f32 s17, s12, 0x4f7ffffe
s_sub_co_i32 s19, 0, s13
s_mov_b32 s26, s29
s_mov_b32 s12, s0
s_cvt_u32_f32 s17, s17
s_mov_b32 s24, s16
s_mov_b32 s28, s20
s_mov_b32 s31, s23
s_mul_i32 s19, s19, s17
s_mov_b32 s48, s0
s_mul_hi_u32 s19, s17, s19
s_mov_b32 s44, s0
s_add_co_i32 s17, s17, s19
s_mov_b32 s40, s0
s_mul_hi_u32 s17, s11, s17
s_mov_b32 s36, s0
s_mul_i32 s19, s17, s13
s_add_co_i32 s22, s17, 1
s_sub_co_i32 s11, s11, s19
s_delay_alu instid0(SALU_CYCLE_1)
s_sub_co_i32 s19, s11, s13
s_cmp_ge_u32 s11, s13
s_cselect_b32 s17, s22, s17
s_cselect_b32 s11, s19, s11
s_add_co_i32 s19, s17, 1
s_cmp_ge_u32 s11, s13
s_cselect_b32 s11, s19, s17
s_ashr_i32 s13, s21, 31
s_max_i32 s56, s10, 0
s_and_b32 s17, s35, 3
s_xor_b32 s11, s11, s14
s_and_b32 s22, s13, 0xffff
s_sub_co_i32 s11, s11, s14
s_mov_b32 s19, s22
s_mul_i32 s1, s11, s1
s_lshl_b32 s33, s17, 4
s_sub_co_i32 s1, ttmp9, s1
s_mul_i32 s53, s17, 0x880
s_lshl_b32 s52, s1, 6
s_lshl1_add_u32 s1, s53, 0
s_mul_i32 s38, s52, s21
s_sub_co_i32 s13, s8, s52
s_ashr_i32 s39, s38, 31
s_max_i32 s57, s13, 0
s_lshl_b64 s[38:39], s[38:39], 1
s_lshr_b64 s[42:43], s[56:57], 16
s_add_nc_u64 s[38:39], s[2:3], s[38:39]
s_and_b32 s13, s42, 0x7fff
s_bitset1_b32 s39, 31
s_lshr_b32 s2, s42, 16
s_and_b32 s55, s57, 0x7fff0000
s_lshl_b32 s14, s17, 5
s_or_b32 s2, s2, s55
s_mul_u64 s[58:59], s[18:19], s[14:15]
s_sub_co_i32 s17, s2, s33
s_add_nc_u64 s[2:3], s[38:39], s[58:59]
s_max_i32 s18, s17, 0
s_lshl_b32 s17, s56, 16
s_lshl_b32 s19, s18, 16
s_lshr_b32 s25, s18, 16
s_or_b32 s18, s19, s13
s_or_b32 s19, s25, 0x800000
s_ashr_i32 s13, s29, 31
tensor_load_to_lds s[0:3], s[16:23]
s_lshl_b32 s54, s11, 6
s_and_b32 s30, s13, 0xffff
s_mul_i32 s2, s54, s29
s_sub_co_i32 s11, s9, s54
s_ashr_i32 s3, s2, 31
s_mov_b32 s27, s30
s_lshl_b64 s[2:3], s[2:3], 1
s_max_i32 s43, s11, 0
s_add_nc_u64 s[4:5], s[4:5], s[2:3]
s_mov_b32 s42, s56
s_bitset1_b32 s5, 31
s_lshr_b64 s[2:3], s[42:43], 16
s_and_b32 s0, s43, 0x7fff0000
s_and_b32 s37, s2, 0x7fff
s_lshr_b32 s2, s2, 16
s_add_co_i32 s13, s1, 0x10ff0
s_or_b32 s0, s2, s0
s_mul_u64 s[2:3], s[26:27], s[14:15]
s_sub_co_i32 s0, s0, s33
s_add_nc_u64 s[14:15], s[4:5], s[2:3]
s_max_i32 s0, s0, 0
s_mov_b32 s25, s17
s_lshl_b32 s26, s0, 16
s_lshr_b32 s0, s0, 16
s_or_b32 s26, s26, s37
s_or_b32 s27, s0, 0x800000
s_add_co_i32 s56, s10, 0x7f
s_wait_tensorcnt 0xa
tensor_load_to_lds s[12:15], s[24:31]
s_add_nc_u64 s[14:15], s[38:39], 0x100
s_add_co_i32 s49, s1, 0x4400
s_add_nc_u64 s[50:51], s[14:15], s[58:59]
s_ashr_i32 s0, s56, 31
s_wait_tensorcnt 0xa
tensor_load_to_lds s[48:51], s[16:23]
s_add_nc_u64 s[4:5], s[4:5], 0x100
s_add_co_i32 s45, s1, 0x153f0
s_add_nc_u64 s[46:47], s[4:5], s[2:3]
s_lshr_b32 s0, s0, 25
s_wait_tensorcnt 0xa
tensor_load_to_lds s[44:47], s[24:31]
s_add_co_i32 s41, s1, 0x8800
s_add_nc_u64 s[14:15], s[14:15], 0x100
s_add_co_i32 s37, s1, 0x197f0
s_add_nc_u64 s[42:43], s[14:15], s[58:59]
s_add_co_i32 s0, s56, s0
s_wait_tensorcnt 0xa
tensor_load_to_lds s[40:43], s[16:23]
s_add_nc_u64 s[4:5], s[4:5], 0x100
s_add_nc_u64 s[14:15], s[14:15], 0x100
s_add_nc_u64 s[38:39], s[4:5], s[2:3]
s_add_nc_u64 s[4:5], s[4:5], 0x100
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[24:31]
s_cmp_gt_i32 s56, 0x27f
s_cbranch_scc1 .Lp0103_gluon_M320_bb0_2
v_and_b32_e32 v35, 16, v0
s_lshl_b32 s24, s35, 12
s_mov_b32 s12, 0
v_bitop3_b32 v34, v0, 0x1010, s24 bitop3:0xc8
s_branch .Lp0103_gluon_M320_bb0_3
.Lp0103_gluon_M320_bb0_2:
s_mov_b32 s12, -1
.Lp0103_gluon_M320_bb0_3:
s_and_b32 s40, s11, 0xffff0000
s_ashr_i32 s0, s0, 7
s_and_b32 s12, s12, exec_lo
s_cselect_b32 s12, 1, 0
s_delay_alu instid0(SALU_CYCLE_1)
s_cmp_lg_u32 s12, 1
s_cbranch_scc1 .Lp0103_gluon_M320_bb0_7
v_lshlrev_b32_e32 v2, 8, v0
v_lshl_or_b32 v35, s35, 11, v0
v_mov_b32_e32 v26, 0
s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_2)
v_and_b32_e32 v36, 0xf00, v2
v_dual_mov_b32 v27, v26 :: v_dual_mov_b32 v28, v26
v_mov_b32_e32 v29, v26
s_lshl_b32 s37, s35, 12
s_mov_b32 s28, 16
s_lshr_b64 s[26:27], s[10:11], 16
s_mov_b32 s31, 0
s_lshl_b32 s25, s10, 16
s_mov_b32 s24, 0x7510000
s_max_i32 s41, s0, 5
s_movk_i32 s12, 0x6000
s_mov_b32 s36, 1
s_lshr_b32 s27, s26, 16
s_lshl_b32 s26, s26, 16
s_add_co_i32 s41, s41, -4
s_mov_b32 s42, s31
s_or_b32 s27, s27, s40
v_bitop3_b32 v34, v0, 0x1010, s37 bitop3:0xc8
v_dual_mov_b32 v30, v26 :: v_dual_mov_b32 v31, v26
v_dual_mov_b32 v32, v26 :: v_dual_mov_b32 v33, v26
v_dual_mov_b32 v18, v26 :: v_dual_mov_b32 v19, v26
v_dual_mov_b32 v20, v26 :: v_dual_mov_b32 v21, v26
s_max_i32 s27, s27, 0
v_mov_b32_e32 v22, v26
s_lshr_b64 s[38:39], s[26:27], 16
s_and_b32 s26, s27, 0x7fff0000
s_and_b32 s27, s38, 0x7fff
s_lshr_b32 s37, s38, 16
v_dual_mov_b32 v23, v26 :: v_dual_mov_b32 v24, v26
v_dual_mov_b32 v25, v26 :: v_dual_mov_b32 v10, v26
v_dual_mov_b32 v11, v26 :: v_dual_mov_b32 v12, v26
v_dual_mov_b32 v13, v26 :: v_dual_mov_b32 v14, v26
v_dual_mov_b32 v15, v26 :: v_dual_mov_b32 v16, v26
v_dual_mov_b32 v17, v26 :: v_dual_mov_b32 v2, v26
v_dual_mov_b32 v3, v26 :: v_dual_mov_b32 v4, v26
v_dual_mov_b32 v5, v26 :: v_dual_mov_b32 v6, v26
v_dual_mov_b32 v7, v26 :: v_dual_mov_b32 v8, v26
v_mov_b32_e32 v9, v26
v_and_or_b32 v35, 0x1010, v35, v36
s_or_b32 s37, s37, s26
v_or_b32_e32 v36, v34, v36
s_sub_co_i32 s26, s37, s33
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_2)
v_lshrrev_b32_e32 v37, 4, v35
s_max_i32 s26, s26, 0
v_lshrrev_b32_e32 v38, 4, v36
s_lshl_b32 s37, s26, 16
s_lshr_b32 s38, s26, 16
v_and_b32_e32 v37, 0x1f0, v37
s_or_b32 s26, s37, s27
v_and_b32_e32 v38, 0x1f0, v38
s_or_b32 s27, s38, 0x800000
s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)
v_add3_u32 v35, 0, v35, v37
v_add3_u32 v36, 0x10ff0, v36, v38
.Lp0103_gluon_M320_bb0_5:
s_barrier_signal -1
s_add_nc_u64 s[38:39], s[14:15], s[58:59]
s_and_b32 s37, s12, 0x6000
s_and_b32 s43, s42, 3
s_lshr_b32 s44, s37, 4
s_mulk_i32 s43, 0x4400
s_or_b32 s44, s44, s37
s_add_nc_u64 s[14:15], s[14:15], 0x100
s_lshl_b32 s44, s44, 1
s_add_co_i32 s42, s42, 1
s_add_co_i32 s37, s1, s44
s_wait_alu depctr_vm_vsrc(0)
v_nop
v_nop
v_nop
v_nop
v_dual_add_nc_u32 v37, s43, v35 :: v_dual_add_nc_u32 v130, s43, v36
s_addk_co_i32 s12, 0x2000
s_barrier_wait -1
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[16:23]
s_add_nc_u64 s[38:39], s[4:5], s[2:3]
s_add_co_i32 s37, s13, s44
s_add_nc_u64 s[4:5], s[4:5], 0x100
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[24:31]
s_wait_tensorcnt 0x6
s_barrier_signal -1
s_cmp_lg_u32 s41, s42
s_barrier_wait -1
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[38:41], v37
ds_load_b128 v[42:45], v37 offset:32
ds_load_b128 v[46:49], v130
ds_load_b128 v[50:53], v130 offset:32
ds_load_b128 v[54:57], v130 offset:8704
ds_load_b128 v[58:61], v130 offset:8736
ds_load_b128 v[62:65], v37 offset:8704
ds_load_b128 v[66:69], v37 offset:8736
ds_load_b128 v[70:73], v37 offset:64
ds_load_b128 v[74:77], v37 offset:96
ds_load_b128 v[78:81], v130 offset:64
ds_load_b128 v[82:85], v130 offset:96
ds_load_b128 v[86:89], v37 offset:128
ds_load_b128 v[90:93], v37 offset:160
ds_load_b128 v[94:97], v37 offset:192
ds_load_b128 v[98:101], v37 offset:224
ds_load_b128 v[102:105], v37 offset:8768
ds_load_b128 v[106:109], v37 offset:8800
ds_load_b128 v[110:113], v37 offset:8832
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[26:33], v[46:53], v[38:45], v[26:33]
s_wait_dscnt 0xd
v_wmma_f32_16x16x32_bf16 v[18:25], v[54:61], v[38:45], v[18:25]
s_wait_dscnt 0xb
v_wmma_f32_16x16x32_bf16 v[10:17], v[46:53], v[62:69], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[54:61], v[62:69], v[2:9]
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[118:121], v130 offset:8768
ds_load_b128 v[122:125], v130 offset:8800
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[38:41], v130 offset:128
ds_load_b128 v[42:45], v130 offset:160
ds_load_b128 v[114:117], v37 offset:8864
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[46:49], v37 offset:8896
ds_load_b128 v[50:53], v37 offset:8928
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[26:33], v[78:85], v[70:77], v[26:33]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[54:57], v130 offset:8832
ds_load_b128 v[58:61], v130 offset:8864
ds_load_b128 v[62:65], v130 offset:192
ds_load_b128 v[66:69], v130 offset:224
ds_load_b128 v[126:129], v130 offset:8896
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[130:133], v130 offset:8928
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[10:17], v[78:85], v[102:109], v[10:17]
s_wait_dscnt 0xb
v_wmma_f32_16x16x32_bf16 v[18:25], v[118:125], v[70:77], v[18:25]
v_wmma_f32_16x16x32_bf16 v[2:9], v[118:125], v[102:109], v[2:9]
s_wait_dscnt 0x9
v_wmma_f32_16x16x32_bf16 v[26:33], v[38:45], v[86:93], v[26:33]
s_wait_dscnt 0x4
s_delay_alu instid0(TRANS32_DEP_3)
v_wmma_f32_16x16x32_bf16 v[18:25], v[54:61], v[86:93], v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[38:45], v[110:117], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[54:61], v[110:117], v[2:9]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[26:33], v[62:69], v[94:101], v[26:33]
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[18:25], v[126:133], v[94:101], v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[62:69], v[46:53], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[126:133], v[46:53], v[2:9]
s_cbranch_scc1 .Lp0103_gluon_M320_bb0_5
s_lshl_b32 s1, s42, 13
s_mov_b32 s23, s41
s_addk_co_i32 s1, 0xe000
v_mov_b32_e32 v35, v1
s_and_b32 s1, s1, 0x6000
s_branch .Lp0103_gluon_M320_bb0_8
.Lp0103_gluon_M320_bb0_7:
v_mov_b32_e32 v9, 0
s_movk_i32 s1, 0x6000
s_delay_alu instid0(VALU_DEP_1)
v_dual_mov_b32 v8, v9 :: v_dual_mov_b32 v7, v9
v_dual_mov_b32 v6, v9 :: v_dual_mov_b32 v5, v9
v_dual_mov_b32 v4, v9 :: v_dual_mov_b32 v3, v9
v_dual_mov_b32 v2, v9 :: v_dual_mov_b32 v17, v9
v_dual_mov_b32 v16, v9 :: v_dual_mov_b32 v15, v9
v_dual_mov_b32 v14, v9 :: v_dual_mov_b32 v13, v9
v_dual_mov_b32 v12, v9 :: v_dual_mov_b32 v11, v9
v_dual_mov_b32 v10, v9 :: v_dual_mov_b32 v25, v9
v_dual_mov_b32 v24, v9 :: v_dual_mov_b32 v23, v9
v_dual_mov_b32 v22, v9 :: v_dual_mov_b32 v21, v9
v_dual_mov_b32 v20, v9 :: v_dual_mov_b32 v19, v9
v_dual_mov_b32 v18, v9 :: v_dual_mov_b32 v33, v9
v_dual_mov_b32 v32, v9 :: v_dual_mov_b32 v31, v9
v_dual_mov_b32 v30, v9 :: v_dual_mov_b32 v29, v9
v_dual_mov_b32 v28, v9 :: v_dual_mov_b32 v27, v9
v_mov_b32_e32 v26, v9
.Lp0103_gluon_M320_bb0_8:
s_barrier_signal -1
s_lshl_b32 s28, s35, 5
s_lshl_b32 s0, s0, 7
s_and_b32 s31, s28, 64
s_mov_b32 s16, 16
s_lshr_b32 s13, s1, 4
s_mov_b32 s19, 0
s_add_nc_u64 s[26:27], s[14:15], s[58:59]
s_mov_b32 s24, 1
s_mov_b32 s12, 0x7510000
s_mov_b32 s17, s21
s_mov_b32 s18, s22
s_sub_co_i32 s0, s10, s0
s_or_b32 s13, s13, s1
s_add_co_i32 s10, s0, 0x80
s_lshl1_add_u32 s0, s13, 0
s_max_i32 s56, s10, 0
s_lshl1_add_u32 s25, s53, s0
s_lshr_b64 s[0:1], s[56:57], 16
s_lshl_b32 s13, s56, 16
s_and_b32 s1, s0, 0x7fff
s_lshr_b32 s0, s0, 16
s_and_b32 s22, s23, 3
s_or_b32 s0, s0, s55
s_lshr_b64 s[20:21], s[10:11], 16
v_and_b32_e32 v0, 15, v0
v_and_or_b32 v1, s28, 32, v35
s_delay_alu instid0(VALU_DEP_1)
v_dual_lshlrev_b32 v36, 8, v0 :: v_dual_lshrrev_b32 v1, 1, v1
s_sub_co_i32 s0, s0, s33
s_barrier_wait -1
s_max_i32 s11, s0, 0
s_lshr_b32 s15, s20, 16
v_or_b32_e32 v34, v34, v36
s_lshl_b32 s14, s11, 16
v_or_b32_e32 v37, s54, v1
s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)
v_dual_lshrrev_b32 v39, 4, v34 :: v_dual_bitop2_b32 v38, 32, v1 bitop3:0x54
v_cmp_gt_i32_e32 vcc_lo, s9, v37
s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_3)
v_or_b32_e32 v37, s54, v38
v_and_b32_e32 v39, 0x1f0, v39
s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)
v_cmp_gt_i32_e64 s0, s9, v37
v_add_nc_u32_e32 v34, v39, v34
s_or_b32 s14, s14, s1
s_lshr_b32 s1, s11, 16
s_or_b32 s9, s15, s40
s_or_b32 s15, s1, 0x800000
s_max_i32 s11, s9, 0
s_wait_tensorcnt 0xa
tensor_load_to_lds s[24:27], s[12:19]
s_and_b32 s1, s10, 0xffff
s_lshl_b32 s9, s20, 16
s_and_b32 s14, s11, 0x7fff0000
s_or_b32 s9, s9, s1
s_add_co_i32 s25, s25, 0x10ff0
s_max_i32 s10, s9, 0
s_add_nc_u64 s[26:27], s[4:5], s[2:3]
s_lshr_b64 s[2:3], s[10:11], 16
s_lshl_b32 s13, s10, 16
s_and_b32 s1, s2, 0x7fff
s_lshr_b32 s2, s2, 16
s_mov_b32 s17, s29
s_or_b32 s2, s2, s14
s_mov_b32 s18, s30
s_sub_co_i32 s2, s2, s33
s_mulk_i32 s22, 0x4400
s_max_i32 s2, s2, 0
v_add3_u32 v140, s22, v34, 0x10ff0
s_lshl_b32 s3, s2, 16
s_lshr_b32 s2, s2, 16
s_or_b32 s14, s3, s1
s_or_b32 s15, s2, 0x800000
s_lshl_b32 s1, s31, 6
s_wait_tensorcnt 0xa
tensor_load_to_lds s[24:27], s[12:19]
v_or3_b32 v35, s1, v35, v36
s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_3) | instid1(VALU_DEP_1)
v_lshrrev_b32_e32 v36, 4, v35
s_lshr_b32 s1, s31, 2
s_wait_tensorcnt 0x6
s_barrier_signal -1
v_and_b32_e32 v36, 0x1f0, v36
s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
v_dual_add_nc_u32 v35, v36, v35 :: v_dual_bitop2_b32 v0, s1, v0 bitop3:0x54
v_mul_lo_u32 v36, s34, v0
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_3)
v_dual_add_nc_u32 v141, s22, v35 :: v_dual_bitop2_b32 v37, 32, v0 bitop3:0x54
v_or_b32_e32 v0, s52, v0
v_add_lshl_u32 v100, v36, v1, 1
v_add_lshl_u32 v101, v36, v38, 1
s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)
v_mul_lo_u32 v36, s34, v37
v_cmp_gt_i32_e64 s1, s8, v0
v_or_b32_e32 v0, s52, v37
s_delay_alu instid0(VALU_DEP_3) | instskip(SKIP_1) | instid1(VALU_DEP_3)
v_add_lshl_u32 v1, v36, v1, 1
v_add_lshl_u32 v102, v36, v38, 1
v_cmp_gt_i32_e64 s2, s8, v0
s_barrier_wait -1
s_and_b32 s3, s1, vcc_lo
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[36:39], v141
ds_load_b128 v[40:43], v141 offset:32
ds_load_b128 v[44:47], v140
ds_load_b128 v[48:51], v140 offset:32
ds_load_b128 v[52:55], v140 offset:8704
ds_load_b128 v[56:59], v140 offset:8736
ds_load_b128 v[60:63], v141 offset:8704
ds_load_b128 v[64:67], v141 offset:8736
ds_load_b128 v[68:71], v141 offset:64
ds_load_b128 v[72:75], v141 offset:96
ds_load_b128 v[76:79], v140 offset:64
ds_load_b128 v[80:83], v140 offset:96
ds_load_b128 v[84:87], v141 offset:128
ds_load_b128 v[88:91], v141 offset:160
ds_load_b128 v[92:95], v141 offset:192
ds_load_b128 v[96:99], v141 offset:224
v_cndmask_b32_e64 v0, 0x80000000, v100, s3
s_and_b32 s1, s1, s0
s_lshl_b32 s3, s23, 13
v_cndmask_b32_e64 v162, 0x80000000, v101, s1
s_and_b32 vcc_lo, s2, vcc_lo
s_ashr_i32 s53, s52, 31
v_cndmask_b32_e32 v163, 0x80000000, v1, vcc_lo
s_and_b32 vcc_lo, s2, s0
s_ashr_i32 s35, s34, 31
v_cndmask_b32_e32 v164, 0x80000000, v102, vcc_lo
s_add_co_i32 s0, s3, 0x2000
s_and_b32 s1, s3, 0x6000
s_and_b32 s0, s0, 0x6000
s_xor_b32 s1, s1, 0x4000
s_lshr_b32 s2, s0, 4
s_lshr_b32 s4, s1, 4
s_or_b32 s2, s2, s0
s_or_b32 s4, s4, s1
s_lshl1_add_u32 s0, s2, 0
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[26:33], v[44:51], v[36:43], v[26:33]
s_lshl1_add_u32 s1, s4, 0
v_add_nc_u32_e32 v1, s0, v35
v_add3_u32 v150, s0, v34, 0x10ff0
v_add_nc_u32_e32 v154, s1, v35
v_add3_u32 v155, s1, v34, 0x10ff0
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[18:25], v[52:59], v[36:43], v[18:25]
s_wait_dscnt 0x8
v_wmma_f32_16x16x32_bf16 v[10:17], v[44:51], v[60:67], v[10:17]
s_addk_co_i32 s3, 0x6000
s_ashr_i32 s55, s54, 31
s_and_b32 s4, s3, 0x6000
s_mul_u64 s[0:1], s[52:53], s[34:35]
s_lshr_b32 s5, s4, 4
s_lshl_b64 s[2:3], s[54:55], 1
s_or_b32 s5, s5, s4
v_wmma_f32_16x16x32_bf16 v[2:9], v[52:59], v[60:67], v[2:9]
s_lshl1_add_u32 s4, s5, 0
s_lshl_b64 s[0:1], s[0:1], 1
v_add_nc_u32_e32 v158, s4, v35
s_wait_alu depctr_va_vdst(8)
ds_load_b128 v[100:103], v140 offset:8768
v_add3_u32 v156, s4, v34, 0x10ff0
ds_load_b128 v[104:107], v140 offset:8800
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[26:33], v[76:83], v[68:75], v[26:33]
ds_load_b128 v[108:111], v141 offset:8768
ds_load_b128 v[112:115], v141 offset:8800
ds_load_b128 v[116:119], v140 offset:128
ds_load_b128 v[120:123], v140 offset:160
ds_load_b128 v[124:127], v140 offset:8832
s_add_nc_u64 s[0:1], s[6:7], s[0:1]
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[128:131], v140 offset:8864
ds_load_b128 v[132:135], v141 offset:8832
ds_load_b128 v[136:139], v141 offset:8864
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[34:37], v141 offset:8896
ds_load_b128 v[38:41], v141 offset:8928
ds_load_b128 v[42:45], v140 offset:192
ds_load_b128 v[46:49], v140 offset:224
ds_load_b128 v[50:53], v140 offset:8896
ds_load_b128 v[54:57], v140 offset:8928
s_add_nc_u64 s[0:1], s[0:1], s[2:3]
s_mov_b32 s18, 0xffffff
s_or_b64 s[16:17], s[0:1], 0xfc00000000000000
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[18:25], v[100:107], v[68:75], v[18:25]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[10:17], v[76:83], v[108:115], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[100:107], v[108:115], v[2:9]
s_wait_tensorcnt 0x4
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[26:33], v[116:123], v[84:91], v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[124:131], v[84:91], v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[116:123], v[132:139], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[124:131], v[132:139], v[2:9]
s_barrier_wait -1
v_wmma_f32_16x16x32_bf16 v[26:33], v[42:49], v[92:99], v[26:33]
ds_load_b128 v[58:61], v1
ds_load_b128 v[62:65], v1 offset:32
s_wait_alu depctr_va_vdst(7)
ds_load_b128 v[66:69], v150
ds_load_b128 v[70:73], v150 offset:32
s_wait_alu depctr_va_vdst(6)
ds_load_b128 v[74:77], v150 offset:8704
ds_load_b128 v[78:81], v150 offset:8736
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[82:85], v1 offset:64
v_wmma_f32_16x16x32_bf16 v[18:25], v[50:57], v[92:99], v[18:25]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[90:93], v1 offset:8704
ds_load_b128 v[94:97], v1 offset:8736
ds_load_b128 v[86:89], v1 offset:96
ds_load_b128 v[98:101], v1 offset:128
ds_load_b128 v[102:105], v1 offset:160
ds_load_b128 v[106:109], v1 offset:192
ds_load_b128 v[110:113], v1 offset:224
v_wmma_f32_16x16x32_bf16 v[10:17], v[42:49], v[34:41], v[10:17]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[42:45], v1 offset:8768
ds_load_b128 v[46:49], v1 offset:8800
v_wmma_f32_16x16x32_bf16 v[2:9], v[50:57], v[34:41], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[34:37], v150 offset:64
ds_load_b128 v[38:41], v150 offset:96
ds_load_b128 v[50:53], v1 offset:8832
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[26:33], v[66:73], v[58:65], v[26:33]
ds_load_b128 v[114:117], v150 offset:8768
ds_load_b128 v[118:121], v150 offset:8800
ds_load_b128 v[54:57], v1 offset:8864
ds_load_b128 v[122:125], v1 offset:8896
ds_load_b128 v[126:129], v1 offset:8928
ds_load_b128 v[130:133], v150 offset:128
ds_load_b128 v[134:137], v150 offset:160
s_wait_dscnt 0x14
v_wmma_f32_16x16x32_bf16 v[18:25], v[74:81], v[58:65], v[18:25]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[58:61], v150 offset:192
ds_load_b128 v[62:65], v150 offset:224
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[138:141], v150 offset:8832
ds_load_b128 v[142:145], v150 offset:8864
ds_load_b128 v[146:149], v150 offset:8896
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[150:153], v150 offset:8928
s_wait_dscnt 0x17
v_wmma_f32_16x16x32_bf16 v[10:17], v[66:73], v[90:97], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[74:81], v[90:97], v[2:9]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[26:33], v[34:41], v[82:89], v[26:33]
s_delay_alu instid0(TRANS32_DEP_3)
v_wmma_f32_16x16x32_bf16 v[10:17], v[34:41], v[42:49], v[10:17]
s_wait_dscnt 0xb
v_wmma_f32_16x16x32_bf16 v[18:25], v[114:121], v[82:89], v[18:25]
v_wmma_f32_16x16x32_bf16 v[2:9], v[114:121], v[42:49], v[2:9]
s_wait_tensorcnt 0x2
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[26:33], v[130:137], v[98:105], v[26:33]
s_delay_alu instid0(TRANS32_DEP_3)
v_wmma_f32_16x16x32_bf16 v[18:25], v[138:145], v[98:105], v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[130:137], v[50:57], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[138:145], v[50:57], v[2:9]
s_barrier_wait -1
v_wmma_f32_16x16x32_bf16 v[26:33], v[58:65], v[106:113], v[26:33]
s_wait_alu depctr_va_vdst(7)
ds_load_b128 v[34:37], v154
ds_load_b128 v[38:41], v154 offset:32
s_wait_alu depctr_va_vdst(5)
ds_load_b128 v[42:45], v155
ds_load_b128 v[46:49], v155 offset:32
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[50:53], v155 offset:8704
ds_load_b128 v[54:57], v155 offset:8736
ds_load_b128 v[66:69], v154 offset:64
v_wmma_f32_16x16x32_bf16 v[18:25], v[146:153], v[106:113], v[18:25]
ds_load_b128 v[74:77], v154 offset:8704
ds_load_b128 v[78:81], v154 offset:8736
ds_load_b128 v[70:73], v154 offset:96
ds_load_b128 v[82:85], v154 offset:128
ds_load_b128 v[86:89], v154 offset:160
ds_load_b128 v[90:93], v154 offset:192
ds_load_b128 v[94:97], v154 offset:224
v_wmma_f32_16x16x32_bf16 v[10:17], v[58:65], v[122:129], v[10:17]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[58:61], v154 offset:8768
ds_load_b128 v[62:65], v154 offset:8800
v_wmma_f32_16x16x32_bf16 v[2:9], v[146:153], v[122:129], v[2:9]
ds_load_b128 v[98:101], v155 offset:64
ds_load_b128 v[102:105], v155 offset:96
ds_load_b128 v[106:109], v154 offset:8832
ds_load_b128 v[110:113], v154 offset:8864
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[26:33], v[42:49], v[34:41], v[26:33]
ds_load_b128 v[114:117], v155 offset:8768
ds_load_b128 v[118:121], v155 offset:8800
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[122:125], v154 offset:8896
ds_load_b128 v[126:129], v154 offset:8928
ds_load_b128 v[130:133], v155 offset:128
s_wait_dscnt 0x13
v_wmma_f32_16x16x32_bf16 v[18:25], v[50:57], v[34:41], v[18:25]
ds_load_b128 v[134:137], v155 offset:160
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[34:37], v155 offset:192
ds_load_b128 v[38:41], v155 offset:224
ds_load_b128 v[138:141], v155 offset:8832
ds_load_b128 v[142:145], v155 offset:8864
ds_load_b128 v[146:149], v155 offset:8896
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[150:153], v155 offset:8928
s_wait_dscnt 0x17
v_wmma_f32_16x16x32_bf16 v[10:17], v[42:49], v[74:81], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[50:57], v[74:81], v[2:9]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[26:33], v[98:105], v[66:73], v[26:33]
s_delay_alu instid0(TRANS32_DEP_3)
v_wmma_f32_16x16x32_bf16 v[10:17], v[98:105], v[58:65], v[10:17]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[18:25], v[114:121], v[66:73], v[18:25]
v_wmma_f32_16x16x32_bf16 v[2:9], v[114:121], v[58:65], v[2:9]
s_wait_tensorcnt 0x0
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[26:33], v[130:137], v[82:89], v[26:33]
s_delay_alu instid0(TRANS32_DEP_3)
v_wmma_f32_16x16x32_bf16 v[18:25], v[138:145], v[82:89], v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[130:137], v[106:113], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[138:145], v[106:113], v[2:9]
s_barrier_wait -1
v_wmma_f32_16x16x32_bf16 v[26:33], v[34:41], v[90:97], v[26:33]
s_wait_alu depctr_va_vdst(10)
ds_load_b128 v[42:45], v158
ds_load_b128 v[46:49], v158 offset:32
s_wait_alu depctr_va_vdst(9)
ds_load_b128 v[50:53], v158 offset:64
ds_load_b128 v[54:57], v158 offset:96
s_wait_alu depctr_va_vdst(5)
ds_load_b128 v[58:61], v158 offset:128
ds_load_b128 v[62:65], v158 offset:160
ds_load_b128 v[66:69], v158 offset:192
v_wmma_f32_16x16x32_bf16 v[18:25], v[146:153], v[90:97], v[18:25]
ds_load_b128 v[70:73], v158 offset:224
ds_load_b128 v[74:77], v156
ds_load_b128 v[78:81], v156 offset:32
s_wait_alu depctr_va_vdst(4)
ds_load_b128 v[82:85], v156 offset:64
ds_load_b128 v[86:89], v156 offset:96
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[90:93], v156 offset:128
ds_load_b128 v[94:97], v156 offset:160
v_wmma_f32_16x16x32_bf16 v[10:17], v[34:41], v[122:129], v[10:17]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[34:37], v156 offset:192
ds_load_b128 v[38:41], v156 offset:224
v_wmma_f32_16x16x32_bf16 v[2:9], v[146:153], v[122:129], v[2:9]
ds_load_b128 v[98:101], v156 offset:8704
ds_load_b128 v[102:105], v156 offset:8736
ds_load_b128 v[106:109], v156 offset:8768
ds_load_b128 v[110:113], v156 offset:8800
ds_load_b128 v[114:117], v156 offset:8832
ds_load_b128 v[118:121], v156 offset:8864
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[122:125], v156 offset:8896
ds_load_b128 v[126:129], v156 offset:8928
ds_load_b128 v[130:133], v158 offset:8704
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[26:33], v[74:81], v[42:49], v[26:33]
ds_load_b128 v[134:137], v158 offset:8736
ds_load_b128 v[138:141], v158 offset:8768
ds_load_b128 v[142:145], v158 offset:8800
ds_load_b128 v[146:149], v158 offset:8832
ds_load_b128 v[150:153], v158 offset:8864
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[154:157], v158 offset:8896
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[158:161], v158 offset:8928
s_wait_dscnt 0x14
v_wmma_f32_16x16x32_bf16 v[26:33], v[82:89], v[50:57], v[26:33]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[18:25], v[98:105], v[42:49], v[18:25]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_2) | instid1(TRANS32_DEP_3)
v_wmma_f32_16x16x32_bf16 v[26:33], v[90:97], v[58:65], v[26:33]
v_wmma_f32_16x16x32_bf16 v[26:33], v[34:41], v[66:73], v[26:33]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[18:25], v[106:113], v[50:57], v[18:25]
v_nop
v_nop
v_nop
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v26, v26, v27
v_cvt_pk_bf16_f32 v27, v28, v29
v_cvt_pk_bf16_f32 v28, v30, v31
v_cvt_pk_bf16_f32 v29, v32, v33
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[18:25], v[114:121], v[58:65], v[18:25]
s_wait_dscnt 0x8
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[18:25], v[122:129], v[66:73], v[18:25]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[10:17], v[74:81], v[130:137], v[10:17]
v_nop
v_nop
v_nop
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v18, v18, v19
v_cvt_pk_bf16_f32 v19, v20, v21
v_cvt_pk_bf16_f32 v20, v22, v23
v_cvt_pk_bf16_f32 v21, v24, v25
v_wmma_f32_16x16x32_bf16 v[2:9], v[98:105], v[130:137], v[2:9]
s_wait_alu depctr_va_vdst(7)
buffer_store_b128 v[26:29], v0, s[16:19], null offen
s_wait_dscnt 0x4
v_wmma_f32_16x16x32_bf16 v[10:17], v[82:89], v[138:145], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[106:113], v[138:145], v[2:9]
s_wait_dscnt 0x2
s_delay_alu instid0(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[90:97], v[146:153], v[10:17]
s_wait_alu depctr_va_vdst(3)
buffer_store_b128 v[18:21], v162, s[16:19], null offen
v_wmma_f32_16x16x32_bf16 v[2:9], v[114:121], v[146:153], v[2:9]
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[10:17], v[34:41], v[154:161], v[10:17]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_3) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[122:129], v[154:161], v[2:9]
v_nop
v_nop
v_nop
v_cvt_pk_bf16_f32 v10, v10, v11
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v11, v12, v13
v_cvt_pk_bf16_f32 v12, v14, v15
v_cvt_pk_bf16_f32 v13, v16, v17
s_wait_xcnt 0x1
s_wait_alu depctr_vm_vsrc(0)
v_cvt_pk_bf16_f32 v0, v2, v3
v_cvt_pk_bf16_f32 v1, v4, v5
v_cvt_pk_bf16_f32 v2, v6, v7
v_cvt_pk_bf16_f32 v3, v8, v9
s_wait_alu depctr_va_vdst(4)
buffer_store_b128 v[10:13], v163, s[16:19], null offen
s_wait_alu depctr_va_vdst(0)
buffer_store_b128 v[0:3], v164, s[16:19], null offen
s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
s_endpgm
"""
