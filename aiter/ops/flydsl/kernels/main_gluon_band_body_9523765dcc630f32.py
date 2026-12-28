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
s_add_co_i32 s0, s8, 63
s_bfe_u32 s33, ttmp8, 0x50019
s_ashr_i32 s1, s0, 31
s_abs_i32 s11, ttmp9
s_lshr_b32 s1, s1, 26
s_mov_b32 s19, 0
s_add_co_i32 s1, s0, s1
s_mov_b32 s0, 1
s_ashr_i32 s1, s1, 6
s_mov_b32 s16, 16
s_abs_i32 s13, s1
s_mov_b32 s12, 0x7510000
s_cvt_f32_u32 s14, s13
s_xor_b32 s15, ttmp9, s1
s_sub_co_i32 s18, 0, s13
s_ashr_i32 s15, s15, 31
v_s_rcp_f32 s14, s14
v_and_b32_e32 v1, 16, v0
s_delay_alu instid0(TRANS32_DEP_1)
s_mul_f32 s20, s14, 0x4f7ffffe
s_mov_b32 s14, s17
s_mov_b32 s39, s19
s_mov_b32 s71, 5
s_cvt_u32_f32 s21, s20
s_mov_b32 s24, 8
s_mov_b32 s22, s25
s_mov_b32 s65, s19
s_mul_i32 s18, s18, s21
s_mov_b32 s48, s0
s_mul_hi_u32 s18, s21, s18
s_mov_b32 s20, s12
s_add_co_i32 s21, s21, s18
s_mov_b32 s27, s19
s_mul_hi_u32 s18, s11, s21
s_mov_b32 s52, s0
s_mul_i32 s21, s18, s13
s_add_co_i32 s23, s18, 1
s_sub_co_i32 s11, s11, s21
s_mov_b32 s36, s0
s_sub_co_i32 s21, s11, s13
s_cmp_ge_u32 s11, s13
s_mov_b32 s40, s0
s_cselect_b32 s18, s23, s18
s_cselect_b32 s11, s21, s11
s_add_co_i32 s21, s18, 1
s_cmp_ge_u32 s11, s13
s_mov_b32 s28, s0
s_cselect_b32 s11, s21, s18
s_ashr_i32 s13, s17, 31
s_xor_b32 s11, s11, s15
s_and_b32 s18, s13, 0xffff
s_sub_co_i32 s11, s11, s15
s_mov_b32 s15, s18
s_mul_i32 s1, s11, s1
s_max_i32 s66, s10, 0
s_sub_co_i32 s1, ttmp9, s1
s_and_b32 s70, s33, 3
s_lshl_b32 s60, s1, 6
s_lshl_b32 s64, s70, 4
s_mul_i32 s30, s60, s17
s_sub_co_i32 s1, s8, s60
s_ashr_i32 s31, s30, 31
s_max_i32 s67, s1, 0
s_lshl_b64 s[30:31], s[30:31], 1
s_lshr_b64 s[42:43], s[66:67], 16
s_add_nc_u64 s[30:31], s[2:3], s[30:31]
s_and_b32 s21, s42, 0x7fff
s_bitset1_b32 s31, 31
s_lshr_b32 s1, s42, 16
s_and_b32 s35, s67, 0x7fff0000
s_mul_i32 s63, s70, 0x880
s_or_b32 s2, s1, s35
s_lshl1_add_u32 s1, s63, 0
s_sub_co_i32 s2, s2, s64
s_lshl_b32 s38, s70, 5
s_max_i32 s23, s2, 0
s_mul_u64 s[68:69], s[14:15], s[38:39]
s_lshl_b32 s13, s66, 16
s_add_nc_u64 s[2:3], s[30:31], s[68:69]
s_lshl_b32 s14, s23, 16
s_lshr_b32 s15, s23, 16
s_or_b32 s14, s14, s21
s_bitset1_b32 s15, 23
s_mov_b32 s44, s0
tensor_load_to_lds s[0:3], s[12:19]
s_lshl_b32 s62, s11, 5
s_ashr_i32 s21, s25, 31
s_mul_i32 s2, s62, s25
s_sub_co_i32 s11, s9, s62
s_ashr_i32 s3, s2, 31
s_and_b32 s26, s21, 0xffff
s_lshl_b64 s[2:3], s[2:3], 1
s_mov_b32 s23, s26
s_add_nc_u64 s[2:3], s[4:5], s[2:3]
s_max_i32 s5, s11, 0
s_bitset1_b32 s3, 31
s_mov_b32 s4, s66
s_and_b32 s21, s5, 0x7fff0000
s_lshr_b64 s[4:5], s[4:5], 16
s_lshl_b32 s61, s70, 3
s_and_b32 s29, s4, 0x7fff
s_lshr_b32 s4, s4, 16
s_mulk_i32 s70, 0x440
s_or_b32 s4, s4, s21
s_lshl1_add_u32 s66, s70, 0
s_sub_co_i32 s4, s4, s61
s_add_co_i32 s49, s66, 0x197f0
s_max_i32 s21, s4, 0
s_mul_u64 s[4:5], s[22:23], s[64:65]
s_lshl_b32 s22, s21, 16
s_add_nc_u64 s[50:51], s[2:3], s[4:5]
s_or_b32 s22, s22, s29
s_lshr_b32 s23, s21, 16
s_mov_b32 s21, s13
s_bitset1_b32 s23, 23
s_mov_b32 s56, s0
s_wait_tensorcnt 0xa
tensor_load_to_lds s[48:51], s[20:27]
s_add_nc_u64 s[30:31], s[30:31], 0x100
s_add_co_i32 s53, s1, 0x4400
s_add_nc_u64 s[54:55], s[30:31], s[68:69]
s_add_co_i32 s48, s10, 0x7f
s_wait_tensorcnt 0xa
tensor_load_to_lds s[52:55], s[12:19]
s_add_nc_u64 s[2:3], s[2:3], 0x100
s_add_co_i32 s37, s66, 0x1b9f0
s_add_nc_u64 s[38:39], s[2:3], s[4:5]
s_ashr_i32 s29, s48, 31
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[20:27]
s_add_nc_u64 s[36:37], s[30:31], 0x100
s_add_co_i32 s41, s1, 0x8800
s_add_nc_u64 s[42:43], s[36:37], s[68:69]
s_lshr_b32 s38, s29, 25
s_wait_tensorcnt 0xa
tensor_load_to_lds s[40:43], s[12:19]
s_add_co_i32 s29, s66, 0x1dbf0
s_add_nc_u64 s[2:3], s[2:3], 0x100
s_add_co_i32 s45, s1, 0xcc00
s_add_nc_u64 s[30:31], s[2:3], s[4:5]
s_add_co_i32 s57, s66, 0x1fdf0
s_wait_tensorcnt 0xa
tensor_load_to_lds s[28:31], s[20:27]
s_add_nc_u64 s[28:29], s[36:37], 0x100
s_add_co_i32 s36, s48, s38
s_add_nc_u64 s[46:47], s[28:29], s[68:69]
s_add_nc_u64 s[2:3], s[2:3], 0x100
s_wait_tensorcnt 0xa
tensor_load_to_lds s[44:47], s[12:19]
s_add_nc_u64 s[58:59], s[2:3], s[4:5]
s_add_nc_u64 s[30:31], s[2:3], 0x100
s_wait_tensorcnt 0xa
tensor_load_to_lds s[56:59], s[20:27]
s_add_nc_u64 s[38:39], s[28:29], 0x100
s_add_co_i32 s1, s1, 0x11000
s_add_nc_u64 s[2:3], s[38:39], s[68:69]
s_add_nc_u64 s[28:29], s[30:31], 0x100
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[12:19]
s_add_co_i32 s1, s66, 0x21ff0
s_add_nc_u64 s[2:3], s[30:31], s[4:5]
s_add_nc_u64 s[30:31], s[38:39], 0x100
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[20:27]
s_cmp_gt_i32 s48, 0x37f
s_cbranch_scc1 .Lp0103_gluon_band_bb0_2
v_and_b32_e32 v19, 16, v0
s_lshl_b32 s1, s33, 12
s_mov_b32 s0, 0
v_bitop3_b32 v18, v0, 0x1010, s1 bitop3:0xc8
s_branch .Lp0103_gluon_band_bb0_3
.Lp0103_gluon_band_bb0_2:
s_mov_b32 s0, -1
.Lp0103_gluon_band_bb0_3:
s_and_b32 s39, s11, 0xffff0000
s_ashr_i32 s40, s36, 7
s_and_b32 s0, s0, exec_lo
s_cselect_b32 s0, 1, 0
v_mov_b32_e32 v9, 0
s_cmp_lg_u32 s0, 1
s_cbranch_scc1 .Lp0103_gluon_band_bb0_8
s_lshr_b64 s[0:1], s[10:11], 16
s_mov_b32 s27, 0
s_lshl_b32 s21, s10, 16
s_mov_b32 s20, 0x7510000
s_lshl_b32 s2, s33, 12
s_max_i32 s43, s40, 7
s_lshr_b32 s1, s0, 16
s_lshl_b32 s0, s0, 16
s_add_co_i32 s38, s43, -6
s_or_b32 s1, s1, s39
v_lshlrev_b32_e32 v2, 8, v0
s_max_i32 s1, s1, 0
v_lshl_or_b32 v3, s33, 11, v0
v_bitop3_b32 v18, v0, 0x1010, s2 bitop3:0xc8
s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_1)
v_and_b32_e32 v2, 0xf00, v2
v_and_or_b32 v19, 0x1010, v3, v2
s_delay_alu instid0(VALU_DEP_3)
v_or_b32_e32 v20, v18, v2
s_lshr_b64 s[2:3], s[0:1], 16
s_and_b32 s0, s1, 0x7fff0000
s_and_b32 s1, s2, 0x7fff
s_lshr_b32 s2, s2, 16
v_lshrrev_b32_e32 v2, 4, v19
s_or_b32 s2, s2, s0
v_lshrrev_b32_e32 v3, 4, v20
s_sub_co_i32 s0, s2, s61
s_delay_alu instid0(SALU_CYCLE_1)
s_max_i32 s0, s0, 0
v_and_b32_e32 v21, 0x1f0, v2
s_lshl_b32 s2, s0, 16
s_lshr_b32 s0, s0, 16
s_or_b32 s22, s2, s1
s_or_b32 s23, s0, 0x800000
v_and_b32_e32 v22, 0x1f0, v3
s_cmp_lt_i32 s48, 0x400
s_cbranch_scc1 .Lp0103_gluon_band_bb0_9
v_mov_b32_e32 v10, 0
s_and_b32 s42, s38, -2
s_mov_b32 s41, 5
s_mov_b32 s44, 0
s_mov_b32 s0, 1
v_dual_mov_b32 v11, v10 :: v_dual_mov_b32 v12, v10
v_dual_mov_b32 v13, v10 :: v_dual_mov_b32 v14, v10
v_dual_mov_b32 v15, v10 :: v_dual_mov_b32 v16, v10
v_dual_mov_b32 v17, v10 :: v_dual_mov_b32 v2, v10
v_dual_mov_b32 v3, v10 :: v_dual_mov_b32 v4, v10
v_dual_mov_b32 v5, v10 :: v_dual_mov_b32 v6, v10
v_dual_mov_b32 v7, v10 :: v_dual_mov_b32 v8, v10
s_lshl_b32 s45, s63, 1
v_mov_b32_e32 v9, v10
s_lshl_b32 s46, s70, 1
.Lp0103_gluon_band_bb0_6:
s_barrier_signal -1
s_mul_hi_u32 s1, s44, 0xaaaaaaab
s_or_b32 s47, s44, 1
s_lshr_b32 s1, s1, 2
s_mul_hi_u32 s2, s47, 0xaaaaaaab
s_mul_i32 s1, s1, 6
s_lshr_b32 s2, s2, 2
s_sub_co_i32 s1, s44, s1
s_mul_i32 s50, s2, 6
s_lshl_b32 s51, s1, 14
s_lshl_b32 s2, s1, 10
s_lshl_b32 s36, s1, 13
s_add_co_i32 s52, s51, s2
s_mul_hi_u32 s37, s41, 0xaaaaaaab
s_add_nc_u64 s[2:3], s[30:31], s[68:69]
s_lshr_b32 s37, s37, 2
s_add_co_i32 s36, s36, 0x197f0
s_mul_i32 s37, s37, 6
s_lshl_b32 s1, s1, 9
s_sub_co_i32 s37, s41, s37
s_add_co_i32 s53, s36, s1
s_lshl_b32 s1, s37, 14
s_lshl_b32 s36, s37, 10
s_lshl_b32 s48, s37, 13
s_add_co_i32 s1, s1, s36
s_add_co_i32 s36, s48, 0x197f0
s_add_co_i32 s1, s1, s45
s_lshl_b32 s37, s37, 9
s_add_nc_u64 s[48:49], s[30:31], 0x100
s_add_co_i32 s54, s36, s37
s_add_nc_u64 s[36:37], s[28:29], 0x100
s_add_co_i32 s55, s41, 1
s_add_nc_u64 s[30:31], s[48:49], 0x100
s_mul_hi_u32 s56, s55, 0xaaaaaaab
s_add_co_i32 s41, s41, 2
s_barrier_wait -1
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[12:19]
v_add3_u32 v23, s52, v19, v21
v_nop
v_nop
v_add3_u32 v100, s53, v20, v22
s_sub_co_i32 s47, s47, s50
s_add_co_i32 s1, s54, s46
s_lshl_b32 s2, s47, 10
s_lshl_b32 s3, s47, 13
s_add_co_i32 s2, s51, s2
s_add_co_i32 s50, s3, 0x197f0
s_add_co_i32 s51, s2, 0x4000
s_add_nc_u64 s[2:3], s[28:29], s[4:5]
s_lshl_b32 s28, s47, 9
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[20:27]
v_add3_u32 v104, s51, v19, v21
s_wait_tensorcnt 0xa
s_barrier_signal -1
s_add_co_i32 s50, s50, s28
s_lshr_b32 s1, s56, 2
s_add_nc_u64 s[2:3], s[48:49], s[68:69]
s_mul_i32 s1, s1, 6
s_add_co_i32 s44, s44, 2
s_sub_co_i32 s1, s55, s1
s_add_nc_u64 s[28:29], s[36:37], 0x100
s_lshl_b32 s47, s1, 14
s_lshl_b32 s48, s1, 10
s_lshl_b32 s49, s1, 13
s_add_co_i32 s47, s47, s48
s_lshl_b32 s48, s1, 9
s_add_co_i32 s1, s47, s45
s_add_co_i32 s47, s49, 0x197f0
s_wait_alu depctr_vm_vsrc(0)
v_add3_u32 v108, s50, v20, v22
s_add_co_i32 s47, s47, s48
s_barrier_wait -1
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[24:27], v23
ds_load_b128 v[28:31], v23 offset:32
ds_load_b128 v[32:35], v100
ds_load_b128 v[36:39], v100 offset:32
ds_load_b128 v[40:43], v23 offset:8704
ds_load_b128 v[44:47], v23 offset:8736
ds_load_b128 v[48:51], v23 offset:64
ds_load_b128 v[52:55], v23 offset:96
ds_load_b128 v[56:59], v100 offset:64
ds_load_b128 v[60:63], v100 offset:96
ds_load_b128 v[64:67], v23 offset:128
ds_load_b128 v[68:71], v23 offset:160
ds_load_b128 v[72:75], v23 offset:192
ds_load_b128 v[76:79], v23 offset:224
ds_load_b128 v[80:83], v23 offset:8768
ds_load_b128 v[84:87], v23 offset:8800
ds_load_b128 v[88:91], v23 offset:8832
ds_load_b128 v[92:95], v23 offset:8864
ds_load_b128 v[96:99], v23 offset:8896
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[10:17], v[32:39], v[24:31], v[10:17]
s_wait_dscnt 0xd
v_wmma_f32_16x16x32_bf16 v[2:9], v[32:39], v[40:47], v[2:9]
s_wait_dscnt 0x9
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[56:63], v[48:55], v[10:17]
s_wait_dscnt 0x3
v_wmma_f32_16x16x32_bf16 v[2:9], v[56:63], v[80:87], v[2:9]
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[24:27], v100 offset:128
ds_load_b128 v[28:31], v100 offset:160
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[32:35], v100 offset:192
ds_load_b128 v[36:39], v100 offset:224
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[100:103], v23 offset:8928
s_wait_dscnt 0x3
v_wmma_f32_16x16x32_bf16 v[10:17], v[24:31], v[64:71], v[10:17]
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[2:9], v[24:31], v[88:95], v[2:9]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[32:39], v[72:79], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[32:39], v[96:103], v[2:9]
s_barrier_wait -1
tensor_load_to_lds s[0:3], s[12:19]
s_add_co_i32 s1, s47, s46
s_add_nc_u64 s[2:3], s[36:37], s[4:5]
s_cmp_lg_u32 s44, s42
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[20:27]
s_wait_tensorcnt 0xa
s_barrier_signal -1
s_barrier_wait -1
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[24:27], v104
ds_load_b128 v[28:31], v104 offset:32
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[32:35], v108
ds_load_b128 v[36:39], v108 offset:32
ds_load_b128 v[40:43], v104 offset:8704
ds_load_b128 v[44:47], v104 offset:8736
ds_load_b128 v[48:51], v104 offset:64
ds_load_b128 v[52:55], v104 offset:96
ds_load_b128 v[56:59], v108 offset:64
ds_load_b128 v[60:63], v108 offset:96
ds_load_b128 v[64:67], v104 offset:128
ds_load_b128 v[68:71], v104 offset:160
ds_load_b128 v[72:75], v104 offset:192
ds_load_b128 v[76:79], v104 offset:224
ds_load_b128 v[80:83], v104 offset:8768
ds_load_b128 v[84:87], v104 offset:8800
ds_load_b128 v[88:91], v104 offset:8832
ds_load_b128 v[92:95], v104 offset:8864
ds_load_b128 v[96:99], v104 offset:8896
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[10:17], v[32:39], v[24:31], v[10:17]
ds_load_b128 v[100:103], v104 offset:8928
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[24:27], v108 offset:128
ds_load_b128 v[28:31], v108 offset:160
s_wait_alu depctr_vm_vsrc(2)
ds_load_b128 v[104:107], v108 offset:192
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[108:111], v108 offset:224
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[32:39], v[40:47], v[2:9]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[10:17], v[56:63], v[48:55], v[10:17]
s_wait_dscnt 0x8
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[56:63], v[80:87], v[2:9]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[10:17], v[24:31], v[64:71], v[10:17]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[24:31], v[88:95], v[2:9]
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[10:17], v[104:111], v[72:79], v[10:17]
s_delay_alu instid0(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[104:111], v[96:103], v[2:9]
s_cbranch_scc1 .Lp0103_gluon_band_bb0_6
s_bitcmp1_b32 s43, 0
s_cselect_b32 s0, -1, 0
s_delay_alu instid0(SALU_CYCLE_1)
s_and_b32 vcc_lo, exec_lo, s0
s_cbranch_vccnz .Lp0103_gluon_band_bb0_10
s_branch .Lp0103_gluon_band_bb0_11
.Lp0103_gluon_band_bb0_8:
v_dual_mov_b32 v8, 0 :: v_dual_mov_b32 v7, 0
v_dual_mov_b32 v6, 0 :: v_dual_mov_b32 v5, 0
v_dual_mov_b32 v4, 0 :: v_dual_mov_b32 v3, 0
v_dual_mov_b32 v2, 0 :: v_dual_mov_b32 v17, 0
v_dual_mov_b32 v16, 0 :: v_dual_mov_b32 v15, 0
v_dual_mov_b32 v14, 0 :: v_dual_mov_b32 v13, 0
v_dual_mov_b32 v12, 0 :: v_dual_mov_b32 v11, 0
v_dual_mov_b32 v10, 0 :: v_dual_mov_b32 v1, v19
s_mov_b32 s38, s19
s_branch .Lp0103_gluon_band_bb0_12
.Lp0103_gluon_band_bb0_9:
v_mov_b32_e32 v9, 0
s_mov_b32 s41, 5
s_mov_b32 s42, s27
s_delay_alu instid0(VALU_DEP_1)
v_dual_mov_b32 v8, v9 :: v_dual_mov_b32 v7, v9
v_dual_mov_b32 v6, v9 :: v_dual_mov_b32 v5, v9
v_dual_mov_b32 v4, v9 :: v_dual_mov_b32 v3, v9
v_dual_mov_b32 v2, v9 :: v_dual_mov_b32 v17, v9
v_dual_mov_b32 v16, v9 :: v_dual_mov_b32 v15, v9
v_dual_mov_b32 v14, v9 :: v_dual_mov_b32 v13, v9
v_dual_mov_b32 v12, v9 :: v_dual_mov_b32 v11, v9
v_mov_b32_e32 v10, v9
s_cbranch_execz .Lp0103_gluon_band_bb0_11
.Lp0103_gluon_band_bb0_10:
s_barrier_signal -1
s_mul_hi_u32 s0, s42, 0xaaaaaaab
s_add_nc_u64 s[2:3], s[30:31], s[68:69]
s_lshr_b32 s0, s0, 2
s_mul_hi_u32 s1, s41, 0xaaaaaaab
s_mul_i32 s36, s0, 6
s_mov_b32 s0, 1
s_sub_co_i32 s36, s42, s36
s_lshr_b32 s1, s1, 2
s_lshl_b32 s37, s36, 14
s_lshl_b32 s42, s36, 10
s_lshl_b32 s43, s36, 13
s_add_co_i32 s37, s37, s42
s_mul_i32 s1, s1, 6
s_add_co_i32 s42, s43, 0x197f0
s_sub_co_i32 s43, s41, s1
s_lshl_b32 s36, s36, 9
s_lshl_b32 s1, s43, 14
s_lshl_b32 s44, s43, 10
s_lshl_b32 s45, s43, 13
s_add_co_i32 s1, s1, s44
s_add_co_i32 s44, s45, 0x197f0
s_lshl1_add_u32 s1, s63, s1
s_lshl_b32 s43, s43, 9
s_add_co_i32 s42, s42, s36
s_add_co_i32 s44, s44, s43
v_add3_u32 v19, s37, v19, v21
v_nop
v_nop
v_nop
v_add3_u32 v96, s42, v20, v22
s_barrier_wait -1
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[12:19]
s_lshl1_add_u32 s1, s70, s44
s_add_nc_u64 s[2:3], s[28:29], s[4:5]
s_add_nc_u64 s[30:31], s[30:31], 0x100
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[20:27]
s_wait_tensorcnt 0xa
s_barrier_signal -1
s_add_co_i32 s41, s41, 1
s_add_nc_u64 s[28:29], s[28:29], 0x100
s_barrier_wait -1
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[20:23], v19
ds_load_b128 v[24:27], v19 offset:32
ds_load_b128 v[28:31], v96
ds_load_b128 v[32:35], v96 offset:32
ds_load_b128 v[36:39], v19 offset:8704
ds_load_b128 v[40:43], v19 offset:8736
ds_load_b128 v[44:47], v19 offset:64
ds_load_b128 v[48:51], v19 offset:96
ds_load_b128 v[52:55], v96 offset:64
ds_load_b128 v[56:59], v96 offset:96
ds_load_b128 v[60:63], v19 offset:128
ds_load_b128 v[64:67], v19 offset:160
ds_load_b128 v[68:71], v19 offset:192
ds_load_b128 v[72:75], v19 offset:224
ds_load_b128 v[76:79], v19 offset:8768
ds_load_b128 v[80:83], v19 offset:8800
ds_load_b128 v[84:87], v19 offset:8832
ds_load_b128 v[88:91], v19 offset:8864
ds_load_b128 v[92:95], v19 offset:8896
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[10:17], v[28:35], v[20:27], v[10:17]
s_wait_dscnt 0xd
v_wmma_f32_16x16x32_bf16 v[2:9], v[28:35], v[36:43], v[2:9]
s_wait_dscnt 0x9
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[52:59], v[44:51], v[10:17]
s_wait_dscnt 0x3
v_wmma_f32_16x16x32_bf16 v[2:9], v[52:59], v[76:83], v[2:9]
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[20:23], v96 offset:128
ds_load_b128 v[24:27], v96 offset:160
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[28:31], v96 offset:192
ds_load_b128 v[32:35], v96 offset:224
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[96:99], v19 offset:8928
s_wait_dscnt 0x3
v_wmma_f32_16x16x32_bf16 v[10:17], v[20:27], v[60:67], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[20:27], v[84:91], v[2:9]
s_wait_dscnt 0x1
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[28:35], v[68:75], v[10:17]
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[2:9], v[28:35], v[92:99], v[2:9]
.Lp0103_gluon_band_bb0_11:
s_mul_hi_u32 s0, s41, 0xaaaaaaab
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_lshr_b32 s0, s0, 2
s_mul_i32 s0, s0, 6
s_delay_alu instid0(SALU_CYCLE_1)
s_sub_co_i32 s71, s41, s0
.Lp0103_gluon_band_bb0_12:
s_barrier_signal -1
s_lshl_b32 s22, s33, 5
s_lshl_b32 s1, s40, 7
s_and_b32 s23, s22, 64
s_mov_b32 s16, 16
s_lshl_b32 s13, s71, 14
s_mov_b32 s19, 0
s_lshl_b32 s14, s71, 10
s_add_nc_u64 s[2:3], s[30:31], s[68:69]
s_mov_b32 s0, 1
s_mov_b32 s12, 0x7510000
s_sub_co_i32 s1, s10, s1
s_add_co_i32 s13, s13, s14
s_add_co_i32 s10, s1, 0x80
s_lshl1_add_u32 s1, s63, s13
s_max_i32 s66, s10, 0
s_lshl_b32 s24, s71, 13
s_lshr_b64 s[14:15], s[66:67], 16
s_lshl_b32 s13, s66, 16
s_and_b32 s15, s14, 0x7fff
s_lshr_b32 s14, s14, 16
s_lshl_b32 s27, s71, 9
s_or_b32 s14, s14, s35
s_mul_hi_u32 s30, s38, 0xaaaaaaab
s_sub_co_i32 s14, s14, s64
s_lshr_b64 s[20:21], s[10:11], 16
s_max_i32 s11, s14, 0
s_add_co_i32 s21, s24, 0x197f0
s_lshl_b32 s14, s11, 16
s_lshr_b32 s11, s11, 16
s_or_b32 s14, s14, s15
s_or_b32 s15, s11, 0x800000
s_add_co_i32 s21, s21, s27
s_lshr_b32 s11, s20, 16
s_and_b32 s10, s10, 0xffff
s_barrier_wait -1
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[12:19]
v_and_b32_e32 v0, 15, v0
s_wait_alu depctr_vm_vsrc(0)
v_and_or_b32 v19, s22, 32, v1
s_delay_alu instid0(VALU_DEP_1)
v_dual_lshlrev_b32 v20, 8, v0 :: v_dual_lshrrev_b32 v50, 1, v19
s_or_b32 s11, s11, s39
s_lshl_b32 s1, s20, 16
s_max_i32 s11, s11, 0
s_or_b32 s1, s1, s10
s_and_b32 s16, s11, 0x7fff0000
s_max_i32 s10, s1, 0
s_lshl1_add_u32 s1, s70, s21
s_lshr_b64 s[14:15], s[10:11], 16
s_add_nc_u64 s[2:3], s[28:29], s[4:5]
s_and_b32 s4, s14, 0x7fff
s_lshr_b32 s5, s14, 16
s_lshl_b32 s13, s10, 16
s_or_b32 s5, s5, s16
s_mov_b32 s16, 8
s_sub_co_i32 s5, s5, s61
s_mov_b32 s17, s25
s_max_i32 s5, s5, 0
s_mov_b32 s18, s26
s_lshl_b32 s10, s5, 16
s_lshr_b32 s5, s5, 16
s_or_b32 s14, s10, s4
s_or_b32 s15, s5, 0x800000
s_lshr_b32 s4, s30, 2
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[12:19]
v_or_b32_e32 v18, v18, v20
v_or_b32_e32 v19, s62, v50
s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)
v_lshrrev_b32_e32 v21, 4, v18
v_cmp_gt_i32_e32 vcc_lo, s9, v19
s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)
v_and_b32_e32 v19, 0x1f0, v21
v_add_nc_u32_e32 v114, v19, v18
s_wait_tensorcnt 0xa
s_barrier_signal -1
s_mul_i32 s4, s4, 6
s_lshl_b32 s5, s23, 6
s_sub_co_i32 s0, s38, s4
s_lshr_b32 s4, s23, 2
s_lshl_b32 s9, s0, 14
s_lshl_b32 s10, s0, 10
s_lshl_b32 s1, s0, 13
s_lshl_b32 s11, s0, 9
s_add_co_i32 s12, s1, 0x197f0
s_add_co_i32 s13, s38, 1
s_add_co_i32 s14, s38, 2
s_add_co_i32 s15, s38, 3
s_add_co_i32 s16, s38, 4
s_add_co_i32 s17, s38, 5
s_ashr_i32 s61, s60, 31
s_ashr_i32 s35, s34, 31
s_ashr_i32 s63, s62, 31
s_mul_hi_u32 s18, s13, 0xaaaaaaab
s_mul_hi_u32 s20, s14, 0xaaaaaaab
s_mul_hi_u32 s21, s15, 0xaaaaaaab
s_mul_hi_u32 s22, s16, 0xaaaaaaab
s_mul_hi_u32 s23, s17, 0xaaaaaaab
s_mul_u64 s[0:1], s[60:61], s[34:35]
s_lshl_b64 s[2:3], s[62:63], 1
s_lshr_b32 s18, s18, 2
s_lshr_b32 s20, s20, 2
s_lshr_b32 s21, s21, 2
s_lshr_b32 s22, s22, 2
s_lshr_b32 s23, s23, 2
s_mul_i32 s18, s18, 6
s_mul_i32 s20, s20, 6
s_mul_i32 s21, s21, 6
s_mul_i32 s22, s22, 6
s_mul_i32 s23, s23, 6
s_barrier_wait -1
v_or3_b32 v1, s5, v1, v20
v_add3_u32 v46, s12, s11, v114
s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)
v_dual_lshrrev_b32 v18, 4, v1 :: v_dual_bitop2_b32 v0, s4, v0 bitop3:0x54
v_mul_lo_u32 v19, s34, v0
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_2) | instid1(VALU_DEP_4)
v_and_b32_e32 v18, 0x1f0, v18
v_or_b32_e32 v51, 32, v0
v_or_b32_e32 v0, s60, v0
v_add_lshl_u32 v82, v19, v50, 1
s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)
v_add_nc_u32_e32 v1, v18, v1
v_mul_lo_u32 v52, s34, v51
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v46
ds_load_b128 v[22:25], v46 offset:32
ds_load_b128 v[26:29], v46 offset:64
ds_load_b128 v[30:33], v46 offset:96
ds_load_b128 v[34:37], v46 offset:128
ds_load_b128 v[38:41], v46 offset:160
ds_load_b128 v[42:45], v46 offset:192
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[46:49], v46 offset:224
s_lshl_b64 s[4:5], s[0:1], 1
s_sub_co_i32 s11, s13, s18
s_sub_co_i32 s12, s14, s20
s_sub_co_i32 s13, s15, s21
v_add3_u32 v110, s9, s10, v1
v_cmp_gt_i32_e64 s0, s8, v0
v_or_b32_e32 v0, s60, v51
v_add_lshl_u32 v83, v52, v50, 1
s_delay_alu instid0(VALU_DEP_2)
v_cmp_gt_i32_e64 s1, s8, v0
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[50:53], v110
ds_load_b128 v[54:57], v110 offset:32
ds_load_b128 v[58:61], v110 offset:8704
ds_load_b128 v[62:65], v110 offset:8736
ds_load_b128 v[66:69], v110 offset:64
ds_load_b128 v[70:73], v110 offset:96
ds_load_b128 v[74:77], v110 offset:128
ds_load_b128 v[78:81], v110 offset:160
s_and_b32 s0, s0, vcc_lo
s_sub_co_i32 s8, s16, s22
v_cndmask_b32_e64 v115, 0x80000000, v82, s0
s_and_b32 vcc_lo, s1, vcc_lo
s_sub_co_i32 s0, s17, s23
v_cndmask_b32_e32 v116, 0x80000000, v83, vcc_lo
s_lshl_b32 s1, s11, 14
s_lshl_b32 s9, s11, 10
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[82:85], v110 offset:192
ds_load_b128 v[86:89], v110 offset:224
ds_load_b128 v[90:93], v110 offset:8768
ds_load_b128 v[94:97], v110 offset:8800
ds_load_b128 v[98:101], v110 offset:8832
ds_load_b128 v[102:105], v110 offset:8864
ds_load_b128 v[106:109], v110 offset:8896
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[110:113], v110 offset:8928
v_add3_u32 v0, s1, s9, v1
s_lshl_b32 s1, s11, 13
s_lshl_b32 s9, s11, 9
s_add_co_i32 s1, s1, 0x197f0
s_lshl_b32 s10, s12, 14
v_add3_u32 v117, s1, s9, v114
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[10:17], v[18:25], v[50:57], v[10:17]
s_lshl_b32 s1, s12, 10
s_lshl_b32 s9, s12, 13
v_add3_u32 v118, s10, s1, v1
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[58:65], v[2:9]
s_add_co_i32 s1, s9, 0x197f0
s_lshl_b32 s9, s12, 9
s_lshl_b32 s10, s13, 14
v_add3_u32 v119, s1, s9, v114
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[10:17], v[26:33], v[66:73], v[10:17]
s_wait_dscnt 0x8
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_4) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[10:17], v[34:41], v[74:81], v[10:17]
s_lshl_b32 s1, s13, 10
s_lshl_b32 s9, s13, 13
v_add3_u32 v120, s10, s1, v1
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[10:17], v[42:49], v[82:89], v[10:17]
s_add_co_i32 s1, s9, 0x197f0
s_lshl_b32 s9, s13, 9
s_wait_tensorcnt 0x8
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[90:97], v[2:9]
s_lshl_b32 s10, s8, 14
v_add3_u32 v121, s1, s9, v114
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_4) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[98:105], v[2:9]
s_lshl_b32 s1, s8, 10
s_lshl_b32 s9, s8, 13
s_lshl_b32 s8, s8, 9
v_add3_u32 v122, s10, s1, v1
v_wmma_f32_16x16x32_bf16 v[2:9], v[42:49], v[106:113], v[2:9]
s_add_co_i32 s1, s9, 0x197f0
s_lshl_b32 s9, s0, 14
v_nop
v_nop
v_nop
v_nop
v_add3_u32 v106, s1, s8, v114
s_barrier_wait -1
s_lshl_b32 s1, s0, 10
s_wait_alu depctr_va_vdst(11)
ds_load_b128 v[18:21], v0
ds_load_b128 v[22:25], v0 offset:32
s_wait_alu depctr_va_vdst(5)
ds_load_b128 v[26:29], v117
ds_load_b128 v[30:33], v117 offset:32
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[34:37], v0 offset:8704
ds_load_b128 v[38:41], v0 offset:8736
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[42:45], v0 offset:64
ds_load_b128 v[46:49], v0 offset:96
ds_load_b128 v[50:53], v117 offset:64
ds_load_b128 v[54:57], v117 offset:96
ds_load_b128 v[58:61], v0 offset:128
ds_load_b128 v[62:65], v0 offset:160
ds_load_b128 v[66:69], v0 offset:192
ds_load_b128 v[70:73], v0 offset:224
ds_load_b128 v[74:77], v0 offset:8768
ds_load_b128 v[78:81], v0 offset:8800
v_add3_u32 v1, s9, s1, v1
s_lshl_b32 s1, s0, 13
s_lshl_b32 s8, s0, 9
s_add_co_i32 s9, s1, 0x197f0
s_add_nc_u64 s[0:1], s[6:7], s[4:5]
v_add3_u32 v107, s9, s8, v114
s_add_nc_u64 s[0:1], s[0:1], s[2:3]
s_mov_b32 s18, 0xffffff
s_or_b64 s[16:17], s[0:1], 0xfc00000000000000
ds_load_b128 v[82:85], v0 offset:8832
ds_load_b128 v[86:89], v0 offset:8864
ds_load_b128 v[90:93], v0 offset:8896
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[10:17], v[26:33], v[18:25], v[10:17]
ds_load_b128 v[94:97], v0 offset:8928
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v117 offset:128
ds_load_b128 v[22:25], v117 offset:160
ds_load_b128 v[98:101], v117 offset:192
ds_load_b128 v[102:105], v117 offset:224
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[34:41], v[2:9]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[10:17], v[50:57], v[42:49], v[10:17]
s_wait_dscnt 0x8
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[50:57], v[74:81], v[2:9]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[10:17], v[18:25], v[58:65], v[10:17]
s_wait_tensorcnt 0x6
s_wait_dscnt 0x0
s_barrier_signal -1
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[82:89], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[98:105], v[66:73], v[10:17]
s_delay_alu instid0(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[98:105], v[90:97], v[2:9]
s_barrier_wait -1
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[18:21], v118
ds_load_b128 v[22:25], v118 offset:32
ds_load_b128 v[26:29], v119
ds_load_b128 v[30:33], v119 offset:32
ds_load_b128 v[34:37], v118 offset:8704
ds_load_b128 v[38:41], v118 offset:8736
ds_load_b128 v[42:45], v118 offset:64
ds_load_b128 v[46:49], v118 offset:96
ds_load_b128 v[50:53], v119 offset:64
ds_load_b128 v[54:57], v119 offset:96
ds_load_b128 v[58:61], v118 offset:128
ds_load_b128 v[62:65], v118 offset:160
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[66:69], v118 offset:192
ds_load_b128 v[70:73], v118 offset:224
ds_load_b128 v[74:77], v118 offset:8768
ds_load_b128 v[78:81], v118 offset:8800
ds_load_b128 v[82:85], v118 offset:8832
ds_load_b128 v[86:89], v118 offset:8864
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[90:93], v118 offset:8896
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[10:17], v[26:33], v[18:25], v[10:17]
ds_load_b128 v[94:97], v118 offset:8928
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v119 offset:128
ds_load_b128 v[22:25], v119 offset:160
ds_load_b128 v[98:101], v119 offset:192
ds_load_b128 v[102:105], v119 offset:224
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[34:41], v[2:9]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[10:17], v[50:57], v[42:49], v[10:17]
s_wait_dscnt 0x8
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[50:57], v[74:81], v[2:9]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[10:17], v[18:25], v[58:65], v[10:17]
s_wait_tensorcnt 0x4
s_wait_dscnt 0x0
s_barrier_signal -1
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[82:89], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[98:105], v[66:73], v[10:17]
s_delay_alu instid0(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[98:105], v[90:97], v[2:9]
s_barrier_wait -1
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[18:21], v120
ds_load_b128 v[22:25], v120 offset:32
ds_load_b128 v[26:29], v121
ds_load_b128 v[30:33], v121 offset:32
ds_load_b128 v[34:37], v120 offset:8704
ds_load_b128 v[38:41], v120 offset:8736
ds_load_b128 v[42:45], v120 offset:64
ds_load_b128 v[46:49], v120 offset:96
ds_load_b128 v[50:53], v121 offset:64
ds_load_b128 v[54:57], v121 offset:96
ds_load_b128 v[58:61], v120 offset:128
ds_load_b128 v[62:65], v120 offset:160
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[66:69], v120 offset:192
ds_load_b128 v[70:73], v120 offset:224
ds_load_b128 v[74:77], v120 offset:8768
ds_load_b128 v[78:81], v120 offset:8800
ds_load_b128 v[82:85], v120 offset:8832
ds_load_b128 v[86:89], v120 offset:8864
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[90:93], v120 offset:8896
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[10:17], v[26:33], v[18:25], v[10:17]
ds_load_b128 v[94:97], v120 offset:8928
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v121 offset:128
ds_load_b128 v[22:25], v121 offset:160
ds_load_b128 v[98:101], v121 offset:192
ds_load_b128 v[102:105], v121 offset:224
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[34:41], v[2:9]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[10:17], v[50:57], v[42:49], v[10:17]
s_wait_dscnt 0x8
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[50:57], v[74:81], v[2:9]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[10:17], v[18:25], v[58:65], v[10:17]
s_wait_tensorcnt 0x2
s_wait_dscnt 0x0
s_barrier_signal -1
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[82:89], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[98:105], v[66:73], v[10:17]
s_delay_alu instid0(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[98:105], v[90:97], v[2:9]
s_barrier_wait -1
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[18:21], v122
ds_load_b128 v[22:25], v122 offset:32
ds_load_b128 v[26:29], v106
ds_load_b128 v[30:33], v106 offset:32
ds_load_b128 v[34:37], v122 offset:8704
ds_load_b128 v[38:41], v122 offset:8736
ds_load_b128 v[42:45], v122 offset:64
ds_load_b128 v[46:49], v122 offset:96
ds_load_b128 v[50:53], v106 offset:64
ds_load_b128 v[54:57], v106 offset:96
ds_load_b128 v[58:61], v122 offset:128
ds_load_b128 v[62:65], v122 offset:160
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[66:69], v122 offset:192
ds_load_b128 v[70:73], v122 offset:224
ds_load_b128 v[74:77], v122 offset:8768
ds_load_b128 v[78:81], v122 offset:8800
ds_load_b128 v[82:85], v122 offset:8832
ds_load_b128 v[86:89], v122 offset:8864
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[90:93], v122 offset:8896
ds_load_b128 v[94:97], v122 offset:8928
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[10:17], v[26:33], v[18:25], v[10:17]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v106 offset:128
ds_load_b128 v[22:25], v106 offset:160
ds_load_b128 v[98:101], v106 offset:192
ds_load_b128 v[102:105], v106 offset:224
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[34:41], v[2:9]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[10:17], v[50:57], v[42:49], v[10:17]
s_wait_dscnt 0x8
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[50:57], v[74:81], v[2:9]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[10:17], v[18:25], v[58:65], v[10:17]
s_wait_tensorcnt 0x0
s_wait_dscnt 0x0
s_barrier_signal -1
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[82:89], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[98:105], v[66:73], v[10:17]
s_delay_alu instid0(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[98:105], v[90:97], v[2:9]
s_barrier_wait -1
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[18:21], v107
ds_load_b128 v[22:25], v107 offset:32
ds_load_b128 v[26:29], v107 offset:64
ds_load_b128 v[30:33], v107 offset:96
ds_load_b128 v[34:37], v107 offset:128
ds_load_b128 v[38:41], v107 offset:160
ds_load_b128 v[42:45], v107 offset:192
ds_load_b128 v[46:49], v107 offset:224
ds_load_b128 v[50:53], v1
ds_load_b128 v[54:57], v1 offset:32
ds_load_b128 v[58:61], v1 offset:64
ds_load_b128 v[62:65], v1 offset:96
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[66:69], v1 offset:128
ds_load_b128 v[70:73], v1 offset:160
ds_load_b128 v[74:77], v1 offset:192
ds_load_b128 v[78:81], v1 offset:224
ds_load_b128 v[82:85], v1 offset:8704
ds_load_b128 v[86:89], v1 offset:8736
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[90:93], v1 offset:8768
ds_load_b128 v[94:97], v1 offset:8800
ds_load_b128 v[98:101], v1 offset:8832
ds_load_b128 v[102:105], v1 offset:8864
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[106:109], v1 offset:8896
ds_load_b128 v[110:113], v1 offset:8928
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[10:17], v[18:25], v[50:57], v[10:17]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[82:89], v[2:9]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[26:33], v[58:65], v[10:17]
s_wait_dscnt 0x4
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[90:97], v[2:9]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[34:41], v[66:73], v[10:17]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[98:105], v[2:9]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[42:49], v[74:81], v[10:17]
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[2:9], v[42:49], v[106:113], v[2:9]
v_nop
v_nop
v_nop
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v10, v10, v11
v_cvt_pk_bf16_f32 v11, v12, v13
v_cvt_pk_bf16_f32 v12, v14, v15
v_cvt_pk_bf16_f32 v13, v16, v17
v_cvt_pk_bf16_f32 v0, v2, v3
s_wait_alu depctr_vm_vsrc(0)
v_cvt_pk_bf16_f32 v1, v4, v5
v_cvt_pk_bf16_f32 v2, v6, v7
v_cvt_pk_bf16_f32 v3, v8, v9
s_wait_alu depctr_va_vdst(4)
buffer_store_b128 v[10:13], v115, s[16:19], null offen
s_wait_alu depctr_va_vdst(0)
buffer_store_b128 v[0:3], v116, s[16:19], null offen
s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
s_endpgm
"""
