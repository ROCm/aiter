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
s_mov_b32 s28, s13
s_mov_b32 s25, s12
s_add_co_i32 s0, s8, 31
s_bfe_u32 s29, ttmp8, 0x50019
s_ashr_i32 s1, s0, 31
s_abs_i32 s11, ttmp9
s_lshr_b32 s1, s1, 27
s_mov_b32 s19, 0
s_add_co_i32 s1, s0, s1
s_mov_b32 s0, 1
s_ashr_i32 s1, s1, 5
s_mov_b32 s16, 8
s_abs_i32 s13, s1
s_mov_b32 s12, 0x7910000
s_cvt_f32_u32 s14, s13
s_xor_b32 s15, ttmp9, s1
s_sub_co_i32 s18, 0, s13
s_ashr_i32 s15, s15, 31
v_s_rcp_f32 s14, s14
v_and_b32_e32 v1, 16, v0
s_delay_alu instid0(TRANS32_DEP_1)
s_mul_f32 s20, s14, 0x4f7ffffe
s_mov_b32 s14, s17
s_mov_b32 s45, s19
s_mov_b32 s24, 16
s_cvt_u32_f32 s21, s20
s_mov_b32 s22, s25
s_mov_b32 s41, s19
s_mov_b32 s20, s12
s_mul_i32 s18, s18, s21
s_mov_b32 s27, s19
s_mul_hi_u32 s18, s21, s18
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_add_co_i32 s21, s21, s18
s_mul_hi_u32 s18, s11, s21
s_delay_alu instid0(SALU_CYCLE_1) | instskip(SKIP_2) | instid1(SALU_CYCLE_1)
s_mul_i32 s21, s18, s13
s_add_co_i32 s23, s18, 1
s_sub_co_i32 s11, s11, s21
s_sub_co_i32 s21, s11, s13
s_cmp_ge_u32 s11, s13
s_cselect_b32 s18, s23, s18
s_cselect_b32 s11, s21, s11
s_add_co_i32 s21, s18, 1
s_cmp_ge_u32 s11, s13
s_cselect_b32 s11, s21, s18
s_ashr_i32 s13, s17, 31
s_max_i32 s38, s10, 0
s_and_b32 s21, s29, 3
s_xor_b32 s11, s11, s15
s_and_b32 s18, s13, 0xffff
s_sub_co_i32 s11, s11, s15
s_mov_b32 s15, s18
s_mul_i32 s1, s11, s1
s_lshl_b32 s31, s21, 3
s_sub_co_i32 s1, ttmp9, s1
s_mul_i32 s33, s21, 0x840
s_lshl_b32 s30, s1, 5
s_lshl1_add_u32 s1, s33, 0
s_mul_i32 s34, s30, s17
s_sub_co_i32 s13, s8, s30
s_ashr_i32 s35, s34, 31
s_max_i32 s39, s13, 0
s_lshl_b64 s[34:35], s[34:35], 1
s_lshr_b64 s[36:37], s[38:39], 16
s_add_nc_u64 s[42:43], s[2:3], s[34:35]
s_and_b32 s23, s36, 0x7fff
s_bitset1_b32 s43, 31
s_lshr_b32 s2, s36, 16
s_and_b32 s35, s39, 0x7fff0000
s_add_co_i32 s1, s1, 0x107f0
s_or_b32 s2, s2, s35
s_lshl_b32 s44, s21, 4
s_sub_co_i32 s2, s2, s31
s_mul_u64 s[36:37], s[14:15], s[44:45]
s_max_i32 s14, s2, 0
s_add_nc_u64 s[2:3], s[42:43], s[36:37]
s_lshl_b32 s13, s38, 16
s_lshl_b32 s15, s14, 16
s_lshr_b32 s26, s14, 16
s_or_b32 s14, s15, s23
s_or_b32 s15, s26, 0x1000000
s_ashr_i32 s23, s25, 31
tensor_load_to_lds s[0:3], s[12:19]
s_lshl_b32 s34, s11, 6
s_and_b32 s26, s23, 0xffff
s_mul_i32 s2, s34, s25
s_sub_co_i32 s11, s9, s34
s_ashr_i32 s3, s2, 31
s_mov_b32 s23, s26
s_lshl_b64 s[2:3], s[2:3], 1
s_max_i32 s47, s11, 0
s_add_nc_u64 s[50:51], s[4:5], s[2:3]
s_mov_b32 s46, s38
s_bitset1_b32 s51, 31
s_lshr_b64 s[2:3], s[46:47], 16
s_and_b32 s1, s47, 0x7fff0000
s_and_b32 s38, s2, 0x7fff
s_lshr_b32 s2, s2, 16
s_mul_i32 s45, s21, 0x1080
s_or_b32 s2, s2, s1
s_lshl1_add_u32 s1, s45, 0
s_sub_co_i32 s2, s2, s44
s_lshl_b32 s40, s21, 5
s_max_i32 s21, s2, 0
s_mul_u64 s[4:5], s[22:23], s[40:41]
s_lshl_b32 s22, s21, 16
s_add_nc_u64 s[2:3], s[50:51], s[4:5]
s_or_b32 s22, s22, s38
s_lshr_b32 s23, s21, 16
s_mov_b32 s21, s13
s_bitset1_b32 s23, 24
s_add_co_i32 s38, s10, 0xff
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[20:27]
s_ashr_i32 s1, s38, 31
s_add_nc_u64 s[48:49], s[42:43], 0x200
s_lshr_b32 s1, s1, 24
s_add_nc_u64 s[46:47], s[50:51], 0x200
s_add_co_i32 s1, s38, s1
s_cmp_gt_i32 s38, 0x2ff
s_cbranch_scc1 .Lp0103_gluon_M256_bb0_2
v_and_b32_e32 v18, 16, v0
s_lshl_b32 s3, s29, 13
s_mov_b32 s2, 0
v_bitop3_b32 v58, v0, 0x2010, s3 bitop3:0xc8
s_branch .Lp0103_gluon_M256_bb0_3
.Lp0103_gluon_M256_bb0_2:
s_mov_b32 s2, -1
.Lp0103_gluon_M256_bb0_3:
s_and_b32 s50, s11, 0xffff0000
s_ashr_i32 s38, s1, 8
s_and_b32 s1, s2, exec_lo
s_cselect_b32 s1, 1, 0
v_mov_b32_e32 v17, 0
s_cmp_lg_u32 s1, 1
s_cbranch_scc1 .Lp0103_gluon_M256_bb0_7
v_lshlrev_b32_e32 v3, 9, v0
v_lshl_or_b32 v18, s29, 12, v0
v_mov_b32_e32 v2, 0
s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_2)
v_and_b32_e32 v19, 0x1e00, v3
v_dual_mov_b32 v3, v2 :: v_dual_mov_b32 v4, v2
v_mov_b32_e32 v5, v2
s_lshl_b32 s1, s29, 13
s_lshr_b64 s[2:3], s[10:11], 16
s_mov_b32 s27, 0
s_lshl_b32 s21, s10, 16
s_mov_b32 s20, 0x7910000
s_max_i32 s40, s38, 3
s_lshr_b32 s3, s2, 16
s_lshl_b32 s2, s2, 16
s_add_co_i32 s41, s40, -2
s_mov_b32 s42, s27
s_or_b32 s3, s3, s50
v_bitop3_b32 v58, v0, 0x2010, s1 bitop3:0xc8
v_dual_mov_b32 v6, v2 :: v_dual_mov_b32 v7, v2
v_dual_mov_b32 v8, v2 :: v_dual_mov_b32 v9, v2
v_dual_mov_b32 v10, v2 :: v_dual_mov_b32 v11, v2
v_dual_mov_b32 v12, v2 :: v_dual_mov_b32 v13, v2
s_max_i32 s3, s3, 0
v_mov_b32_e32 v14, v2
s_lshr_b64 s[22:23], s[2:3], 16
s_and_b32 s1, s3, 0x7fff0000
s_and_b32 s2, s22, 0x7fff
s_lshr_b32 s3, s22, 16
v_mov_b32_e32 v15, v2
s_or_b32 s3, s3, s1
v_mov_b32_e32 v16, v2
s_sub_co_i32 s1, s3, s44
v_mov_b32_e32 v17, v2
s_max_i32 s1, s1, 0
v_and_or_b32 v59, 0x2010, v18, v19
s_lshl_b32 s3, s1, 16
v_or_b32_e32 v60, v58, v19
s_lshr_b32 s1, s1, 16
s_or_b32 s22, s3, s2
v_lshrrev_b32_e32 v61, 5, v59
s_or_b32 s23, s1, 0x1000000
v_lshrrev_b32_e32 v62, 5, v60
.Lp0103_gluon_M256_bb0_5:
s_barrier_signal -1
s_add_nc_u64 s[2:3], s[48:49], s[36:37]
s_mov_b32 s1, s42
s_add_nc_u64 s[48:49], s[48:49], 0x200
s_add_co_i32 s42, s42, 1
s_and_b32 s43, s1, 1
s_and_b32 s51, s42, 1
s_lshl_b32 s52, s43, 14
s_lshl_b32 s1, s51, 14
s_lshl_b32 s53, s51, 9
s_add_co_i32 s1, s1, 0x107f0
s_lshl_b32 s54, s43, 9
s_add_co_i32 s1, s1, s53
s_lshl_b32 s53, s51, 15
s_lshl1_add_u32 s1, s33, s1
s_lshl_b32 s51, s51, 10
s_add_co_i32 s52, s52, 0x107f0
s_add_co_i32 s53, s53, s51
s_add_co_i32 s52, s52, s54
s_lshl_b32 s51, s43, 15
s_wait_alu depctr_vm_vsrc(6)
v_nop
v_nop
v_nop
v_nop
v_add3_u32 v30, s52, v59, v61
s_lshl_b32 s43, s43, 10
s_delay_alu instid0(SALU_CYCLE_1)
s_add_co_i32 s51, s51, s43
s_wait_alu depctr_vm_vsrc(0)
v_add3_u32 v63, s51, v60, v62
s_barrier_wait -1
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[12:19]
s_add_nc_u64 s[2:3], s[46:47], s[4:5]
s_lshl1_add_u32 s1, s45, s53
s_add_nc_u64 s[46:47], s[46:47], 0x200
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[20:27]
s_wait_tensorcnt 0x2
s_barrier_signal -1
s_cmp_lg_u32 s41, s42
s_barrier_wait -1
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[22:25], v30
ds_load_b128 v[26:29], v30 offset:32
ds_load_b128 v[64:67], v63
ds_load_b128 v[68:71], v63 offset:32
ds_load_b128 v[72:75], v63 offset:16896
ds_load_b128 v[76:79], v63 offset:16928
ds_load_b128 v[80:83], v30 offset:64
ds_load_b128 v[84:87], v30 offset:96
ds_load_b128 v[88:91], v63 offset:64
ds_load_b128 v[92:95], v63 offset:96
ds_load_b128 v[96:99], v30 offset:128
ds_load_b128 v[100:103], v30 offset:160
ds_load_b128 v[50:53], v30 offset:192
ds_load_b128 v[54:57], v30 offset:224
ds_load_b128 v[42:45], v30 offset:256
ds_load_b128 v[46:49], v30 offset:288
ds_load_b128 v[34:37], v30 offset:320
ds_load_b128 v[38:41], v30 offset:352
ds_load_b128 v[18:21], v30 offset:384
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[64:71], v[22:29], v[2:9]
s_wait_dscnt 0xd
v_wmma_f32_16x16x32_bf16 v[10:17], v[72:79], v[22:29], v[10:17]
s_wait_dscnt 0x9
s_delay_alu instid0(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[88:95], v[80:87], v[2:9]
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[104:107], v63 offset:16960
ds_load_b128 v[108:111], v63 offset:16992
ds_load_b128 v[64:67], v63 offset:128
ds_load_b128 v[68:71], v63 offset:160
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[72:75], v63 offset:17024
ds_load_b128 v[76:79], v63 offset:17056
ds_load_b128 v[22:25], v30 offset:416
ds_load_b128 v[26:29], v30 offset:448
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[30:33], v30 offset:480
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[88:91], v63 offset:192
ds_load_b128 v[92:95], v63 offset:224
ds_load_b128 v[112:115], v63 offset:256
ds_load_b128 v[116:119], v63 offset:288
ds_load_b128 v[120:123], v63 offset:320
ds_load_b128 v[124:127], v63 offset:352
ds_load_b128 v[128:131], v63 offset:384
ds_load_b128 v[132:135], v63 offset:416
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[10:17], v[104:111], v[80:87], v[10:17]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[80:83], v63 offset:448
ds_load_b128 v[84:87], v63 offset:480
ds_load_b128 v[104:107], v63 offset:17088
ds_load_b128 v[108:111], v63 offset:17120
ds_load_b128 v[136:139], v63 offset:17152
ds_load_b128 v[140:143], v63 offset:17184
ds_load_b128 v[144:147], v63 offset:17216
s_wait_dscnt 0x14
v_wmma_f32_16x16x32_bf16 v[2:9], v[64:71], v[96:103], v[2:9]
ds_load_b128 v[148:151], v63 offset:17248
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[64:67], v63 offset:17280
ds_load_b128 v[68:71], v63 offset:17312
ds_load_b128 v[152:155], v63 offset:17344
ds_load_b128 v[156:159], v63 offset:17376
s_wait_dscnt 0x17
v_wmma_f32_16x16x32_bf16 v[10:17], v[72:79], v[96:103], v[10:17]
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[88:95], v[50:57], v[2:9]
s_wait_dscnt 0x10
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[112:119], v[42:49], v[2:9]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[120:127], v[34:41], v[2:9]
s_wait_dscnt 0xc
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[128:135], v[18:25], v[2:9]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[2:9], v[80:87], v[26:33], v[2:9]
s_wait_dscnt 0x8
v_wmma_f32_16x16x32_bf16 v[10:17], v[104:111], v[50:57], v[10:17]
s_wait_dscnt 0x6
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[10:17], v[136:143], v[42:49], v[10:17]
s_wait_dscnt 0x4
v_wmma_f32_16x16x32_bf16 v[10:17], v[144:151], v[34:41], v[10:17]
s_wait_dscnt 0x2
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[10:17], v[64:71], v[18:25], v[10:17]
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[10:17], v[152:159], v[26:33], v[10:17]
s_cbranch_scc1 .Lp0103_gluon_M256_bb0_5
s_and_not1_b32 s0, 1, s42
s_and_b32 s19, s40, 1
s_branch .Lp0103_gluon_M256_bb0_8
.Lp0103_gluon_M256_bb0_7:
s_delay_alu instid0(VALU_DEP_1)
v_dual_mov_b32 v16, v17 :: v_dual_mov_b32 v15, v17
v_dual_mov_b32 v14, v17 :: v_dual_mov_b32 v13, v17
v_dual_mov_b32 v12, v17 :: v_dual_mov_b32 v11, v17
v_dual_mov_b32 v10, v17 :: v_dual_mov_b32 v9, v17
v_dual_mov_b32 v8, v17 :: v_dual_mov_b32 v7, v17
v_dual_mov_b32 v6, v17 :: v_dual_mov_b32 v5, v17
v_dual_mov_b32 v4, v17 :: v_dual_mov_b32 v3, v17
v_dual_mov_b32 v2, v17 :: v_dual_mov_b32 v1, v18
.Lp0103_gluon_M256_bb0_8:
s_barrier_signal -1
s_lshl_b32 s1, s29, 5
s_mov_b32 s40, 8
s_and_b32 s16, s1, 64
s_lshl_b32 s2, s38, 8
s_lshl_b32 s3, s0, 14
s_mov_b32 s43, 0
s_lshl_b32 s13, s0, 9
s_add_nc_u64 s[14:15], s[48:49], s[36:37]
s_mov_b32 s12, 1
s_mov_b32 s36, 0x7910000
s_mov_b32 s41, s17
s_mov_b32 s42, s18
s_sub_co_i32 s2, s10, s2
s_add_co_i32 s3, s3, 0x107f0
s_add_co_i32 s10, s2, 0x100
s_add_co_i32 s3, s3, s13
s_max_i32 s38, s10, 0
s_lshl1_add_u32 s13, s33, s3
s_lshr_b64 s[2:3], s[38:39], 16
s_lshl_b32 s37, s38, 16
s_and_b32 s3, s2, 0x7fff
s_lshr_b32 s2, s2, 16
s_mov_b32 s17, 16
s_or_b32 s2, s2, s35
s_lshl_b32 s18, s0, 15
s_sub_co_i32 s2, s2, s31
s_lshl_b32 s20, s0, 10
s_max_i32 s0, s2, 0
s_lshl_b32 s21, s19, 14
s_lshl_b32 s2, s0, 16
s_lshr_b32 s0, s0, 16
s_or_b32 s38, s2, s3
s_or_b32 s39, s0, 0x1000000
s_lshl_b32 s22, s19, 9
s_barrier_wait -1
s_wait_tensorcnt 0xa
tensor_load_to_lds s[12:15], s[36:43]
v_and_b32_e32 v0, 15, v0
v_and_or_b32 v170, s1, 32, v1
s_delay_alu instid0(VALU_DEP_1)
v_dual_lshlrev_b32 v171, 9, v0 :: v_dual_lshrrev_b32 v170, 1, v170
s_lshr_b64 s[0:1], s[10:11], 16
s_add_co_i32 s18, s18, s20
s_lshr_b32 s1, s0, 16
s_and_b32 s2, s10, 0xffff
s_or_b32 s1, s1, s50
s_lshl_b32 s0, s0, 16
s_max_i32 s3, s1, 0
v_or_b32_e32 v172, v58, v171
s_or_b32 s1, s0, s2
v_or_b32_e32 v173, s34, v170
s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)
v_dual_lshrrev_b32 v175, 5, v172 :: v_dual_bitop2_b32 v174, 32, v170 bitop3:0x54
v_cmp_gt_i32_e32 vcc_lo, s9, v173
s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)
v_dual_add_nc_u32 v172, v175, v172 :: v_dual_bitop2_b32 v173, s34, v174 bitop3:0x54
v_cmp_gt_i32_e64 s0, s9, v173
s_max_i32 s2, s1, 0
s_and_b32 s1, s3, 0x7fff0000
s_lshr_b64 s[10:11], s[2:3], 16
s_lshl1_add_u32 s13, s45, s18
s_and_b32 s3, s10, 0x7fff
s_lshr_b32 s9, s10, 16
s_add_nc_u64 s[14:15], s[46:47], s[4:5]
s_or_b32 s9, s9, s1
s_lshl_b32 s37, s2, 16
s_sub_co_i32 s1, s9, s44
s_mov_b32 s40, s17
s_max_i32 s1, s1, 0
s_mov_b32 s41, s25
s_lshl_b32 s2, s1, 16
s_lshr_b32 s1, s1, 16
s_or_b32 s38, s2, s3
s_or_b32 s39, s1, 0x1000000
s_mov_b32 s42, s26
s_add_co_i32 s1, s21, 0x107f0
s_wait_tensorcnt 0xa
tensor_load_to_lds s[12:15], s[36:43]
s_wait_tensorcnt 0x2
s_barrier_signal -1
s_lshl_b32 s2, s16, 7
s_lshl_b32 s3, s19, 15
v_or3_b32 v1, s2, v1, v171
s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)
v_lshrrev_b32_e32 v171, 5, v1
s_lshl_b32 s2, s19, 10
v_add_nc_u32_e32 v186, v171, v1
v_add3_u32 v171, s3, s2, v172
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_3) | instid1(VALU_DEP_1)
v_add3_u32 v22, s1, s22, v186
s_lshr_b32 s1, s16, 2
s_xor_b32 s2, s19, 1
v_or_b32_e32 v0, s1, v0
v_mul_lo_u32 v1, s28, v0
v_or_b32_e32 v0, s30, v0
s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)
v_add_lshl_u32 v194, v1, v170, 1
v_cmp_gt_i32_e64 s1, s8, v0
v_add_lshl_u32 v0, v1, v174, 1
s_barrier_wait -1
s_and_b32 vcc_lo, s1, vcc_lo
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v22
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[30:33], v22 offset:32
ds_load_b128 v[34:37], v171
ds_load_b128 v[38:41], v171 offset:32
ds_load_b128 v[42:45], v171 offset:16896
ds_load_b128 v[46:49], v171 offset:16928
ds_load_b128 v[50:53], v22 offset:64
ds_load_b128 v[54:57], v22 offset:96
ds_load_b128 v[58:61], v171 offset:64
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[62:65], v171 offset:96
ds_load_b128 v[66:69], v22 offset:128
ds_load_b128 v[70:73], v22 offset:160
ds_load_b128 v[74:77], v22 offset:192
ds_load_b128 v[78:81], v22 offset:224
ds_load_b128 v[82:85], v22 offset:256
ds_load_b128 v[86:89], v22 offset:288
v_cndmask_b32_e32 v1, 0x80000000, v194, vcc_lo
s_and_b32 vcc_lo, s1, s0
s_lshl_b32 s0, s2, 14
v_cndmask_b32_e32 v0, 0x80000000, v0, vcc_lo
s_add_co_i32 s0, s0, 0x107f0
s_lshl_b32 s1, s2, 9
s_lshl_b32 s3, s2, 15
v_add3_u32 v186, s0, s1, v186
s_lshl_b32 s0, s2, 10
s_ashr_i32 s31, s30, 31
v_add3_u32 v190, s3, s0, v172
s_ashr_i32 s29, s28, 31
ds_load_b128 v[90:93], v22 offset:320
ds_load_b128 v[94:97], v22 offset:352
ds_load_b128 v[98:101], v22 offset:384
ds_load_b128 v[102:105], v22 offset:416
ds_load_b128 v[18:21], v22 offset:448
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[22:25], v22 offset:480
ds_load_b128 v[106:109], v171 offset:128
ds_load_b128 v[110:113], v171 offset:160
ds_load_b128 v[114:117], v171 offset:192
ds_load_b128 v[118:121], v171 offset:224
ds_load_b128 v[122:125], v171 offset:256
ds_load_b128 v[126:129], v171 offset:288
ds_load_b128 v[130:133], v171 offset:320
ds_load_b128 v[134:137], v171 offset:352
ds_load_b128 v[138:141], v171 offset:384
ds_load_b128 v[142:145], v171 offset:416
s_wait_dscnt 0x1c
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[26:33], v[2:9]
s_ashr_i32 s35, s34, 31
s_mul_u64 s[0:1], s[30:31], s[28:29]
s_lshl_b64 s[2:3], s[34:35], 1
s_mov_b32 s42, 0xffffff
s_lshl_b64 s[0:1], s[0:1], 1
s_wait_dscnt 0x1a
v_wmma_f32_16x16x32_bf16 v[10:17], v[42:49], v[26:33], v[10:17]
s_add_nc_u64 s[0:1], s[6:7], s[0:1]
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_add_nc_u64 s[0:1], s[0:1], s[2:3]
s_or_b64 s[40:41], s[0:1], 0xfc00000000000000
s_wait_dscnt 0x16
v_wmma_f32_16x16x32_bf16 v[2:9], v[58:65], v[50:57], v[2:9]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[26:29], v171 offset:16960
ds_load_b128 v[30:33], v171 offset:16992
ds_load_b128 v[42:45], v171 offset:17024
ds_load_b128 v[46:49], v171 offset:17056
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[58:61], v171 offset:448
ds_load_b128 v[62:65], v171 offset:480
ds_load_b128 v[146:149], v171 offset:17088
ds_load_b128 v[150:153], v171 offset:17120
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[106:113], v[66:73], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[106:109], v171 offset:17152
ds_load_b128 v[110:113], v171 offset:17184
ds_load_b128 v[154:157], v171 offset:17216
ds_load_b128 v[158:161], v171 offset:17248
ds_load_b128 v[162:165], v171 offset:17280
ds_load_b128 v[166:169], v171 offset:17312
ds_load_b128 v[34:37], v171 offset:17344
s_wait_dscnt 0x15
v_wmma_f32_16x16x32_bf16 v[2:9], v[114:121], v[74:81], v[2:9]
ds_load_b128 v[38:41], v171 offset:17376
s_wait_dscnt 0x14
v_wmma_f32_16x16x32_bf16 v[2:9], v[122:129], v[82:89], v[2:9]
s_wait_dscnt 0x12
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_3) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[90:97], v[2:9]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[10:17], v[26:33], v[50:57], v[10:17]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[10:17], v[42:49], v[66:73], v[10:17]
s_wait_dscnt 0x8
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_2) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[146:153], v[74:81], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[138:145], v[98:105], v[2:9]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[10:17], v[106:113], v[82:89], v[10:17]
s_wait_tensorcnt 0x0
s_wait_dscnt 0x0
s_barrier_signal -1
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_2) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[154:161], v[90:97], v[10:17]
v_wmma_f32_16x16x32_bf16 v[10:17], v[162:169], v[98:105], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[58:65], v[18:25], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[34:41], v[18:25], v[10:17]
s_barrier_wait -1
ds_load_b128 v[170:173], v186
ds_load_b128 v[174:177], v186 offset:32
ds_load_b128 v[178:181], v186 offset:64
ds_load_b128 v[182:185], v186 offset:96
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v186 offset:128
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[22:25], v186 offset:160
ds_load_b128 v[34:37], v186 offset:192
ds_load_b128 v[38:41], v186 offset:224
ds_load_b128 v[42:45], v186 offset:256
ds_load_b128 v[46:49], v186 offset:288
ds_load_b128 v[50:53], v186 offset:320
ds_load_b128 v[54:57], v186 offset:352
ds_load_b128 v[58:61], v186 offset:384
ds_load_b128 v[62:65], v186 offset:416
ds_load_b128 v[26:29], v186 offset:448
ds_load_b128 v[30:33], v186 offset:480
ds_load_b128 v[66:69], v190
ds_load_b128 v[70:73], v190 offset:32
ds_load_b128 v[74:77], v190 offset:64
ds_load_b128 v[78:81], v190 offset:96
ds_load_b128 v[82:85], v190 offset:128
ds_load_b128 v[86:89], v190 offset:160
ds_load_b128 v[90:93], v190 offset:192
ds_load_b128 v[94:97], v190 offset:224
ds_load_b128 v[98:101], v190 offset:256
ds_load_b128 v[102:105], v190 offset:288
ds_load_b128 v[106:109], v190 offset:320
ds_load_b128 v[110:113], v190 offset:352
ds_load_b128 v[114:117], v190 offset:384
ds_load_b128 v[118:121], v190 offset:416
ds_load_b128 v[122:125], v190 offset:448
ds_load_b128 v[126:129], v190 offset:480
ds_load_b128 v[130:133], v190 offset:16896
ds_load_b128 v[134:137], v190 offset:16928
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[66:73], v[170:177], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[66:69], v190 offset:16960
ds_load_b128 v[70:73], v190 offset:16992
ds_load_b128 v[138:141], v190 offset:17024
ds_load_b128 v[142:145], v190 offset:17056
ds_load_b128 v[146:149], v190 offset:17088
ds_load_b128 v[150:153], v190 offset:17120
ds_load_b128 v[154:157], v190 offset:17152
s_wait_dscnt 0x15
v_wmma_f32_16x16x32_bf16 v[2:9], v[74:81], v[178:185], v[2:9]
ds_load_b128 v[158:161], v190 offset:17184
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[74:77], v190 offset:17216
ds_load_b128 v[78:81], v190 offset:17248
ds_load_b128 v[162:165], v190 offset:17280
ds_load_b128 v[166:169], v190 offset:17312
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[186:189], v190 offset:17344
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[190:193], v190 offset:17376
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[10:17], v[130:137], v[170:177], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[82:89], v[18:25], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[90:97], v[34:41], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[98:105], v[42:49], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[106:113], v[50:57], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[114:121], v[58:65], v[2:9]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[10:17], v[66:73], v[178:185], v[10:17]
s_wait_dscnt 0xa
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[10:17], v[138:145], v[18:25], v[10:17]
s_wait_dscnt 0x8
v_wmma_f32_16x16x32_bf16 v[10:17], v[146:153], v[34:41], v[10:17]
s_wait_dscnt 0x6
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[10:17], v[154:161], v[42:49], v[10:17]
s_wait_dscnt 0x4
v_wmma_f32_16x16x32_bf16 v[10:17], v[74:81], v[50:57], v[10:17]
s_wait_dscnt 0x2
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_2) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[162:169], v[58:65], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[122:129], v[26:33], v[2:9]
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[10:17], v[186:193], v[26:33], v[10:17]
v_nop
v_nop
v_nop
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v2, v2, v3
v_cvt_pk_bf16_f32 v3, v4, v5
v_cvt_pk_bf16_f32 v4, v6, v7
v_cvt_pk_bf16_f32 v5, v8, v9
v_cvt_pk_bf16_f32 v6, v10, v11
v_cvt_pk_bf16_f32 v7, v12, v13
v_cvt_pk_bf16_f32 v8, v14, v15
v_cvt_pk_bf16_f32 v9, v16, v17
s_wait_alu depctr_va_vdst(4)
buffer_store_b128 v[2:5], v1, s[40:43], null offen
s_wait_alu depctr_va_vdst(0)
buffer_store_b128 v[6:9], v0, s[40:43], null offen
s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
s_endpgm
"""
