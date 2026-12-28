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
s_mov_b32 s39, s19
s_mov_b32 s63, 4
s_cvt_u32_f32 s21, s20
s_mov_b32 s24, 8
s_mov_b32 s22, s25
s_mov_b32 s57, s19
s_mul_i32 s18, s18, s21
s_mov_b32 s44, s0
s_mul_hi_u32 s18, s21, s18
s_mov_b32 s20, s12
s_add_co_i32 s21, s21, s18
s_mov_b32 s27, s19
s_mul_hi_u32 s18, s11, s21
s_mov_b32 s48, s0
s_mul_i32 s21, s18, s13
s_add_co_i32 s23, s18, 1
s_sub_co_i32 s11, s11, s21
s_mov_b32 s40, s0
s_sub_co_i32 s21, s11, s13
s_cmp_ge_u32 s11, s13
s_mov_b32 s36, s0
s_cselect_b32 s18, s23, s18
s_cselect_b32 s11, s21, s11
s_add_co_i32 s21, s18, 1
s_cmp_ge_u32 s11, s13
s_mov_b32 s28, s0
s_cselect_b32 s11, s21, s18
s_ashr_i32 s13, s17, 31
s_max_i32 s58, s10, 0
s_and_b32 s62, s33, 3
s_xor_b32 s11, s11, s15
s_and_b32 s18, s13, 0xffff
s_sub_co_i32 s11, s11, s15
s_mov_b32 s15, s18
s_mul_i32 s1, s11, s1
s_lshl_b32 s56, s62, 4
s_sub_co_i32 s1, ttmp9, s1
s_mul_i32 s35, s62, 0x1080
s_lshl_b32 s52, s1, 6
s_lshl1_add_u32 s1, s35, 0
s_mul_i32 s30, s52, s17
s_sub_co_i32 s13, s8, s52
s_ashr_i32 s31, s30, 31
s_max_i32 s59, s13, 0
s_lshl_b64 s[30:31], s[30:31], 1
s_lshr_b64 s[42:43], s[58:59], 16
s_add_nc_u64 s[30:31], s[2:3], s[30:31]
s_and_b32 s21, s42, 0x7fff
s_bitset1_b32 s31, 31
s_lshr_b32 s2, s42, 16
s_and_b32 s53, s59, 0x7fff0000
s_lshl_b32 s38, s62, 5
s_or_b32 s2, s2, s53
s_mul_u64 s[60:61], s[14:15], s[38:39]
s_sub_co_i32 s13, s2, s56
s_add_nc_u64 s[2:3], s[30:31], s[60:61]
s_max_i32 s14, s13, 0
s_lshl_b32 s13, s58, 16
s_lshl_b32 s15, s14, 16
s_lshr_b32 s23, s14, 16
s_or_b32 s14, s15, s21
s_or_b32 s15, s23, 0x1000000
s_ashr_i32 s21, s25, 31
tensor_load_to_lds s[0:3], s[12:19]
s_lshl_b32 s54, s11, 5
s_and_b32 s26, s21, 0xffff
s_mul_i32 s2, s54, s25
s_sub_co_i32 s11, s9, s54
s_ashr_i32 s3, s2, 31
s_mov_b32 s23, s26
s_lshl_b64 s[2:3], s[2:3], 1
s_max_i32 s39, s11, 0
s_add_nc_u64 s[2:3], s[4:5], s[2:3]
s_mov_b32 s38, s58
s_bitset1_b32 s3, 31
s_lshr_b64 s[4:5], s[38:39], 16
s_and_b32 s5, s39, 0x7fff0000
s_and_b32 s21, s4, 0x7fff
s_lshr_b32 s4, s4, 16
s_lshl_b32 s55, s62, 3
s_or_b32 s4, s4, s5
s_mulk_i32 s62, 0x840
s_sub_co_i32 s4, s4, s55
s_lshl1_add_u32 s58, s62, 0
s_max_i32 s29, s4, 0
s_add_co_i32 s45, s58, 0x293f0
s_mul_u64 s[4:5], s[22:23], s[56:57]
s_lshl_b32 s22, s29, 16
s_add_nc_u64 s[46:47], s[2:3], s[4:5]
s_or_b32 s22, s22, s21
s_lshr_b32 s23, s29, 16
s_mov_b32 s21, s13
s_bitset1_b32 s23, 24
s_add_co_i32 s57, s10, 0xff
s_wait_tensorcnt 0xa
tensor_load_to_lds s[44:47], s[20:27]
s_add_nc_u64 s[30:31], s[30:31], 0x200
s_add_co_i32 s49, s1, 0x8400
s_add_nc_u64 s[50:51], s[30:31], s[60:61]
s_ashr_i32 s29, s57, 31
s_wait_tensorcnt 0xa
tensor_load_to_lds s[48:51], s[12:19]
s_add_nc_u64 s[2:3], s[2:3], 0x200
s_add_co_i32 s41, s58, 0x2d5f0
s_add_nc_u64 s[42:43], s[2:3], s[4:5]
s_lshr_b32 s44, s29, 24
s_wait_tensorcnt 0xa
tensor_load_to_lds s[40:43], s[20:27]
s_add_co_i32 s37, s1, 0x10800
s_add_nc_u64 s[30:31], s[30:31], 0x200
s_add_co_i32 s29, s58, 0x317f0
s_add_nc_u64 s[38:39], s[30:31], s[60:61]
s_add_co_i32 s40, s57, s44
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[12:19]
s_add_nc_u64 s[2:3], s[2:3], 0x200
s_add_nc_u64 s[36:37], s[30:31], 0x200
s_add_nc_u64 s[30:31], s[2:3], s[4:5]
s_add_nc_u64 s[38:39], s[2:3], 0x200
s_wait_tensorcnt 0xa
tensor_load_to_lds s[28:31], s[20:27]
s_add_co_i32 s1, s1, 0x18c00
s_add_nc_u64 s[2:3], s[36:37], s[60:61]
s_add_nc_u64 s[28:29], s[38:39], 0x200
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[12:19]
s_add_co_i32 s1, s58, 0x359f0
s_add_nc_u64 s[2:3], s[38:39], s[4:5]
s_add_nc_u64 s[30:31], s[36:37], 0x200
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[20:27]
s_cmp_gt_i32 s57, 0x5ff
s_cbranch_scc1 .Lp0103_gluon_band_bb0_2
v_and_b32_e32 v19, 16, v0
s_lshl_b32 s1, s33, 13
s_mov_b32 s0, 0
v_bitop3_b32 v18, v0, 0x2010, s1 bitop3:0xc8
s_branch .Lp0103_gluon_band_bb0_3
.Lp0103_gluon_band_bb0_2:
s_mov_b32 s0, -1
.Lp0103_gluon_band_bb0_3:
s_and_b32 s37, s11, 0xffff0000
s_ashr_i32 s38, s40, 8
s_and_b32 s0, s0, exec_lo
s_cselect_b32 s0, 1, 0
v_mov_b32_e32 v17, 0
s_cmp_lg_u32 s0, 1
s_cbranch_scc1 .Lp0103_gluon_band_bb0_7
v_lshlrev_b32_e32 v3, 9, v0
v_lshl_or_b32 v19, s33, 12, v0
v_mov_b32_e32 v2, 0
s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_2)
v_and_b32_e32 v20, 0x1e00, v3
v_dual_mov_b32 v3, v2 :: v_dual_mov_b32 v4, v2
v_mov_b32_e32 v5, v2
s_lshl_b32 s1, s33, 13
s_lshr_b64 s[2:3], s[10:11], 16
s_mov_b32 s27, 0
s_lshl_b32 s21, s10, 16
s_mov_b32 s20, 0x7910000
s_max_i32 s3, s38, 6
s_mov_b32 s39, 4
s_mov_b32 s0, 1
s_lshr_b32 s22, s2, 16
s_lshl_b32 s2, s2, 16
s_add_co_i32 s36, s3, -5
s_mov_b32 s40, s27
s_or_b32 s22, s22, s37
v_bitop3_b32 v18, v0, 0x2010, s1 bitop3:0xc8
v_dual_mov_b32 v6, v2 :: v_dual_mov_b32 v7, v2
v_dual_mov_b32 v8, v2 :: v_dual_mov_b32 v9, v2
v_dual_mov_b32 v10, v2 :: v_dual_mov_b32 v11, v2
v_dual_mov_b32 v12, v2 :: v_dual_mov_b32 v13, v2
s_max_i32 s3, s22, 0
v_mov_b32_e32 v14, v2
s_lshr_b64 s[22:23], s[2:3], 16
s_and_b32 s1, s3, 0x7fff0000
s_and_b32 s2, s22, 0x7fff
s_lshr_b32 s3, s22, 16
v_mov_b32_e32 v15, v2
s_or_b32 s3, s3, s1
v_mov_b32_e32 v16, v2
s_sub_co_i32 s1, s3, s55
v_mov_b32_e32 v17, v2
s_max_i32 s1, s1, 0
v_and_or_b32 v19, 0x2010, v19, v20
s_lshl_b32 s3, s1, 16
v_or_b32_e32 v20, v18, v20
s_lshr_b32 s1, s1, 16
s_or_b32 s22, s3, s2
v_lshrrev_b32_e32 v21, 5, v19
s_or_b32 s23, s1, 0x1000000
v_lshrrev_b32_e32 v22, 5, v20
.Lp0103_gluon_band_bb0_5:
s_barrier_signal -1
s_add_nc_u64 s[2:3], s[30:31], s[60:61]
s_mul_hi_u32 s1, s39, 0xcccccccd
s_mul_hi_u32 s41, s40, 0xcccccccd
s_lshr_b32 s1, s1, 2
s_lshr_b32 s41, s41, 2
s_mul_i32 s1, s1, 5
s_mul_i32 s41, s41, 5
s_sub_co_i32 s42, s39, s1
s_sub_co_i32 s41, s40, s41
s_lshl_b32 s1, s42, 15
s_lshl_b32 s43, s42, 10
s_lshl_b32 s44, s41, 15
s_add_co_i32 s1, s1, s43
s_lshl_b32 s43, s41, 10
s_lshl1_add_u32 s1, s35, s1
s_add_co_i32 s44, s44, s43
s_lshl_b32 s43, s42, 14
s_lshl_b32 s42, s42, 9
s_add_co_i32 s43, s43, 0x293f0
s_lshl_b32 s45, s41, 14
s_add_co_i32 s43, s43, s42
s_add_co_i32 s42, s45, 0x293f0
s_lshl_b32 s41, s41, 9
s_add_nc_u64 s[30:31], s[30:31], 0x200
s_add_co_i32 s42, s42, s41
v_add3_u32 v23, s44, v19, v21
s_wait_alu depctr_vm_vsrc(0)
v_nop
v_nop
v_nop
v_add3_u32 v156, s42, v20, v22
s_barrier_wait -1
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[12:19]
s_lshl1_add_u32 s1, s62, s43
s_add_nc_u64 s[2:3], s[28:29], s[4:5]
s_add_co_i32 s39, s39, 1
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[20:27]
s_wait_tensorcnt 0x8
s_barrier_signal -1
s_add_co_i32 s40, s40, 1
s_add_nc_u64 s[28:29], s[28:29], 0x200
s_cmp_lg_u32 s40, s36
s_barrier_wait -1
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[24:27], v23
ds_load_b128 v[28:31], v23 offset:32
ds_load_b128 v[32:35], v156
ds_load_b128 v[36:39], v156 offset:32
ds_load_b128 v[40:43], v23 offset:16896
ds_load_b128 v[44:47], v23 offset:16928
ds_load_b128 v[48:51], v23 offset:64
ds_load_b128 v[52:55], v23 offset:96
ds_load_b128 v[56:59], v156 offset:64
ds_load_b128 v[60:63], v156 offset:96
ds_load_b128 v[64:67], v23 offset:128
ds_load_b128 v[68:71], v23 offset:160
ds_load_b128 v[72:75], v23 offset:192
ds_load_b128 v[76:79], v23 offset:224
ds_load_b128 v[80:83], v23 offset:256
ds_load_b128 v[84:87], v23 offset:288
ds_load_b128 v[88:91], v23 offset:320
ds_load_b128 v[92:95], v23 offset:352
ds_load_b128 v[96:99], v23 offset:384
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[32:39], v[24:31], v[2:9]
s_wait_dscnt 0xd
v_wmma_f32_16x16x32_bf16 v[10:17], v[32:39], v[40:47], v[10:17]
s_wait_dscnt 0x9
s_delay_alu instid0(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[56:63], v[48:55], v[2:9]
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[104:107], v23 offset:16960
ds_load_b128 v[108:111], v23 offset:16992
ds_load_b128 v[24:27], v156 offset:128
ds_load_b128 v[28:31], v156 offset:160
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[32:35], v23 offset:17024
ds_load_b128 v[36:39], v23 offset:17056
ds_load_b128 v[100:103], v23 offset:416
ds_load_b128 v[40:43], v23 offset:448
ds_load_b128 v[44:47], v23 offset:480
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[48:51], v23 offset:17088
ds_load_b128 v[52:55], v23 offset:17120
ds_load_b128 v[112:115], v23 offset:17152
ds_load_b128 v[116:119], v23 offset:17184
ds_load_b128 v[120:123], v23 offset:17216
ds_load_b128 v[124:127], v23 offset:17248
ds_load_b128 v[128:131], v23 offset:17280
ds_load_b128 v[132:135], v23 offset:17312
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[10:17], v[56:63], v[104:111], v[10:17]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[56:59], v156 offset:192
ds_load_b128 v[60:63], v156 offset:224
ds_load_b128 v[104:107], v23 offset:17344
ds_load_b128 v[108:111], v23 offset:17376
ds_load_b128 v[136:139], v156 offset:256
ds_load_b128 v[140:143], v156 offset:288
ds_load_b128 v[144:147], v156 offset:320
s_wait_dscnt 0x14
v_wmma_f32_16x16x32_bf16 v[2:9], v[24:31], v[64:71], v[2:9]
ds_load_b128 v[148:151], v156 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[64:67], v156 offset:384
ds_load_b128 v[68:71], v156 offset:416
ds_load_b128 v[152:155], v156 offset:448
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[156:159], v156 offset:480
s_wait_dscnt 0x17
v_wmma_f32_16x16x32_bf16 v[10:17], v[24:31], v[32:39], v[10:17]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[2:9], v[56:63], v[72:79], v[2:9]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[56:63], v[48:55], v[10:17]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[2:9], v[136:143], v[80:87], v[2:9]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[136:143], v[112:119], v[10:17]
s_wait_dscnt 0x4
v_wmma_f32_16x16x32_bf16 v[2:9], v[144:151], v[88:95], v[2:9]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[144:151], v[120:127], v[10:17]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[2:9], v[64:71], v[96:103], v[2:9]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[64:71], v[128:135], v[10:17]
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[2:9], v[152:159], v[40:47], v[2:9]
s_delay_alu instid0(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[152:159], v[104:111], v[10:17]
s_cbranch_scc1 .Lp0103_gluon_band_bb0_5
s_mul_hi_u32 s0, s39, 0xcccccccd
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_lshr_b32 s0, s0, 2
s_mul_i32 s0, s0, 5
s_delay_alu instid0(SALU_CYCLE_1)
s_sub_co_i32 s63, s39, s0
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
v_dual_mov_b32 v2, v17 :: v_dual_mov_b32 v1, v19
s_mov_b32 s36, s19
.Lp0103_gluon_band_bb0_8:
s_barrier_signal -1
s_lshl_b32 s22, s33, 5
s_lshl_b32 s1, s38, 8
s_and_b32 s23, s22, 64
s_mov_b32 s16, 16
s_lshl_b32 s13, s63, 15
s_mov_b32 s19, 0
s_lshl_b32 s14, s63, 10
s_add_nc_u64 s[2:3], s[30:31], s[60:61]
s_mov_b32 s0, 1
s_mov_b32 s12, 0x7910000
s_sub_co_i32 s1, s10, s1
s_add_co_i32 s13, s13, s14
s_add_co_i32 s10, s1, 0x100
s_lshl1_add_u32 s1, s35, s13
s_max_i32 s58, s10, 0
s_mov_b32 s24, 8
s_lshr_b64 s[14:15], s[58:59], 16
s_lshl_b32 s13, s58, 16
s_and_b32 s15, s14, 0x7fff
s_lshr_b32 s14, s14, 16
s_lshl_b32 s27, s63, 14
s_or_b32 s14, s14, s53
s_lshl_b32 s30, s63, 9
s_sub_co_i32 s14, s14, s56
s_mul_hi_u32 s31, s36, 0xcccccccd
s_max_i32 s14, s14, 0
s_lshr_b64 s[20:21], s[10:11], 16
s_lshl_b32 s11, s14, 16
s_lshr_b32 s21, s14, 16
s_or_b32 s14, s11, s15
s_or_b32 s15, s21, 0x1000000
s_add_co_i32 s11, s27, 0x293f0
s_lshr_b32 s21, s20, 16
s_add_co_i32 s27, s11, s30
s_barrier_wait -1
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[12:19]
v_and_b32_e32 v0, 15, v0
v_nop
v_nop
v_and_or_b32 v154, s22, 32, v1
s_delay_alu instid0(VALU_DEP_1)
v_dual_lshlrev_b32 v155, 9, v0 :: v_dual_lshrrev_b32 v154, 1, v154
s_or_b32 s21, s21, s37
s_and_b32 s1, s10, 0xffff
s_max_i32 s11, s21, 0
s_lshl_b32 s2, s20, 16
s_and_b32 s14, s11, 0x7fff0000
s_or_b32 s2, s2, s1
s_lshl1_add_u32 s1, s62, s27
s_max_i32 s10, s2, 0
s_add_nc_u64 s[2:3], s[28:29], s[4:5]
s_lshr_b64 s[4:5], s[10:11], 16
s_lshl_b32 s13, s10, 16
s_and_b32 s5, s4, 0x7fff
s_lshr_b32 s4, s4, 16
s_mov_b32 s16, s24
s_or_b32 s4, s4, s14
s_mov_b32 s17, s25
s_sub_co_i32 s4, s4, s55
s_mov_b32 s18, s26
s_max_i32 s4, s4, 0
s_lshr_b32 s10, s31, 2
s_lshl_b32 s11, s4, 16
s_lshr_b32 s4, s4, 16
s_or_b32 s14, s11, s5
s_or_b32 s15, s4, 0x1000000
s_mul_i32 s10, s10, 5
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[12:19]
s_wait_alu depctr_vm_vsrc(0)
v_or_b32_e32 v156, v18, v155
s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
v_dual_lshrrev_b32 v158, 5, v156 :: v_dual_bitop2_b32 v157, s54, v154 bitop3:0x54
v_cmp_gt_i32_e32 vcc_lo, s9, v157
s_delay_alu instid0(VALU_DEP_2)
v_add_nc_u32_e32 v156, v158, v156
s_wait_tensorcnt 0x8
s_barrier_signal -1
s_sub_co_i32 s0, s36, s10
s_lshl_b32 s1, s23, 7
s_lshl_b32 s9, s0, 15
s_lshl_b32 s10, s0, 10
s_lshl_b32 s2, s0, 14
s_lshl_b32 s0, s0, 9
s_add_co_i32 s11, s2, 0x293f0
s_lshr_b32 s12, s23, 2
s_add_co_i32 s13, s36, 1
s_add_co_i32 s14, s36, 2
s_add_co_i32 s15, s36, 3
s_add_co_i32 s16, s36, 4
s_ashr_i32 s53, s52, 31
s_ashr_i32 s35, s34, 31
s_ashr_i32 s55, s54, 31
s_mul_hi_u32 s17, s13, 0xcccccccd
s_mul_hi_u32 s18, s14, 0xcccccccd
s_mul_hi_u32 s20, s15, 0xcccccccd
s_mul_hi_u32 s21, s16, 0xcccccccd
s_mul_u64 s[4:5], s[52:53], s[34:35]
s_lshl_b64 s[2:3], s[54:55], 1
s_lshr_b32 s17, s17, 2
s_lshr_b32 s18, s18, 2
s_lshr_b32 s20, s20, 2
s_lshr_b32 s21, s21, 2
s_mul_i32 s17, s17, 5
s_mul_i32 s18, s18, 5
v_or3_b32 v1, s1, v1, v155
v_add3_u32 v150, s11, s0, v156
s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)
v_dual_lshrrev_b32 v155, 5, v1 :: v_dual_bitop2_b32 v0, s12, v0 bitop3:0x54
v_mul_lo_u32 v157, s34, v0
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_3)
v_dual_add_nc_u32 v1, v155, v1 :: v_dual_bitop2_b32 v155, 32, v0 bitop3:0x54
v_or_b32_e32 v0, s52, v0
v_add_lshl_u32 v157, v157, v154, 1
s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_4)
v_add3_u32 v134, s9, s10, v1
v_mul_lo_u32 v158, s34, v155
s_delay_alu instid0(VALU_DEP_4) | instskip(SKIP_1) | instid1(VALU_DEP_3)
v_cmp_gt_i32_e64 s0, s8, v0
v_or_b32_e32 v0, s52, v155
v_add_lshl_u32 v154, v158, v154, 1
s_delay_alu instid0(VALU_DEP_2)
v_cmp_gt_i32_e64 s1, s8, v0
s_barrier_wait -1
s_and_b32 s0, s0, vcc_lo
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v134
ds_load_b128 v[22:25], v134 offset:32
ds_load_b128 v[26:29], v150
ds_load_b128 v[30:33], v150 offset:32
ds_load_b128 v[34:37], v134 offset:16896
ds_load_b128 v[38:41], v134 offset:16928
ds_load_b128 v[42:45], v134 offset:64
ds_load_b128 v[46:49], v134 offset:96
ds_load_b128 v[50:53], v150 offset:64
ds_load_b128 v[54:57], v150 offset:96
ds_load_b128 v[58:61], v134 offset:128
ds_load_b128 v[62:65], v134 offset:160
ds_load_b128 v[66:69], v134 offset:192
ds_load_b128 v[70:73], v134 offset:224
ds_load_b128 v[74:77], v134 offset:256
ds_load_b128 v[78:81], v134 offset:288
s_mul_i32 s20, s20, 5
s_mul_i32 s21, s21, 5
s_lshl_b64 s[4:5], s[4:5], 1
s_sub_co_i32 s8, s13, s17
s_sub_co_i32 s9, s14, s18
v_cndmask_b32_e64 v194, 0x80000000, v157, s0
s_and_b32 vcc_lo, s1, vcc_lo
s_lshl_b32 s0, s8, 15
v_cndmask_b32_e32 v195, 0x80000000, v154, vcc_lo
s_lshl_b32 s1, s8, 10
s_lshl_b32 s10, s8, 14
v_add3_u32 v0, s0, s1, v1
s_add_co_i32 s0, s10, 0x293f0
s_lshl_b32 s1, s8, 9
s_lshl_b32 s8, s9, 15
v_add3_u32 v158, s0, s1, v156
ds_load_b128 v[82:85], v134 offset:320
ds_load_b128 v[86:89], v134 offset:352
ds_load_b128 v[90:93], v134 offset:384
ds_load_b128 v[94:97], v134 offset:416
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[18:25], v[2:9]
s_lshl_b32 s0, s9, 10
s_lshl_b32 s1, s9, 14
v_add3_u32 v186, s8, s0, v1
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[10:17], v[26:33], v[34:41], v[10:17]
s_add_co_i32 s0, s1, 0x293f0
s_lshl_b32 s1, s9, 9
s_sub_co_i32 s8, s15, s20
v_add3_u32 v187, s0, s1, v156
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[2:9], v[50:57], v[42:49], v[2:9]
s_lshl_b32 s0, s8, 15
s_lshl_b32 s1, s8, 10
s_wait_alu depctr_va_vdst(4)
ds_load_b128 v[18:21], v134 offset:16960
ds_load_b128 v[22:25], v134 offset:16992
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[26:29], v150 offset:128
ds_load_b128 v[30:33], v150 offset:160
ds_load_b128 v[34:37], v134 offset:17024
ds_load_b128 v[38:41], v134 offset:17056
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[42:45], v134 offset:448
ds_load_b128 v[46:49], v134 offset:480
ds_load_b128 v[98:101], v134 offset:17088
ds_load_b128 v[102:105], v134 offset:17120
ds_load_b128 v[106:109], v134 offset:17152
ds_load_b128 v[110:113], v134 offset:17184
v_add3_u32 v188, s0, s1, v1
s_lshl_b32 s0, s8, 14
s_lshl_b32 s1, s8, 9
s_add_co_i32 s0, s0, 0x293f0
s_sub_co_i32 s8, s16, s21
v_add3_u32 v189, s0, s1, v156
ds_load_b128 v[114:117], v134 offset:17216
ds_load_b128 v[118:121], v134 offset:17248
ds_load_b128 v[122:125], v134 offset:17280
ds_load_b128 v[126:129], v134 offset:17312
s_lshl_b32 s0, s8, 15
s_lshl_b32 s1, s8, 10
s_lshl_b32 s9, s8, 14
v_add3_u32 v1, s0, s1, v1
s_add_co_i32 s9, s9, 0x293f0
s_lshl_b32 s8, s8, 9
s_add_nc_u64 s[0:1], s[6:7], s[4:5]
v_add3_u32 v190, s9, s8, v156
s_add_nc_u64 s[0:1], s[0:1], s[2:3]
s_mov_b32 s18, 0xffffff
ds_load_b128 v[130:133], v134 offset:17344
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[10:17], v[50:57], v[18:25], v[10:17]
s_or_b64 s[16:17], s[0:1], 0xfc00000000000000
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v150 offset:192
ds_load_b128 v[22:25], v150 offset:224
s_wait_alu depctr_vm_vsrc(2)
ds_load_b128 v[134:137], v134 offset:17376
ds_load_b128 v[50:53], v150 offset:256
ds_load_b128 v[54:57], v150 offset:288
ds_load_b128 v[138:141], v150 offset:320
s_wait_dscnt 0x13
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[58:65], v[2:9]
ds_load_b128 v[142:145], v150 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[58:61], v150 offset:384
ds_load_b128 v[62:65], v150 offset:416
ds_load_b128 v[146:149], v150 offset:448
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[150:153], v150 offset:480
s_wait_dscnt 0x16
v_wmma_f32_16x16x32_bf16 v[10:17], v[26:33], v[34:41], v[10:17]
s_wait_dscnt 0x9
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[66:73], v[2:9]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_3) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[18:25], v[98:105], v[10:17]
s_wait_tensorcnt 0x6
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[2:9], v[50:57], v[74:81], v[2:9]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[50:57], v[106:113], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[138:145], v[82:89], v[2:9]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[138:145], v[114:121], v[10:17]
s_barrier_wait -1
v_wmma_f32_16x16x32_bf16 v[2:9], v[58:65], v[90:97], v[2:9]
s_wait_alu depctr_va_vdst(5)
ds_load_b128 v[18:21], v0
ds_load_b128 v[22:25], v0 offset:32
ds_load_b128 v[26:29], v0 offset:64
ds_load_b128 v[30:33], v0 offset:96
ds_load_b128 v[34:37], v0 offset:128
ds_load_b128 v[38:41], v0 offset:160
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[50:53], v0 offset:192
v_wmma_f32_16x16x32_bf16 v[10:17], v[58:65], v[122:129], v[10:17]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[58:61], v158
ds_load_b128 v[62:65], v158 offset:32
ds_load_b128 v[54:57], v0 offset:224
ds_load_b128 v[66:69], v0 offset:256
ds_load_b128 v[70:73], v0 offset:288
ds_load_b128 v[74:77], v0 offset:320
ds_load_b128 v[78:81], v0 offset:352
v_wmma_f32_16x16x32_bf16 v[2:9], v[146:153], v[42:49], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[42:45], v0 offset:16896
ds_load_b128 v[46:49], v0 offset:16928
v_wmma_f32_16x16x32_bf16 v[10:17], v[146:153], v[130:137], v[10:17]
ds_load_b128 v[82:85], v158 offset:64
ds_load_b128 v[86:89], v158 offset:96
ds_load_b128 v[90:93], v0 offset:384
ds_load_b128 v[94:97], v0 offset:416
ds_load_b128 v[98:101], v0 offset:448
ds_load_b128 v[102:105], v0 offset:480
ds_load_b128 v[106:109], v0 offset:16960
ds_load_b128 v[110:113], v0 offset:16992
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[58:65], v[18:25], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v0 offset:17024
ds_load_b128 v[22:25], v0 offset:17056
ds_load_b128 v[114:117], v0 offset:17088
ds_load_b128 v[118:121], v0 offset:17120
ds_load_b128 v[122:125], v0 offset:17152
ds_load_b128 v[126:129], v0 offset:17184
ds_load_b128 v[130:133], v0 offset:17216
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[10:17], v[58:65], v[42:49], v[10:17]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[42:45], v158 offset:128
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[82:89], v[26:33], v[2:9]
ds_load_b128 v[46:49], v158 offset:160
ds_load_b128 v[134:137], v0 offset:17248
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v0 offset:17280
ds_load_b128 v[30:33], v0 offset:17312
ds_load_b128 v[58:61], v0 offset:17344
ds_load_b128 v[62:65], v0 offset:17376
ds_load_b128 v[138:141], v158 offset:192
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[10:17], v[82:89], v[106:113], v[10:17]
ds_load_b128 v[142:145], v158 offset:224
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[82:85], v158 offset:256
ds_load_b128 v[86:89], v158 offset:288
ds_load_b128 v[106:109], v158 offset:320
ds_load_b128 v[110:113], v158 offset:352
ds_load_b128 v[146:149], v158 offset:384
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[150:153], v158 offset:416
ds_load_b128 v[154:157], v158 offset:448
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[158:161], v158 offset:480
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[42:49], v[34:41], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[42:49], v[18:25], v[10:17]
s_wait_dscnt 0x8
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_3) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[138:145], v[50:57], v[2:9]
s_wait_tensorcnt 0x4
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[10:17], v[138:145], v[114:121], v[10:17]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[82:89], v[66:73], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[82:89], v[122:129], v[10:17]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[106:113], v[74:81], v[2:9]
s_barrier_wait -1
v_wmma_f32_16x16x32_bf16 v[10:17], v[106:113], v[130:137], v[10:17]
ds_load_b128 v[162:165], v186
ds_load_b128 v[166:169], v186 offset:32
ds_load_b128 v[170:173], v186 offset:64
ds_load_b128 v[174:177], v186 offset:96
ds_load_b128 v[178:181], v186 offset:128
ds_load_b128 v[182:185], v186 offset:160
s_wait_alu depctr_va_vdst(6)
ds_load_b128 v[18:21], v186 offset:192
v_wmma_f32_16x16x32_bf16 v[2:9], v[146:153], v[90:97], v[2:9]
ds_load_b128 v[22:25], v186 offset:224
ds_load_b128 v[34:37], v186 offset:256
ds_load_b128 v[38:41], v186 offset:288
ds_load_b128 v[42:45], v186 offset:320
ds_load_b128 v[46:49], v186 offset:352
s_wait_alu depctr_va_vdst(6)
ds_load_b128 v[50:53], v186 offset:384
ds_load_b128 v[54:57], v186 offset:416
v_wmma_f32_16x16x32_bf16 v[10:17], v[146:153], v[26:33], v[10:17]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v187
ds_load_b128 v[30:33], v187 offset:32
v_wmma_f32_16x16x32_bf16 v[2:9], v[154:161], v[98:105], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[154:161], v[58:65], v[10:17]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[58:61], v186 offset:16896
ds_load_b128 v[62:65], v186 offset:16928
ds_load_b128 v[66:69], v187 offset:64
ds_load_b128 v[70:73], v187 offset:96
ds_load_b128 v[74:77], v186 offset:448
ds_load_b128 v[78:81], v186 offset:480
ds_load_b128 v[82:85], v186 offset:16960
ds_load_b128 v[86:89], v186 offset:16992
ds_load_b128 v[90:93], v186 offset:17024
ds_load_b128 v[94:97], v186 offset:17056
ds_load_b128 v[98:101], v186 offset:17088
ds_load_b128 v[102:105], v186 offset:17120
ds_load_b128 v[106:109], v186 offset:17152
ds_load_b128 v[110:113], v186 offset:17184
ds_load_b128 v[114:117], v186 offset:17216
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[162:169], v[2:9]
ds_load_b128 v[118:121], v186 offset:17248
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[10:17], v[26:33], v[58:65], v[10:17]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v187 offset:128
ds_load_b128 v[30:33], v187 offset:160
ds_load_b128 v[58:61], v186 offset:17280
ds_load_b128 v[62:65], v186 offset:17312
ds_load_b128 v[122:125], v186 offset:17344
ds_load_b128 v[126:129], v186 offset:17376
ds_load_b128 v[130:133], v187 offset:192
s_wait_dscnt 0x13
v_wmma_f32_16x16x32_bf16 v[2:9], v[66:73], v[170:177], v[2:9]
ds_load_b128 v[134:137], v187 offset:224
ds_load_b128 v[138:141], v187 offset:256
ds_load_b128 v[142:145], v187 offset:288
ds_load_b128 v[146:149], v187 offset:320
ds_load_b128 v[150:153], v187 offset:352
ds_load_b128 v[154:157], v187 offset:384
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[158:161], v187 offset:416
s_wait_dscnt 0x16
v_wmma_f32_16x16x32_bf16 v[10:17], v[66:73], v[82:89], v[10:17]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[66:69], v187 offset:448
ds_load_b128 v[70:73], v187 offset:480
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[178:185], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[26:33], v[90:97], v[10:17]
s_wait_dscnt 0x8
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_3) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[18:25], v[2:9]
s_wait_tensorcnt 0x2
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[10:17], v[130:137], v[98:105], v[10:17]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[138:145], v[34:41], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[138:145], v[106:113], v[10:17]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[146:153], v[42:49], v[2:9]
s_barrier_wait -1
v_wmma_f32_16x16x32_bf16 v[10:17], v[146:153], v[114:121], v[10:17]
s_wait_alu depctr_va_vdst(5)
ds_load_b128 v[18:21], v188
ds_load_b128 v[22:25], v188 offset:32
ds_load_b128 v[26:29], v188 offset:64
ds_load_b128 v[30:33], v188 offset:96
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[34:37], v188 offset:128
ds_load_b128 v[38:41], v188 offset:160
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[42:45], v188 offset:192
v_wmma_f32_16x16x32_bf16 v[2:9], v[154:161], v[50:57], v[2:9]
ds_load_b128 v[46:49], v188 offset:224
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[50:53], v188 offset:256
ds_load_b128 v[54:57], v188 offset:288
ds_load_b128 v[82:85], v188 offset:320
ds_load_b128 v[86:89], v188 offset:352
ds_load_b128 v[90:93], v188 offset:384
ds_load_b128 v[94:97], v188 offset:416
v_wmma_f32_16x16x32_bf16 v[10:17], v[154:161], v[58:65], v[10:17]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[58:61], v189
ds_load_b128 v[62:65], v189 offset:32
v_wmma_f32_16x16x32_bf16 v[2:9], v[66:73], v[74:81], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[66:73], v[122:129], v[10:17]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[66:69], v188 offset:16896
ds_load_b128 v[70:73], v188 offset:16928
ds_load_b128 v[74:77], v189 offset:64
ds_load_b128 v[78:81], v189 offset:96
ds_load_b128 v[98:101], v188 offset:448
ds_load_b128 v[102:105], v188 offset:480
ds_load_b128 v[106:109], v188 offset:16960
ds_load_b128 v[110:113], v188 offset:16992
ds_load_b128 v[114:117], v188 offset:17024
ds_load_b128 v[118:121], v188 offset:17056
ds_load_b128 v[122:125], v188 offset:17088
ds_load_b128 v[126:129], v188 offset:17120
ds_load_b128 v[130:133], v188 offset:17152
ds_load_b128 v[134:137], v188 offset:17184
ds_load_b128 v[138:141], v188 offset:17216
ds_load_b128 v[142:145], v188 offset:17248
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[58:65], v[18:25], v[2:9]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[10:17], v[58:65], v[66:73], v[10:17]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[18:21], v189 offset:128
ds_load_b128 v[22:25], v189 offset:160
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[58:61], v188 offset:17280
ds_load_b128 v[62:65], v188 offset:17312
ds_load_b128 v[66:69], v188 offset:17344
ds_load_b128 v[70:73], v188 offset:17376
ds_load_b128 v[146:149], v189 offset:192
s_wait_dscnt 0x13
v_wmma_f32_16x16x32_bf16 v[2:9], v[74:81], v[26:33], v[2:9]
ds_load_b128 v[150:153], v189 offset:224
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v189 offset:256
ds_load_b128 v[30:33], v189 offset:288
ds_load_b128 v[154:157], v189 offset:320
ds_load_b128 v[158:161], v189 offset:352
ds_load_b128 v[162:165], v189 offset:384
ds_load_b128 v[166:169], v189 offset:416
s_wait_dscnt 0x16
v_wmma_f32_16x16x32_bf16 v[10:17], v[74:81], v[106:113], v[10:17]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[74:77], v189 offset:448
ds_load_b128 v[78:81], v189 offset:480
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[34:41], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[18:25], v[114:121], v[10:17]
s_wait_dscnt 0x8
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_3) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[146:153], v[42:49], v[2:9]
s_wait_tensorcnt 0x0
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[10:17], v[146:153], v[122:129], v[10:17]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[50:57], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[26:33], v[130:137], v[10:17]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[154:161], v[82:89], v[2:9]
s_barrier_wait -1
v_wmma_f32_16x16x32_bf16 v[10:17], v[154:161], v[138:145], v[10:17]
s_wait_alu depctr_va_vdst(6)
ds_load_b128 v[18:21], v190
ds_load_b128 v[22:25], v190 offset:32
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[26:29], v190 offset:64
ds_load_b128 v[30:33], v190 offset:96
ds_load_b128 v[34:37], v190 offset:128
ds_load_b128 v[38:41], v190 offset:160
ds_load_b128 v[42:45], v190 offset:192
v_wmma_f32_16x16x32_bf16 v[2:9], v[162:169], v[90:97], v[2:9]
ds_load_b128 v[46:49], v190 offset:224
ds_load_b128 v[50:53], v190 offset:256
ds_load_b128 v[54:57], v190 offset:288
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[82:85], v190 offset:320
ds_load_b128 v[86:89], v190 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[90:93], v190 offset:384
ds_load_b128 v[94:97], v190 offset:416
v_wmma_f32_16x16x32_bf16 v[10:17], v[162:169], v[58:65], v[10:17]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[58:61], v190 offset:448
ds_load_b128 v[62:65], v190 offset:480
v_wmma_f32_16x16x32_bf16 v[2:9], v[74:81], v[98:105], v[2:9]
v_wmma_f32_16x16x32_bf16 v[10:17], v[74:81], v[66:73], v[10:17]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[66:69], v1
ds_load_b128 v[70:73], v1 offset:32
ds_load_b128 v[74:77], v1 offset:64
ds_load_b128 v[78:81], v1 offset:96
ds_load_b128 v[98:101], v1 offset:128
ds_load_b128 v[102:105], v1 offset:160
ds_load_b128 v[106:109], v1 offset:192
ds_load_b128 v[110:113], v1 offset:224
ds_load_b128 v[114:117], v1 offset:256
ds_load_b128 v[118:121], v1 offset:288
ds_load_b128 v[122:125], v1 offset:320
ds_load_b128 v[126:129], v1 offset:352
ds_load_b128 v[130:133], v1 offset:384
ds_load_b128 v[134:137], v1 offset:416
ds_load_b128 v[138:141], v1 offset:448
ds_load_b128 v[142:145], v1 offset:480
ds_load_b128 v[146:149], v1 offset:16896
ds_load_b128 v[150:153], v1 offset:16928
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[66:73], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[66:69], v1 offset:16960
ds_load_b128 v[70:73], v1 offset:16992
ds_load_b128 v[154:157], v1 offset:17024
ds_load_b128 v[158:161], v1 offset:17056
ds_load_b128 v[162:165], v1 offset:17088
ds_load_b128 v[166:169], v1 offset:17120
ds_load_b128 v[170:173], v1 offset:17152
s_wait_dscnt 0x15
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[74:81], v[2:9]
ds_load_b128 v[174:177], v1 offset:17184
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[74:77], v1 offset:17216
ds_load_b128 v[78:81], v1 offset:17248
ds_load_b128 v[178:181], v1 offset:17280
ds_load_b128 v[182:185], v1 offset:17312
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[186:189], v1 offset:17344
ds_load_b128 v[190:193], v1 offset:17376
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[10:17], v[18:25], v[146:153], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[98:105], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[42:49], v[106:113], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[50:57], v[114:121], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[82:89], v[122:129], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[90:97], v[130:137], v[2:9]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[10:17], v[26:33], v[66:73], v[10:17]
s_wait_dscnt 0xa
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[10:17], v[34:41], v[154:161], v[10:17]
s_wait_dscnt 0x8
v_wmma_f32_16x16x32_bf16 v[10:17], v[42:49], v[162:169], v[10:17]
s_wait_dscnt 0x6
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[10:17], v[50:57], v[170:177], v[10:17]
s_wait_dscnt 0x4
v_wmma_f32_16x16x32_bf16 v[10:17], v[82:89], v[74:81], v[10:17]
s_wait_dscnt 0x2
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_2) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[10:17], v[90:97], v[178:185], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[58:65], v[138:145], v[2:9]
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[10:17], v[58:65], v[186:193], v[10:17]
v_nop
v_nop
v_nop
s_delay_alu instid0(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v0, v2, v3
s_wait_alu depctr_vm_vsrc(0)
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
