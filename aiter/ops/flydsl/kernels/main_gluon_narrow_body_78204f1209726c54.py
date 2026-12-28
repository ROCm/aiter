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
s_add_co_i32 s0, s8, 15
s_bfe_u32 s1, ttmp8, 0x50019
s_ashr_i32 s11, s0, 31
s_abs_i32 s13, ttmp9
s_lshr_b32 s11, s11, 28
s_mov_b32 s23, 0
s_add_co_i32 s11, s0, s11
s_mov_b32 s0, 1
s_ashr_i32 s11, s11, 4
s_mov_b32 s20, 8
s_abs_i32 s14, s11
s_mov_b32 s16, 0x7d10000
s_cvt_f32_u32 s12, s14
s_mov_b32 s18, s21
s_mov_b32 s15, s23
s_xor_b32 s17, ttmp9, s11
v_s_rcp_f32 s12, s12
v_and_b32_e32 v1, 16, v0
s_ashr_i32 s17, s17, 31
s_mul_f32 s19, s12, 0x4f7ffffe
s_sub_co_i32 s22, 0, s14
s_mov_b32 s26, s29
s_mov_b32 s12, s0
s_cvt_u32_f32 s19, s19
s_mov_b32 s24, s16
s_mov_b32 s28, s20
s_mov_b32 s31, s23
s_mul_i32 s22, s22, s19
s_mov_b32 s48, s0
s_mul_hi_u32 s22, s19, s22
s_mov_b32 s44, s0
s_add_co_i32 s19, s19, s22
s_mov_b32 s40, s0
s_mul_hi_u32 s19, s13, s19
s_mov_b32 s36, s0
s_mul_i32 s22, s19, s14
s_add_co_i32 s25, s19, 1
s_sub_co_i32 s13, s13, s22
s_sub_co_i32 s22, s13, s14
s_cmp_ge_u32 s13, s14
s_cselect_b32 s19, s25, s19
s_cselect_b32 s13, s22, s13
s_add_co_i32 s22, s19, 1
s_cmp_ge_u32 s13, s14
s_cselect_b32 s13, s22, s19
s_ashr_i32 s14, s21, 31
s_max_i32 s54, s10, 0
s_and_b32 s33, s1, 1
s_xor_b32 s1, s13, s17
s_and_b32 s22, s14, 0xffff
s_sub_co_i32 s13, s1, s17
s_mov_b32 s19, s22
s_mul_i32 s1, s13, s11
s_lshl_b32 s35, s33, 3
s_sub_co_i32 s1, ttmp9, s1
s_mul_i32 s53, s33, 0x1040
s_lshl_b32 s52, s1, 4
s_lshl1_add_u32 s1, s53, 0
s_mul_i32 s38, s52, s21
s_sub_co_i32 s11, s8, s52
s_ashr_i32 s39, s38, 31
s_max_i32 s55, s11, 0
s_lshl_b64 s[38:39], s[38:39], 1
s_lshr_b64 s[42:43], s[54:55], 16
s_add_nc_u64 s[38:39], s[2:3], s[38:39]
s_and_b32 s11, s42, 0x7fff
s_bitset1_b32 s39, 31
s_lshr_b32 s2, s42, 16
s_and_b32 s58, s55, 0x7fff0000
s_lshl_b32 s14, s33, 4
s_or_b32 s2, s2, s58
s_mul_u64 s[56:57], s[18:19], s[14:15]
s_sub_co_i32 s17, s2, s35
s_add_nc_u64 s[2:3], s[38:39], s[56:57]
s_max_i32 s18, s17, 0
s_lshl_b32 s17, s54, 16
s_lshl_b32 s19, s18, 16
s_lshr_b32 s25, s18, 16
s_or_b32 s18, s19, s11
s_or_b32 s19, s25, 0x2000000
s_ashr_i32 s11, s29, 31
tensor_load_to_lds s[0:3], s[16:23]
s_lshl_b32 s2, s13, 4
s_and_b32 s30, s11, 0xffff
s_mul_i32 s42, s2, s29
s_sub_co_i32 s11, s9, s2
s_ashr_i32 s43, s42, 31
s_mov_b32 s27, s30
s_lshl_b64 s[42:43], s[42:43], 1
s_max_i32 s47, s11, 0
s_add_nc_u64 s[42:43], s[4:5], s[42:43]
s_mov_b32 s46, s54
s_bitset1_b32 s43, 31
s_lshr_b64 s[4:5], s[46:47], 16
s_and_b32 s0, s47, 0x7fff0000
s_and_b32 s3, s4, 0x7fff
s_lshr_b32 s4, s4, 16
s_add_co_i32 s13, s1, 0x103f0
s_or_b32 s0, s4, s0
s_mul_u64 s[4:5], s[26:27], s[14:15]
s_sub_co_i32 s0, s0, s35
s_add_nc_u64 s[14:15], s[42:43], s[4:5]
s_max_i32 s0, s0, 0
s_mov_b32 s25, s17
s_lshl_b32 s26, s0, 16
s_lshr_b32 s0, s0, 16
s_or_b32 s26, s26, s3
s_or_b32 s27, s0, 0x2000000
s_add_co_i32 s0, s10, 0x1ff
s_wait_tensorcnt 0xa
tensor_load_to_lds s[12:15], s[24:31]
s_add_nc_u64 s[14:15], s[38:39], 0x400
s_add_co_i32 s49, s1, 0x4100
s_add_nc_u64 s[50:51], s[14:15], s[56:57]
s_ashr_i32 s3, s0, 31
s_wait_tensorcnt 0xa
tensor_load_to_lds s[48:51], s[16:23]
s_add_nc_u64 s[38:39], s[42:43], 0x400
s_add_co_i32 s45, s1, 0x144f0
s_add_nc_u64 s[46:47], s[38:39], s[4:5]
s_lshr_b32 s3, s3, 23
s_wait_tensorcnt 0xa
tensor_load_to_lds s[44:47], s[24:31]
s_add_co_i32 s41, s1, 0x8200
s_add_nc_u64 s[14:15], s[14:15], 0x400
s_add_co_i32 s37, s1, 0x185f0
s_add_nc_u64 s[42:43], s[14:15], s[56:57]
s_add_co_i32 s3, s0, s3
s_wait_tensorcnt 0xa
tensor_load_to_lds s[40:43], s[16:23]
s_add_nc_u64 s[40:41], s[38:39], 0x400
s_add_nc_u64 s[14:15], s[14:15], 0x400
s_add_nc_u64 s[38:39], s[40:41], s[4:5]
s_add_nc_u64 s[40:41], s[40:41], 0x400
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[24:31]
s_cmp_gt_i32 s0, 0x9ff
s_cbranch_scc1 .Lp0103_gluon_band_bb0_2
v_and_b32_e32 v10, 16, v0
s_mov_b32 s12, 0
s_branch .Lp0103_gluon_band_bb0_3
.Lp0103_gluon_band_bb0_2:
s_mov_b32 s12, -1
.Lp0103_gluon_band_bb0_3:
s_and_b32 s0, s11, 0xffff0000
s_ashr_i32 s3, s3, 9
s_and_b32 s12, s12, exec_lo
s_cselect_b32 s12, 1, 0
s_cmp_lg_u32 s12, 1
s_cbranch_scc1 .Lp0103_gluon_band_bb0_7
s_lshr_b64 s[26:27], s[10:11], 16
s_mov_b32 s31, 0
s_lshl_b32 s25, s10, 16
s_mov_b32 s28, 8
s_mov_b32 s24, 0x7d10000
s_max_i32 s42, s3, 5
s_movk_i32 s12, 0x6000
s_mov_b32 s36, 1
s_lshr_b32 s27, s26, 16
s_lshl_b32 s26, s26, 16
s_add_co_i32 s42, s42, -4
s_mov_b32 s43, s31
s_or_b32 s27, s27, s0
v_lshlrev_b32_e32 v3, 10, v0
s_max_i32 s27, s27, 0
v_mov_b32_e32 v2, 0
s_lshr_b64 s[38:39], s[26:27], 16
s_and_b32 s26, s27, 0x7fff0000
s_and_b32 s27, s38, 0x7fff
s_lshr_b32 s37, s38, 16
v_and_b32_e32 v10, 0x3c00, v3
s_or_b32 s37, s37, s26
v_mov_b32_e32 v3, v2
s_sub_co_i32 s26, s37, s35
v_mov_b32_e32 v4, v2
s_max_i32 s26, s26, 0
v_mov_b32_e32 v5, v2
s_lshl_b32 s37, s26, 16
v_dual_mov_b32 v6, v2 :: v_dual_mov_b32 v7, v2
v_dual_mov_b32 v8, v2 :: v_dual_mov_b32 v9, v2
v_or_b32_e32 v11, v10, v1
s_lshr_b32 s38, s26, 16
v_lshrrev_b32_e32 v10, 6, v10
s_or_b32 s26, s37, s27
s_or_b32 s27, s38, 0x2000000
v_add_nc_u32_e32 v10, v11, v10
.Lp0103_gluon_band_bb0_5:
s_barrier_signal -1
s_add_nc_u64 s[38:39], s[14:15], s[56:57]
s_and_b32 s37, s12, 0x6000
s_and_b32 s44, s43, 3
s_lshr_b32 s45, s37, 6
s_mulk_i32 s44, 0x4100
s_or_b32 s45, s45, s37
s_add_nc_u64 s[14:15], s[14:15], 0x400
s_lshl_b32 s45, s45, 1
s_add_co_i32 s43, s43, 1
s_add_co_i32 s37, s1, s45
s_wait_alu depctr_vm_vsrc(6)
v_add3_u32 v11, 0, s44, v10
s_wait_alu depctr_vm_vsrc(0)
v_add_nc_u32_e32 v188, 0x103f0, v11
s_addk_co_i32 s12, 0x2000
s_barrier_wait -1
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[16:23]
s_add_nc_u64 s[38:39], s[40:41], s[4:5]
s_add_co_i32 s37, s13, s45
s_add_nc_u64 s[40:41], s[40:41], 0x400
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[24:31]
s_wait_tensorcnt 0x6
s_barrier_signal -1
s_cmp_lg_u32 s42, s43
s_barrier_wait -1
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[12:15], v11
ds_load_b128 v[16:19], v11 offset:32
ds_load_b128 v[20:23], v188
ds_load_b128 v[24:27], v188 offset:32
ds_load_b128 v[28:31], v11 offset:64
ds_load_b128 v[32:35], v11 offset:96
ds_load_b128 v[36:39], v188 offset:64
ds_load_b128 v[40:43], v188 offset:96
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
v_wmma_f32_16x16x32_bf16 v[2:9], v[36:43], v[28:35], v[2:9]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[12:15], v188 offset:128
ds_load_b128 v[16:19], v188 offset:160
ds_load_b128 v[20:23], v188 offset:192
ds_load_b128 v[24:27], v188 offset:224
ds_load_b128 v[88:91], v11 offset:480
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[28:31], v11 offset:512
ds_load_b128 v[32:35], v11 offset:544
ds_load_b128 v[36:39], v11 offset:576
ds_load_b128 v[40:43], v11 offset:608
ds_load_b128 v[92:95], v11 offset:640
ds_load_b128 v[96:99], v11 offset:672
ds_load_b128 v[100:103], v11 offset:704
ds_load_b128 v[104:107], v11 offset:736
ds_load_b128 v[108:111], v11 offset:768
ds_load_b128 v[112:115], v11 offset:800
ds_load_b128 v[116:119], v11 offset:832
ds_load_b128 v[120:123], v11 offset:864
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[12:19], v[44:51], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[12:15], v188 offset:256
ds_load_b128 v[16:19], v188 offset:288
ds_load_b128 v[44:47], v11 offset:896
ds_load_b128 v[48:51], v11 offset:928
ds_load_b128 v[124:127], v11 offset:960
ds_load_b128 v[128:131], v11 offset:992
ds_load_b128 v[132:135], v188 offset:320
s_wait_dscnt 0x14
v_wmma_f32_16x16x32_bf16 v[2:9], v[20:27], v[52:59], v[2:9]
ds_load_b128 v[136:139], v188 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[20:23], v188 offset:384
ds_load_b128 v[24:27], v188 offset:416
ds_load_b128 v[52:55], v188 offset:448
ds_load_b128 v[56:59], v188 offset:480
ds_load_b128 v[140:143], v188 offset:512
ds_load_b128 v[144:147], v188 offset:544
ds_load_b128 v[148:151], v188 offset:576
ds_load_b128 v[152:155], v188 offset:608
ds_load_b128 v[156:159], v188 offset:640
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[12:19], v[60:67], v[2:9]
ds_load_b128 v[160:163], v188 offset:672
ds_load_b128 v[164:167], v188 offset:704
ds_load_b128 v[168:171], v188 offset:736
ds_load_b128 v[172:175], v188 offset:768
ds_load_b128 v[176:179], v188 offset:800
ds_load_b128 v[180:183], v188 offset:832
ds_load_b128 v[184:187], v188 offset:864
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[132:139], v[68:75], v[2:9]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[12:15], v188 offset:896
ds_load_b128 v[16:19], v188 offset:928
ds_load_b128 v[60:63], v188 offset:960
ds_load_b128 v[64:67], v188 offset:992
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[20:27], v[76:83], v[2:9]
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[52:59], v[84:91], v[2:9]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[140:147], v[28:35], v[2:9]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[2:9], v[148:155], v[36:43], v[2:9]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[2:9], v[156:163], v[92:99], v[2:9]
s_wait_dscnt 0x8
v_wmma_f32_16x16x32_bf16 v[2:9], v[164:171], v[100:107], v[2:9]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[2:9], v[172:179], v[108:115], v[2:9]
s_wait_dscnt 0x4
v_wmma_f32_16x16x32_bf16 v[2:9], v[180:187], v[116:123], v[2:9]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[2:9], v[12:19], v[44:51], v[2:9]
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[2:9], v[60:67], v[124:131], v[2:9]
s_cbranch_scc1 .Lp0103_gluon_band_bb0_5
s_lshl_b32 s1, s43, 13
s_mov_b32 s23, s42
s_addk_co_i32 s1, 0xe000
v_mov_b32_e32 v10, v1
s_and_b32 s1, s1, 0x6000
s_branch .Lp0103_gluon_band_bb0_8
.Lp0103_gluon_band_bb0_7:
v_mov_b32_e32 v9, 0
s_movk_i32 s1, 0x6000
v_dual_mov_b32 v8, v9 :: v_dual_mov_b32 v7, v9
v_dual_mov_b32 v6, v9 :: v_dual_mov_b32 v5, v9
v_dual_mov_b32 v4, v9 :: v_dual_mov_b32 v3, v9
v_mov_b32_e32 v2, v9
.Lp0103_gluon_band_bb0_8:
s_barrier_signal -1
s_lshl_b32 s3, s3, 9
s_lshr_b32 s13, s1, 6
s_mov_b32 s19, 0
s_add_nc_u64 s[26:27], s[14:15], s[56:57]
s_mov_b32 s24, 1
s_mov_b32 s16, 8
s_mov_b32 s12, 0x7d10000
s_mov_b32 s17, s21
s_mov_b32 s18, s22
s_sub_co_i32 s3, s10, s3
s_or_b32 s13, s13, s1
s_add_co_i32 s10, s3, 0x200
s_lshl1_add_u32 s1, s13, 0
s_max_i32 s54, s10, 0
s_lshl1_add_u32 s25, s53, s1
s_lshr_b64 s[14:15], s[54:55], 16
s_lshl_b32 s13, s54, 16
s_and_b32 s1, s14, 0x7fff
s_lshr_b32 s3, s14, 16
s_and_b32 s22, s23, 3
s_or_b32 s3, s3, s58
s_lshr_b64 s[20:21], s[10:11], 16
s_sub_co_i32 s3, s3, s35
s_lshr_b32 s11, s20, 16
s_max_i32 s3, s3, 0
s_or_b32 s11, s11, s0
s_lshl_b32 s0, s3, 16
s_lshr_b32 s3, s3, 16
s_or_b32 s14, s0, s1
s_or_b32 s15, s3, 0x2000000
s_max_i32 s11, s11, 0
s_and_b32 s1, s10, 0xffff
s_lshl_b32 s3, s20, 16
s_and_b32 s20, s11, 0x7fff0000
s_barrier_wait -1
s_wait_tensorcnt 0xa
tensor_load_to_lds s[24:27], s[12:19]
v_dual_lshrrev_b32 v1, 1, v10 :: v_dual_bitop2_b32 v0, 15, v0 bitop3:0x40
s_wait_alu depctr_vm_vsrc(6)
v_mul_lo_u32 v11, s34, v0
v_lshl_or_b32 v10, v0, 10, v10
v_or_b32_e32 v12, s52, v0
v_or_b32_e32 v13, s2, v1
v_add_lshl_u32 v1, v11, v1, 1
v_lshl_add_u32 v0, v0, 4, v10
v_cmp_gt_i32_e32 vcc_lo, s8, v12
v_cmp_gt_i32_e64 s0, s9, v13
s_mulk_i32 s22, 0x4100
s_or_b32 s3, s3, s1
s_add_co_i32 s25, s25, 0x103f0
s_max_i32 s10, s3, 0
s_add_nc_u64 s[26:27], s[40:41], s[4:5]
s_lshr_b64 s[4:5], s[10:11], 16
s_lshl_b32 s13, s10, 16
s_and_b32 s1, s4, 0x7fff
s_lshr_b32 s3, s4, 16
s_mov_b32 s17, s29
s_or_b32 s3, s3, s20
s_mov_b32 s18, s30
s_sub_co_i32 s3, s3, s35
s_lshl_b32 s4, s23, 13
s_max_i32 s3, s3, 0
s_add_co_i32 s5, s4, 0x2000
s_lshl_b32 s8, s3, 16
s_lshr_b32 s3, s3, 16
s_or_b32 s14, s8, s1
s_or_b32 s15, s3, 0x2000000
s_and_b32 s1, s5, 0x6000
s_wait_tensorcnt 0xa
tensor_load_to_lds s[24:27], s[12:19]
v_add3_u32 v126, 0, s22, v0
v_add_nc_u32_e32 v170, 0x103f0, v126
s_wait_tensorcnt 0x6
s_barrier_signal -1
s_lshr_b32 s3, s1, 6
s_and_b32 s5, s4, 0x6000
s_or_b32 s3, s3, s1
s_xor_b32 s1, s5, 0x4000
s_lshl_b32 s8, s3, 1
s_lshr_b32 s3, s1, 6
s_ashr_i32 s53, s52, 31
s_or_b32 s3, s3, s1
s_ashr_i32 s35, s34, 31
s_lshl_b32 s1, s3, 1
s_addk_co_i32 s4, 0x6000
s_ashr_i32 s3, s2, 31
s_and_b32 s9, s4, 0x6000
s_mul_u64 s[4:5], s[52:53], s[34:35]
v_add3_u32 v171, 0, s8, v0
v_add3_u32 v172, 0, s1, v0
v_add_nc_u32_e32 v173, 0x103f0, v171
v_add_nc_u32_e32 v174, 0x103f0, v172
s_lshr_b32 s1, s9, 6
s_lshl_b64 s[2:3], s[2:3], 1
s_or_b32 s1, s1, s9
s_lshl_b64 s[4:5], s[4:5], 1
s_lshl_b32 s1, s1, 1
s_add_nc_u64 s[4:5], s[6:7], s[4:5]
v_add3_u32 v0, 0, s1, v0
v_add_nc_u32_e32 v175, 0x103f0, v0
s_barrier_wait -1
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v126
ds_load_b128 v[14:17], v126 offset:32
ds_load_b128 v[18:21], v170
ds_load_b128 v[22:25], v170 offset:32
ds_load_b128 v[26:29], v126 offset:64
ds_load_b128 v[30:33], v126 offset:96
ds_load_b128 v[34:37], v170 offset:64
ds_load_b128 v[38:41], v170 offset:96
ds_load_b128 v[42:45], v126 offset:128
ds_load_b128 v[46:49], v126 offset:160
ds_load_b128 v[50:53], v126 offset:192
ds_load_b128 v[54:57], v126 offset:224
ds_load_b128 v[58:61], v126 offset:256
ds_load_b128 v[62:65], v126 offset:288
ds_load_b128 v[66:69], v126 offset:320
ds_load_b128 v[70:73], v126 offset:352
s_add_nc_u64 s[2:3], s[4:5], s[2:3]
s_and_b32 s0, vcc_lo, s0
s_or_b64 s[16:17], s[2:3], 0xfc00000000000000
s_cmp_eq_u32 s33, 0
s_mov_b32 s18, 0xffffff
s_cselect_b32 s1, -1, 0
s_and_b32 vcc_lo, s1, s0
v_cndmask_b32_e32 v176, 0x80000000, v1, vcc_lo
ds_load_b128 v[74:77], v126 offset:384
ds_load_b128 v[78:81], v126 offset:416
ds_load_b128 v[82:85], v126 offset:448
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[10:17], v[2:9]
s_wait_dscnt 0xb
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[26:33], v[2:9]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[10:13], v170 offset:128
ds_load_b128 v[14:17], v170 offset:160
ds_load_b128 v[18:21], v170 offset:192
ds_load_b128 v[22:25], v170 offset:224
ds_load_b128 v[86:89], v126 offset:480
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v126 offset:512
ds_load_b128 v[30:33], v126 offset:544
ds_load_b128 v[34:37], v126 offset:576
ds_load_b128 v[38:41], v126 offset:608
ds_load_b128 v[90:93], v126 offset:640
ds_load_b128 v[94:97], v126 offset:672
ds_load_b128 v[98:101], v126 offset:704
ds_load_b128 v[102:105], v126 offset:736
ds_load_b128 v[106:109], v126 offset:768
ds_load_b128 v[110:113], v126 offset:800
ds_load_b128 v[114:117], v126 offset:832
ds_load_b128 v[118:121], v126 offset:864
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[42:49], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v170 offset:256
ds_load_b128 v[14:17], v170 offset:288
ds_load_b128 v[42:45], v126 offset:896
ds_load_b128 v[46:49], v126 offset:928
ds_load_b128 v[122:125], v126 offset:960
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[126:129], v126 offset:992
ds_load_b128 v[130:133], v170 offset:320
s_wait_dscnt 0x14
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[50:57], v[2:9]
ds_load_b128 v[134:137], v170 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v170 offset:384
ds_load_b128 v[22:25], v170 offset:416
ds_load_b128 v[50:53], v170 offset:448
ds_load_b128 v[54:57], v170 offset:480
ds_load_b128 v[138:141], v170 offset:512
ds_load_b128 v[142:145], v170 offset:544
ds_load_b128 v[146:149], v170 offset:576
ds_load_b128 v[150:153], v170 offset:608
ds_load_b128 v[154:157], v170 offset:640
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[58:65], v[2:9]
ds_load_b128 v[158:161], v170 offset:672
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v170 offset:704
ds_load_b128 v[14:17], v170 offset:736
ds_load_b128 v[58:61], v170 offset:768
ds_load_b128 v[62:65], v170 offset:800
ds_load_b128 v[162:165], v170 offset:832
ds_load_b128 v[166:169], v170 offset:864
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[66:73], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[66:69], v170 offset:896
ds_load_b128 v[70:73], v170 offset:928
ds_load_b128 v[130:133], v170 offset:960
ds_load_b128 v[134:137], v170 offset:992
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[74:81], v[2:9]
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[50:57], v[82:89], v[2:9]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[138:145], v[26:33], v[2:9]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[2:9], v[146:153], v[34:41], v[2:9]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[2:9], v[154:161], v[90:97], v[2:9]
s_wait_dscnt 0x8
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[98:105], v[2:9]
s_wait_tensorcnt 0x4
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[2:9], v[58:65], v[106:113], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[162:169], v[114:121], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[66:73], v[42:49], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[122:129], v[2:9]
s_barrier_wait -1
s_wait_alu depctr_va_vdst(4)
ds_load_b128 v[10:13], v171
ds_load_b128 v[14:17], v171 offset:32
ds_load_b128 v[18:21], v173
ds_load_b128 v[22:25], v173 offset:32
ds_load_b128 v[26:29], v171 offset:64
ds_load_b128 v[30:33], v171 offset:96
ds_load_b128 v[34:37], v173 offset:64
ds_load_b128 v[38:41], v173 offset:96
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[42:45], v171 offset:128
ds_load_b128 v[46:49], v171 offset:160
ds_load_b128 v[50:53], v171 offset:192
ds_load_b128 v[54:57], v171 offset:224
ds_load_b128 v[58:61], v171 offset:256
ds_load_b128 v[62:65], v171 offset:288
ds_load_b128 v[66:69], v171 offset:320
ds_load_b128 v[70:73], v171 offset:352
ds_load_b128 v[74:77], v171 offset:384
ds_load_b128 v[78:81], v171 offset:416
ds_load_b128 v[82:85], v171 offset:448
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[10:17], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v173 offset:128
ds_load_b128 v[14:17], v173 offset:160
ds_load_b128 v[86:89], v171 offset:480
ds_load_b128 v[18:21], v171 offset:512
ds_load_b128 v[22:25], v171 offset:544
ds_load_b128 v[90:93], v171 offset:576
ds_load_b128 v[94:97], v171 offset:608
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[26:33], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v173 offset:192
ds_load_b128 v[30:33], v173 offset:224
ds_load_b128 v[34:37], v171 offset:640
ds_load_b128 v[38:41], v171 offset:672
ds_load_b128 v[98:101], v171 offset:704
ds_load_b128 v[102:105], v171 offset:736
ds_load_b128 v[106:109], v171 offset:768
ds_load_b128 v[110:113], v171 offset:800
ds_load_b128 v[114:117], v171 offset:832
ds_load_b128 v[118:121], v171 offset:864
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[42:49], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v173 offset:256
ds_load_b128 v[14:17], v173 offset:288
ds_load_b128 v[42:45], v171 offset:896
ds_load_b128 v[46:49], v171 offset:928
ds_load_b128 v[122:125], v171 offset:960
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[126:129], v171 offset:992
ds_load_b128 v[130:133], v173 offset:320
s_wait_dscnt 0xf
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
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[58:65], v[2:9]
ds_load_b128 v[158:161], v173 offset:672
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v173 offset:704
ds_load_b128 v[14:17], v173 offset:736
ds_load_b128 v[58:61], v173 offset:768
ds_load_b128 v[62:65], v173 offset:800
ds_load_b128 v[162:165], v173 offset:832
ds_load_b128 v[166:169], v173 offset:864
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
ds_load_b128 v[18:21], v174
ds_load_b128 v[22:25], v174 offset:32
ds_load_b128 v[26:29], v172 offset:64
ds_load_b128 v[30:33], v172 offset:96
ds_load_b128 v[34:37], v174 offset:64
ds_load_b128 v[38:41], v174 offset:96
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
ds_load_b128 v[10:13], v174 offset:128
ds_load_b128 v[14:17], v174 offset:160
ds_load_b128 v[18:21], v172 offset:512
ds_load_b128 v[22:25], v172 offset:544
ds_load_b128 v[90:93], v172 offset:576
ds_load_b128 v[94:97], v172 offset:608
ds_load_b128 v[98:101], v172 offset:640
s_wait_dscnt 0x13
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[26:33], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v174 offset:192
ds_load_b128 v[30:33], v174 offset:224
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
ds_load_b128 v[10:13], v174 offset:256
ds_load_b128 v[14:17], v174 offset:288
ds_load_b128 v[42:45], v172 offset:960
ds_load_b128 v[46:49], v172 offset:992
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
s_wait_tensorcnt 0x0
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[2:9], v[66:73], v[122:129], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[42:49], v[2:9]
s_barrier_wait -1
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[10:13], v0
ds_load_b128 v[14:17], v0 offset:32
ds_load_b128 v[18:21], v175
ds_load_b128 v[22:25], v175 offset:32
ds_load_b128 v[26:29], v0 offset:64
ds_load_b128 v[30:33], v0 offset:96
ds_load_b128 v[34:37], v175 offset:64
ds_load_b128 v[38:41], v175 offset:96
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
ds_load_b128 v[10:13], v175 offset:128
ds_load_b128 v[14:17], v175 offset:160
ds_load_b128 v[18:21], v0 offset:512
ds_load_b128 v[22:25], v0 offset:544
ds_load_b128 v[90:93], v0 offset:576
ds_load_b128 v[94:97], v0 offset:608
ds_load_b128 v[98:101], v0 offset:640
s_wait_dscnt 0x13
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[26:33], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v175 offset:192
ds_load_b128 v[30:33], v175 offset:224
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
ds_load_b128 v[10:13], v175 offset:256
ds_load_b128 v[14:17], v175 offset:288
ds_load_b128 v[42:45], v0 offset:960
ds_load_b128 v[46:49], v0 offset:992
ds_load_b128 v[130:133], v175 offset:320
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[50:57], v[2:9]
ds_load_b128 v[134:137], v175 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v175 offset:384
ds_load_b128 v[30:33], v175 offset:416
ds_load_b128 v[50:53], v175 offset:448
ds_load_b128 v[54:57], v175 offset:480
ds_load_b128 v[138:141], v175 offset:512
ds_load_b128 v[142:145], v175 offset:544
ds_load_b128 v[146:149], v175 offset:576
ds_load_b128 v[150:153], v175 offset:608
ds_load_b128 v[154:157], v175 offset:640
ds_load_b128 v[158:161], v175 offset:672
ds_load_b128 v[162:165], v175 offset:704
ds_load_b128 v[166:169], v175 offset:736
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[58:65], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v175 offset:768
ds_load_b128 v[14:17], v175 offset:800
ds_load_b128 v[58:61], v175 offset:832
ds_load_b128 v[62:65], v175 offset:864
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[66:73], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[66:69], v175 offset:896
ds_load_b128 v[70:73], v175 offset:928
ds_load_b128 v[130:133], v175 offset:960
ds_load_b128 v[134:137], v175 offset:992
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
buffer_store_b128 v[0:3], v176, s[16:19], null offen
s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
s_endpgm
"""
