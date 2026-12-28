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
s_add_co_i32 s0, s8, 31
s_bfe_u32 s35, ttmp8, 0x50019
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
s_cvt_f32_u32 s15, s13
s_mov_b32 s14, s17
s_mov_b32 s23, s19
s_xor_b32 s18, ttmp9, s1
v_s_rcp_f32 s15, s15
v_and_b32_e32 v1, 16, v0
s_ashr_i32 s21, s18, 31
s_delay_alu instid0(TRANS32_DEP_1)
s_mul_f32 s15, s15, 0x4f7ffffe
s_sub_co_i32 s18, 0, s13
s_mov_b32 s30, s25
s_mov_b32 s28, s0
s_cvt_u32_f32 s15, s15
s_mov_b32 s20, s12
s_mov_b32 s24, s16
s_mov_b32 s27, s19
s_mul_i32 s18, s18, s15
s_mov_b32 s48, s0
s_mul_hi_u32 s18, s15, s18
s_mov_b32 s44, s0
s_add_co_i32 s15, s15, s18
s_mov_b32 s40, s0
s_mul_hi_u32 s15, s11, s15
s_mov_b32 s36, s0
s_mul_i32 s18, s15, s13
s_add_co_i32 s22, s15, 1
s_sub_co_i32 s11, s11, s18
s_delay_alu instid0(SALU_CYCLE_1)
s_sub_co_i32 s18, s11, s13
s_cmp_ge_u32 s11, s13
s_cselect_b32 s15, s22, s15
s_cselect_b32 s11, s18, s11
s_add_co_i32 s18, s15, 1
s_cmp_ge_u32 s11, s13
s_cselect_b32 s11, s18, s15
s_ashr_i32 s13, s17, 31
s_max_i32 s56, s10, 0
s_and_b32 s22, s35, 3
s_xor_b32 s11, s11, s21
s_and_b32 s18, s13, 0xffff
s_sub_co_i32 s11, s11, s21
s_mov_b32 s15, s18
s_mul_i32 s1, s11, s1
s_lshl_b32 s33, s22, 3
s_sub_co_i32 s1, ttmp9, s1
s_mul_i32 s53, s22, 0x840
s_lshl_b32 s52, s1, 5
s_lshl1_add_u32 s1, s53, 0
s_mul_i32 s38, s52, s17
s_sub_co_i32 s13, s8, s52
s_ashr_i32 s39, s38, 31
s_max_i32 s57, s13, 0
s_lshl_b64 s[38:39], s[38:39], 1
s_lshr_b64 s[42:43], s[56:57], 16
s_add_nc_u64 s[38:39], s[2:3], s[38:39]
s_and_b32 s21, s42, 0x7fff
s_bitset1_b32 s39, 31
s_lshr_b32 s2, s42, 16
s_and_b32 s55, s57, 0x7fff0000
s_lshl_b32 s22, s22, 4
s_or_b32 s2, s2, s55
s_mul_u64 s[58:59], s[14:15], s[22:23]
s_sub_co_i32 s13, s2, s33
s_add_nc_u64 s[2:3], s[38:39], s[58:59]
s_max_i32 s14, s13, 0
s_lshl_b32 s13, s56, 16
s_lshl_b32 s15, s14, 16
s_lshr_b32 s26, s14, 16
s_or_b32 s14, s15, s21
s_or_b32 s15, s26, 0x1000000
s_ashr_i32 s21, s25, 31
tensor_load_to_lds s[0:3], s[12:19]
s_lshl_b32 s54, s11, 5
s_and_b32 s26, s21, 0xffff
s_mul_i32 s2, s54, s25
s_sub_co_i32 s11, s9, s54
s_ashr_i32 s3, s2, 31
s_mov_b32 s31, s26
s_lshl_b64 s[2:3], s[2:3], 1
s_max_i32 s43, s11, 0
s_add_nc_u64 s[2:3], s[4:5], s[2:3]
s_mov_b32 s42, s56
s_bitset1_b32 s3, 31
s_lshr_b64 s[4:5], s[42:43], 16
s_and_b32 s0, s43, 0x7fff0000
s_and_b32 s37, s4, 0x7fff
s_lshr_b32 s4, s4, 16
s_add_co_i32 s29, s1, 0x107f0
s_or_b32 s0, s4, s0
s_mul_u64 s[4:5], s[30:31], s[22:23]
s_sub_co_i32 s0, s0, s33
s_add_nc_u64 s[30:31], s[2:3], s[4:5]
s_max_i32 s0, s0, 0
s_mov_b32 s21, s13
s_lshl_b32 s22, s0, 16
s_lshr_b32 s0, s0, 16
s_or_b32 s22, s22, s37
s_or_b32 s23, s0, 0x1000000
s_add_co_i32 s56, s10, 0xff
s_wait_tensorcnt 0xa
tensor_load_to_lds s[28:31], s[20:27]
s_add_nc_u64 s[30:31], s[38:39], 0x200
s_add_co_i32 s49, s1, 0x4200
s_add_nc_u64 s[50:51], s[30:31], s[58:59]
s_ashr_i32 s0, s56, 31
s_wait_tensorcnt 0xa
tensor_load_to_lds s[48:51], s[12:19]
s_add_nc_u64 s[2:3], s[2:3], 0x200
s_add_co_i32 s45, s1, 0x149f0
s_add_nc_u64 s[46:47], s[2:3], s[4:5]
s_lshr_b32 s0, s0, 24
s_wait_tensorcnt 0xa
tensor_load_to_lds s[44:47], s[20:27]
s_add_co_i32 s41, s1, 0x8400
s_add_nc_u64 s[30:31], s[30:31], 0x200
s_add_co_i32 s37, s1, 0x18bf0
s_add_nc_u64 s[42:43], s[30:31], s[58:59]
s_add_co_i32 s0, s56, s0
s_wait_tensorcnt 0xa
tensor_load_to_lds s[40:43], s[12:19]
s_add_nc_u64 s[40:41], s[2:3], 0x200
s_add_nc_u64 s[2:3], s[30:31], 0x200
s_add_nc_u64 s[38:39], s[40:41], s[4:5]
s_add_nc_u64 s[30:31], s[40:41], 0x200
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[20:27]
s_cmp_gt_i32 s56, 0x4ff
s_cbranch_scc1 .Lp0103_gluon_band_bb0_2
s_lshl_b32 s20, s35, 13
v_and_b32_e32 v2, 16, v0
s_and_b32 s21, s20, 0x2000
s_mov_b32 s20, 0
v_mov_b32_e32 v10, s21
s_branch .Lp0103_gluon_band_bb0_3
.Lp0103_gluon_band_bb0_2:
s_mov_b32 s20, -1
.Lp0103_gluon_band_bb0_3:
s_and_b32 s42, s11, 0xffff0000
s_ashr_i32 s0, s0, 8
s_and_b32 s20, s20, exec_lo
s_cselect_b32 s20, 1, 0
s_delay_alu instid0(SALU_CYCLE_1)
s_cmp_lg_u32 s20, 1
s_cbranch_scc1 .Lp0103_gluon_band_bb0_8
s_lshr_b64 s[22:23], s[10:11], 16
s_mov_b32 s27, 0
s_lshl_b32 s21, s10, 16
s_mov_b32 s24, 8
s_mov_b32 s20, 0x7910000
s_lshl_b32 s23, s35, 13
s_lshl_b32 s38, s35, 12
s_max_i32 s45, s0, 5
s_lshr_b32 s36, s22, 16
s_lshl_b32 s22, s22, 16
s_and_b32 s43, s23, 0x2000
s_add_co_i32 s28, s45, -4
s_or_b32 s36, s36, s42
v_lshlrev_b32_e32 v2, 9, v0
s_max_i32 s23, s36, 0
s_delay_alu instid0(SALU_CYCLE_1)
s_lshr_b64 s[36:37], s[22:23], 16
s_and_b32 s22, s23, 0x7fff0000
s_and_b32 s23, s36, 0x7fff
s_lshr_b32 s36, s36, 16
v_bitop3_b32 v2, v2, 0x1e10, v0 bitop3:0xc8
s_or_b32 s36, s36, s22
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_sub_co_i32 s22, s36, s33
s_max_i32 s22, s22, 0
s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
v_and_or_b32 v3, 0x2000, s38, v2
v_dual_lshrrev_b32 v4, 5, v3 :: v_dual_bitop2_b32 v2, s43, v2 bitop3:0x54
s_delay_alu instid0(VALU_DEP_1)
v_lshrrev_b32_e32 v5, 5, v2
s_lshl_b32 s36, s22, 16
s_lshr_b32 s37, s22, 16
s_or_b32 s22, s36, s23
s_or_b32 s23, s37, 0x1000000
v_add3_u32 v10, 0, v3, v4
v_add3_u32 v11, 0x107f0, v2, v5
s_cmp_lt_i32 s56, 0x600
s_cbranch_scc1 .Lp0103_gluon_band_bb0_9
v_mov_b32_e32 v2, 0
s_and_b32 s44, s28, -2
s_mov_b32 s46, 0
s_mov_b32 s47, 0x8000
s_mov_b32 s36, 1
v_dual_mov_b32 v3, v2 :: v_dual_mov_b32 v4, v2
v_dual_mov_b32 v5, v2 :: v_dual_mov_b32 v6, v2
v_dual_mov_b32 v7, v2 :: v_dual_mov_b32 v8, v2
v_mov_b32_e32 v9, v2
.Lp0103_gluon_band_bb0_6:
s_barrier_signal -1
s_add_co_i32 s37, s47, 0xffffe000
s_add_nc_u64 s[38:39], s[2:3], s[58:59]
s_and_b32 s37, s37, 0x6000
s_and_b32 s40, s46, 2
s_lshr_b32 s41, s37, 5
s_mul_i32 s48, s40, 0x4200
s_or_b32 s41, s41, s37
s_and_b32 s49, s47, 0x6000
s_lshl_b32 s56, s41, 1
s_add_nc_u64 s[50:51], s[2:3], 0x200
s_add_co_i32 s37, s1, s56
s_add_nc_u64 s[40:41], s[30:31], 0x200
s_add_co_i32 s46, s46, 2
s_addk_co_i32 s47, 0x4000
s_wait_alu depctr_vm_vsrc(0)
v_dual_add_nc_u32 v108, s48, v10 :: v_dual_add_nc_u32 v109, s48, v11
s_lshr_b32 s48, s49, 5
s_add_nc_u64 s[2:3], s[50:51], 0x200
s_or_b32 s48, s48, s49
s_delay_alu instid0(SALU_CYCLE_1)
s_lshl_b32 s48, s48, 1
s_barrier_wait -1
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[12:19]
s_add_nc_u64 s[38:39], s[30:31], s[4:5]
s_add_co_i32 s37, s29, s56
s_add_nc_u64 s[30:31], s[40:41], 0x200
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[20:27]
s_wait_tensorcnt 0x6
s_barrier_signal -1
s_add_co_i32 s37, s1, s48
s_add_nc_u64 s[38:39], s[50:51], s[58:59]
s_barrier_wait -1
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[12:15], v108
ds_load_b128 v[16:19], v108 offset:32
ds_load_b128 v[20:23], v109
ds_load_b128 v[24:27], v109 offset:32
ds_load_b128 v[28:31], v108 offset:64
ds_load_b128 v[32:35], v108 offset:96
ds_load_b128 v[36:39], v109 offset:64
ds_load_b128 v[40:43], v109 offset:96
ds_load_b128 v[44:47], v108 offset:128
ds_load_b128 v[48:51], v108 offset:160
ds_load_b128 v[52:55], v108 offset:192
ds_load_b128 v[56:59], v108 offset:224
ds_load_b128 v[60:63], v108 offset:256
ds_load_b128 v[64:67], v108 offset:288
ds_load_b128 v[68:71], v108 offset:320
ds_load_b128 v[72:75], v108 offset:352
ds_load_b128 v[76:79], v108 offset:384
ds_load_b128 v[80:83], v108 offset:416
ds_load_b128 v[84:87], v108 offset:448
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[20:27], v[12:19], v[2:9]
s_wait_dscnt 0xb
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[36:43], v[28:35], v[2:9]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[12:15], v109 offset:128
ds_load_b128 v[16:19], v109 offset:160
ds_load_b128 v[20:23], v109 offset:192
ds_load_b128 v[24:27], v109 offset:224
ds_load_b128 v[88:91], v108 offset:480
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[28:31], v109 offset:256
ds_load_b128 v[32:35], v109 offset:288
ds_load_b128 v[36:39], v109 offset:320
ds_load_b128 v[40:43], v109 offset:352
ds_load_b128 v[92:95], v109 offset:384
ds_load_b128 v[96:99], v109 offset:416
ds_load_b128 v[100:103], v109 offset:448
ds_load_b128 v[104:107], v109 offset:480
s_wait_dscnt 0xb
v_wmma_f32_16x16x32_bf16 v[2:9], v[12:19], v[44:51], v[2:9]
s_wait_dscnt 0x9
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_2) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[20:27], v[52:59], v[2:9]
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[2:9], v[28:35], v[60:67], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[36:43], v[68:75], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[92:99], v[76:83], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[100:107], v[84:91], v[2:9]
s_barrier_wait -1
tensor_load_to_lds s[36:39], s[12:19]
s_add_co_i32 s37, s29, s48
s_add_nc_u64 s[38:39], s[40:41], s[4:5]
s_cmp_lg_u32 s44, s46
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[20:27]
s_wait_tensorcnt 0x6
s_barrier_signal -1
s_barrier_wait -1
s_wait_alu depctr_va_vdst(5)
ds_load_b128 v[12:15], v108 offset:16896
ds_load_b128 v[16:19], v108 offset:16928
s_wait_alu depctr_va_vdst(4)
ds_load_b128 v[20:23], v109 offset:16896
ds_load_b128 v[24:27], v109 offset:16928
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[28:31], v108 offset:16960
ds_load_b128 v[32:35], v108 offset:16992
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[36:39], v109 offset:16960
ds_load_b128 v[40:43], v109 offset:16992
ds_load_b128 v[44:47], v108 offset:17024
ds_load_b128 v[48:51], v108 offset:17056
ds_load_b128 v[52:55], v108 offset:17088
ds_load_b128 v[56:59], v108 offset:17120
ds_load_b128 v[60:63], v108 offset:17152
ds_load_b128 v[64:67], v108 offset:17184
ds_load_b128 v[68:71], v108 offset:17216
ds_load_b128 v[72:75], v108 offset:17248
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[76:79], v108 offset:17280
ds_load_b128 v[80:83], v108 offset:17312
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[84:87], v108 offset:17344
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[20:27], v[12:19], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[12:15], v109 offset:17024
ds_load_b128 v[16:19], v109 offset:17056
ds_load_b128 v[88:91], v108 offset:17376
ds_load_b128 v[20:23], v109 offset:17088
ds_load_b128 v[24:27], v109 offset:17120
ds_load_b128 v[92:95], v109 offset:17152
ds_load_b128 v[96:99], v109 offset:17184
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[36:43], v[28:35], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[28:31], v109 offset:17216
ds_load_b128 v[32:35], v109 offset:17248
ds_load_b128 v[36:39], v109 offset:17280
ds_load_b128 v[40:43], v109 offset:17312
ds_load_b128 v[100:103], v109 offset:17344
ds_load_b128 v[104:107], v109 offset:17376
s_wait_dscnt 0xb
v_wmma_f32_16x16x32_bf16 v[2:9], v[12:19], v[44:51], v[2:9]
s_wait_dscnt 0x8
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[20:27], v[52:59], v[2:9]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[2:9], v[92:99], v[60:67], v[2:9]
s_wait_dscnt 0x4
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[28:35], v[68:75], v[2:9]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[2:9], v[36:43], v[76:83], v[2:9]
s_wait_dscnt 0x0
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[100:107], v[84:91], v[2:9]
s_cbranch_scc1 .Lp0103_gluon_band_bb0_6
s_add_co_i32 s36, s46, 3
s_bitcmp1_b32 s45, 0
s_cselect_b32 s37, -1, 0
s_delay_alu instid0(SALU_CYCLE_1)
s_and_b32 vcc_lo, exec_lo, s37
s_cbranch_vccnz .Lp0103_gluon_band_bb0_10
s_branch .Lp0103_gluon_band_bb0_11
.Lp0103_gluon_band_bb0_8:
v_dual_mov_b32 v9, 0 :: v_dual_mov_b32 v1, v2
s_movk_i32 s1, 0x6000
s_mov_b32 s28, s19
s_delay_alu instid0(VALU_DEP_1)
v_dual_mov_b32 v8, v9 :: v_dual_mov_b32 v7, v9
v_dual_mov_b32 v6, v9 :: v_dual_mov_b32 v5, v9
v_dual_mov_b32 v4, v9 :: v_dual_mov_b32 v3, v9
v_mov_b32_e32 v2, v9
s_branch .Lp0103_gluon_band_bb0_12
.Lp0103_gluon_band_bb0_9:
v_mov_b32_e32 v9, 0
s_mov_b32 s36, 3
s_mov_b32 s44, s27
s_delay_alu instid0(VALU_DEP_1)
v_dual_mov_b32 v8, v9 :: v_dual_mov_b32 v7, v9
v_dual_mov_b32 v6, v9 :: v_dual_mov_b32 v5, v9
v_dual_mov_b32 v4, v9 :: v_dual_mov_b32 v3, v9
v_mov_b32_e32 v2, v9
s_cbranch_execz .Lp0103_gluon_band_bb0_11
.Lp0103_gluon_band_bb0_10:
s_barrier_signal -1
s_and_b32 s37, s44, 3
s_add_nc_u64 s[46:47], s[2:3], s[58:59]
s_mulk_i32 s37, 0x4200
s_lshl_b32 s38, s36, 13
s_mov_b32 s44, 1
s_and_b32 s38, s38, 0x6000
s_add_nc_u64 s[2:3], s[2:3], 0x200
s_lshr_b32 s39, s38, 5
v_nop
v_nop
v_nop
v_nop
v_dual_add_nc_u32 v86, s37, v10 :: v_dual_add_nc_u32 v102, s37, v11
s_or_b32 s39, s39, s38
s_add_co_i32 s36, s36, 1
s_lshl_b32 s37, s39, 1
s_delay_alu instid0(SALU_CYCLE_1)
s_add_co_i32 s45, s1, s37
s_barrier_wait -1
s_wait_tensorcnt 0xa
tensor_load_to_lds s[44:47], s[12:19]
s_add_nc_u64 s[46:47], s[30:31], s[4:5]
s_add_co_i32 s45, s29, s37
s_add_nc_u64 s[30:31], s[30:31], 0x200
s_wait_tensorcnt 0xa
tensor_load_to_lds s[44:47], s[20:27]
s_wait_tensorcnt 0x6
s_barrier_signal -1
s_barrier_wait -1
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v86
ds_load_b128 v[14:17], v86 offset:32
ds_load_b128 v[18:21], v102
ds_load_b128 v[22:25], v102 offset:32
ds_load_b128 v[26:29], v86 offset:64
ds_load_b128 v[30:33], v86 offset:96
ds_load_b128 v[34:37], v102 offset:64
ds_load_b128 v[38:41], v102 offset:96
ds_load_b128 v[42:45], v86 offset:128
ds_load_b128 v[46:49], v86 offset:160
ds_load_b128 v[50:53], v86 offset:192
ds_load_b128 v[54:57], v86 offset:224
ds_load_b128 v[58:61], v86 offset:256
ds_load_b128 v[62:65], v86 offset:288
ds_load_b128 v[66:69], v86 offset:320
ds_load_b128 v[70:73], v86 offset:352
ds_load_b128 v[74:77], v86 offset:384
ds_load_b128 v[78:81], v86 offset:416
ds_load_b128 v[82:85], v86 offset:448
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[10:17], v[2:9]
s_wait_dscnt 0xb
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[26:33], v[2:9]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[10:13], v102 offset:128
ds_load_b128 v[14:17], v102 offset:160
ds_load_b128 v[18:21], v102 offset:192
ds_load_b128 v[22:25], v102 offset:224
s_wait_alu depctr_vm_vsrc(4)
ds_load_b128 v[86:89], v86 offset:480
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v102 offset:256
ds_load_b128 v[30:33], v102 offset:288
ds_load_b128 v[34:37], v102 offset:320
ds_load_b128 v[38:41], v102 offset:352
ds_load_b128 v[90:93], v102 offset:384
ds_load_b128 v[94:97], v102 offset:416
ds_load_b128 v[98:101], v102 offset:448
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[102:105], v102 offset:480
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
s_lshl_b32 s1, s36, 13
v_mov_b32_e32 v10, s43
s_and_b32 s1, s1, 0x6000
.Lp0103_gluon_band_bb0_12:
s_barrier_signal -1
s_lshl_b32 s22, s35, 5
s_mov_b32 s16, 8
s_and_b32 s23, s22, 64
s_lshl_b32 s13, s0, 8
s_lshr_b32 s14, s1, 5
s_mov_b32 s19, 0
s_add_nc_u64 s[2:3], s[2:3], s[58:59]
s_mov_b32 s0, 1
s_mov_b32 s12, 0x7910000
s_sub_co_i32 s10, s10, s13
s_or_b32 s14, s14, s1
s_addk_co_i32 s10, 0x100
s_lshl1_add_u32 s1, s14, 0
s_max_i32 s56, s10, 0
s_lshl1_add_u32 s1, s53, s1
s_lshr_b64 s[14:15], s[56:57], 16
s_lshl_b32 s13, s56, 16
s_and_b32 s15, s14, 0x7fff
s_lshr_b32 s14, s14, 16
s_and_b32 s24, s28, 3
s_or_b32 s14, s14, s55
s_lshr_b64 s[20:21], s[10:11], 16
s_sub_co_i32 s11, s14, s33
s_lshr_b32 s14, s20, 16
s_max_i32 s11, s11, 0
s_or_b32 s21, s14, s42
s_lshl_b32 s14, s11, 16
s_lshr_b32 s11, s11, 16
s_or_b32 s14, s14, s15
s_or_b32 s15, s11, 0x1000000
s_max_i32 s11, s21, 0
s_and_b32 s10, s10, 0xffff
s_lshl_b32 s20, s20, 16
s_and_b32 s21, s11, 0x7fff0000
s_barrier_wait -1
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[12:19]
v_and_b32_e32 v0, 15, v0
v_and_or_b32 v11, s22, 32, v1
s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)
v_lshl_or_b32 v1, v0, 9, v1
v_lshrrev_b32_e32 v11, 1, v11
s_or_b32 s20, s20, s10
s_add_co_i32 s1, s1, 0x107f0
s_max_i32 s10, s20, 0
s_add_nc_u64 s[2:3], s[30:31], s[4:5]
s_lshr_b64 s[4:5], s[10:11], 16
s_lshl_b32 s13, s10, 16
s_and_b32 s5, s4, 0x7fff
s_lshr_b32 s4, s4, 16
s_mov_b32 s17, s25
s_or_b32 s4, s4, s21
s_mov_b32 s18, s26
s_sub_co_i32 s4, s4, s33
s_mulk_i32 s24, 0x4200
s_max_i32 s4, s4, 0
s_lshr_b32 s10, s23, 2
s_lshl_b32 s11, s4, 16
s_lshr_b32 s4, s4, 16
s_or_b32 s14, s11, s5
s_or_b32 s15, s4, 0x1000000
s_lshl_b32 s4, s28, 13
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[12:19]
v_lshl_or_b32 v12, s23, 7, v1
v_or_b32_e32 v1, v1, v10
v_or_b32_e32 v0, s10, v0
s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_3)
v_dual_lshrrev_b32 v13, 5, v12 :: v_dual_bitop2_b32 v10, s54, v11 bitop3:0x54
v_lshrrev_b32_e32 v14, 5, v1
s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_2)
v_mul_lo_u32 v15, s34, v0
v_dual_add_nc_u32 v74, v13, v12 :: v_dual_add_nc_u32 v1, v14, v1
v_or_b32_e32 v0, s52, v0
v_cmp_gt_i32_e32 vcc_lo, s9, v10
s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)
v_add_lshl_u32 v10, v15, v11, 1
v_add_nc_u32_e32 v86, s24, v74
s_wait_alu depctr_vm_vsrc(0)
v_add3_u32 v102, s24, v1, 0x107f0
v_cmp_gt_i32_e64 s0, s8, v0
s_wait_tensorcnt 0x6
s_barrier_signal -1
s_and_b32 vcc_lo, s0, vcc_lo
s_ashr_i32 s53, s52, 31
s_ashr_i32 s35, s34, 31
s_ashr_i32 s55, s54, 31
s_add_co_i32 s5, s4, 0x2000
s_and_b32 s8, s4, 0x6000
s_addk_co_i32 s4, 0x6000
s_mul_u64 s[0:1], s[52:53], s[34:35]
s_lshl_b64 s[2:3], s[54:55], 1
s_and_b32 s5, s5, 0x6000
s_xor_b32 s8, s8, 0x4000
s_and_b32 s4, s4, 0x6000
v_cndmask_b32_e32 v106, 0x80000000, v10, vcc_lo
s_lshr_b32 s9, s5, 5
s_lshr_b32 s10, s8, 5
s_or_b32 s9, s9, s5
s_or_b32 s10, s10, s8
s_lshl1_add_u32 s5, s9, 0
s_lshl1_add_u32 s8, s10, 0
v_add_nc_u32_e32 v0, s5, v74
v_add3_u32 v107, s5, v1, 0x107f0
v_add_nc_u32_e32 v108, s8, v74
v_add3_u32 v109, s8, v1, 0x107f0
s_barrier_wait -1
s_lshr_b32 s5, s4, 5
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v86
s_or_b32 s5, s5, s4
ds_load_b128 v[14:17], v86 offset:32
s_lshl1_add_u32 s4, s5, 0
ds_load_b128 v[18:21], v102
ds_load_b128 v[22:25], v102 offset:32
ds_load_b128 v[26:29], v86 offset:64
ds_load_b128 v[30:33], v86 offset:96
ds_load_b128 v[34:37], v102 offset:64
ds_load_b128 v[38:41], v102 offset:96
ds_load_b128 v[42:45], v86 offset:128
ds_load_b128 v[46:49], v86 offset:160
ds_load_b128 v[50:53], v86 offset:192
ds_load_b128 v[54:57], v86 offset:224
ds_load_b128 v[58:61], v86 offset:256
ds_load_b128 v[62:65], v86 offset:288
ds_load_b128 v[66:69], v86 offset:320
ds_load_b128 v[70:73], v86 offset:352
v_add_nc_u32_e32 v110, s4, v74
v_add3_u32 v1, s4, v1, 0x107f0
s_lshl_b64 s[0:1], s[0:1], 1
s_mov_b32 s18, 0xffffff
s_add_nc_u64 s[0:1], s[6:7], s[0:1]
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_add_nc_u64 s[0:1], s[0:1], s[2:3]
s_or_b64 s[16:17], s[0:1], 0xfc00000000000000
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[74:77], v86 offset:384
ds_load_b128 v[78:81], v86 offset:416
ds_load_b128 v[82:85], v86 offset:448
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[10:17], v[2:9]
s_wait_dscnt 0xb
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[26:33], v[2:9]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[10:13], v102 offset:128
ds_load_b128 v[14:17], v102 offset:160
ds_load_b128 v[18:21], v102 offset:192
ds_load_b128 v[22:25], v102 offset:224
s_wait_alu depctr_vm_vsrc(4)
ds_load_b128 v[86:89], v86 offset:480
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v102 offset:256
ds_load_b128 v[30:33], v102 offset:288
ds_load_b128 v[34:37], v102 offset:320
ds_load_b128 v[38:41], v102 offset:352
ds_load_b128 v[90:93], v102 offset:384
ds_load_b128 v[94:97], v102 offset:416
ds_load_b128 v[98:101], v102 offset:448
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[102:105], v102 offset:480
s_wait_dscnt 0xb
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[42:49], v[2:9]
s_wait_dscnt 0x9
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_3) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[50:57], v[2:9]
s_wait_tensorcnt 0x4
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[58:65], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[66:73], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[90:97], v[74:81], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[98:105], v[82:89], v[2:9]
s_barrier_wait -1
s_wait_alu depctr_va_vdst(5)
ds_load_b128 v[10:13], v0
ds_load_b128 v[14:17], v0 offset:32
s_wait_alu depctr_va_vdst(4)
ds_load_b128 v[18:21], v107
ds_load_b128 v[22:25], v107 offset:32
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[26:29], v0 offset:64
ds_load_b128 v[30:33], v0 offset:96
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[34:37], v107 offset:64
ds_load_b128 v[38:41], v107 offset:96
ds_load_b128 v[42:45], v0 offset:128
ds_load_b128 v[46:49], v0 offset:160
ds_load_b128 v[50:53], v0 offset:192
ds_load_b128 v[54:57], v0 offset:224
ds_load_b128 v[58:61], v0 offset:256
ds_load_b128 v[62:65], v0 offset:288
ds_load_b128 v[66:69], v0 offset:320
ds_load_b128 v[70:73], v0 offset:352
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[74:77], v0 offset:384
ds_load_b128 v[78:81], v0 offset:416
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[82:85], v0 offset:448
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[10:17], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v107 offset:128
ds_load_b128 v[14:17], v107 offset:160
ds_load_b128 v[86:89], v0 offset:480
ds_load_b128 v[18:21], v107 offset:192
ds_load_b128 v[22:25], v107 offset:224
ds_load_b128 v[90:93], v107 offset:256
ds_load_b128 v[94:97], v107 offset:288
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[26:33], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v107 offset:320
ds_load_b128 v[30:33], v107 offset:352
ds_load_b128 v[34:37], v107 offset:384
ds_load_b128 v[38:41], v107 offset:416
ds_load_b128 v[98:101], v107 offset:448
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[102:105], v107 offset:480
s_wait_dscnt 0xb
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[42:49], v[2:9]
s_wait_dscnt 0x8
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_3) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[50:57], v[2:9]
s_wait_tensorcnt 0x2
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[2:9], v[90:97], v[58:65], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[66:73], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[74:81], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[98:105], v[82:89], v[2:9]
s_barrier_wait -1
s_wait_alu depctr_va_vdst(5)
ds_load_b128 v[10:13], v108
ds_load_b128 v[14:17], v108 offset:32
s_wait_alu depctr_va_vdst(4)
ds_load_b128 v[18:21], v109
ds_load_b128 v[22:25], v109 offset:32
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[26:29], v108 offset:64
ds_load_b128 v[30:33], v108 offset:96
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[34:37], v109 offset:64
ds_load_b128 v[38:41], v109 offset:96
ds_load_b128 v[42:45], v108 offset:128
ds_load_b128 v[46:49], v108 offset:160
ds_load_b128 v[50:53], v108 offset:192
ds_load_b128 v[54:57], v108 offset:224
ds_load_b128 v[58:61], v108 offset:256
ds_load_b128 v[62:65], v108 offset:288
ds_load_b128 v[66:69], v108 offset:320
ds_load_b128 v[70:73], v108 offset:352
ds_load_b128 v[74:77], v108 offset:384
ds_load_b128 v[78:81], v108 offset:416
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[82:85], v108 offset:448
ds_load_b128 v[86:89], v108 offset:480
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[10:17], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v109 offset:128
ds_load_b128 v[14:17], v109 offset:160
ds_load_b128 v[18:21], v109 offset:192
ds_load_b128 v[22:25], v109 offset:224
ds_load_b128 v[90:93], v109 offset:256
ds_load_b128 v[94:97], v109 offset:288
ds_load_b128 v[98:101], v109 offset:320
s_wait_dscnt 0x13
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[26:33], v[2:9]
ds_load_b128 v[102:105], v109 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v109 offset:384
ds_load_b128 v[30:33], v109 offset:416
ds_load_b128 v[34:37], v109 offset:448
ds_load_b128 v[38:41], v109 offset:480
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[42:49], v[2:9]
s_wait_dscnt 0x8
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_3) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[50:57], v[2:9]
s_wait_tensorcnt 0x0
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[2:9], v[90:97], v[58:65], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[98:105], v[66:73], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[74:81], v[2:9]
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[82:89], v[2:9]
s_barrier_wait -1
s_wait_alu depctr_va_vdst(5)
ds_load_b128 v[10:13], v110
ds_load_b128 v[14:17], v110 offset:32
s_wait_alu depctr_va_vdst(4)
ds_load_b128 v[18:21], v1
ds_load_b128 v[22:25], v1 offset:32
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[26:29], v110 offset:64
ds_load_b128 v[30:33], v110 offset:96
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[34:37], v1 offset:64
ds_load_b128 v[38:41], v1 offset:96
ds_load_b128 v[42:45], v110 offset:128
ds_load_b128 v[46:49], v110 offset:160
ds_load_b128 v[50:53], v110 offset:192
ds_load_b128 v[54:57], v110 offset:224
ds_load_b128 v[58:61], v110 offset:256
ds_load_b128 v[62:65], v110 offset:288
ds_load_b128 v[66:69], v110 offset:320
ds_load_b128 v[70:73], v110 offset:352
ds_load_b128 v[74:77], v110 offset:384
ds_load_b128 v[78:81], v110 offset:416
ds_load_b128 v[82:85], v110 offset:448
ds_load_b128 v[86:89], v110 offset:480
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[10:17], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v1 offset:128
ds_load_b128 v[14:17], v1 offset:160
ds_load_b128 v[18:21], v1 offset:192
ds_load_b128 v[22:25], v1 offset:224
ds_load_b128 v[90:93], v1 offset:256
ds_load_b128 v[94:97], v1 offset:288
ds_load_b128 v[98:101], v1 offset:320
s_wait_dscnt 0x13
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[26:33], v[2:9]
ds_load_b128 v[102:105], v1 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v1 offset:384
ds_load_b128 v[30:33], v1 offset:416
ds_load_b128 v[34:37], v1 offset:448
ds_load_b128 v[38:41], v1 offset:480
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[42:49], v[2:9]
s_wait_dscnt 0x8
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[50:57], v[2:9]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[2:9], v[90:97], v[58:65], v[2:9]
s_wait_dscnt 0x4
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[98:105], v[66:73], v[2:9]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33], v[74:81], v[2:9]
s_wait_dscnt 0x0
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_4) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[82:89], v[2:9]
v_nop
v_nop
v_nop
v_nop
v_cvt_pk_bf16_f32 v0, v2, v3
s_wait_alu depctr_vm_vsrc(0)
s_delay_alu instid0(TRANS32_DEP_1)
v_cvt_pk_bf16_f32 v1, v4, v5
v_cvt_pk_bf16_f32 v2, v6, v7
v_cvt_pk_bf16_f32 v3, v8, v9
s_wait_alu depctr_va_vdst(0)
buffer_store_b128 v[0:3], v106, s[16:19], null offen
s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
s_endpgm
"""
