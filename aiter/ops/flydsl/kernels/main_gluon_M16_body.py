# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Complete frozen main assembler, independently compiled by FlyDSL."""

NATIVE_BODY = r"""
s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 25, 1), 1
s_mov_b64 s[64:65], 0
v_nop
global_prefetch_b8 v0, s[64:65] scope:SCOPE_SE
s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2
s_mov_b32 s34, s13
s_mov_b32 s25, s12
s_mov_b32 s17, s11
s_add_co_i32 s0, s8, 15
s_bfe_u32 s33, ttmp8, 0x50019
s_ashr_i32 s1, s0, 31
s_abs_i32 s11, ttmp9
s_lshr_b32 s1, s1, 28
s_mov_b32 s37, 0
s_add_co_i32 s1, s0, s1
s_mov_b32 s0, -1
s_ashr_i32 s1, s1, 4
v_and_b32_e32 v1, 16, v0
s_abs_i32 s12, s1
s_xor_b32 s13, ttmp9, s1
s_cvt_f32_u32 s14, s12
s_ashr_i32 s13, s13, 31
s_sub_co_i32 s15, 0, s12
v_s_rcp_f32 s14, s14
s_mul_f32 s14, s14, 0x4f7ffffe
s_cvt_u32_f32 s14, s14
s_mul_i32 s15, s15, s14
s_mul_hi_u32 s15, s14, s15
s_add_co_i32 s14, s14, s15
s_mul_hi_u32 s14, s11, s14
s_mul_i32 s15, s14, s12
s_add_co_i32 s16, s14, 1
s_sub_co_i32 s11, s11, s15
s_sub_co_i32 s15, s11, s12
s_cmp_ge_u32 s11, s12
s_cselect_b32 s14, s16, s14
s_cselect_b32 s11, s15, s11
s_add_co_i32 s15, s14, 1
s_cmp_ge_u32 s11, s12
s_cselect_b32 s11, s15, s14
s_ashr_i32 s12, s17, 31
s_ashr_i32 s14, s25, 31
s_add_co_i32 s16, s10, 0x1ff
s_xor_b32 s11, s11, s13
s_and_b32 s18, s12, 0xffff
s_and_b32 s26, s14, 0xffff
s_ashr_i32 s12, s16, 31
s_sub_co_i32 s11, s11, s13
s_lshr_b32 s12, s12, 23
s_mul_i32 s1, s11, s1
s_lshl_b32 s38, s11, 5
s_add_co_i32 s13, s16, s12
s_sub_co_i32 s1, ttmp9, s1
s_mul_i32 s12, s38, s25
s_sub_co_i32 s11, s9, s38
s_ashr_i32 s52, s13, 9
s_lshl_b32 s40, s1, 4
s_ashr_i32 s13, s12, 31
s_mul_i32 s14, s40, s17
s_lshl_b64 s[12:13], s[12:13], 1
s_sub_co_i32 s1, s8, s40
s_ashr_i32 s15, s14, 31
s_add_nc_u64 s[4:5], s[4:5], s[12:13]
s_lshl_b64 s[12:13], s[14:15], 1
s_cmp_gt_i32 s16, 0x3ff
s_add_nc_u64 s[42:43], s[2:3], s[12:13]
s_cbranch_scc1 .Lp0103_gluon_M16_bb0_2
s_mov_b32 s2, s17
s_mov_b32 s3, s18
s_max_i32 s47, s1, 0
s_and_b32 s14, s33, 1
s_mov_b32 s12, s25
s_mov_b32 s13, s26
s_mov_b32 s15, s37
s_lshl_b32 s16, s33, 14
s_mov_b32 s0, 0
s_and_b32 s35, s47, 0x7fff0000
s_lshl_b32 s41, s14, 3
s_mul_i32 s46, s14, 0x2080
s_lshl_b32 s36, s14, 4
s_mul_i32 s39, s14, 0x4100
s_lshl_b32 s14, s14, 5
s_and_b32 s50, s16, 0x4000
s_mul_u64 s[48:49], s[2:3], s[36:37]
v_and_b32_e32 v10, 16, v0
s_mul_u64 s[44:45], s[12:13], s[14:15]
s_branch .Lp0103_gluon_M16_bb0_3
.Lp0103_gluon_M16_bb0_2:
.Lp0103_gluon_M16_bb0_3:
s_bitset1_b32 s43, 31
s_bitset1_b32 s5, 31
s_and_b32 s51, s11, 0xffff0000
s_add_co_i32 s52, s52, -1
s_and_b32 s0, s0, exec_lo
s_cselect_b32 s0, 1, 0
v_mov_b32_e32 v9, 0
s_cmp_lg_u32 s0, 1
s_cbranch_scc1 .Lp0103_gluon_M16_bb0_6
s_mov_b32 s24, 16
s_lshr_b64 s[2:3], s[10:11], 16
s_mov_b32 s14, s17
s_mov_b32 s15, s18
s_max_i32 s47, s1, 0
s_mov_b32 s46, s10
s_mov_b32 s0, 1
s_and_b32 s1, s33, 1
s_lshl_b32 s13, s10, 16
s_mov_b32 s16, 8
s_mov_b32 s12, 0x7d10000
s_mov_b32 s22, s25
s_mov_b32 s23, s26
s_lshl_b32 s3, s33, 14
s_max_i32 s53, s52, 1
s_lshr_b64 s[28:29], s[46:47], 16
s_and_b32 s35, s47, 0x7fff0000
s_lshl_b32 s41, s1, 3
s_mul_i32 s46, s1, 0x2080
s_lshl_b32 s36, s1, 4
s_mov_b32 s19, s37
s_lshr_b32 s29, s2, 16
s_lshl_b32 s2, s2, 16
s_mul_i32 s39, s1, 0x4100
s_lshl_b32 s30, s1, 5
s_mov_b32 s31, s37
s_mov_b32 s20, s12
s_mov_b32 s21, s13
s_mov_b32 s27, s37
s_and_b32 s50, s3, 0x4000
s_and_b32 s54, s28, 0x7fff
s_lshr_b32 s3, s28, 16
s_add_co_i32 s1, s46, 0x81f0
s_mul_u64 s[48:49], s[14:15], s[36:37]
s_or_b32 s14, s29, s51
s_add_co_i32 s29, s46, s46
s_mul_u64 s[44:45], s[22:23], s[30:31]
s_or_b32 s15, s3, s35
v_lshlrev_b32_e32 v3, 10, v0
s_max_i32 s3, s14, 0
v_mov_b32_e32 v2, 0
s_sub_co_i32 s22, s15, s41
s_lshr_b64 s[14:15], s[2:3], 16
s_and_b32 s2, s3, 0x7fff0000
s_max_i32 s3, s22, 0
s_and_b32 s22, s14, 0x7fff
s_lshr_b32 s14, s14, 16
v_and_b32_e32 v10, 0x3c00, v3
s_lshl_b32 s15, s3, 16
s_lshr_b32 s3, s3, 16
v_dual_mov_b32 v3, v2 :: v_dual_mov_b32 v4, v2
v_dual_mov_b32 v5, v2 :: v_dual_mov_b32 v6, v2
v_dual_mov_b32 v7, v2 :: v_dual_mov_b32 v8, v2
v_mov_b32_e32 v9, v2
s_or_b32 s2, s14, s2
v_or_b32_e32 v11, v10, v1
s_or_b32 s14, s15, s54
s_or_b32 s15, s3, 0x2000000
s_sub_co_i32 s2, s2, s36
v_dual_lshrrev_b32 v10, 6, v10 :: v_dual_add_nc_u32 v12, 0, v11
s_max_i32 s2, s2, 0
v_dual_add_nc_u32 v10, v12, v10 :: v_dual_bitop2_b32 v11, s50, v11 bitop3:0x54
v_dual_lshrrev_b32 v12, 6, v11 :: v_dual_add_nc_u32 v11, 0, v11
s_lshl_b32 s3, s2, 16
s_lshr_b32 s2, s2, 16
s_or_b32 s22, s3, s22
v_add_nc_u32_e32 v11, v11, v12
s_or_b32 s23, s2, 0x2000000
.Lp0103_gluon_M16_bb0_5:
s_barrier_signal -1
s_add_nc_u64 s[2:3], s[42:43], s[48:49]
s_add_nc_u64 s[30:31], s[4:5], s[44:45]
s_mov_b32 s28, s0
s_add_nc_u64 s[42:43], s[42:43], 0x400
s_add_nc_u64 s[4:5], s[4:5], 0x400
s_add_co_i32 s53, s53, -1
s_cmp_lg_u32 s53, 0
s_barrier_wait -1
tensor_load_to_lds s[0:3], s[12:19]
s_wait_tensorcnt 0xa
tensor_load_to_lds s[28:31], s[20:27]
s_wait_tensorcnt 0x0
s_barrier_signal -1
s_barrier_wait -1
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[12:15], v10 offset:33264
ds_load_b128 v[16:19], v10 offset:33296
ds_load_b128 v[20:23], v11
ds_load_b128 v[24:27], v11 offset:32
ds_load_b128 v[28:31], v10 offset:33328
ds_load_b128 v[32:35], v10 offset:33360
ds_load_b128 v[36:39], v11 offset:64
ds_load_b128 v[40:43], v11 offset:96
ds_load_b128 v[44:47], v10 offset:33392
ds_load_b128 v[48:51], v10 offset:33424
ds_load_b128 v[52:55], v10 offset:33456
ds_load_b128 v[56:59], v10 offset:33488
ds_load_b128 v[60:63], v10 offset:33520
ds_load_b128 v[64:67], v10 offset:33552
ds_load_b128 v[68:71], v10 offset:33584
ds_load_b128 v[72:75], v10 offset:33616
ds_load_b128 v[76:79], v10 offset:33648
ds_load_b128 v[80:83], v10 offset:33680
ds_load_b128 v[84:87], v10 offset:33712
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[20:27], v[12:19], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[12:15], v11 offset:128
ds_load_b128 v[16:19], v11 offset:160
ds_load_b128 v[88:91], v10 offset:33744
ds_load_b128 v[20:23], v10 offset:33776
ds_load_b128 v[24:27], v10 offset:33808
ds_load_b128 v[92:95], v10 offset:33840
ds_load_b128 v[96:99], v10 offset:33872
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[36:43], v[28:35], v[2:9]
ds_load_b128 v[100:103], v11 offset:192
ds_load_b128 v[104:107], v11 offset:224
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[28:31], v10 offset:33904
ds_load_b128 v[32:35], v10 offset:33936
ds_load_b128 v[36:39], v10 offset:33968
ds_load_b128 v[40:43], v10 offset:34000
ds_load_b128 v[108:111], v10 offset:34032
ds_load_b128 v[112:115], v10 offset:34064
ds_load_b128 v[116:119], v10 offset:34096
ds_load_b128 v[120:123], v10 offset:34128
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[12:19], v[44:51], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[12:15], v11 offset:256
ds_load_b128 v[16:19], v11 offset:288
ds_load_b128 v[44:47], v10 offset:34160
ds_load_b128 v[48:51], v10 offset:34192
ds_load_b128 v[124:127], v10 offset:34224
ds_load_b128 v[128:131], v10 offset:34256
ds_load_b128 v[132:135], v11 offset:320
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[100:107], v[52:59], v[2:9]
ds_load_b128 v[136:139], v11 offset:352
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[52:55], v11 offset:384
ds_load_b128 v[56:59], v11 offset:416
ds_load_b128 v[100:103], v11 offset:448
ds_load_b128 v[104:107], v11 offset:480
ds_load_b128 v[140:143], v11 offset:512
ds_load_b128 v[144:147], v11 offset:544
ds_load_b128 v[148:151], v11 offset:576
ds_load_b128 v[152:155], v11 offset:608
ds_load_b128 v[156:159], v11 offset:640
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[12:19], v[60:67], v[2:9]
ds_load_b128 v[160:163], v11 offset:672
ds_load_b128 v[164:167], v11 offset:704
ds_load_b128 v[168:171], v11 offset:736
ds_load_b128 v[172:175], v11 offset:768
ds_load_b128 v[176:179], v11 offset:800
ds_load_b128 v[180:183], v11 offset:832
ds_load_b128 v[184:187], v11 offset:864
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[132:139], v[68:75], v[2:9]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[12:15], v11 offset:896
ds_load_b128 v[16:19], v11 offset:928
ds_load_b128 v[60:63], v11 offset:960
ds_load_b128 v[64:67], v11 offset:992
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[52:59], v[76:83], v[2:9]
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[100:107], v[84:91], v[2:9]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[140:147], v[20:27], v[2:9]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[2:9], v[148:155], v[92:99], v[2:9]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[2:9], v[156:163], v[28:35], v[2:9]
s_wait_dscnt 0x8
v_wmma_f32_16x16x32_bf16 v[2:9], v[164:171], v[36:43], v[2:9]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[2:9], v[172:179], v[108:115], v[2:9]
s_wait_dscnt 0x4
v_wmma_f32_16x16x32_bf16 v[2:9], v[180:187], v[116:123], v[2:9]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[2:9], v[12:19], v[44:51], v[2:9]
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[2:9], v[60:67], v[124:131], v[2:9]
s_cbranch_scc1 .Lp0103_gluon_M16_bb0_5
s_branch .Lp0103_gluon_M16_bb0_7
.Lp0103_gluon_M16_bb0_6:
v_dual_mov_b32 v8, v9 :: v_dual_mov_b32 v7, v9
v_dual_mov_b32 v6, v9 :: v_dual_mov_b32 v5, v9
v_dual_mov_b32 v4, v9 :: v_dual_mov_b32 v3, v9
v_dual_mov_b32 v2, v9 :: v_dual_mov_b32 v1, v10
.Lp0103_gluon_M16_bb0_7:
s_barrier_signal -1
s_lshl_b32 s0, s52, 9
s_mov_b32 s19, 0
s_add_co_i32 s21, s46, 0x81f0
s_add_nc_u64 s[22:23], s[42:43], s[48:49]
s_mov_b32 s20, 1
s_mov_b32 s16, 8
s_mov_b32 s12, 0x7d10000
s_sub_co_i32 s10, s10, s0
s_mov_b32 s24, 16
s_max_i32 s46, s10, 0
s_lshr_b64 s[0:1], s[10:11], 16
s_lshr_b64 s[2:3], s[46:47], 16
s_lshl_b32 s13, s46, 16
s_and_b32 s1, s2, 0x7fff
s_lshr_b32 s2, s2, 16
s_lshr_b32 s3, s0, 16
s_or_b32 s2, s2, s35
s_or_b32 s3, s3, s51
s_sub_co_i32 s2, s2, s41
s_max_i32 s3, s3, 0
s_max_i32 s2, s2, 0
s_and_b32 s10, s10, 0xffff
s_lshl_b32 s11, s2, 16
s_lshr_b32 s2, s2, 16
s_or_b32 s14, s11, s1
s_or_b32 s15, s2, 0x2000000
s_lshl_b32 s0, s0, 16
s_and_b32 s1, s3, 0x7fff0000
s_or_b32 s0, s0, s10
s_lshl_b32 s27, s33, 5
s_max_i32 s2, s0, 0
s_ashr_i32 s41, s40, 31
s_lshr_b64 s[10:11], s[2:3], 16
s_ashr_i32 s35, s34, 31
s_barrier_wait -1
tensor_load_to_lds s[20:23], s[12:19]
v_and_b32_e32 v0, 15, v0
s_wait_alu depctr_vm_vsrc(6)
v_and_or_b32 v10, s27, 32, v1
s_wait_alu depctr_vm_vsrc(0)
v_mul_lo_u32 v11, s34, v0
v_lshl_or_b32 v1, v0, 10, v1
v_dual_lshrrev_b32 v10, 1, v10 :: v_dual_bitop2_b32 v12, s40, v0 bitop3:0x54
v_dual_add_nc_u32 v13, 0, v1 :: v_dual_bitop2_b32 v1, s50, v1 bitop3:0x54
v_cmp_gt_i32_e32 vcc_lo, s8, v12
v_or_b32_e32 v12, s38, v10
v_add_lshl_u32 v10, v11, v10, 1
v_lshl_add_u32 v0, v0, 4, v13
v_lshrrev_b32_e32 v1, 6, v1
v_cmp_gt_i32_e64 s0, s9, v12
v_add3_u32 v1, v13, s50, v1
s_and_b32 vcc_lo, vcc_lo, s0
s_and_b32 s0, s10, 0x7fff
s_lshr_b32 s3, s10, 16
s_add_nc_u64 s[22:23], s[4:5], s[44:45]
s_or_b32 s3, s3, s1
s_mov_b32 s21, s39
s_sub_co_i32 s1, s3, s36
s_lshl_b32 s13, s2, 16
s_max_i32 s1, s1, 0
s_mov_b32 s16, s24
s_lshl_b32 s2, s1, 16
s_lshr_b32 s1, s1, 16
s_or_b32 s14, s2, s0
s_or_b32 s15, s1, 0x2000000
s_mov_b32 s17, s25
s_mov_b32 s18, s26
s_ashr_i32 s39, s38, 31
s_wait_tensorcnt 0xa
tensor_load_to_lds s[20:23], s[12:19]
v_cndmask_b32_e32 v178, 0x80000000, v10, vcc_lo
s_mul_u64 s[0:1], s[40:41], s[34:35]
s_lshl_b64 s[2:3], s[38:39], 1
s_mov_b32 s18, 0xffffff
s_lshl_b64 s[0:1], s[0:1], 1
s_add_nc_u64 s[0:1], s[6:7], s[0:1]
s_add_nc_u64 s[0:1], s[0:1], s[2:3]
s_or_b64 s[16:17], s[0:1], 0xfc00000000000000
s_wait_tensorcnt 0x0
s_barrier_signal -1
s_barrier_wait -1
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v0 offset:33264
ds_load_b128 v[14:17], v0 offset:33296
ds_load_b128 v[18:21], v1
ds_load_b128 v[22:25], v1 offset:32
ds_load_b128 v[26:29], v0 offset:33328
ds_load_b128 v[30:33], v0 offset:33360
ds_load_b128 v[34:37], v1 offset:64
ds_load_b128 v[38:41], v1 offset:96
ds_load_b128 v[42:45], v0 offset:33392
ds_load_b128 v[46:49], v0 offset:33424
ds_load_b128 v[50:53], v0 offset:33456
ds_load_b128 v[54:57], v0 offset:33488
ds_load_b128 v[58:61], v0 offset:33520
ds_load_b128 v[62:65], v0 offset:33552
ds_load_b128 v[66:69], v0 offset:33584
ds_load_b128 v[70:73], v0 offset:33616
ds_load_b128 v[74:77], v0 offset:33648
ds_load_b128 v[78:81], v0 offset:33680
ds_load_b128 v[82:85], v0 offset:33712
ds_load_b128 v[86:89], v0 offset:33744
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[10:17], v[2:9]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[26:33], v[2:9]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[10:13], v1 offset:128
ds_load_b128 v[14:17], v1 offset:160
ds_load_b128 v[18:21], v1 offset:192
ds_load_b128 v[22:25], v1 offset:224
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v0 offset:33776
ds_load_b128 v[30:33], v0 offset:33808
ds_load_b128 v[34:37], v0 offset:33840
ds_load_b128 v[38:41], v0 offset:33872
ds_load_b128 v[90:93], v0 offset:33904
ds_load_b128 v[94:97], v0 offset:33936
ds_load_b128 v[98:101], v0 offset:33968
ds_load_b128 v[102:105], v0 offset:34000
ds_load_b128 v[106:109], v0 offset:34032
ds_load_b128 v[110:113], v0 offset:34064
ds_load_b128 v[114:117], v0 offset:34096
ds_load_b128 v[118:121], v0 offset:34128
ds_load_b128 v[122:125], v0 offset:34160
ds_load_b128 v[126:129], v0 offset:34192
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[42:49], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v1 offset:256
ds_load_b128 v[14:17], v1 offset:288
ds_load_b128 v[42:45], v0 offset:34224
ds_load_b128 v[46:49], v0 offset:34256
ds_load_b128 v[130:133], v1 offset:320
ds_load_b128 v[134:137], v1 offset:352
ds_load_b128 v[138:141], v1 offset:384
s_wait_dscnt 0x15
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[50:57], v[2:9]
ds_load_b128 v[142:145], v1 offset:416
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v1 offset:448
ds_load_b128 v[22:25], v1 offset:480
ds_load_b128 v[50:53], v1 offset:512
ds_load_b128 v[54:57], v1 offset:544
ds_load_b128 v[146:149], v1 offset:576
ds_load_b128 v[150:153], v1 offset:608
ds_load_b128 v[154:157], v1 offset:640
ds_load_b128 v[158:161], v1 offset:672
ds_load_b128 v[162:165], v1 offset:704
ds_load_b128 v[166:169], v1 offset:736
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[58:65], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v1 offset:768
ds_load_b128 v[14:17], v1 offset:800
ds_load_b128 v[58:61], v1 offset:832
ds_load_b128 v[62:65], v1 offset:864
ds_load_b128 v[170:173], v1 offset:896
s_wait_dscnt 0x11
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[66:73], v[2:9]
ds_load_b128 v[174:177], v1 offset:928
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[66:69], v1 offset:960
ds_load_b128 v[70:73], v1 offset:992
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[138:145], v[74:81], v[2:9]
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[82:89], v[2:9]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[2:9], v[50:57], v[26:33], v[2:9]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[2:9], v[146:153], v[34:41], v[2:9]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[2:9], v[154:161], v[90:97], v[2:9]
s_wait_dscnt 0x8
v_wmma_f32_16x16x32_bf16 v[2:9], v[162:169], v[98:105], v[2:9]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[106:113], v[2:9]
s_wait_dscnt 0x4
v_wmma_f32_16x16x32_bf16 v[2:9], v[58:65], v[114:121], v[2:9]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[2:9], v[170:177], v[122:129], v[2:9]
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[2:9], v[66:73], v[42:49], v[2:9]
s_wait_alu depctr_vm_vsrc(6)
v_nop
v_nop
v_nop
v_nop
v_cvt_pk_bf16_f32 v0, v2, v3
s_wait_alu depctr_vm_vsrc(0)
v_cvt_pk_bf16_f32 v1, v4, v5
v_cvt_pk_bf16_f32 v2, v6, v7
v_cvt_pk_bf16_f32 v3, v8, v9
s_wait_alu depctr_va_vdst(0)
buffer_store_b128 v[0:3], v178, s[16:19], null offen
s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
s_endpgm
"""
