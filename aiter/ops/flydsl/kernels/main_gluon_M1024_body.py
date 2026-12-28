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
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_mul_hi_u32 s18, s15, s18
s_add_co_i32 s15, s15, s18
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_mul_hi_u32 s15, s11, s15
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
s_max_i32 s48, s10, 0
s_and_b32 s22, s33, 3
s_xor_b32 s11, s11, s21
s_and_b32 s18, s13, 0xffff
s_sub_co_i32 s11, s11, s21
s_mov_b32 s15, s18
s_mul_i32 s1, s11, s1
s_lshl_b32 s35, s22, 4
s_sub_co_i32 s1, ttmp9, s1
s_mul_i32 s45, s22, 0x1080
s_lshl_b32 s44, s1, 6
s_lshl1_add_u32 s1, s45, 0
s_mul_i32 s36, s44, s17
s_sub_co_i32 s13, s8, s44
s_ashr_i32 s37, s36, 31
s_max_i32 s49, s13, 0
s_lshl_b64 s[36:37], s[36:37], 1
s_lshr_b64 s[38:39], s[48:49], 16
s_add_nc_u64 s[36:37], s[2:3], s[36:37]
s_and_b32 s21, s38, 0x7fff
s_bitset1_b32 s37, 31
s_lshr_b32 s2, s38, 16
s_and_b32 s47, s49, 0x7fff0000
s_lshl_b32 s22, s22, 5
s_or_b32 s2, s2, s47
s_mul_u64 s[50:51], s[14:15], s[22:23]
s_sub_co_i32 s13, s2, s35
s_add_nc_u64 s[2:3], s[36:37], s[50:51]
s_max_i32 s14, s13, 0
s_lshl_b32 s13, s48, 16
s_lshl_b32 s15, s14, 16
s_lshr_b32 s26, s14, 16
s_or_b32 s14, s15, s21
s_or_b32 s15, s26, 0x1000000
s_ashr_i32 s21, s25, 31
tensor_load_to_lds s[0:3], s[12:19]
s_lshl_b32 s46, s11, 6
s_and_b32 s26, s21, 0xffff
s_mul_i32 s2, s46, s25
s_sub_co_i32 s11, s9, s46
s_ashr_i32 s3, s2, 31
s_mov_b32 s31, s26
s_lshl_b64 s[2:3], s[2:3], 1
s_max_i32 s39, s11, 0
s_add_nc_u64 s[40:41], s[4:5], s[2:3]
s_mov_b32 s38, s48
s_bitset1_b32 s41, 31
s_lshr_b64 s[2:3], s[38:39], 16
s_and_b32 s0, s39, 0x7fff0000
s_and_b32 s3, s2, 0x7fff
s_lshr_b32 s2, s2, 16
s_add_co_i32 s29, s1, 0x107f0
s_or_b32 s2, s2, s0
s_mul_u64 s[4:5], s[30:31], s[22:23]
s_sub_co_i32 s0, s2, s35
s_add_nc_u64 s[30:31], s[40:41], s[4:5]
s_max_i32 s0, s0, 0
s_mov_b32 s21, s13
s_lshl_b32 s2, s0, 16
s_lshr_b32 s0, s0, 16
s_or_b32 s22, s2, s3
s_or_b32 s23, s0, 0x1000000
s_add_co_i32 s38, s10, 0xff
s_wait_tensorcnt 0xa
tensor_load_to_lds s[28:31], s[20:27]
s_ashr_i32 s0, s38, 31
s_add_nc_u64 s[2:3], s[36:37], 0x200
s_lshr_b32 s0, s0, 24
s_add_nc_u64 s[30:31], s[40:41], 0x200
s_add_co_i32 s0, s38, s0
s_cmp_gt_i32 s38, 0x2ff
s_cbranch_scc1 .Lp0103_gluon_M1024_bb0_2
v_and_b32_e32 v35, 16, v0
s_lshl_b32 s21, s33, 13
s_mov_b32 s20, 0
v_bitop3_b32 v34, v0, 0x2010, s21 bitop3:0xc8
s_branch .Lp0103_gluon_M1024_bb0_3
.Lp0103_gluon_M1024_bb0_2:
s_mov_b32 s20, -1
.Lp0103_gluon_M1024_bb0_3:
s_and_b32 s28, s11, 0xffff0000
s_ashr_i32 s0, s0, 8
s_and_b32 s20, s20, exec_lo
s_cselect_b32 s20, 1, 0
s_delay_alu instid0(SALU_CYCLE_1)
s_cmp_lg_u32 s20, 1
s_cbranch_scc1 .Lp0103_gluon_M1024_bb0_7
v_lshlrev_b32_e32 v2, 9, v0
v_lshl_or_b32 v35, s33, 12, v0
v_mov_b32_e32 v26, 0
s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_2)
v_and_b32_e32 v36, 0x1e00, v2
v_dual_mov_b32 v27, v26 :: v_dual_mov_b32 v28, v26
v_mov_b32_e32 v29, v26
s_lshl_b32 s37, s33, 13
s_mov_b32 s24, 16
s_lshr_b64 s[22:23], s[10:11], 16
s_mov_b32 s27, 0
s_lshl_b32 s21, s10, 16
s_mov_b32 s20, 0x7910000
s_max_i32 s41, s0, 3
s_movk_i32 s40, 0x4000
s_mov_b32 s36, 1
s_lshr_b32 s23, s22, 16
s_lshl_b32 s22, s22, 16
s_add_co_i32 s41, s41, -2
s_mov_b32 s42, s27
s_or_b32 s23, s23, s28
v_bitop3_b32 v34, v0, 0x2010, s37 bitop3:0xc8
v_dual_mov_b32 v30, v26 :: v_dual_mov_b32 v31, v26
v_dual_mov_b32 v32, v26 :: v_dual_mov_b32 v33, v26
v_dual_mov_b32 v18, v26 :: v_dual_mov_b32 v19, v26
v_dual_mov_b32 v20, v26 :: v_dual_mov_b32 v21, v26
s_max_i32 s23, s23, 0
v_mov_b32_e32 v22, v26
s_lshr_b64 s[38:39], s[22:23], 16
s_and_b32 s22, s23, 0x7fff0000
s_and_b32 s23, s38, 0x7fff
s_lshr_b32 s37, s38, 16
v_mov_b32_e32 v23, v26
s_or_b32 s37, s37, s22
v_mov_b32_e32 v24, v26
s_sub_co_i32 s22, s37, s35
v_dual_mov_b32 v25, v26 :: v_dual_mov_b32 v10, v26
v_dual_mov_b32 v11, v26 :: v_dual_mov_b32 v12, v26
v_dual_mov_b32 v13, v26 :: v_dual_mov_b32 v14, v26
v_dual_mov_b32 v15, v26 :: v_dual_mov_b32 v16, v26
v_dual_mov_b32 v17, v26 :: v_dual_mov_b32 v2, v26
v_dual_mov_b32 v3, v26 :: v_dual_mov_b32 v4, v26
v_dual_mov_b32 v5, v26 :: v_dual_mov_b32 v6, v26
v_dual_mov_b32 v7, v26 :: v_dual_mov_b32 v8, v26
v_mov_b32_e32 v9, v26
v_and_or_b32 v35, 0x2010, v35, v36
s_max_i32 s22, s22, 0
v_or_b32_e32 v36, v34, v36
s_lshl_b32 s37, s22, 16
s_lshr_b32 s38, s22, 16
v_lshrrev_b32_e32 v37, 5, v35
s_or_b32 s22, s37, s23
v_lshrrev_b32_e32 v38, 5, v36
s_or_b32 s23, s38, 0x1000000
s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)
v_add3_u32 v35, 0, v35, v37
v_add3_u32 v36, 0x107f0, v36, v38
.Lp0103_gluon_M1024_bb0_5:
s_barrier_signal -1
s_add_nc_u64 s[38:39], s[2:3], s[50:51]
s_and_b32 s37, s40, 0x4000
s_add_nc_u64 s[2:3], s[2:3], 0x200
s_lshr_b32 s43, s37, 5
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_or_b32 s43, s43, s37
s_lshl_b32 s43, s43, 1
s_delay_alu instid0(SALU_CYCLE_1)
s_add_co_i32 s37, s1, s43
s_barrier_wait -1
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[12:19]
s_add_nc_u64 s[38:39], s[30:31], s[4:5]
s_add_co_i32 s37, s29, s43
s_bitcmp1_b32 s42, 0
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[20:27]
s_wait_tensorcnt 0x2
s_barrier_signal -1
s_cselect_b32 s37, 0x8400, 0
s_add_nc_u64 s[30:31], s[30:31], 0x200
s_wait_alu depctr_vm_vsrc(0)
v_nop
v_nop
v_dual_add_nc_u32 v37, s37, v35 :: v_dual_add_nc_u32 v194, s37, v36
s_add_co_i32 s42, s42, 1
s_addk_co_i32 s40, 0x4000
s_cmp_lg_u32 s41, s42
s_barrier_wait -1
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[38:41], v37
ds_load_b128 v[42:45], v37 offset:32
ds_load_b128 v[46:49], v194
ds_load_b128 v[50:53], v194 offset:32
ds_load_b128 v[54:57], v194 offset:16896
ds_load_b128 v[58:61], v194 offset:16928
ds_load_b128 v[62:65], v37 offset:16896
ds_load_b128 v[66:69], v37 offset:16928
ds_load_b128 v[70:73], v37 offset:64
ds_load_b128 v[74:77], v37 offset:96
ds_load_b128 v[78:81], v194 offset:64
ds_load_b128 v[82:85], v194 offset:96
ds_load_b128 v[86:89], v37 offset:128
ds_load_b128 v[90:93], v37 offset:160
ds_load_b128 v[94:97], v37 offset:192
ds_load_b128 v[98:101], v37 offset:224
ds_load_b128 v[102:105], v37 offset:256
ds_load_b128 v[106:109], v37 offset:288
ds_load_b128 v[110:113], v37 offset:320
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[26:33], v[46:53], v[38:45], v[26:33]
s_wait_dscnt 0xd
v_wmma_f32_16x16x32_bf16 v[18:25], v[54:61], v[38:45], v[18:25]
s_wait_dscnt 0xb
v_wmma_f32_16x16x32_bf16 v[10:17], v[46:53], v[62:69], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[54:61], v[62:69], v[2:9]
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[118:121], v194 offset:16960
ds_load_b128 v[122:125], v194 offset:16992
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[38:41], v37 offset:16960
ds_load_b128 v[42:45], v37 offset:16992
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[46:49], v194 offset:128
ds_load_b128 v[50:53], v194 offset:160
ds_load_b128 v[114:117], v37 offset:352
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[26:33], v[78:85], v[70:77], v[26:33]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[54:57], v194 offset:17024
ds_load_b128 v[58:61], v194 offset:17056
ds_load_b128 v[62:65], v37 offset:384
ds_load_b128 v[66:69], v37 offset:416
ds_load_b128 v[126:129], v37 offset:448
ds_load_b128 v[130:133], v37 offset:480
ds_load_b128 v[134:137], v37 offset:17024
ds_load_b128 v[138:141], v37 offset:17056
ds_load_b128 v[142:145], v37 offset:17088
ds_load_b128 v[146:149], v37 offset:17120
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[18:25], v[118:125], v[70:77], v[18:25]
ds_load_b128 v[150:153], v37 offset:17152
ds_load_b128 v[154:157], v37 offset:17184
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[70:73], v37 offset:17216
ds_load_b128 v[74:77], v37 offset:17248
ds_load_b128 v[158:161], v37 offset:17280
ds_load_b128 v[162:165], v37 offset:17312
ds_load_b128 v[166:169], v37 offset:17344
s_wait_dscnt 0x14
v_wmma_f32_16x16x32_bf16 v[10:17], v[78:85], v[38:45], v[10:17]
ds_load_b128 v[170:173], v37 offset:17376
ds_load_b128 v[174:177], v194 offset:192
ds_load_b128 v[178:181], v194 offset:224
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[78:81], v194 offset:256
ds_load_b128 v[82:85], v194 offset:288
ds_load_b128 v[182:185], v194 offset:320
ds_load_b128 v[186:189], v194 offset:352
v_wmma_f32_16x16x32_bf16 v[2:9], v[118:125], v[38:45], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[38:41], v194 offset:384
ds_load_b128 v[42:45], v194 offset:416
s_wait_dscnt 0x1b
v_wmma_f32_16x16x32_bf16 v[26:33], v[46:53], v[86:93], v[26:33]
s_wait_dscnt 0x18
v_wmma_f32_16x16x32_bf16 v[18:25], v[54:61], v[86:93], v[18:25]
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[10:17], v[46:53], v[134:141], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[54:61], v[134:141], v[2:9]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[46:49], v194 offset:17088
ds_load_b128 v[50:53], v194 offset:17120
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[54:57], v194 offset:448
ds_load_b128 v[58:61], v194 offset:480
ds_load_b128 v[86:89], v194 offset:17152
ds_load_b128 v[90:93], v194 offset:17184
ds_load_b128 v[118:121], v194 offset:17216
ds_load_b128 v[122:125], v194 offset:17248
ds_load_b128 v[134:137], v194 offset:17280
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[26:33], v[174:181], v[94:101], v[26:33]
ds_load_b128 v[138:141], v194 offset:17312
ds_load_b128 v[190:193], v194 offset:17344
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[194:197], v194 offset:17376
v_wmma_f32_16x16x32_bf16 v[10:17], v[174:181], v[142:149], v[10:17]
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[26:33], v[78:85], v[102:109], v[26:33]
s_wait_dscnt 0xe
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[26:33], v[182:189], v[110:117], v[26:33]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[26:33], v[38:45], v[62:69], v[26:33]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[18:25], v[46:53], v[94:101], v[18:25]
v_wmma_f32_16x16x32_bf16 v[2:9], v[46:53], v[142:149], v[2:9]
s_wait_dscnt 0x6
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_3)
v_wmma_f32_16x16x32_bf16 v[18:25], v[86:93], v[102:109], v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[78:85], v[150:157], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[86:93], v[150:157], v[2:9]
s_wait_dscnt 0x4
s_delay_alu instid0(TRANS32_DEP_3) | instskip(NEXT) | instid1(TRANS32_DEP_3)
v_wmma_f32_16x16x32_bf16 v[18:25], v[118:125], v[110:117], v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[182:189], v[70:77], v[10:17]
s_delay_alu instid0(TRANS32_DEP_3) | instskip(SKIP_1) | instid1(TRANS32_DEP_3)
v_wmma_f32_16x16x32_bf16 v[2:9], v[118:125], v[70:77], v[2:9]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[18:25], v[134:141], v[62:69], v[18:25]
s_delay_alu instid0(TRANS32_DEP_3) | instskip(NEXT) | instid1(TRANS32_DEP_3)
v_wmma_f32_16x16x32_bf16 v[10:17], v[38:45], v[158:165], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[134:141], v[158:165], v[2:9]
v_wmma_f32_16x16x32_bf16 v[26:33], v[54:61], v[126:133], v[26:33]
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[18:25], v[190:197], v[126:133], v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[54:61], v[166:173], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[190:197], v[166:173], v[2:9]
s_cbranch_scc1 .Lp0103_gluon_M1024_bb0_5
s_not_b32 s1, s42
s_mov_b32 s19, s41
s_lshl_b32 s1, s1, 14
v_mov_b32_e32 v35, v1
s_and_b32 s1, s1, 0x4000
s_branch .Lp0103_gluon_M1024_bb0_8
.Lp0103_gluon_M1024_bb0_7:
v_mov_b32_e32 v9, 0
s_movk_i32 s1, 0x4000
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
.Lp0103_gluon_M1024_bb0_8:
s_barrier_signal -1
s_lshl_b32 s12, s0, 8
s_mov_b32 s40, 16
s_lshr_b32 s13, s1, 5
s_mov_b32 s43, 0
s_add_nc_u64 s[2:3], s[2:3], s[50:51]
s_mov_b32 s0, 1
s_mov_b32 s36, 0x7910000
s_mov_b32 s41, s17
s_mov_b32 s42, s18
s_sub_co_i32 s10, s10, s12
s_or_b32 s13, s13, s1
s_addk_co_i32 s10, 0x100
s_lshl1_add_u32 s1, s13, 0
s_max_i32 s48, s10, 0
s_lshl1_add_u32 s1, s45, s1
s_lshr_b64 s[12:13], s[48:49], 16
s_lshl_b32 s37, s48, 16
s_and_b32 s14, s12, 0x7fff
s_lshr_b32 s15, s12, 16
s_lshr_b64 s[12:13], s[10:11], 16
s_or_b32 s15, s15, s47
s_and_b32 s10, s10, 0xffff
s_sub_co_i32 s11, s15, s35
s_lshr_b32 s13, s12, 16
s_max_i32 s11, s11, 0
v_and_b32_e32 v0, 15, v0
s_lshl_b32 s15, s11, 16
s_lshr_b32 s11, s11, 16
s_or_b32 s38, s15, s14
s_or_b32 s39, s11, 0x1000000
v_lshlrev_b32_e32 v1, 9, v0
s_lshl_b32 s11, s12, 16
s_or_b32 s13, s13, s28
s_or_b32 s11, s11, s10
s_barrier_wait -1
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[36:43]
v_or_b32_e32 v34, v34, v1
s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_3) | instid1(VALU_DEP_1)
v_lshrrev_b32_e32 v244, 5, v34
s_max_i32 s3, s13, 0
s_max_i32 s2, s11, 0
s_and_b32 s12, s3, 0x7fff0000
v_add_nc_u32_e32 v244, v244, v34
s_lshr_b64 s[10:11], s[2:3], 16
s_add_co_i32 s1, s1, 0x107f0
s_and_b32 s11, s10, 0x7fff
s_lshr_b32 s3, s10, 16
s_lshl_b32 s37, s2, 16
s_or_b32 s10, s3, s12
s_add_nc_u64 s[2:3], s[30:31], s[4:5]
s_sub_co_i32 s4, s10, s35
s_mov_b32 s41, s25
s_max_i32 s4, s4, 0
s_mov_b32 s42, s26
s_lshl_b32 s5, s4, 16
s_lshr_b32 s4, s4, 16
s_or_b32 s38, s5, s11
s_or_b32 s39, s4, 0x1000000
s_bitcmp1_b32 s19, 0
s_wait_tensorcnt 0xa
tensor_load_to_lds s[0:3], s[36:43]
s_wait_tensorcnt 0x2
s_barrier_signal -1
s_cselect_b32 s1, 0x8400, 0
s_lshl_b32 s0, s33, 5
v_add3_u32 v34, s1, v244, 0x107f0
v_and_or_b32 v245, s0, 32, v35
s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)
v_lshrrev_b32_e32 v245, 1, v245
s_and_b32 s2, s0, 64
v_or_b32_e32 v246, s46, v245
v_or_b32_e32 v247, 32, v245
s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)
v_cmp_gt_i32_e32 vcc_lo, s9, v246
v_or_b32_e32 v246, s46, v247
s_delay_alu instid0(VALU_DEP_1)
v_cmp_gt_i32_e64 s0, s9, v246
s_barrier_wait -1
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[36:39], v34
ds_load_b128 v[40:43], v34 offset:32
ds_load_b128 v[44:47], v34 offset:64
ds_load_b128 v[48:51], v34 offset:96
ds_load_b128 v[52:55], v34 offset:128
ds_load_b128 v[56:59], v34 offset:160
ds_load_b128 v[60:63], v34 offset:192
ds_load_b128 v[64:67], v34 offset:224
ds_load_b128 v[68:71], v34 offset:256
ds_load_b128 v[72:75], v34 offset:288
ds_load_b128 v[76:79], v34 offset:320
ds_load_b128 v[80:83], v34 offset:352
ds_load_b128 v[84:87], v34 offset:384
ds_load_b128 v[88:91], v34 offset:416
ds_load_b128 v[92:95], v34 offset:448
ds_load_b128 v[96:99], v34 offset:480
s_lshl_b32 s3, s2, 7
s_lshr_b32 s2, s2, 2
v_or3_b32 v1, s3, v35, v1
s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
v_dual_lshrrev_b32 v246, 5, v1 :: v_dual_bitop2_b32 v0, s2, v0 bitop3:0x54
v_mul_lo_u32 v248, s34, v0
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_3)
v_dual_add_nc_u32 v1, v246, v1 :: v_dual_bitop2_b32 v246, 32, v0 bitop3:0x54
v_or_b32_e32 v0, s44, v0
v_add_lshl_u32 v249, v248, v245, 1
s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_4)
v_add_nc_u32_e32 v250, s1, v1
v_mul_lo_u32 v251, s34, v246
s_delay_alu instid0(VALU_DEP_4) | instskip(SKIP_2) | instid1(VALU_DEP_4)
v_cmp_gt_i32_e64 s1, s8, v0
v_or_b32_e32 v0, s44, v246
v_add_lshl_u32 v246, v248, v247, 1
v_add_lshl_u32 v245, v251, v245, 1
v_add_lshl_u32 v247, v251, v247, 1
s_delay_alu instid0(VALU_DEP_4)
v_cmp_gt_i32_e64 s2, s8, v0
s_wait_alu depctr_va_vdst(7)
ds_load_b128 v[100:103], v250
s_and_b32 s3, s1, vcc_lo
ds_load_b128 v[104:107], v250 offset:32
ds_load_b128 v[108:111], v34 offset:16896
ds_load_b128 v[112:115], v34 offset:16928
ds_load_b128 v[116:119], v250 offset:16896
ds_load_b128 v[120:123], v250 offset:16928
ds_load_b128 v[124:127], v250 offset:64
ds_load_b128 v[128:131], v250 offset:96
ds_load_b128 v[132:135], v34 offset:16960
ds_load_b128 v[136:139], v34 offset:16992
ds_load_b128 v[140:143], v34 offset:17024
ds_load_b128 v[144:147], v34 offset:17056
ds_load_b128 v[148:151], v34 offset:17088
ds_load_b128 v[152:155], v34 offset:17120
ds_load_b128 v[156:159], v34 offset:17152
ds_load_b128 v[160:163], v34 offset:17184
s_set_vgpr_msb 64
v_cndmask_b32_e64 v8 /*v264*/, 0x80000000, v249, s3
s_and_b32 s1, s1, s0
s_not_b32 s3, s19
v_cndmask_b32_e64 v9 /*v265*/, 0x80000000, v246, s1
s_and_b32 vcc_lo, s2, vcc_lo
s_lshl_b32 s1, s3, 14
v_cndmask_b32_e32 v10 /*v266*/, 0x80000000, v245, vcc_lo
s_and_b32 vcc_lo, s2, s0
s_set_vgpr_msb 0x4000
ds_load_b128 v[164:167], v34 offset:17216
s_set_vgpr_msb 64
v_cndmask_b32_e32 v11 /*v267*/, 0x80000000, v247, vcc_lo
s_and_b32 s0, s1, 0x4000
s_mov_b32 s42, 0xffffff
s_lshr_b32 s1, s0, 5
s_set_vgpr_msb 0x4000
ds_load_b128 v[168:171], v34 offset:17248
s_or_b32 s1, s1, s0
ds_load_b128 v[172:175], v34 offset:17280
s_lshl1_add_u32 s0, s1, 0
s_wait_dscnt 0x11
v_wmma_f32_16x16x32_bf16 v[26:33], v[36:43], v[100:107], v[26:33]
s_ashr_i32 s45, s44, 31
v_add3_u32 v0, s0, v244, 0x107f0
v_add_nc_u32_e32 v1, s0, v1
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[18:25], v[108:115], v[100:107], v[18:25]
s_ashr_i32 s35, s34, 31
s_ashr_i32 s47, s46, 31
s_mul_u64 s[0:1], s[44:45], s[34:35]
s_lshl_b64 s[2:3], s[46:47], 1
s_wait_dscnt 0xd
v_wmma_f32_16x16x32_bf16 v[10:17], v[36:43], v[116:123], v[10:17]
s_lshl_b64 s[0:1], s[0:1], 1
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_add_nc_u64 s[0:1], s[6:7], s[0:1]
s_add_nc_u64 s[0:1], s[0:1], s[2:3]
v_wmma_f32_16x16x32_bf16 v[2:9], v[108:115], v[116:123], v[2:9]
s_or_b64 s[40:41], s[0:1], 0xfc00000000000000
s_wait_alu depctr_va_vdst(5)
ds_load_b128 v[180:183], v250 offset:16960
ds_load_b128 v[184:187], v250 offset:16992
ds_load_b128 v[188:191], v250 offset:128
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[192:195], v250 offset:160
ds_load_b128 v[176:179], v34 offset:17312
ds_load_b128 v[196:199], v34 offset:17344
s_wait_dscnt 0x11
v_wmma_f32_16x16x32_bf16 v[26:33], v[44:51], v[124:131], v[26:33]
ds_load_b128 v[200:203], v34 offset:17376
ds_load_b128 v[204:207], v250 offset:192
ds_load_b128 v[208:211], v250 offset:224
ds_load_b128 v[212:215], v250 offset:256
ds_load_b128 v[216:219], v250 offset:288
ds_load_b128 v[220:223], v250 offset:320
ds_load_b128 v[224:227], v250 offset:352
s_wait_dscnt 0x16
v_wmma_f32_16x16x32_bf16 v[18:25], v[132:139], v[124:131], v[18:25]
ds_load_b128 v[228:231], v250 offset:17024
ds_load_b128 v[232:235], v250 offset:17056
ds_load_b128 v[236:239], v250 offset:384
ds_load_b128 v[240:243], v250 offset:416
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[10:17], v[44:51], v[180:187], v[10:17]
s_wait_alu depctr_va_vdst(4) depctr_vm_vsrc(6)
ds_load_b128 v[34:37], v250 offset:448
ds_load_b128 v[38:41], v250 offset:480
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[42:45], v250 offset:17088
ds_load_b128 v[46:49], v250 offset:17120
ds_load_b128 v[100:103], v250 offset:17152
ds_load_b128 v[104:107], v250 offset:17184
ds_load_b128 v[108:111], v250 offset:17216
v_wmma_f32_16x16x32_bf16 v[2:9], v[132:139], v[180:187], v[2:9]
ds_load_b128 v[112:115], v250 offset:17248
ds_load_b128 v[116:119], v250 offset:17280
ds_load_b128 v[120:123], v250 offset:17312
ds_load_b128 v[124:127], v250 offset:17344
ds_load_b128 v[128:131], v250 offset:17376
s_wait_dscnt 0x19
v_wmma_f32_16x16x32_bf16 v[26:33], v[52:59], v[188:195], v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[140:147], v[188:195], v[18:25]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[10:17], v[52:59], v[228:235], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[140:147], v[228:235], v[2:9]
v_wmma_f32_16x16x32_bf16 v[26:33], v[60:67], v[204:211], v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[148:155], v[204:211], v[18:25]
s_wait_dscnt 0x8
v_wmma_f32_16x16x32_bf16 v[10:17], v[60:67], v[42:49], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[148:155], v[42:49], v[2:9]
s_wait_tensorcnt 0x0
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[26:33], v[68:75], v[212:219], v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[156:163], v[212:219], v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[68:75], v[100:107], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[156:163], v[100:107], v[2:9]
s_barrier_wait -1
v_wmma_f32_16x16x32_bf16 v[26:33], v[76:83], v[220:227], v[26:33]
s_wait_alu depctr_va_vdst(5)
ds_load_b128 v[42:45], v1
ds_load_b128 v[46:49], v1 offset:32
ds_load_b128 v[50:53], v1 offset:64
ds_load_b128 v[54:57], v1 offset:96
ds_load_b128 v[58:61], v1 offset:128
ds_load_b128 v[62:65], v1 offset:160
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[66:69], v1 offset:192
v_wmma_f32_16x16x32_bf16 v[18:25], v[164:171], v[220:227], v[18:25]
ds_load_b128 v[70:73], v1 offset:224
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[100:103], v1 offset:256
ds_load_b128 v[104:107], v1 offset:288
ds_load_b128 v[132:135], v1 offset:320
ds_load_b128 v[136:139], v1 offset:352
ds_load_b128 v[140:143], v1 offset:384
ds_load_b128 v[144:147], v1 offset:416
v_wmma_f32_16x16x32_bf16 v[10:17], v[76:83], v[108:115], v[10:17]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[74:77], v1 offset:448
ds_load_b128 v[78:81], v1 offset:480
v_wmma_f32_16x16x32_bf16 v[2:9], v[164:171], v[108:115], v[2:9]
v_wmma_f32_16x16x32_bf16 v[26:33], v[84:91], v[236:243], v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[172:179], v[236:243], v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[84:91], v[116:123], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[172:179], v[116:123], v[2:9]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[82:85], v0
ds_load_b128 v[86:89], v0 offset:32
ds_load_b128 v[108:111], v0 offset:64
v_wmma_f32_16x16x32_bf16 v[26:33], v[92:99], v[34:41], v[26:33]
ds_load_b128 v[112:115], v0 offset:96
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[116:119], v0 offset:128
ds_load_b128 v[120:123], v0 offset:160
ds_load_b128 v[148:151], v0 offset:192
ds_load_b128 v[152:155], v0 offset:224
ds_load_b128 v[156:159], v0 offset:256
ds_load_b128 v[160:163], v0 offset:288
v_wmma_f32_16x16x32_bf16 v[18:25], v[196:203], v[34:41], v[18:25]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[34:37], v0 offset:320
ds_load_b128 v[38:41], v0 offset:352
ds_load_b128 v[164:167], v0 offset:384
ds_load_b128 v[168:171], v0 offset:416
ds_load_b128 v[172:175], v0 offset:448
ds_load_b128 v[176:179], v0 offset:480
v_wmma_f32_16x16x32_bf16 v[10:17], v[92:99], v[124:131], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[196:203], v[124:131], v[2:9]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[26:33], v[82:89], v[42:49], v[26:33]
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[90:93], v0 offset:16896
ds_load_b128 v[94:97], v0 offset:16928
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[124:127], v0 offset:16960
ds_load_b128 v[128:131], v0 offset:16992
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[26:33], v[108:115], v[50:57], v[26:33]
ds_load_b128 v[180:183], v0 offset:17024
ds_load_b128 v[184:187], v0 offset:17056
ds_load_b128 v[188:191], v0 offset:17088
ds_load_b128 v[192:195], v0 offset:17120
ds_load_b128 v[196:199], v0 offset:17152
ds_load_b128 v[200:203], v0 offset:17184
ds_load_b128 v[204:207], v0 offset:17216
s_wait_dscnt 0x15
v_wmma_f32_16x16x32_bf16 v[26:33], v[116:123], v[58:65], v[26:33]
ds_load_b128 v[208:211], v0 offset:17248
ds_load_b128 v[212:215], v0 offset:17280
ds_load_b128 v[216:219], v0 offset:17312
ds_load_b128 v[220:223], v0 offset:17344
ds_load_b128 v[224:227], v0 offset:17376
s_wait_dscnt 0x18
v_wmma_f32_16x16x32_bf16 v[26:33], v[148:155], v[66:73], v[26:33]
s_wait_dscnt 0x16
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[26:33], v[156:163], v[100:107], v[26:33]
s_wait_dscnt 0x14
v_wmma_f32_16x16x32_bf16 v[26:33], v[34:41], v[132:139], v[26:33]
s_wait_dscnt 0x12
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[26:33], v[164:171], v[140:147], v[26:33]
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[26:33], v[172:179], v[74:81], v[26:33]
ds_load_b128 v[228:231], v1 offset:16896
ds_load_b128 v[232:235], v1 offset:16928
ds_load_b128 v[236:239], v1 offset:16960
s_wait_dscnt 0x11
v_wmma_f32_16x16x32_bf16 v[18:25], v[90:97], v[42:49], v[18:25]
v_nop
v_nop
v_nop
s_set_vgpr_msb 64
v_cvt_pk_bf16_f32 v4 /*v260*/, v26, v27
v_cvt_pk_bf16_f32 v5 /*v261*/, v28, v29
s_set_vgpr_msb 0x4000
ds_load_b128 v[240:243], v1 offset:16992
s_set_vgpr_msb 64
v_cvt_pk_bf16_f32 v6 /*v262*/, v30, v31
v_cvt_pk_bf16_f32 v7 /*v263*/, v32, v33
s_set_vgpr_msb 0x4000
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[18:25], v[124:131], v[50:57], v[18:25]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v1 offset:17024
ds_load_b128 v[30:33], v1 offset:17056
ds_load_b128 v[42:45], v1 offset:17088
ds_load_b128 v[46:49], v1 offset:17120
ds_load_b128 v[50:53], v1 offset:17152
ds_load_b128 v[54:57], v1 offset:17184
ds_load_b128 v[244:247], v1 offset:17216
s_wait_dscnt 0x15
v_wmma_f32_16x16x32_bf16 v[18:25], v[180:187], v[58:65], v[18:25]
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[248:251], v1 offset:17248
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[58:61], v1 offset:17280
ds_load_b128 v[62:65], v1 offset:17312
ds_load_b128 v[252:255], v1 offset:17344
s_set_vgpr_msb 64
ds_load_b128 v[0:3] /*v[256:259]*/, v1 offset:17376
s_set_vgpr_msb 0x4000
s_wait_dscnt 0x18
v_wmma_f32_16x16x32_bf16 v[18:25], v[188:195], v[66:73], v[18:25]
s_wait_dscnt 0x16
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[18:25], v[196:203], v[100:107], v[18:25]
s_set_vgpr_msb 0x41
buffer_store_b128 v[4:7] /*v[260:263]*/, v8 /*v264*/, s[40:43], null offen
s_set_vgpr_msb 0x4100
s_wait_dscnt 0x14
v_wmma_f32_16x16x32_bf16 v[18:25], v[204:211], v[132:139], v[18:25]
s_wait_dscnt 0x12
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_4) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[18:25], v[212:219], v[140:147], v[18:25]
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[10:17], v[82:89], v[228:235], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[90:97], v[228:235], v[2:9]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[10:17], v[108:115], v[236:243], v[10:17]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[124:131], v[236:243], v[2:9]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[10:17], v[116:123], v[26:33], v[10:17]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[180:187], v[26:33], v[2:9]
s_wait_dscnt 0x8
v_wmma_f32_16x16x32_bf16 v[10:17], v[148:155], v[42:49], v[10:17]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[188:195], v[42:49], v[2:9]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[10:17], v[156:163], v[50:57], v[10:17]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[196:203], v[50:57], v[2:9]
s_wait_dscnt 0x4
v_wmma_f32_16x16x32_bf16 v[10:17], v[34:41], v[244:251], v[10:17]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_wmma_f32_16x16x32_bf16 v[2:9], v[204:211], v[244:251], v[2:9]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[10:17], v[164:171], v[58:65], v[10:17]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_2) | instid1(TRANS32_DEP_3)
v_wmma_f32_16x16x32_bf16 v[2:9], v[212:219], v[58:65], v[2:9]
v_wmma_f32_16x16x32_bf16 v[18:25], v[220:227], v[74:81], v[18:25]
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[10:17], v[172:179], v[252:259], v[10:17]
v_nop
v_nop
v_nop
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v18, v18, v19
v_cvt_pk_bf16_f32 v19, v20, v21
v_cvt_pk_bf16_f32 v20, v22, v23
v_cvt_pk_bf16_f32 v21, v24, v25
v_wmma_f32_16x16x32_bf16 v[2:9], v[220:227], v[252:259], v[2:9]
v_cvt_pk_bf16_f32 v10, v10, v11
v_cvt_pk_bf16_f32 v11, v12, v13
v_cvt_pk_bf16_f32 v12, v14, v15
v_cvt_pk_bf16_f32 v13, v16, v17
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_cvt_pk_bf16_f32 v0, v2, v3
s_wait_alu depctr_vm_vsrc(0)
v_cvt_pk_bf16_f32 v1, v4, v5
v_cvt_pk_bf16_f32 v2, v6, v7
v_cvt_pk_bf16_f32 v3, v8, v9
s_wait_alu depctr_va_vdst(8)
s_set_vgpr_msb 1
buffer_store_b128 v[18:21], v9 /*v265*/, s[40:43], null offen
s_wait_alu depctr_va_vdst(4)
buffer_store_b128 v[10:13], v10 /*v266*/, s[40:43], null offen
s_wait_alu depctr_va_vdst(0)
buffer_store_b128 v[0:3], v11 /*v267*/, s[40:43], null offen
s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
s_endpgm
"""
