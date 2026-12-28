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
s_mov_b32 s29, s12
s_add_co_i32 s0, s8, 0x7f
s_bfe_u32 s35, ttmp8, 0x50019
s_ashr_i32 s1, s0, 31
s_abs_i32 s11, ttmp9
s_lshr_b32 s1, s1, 25
s_mov_b32 s19, 0
s_add_co_i32 s1, s0, s1
s_mov_b32 s0, 1
s_ashr_i32 s1, s1, 7
s_mov_b32 s16, 32
s_abs_i32 s13, s1
s_mov_b32 s12, 0x7110000
s_cvt_f32_u32 s15, s13
s_mov_b32 s14, s17
s_mov_b32 s23, s19
s_xor_b32 s18, ttmp9, s1
v_s_rcp_f32 s15, s15
v_and_b32_e32 v130, 16, v0
s_ashr_i32 s21, s18, 31
s_delay_alu instid0(TRANS32_DEP_1)
s_mul_f32 s15, s15, 0x4f7ffffe
s_sub_co_i32 s18, 0, s13
s_mov_b32 s26, s29
s_mov_b32 s52, s0
s_cvt_u32_f32 s15, s15
s_mov_b32 s24, s12
s_mov_b32 s28, s16
s_mov_b32 s31, s19
s_mul_i32 s18, s18, s15
s_mov_b32 s56, s0
s_mul_hi_u32 s18, s15, s18
s_mov_b32 s48, s0
s_add_co_i32 s15, s15, s18
s_mov_b32 s44, s0
s_mul_hi_u32 s15, s11, s15
s_mov_b32 s40, s0
s_mul_i32 s18, s15, s13
s_add_co_i32 s22, s15, 1
s_sub_co_i32 s11, s11, s18
s_mov_b32 s36, s0
s_sub_co_i32 s18, s11, s13
s_cmp_ge_u32 s11, s13
s_mov_b32 s20, s0
s_cselect_b32 s15, s22, s15
s_cselect_b32 s11, s18, s11
s_add_co_i32 s18, s15, 1
s_cmp_ge_u32 s11, s13
s_cselect_b32 s11, s18, s15
s_ashr_i32 s13, s17, 31
s_max_i32 s64, s10, 0
s_and_b32 s22, s35, 3
s_xor_b32 s11, s11, s21
s_and_b32 s18, s13, 0xffff
s_sub_co_i32 s11, s11, s21
s_mov_b32 s15, s18
s_mul_i32 s1, s11, s1
s_lshl_b32 s33, s22, 5
s_sub_co_i32 s1, ttmp9, s1
s_mul_i32 s63, s22, 0x900
s_lshl_b32 s60, s1, 7
s_lshl1_add_u32 s1, s63, 0
s_mul_i32 s38, s60, s17
s_sub_co_i32 s13, s8, s60
s_ashr_i32 s39, s38, 31
s_max_i32 s65, s13, 0
s_lshl_b64 s[38:39], s[38:39], 1
s_lshr_b64 s[42:43], s[64:65], 16
s_add_nc_u64 s[38:39], s[2:3], s[38:39]
s_and_b32 s21, s42, 0x7fff
s_bitset1_b32 s39, 31
s_lshr_b32 s2, s42, 16
s_and_b32 s61, s65, 0x7fff0000
s_lshl_b32 s22, s22, 6
s_or_b32 s2, s2, s61
s_mul_u64 s[66:67], s[14:15], s[22:23]
s_sub_co_i32 s13, s2, s33
s_add_nc_u64 s[2:3], s[38:39], s[66:67]
s_max_i32 s14, s13, 0
s_lshl_b32 s13, s64, 16
s_lshl_b32 s15, s14, 16
s_lshr_b32 s25, s14, 16
s_or_b32 s14, s15, s21
s_or_b32 s15, s25, 0x400000
s_ashr_i32 s21, s29, 31
tensor_load_to_lds s[0:3], s[12:19]
s_lshl_b32 s62, s11, 7
s_and_b32 s30, s21, 0xffff
s_mul_i32 s2, s62, s29
s_sub_co_i32 s11, s9, s62
s_ashr_i32 s3, s2, 31
s_mov_b32 s27, s30
s_lshl_b64 s[2:3], s[2:3], 1
s_max_i32 s43, s11, 0
s_add_nc_u64 s[2:3], s[4:5], s[2:3]
s_mov_b32 s42, s64
s_bitset1_b32 s3, 31
s_lshr_b64 s[4:5], s[42:43], 16
s_and_b32 s0, s43, 0x7fff0000
s_and_b32 s21, s4, 0x7fff
s_lshr_b32 s4, s4, 16
s_add_co_i32 s53, s1, 0x167f0
s_or_b32 s0, s4, s0
s_mul_u64 s[4:5], s[26:27], s[22:23]
s_sub_co_i32 s0, s0, s33
s_add_nc_u64 s[54:55], s[2:3], s[4:5]
s_max_i32 s0, s0, 0
s_mov_b32 s25, s13
s_lshl_b32 s22, s0, 16
s_lshr_b32 s0, s0, 16
s_or_b32 s26, s22, s21
s_or_b32 s27, s0, 0x400000
s_add_co_i32 s64, s10, 63
s_wait_tensorcnt 0xa
tensor_load_to_lds s[52:55], s[24:31]
s_add_nc_u64 s[22:23], s[38:39], 0x80
s_add_co_i32 s57, s1, 0x4800
s_add_nc_u64 s[58:59], s[22:23], s[66:67]
s_ashr_i32 s0, s64, 31
s_wait_tensorcnt 0xa
tensor_load_to_lds s[56:59], s[12:19]
s_add_nc_u64 s[2:3], s[2:3], 0x80
s_add_co_i32 s49, s1, 0x1aff0
s_add_nc_u64 s[50:51], s[2:3], s[4:5]
s_lshr_b32 s0, s0, 26
s_wait_tensorcnt 0xa
tensor_load_to_lds s[48:51], s[24:31]
s_add_co_i32 s45, s1, 0x9000
s_add_nc_u64 s[22:23], s[22:23], 0x80
s_add_co_i32 s41, s1, 0x1f7f0
s_add_nc_u64 s[46:47], s[22:23], s[66:67]
s_add_co_i32 s37, s1, 0xd800
s_wait_tensorcnt 0xa
tensor_load_to_lds s[44:47], s[12:19]
s_add_nc_u64 s[2:3], s[2:3], 0x80
s_add_co_i32 s21, s1, 0x23ff0
s_add_nc_u64 s[42:43], s[2:3], s[4:5]
s_add_co_i32 s0, s64, s0
s_wait_tensorcnt 0xa
tensor_load_to_lds s[40:43], s[24:31]
s_add_nc_u64 s[40:41], s[22:23], 0x80
s_add_nc_u64 s[2:3], s[2:3], 0x80
s_add_nc_u64 s[38:39], s[40:41], s[66:67]
s_add_nc_u64 s[22:23], s[2:3], s[4:5]
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[12:19]
s_wait_tensorcnt 0xa
tensor_load_to_lds s[20:23], s[24:31]
s_add_nc_u64 s[36:37], s[2:3], 0x80
s_add_nc_u64 s[38:39], s[40:41], 0x80
s_cmp_gt_i32 s64, 0x17f
s_cbranch_scc1 .Lp0103_gluon_band_bb0_2
v_and_b32_e32 v131, 16, v0
s_lshl_b32 s3, s35, 11
s_mov_b32 s2, 0
v_bitop3_b32 v1, v0, 0x810, s3 bitop3:0xc8
s_branch .Lp0103_gluon_band_bb0_3
.Lp0103_gluon_band_bb0_2:
s_mov_b32 s2, -1
.Lp0103_gluon_band_bb0_3:
s_and_b32 s3, s11, 0xffff0000
s_ashr_i32 s0, s0, 6
s_and_b32 s2, s2, exec_lo
s_cselect_b32 s2, 1, 0
s_delay_alu instid0(SALU_CYCLE_1)
s_cmp_lg_u32 s2, 1
s_cbranch_scc1 .Lp0103_gluon_band_bb0_7
v_lshlrev_b32_e32 v1, 7, v0
v_lshl_or_b32 v131, s35, 10, v0
v_mov_b32_e32 v122, 0
s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_2)
v_and_b32_e32 v132, 0x780, v1
v_dual_mov_b32 v123, v122 :: v_dual_mov_b32 v124, v122
v_mov_b32_e32 v125, v122
s_lshl_b32 s21, s35, 11
s_lshr_b64 s[22:23], s[10:11], 16
s_mov_b32 s31, 0
s_lshl_b32 s25, s10, 16
s_mov_b32 s28, 32
s_mov_b32 s24, 0x7110000
s_max_i32 s40, s0, 6
s_mov_b32 s2, 4
s_mov_b32 s20, 1
s_lshr_b32 s23, s22, 16
s_lshl_b32 s22, s22, 16
s_add_co_i32 s40, s40, -5
s_mov_b32 s41, s31
s_or_b32 s23, s23, s3
v_bitop3_b32 v1, v0, 0x810, s21 bitop3:0xc8
v_dual_mov_b32 v126, v122 :: v_dual_mov_b32 v127, v122
v_dual_mov_b32 v128, v122 :: v_dual_mov_b32 v129, v122
v_dual_mov_b32 v114, v122 :: v_dual_mov_b32 v115, v122
v_dual_mov_b32 v116, v122 :: v_dual_mov_b32 v117, v122
s_max_i32 s23, s23, 0
v_mov_b32_e32 v118, v122
s_lshr_b64 s[26:27], s[22:23], 16
s_and_b32 s21, s23, 0x7fff0000
s_and_b32 s22, s26, 0x7fff
s_lshr_b32 s23, s26, 16
v_dual_mov_b32 v119, v122 :: v_dual_mov_b32 v120, v122
v_dual_mov_b32 v121, v122 :: v_dual_mov_b32 v106, v122
v_dual_mov_b32 v107, v122 :: v_dual_mov_b32 v108, v122
v_dual_mov_b32 v109, v122 :: v_dual_mov_b32 v110, v122
v_dual_mov_b32 v111, v122 :: v_dual_mov_b32 v112, v122
v_dual_mov_b32 v113, v122 :: v_dual_mov_b32 v98, v122
v_dual_mov_b32 v99, v122 :: v_dual_mov_b32 v100, v122
v_dual_mov_b32 v101, v122 :: v_dual_mov_b32 v102, v122
v_dual_mov_b32 v103, v122 :: v_dual_mov_b32 v104, v122
v_dual_mov_b32 v105, v122 :: v_dual_mov_b32 v90, v122
v_dual_mov_b32 v91, v122 :: v_dual_mov_b32 v92, v122
v_dual_mov_b32 v93, v122 :: v_dual_mov_b32 v94, v122
v_dual_mov_b32 v95, v122 :: v_dual_mov_b32 v96, v122
v_dual_mov_b32 v97, v122 :: v_dual_mov_b32 v82, v122
v_dual_mov_b32 v83, v122 :: v_dual_mov_b32 v84, v122
v_dual_mov_b32 v85, v122 :: v_dual_mov_b32 v86, v122
v_dual_mov_b32 v87, v122 :: v_dual_mov_b32 v88, v122
v_dual_mov_b32 v89, v122 :: v_dual_mov_b32 v74, v122
v_dual_mov_b32 v75, v122 :: v_dual_mov_b32 v76, v122
v_dual_mov_b32 v77, v122 :: v_dual_mov_b32 v78, v122
v_dual_mov_b32 v79, v122 :: v_dual_mov_b32 v80, v122
v_dual_mov_b32 v81, v122 :: v_dual_mov_b32 v66, v122
v_dual_mov_b32 v67, v122 :: v_dual_mov_b32 v68, v122
v_dual_mov_b32 v69, v122 :: v_dual_mov_b32 v70, v122
v_dual_mov_b32 v71, v122 :: v_dual_mov_b32 v72, v122
v_dual_mov_b32 v73, v122 :: v_dual_mov_b32 v58, v122
v_dual_mov_b32 v59, v122 :: v_dual_mov_b32 v60, v122
v_dual_mov_b32 v61, v122 :: v_dual_mov_b32 v62, v122
v_dual_mov_b32 v63, v122 :: v_dual_mov_b32 v64, v122
v_dual_mov_b32 v65, v122 :: v_dual_mov_b32 v50, v122
v_dual_mov_b32 v51, v122 :: v_dual_mov_b32 v52, v122
v_dual_mov_b32 v53, v122 :: v_dual_mov_b32 v54, v122
v_dual_mov_b32 v55, v122 :: v_dual_mov_b32 v56, v122
v_dual_mov_b32 v57, v122 :: v_dual_mov_b32 v42, v122
v_dual_mov_b32 v43, v122 :: v_dual_mov_b32 v44, v122
v_dual_mov_b32 v45, v122 :: v_dual_mov_b32 v46, v122
v_dual_mov_b32 v47, v122 :: v_dual_mov_b32 v48, v122
v_dual_mov_b32 v49, v122 :: v_dual_mov_b32 v34, v122
v_dual_mov_b32 v35, v122 :: v_dual_mov_b32 v36, v122
v_dual_mov_b32 v37, v122 :: v_dual_mov_b32 v38, v122
v_dual_mov_b32 v39, v122 :: v_dual_mov_b32 v40, v122
v_dual_mov_b32 v41, v122 :: v_dual_mov_b32 v26, v122
v_dual_mov_b32 v27, v122 :: v_dual_mov_b32 v28, v122
v_dual_mov_b32 v29, v122 :: v_dual_mov_b32 v30, v122
v_dual_mov_b32 v31, v122 :: v_dual_mov_b32 v32, v122
v_dual_mov_b32 v33, v122 :: v_dual_mov_b32 v18, v122
v_dual_mov_b32 v19, v122 :: v_dual_mov_b32 v20, v122
v_dual_mov_b32 v21, v122 :: v_dual_mov_b32 v22, v122
v_dual_mov_b32 v23, v122 :: v_dual_mov_b32 v24, v122
v_dual_mov_b32 v25, v122 :: v_dual_mov_b32 v10, v122
v_dual_mov_b32 v11, v122 :: v_dual_mov_b32 v12, v122
v_dual_mov_b32 v13, v122 :: v_dual_mov_b32 v14, v122
v_dual_mov_b32 v15, v122 :: v_dual_mov_b32 v16, v122
v_dual_mov_b32 v17, v122 :: v_dual_mov_b32 v2, v122
v_dual_mov_b32 v3, v122 :: v_dual_mov_b32 v4, v122
v_dual_mov_b32 v5, v122 :: v_dual_mov_b32 v6, v122
v_dual_mov_b32 v7, v122 :: v_dual_mov_b32 v8, v122
v_mov_b32_e32 v9, v122
v_and_or_b32 v131, 0x810, v131, v132
s_or_b32 s23, s23, s21
v_or_b32_e32 v132, v1, v132
s_sub_co_i32 s21, s23, s33
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_2)
v_lshrrev_b32_e32 v133, 3, v131
s_max_i32 s21, s21, 0
v_lshrrev_b32_e32 v134, 3, v132
s_lshl_b32 s23, s21, 16
s_lshr_b32 s21, s21, 16
v_and_b32_e32 v133, 0x1f0, v133
s_or_b32 s26, s23, s22
v_and_b32_e32 v134, 0x1f0, v134
s_or_b32 s27, s21, 0x400000
s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)
v_add3_u32 v131, 0, v131, v133
v_add3_u32 v132, 0x167f0, v132, v134
.Lp0103_gluon_band_bb0_5:
s_barrier_signal -1
s_add_nc_u64 s[22:23], s[38:39], s[66:67]
s_mul_hi_u32 s21, s2, 0xcccccccd
s_mul_hi_u32 s42, s41, 0xcccccccd
s_lshr_b32 s21, s21, 2
s_lshr_b32 s42, s42, 2
s_mul_i32 s21, s21, 5
s_mul_i32 s42, s42, 5
s_sub_co_i32 s21, s2, s21
s_sub_co_i32 s42, s41, s42
s_mulk_i32 s21, 0x4800
s_mulk_i32 s42, 0x4800
s_add_co_i32 s21, s1, s21
s_add_nc_u64 s[38:39], s[38:39], 0x80
s_add_co_i32 s2, s2, 1
s_wait_alu depctr_vm_vsrc(0)
v_nop
v_nop
v_nop
v_nop
v_dual_add_nc_u32 v133, s42, v131 :: v_dual_add_nc_u32 v234, s42, v132
s_add_co_i32 s41, s41, 1
s_barrier_wait -1
s_wait_tensorcnt 0xa
tensor_load_to_lds s[20:23], s[12:19]
s_add_nc_u64 s[22:23], s[36:37], s[4:5]
s_add_co_i32 s21, s21, 0x167f0
s_add_nc_u64 s[36:37], s[36:37], 0x80
s_wait_tensorcnt 0xa
tensor_load_to_lds s[20:23], s[24:31]
s_wait_tensorcnt 0x8
s_barrier_signal -1
s_cmp_lg_u32 s41, s40
s_barrier_wait -1
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[134:137], v133
ds_load_b128 v[138:141], v133 offset:32
ds_load_b128 v[142:145], v234
ds_load_b128 v[146:149], v234 offset:32
ds_load_b128 v[150:153], v234 offset:4608
ds_load_b128 v[154:157], v234 offset:4640
ds_load_b128 v[158:161], v234 offset:9216
ds_load_b128 v[162:165], v234 offset:9248
ds_load_b128 v[166:169], v234 offset:13824
ds_load_b128 v[170:173], v234 offset:13856
ds_load_b128 v[174:177], v133 offset:4608
ds_load_b128 v[178:181], v133 offset:4640
ds_load_b128 v[182:185], v133 offset:9216
ds_load_b128 v[186:189], v133 offset:9248
ds_load_b128 v[190:193], v133 offset:13824
ds_load_b128 v[194:197], v133 offset:13856
ds_load_b128 v[198:201], v133 offset:64
ds_load_b128 v[202:205], v133 offset:96
ds_load_b128 v[206:209], v234 offset:64
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[122:129], v[142:149], v[134:141], v[122:129]
s_wait_dscnt 0xd
v_wmma_f32_16x16x32_bf16 v[114:121], v[150:157], v[134:141], v[114:121]
s_wait_dscnt 0xb
v_wmma_f32_16x16x32_bf16 v[106:113], v[158:165], v[134:141], v[106:113]
s_wait_dscnt 0x9
v_wmma_f32_16x16x32_bf16 v[98:105], v[166:173], v[134:141], v[98:105]
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[210:213], v234 offset:96
ds_load_b128 v[214:217], v234 offset:4672
ds_load_b128 v[218:221], v234 offset:4704
ds_load_b128 v[222:225], v234 offset:9280
ds_load_b128 v[226:229], v234 offset:9312
ds_load_b128 v[230:233], v234 offset:13888
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[234:237], v234 offset:13920
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[90:97], v[142:149], v[174:181], v[90:97]
ds_load_b128 v[238:241], v133 offset:4672
ds_load_b128 v[242:245], v133 offset:4704
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[134:137], v133 offset:9280
ds_load_b128 v[138:141], v133 offset:9312
ds_load_b128 v[246:249], v133 offset:13888
ds_load_b128 v[250:253], v133 offset:13920
v_wmma_f32_16x16x32_bf16 v[82:89], v[150:157], v[174:181], v[82:89]
v_wmma_f32_16x16x32_bf16 v[74:81], v[158:165], v[174:181], v[74:81]
v_wmma_f32_16x16x32_bf16 v[66:73], v[166:173], v[174:181], v[66:73]
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[58:65], v[142:149], v[182:189], v[58:65]
v_wmma_f32_16x16x32_bf16 v[50:57], v[150:157], v[182:189], v[50:57]
v_wmma_f32_16x16x32_bf16 v[42:49], v[158:165], v[182:189], v[42:49]
v_wmma_f32_16x16x32_bf16 v[34:41], v[166:173], v[182:189], v[34:41]
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[26:33], v[142:149], v[190:197], v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[150:157], v[190:197], v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[158:165], v[190:197], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[166:173], v[190:197], v[2:9]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[122:129], v[206:213], v[198:205], v[122:129]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[114:121], v[214:221], v[198:205], v[114:121]
s_wait_dscnt 0x8
v_wmma_f32_16x16x32_bf16 v[106:113], v[222:229], v[198:205], v[106:113]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[98:105], v[230:237], v[198:205], v[98:105]
s_wait_dscnt 0x4
v_wmma_f32_16x16x32_bf16 v[90:97], v[206:213], v[238:245], v[90:97]
v_wmma_f32_16x16x32_bf16 v[82:89], v[214:221], v[238:245], v[82:89]
v_wmma_f32_16x16x32_bf16 v[74:81], v[222:229], v[238:245], v[74:81]
v_wmma_f32_16x16x32_bf16 v[66:73], v[230:237], v[238:245], v[66:73]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[58:65], v[206:213], v[134:141], v[58:65]
v_wmma_f32_16x16x32_bf16 v[50:57], v[214:221], v[134:141], v[50:57]
v_wmma_f32_16x16x32_bf16 v[42:49], v[222:229], v[134:141], v[42:49]
v_wmma_f32_16x16x32_bf16 v[34:41], v[230:237], v[134:141], v[34:41]
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[26:33], v[206:213], v[246:253], v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[214:221], v[246:253], v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[222:229], v[246:253], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[230:237], v[246:253], v[2:9]
s_cbranch_scc1 .Lp0103_gluon_band_bb0_5
s_mul_hi_u32 s1, s2, 0xcccccccd
s_mov_b32 s19, s40
s_lshr_b32 s1, s1, 2
v_mov_b32_e32 v131, v130
s_mul_i32 s1, s1, 5
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_sub_co_i32 s1, s2, s1
s_lshl_b32 s13, s1, 13
s_branch .Lp0103_gluon_band_bb0_8
.Lp0103_gluon_band_bb0_7:
v_mov_b32_e32 v9, 0
s_mov_b32 s13, 0x8000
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
v_dual_mov_b32 v26, v9 :: v_dual_mov_b32 v41, v9
v_dual_mov_b32 v40, v9 :: v_dual_mov_b32 v39, v9
v_dual_mov_b32 v38, v9 :: v_dual_mov_b32 v37, v9
v_dual_mov_b32 v36, v9 :: v_dual_mov_b32 v35, v9
v_dual_mov_b32 v34, v9 :: v_dual_mov_b32 v49, v9
v_dual_mov_b32 v48, v9 :: v_dual_mov_b32 v47, v9
v_dual_mov_b32 v46, v9 :: v_dual_mov_b32 v45, v9
v_dual_mov_b32 v44, v9 :: v_dual_mov_b32 v43, v9
v_dual_mov_b32 v42, v9 :: v_dual_mov_b32 v57, v9
v_dual_mov_b32 v56, v9 :: v_dual_mov_b32 v55, v9
v_dual_mov_b32 v54, v9 :: v_dual_mov_b32 v53, v9
v_dual_mov_b32 v52, v9 :: v_dual_mov_b32 v51, v9
v_dual_mov_b32 v50, v9 :: v_dual_mov_b32 v65, v9
v_dual_mov_b32 v64, v9 :: v_dual_mov_b32 v63, v9
v_dual_mov_b32 v62, v9 :: v_dual_mov_b32 v61, v9
v_dual_mov_b32 v60, v9 :: v_dual_mov_b32 v59, v9
v_dual_mov_b32 v58, v9 :: v_dual_mov_b32 v73, v9
v_dual_mov_b32 v72, v9 :: v_dual_mov_b32 v71, v9
v_dual_mov_b32 v70, v9 :: v_dual_mov_b32 v69, v9
v_dual_mov_b32 v68, v9 :: v_dual_mov_b32 v67, v9
v_dual_mov_b32 v66, v9 :: v_dual_mov_b32 v81, v9
v_dual_mov_b32 v80, v9 :: v_dual_mov_b32 v79, v9
v_dual_mov_b32 v78, v9 :: v_dual_mov_b32 v77, v9
v_dual_mov_b32 v76, v9 :: v_dual_mov_b32 v75, v9
v_dual_mov_b32 v74, v9 :: v_dual_mov_b32 v89, v9
v_dual_mov_b32 v88, v9 :: v_dual_mov_b32 v87, v9
v_dual_mov_b32 v86, v9 :: v_dual_mov_b32 v85, v9
v_dual_mov_b32 v84, v9 :: v_dual_mov_b32 v83, v9
v_dual_mov_b32 v82, v9 :: v_dual_mov_b32 v97, v9
v_dual_mov_b32 v96, v9 :: v_dual_mov_b32 v95, v9
v_dual_mov_b32 v94, v9 :: v_dual_mov_b32 v93, v9
v_dual_mov_b32 v92, v9 :: v_dual_mov_b32 v91, v9
v_dual_mov_b32 v90, v9 :: v_dual_mov_b32 v105, v9
v_dual_mov_b32 v104, v9 :: v_dual_mov_b32 v103, v9
v_dual_mov_b32 v102, v9 :: v_dual_mov_b32 v101, v9
v_dual_mov_b32 v100, v9 :: v_dual_mov_b32 v99, v9
v_dual_mov_b32 v98, v9 :: v_dual_mov_b32 v113, v9
v_dual_mov_b32 v112, v9 :: v_dual_mov_b32 v111, v9
v_dual_mov_b32 v110, v9 :: v_dual_mov_b32 v109, v9
v_dual_mov_b32 v108, v9 :: v_dual_mov_b32 v107, v9
v_dual_mov_b32 v106, v9 :: v_dual_mov_b32 v121, v9
v_dual_mov_b32 v120, v9 :: v_dual_mov_b32 v119, v9
v_dual_mov_b32 v118, v9 :: v_dual_mov_b32 v117, v9
v_dual_mov_b32 v116, v9 :: v_dual_mov_b32 v115, v9
v_dual_mov_b32 v114, v9 :: v_dual_mov_b32 v129, v9
v_dual_mov_b32 v128, v9 :: v_dual_mov_b32 v127, v9
v_dual_mov_b32 v126, v9 :: v_dual_mov_b32 v125, v9
v_dual_mov_b32 v124, v9 :: v_dual_mov_b32 v123, v9
v_mov_b32_e32 v122, v9
.Lp0103_gluon_band_bb0_8:
s_barrier_signal -1
v_and_b32_e32 v0, 15, v0
s_lshl_b32 s1, s35, 5
s_lshl_b32 s16, s0, 6
v_and_or_b32 v130, s1, 32, v131
s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
v_dual_lshlrev_b32 v132, 7, v0 :: v_dual_lshrrev_b32 v130, 1, v130
v_or_b32_e32 v1, v1, v132
s_and_b32 s28, s1, 64
s_wait_alu depctr_vm_vsrc(0)
s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)
v_or_b32_e32 v133, s62, v130
v_dual_lshrrev_b32 v135, 3, v1 :: v_dual_bitop2_b32 v134, 32, v130 bitop3:0x54
v_or_b32_e32 v136, 64, v130
v_or_b32_e32 v137, 0x60, v130
s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)
v_cmp_gt_i32_e64 s1, s9, v133
v_or_b32_e32 v133, s62, v134
v_and_b32_e32 v135, 0x1f0, v135
v_or_b32_e32 v138, s62, v136
v_or_b32_e32 v139, s62, v137
s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)
v_cmp_gt_i32_e64 s2, s9, v133
v_add_nc_u32_e32 v1, v135, v1
s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)
v_cmp_gt_i32_e64 s0, s9, v138
v_cmp_gt_i32_e32 vcc_lo, s9, v139
s_barrier_wait -1
s_lshr_b32 s9, s13, 3
s_mov_b32 s27, 0
s_add_nc_u64 s[14:15], s[38:39], s[66:67]
s_mov_b32 s12, 1
s_mov_b32 s24, 32
s_mov_b32 s20, 0x7110000
s_mov_b32 s25, s17
s_mov_b32 s26, s18
s_sub_co_i32 s10, s10, s16
s_add_co_i32 s9, s9, s13
s_add_co_i32 s10, s10, 64
s_lshl1_add_u32 s9, s9, 0
s_max_i32 s64, s10, 0
s_lshl1_add_u32 s13, s63, s9
s_lshr_b64 s[16:17], s[64:65], 16
s_lshl_b32 s21, s64, 16
s_and_b32 s9, s16, 0x7fff
s_lshr_b32 s18, s16, 16
s_lshr_b64 s[16:17], s[10:11], 16
s_or_b32 s18, s18, s61
s_lshr_b32 s11, s16, 16
s_sub_co_i32 s17, s18, s33
s_or_b32 s11, s11, s3
s_max_i32 s3, s17, 0
s_max_i32 s11, s11, 0
s_lshl_b32 s17, s3, 16
s_lshr_b32 s3, s3, 16
s_or_b32 s22, s17, s9
s_or_b32 s23, s3, 0x400000
s_and_b32 s3, s10, 0xffff
s_wait_tensorcnt 0xa
tensor_load_to_lds s[12:15], s[20:27]
s_lshl_b32 s9, s16, 16
s_and_b32 s16, s11, 0x7fff0000
s_or_b32 s9, s9, s3
s_add_co_i32 s13, s13, 0x167f0
s_max_i32 s10, s9, 0
s_add_nc_u64 s[14:15], s[36:37], s[4:5]
s_lshr_b64 s[4:5], s[10:11], 16
s_lshl_b32 s21, s10, 16
s_and_b32 s3, s4, 0x7fff
s_lshr_b32 s4, s4, 16
s_mov_b32 s25, s29
s_or_b32 s4, s4, s16
s_mov_b32 s26, s30
s_sub_co_i32 s4, s4, s33
s_mul_hi_u32 s5, s19, 0xcccccccd
s_max_i32 s4, s4, 0
s_lshr_b32 s5, s5, 2
s_lshl_b32 s9, s4, 16
s_lshr_b32 s4, s4, 16
s_or_b32 s22, s9, s3
s_or_b32 s23, s4, 0x400000
s_mul_i32 s5, s5, 5
s_wait_tensorcnt 0xa
tensor_load_to_lds s[12:15], s[20:27]
s_wait_tensorcnt 0x8
s_barrier_signal -1
s_sub_co_i32 s3, s19, s5
s_lshl_b32 s4, s28, 5
s_mulk_i32 s3, 0x4800
v_or3_b32 v131, s4, v131, v132
v_add3_u32 v222, s3, v1, 0x167f0
s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)
v_lshrrev_b32_e32 v132, 3, v131
v_and_b32_e32 v132, 0x1f0, v132
s_lshr_b32 s4, s28, 2
s_add_co_i32 s10, s19, 1
s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
v_dual_add_nc_u32 v250, v132, v131 :: v_dual_bitop2_b32 v0, s4, v0 bitop3:0x54
v_mul_lo_u32 v131, s34, v0
s_delay_alu instid0(VALU_DEP_2)
v_dual_add_nc_u32 v246, s3, v250 :: v_dual_bitop2_b32 v132, 32, v0 bitop3:0x54
v_or_b32_e32 v133, 64, v0
v_or_b32_e32 v135, 0x60, v0
v_or_b32_e32 v0, s60, v0
v_add_lshl_u32 v194, v131, v130, 1
v_mul_lo_u32 v138, s34, v132
v_mul_lo_u32 v139, s34, v133
v_mul_lo_u32 v140, s34, v135
v_cmp_gt_i32_e64 s4, s8, v0
v_or_b32_e32 v0, s60, v132
v_or_b32_e32 v132, s60, v133
v_or_b32_e32 v133, s60, v135
v_add_lshl_u32 v195, v131, v134, 1
v_add_lshl_u32 v196, v131, v136, 1
v_add_lshl_u32 v197, v131, v137, 1
v_cmp_gt_i32_e64 s5, s8, v0
v_cmp_gt_i32_e64 s9, s8, v132
v_cmp_gt_i32_e64 s3, s8, v133
v_add_lshl_u32 v0, v138, v130, 1
v_add_lshl_u32 v206, v138, v134, 1
v_add_lshl_u32 v207, v138, v136, 1
v_add_lshl_u32 v226, v138, v137, 1
v_add_lshl_u32 v251, v139, v130, 1
v_add_lshl_u32 v252, v139, v134, 1
v_add_lshl_u32 v253, v139, v136, 1
v_add_lshl_u32 v254, v139, v137, 1
v_add_lshl_u32 v255, v140, v130, 1
s_set_vgpr_msb 64
v_add_lshl_u32 v0 /*v256*/, v140, v134, 1
v_add_lshl_u32 v1 /*v257*/, v140, v136, 1
v_add_lshl_u32 v2 /*v258*/, v140, v137, 1
s_barrier_wait -1
s_and_b32 s8, s4, s1
s_wait_alu depctr_va_vdst(0)
s_set_vgpr_msb 0x4000
ds_load_b128 v[130:133], v246
ds_load_b128 v[134:137], v246 offset:32
ds_load_b128 v[138:141], v222
ds_load_b128 v[142:145], v222 offset:32
ds_load_b128 v[146:149], v222 offset:4608
ds_load_b128 v[150:153], v222 offset:4640
ds_load_b128 v[154:157], v222 offset:9216
ds_load_b128 v[158:161], v222 offset:9248
ds_load_b128 v[162:165], v222 offset:13824
ds_load_b128 v[166:169], v222 offset:13856
ds_load_b128 v[170:173], v246 offset:4608
ds_load_b128 v[174:177], v246 offset:4640
ds_load_b128 v[178:181], v246 offset:9216
ds_load_b128 v[182:185], v246 offset:9248
ds_load_b128 v[186:189], v246 offset:13824
ds_load_b128 v[190:193], v246 offset:13856
s_set_vgpr_msb 64
v_cndmask_b32_e64 v130 /*v386*/, 0x80000000, v194, s8
s_and_b32 s8, s4, s2
s_add_co_i32 s14, s19, 2
v_cndmask_b32_e64 v131 /*v387*/, 0x80000000, v195, s8
s_and_b32 s8, s4, s0
s_add_co_i32 s15, s19, 3
v_cndmask_b32_e64 v132 /*v388*/, 0x80000000, v196, s8
s_and_b32 s4, s4, vcc_lo
s_add_co_i32 s8, s19, 4
v_cndmask_b32_e64 v133 /*v389*/, 0x80000000, v197, s4
s_and_b32 s4, s5, s1
s_ashr_i32 s61, s60, 31
s_wait_alu depctr_va_vdst(0)
s_set_vgpr_msb 0x4000
ds_load_b128 v[194:197], v246 offset:64
ds_load_b128 v[198:201], v246 offset:96
ds_load_b128 v[202:205], v222 offset:64
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[122:129], v[138:145], v[130:137], v[122:129]
s_ashr_i32 s35, s34, 31
v_cndmask_b32_e64 v0, 0x80000000, v0, s4
s_wait_dscnt 0xd
v_wmma_f32_16x16x32_bf16 v[114:121], v[146:153], v[130:137], v[114:121]
s_and_b32 s4, s5, s2
s_ashr_i32 s63, s62, 31
s_mul_hi_u32 s11, s10, 0xcccccccd
s_set_vgpr_msb 64
v_cndmask_b32_e64 v134 /*v390*/, 0x80000000, v206, s4
s_set_vgpr_msb 0x4000
s_wait_dscnt 0xb
v_wmma_f32_16x16x32_bf16 v[106:113], v[154:161], v[130:137], v[106:113]
s_and_b32 s4, s5, s0
s_wait_dscnt 0x9
v_wmma_f32_16x16x32_bf16 v[98:105], v[162:169], v[130:137], v[98:105]
s_mul_hi_u32 s16, s14, 0xcccccccd
s_set_vgpr_msb 64
v_cndmask_b32_e64 v135 /*v391*/, 0x80000000, v207, s4
s_wait_alu depctr_va_vdst(0)
s_set_vgpr_msb 0x4000
ds_load_b128 v[206:209], v222 offset:96
ds_load_b128 v[130:133], v222 offset:4672
ds_load_b128 v[134:137], v222 offset:4704
ds_load_b128 v[210:213], v222 offset:9280
ds_load_b128 v[214:217], v222 offset:9312
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[90:97], v[138:145], v[170:177], v[90:97]
ds_load_b128 v[218:221], v222 offset:13888
s_and_b32 s4, s5, vcc_lo
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[222:225], v222 offset:13920
s_mul_hi_u32 s5, s15, 0xcccccccd
s_set_vgpr_msb 64
v_cndmask_b32_e64 v136 /*v392*/, 0x80000000, v226, s4
s_wait_alu depctr_va_vdst(0)
s_set_vgpr_msb 0x4000
ds_load_b128 v[226:229], v246 offset:4672
v_wmma_f32_16x16x32_bf16 v[82:89], v[146:153], v[170:177], v[82:89]
ds_load_b128 v[230:233], v246 offset:4704
ds_load_b128 v[234:237], v246 offset:9280
ds_load_b128 v[238:241], v246 offset:9312
ds_load_b128 v[242:245], v246 offset:13888
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[246:249], v246 offset:13920
s_and_b32 s4, s9, s1
v_wmma_f32_16x16x32_bf16 v[74:81], v[154:161], v[170:177], v[74:81]
s_lshr_b32 s11, s11, 2
s_set_vgpr_msb 64
v_cndmask_b32_e64 v137 /*v393*/, 0x80000000, v251, s4
s_set_vgpr_msb 0x4000
v_wmma_f32_16x16x32_bf16 v[66:73], v[162:169], v[170:177], v[66:73]
s_and_b32 s4, s9, s2
s_mul_i32 s11, s11, 5
s_mul_hi_u32 s17, s8, 0xcccccccd
s_set_vgpr_msb 64
v_cndmask_b32_e64 v138 /*v394*/, 0x80000000, v252, s4
s_set_vgpr_msb 0x4000
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[58:65], v[138:145], v[178:185], v[58:65]
s_and_b32 s4, s9, s0
v_wmma_f32_16x16x32_bf16 v[50:57], v[146:153], v[178:185], v[50:57]
s_sub_co_i32 s10, s10, s11
s_set_vgpr_msb 64
v_cndmask_b32_e64 v139 /*v395*/, 0x80000000, v253, s4
s_set_vgpr_msb 0x4000
v_wmma_f32_16x16x32_bf16 v[42:49], v[154:161], v[178:185], v[42:49]
s_mul_i32 s4, s10, 0x4800
s_mul_u64 s[12:13], s[60:61], s[34:35]
s_lshl_b64 s[10:11], s[62:63], 1
s_set_vgpr_msb 64
v_add_nc_u32_e32 v6 /*v262*/, s4, v250
v_add3_u32 v18 /*v274*/, s4, v1, 0x167f0
s_set_vgpr_msb 0x4000
v_wmma_f32_16x16x32_bf16 v[34:41], v[162:169], v[178:185], v[34:41]
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[26:33], v[138:145], v[186:193], v[26:33]
s_and_b32 s4, s9, vcc_lo
s_lshr_b32 s9, s16, 2
s_set_vgpr_msb 64
v_cndmask_b32_e64 v140 /*v396*/, 0x80000000, v254, s4
s_set_vgpr_msb 0x4000
v_wmma_f32_16x16x32_bf16 v[18:25], v[146:153], v[186:193], v[18:25]
s_wait_tensorcnt 0x6
s_wait_dscnt 0x0
s_barrier_signal -1
s_and_b32 s1, s3, s1
v_wmma_f32_16x16x32_bf16 v[10:17], v[154:161], v[186:193], v[10:17]
s_lshr_b32 s4, s5, 2
s_set_vgpr_msb 64
v_cndmask_b32_e64 v141 /*v397*/, 0x80000000, v255, s1
s_set_vgpr_msb 0x4000
v_wmma_f32_16x16x32_bf16 v[2:9], v[162:169], v[186:193], v[2:9]
s_and_b32 s1, s3, s2
s_lshr_b32 s2, s17, 2
s_mul_i32 s9, s9, 5
s_set_vgpr_msb 0x44
v_cndmask_b32_e64 v142 /*v398*/, 0x80000000, v0 /*v256*/, s1
s_set_vgpr_msb 0x4400
v_wmma_f32_16x16x32_bf16 v[122:129], v[202:209], v[194:201], v[122:129]
s_and_b32 s0, s3, s0
v_wmma_f32_16x16x32_bf16 v[114:121], v[130:137], v[194:201], v[114:121]
s_mul_i32 s4, s4, 5
s_set_vgpr_msb 0x44
v_cndmask_b32_e64 v143 /*v399*/, 0x80000000, v1 /*v257*/, s0
s_set_vgpr_msb 0x4400
v_wmma_f32_16x16x32_bf16 v[106:113], v[210:217], v[194:201], v[106:113]
s_barrier_wait -1
s_and_b32 vcc_lo, s3, vcc_lo
s_mul_i32 s2, s2, 5
s_wait_alu depctr_va_vdst(10)
s_set_vgpr_msb 1
ds_load_b128 v[138:141], v6 /*v262*/
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[98:105], v[218:225], v[194:201], v[98:105]
s_lshl_b64 s[0:1], s[12:13], 1
s_set_vgpr_msb 0x44
v_cndmask_b32_e32 v144 /*v400*/, 0x80000000, v2 /*v258*/, vcc_lo
s_set_vgpr_msb 0x4401
ds_load_b128 v[142:145], v6 /*v262*/ offset:32
s_wait_alu depctr_va_vdst(10)
ds_load_b128 v[146:149], v18 /*v274*/
ds_load_b128 v[150:153], v18 /*v274*/ offset:32
s_wait_alu depctr_va_vdst(9)
ds_load_b128 v[154:157], v18 /*v274*/ offset:4608
ds_load_b128 v[158:161], v18 /*v274*/ offset:4640
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[90:97], v[202:209], v[226:233], v[90:97]
s_wait_alu depctr_va_vdst(8)
s_set_vgpr_msb 1
ds_load_b128 v[162:165], v18 /*v274*/ offset:9216
s_sub_co_i32 s3, s14, s9
ds_load_b128 v[166:169], v18 /*v274*/ offset:9248
s_mulk_i32 s3, 0x4800
s_sub_co_i32 s4, s15, s4
ds_load_b128 v[170:173], v18 /*v274*/ offset:13824
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[82:89], v[130:137], v[226:233], v[82:89]
s_mulk_i32 s4, 0x4800
s_set_vgpr_msb 64
v_add_nc_u32_e32 v26 /*v282*/, s3, v250
v_add3_u32 v54 /*v310*/, s3, v1, 0x167f0
s_set_vgpr_msb 0x4001
ds_load_b128 v[174:177], v18 /*v274*/ offset:13856
s_set_vgpr_msb 0x140
v_add_nc_u32_e32 v58 /*v314*/, s4, v250
s_set_vgpr_msb 0x4001
ds_load_b128 v[178:181], v6 /*v262*/ offset:4608
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[74:81], v[210:217], v[226:233], v[74:81]
s_set_vgpr_msb 64
v_add3_u32 v110 /*v366*/, s4, v1, 0x167f0
s_set_vgpr_msb 0x4001
ds_load_b128 v[182:185], v6 /*v262*/ offset:4640
ds_load_b128 v[186:189], v6 /*v262*/ offset:64
ds_load_b128 v[190:193], v6 /*v262*/ offset:96
s_wait_alu depctr_va_vdst(8)
ds_load_b128 v[194:197], v6 /*v262*/ offset:4672
ds_load_b128 v[198:201], v6 /*v262*/ offset:4704
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[66:73], v[218:225], v[226:233], v[66:73]
s_sub_co_i32 s2, s8, s2
s_add_nc_u64 s[0:1], s[6:7], s[0:1]
s_mulk_i32 s2, 0x4800
s_add_nc_u64 s[0:1], s[0:1], s[10:11]
s_set_vgpr_msb 64
v_add_nc_u32_e32 v114 /*v370*/, s2, v250
s_set_vgpr_msb 0x4000
v_wmma_f32_16x16x32_bf16 v[58:65], v[202:209], v[234:241], v[58:65]
v_add3_u32 v1, s2, v1, 0x167f0
v_wmma_f32_16x16x32_bf16 v[50:57], v[130:137], v[234:241], v[50:57]
s_or_b64 s[24:25], s[0:1], 0xfc00000000000000
s_mov_b32 s26, 0xffffff
v_wmma_f32_16x16x32_bf16 v[42:49], v[210:217], v[234:241], v[42:49]
s_wait_alu depctr_va_vdst(5)
s_set_vgpr_msb 1
ds_load_b128 v[226:229], v6 /*v262*/ offset:9216
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[34:41], v[218:225], v[234:241], v[34:41]
s_set_vgpr_msb 1
ds_load_b128 v[230:233], v6 /*v262*/ offset:9248
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[234:237], v6 /*v262*/ offset:13824
ds_load_b128 v[238:241], v6 /*v262*/ offset:13856
ds_load_b128 v[250:253], v6 /*v262*/ offset:9280
ds_load_b128 v[254:257], v6 /*v262*/ offset:9312
s_set_vgpr_msb 0x141
ds_load_b128 v[2:5] /*v[258:261]*/, v6 /*v262*/ offset:13888
s_set_vgpr_msb 0x4100
v_wmma_f32_16x16x32_bf16 v[26:33], v[202:209], v[242:249], v[26:33]
s_wait_alu depctr_vm_vsrc(0)
s_set_vgpr_msb 0x41
ds_load_b128 v[6:9] /*v[262:265]*/, v6 /*v262*/ offset:13920
ds_load_b128 v[10:13] /*v[266:269]*/, v18 /*v274*/ offset:64
s_set_vgpr_msb 0x4100
v_wmma_f32_16x16x32_bf16 v[18:25], v[130:137], v[242:249], v[18:25]
s_set_vgpr_msb 0x41
ds_load_b128 v[14:17] /*v[270:273]*/, v18 /*v274*/ offset:96
s_wait_alu depctr_va_vdst(0)
s_set_vgpr_msb 0x4101
ds_load_b128 v[130:133], v18 /*v274*/ offset:4672
ds_load_b128 v[134:137], v18 /*v274*/ offset:4704
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[10:17], v[210:217], v[242:249], v[10:17]
s_set_vgpr_msb 1
ds_load_b128 v[202:205], v18 /*v274*/ offset:9280
ds_load_b128 v[206:209], v18 /*v274*/ offset:9312
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[210:213], v18 /*v274*/ offset:13888
ds_load_b128 v[214:217], v18 /*v274*/ offset:13920
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[2:9], v[218:225], v[242:249], v[2:9]
s_wait_dscnt 0x1c
v_wmma_f32_16x16x32_bf16 v[122:129], v[146:153], v[138:145], v[122:129]
s_wait_dscnt 0x1a
v_wmma_f32_16x16x32_bf16 v[114:121], v[154:161], v[138:145], v[114:121]
s_wait_dscnt 0x18
v_wmma_f32_16x16x32_bf16 v[106:113], v[162:169], v[138:145], v[106:113]
s_wait_dscnt 0x16
v_wmma_f32_16x16x32_bf16 v[98:105], v[170:177], v[138:145], v[98:105]
s_wait_dscnt 0x14
v_wmma_f32_16x16x32_bf16 v[90:97], v[146:153], v[178:185], v[90:97]
v_wmma_f32_16x16x32_bf16 v[82:89], v[154:161], v[178:185], v[82:89]
v_wmma_f32_16x16x32_bf16 v[74:81], v[162:169], v[178:185], v[74:81]
s_wait_tensorcnt 0x4
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[66:73], v[170:177], v[178:185], v[66:73]
v_wmma_f32_16x16x32_bf16 v[58:65], v[146:153], v[226:233], v[58:65]
v_wmma_f32_16x16x32_bf16 v[50:57], v[154:161], v[226:233], v[50:57]
v_wmma_f32_16x16x32_bf16 v[42:49], v[162:169], v[226:233], v[42:49]
s_barrier_wait -1
v_wmma_f32_16x16x32_bf16 v[34:41], v[170:177], v[226:233], v[34:41]
s_wait_alu depctr_va_vdst(8)
s_set_vgpr_msb 1
ds_load_b128 v[138:141], v26 /*v282*/
ds_load_b128 v[142:145], v26 /*v282*/ offset:32
s_wait_alu depctr_va_vdst(4)
ds_load_b128 v[178:181], v26 /*v282*/ offset:64
ds_load_b128 v[182:185], v26 /*v282*/ offset:96
ds_load_b128 v[218:221], v26 /*v282*/ offset:4608
ds_load_b128 v[222:225], v26 /*v282*/ offset:4640
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[226:229], v26 /*v282*/ offset:4672
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[26:33], v[146:153], v[234:241], v[26:33]
s_set_vgpr_msb 1
ds_load_b128 v[230:233], v26 /*v282*/ offset:4704
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[146:149], v26 /*v282*/ offset:9216
ds_load_b128 v[150:153], v26 /*v282*/ offset:9248
ds_load_b128 v[242:245], v26 /*v282*/ offset:9280
ds_load_b128 v[246:249], v26 /*v282*/ offset:9312
s_wait_alu depctr_vm_vsrc(6)
s_set_vgpr_msb 0x141
ds_load_b128 v[18:21] /*v[274:277]*/, v26 /*v282*/ offset:13824
ds_load_b128 v[22:25] /*v[278:281]*/, v26 /*v282*/ offset:13856
s_set_vgpr_msb 0x4100
v_wmma_f32_16x16x32_bf16 v[18:25], v[154:161], v[234:241], v[18:25]
s_wait_alu depctr_va_vdst(0)
s_set_vgpr_msb 1
ds_load_b128 v[154:157], v26 /*v282*/ offset:13888
ds_load_b128 v[158:161], v26 /*v282*/ offset:13920
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[10:17], v[162:169], v[234:241], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[170:177], v[234:241], v[2:9]
s_set_vgpr_msb 1
v_wmma_f32_16x16x32_bf16 v[122:129], v[10:17] /*v[266:273]*/, v[186:193], v[122:129]
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[114:121], v[130:137], v[186:193], v[114:121]
v_wmma_f32_16x16x32_bf16 v[106:113], v[202:209], v[186:193], v[106:113]
s_wait_alu depctr_va_vdst(4)
s_set_vgpr_msb 1
ds_load_b128 v[162:165], v54 /*v310*/
ds_load_b128 v[166:169], v54 /*v310*/ offset:32
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[170:173], v54 /*v310*/ offset:4608
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[98:105], v[210:217], v[186:193], v[98:105]
s_set_vgpr_msb 1
ds_load_b128 v[174:177], v54 /*v310*/ offset:4640
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[186:189], v54 /*v310*/ offset:9216
ds_load_b128 v[190:193], v54 /*v310*/ offset:9248
ds_load_b128 v[234:237], v54 /*v310*/ offset:13824
ds_load_b128 v[238:241], v54 /*v310*/ offset:13856
s_wait_alu depctr_vm_vsrc(6)
s_set_vgpr_msb 0x141
ds_load_b128 v[26:29] /*v[282:285]*/, v54 /*v310*/ offset:64
ds_load_b128 v[30:33] /*v[286:289]*/, v54 /*v310*/ offset:96
s_set_vgpr_msb 0x4101
v_wmma_f32_16x16x32_bf16 v[90:97], v[10:17] /*v[266:273]*/, v[194:201], v[90:97]
s_set_vgpr_msb 0x141
ds_load_b128 v[34:37] /*v[290:293]*/, v54 /*v310*/ offset:4672
ds_load_b128 v[38:41] /*v[294:297]*/, v54 /*v310*/ offset:4704
ds_load_b128 v[42:45] /*v[298:301]*/, v54 /*v310*/ offset:9280
ds_load_b128 v[46:49] /*v[302:305]*/, v54 /*v310*/ offset:9312
ds_load_b128 v[50:53] /*v[306:309]*/, v54 /*v310*/ offset:13888
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[54:57] /*v[310:313]*/, v54 /*v310*/ offset:13920
s_set_vgpr_msb 0x4100
v_wmma_f32_16x16x32_bf16 v[82:89], v[130:137], v[194:201], v[82:89]
v_wmma_f32_16x16x32_bf16 v[74:81], v[202:209], v[194:201], v[74:81]
v_wmma_f32_16x16x32_bf16 v[66:73], v[210:217], v[194:201], v[66:73]
s_set_vgpr_msb 1
v_wmma_f32_16x16x32_bf16 v[58:65], v[10:17] /*v[266:273]*/, v[250:257], v[58:65]
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[50:57], v[130:137], v[250:257], v[50:57]
v_wmma_f32_16x16x32_bf16 v[42:49], v[202:209], v[250:257], v[42:49]
v_wmma_f32_16x16x32_bf16 v[34:41], v[210:217], v[250:257], v[34:41]
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[26:33], v[10:17] /*v[266:273]*/, v[2:9] /*v[258:265]*/, v[26:33]
s_wait_tensorcnt 0x2
s_set_vgpr_msb 0x504
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[18:25], v[130:137], v[2:9] /*v[258:265]*/, v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[202:209], v[2:9] /*v[258:265]*/, v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[210:217], v[2:9] /*v[258:265]*/, v[2:9]
s_set_vgpr_msb 0x400
v_wmma_f32_16x16x32_bf16 v[122:129], v[162:169], v[138:145], v[122:129]
s_barrier_wait -1
v_wmma_f32_16x16x32_bf16 v[114:121], v[170:177], v[138:145], v[114:121]
s_wait_alu depctr_va_vdst(4)
s_set_vgpr_msb 1
ds_load_b128 v[130:133], v58 /*v314*/
ds_load_b128 v[134:137], v58 /*v314*/ offset:32
ds_load_b128 v[194:197], v58 /*v314*/ offset:64
ds_load_b128 v[198:201], v58 /*v314*/ offset:96
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[202:205], v58 /*v314*/ offset:4608
ds_load_b128 v[206:209], v58 /*v314*/ offset:4640
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[210:213], v58 /*v314*/ offset:4672
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[106:113], v[186:193], v[138:145], v[106:113]
s_set_vgpr_msb 1
ds_load_b128 v[214:217], v58 /*v314*/ offset:4704
ds_load_b128 v[250:253], v58 /*v314*/ offset:9216
ds_load_b128 v[254:257], v58 /*v314*/ offset:9248
s_set_vgpr_msb 0x141
ds_load_b128 v[2:5] /*v[258:261]*/, v58 /*v314*/ offset:9280
ds_load_b128 v[6:9] /*v[262:265]*/, v58 /*v314*/ offset:9312
ds_load_b128 v[10:13] /*v[266:269]*/, v58 /*v314*/ offset:13824
ds_load_b128 v[14:17] /*v[270:273]*/, v58 /*v314*/ offset:13856
s_set_vgpr_msb 0x4100
v_wmma_f32_16x16x32_bf16 v[98:105], v[234:241], v[138:145], v[98:105]
s_wait_alu depctr_va_vdst(0)
s_set_vgpr_msb 1
ds_load_b128 v[138:141], v58 /*v314*/ offset:13888
ds_load_b128 v[142:145], v58 /*v314*/ offset:13920
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[90:97], v[162:169], v[218:225], v[90:97]
v_wmma_f32_16x16x32_bf16 v[82:89], v[170:177], v[218:225], v[82:89]
v_wmma_f32_16x16x32_bf16 v[74:81], v[186:193], v[218:225], v[74:81]
v_wmma_f32_16x16x32_bf16 v[66:73], v[234:241], v[218:225], v[66:73]
v_wmma_f32_16x16x32_bf16 v[58:65], v[162:169], v[146:153], v[58:65]
s_wait_alu depctr_va_vdst(1)
s_set_vgpr_msb 1
ds_load_b128 v[218:221], v110 /*v366*/
ds_load_b128 v[222:225], v110 /*v366*/ offset:32
s_wait_alu depctr_vm_vsrc(2)
s_set_vgpr_msb 0x141
ds_load_b128 v[58:61] /*v[314:317]*/, v110 /*v366*/ offset:64
s_set_vgpr_msb 0x4100
v_wmma_f32_16x16x32_bf16 v[50:57], v[170:177], v[146:153], v[50:57]
s_set_vgpr_msb 0x41
ds_load_b128 v[62:65] /*v[318:321]*/, v110 /*v366*/ offset:96
ds_load_b128 v[66:69] /*v[322:325]*/, v110 /*v366*/ offset:4608
ds_load_b128 v[70:73] /*v[326:329]*/, v110 /*v366*/ offset:4640
ds_load_b128 v[74:77] /*v[330:333]*/, v110 /*v366*/ offset:4672
ds_load_b128 v[78:81] /*v[334:337]*/, v110 /*v366*/ offset:4704
ds_load_b128 v[82:85] /*v[338:341]*/, v110 /*v366*/ offset:9216
ds_load_b128 v[86:89] /*v[342:345]*/, v110 /*v366*/ offset:9248
s_set_vgpr_msb 0x4100
v_wmma_f32_16x16x32_bf16 v[42:49], v[186:193], v[146:153], v[42:49]
s_set_vgpr_msb 0x41
ds_load_b128 v[90:93] /*v[346:349]*/, v110 /*v366*/ offset:9280
ds_load_b128 v[94:97] /*v[350:353]*/, v110 /*v366*/ offset:9312
ds_load_b128 v[98:101] /*v[354:357]*/, v110 /*v366*/ offset:13824
ds_load_b128 v[102:105] /*v[358:361]*/, v110 /*v366*/ offset:13856
ds_load_b128 v[106:109] /*v[362:365]*/, v110 /*v366*/ offset:13888
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[110:113] /*v[366:369]*/, v110 /*v366*/ offset:13920
s_set_vgpr_msb 0x4100
v_wmma_f32_16x16x32_bf16 v[34:41], v[234:241], v[146:153], v[34:41]
s_set_vgpr_msb 4
v_wmma_f32_16x16x32_bf16 v[26:33], v[162:169], v[18:25] /*v[274:281]*/, v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[170:177], v[18:25] /*v[274:281]*/, v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[186:193], v[18:25] /*v[274:281]*/, v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[234:241], v[18:25] /*v[274:281]*/, v[2:9]
s_set_vgpr_msb 0x401
v_wmma_f32_16x16x32_bf16 v[122:129], v[26:33] /*v[282:289]*/, v[178:185], v[122:129]
v_wmma_f32_16x16x32_bf16 v[114:121], v[34:41] /*v[290:297]*/, v[178:185], v[114:121]
v_wmma_f32_16x16x32_bf16 v[106:113], v[42:49] /*v[298:305]*/, v[178:185], v[106:113]
s_wait_tensorcnt 0x0
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[98:105], v[50:57] /*v[306:313]*/, v[178:185], v[98:105]
v_wmma_f32_16x16x32_bf16 v[90:97], v[26:33] /*v[282:289]*/, v[226:233], v[90:97]
v_wmma_f32_16x16x32_bf16 v[82:89], v[34:41] /*v[290:297]*/, v[226:233], v[82:89]
v_wmma_f32_16x16x32_bf16 v[74:81], v[42:49] /*v[298:305]*/, v[226:233], v[74:81]
s_barrier_wait -1
v_wmma_f32_16x16x32_bf16 v[66:73], v[50:57] /*v[306:313]*/, v[226:233], v[66:73]
s_wait_alu depctr_va_vdst(12)
ds_load_b128 v[146:149], v114 /*v370*/
ds_load_b128 v[150:153], v114 /*v370*/ offset:32
s_wait_alu depctr_va_vdst(11)
ds_load_b128 v[162:165], v114 /*v370*/ offset:64
ds_load_b128 v[166:169], v114 /*v370*/ offset:96
s_wait_alu depctr_va_vdst(10)
s_set_vgpr_msb 0x100
ds_load_b128 v[170:173], v1
ds_load_b128 v[174:177], v1 offset:32
s_wait_alu depctr_va_vdst(4)
ds_load_b128 v[178:181], v1 offset:64
s_set_vgpr_msb 1
v_wmma_f32_16x16x32_bf16 v[58:65], v[26:33] /*v[282:289]*/, v[242:249], v[58:65]
s_set_vgpr_msb 0x100
ds_load_b128 v[182:185], v1 offset:96
ds_load_b128 v[186:189], v1 offset:4608
ds_load_b128 v[190:193], v1 offset:4640
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[226:229], v1 offset:4672
ds_load_b128 v[230:233], v1 offset:4704
s_set_vgpr_msb 1
ds_load_b128 v[234:237], v114 /*v370*/ offset:4608
ds_load_b128 v[238:241], v114 /*v370*/ offset:4640
v_wmma_f32_16x16x32_bf16 v[50:57], v[34:41] /*v[290:297]*/, v[242:249], v[50:57]
s_set_vgpr_msb 0x141
ds_load_b128 v[18:21] /*v[274:277]*/, v114 /*v370*/ offset:4672
ds_load_b128 v[22:25] /*v[278:281]*/, v114 /*v370*/ offset:4704
s_set_vgpr_msb 0x4101
v_wmma_f32_16x16x32_bf16 v[42:49], v[42:49] /*v[298:305]*/, v[242:249], v[42:49]
v_wmma_f32_16x16x32_bf16 v[34:41], v[50:57] /*v[306:313]*/, v[242:249], v[34:41]
v_wmma_f32_16x16x32_bf16 v[26:33], v[26:33] /*v[282:289]*/, v[154:161], v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[34:41] /*v[290:297]*/, v[154:161], v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[42:49] /*v[298:305]*/, v[154:161], v[10:17]
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[242:245], v114 /*v370*/ offset:9216
ds_load_b128 v[246:249], v114 /*v370*/ offset:9248
s_wait_alu depctr_va_vdst(2)
s_set_vgpr_msb 0x141
ds_load_b128 v[26:29] /*v[282:285]*/, v114 /*v370*/ offset:9280
s_set_vgpr_msb 0x4101
v_wmma_f32_16x16x32_bf16 v[2:9], v[50:57] /*v[306:313]*/, v[154:161], v[2:9]
s_set_vgpr_msb 0x141
ds_load_b128 v[30:33] /*v[286:289]*/, v114 /*v370*/ offset:9312
s_wait_alu depctr_va_vdst(0)
s_set_vgpr_msb 0x4101
ds_load_b128 v[154:157], v114 /*v370*/ offset:13824
ds_load_b128 v[158:161], v114 /*v370*/ offset:13856
s_set_vgpr_msb 0x141
ds_load_b128 v[34:37] /*v[290:293]*/, v114 /*v370*/ offset:13888
ds_load_b128 v[38:41] /*v[294:297]*/, v114 /*v370*/ offset:13920
s_set_vgpr_msb 0x4140
ds_load_b128 v[42:45] /*v[298:301]*/, v1 offset:9216
ds_load_b128 v[46:49] /*v[302:305]*/, v1 offset:9248
s_set_vgpr_msb 0x4000
v_wmma_f32_16x16x32_bf16 v[122:129], v[218:225], v[130:137], v[122:129]
s_set_vgpr_msb 64
ds_load_b128 v[50:53] /*v[306:309]*/, v1 offset:9280
ds_load_b128 v[54:57] /*v[310:313]*/, v1 offset:9312
s_wait_alu depctr_vm_vsrc(4)
ds_load_b128 v[114:117] /*v[370:373]*/, v1 offset:13824
ds_load_b128 v[118:121] /*v[374:377]*/, v1 offset:13856
ds_load_b128 v[122:125] /*v[378:381]*/, v1 offset:13888
ds_load_b128 v[126:129] /*v[382:385]*/, v1 offset:13920
s_set_vgpr_msb 0x4001
v_wmma_f32_16x16x32_bf16 v[114:121], v[66:73] /*v[322:329]*/, v[130:137], v[114:121]
v_wmma_f32_16x16x32_bf16 v[106:113], v[82:89] /*v[338:345]*/, v[130:137], v[106:113]
v_wmma_f32_16x16x32_bf16 v[98:105], v[98:105] /*v[354:361]*/, v[130:137], v[98:105]
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[90:97], v[218:225], v[202:209], v[90:97]
s_set_vgpr_msb 1
v_wmma_f32_16x16x32_bf16 v[82:89], v[66:73] /*v[322:329]*/, v[202:209], v[82:89]
v_wmma_f32_16x16x32_bf16 v[74:81], v[82:89] /*v[338:345]*/, v[202:209], v[74:81]
v_wmma_f32_16x16x32_bf16 v[66:73], v[98:105] /*v[354:361]*/, v[202:209], v[66:73]
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[58:65], v[218:225], v[250:257], v[58:65]
s_set_vgpr_msb 1
v_wmma_f32_16x16x32_bf16 v[50:57], v[66:73] /*v[322:329]*/, v[250:257], v[50:57]
v_wmma_f32_16x16x32_bf16 v[42:49], v[82:89] /*v[338:345]*/, v[250:257], v[42:49]
v_wmma_f32_16x16x32_bf16 v[34:41], v[98:105] /*v[354:361]*/, v[250:257], v[34:41]
s_set_vgpr_msb 0x104
v_wmma_f32_16x16x32_bf16 v[26:33], v[218:225], v[10:17] /*v[266:273]*/, v[26:33]
s_set_vgpr_msb 0x405
v_wmma_f32_16x16x32_bf16 v[18:25], v[66:73] /*v[322:329]*/, v[10:17] /*v[266:273]*/, v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[82:89] /*v[338:345]*/, v[10:17] /*v[266:273]*/, v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[98:105] /*v[354:361]*/, v[10:17] /*v[266:273]*/, v[2:9]
s_set_vgpr_msb 0x501
v_wmma_f32_16x16x32_bf16 v[122:129], v[58:65] /*v[314:321]*/, v[194:201], v[122:129]
v_wmma_f32_16x16x32_bf16 v[114:121], v[74:81] /*v[330:337]*/, v[194:201], v[114:121]
v_wmma_f32_16x16x32_bf16 v[106:113], v[90:97] /*v[346:353]*/, v[194:201], v[106:113]
v_wmma_f32_16x16x32_bf16 v[98:105], v[106:113] /*v[362:369]*/, v[194:201], v[98:105]
v_wmma_f32_16x16x32_bf16 v[90:97], v[58:65] /*v[314:321]*/, v[210:217], v[90:97]
v_wmma_f32_16x16x32_bf16 v[82:89], v[74:81] /*v[330:337]*/, v[210:217], v[82:89]
v_wmma_f32_16x16x32_bf16 v[74:81], v[90:97] /*v[346:353]*/, v[210:217], v[74:81]
v_wmma_f32_16x16x32_bf16 v[66:73], v[106:113] /*v[362:369]*/, v[210:217], v[66:73]
s_set_vgpr_msb 0x105
v_wmma_f32_16x16x32_bf16 v[58:65], v[58:65] /*v[314:321]*/, v[2:9] /*v[258:265]*/, v[58:65]
v_wmma_f32_16x16x32_bf16 v[50:57], v[74:81] /*v[330:337]*/, v[2:9] /*v[258:265]*/, v[50:57]
v_wmma_f32_16x16x32_bf16 v[42:49], v[90:97] /*v[346:353]*/, v[2:9] /*v[258:265]*/, v[42:49]
v_wmma_f32_16x16x32_bf16 v[34:41], v[106:113] /*v[362:369]*/, v[2:9] /*v[258:265]*/, v[34:41]
s_set_vgpr_msb 0x501
v_wmma_f32_16x16x32_bf16 v[26:33], v[58:65] /*v[314:321]*/, v[138:145], v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[74:81] /*v[330:337]*/, v[138:145], v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[90:97] /*v[346:353]*/, v[138:145], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[106:113] /*v[362:369]*/, v[138:145], v[2:9]
s_set_vgpr_msb 0x100
s_wait_dscnt 0x1a
v_wmma_f32_16x16x32_bf16 v[122:129], v[170:177], v[146:153], v[122:129]
s_wait_dscnt 0x16
v_wmma_f32_16x16x32_bf16 v[114:121], v[186:193], v[146:153], v[114:121]
s_set_vgpr_msb 1
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[106:113], v[42:49] /*v[298:305]*/, v[146:153], v[106:113]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[98:105], v[114:121] /*v[370:377]*/, v[146:153], v[98:105]
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[90:97], v[170:177], v[234:241], v[90:97]
v_wmma_f32_16x16x32_bf16 v[82:89], v[186:193], v[234:241], v[82:89]
s_set_vgpr_msb 1
v_wmma_f32_16x16x32_bf16 v[74:81], v[42:49] /*v[298:305]*/, v[234:241], v[74:81]
v_wmma_f32_16x16x32_bf16 v[66:73], v[114:121] /*v[370:377]*/, v[234:241], v[66:73]
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[58:65], v[170:177], v[242:249], v[58:65]
v_wmma_f32_16x16x32_bf16 v[50:57], v[186:193], v[242:249], v[50:57]
s_set_vgpr_msb 1
v_wmma_f32_16x16x32_bf16 v[42:49], v[42:49] /*v[298:305]*/, v[242:249], v[42:49]
v_wmma_f32_16x16x32_bf16 v[34:41], v[114:121] /*v[370:377]*/, v[242:249], v[34:41]
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[26:33], v[170:177], v[154:161], v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[186:193], v[154:161], v[18:25]
s_set_vgpr_msb 1
v_wmma_f32_16x16x32_bf16 v[10:17], v[42:49] /*v[298:305]*/, v[154:161], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[114:121] /*v[370:377]*/, v[154:161], v[2:9]
s_set_vgpr_msb 0x100
v_wmma_f32_16x16x32_bf16 v[122:129], v[178:185], v[162:169], v[122:129]
v_wmma_f32_16x16x32_bf16 v[114:121], v[226:233], v[162:169], v[114:121]
v_nop
v_nop
v_nop
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v122, v122, v123
v_cvt_pk_bf16_f32 v123, v124, v125
s_delay_alu instid0(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v124, v126, v127
v_cvt_pk_bf16_f32 v125, v128, v129
s_set_vgpr_msb 1
v_wmma_f32_16x16x32_bf16 v[106:113], v[50:57] /*v[306:313]*/, v[162:169], v[106:113]
s_set_vgpr_msb 0x100
v_cvt_pk_bf16_f32 v114, v114, v115
v_cvt_pk_bf16_f32 v115, v116, v117
v_cvt_pk_bf16_f32 v116, v118, v119
v_cvt_pk_bf16_f32 v117, v120, v121
s_set_vgpr_msb 1
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[98:105], v[122:129] /*v[378:385]*/, v[162:169], v[98:105]
s_set_vgpr_msb 0x100
v_cvt_pk_bf16_f32 v106, v106, v107
v_cvt_pk_bf16_f32 v107, v108, v109
v_cvt_pk_bf16_f32 v108, v110, v111
v_cvt_pk_bf16_f32 v109, v112, v113
s_set_vgpr_msb 4
v_wmma_f32_16x16x32_bf16 v[90:97], v[178:185], v[18:25] /*v[274:281]*/, v[90:97]
s_set_vgpr_msb 0x400
v_cvt_pk_bf16_f32 v98, v98, v99
v_cvt_pk_bf16_f32 v99, v100, v101
v_cvt_pk_bf16_f32 v100, v102, v103
v_cvt_pk_bf16_f32 v101, v104, v105
s_set_vgpr_msb 4
v_wmma_f32_16x16x32_bf16 v[82:89], v[226:233], v[18:25] /*v[274:281]*/, v[82:89]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x401
buffer_store_b128 v[122:125], v130 /*v386*/, s[24:27], null offen
s_set_vgpr_msb 0x100
v_cvt_pk_bf16_f32 v90, v90, v91
v_cvt_pk_bf16_f32 v91, v92, v93
v_cvt_pk_bf16_f32 v92, v94, v95
v_cvt_pk_bf16_f32 v93, v96, v97
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[74:81], v[50:57] /*v[306:313]*/, v[18:25] /*v[274:281]*/, v[74:81]
s_wait_alu depctr_va_vdst(14)
buffer_store_b128 v[114:117], v131 /*v387*/, s[24:27], null offen
s_set_vgpr_msb 0x500
v_cvt_pk_bf16_f32 v82, v82, v83
v_cvt_pk_bf16_f32 v83, v84, v85
v_cvt_pk_bf16_f32 v84, v86, v87
v_cvt_pk_bf16_f32 v85, v88, v89
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[66:73], v[122:129] /*v[378:385]*/, v[18:25] /*v[274:281]*/, v[66:73]
s_wait_alu depctr_va_vdst(14)
buffer_store_b128 v[106:109], v132 /*v388*/, s[24:27], null offen
s_set_vgpr_msb 0x500
v_cvt_pk_bf16_f32 v74, v74, v75
v_cvt_pk_bf16_f32 v75, v76, v77
v_cvt_pk_bf16_f32 v76, v78, v79
v_cvt_pk_bf16_f32 v77, v80, v81
s_set_vgpr_msb 4
v_wmma_f32_16x16x32_bf16 v[58:65], v[178:185], v[26:33] /*v[282:289]*/, v[58:65]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x401
buffer_store_b128 v[98:101], v133 /*v389*/, s[24:27], null offen
s_set_vgpr_msb 0x100
v_cvt_pk_bf16_f32 v66, v66, v67
v_cvt_pk_bf16_f32 v67, v68, v69
v_cvt_pk_bf16_f32 v68, v70, v71
v_cvt_pk_bf16_f32 v69, v72, v73
s_set_vgpr_msb 4
v_wmma_f32_16x16x32_bf16 v[50:57], v[226:233], v[26:33] /*v[282:289]*/, v[50:57]
s_wait_alu depctr_va_vdst(14)
buffer_store_b128 v[90:93], v0, s[24:27], null offen
s_set_vgpr_msb 0x400
v_cvt_pk_bf16_f32 v58, v58, v59
v_cvt_pk_bf16_f32 v59, v60, v61
v_cvt_pk_bf16_f32 v60, v62, v63
v_cvt_pk_bf16_f32 v61, v64, v65
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[42:49], v[50:57] /*v[306:313]*/, v[26:33] /*v[282:289]*/, v[42:49]
s_wait_alu depctr_va_vdst(14)
buffer_store_b128 v[82:85], v134 /*v390*/, s[24:27], null offen
s_set_vgpr_msb 0x500
v_cvt_pk_bf16_f32 v50, v50, v51
v_cvt_pk_bf16_f32 v51, v52, v53
v_cvt_pk_bf16_f32 v52, v54, v55
v_cvt_pk_bf16_f32 v53, v56, v57
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[34:41], v[122:129] /*v[378:385]*/, v[26:33] /*v[282:289]*/, v[34:41]
s_wait_alu depctr_va_vdst(14)
buffer_store_b128 v[74:77], v135 /*v391*/, s[24:27], null offen
s_set_vgpr_msb 0x500
v_cvt_pk_bf16_f32 v42, v42, v43
v_cvt_pk_bf16_f32 v43, v44, v45
v_cvt_pk_bf16_f32 v44, v46, v47
v_cvt_pk_bf16_f32 v45, v48, v49
s_set_vgpr_msb 4
v_wmma_f32_16x16x32_bf16 v[26:33], v[178:185], v[34:41] /*v[290:297]*/, v[26:33]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x401
buffer_store_b128 v[66:69], v136 /*v392*/, s[24:27], null offen
s_set_vgpr_msb 0x100
v_cvt_pk_bf16_f32 v34, v34, v35
v_cvt_pk_bf16_f32 v35, v36, v37
v_cvt_pk_bf16_f32 v36, v38, v39
v_cvt_pk_bf16_f32 v37, v40, v41
s_set_vgpr_msb 4
v_wmma_f32_16x16x32_bf16 v[18:25], v[226:233], v[34:41] /*v[290:297]*/, v[18:25]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x401
buffer_store_b128 v[58:61], v137 /*v393*/, s[24:27], null offen
s_set_vgpr_msb 0x100
v_cvt_pk_bf16_f32 v26, v26, v27
v_cvt_pk_bf16_f32 v27, v28, v29
v_cvt_pk_bf16_f32 v28, v30, v31
v_cvt_pk_bf16_f32 v29, v32, v33
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[10:17], v[50:57] /*v[306:313]*/, v[34:41] /*v[290:297]*/, v[10:17]
s_wait_alu depctr_va_vdst(14)
buffer_store_b128 v[50:53], v138 /*v394*/, s[24:27], null offen
s_set_vgpr_msb 0x500
v_cvt_pk_bf16_f32 v18, v18, v19
v_cvt_pk_bf16_f32 v19, v20, v21
v_cvt_pk_bf16_f32 v20, v22, v23
v_cvt_pk_bf16_f32 v21, v24, v25
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[2:9], v[122:129] /*v[378:385]*/, v[34:41] /*v[290:297]*/, v[2:9]
s_wait_alu depctr_va_vdst(14)
buffer_store_b128 v[42:45], v139 /*v395*/, s[24:27], null offen
s_set_vgpr_msb 0x500
v_cvt_pk_bf16_f32 v10, v10, v11
v_cvt_pk_bf16_f32 v11, v12, v13
v_cvt_pk_bf16_f32 v12, v14, v15
v_cvt_pk_bf16_f32 v13, v16, v17
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 1
buffer_store_b128 v[34:37], v140 /*v396*/, s[24:27], null offen
s_wait_xcnt 0x7
s_wait_alu depctr_vm_vsrc(0)
s_set_vgpr_msb 0x100
v_cvt_pk_bf16_f32 v0, v2, v3
v_cvt_pk_bf16_f32 v1, v4, v5
v_cvt_pk_bf16_f32 v2, v6, v7
v_cvt_pk_bf16_f32 v3, v8, v9
s_wait_alu depctr_va_vdst(13)
s_set_vgpr_msb 1
buffer_store_b128 v[26:29], v141 /*v397*/, s[24:27], null offen
s_wait_alu depctr_va_vdst(8)
buffer_store_b128 v[18:21], v142 /*v398*/, s[24:27], null offen
s_wait_alu depctr_va_vdst(4)
buffer_store_b128 v[10:13], v143 /*v399*/, s[24:27], null offen
s_wait_alu depctr_va_vdst(0)
buffer_store_b128 v[0:3], v144 /*v400*/, s[24:27], null offen
s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
s_endpgm
"""
