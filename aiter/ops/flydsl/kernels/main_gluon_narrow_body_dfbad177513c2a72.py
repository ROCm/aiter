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
v_and_b32_e32 v186, 16, v0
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
s_lshl_b32 s33, s22, 5
s_sub_co_i32 s1, ttmp9, s1
s_mul_i32 s55, s22, 0x900
s_lshl_b32 s52, s1, 7
s_lshl1_add_u32 s1, s55, 0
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
s_and_b32 s53, s57, 0x7fff0000
s_lshl_b32 s22, s22, 6
s_or_b32 s2, s2, s53
s_mul_u64 s[58:59], s[14:15], s[22:23]
s_sub_co_i32 s13, s2, s33
s_add_nc_u64 s[2:3], s[38:39], s[58:59]
s_max_i32 s14, s13, 0
s_lshl_b32 s13, s56, 16
s_lshl_b32 s15, s14, 16
s_lshr_b32 s26, s14, 16
s_or_b32 s14, s15, s21
s_or_b32 s15, s26, 0x400000
s_ashr_i32 s21, s25, 31
tensor_load_to_lds s[0:3], s[12:19]
s_lshl_b32 s54, s11, 7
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
s_add_co_i32 s29, s1, 0x11ff0
s_or_b32 s0, s4, s0
s_mul_u64 s[4:5], s[30:31], s[22:23]
s_sub_co_i32 s0, s0, s33
s_add_nc_u64 s[30:31], s[2:3], s[4:5]
s_max_i32 s0, s0, 0
s_mov_b32 s21, s13
s_lshl_b32 s22, s0, 16
s_lshr_b32 s0, s0, 16
s_or_b32 s22, s22, s37
s_or_b32 s23, s0, 0x400000
s_add_co_i32 s56, s10, 63
s_wait_tensorcnt 0xa
tensor_load_to_lds s[28:31], s[20:27]
s_add_nc_u64 s[30:31], s[38:39], 0x80
s_add_co_i32 s49, s1, 0x4800
s_add_nc_u64 s[50:51], s[30:31], s[58:59]
s_ashr_i32 s0, s56, 31
s_wait_tensorcnt 0xa
tensor_load_to_lds s[48:51], s[12:19]
s_add_nc_u64 s[2:3], s[2:3], 0x80
s_add_co_i32 s45, s1, 0x167f0
s_add_nc_u64 s[46:47], s[2:3], s[4:5]
s_lshr_b32 s0, s0, 26
s_wait_tensorcnt 0xa
tensor_load_to_lds s[44:47], s[20:27]
s_add_co_i32 s41, s1, 0x9000
s_add_nc_u64 s[30:31], s[30:31], 0x80
s_add_co_i32 s37, s1, 0x1aff0
s_add_nc_u64 s[42:43], s[30:31], s[58:59]
s_add_co_i32 s0, s56, s0
s_wait_tensorcnt 0xa
tensor_load_to_lds s[40:43], s[12:19]
s_add_nc_u64 s[2:3], s[2:3], 0x80
s_add_nc_u64 s[40:41], s[30:31], 0x80
s_add_nc_u64 s[38:39], s[2:3], s[4:5]
s_add_nc_u64 s[30:31], s[2:3], 0x80
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[20:27]
s_cmp_gt_i32 s56, 0x13f
s_cbranch_scc1 .Lp0103_gluon_band_bb0_2
v_and_b32_e32 v130, 16, v0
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
v_lshl_or_b32 v130, s35, 10, v0
v_mov_b32_e32 v106, 0
s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_2)
v_and_b32_e32 v131, 0x780, v1
v_dual_mov_b32 v107, v106 :: v_dual_mov_b32 v108, v106
v_mov_b32_e32 v109, v106
s_lshl_b32 s37, s35, 11
s_lshr_b64 s[22:23], s[10:11], 16
s_mov_b32 s27, 0
s_lshl_b32 s21, s10, 16
s_mov_b32 s24, 32
s_mov_b32 s20, 0x7110000
s_max_i32 s28, s0, 5
s_movk_i32 s2, 0x6000
s_mov_b32 s36, 1
s_lshr_b32 s23, s22, 16
s_lshl_b32 s22, s22, 16
s_add_co_i32 s28, s28, -4
s_mov_b32 s42, s27
s_or_b32 s23, s23, s3
v_bitop3_b32 v1, v0, 0x810, s37 bitop3:0xc8
v_dual_mov_b32 v110, v106 :: v_dual_mov_b32 v111, v106
v_dual_mov_b32 v112, v106 :: v_dual_mov_b32 v113, v106
v_dual_mov_b32 v122, v106 :: v_dual_mov_b32 v123, v106
v_dual_mov_b32 v124, v106 :: v_dual_mov_b32 v125, v106
s_max_i32 s23, s23, 0
v_mov_b32_e32 v126, v106
s_lshr_b64 s[38:39], s[22:23], 16
s_and_b32 s22, s23, 0x7fff0000
s_and_b32 s23, s38, 0x7fff
s_lshr_b32 s37, s38, 16
v_dual_mov_b32 v127, v106 :: v_dual_mov_b32 v128, v106
v_dual_mov_b32 v129, v106 :: v_dual_mov_b32 v114, v106
v_dual_mov_b32 v115, v106 :: v_dual_mov_b32 v116, v106
v_dual_mov_b32 v117, v106 :: v_dual_mov_b32 v118, v106
v_dual_mov_b32 v119, v106 :: v_dual_mov_b32 v120, v106
v_dual_mov_b32 v121, v106 :: v_dual_mov_b32 v98, v106
v_dual_mov_b32 v99, v106 :: v_dual_mov_b32 v100, v106
v_dual_mov_b32 v101, v106 :: v_dual_mov_b32 v102, v106
v_dual_mov_b32 v103, v106 :: v_dual_mov_b32 v104, v106
v_dual_mov_b32 v105, v106 :: v_dual_mov_b32 v90, v106
v_dual_mov_b32 v91, v106 :: v_dual_mov_b32 v92, v106
v_dual_mov_b32 v93, v106 :: v_dual_mov_b32 v94, v106
v_dual_mov_b32 v95, v106 :: v_dual_mov_b32 v96, v106
v_dual_mov_b32 v97, v106 :: v_dual_mov_b32 v82, v106
v_dual_mov_b32 v83, v106 :: v_dual_mov_b32 v84, v106
v_dual_mov_b32 v85, v106 :: v_dual_mov_b32 v86, v106
v_dual_mov_b32 v87, v106 :: v_dual_mov_b32 v88, v106
v_dual_mov_b32 v89, v106 :: v_dual_mov_b32 v74, v106
v_dual_mov_b32 v75, v106 :: v_dual_mov_b32 v76, v106
v_dual_mov_b32 v77, v106 :: v_dual_mov_b32 v78, v106
v_dual_mov_b32 v79, v106 :: v_dual_mov_b32 v80, v106
v_dual_mov_b32 v81, v106 :: v_dual_mov_b32 v66, v106
v_dual_mov_b32 v67, v106 :: v_dual_mov_b32 v68, v106
v_dual_mov_b32 v69, v106 :: v_dual_mov_b32 v70, v106
v_dual_mov_b32 v71, v106 :: v_dual_mov_b32 v72, v106
v_dual_mov_b32 v73, v106 :: v_dual_mov_b32 v58, v106
v_dual_mov_b32 v59, v106 :: v_dual_mov_b32 v60, v106
v_dual_mov_b32 v61, v106 :: v_dual_mov_b32 v62, v106
v_dual_mov_b32 v63, v106 :: v_dual_mov_b32 v64, v106
v_dual_mov_b32 v65, v106 :: v_dual_mov_b32 v50, v106
v_dual_mov_b32 v51, v106 :: v_dual_mov_b32 v52, v106
v_dual_mov_b32 v53, v106 :: v_dual_mov_b32 v54, v106
v_dual_mov_b32 v55, v106 :: v_dual_mov_b32 v56, v106
v_dual_mov_b32 v57, v106 :: v_dual_mov_b32 v42, v106
v_dual_mov_b32 v43, v106 :: v_dual_mov_b32 v44, v106
v_dual_mov_b32 v45, v106 :: v_dual_mov_b32 v46, v106
v_dual_mov_b32 v47, v106 :: v_dual_mov_b32 v48, v106
v_dual_mov_b32 v49, v106 :: v_dual_mov_b32 v34, v106
v_dual_mov_b32 v35, v106 :: v_dual_mov_b32 v36, v106
v_dual_mov_b32 v37, v106 :: v_dual_mov_b32 v38, v106
v_dual_mov_b32 v39, v106 :: v_dual_mov_b32 v40, v106
v_dual_mov_b32 v41, v106 :: v_dual_mov_b32 v26, v106
v_dual_mov_b32 v27, v106 :: v_dual_mov_b32 v28, v106
v_dual_mov_b32 v29, v106 :: v_dual_mov_b32 v30, v106
v_dual_mov_b32 v31, v106 :: v_dual_mov_b32 v32, v106
v_dual_mov_b32 v33, v106 :: v_dual_mov_b32 v18, v106
v_dual_mov_b32 v19, v106 :: v_dual_mov_b32 v20, v106
v_dual_mov_b32 v21, v106 :: v_dual_mov_b32 v22, v106
v_dual_mov_b32 v23, v106 :: v_dual_mov_b32 v24, v106
v_dual_mov_b32 v25, v106 :: v_dual_mov_b32 v10, v106
v_dual_mov_b32 v11, v106 :: v_dual_mov_b32 v12, v106
v_dual_mov_b32 v13, v106 :: v_dual_mov_b32 v14, v106
v_dual_mov_b32 v15, v106 :: v_dual_mov_b32 v16, v106
v_dual_mov_b32 v17, v106 :: v_dual_mov_b32 v2, v106
v_dual_mov_b32 v3, v106 :: v_dual_mov_b32 v4, v106
v_dual_mov_b32 v5, v106 :: v_dual_mov_b32 v6, v106
v_dual_mov_b32 v7, v106 :: v_dual_mov_b32 v8, v106
v_mov_b32_e32 v9, v106
v_and_or_b32 v130, 0x810, v130, v131
s_or_b32 s37, s37, s22
v_or_b32_e32 v131, v1, v131
s_sub_co_i32 s22, s37, s33
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_2)
v_lshrrev_b32_e32 v132, 3, v130
s_max_i32 s22, s22, 0
v_lshrrev_b32_e32 v133, 3, v131
s_lshl_b32 s37, s22, 16
s_lshr_b32 s38, s22, 16
v_and_b32_e32 v132, 0x1f0, v132
s_or_b32 s22, s37, s23
v_and_b32_e32 v133, 0x1f0, v133
s_or_b32 s23, s38, 0x400000
s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)
v_add3_u32 v187, 0, v130, v132
v_add3_u32 v188, 0x11ff0, v131, v133
.Lp0103_gluon_band_bb0_5:
s_barrier_signal -1
s_add_nc_u64 s[38:39], s[40:41], s[58:59]
s_and_b32 s37, s2, 0x6000
s_and_b32 s43, s42, 3
s_lshr_b32 s44, s37, 3
s_mulk_i32 s43, 0x4800
s_or_b32 s44, s44, s37
s_add_nc_u64 s[40:41], s[40:41], 0x80
s_lshl_b32 s44, s44, 1
s_add_co_i32 s42, s42, 1
s_add_co_i32 s37, s1, s44
s_wait_alu depctr_vm_vsrc(0)
v_nop
v_nop
v_nop
v_nop
v_dual_add_nc_u32 v142, s43, v187 :: v_dual_add_nc_u32 v138, s43, v188
s_addk_co_i32 s2, 0x2000
s_barrier_wait -1
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[12:19]
s_add_nc_u64 s[38:39], s[30:31], s[4:5]
s_add_co_i32 s37, s29, s44
s_add_nc_u64 s[30:31], s[30:31], 0x80
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[20:27]
s_wait_tensorcnt 0x6
s_barrier_signal -1
s_cmp_lg_u32 s28, s42
s_barrier_wait -1
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[130:133], v142
ds_load_b128 v[134:137], v142 offset:32
ds_load_b128 v[190:193], v138
ds_load_b128 v[194:197], v138 offset:32
ds_load_b128 v[198:201], v138 offset:4608
ds_load_b128 v[202:205], v138 offset:4640
ds_load_b128 v[206:209], v138 offset:9216
ds_load_b128 v[210:213], v138 offset:9248
ds_load_b128 v[214:217], v138 offset:13824
ds_load_b128 v[218:221], v138 offset:13856
ds_load_b128 v[222:225], v142 offset:4608
ds_load_b128 v[226:229], v142 offset:4640
ds_load_b128 v[230:233], v142 offset:9216
ds_load_b128 v[234:237], v142 offset:9248
ds_load_b128 v[238:241], v142 offset:13824
ds_load_b128 v[242:245], v142 offset:13856
ds_load_b128 v[246:249], v142 offset:64
ds_load_b128 v[250:253], v142 offset:96
ds_load_b128 v[162:165], v138 offset:64
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[106:113], v[190:197], v[130:137], v[106:113]
s_wait_dscnt 0xd
v_wmma_f32_16x16x32_bf16 v[122:129], v[198:205], v[130:137], v[122:129]
s_wait_dscnt 0xb
v_wmma_f32_16x16x32_bf16 v[114:121], v[206:213], v[130:137], v[114:121]
s_wait_dscnt 0x9
v_wmma_f32_16x16x32_bf16 v[98:105], v[214:221], v[130:137], v[98:105]
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[166:169], v138 offset:96
ds_load_b128 v[154:157], v138 offset:4672
ds_load_b128 v[158:161], v138 offset:4704
ds_load_b128 v[146:149], v138 offset:9280
ds_load_b128 v[150:153], v138 offset:9312
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[130:133], v138 offset:13888
ds_load_b128 v[134:137], v138 offset:13920
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[90:97], v[190:197], v[222:229], v[90:97]
ds_load_b128 v[178:181], v142 offset:4672
ds_load_b128 v[182:185], v142 offset:4704
ds_load_b128 v[170:173], v142 offset:9280
ds_load_b128 v[174:177], v142 offset:9312
s_wait_alu depctr_vm_vsrc(4)
ds_load_b128 v[138:141], v142 offset:13888
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[142:145], v142 offset:13920
v_wmma_f32_16x16x32_bf16 v[82:89], v[198:205], v[222:229], v[82:89]
v_wmma_f32_16x16x32_bf16 v[74:81], v[206:213], v[222:229], v[74:81]
v_wmma_f32_16x16x32_bf16 v[66:73], v[214:221], v[222:229], v[66:73]
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[58:65], v[190:197], v[230:237], v[58:65]
v_wmma_f32_16x16x32_bf16 v[50:57], v[198:205], v[230:237], v[50:57]
v_wmma_f32_16x16x32_bf16 v[42:49], v[206:213], v[230:237], v[42:49]
v_wmma_f32_16x16x32_bf16 v[34:41], v[214:221], v[230:237], v[34:41]
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[26:33], v[190:197], v[238:245], v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[198:205], v[238:245], v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[206:213], v[238:245], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[214:221], v[238:245], v[2:9]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[106:113], v[162:169], v[246:253], v[106:113]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[122:129], v[154:161], v[246:253], v[122:129]
s_wait_dscnt 0x8
v_wmma_f32_16x16x32_bf16 v[114:121], v[146:153], v[246:253], v[114:121]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[98:105], v[130:137], v[246:253], v[98:105]
s_wait_dscnt 0x4
v_wmma_f32_16x16x32_bf16 v[90:97], v[162:169], v[178:185], v[90:97]
v_wmma_f32_16x16x32_bf16 v[82:89], v[154:161], v[178:185], v[82:89]
v_wmma_f32_16x16x32_bf16 v[74:81], v[146:153], v[178:185], v[74:81]
v_wmma_f32_16x16x32_bf16 v[66:73], v[130:137], v[178:185], v[66:73]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[58:65], v[162:169], v[170:177], v[58:65]
v_wmma_f32_16x16x32_bf16 v[50:57], v[154:161], v[170:177], v[50:57]
v_wmma_f32_16x16x32_bf16 v[42:49], v[146:153], v[170:177], v[42:49]
v_wmma_f32_16x16x32_bf16 v[34:41], v[130:137], v[170:177], v[34:41]
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[26:33], v[162:169], v[138:145], v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[154:161], v[138:145], v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[146:153], v[138:145], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[138:145], v[2:9]
s_cbranch_scc1 .Lp0103_gluon_band_bb0_5
s_lshl_b32 s1, s42, 13
s_mov_b32 s19, s28
s_addk_co_i32 s1, 0xe000
v_nop
v_nop
v_nop
v_nop
v_mov_b32_e32 v130, v186
s_and_b32 s13, s1, 0x6000
s_branch .Lp0103_gluon_band_bb0_8
.Lp0103_gluon_band_bb0_7:
v_mov_b32_e32 v9, 0
s_movk_i32 s13, 0x6000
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
v_dual_mov_b32 v98, v9 :: v_dual_mov_b32 v121, v9
v_dual_mov_b32 v120, v9 :: v_dual_mov_b32 v119, v9
v_dual_mov_b32 v118, v9 :: v_dual_mov_b32 v117, v9
v_dual_mov_b32 v116, v9 :: v_dual_mov_b32 v115, v9
v_dual_mov_b32 v114, v9 :: v_dual_mov_b32 v129, v9
v_dual_mov_b32 v128, v9 :: v_dual_mov_b32 v127, v9
v_dual_mov_b32 v126, v9 :: v_dual_mov_b32 v125, v9
v_dual_mov_b32 v124, v9 :: v_dual_mov_b32 v123, v9
v_dual_mov_b32 v122, v9 :: v_dual_mov_b32 v113, v9
v_dual_mov_b32 v112, v9 :: v_dual_mov_b32 v111, v9
v_dual_mov_b32 v110, v9 :: v_dual_mov_b32 v109, v9
v_dual_mov_b32 v108, v9 :: v_dual_mov_b32 v107, v9
v_mov_b32_e32 v106, v9
.Lp0103_gluon_band_bb0_8:
s_barrier_signal -1
v_and_b32_e32 v0, 15, v0
s_lshl_b32 s1, s35, 5
s_lshl_b32 s16, s0, 6
v_and_or_b32 v131, s1, 32, v130
s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
v_dual_lshlrev_b32 v132, 7, v0 :: v_dual_lshrrev_b32 v131, 1, v131
v_or_b32_e32 v1, v1, v132
s_and_b32 s20, s1, 64
s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)
v_or_b32_e32 v133, s54, v131
v_dual_lshrrev_b32 v135, 3, v1 :: v_dual_bitop2_b32 v134, 32, v131 bitop3:0x54
v_or_b32_e32 v136, 64, v131
v_or_b32_e32 v137, 0x60, v131
s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)
v_cmp_gt_i32_e64 s0, s9, v133
v_or_b32_e32 v133, s54, v134
v_and_b32_e32 v135, 0x1f0, v135
v_or_b32_e32 v138, s54, v136
v_or_b32_e32 v139, s54, v137
s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)
v_cmp_gt_i32_e64 s2, s9, v133
v_add_nc_u32_e32 v135, v135, v1
s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)
v_cmp_gt_i32_e64 s1, s9, v138
v_cmp_gt_i32_e32 vcc_lo, s9, v139
s_barrier_wait -1
s_lshr_b32 s9, s13, 3
s_mov_b32 s43, 0
s_add_nc_u64 s[14:15], s[40:41], s[58:59]
s_mov_b32 s12, 1
s_mov_b32 s40, 32
s_mov_b32 s36, 0x7110000
s_mov_b32 s41, s17
s_mov_b32 s42, s18
s_sub_co_i32 s10, s10, s16
s_or_b32 s9, s9, s13
s_add_co_i32 s10, s10, 64
s_lshl1_add_u32 s9, s9, 0
s_max_i32 s56, s10, 0
s_lshl1_add_u32 s13, s55, s9
s_lshr_b64 s[16:17], s[56:57], 16
s_lshl_b32 s37, s56, 16
s_and_b32 s9, s16, 0x7fff
s_lshr_b32 s18, s16, 16
s_lshr_b64 s[16:17], s[10:11], 16
s_or_b32 s18, s18, s53
s_lshr_b32 s11, s16, 16
s_sub_co_i32 s17, s18, s33
s_or_b32 s11, s11, s3
s_max_i32 s3, s17, 0
s_max_i32 s11, s11, 0
s_lshl_b32 s17, s3, 16
s_lshr_b32 s3, s3, 16
s_or_b32 s38, s17, s9
s_or_b32 s39, s3, 0x400000
s_and_b32 s3, s10, 0xffff
s_wait_tensorcnt 0xa
tensor_load_to_lds s[12:15], s[36:43]
s_lshl_b32 s9, s16, 16
s_and_b32 s16, s11, 0x7fff0000
s_or_b32 s9, s9, s3
s_add_co_i32 s13, s13, 0x11ff0
s_max_i32 s10, s9, 0
s_add_nc_u64 s[14:15], s[30:31], s[4:5]
s_lshr_b64 s[4:5], s[10:11], 16
s_lshl_b32 s37, s10, 16
s_and_b32 s3, s4, 0x7fff
s_lshr_b32 s4, s4, 16
s_mov_b32 s41, s25
s_or_b32 s4, s4, s16
s_mov_b32 s42, s26
s_sub_co_i32 s4, s4, s33
s_and_b32 s5, s19, 3
s_max_i32 s4, s4, 0
s_mulk_i32 s5, 0x4800
s_lshl_b32 s9, s4, 16
v_add3_u32 v139, s5, v135, 0x11ff0
s_or_b32 s38, s9, s3
s_lshr_b32 s3, s4, 16
s_lshl_b32 s4, s20, 5
s_or_b32 s39, s3, 0x400000
v_or3_b32 v1, s4, v130, v132
s_wait_tensorcnt 0xa
tensor_load_to_lds s[12:15], s[36:43]
s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
v_lshrrev_b32_e32 v130, 3, v1
v_and_b32_e32 v130, 0x1f0, v130
s_wait_tensorcnt 0x6
s_barrier_signal -1
s_lshr_b32 s3, s20, 2
s_delay_alu instid0(VALU_DEP_1) | instid1(SALU_CYCLE_1)
v_dual_add_nc_u32 v140, v130, v1 :: v_dual_bitop2_b32 v0, s3, v0 bitop3:0x54
s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_2)
v_add_nc_u32_e32 v141, s5, v140
v_mul_lo_u32 v1, s34, v0
v_or_b32_e32 v130, 32, v0
v_or_b32_e32 v132, 64, v0
v_or_b32_e32 v133, 0x60, v0
v_or_b32_e32 v0, s52, v0
v_add_lshl_u32 v138, v1, v131, 1
s_wait_alu depctr_vm_vsrc(0)
v_mul_lo_u32 v142, s34, v130
v_mul_lo_u32 v143, s34, v132
v_mul_lo_u32 v144, s34, v133
v_cmp_gt_i32_e64 s3, s8, v0
v_or_b32_e32 v0, s52, v130
v_or_b32_e32 v130, s52, v132
v_or_b32_e32 v132, s52, v133
v_add_lshl_u32 v133, v1, v134, 1
v_add_lshl_u32 v145, v1, v136, 1
v_add_lshl_u32 v1, v1, v137, 1
v_cmp_gt_i32_e64 s4, s8, v0
v_cmp_gt_i32_e64 s5, s8, v130
v_cmp_gt_i32_e64 s8, s8, v132
v_add_lshl_u32 v0, v142, v131, 1
v_add_lshl_u32 v130, v142, v134, 1
v_add_lshl_u32 v132, v142, v136, 1
v_add_lshl_u32 v142, v142, v137, 1
v_add_lshl_u32 v147, v143, v131, 1
v_add_lshl_u32 v148, v143, v134, 1
v_add_lshl_u32 v149, v143, v136, 1
v_add_lshl_u32 v143, v143, v137, 1
v_add_lshl_u32 v131, v144, v131, 1
v_add_lshl_u32 v134, v144, v134, 1
v_add_lshl_u32 v136, v144, v136, 1
v_add_lshl_u32 v137, v144, v137, 1
s_barrier_wait -1
s_and_b32 s9, s3, s0
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[174:177], v141
ds_load_b128 v[178:181], v141 offset:32
ds_load_b128 v[182:185], v139
ds_load_b128 v[186:189], v139 offset:32
ds_load_b128 v[190:193], v139 offset:4608
ds_load_b128 v[194:197], v139 offset:4640
ds_load_b128 v[198:201], v139 offset:9216
v_cndmask_b32_e64 v138, 0x80000000, v138, s9
s_and_b32 s9, s3, s2
s_lshl_b32 s10, s19, 13
v_cndmask_b32_e64 v146, 0x80000000, v133, s9
s_and_b32 s9, s3, s1
s_ashr_i32 s53, s52, 31
v_cndmask_b32_e64 v154, 0x80000000, v145, s9
s_and_b32 s3, s3, vcc_lo
s_ashr_i32 s35, s34, 31
v_cndmask_b32_e64 v173, 0x80000000, v1, s3
s_and_b32 s3, s4, s0
s_ashr_i32 s55, s54, 31
v_cndmask_b32_e64 v170, 0x80000000, v0, s3
s_and_b32 s3, s4, s2
s_add_co_i32 s9, s10, 0x2000
v_cndmask_b32_e64 v171, 0x80000000, v130, s3
s_wait_dscnt 0x3
v_wmma_f32_16x16x32_bf16 v[106:113], v[182:189], v[174:181], v[106:113]
s_wait_dscnt 0x1
v_wmma_f32_16x16x32_bf16 v[122:129], v[190:197], v[174:181], v[122:129]
s_and_b32 s3, s4, s1
s_and_b32 s14, s10, 0x6000
v_cndmask_b32_e64 v168, 0x80000000, v132, s3
s_and_b32 s3, s4, vcc_lo
s_add_co_i32 s4, s10, 0x6000
v_cndmask_b32_e64 v169, 0x80000000, v142, s3
s_and_b32 s3, s5, s0
s_mul_u64 s[10:11], s[52:53], s[34:35]
v_cndmask_b32_e64 v167, 0x80000000, v147, s3
s_and_b32 s3, s5, s2
s_lshl_b64 s[12:13], s[54:55], 1
v_cndmask_b32_e64 v166, 0x80000000, v148, s3
s_and_b32 s3, s5, s1
s_and_b32 s9, s9, 0x6000
v_cndmask_b32_e64 v165, 0x80000000, v149, s3
s_and_b32 s3, s5, vcc_lo
s_xor_b32 s5, s14, 0x4000
v_cndmask_b32_e64 v164, 0x80000000, v143, s3
s_and_b32 s0, s8, s0
s_and_b32 s3, s4, 0x6000
v_cndmask_b32_e64 v163, 0x80000000, v131, s0
s_and_b32 s0, s8, s2
s_lshr_b32 s2, s9, 3
v_cndmask_b32_e64 v162, 0x80000000, v134, s0
s_and_b32 s0, s8, s1
s_lshr_b32 s1, s5, 3
v_cndmask_b32_e64 v1, 0x80000000, v136, s0
s_and_b32 vcc_lo, s8, vcc_lo
s_lshr_b32 s0, s3, 3
v_cndmask_b32_e32 v0, 0x80000000, v137, vcc_lo
s_or_b32 s2, s2, s9
s_or_b32 s1, s1, s5
s_lshl1_add_u32 s2, s2, 0
s_lshl1_add_u32 s4, s1, 0
v_add_nc_u32_e32 v132, s2, v140
v_add3_u32 v133, s2, v135, 0x11ff0
v_add_nc_u32_e32 v130, s4, v140
s_or_b32 s2, s0, s3
s_lshl_b64 s[0:1], s[10:11], 1
s_lshl1_add_u32 s2, s2, 0
s_add_nc_u64 s[0:1], s[6:7], s[0:1]
v_add_nc_u32_e32 v172, s2, v140
s_add_nc_u64 s[0:1], s[0:1], s[12:13]
s_mov_b32 s42, 0xffffff
s_or_b64 s[40:41], s[0:1], 0xfc00000000000000
v_add3_u32 v131, s4, v135, 0x11ff0
v_add3_u32 v158, s2, v135, 0x11ff0
s_wait_alu depctr_va_vdst(14)
ds_load_b128 v[202:205], v139 offset:9248
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[114:121], v[198:205], v[174:181], v[114:121]
ds_load_b128 v[206:209], v139 offset:13824
ds_load_b128 v[210:213], v139 offset:13856
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[98:105], v[206:213], v[174:181], v[98:105]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[174:177], v141 offset:4608
ds_load_b128 v[178:181], v141 offset:4640
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[90:97], v[182:189], v[174:181], v[90:97]
v_wmma_f32_16x16x32_bf16 v[82:89], v[190:197], v[174:181], v[82:89]
v_wmma_f32_16x16x32_bf16 v[74:81], v[198:205], v[174:181], v[74:81]
v_wmma_f32_16x16x32_bf16 v[66:73], v[206:213], v[174:181], v[66:73]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[174:177], v141 offset:9216
ds_load_b128 v[178:181], v141 offset:9248
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[58:65], v[182:189], v[174:181], v[58:65]
v_wmma_f32_16x16x32_bf16 v[50:57], v[190:197], v[174:181], v[50:57]
v_wmma_f32_16x16x32_bf16 v[42:49], v[198:205], v[174:181], v[42:49]
v_wmma_f32_16x16x32_bf16 v[34:41], v[206:213], v[174:181], v[34:41]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[174:177], v141 offset:13824
ds_load_b128 v[178:181], v141 offset:13856
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[26:33], v[182:189], v[174:181], v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[190:197], v[174:181], v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[198:205], v[174:181], v[10:17]
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[182:185], v141 offset:64
ds_load_b128 v[186:189], v141 offset:96
v_wmma_f32_16x16x32_bf16 v[2:9], v[206:213], v[174:181], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[174:177], v139 offset:64
ds_load_b128 v[178:181], v139 offset:96
ds_load_b128 v[190:193], v139 offset:4672
ds_load_b128 v[194:197], v139 offset:4704
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[106:113], v[174:181], v[182:189], v[106:113]
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[122:129], v[190:197], v[182:189], v[122:129]
ds_load_b128 v[198:201], v139 offset:9280
ds_load_b128 v[202:205], v139 offset:9312
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[114:121], v[198:205], v[182:189], v[114:121]
ds_load_b128 v[206:209], v139 offset:13888
ds_load_b128 v[210:213], v139 offset:13920
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[98:105], v[206:213], v[182:189], v[98:105]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[182:185], v141 offset:4672
ds_load_b128 v[186:189], v141 offset:4704
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[90:97], v[174:181], v[182:189], v[90:97]
v_wmma_f32_16x16x32_bf16 v[82:89], v[190:197], v[182:189], v[82:89]
v_wmma_f32_16x16x32_bf16 v[74:81], v[198:205], v[182:189], v[74:81]
v_wmma_f32_16x16x32_bf16 v[66:73], v[206:213], v[182:189], v[66:73]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[182:185], v141 offset:9280
ds_load_b128 v[186:189], v141 offset:9312
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[58:65], v[174:181], v[182:189], v[58:65]
v_wmma_f32_16x16x32_bf16 v[50:57], v[190:197], v[182:189], v[50:57]
v_wmma_f32_16x16x32_bf16 v[42:49], v[198:205], v[182:189], v[42:49]
v_wmma_f32_16x16x32_bf16 v[34:41], v[206:213], v[182:189], v[34:41]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[182:185], v141 offset:13888
ds_load_b128 v[186:189], v141 offset:13920
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[26:33], v[174:181], v[182:189], v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[190:197], v[182:189], v[18:25]
s_wait_tensorcnt 0x4
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[10:17], v[198:205], v[182:189], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[206:213], v[182:189], v[2:9]
s_barrier_wait -1
s_wait_alu depctr_va_vdst(3)
ds_load_b128 v[174:177], v132
ds_load_b128 v[178:181], v132 offset:32
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[182:185], v133
ds_load_b128 v[186:189], v133 offset:32
ds_load_b128 v[190:193], v133 offset:4608
ds_load_b128 v[194:197], v133 offset:4640
ds_load_b128 v[198:201], v133 offset:9216
s_wait_dscnt 0x3
v_wmma_f32_16x16x32_bf16 v[106:113], v[182:189], v[174:181], v[106:113]
s_wait_dscnt 0x1
v_wmma_f32_16x16x32_bf16 v[122:129], v[190:197], v[174:181], v[122:129]
ds_load_b128 v[202:205], v133 offset:9248
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[114:121], v[198:205], v[174:181], v[114:121]
ds_load_b128 v[206:209], v133 offset:13824
ds_load_b128 v[210:213], v133 offset:13856
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[98:105], v[206:213], v[174:181], v[98:105]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[174:177], v132 offset:4608
ds_load_b128 v[178:181], v132 offset:4640
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[90:97], v[182:189], v[174:181], v[90:97]
v_wmma_f32_16x16x32_bf16 v[82:89], v[190:197], v[174:181], v[82:89]
v_wmma_f32_16x16x32_bf16 v[74:81], v[198:205], v[174:181], v[74:81]
v_wmma_f32_16x16x32_bf16 v[66:73], v[206:213], v[174:181], v[66:73]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[174:177], v132 offset:9216
ds_load_b128 v[178:181], v132 offset:9248
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[58:65], v[182:189], v[174:181], v[58:65]
v_wmma_f32_16x16x32_bf16 v[50:57], v[190:197], v[174:181], v[50:57]
v_wmma_f32_16x16x32_bf16 v[42:49], v[198:205], v[174:181], v[42:49]
v_wmma_f32_16x16x32_bf16 v[34:41], v[206:213], v[174:181], v[34:41]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[174:177], v132 offset:13824
ds_load_b128 v[178:181], v132 offset:13856
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[26:33], v[182:189], v[174:181], v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[190:197], v[174:181], v[18:25]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[182:185], v132 offset:64
v_wmma_f32_16x16x32_bf16 v[10:17], v[198:205], v[174:181], v[10:17]
ds_load_b128 v[186:189], v132 offset:96
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[190:193], v133 offset:64
v_wmma_f32_16x16x32_bf16 v[2:9], v[206:213], v[174:181], v[2:9]
ds_load_b128 v[194:197], v133 offset:96
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[174:177], v133 offset:4672
ds_load_b128 v[178:181], v133 offset:4704
ds_load_b128 v[198:201], v133 offset:9280
s_wait_dscnt 0x3
v_wmma_f32_16x16x32_bf16 v[106:113], v[190:197], v[182:189], v[106:113]
s_wait_dscnt 0x1
v_wmma_f32_16x16x32_bf16 v[122:129], v[174:181], v[182:189], v[122:129]
ds_load_b128 v[202:205], v133 offset:9312
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[114:121], v[198:205], v[182:189], v[114:121]
ds_load_b128 v[206:209], v133 offset:13888
ds_load_b128 v[210:213], v133 offset:13920
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[98:105], v[206:213], v[182:189], v[98:105]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[182:185], v132 offset:4672
ds_load_b128 v[186:189], v132 offset:4704
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[90:97], v[190:197], v[182:189], v[90:97]
v_wmma_f32_16x16x32_bf16 v[82:89], v[174:181], v[182:189], v[82:89]
v_wmma_f32_16x16x32_bf16 v[74:81], v[198:205], v[182:189], v[74:81]
v_wmma_f32_16x16x32_bf16 v[66:73], v[206:213], v[182:189], v[66:73]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[182:185], v132 offset:9280
ds_load_b128 v[186:189], v132 offset:9312
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[58:65], v[190:197], v[182:189], v[58:65]
v_wmma_f32_16x16x32_bf16 v[50:57], v[174:181], v[182:189], v[50:57]
v_wmma_f32_16x16x32_bf16 v[42:49], v[198:205], v[182:189], v[42:49]
v_wmma_f32_16x16x32_bf16 v[34:41], v[206:213], v[182:189], v[34:41]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[182:185], v132 offset:13888
ds_load_b128 v[186:189], v132 offset:13920
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[26:33], v[190:197], v[182:189], v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[174:181], v[182:189], v[18:25]
s_wait_tensorcnt 0x2
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[10:17], v[198:205], v[182:189], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[206:213], v[182:189], v[2:9]
s_barrier_wait -1
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[174:177], v130
ds_load_b128 v[178:181], v130 offset:32
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[182:185], v131
ds_load_b128 v[186:189], v131 offset:32
ds_load_b128 v[190:193], v131 offset:4608
ds_load_b128 v[194:197], v131 offset:4640
ds_load_b128 v[198:201], v131 offset:9216
s_wait_dscnt 0x3
v_wmma_f32_16x16x32_bf16 v[106:113], v[182:189], v[174:181], v[106:113]
s_wait_dscnt 0x1
v_wmma_f32_16x16x32_bf16 v[122:129], v[190:197], v[174:181], v[122:129]
ds_load_b128 v[202:205], v131 offset:9248
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[114:121], v[198:205], v[174:181], v[114:121]
ds_load_b128 v[206:209], v131 offset:13824
ds_load_b128 v[210:213], v131 offset:13856
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[98:105], v[206:213], v[174:181], v[98:105]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[174:177], v130 offset:4608
ds_load_b128 v[178:181], v130 offset:4640
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[90:97], v[182:189], v[174:181], v[90:97]
v_wmma_f32_16x16x32_bf16 v[82:89], v[190:197], v[174:181], v[82:89]
v_wmma_f32_16x16x32_bf16 v[74:81], v[198:205], v[174:181], v[74:81]
v_wmma_f32_16x16x32_bf16 v[66:73], v[206:213], v[174:181], v[66:73]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[174:177], v130 offset:9216
ds_load_b128 v[178:181], v130 offset:9248
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[58:65], v[182:189], v[174:181], v[58:65]
v_wmma_f32_16x16x32_bf16 v[50:57], v[190:197], v[174:181], v[50:57]
v_wmma_f32_16x16x32_bf16 v[42:49], v[198:205], v[174:181], v[42:49]
v_wmma_f32_16x16x32_bf16 v[34:41], v[206:213], v[174:181], v[34:41]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[174:177], v130 offset:13824
ds_load_b128 v[178:181], v130 offset:13856
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[26:33], v[182:189], v[174:181], v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[190:197], v[174:181], v[18:25]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[182:185], v130 offset:64
v_wmma_f32_16x16x32_bf16 v[10:17], v[198:205], v[174:181], v[10:17]
ds_load_b128 v[186:189], v130 offset:96
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[190:193], v131 offset:64
v_wmma_f32_16x16x32_bf16 v[2:9], v[206:213], v[174:181], v[2:9]
ds_load_b128 v[194:197], v131 offset:96
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[174:177], v131 offset:4672
ds_load_b128 v[178:181], v131 offset:4704
ds_load_b128 v[198:201], v131 offset:9280
s_wait_dscnt 0x3
v_wmma_f32_16x16x32_bf16 v[106:113], v[190:197], v[182:189], v[106:113]
s_wait_dscnt 0x1
v_wmma_f32_16x16x32_bf16 v[122:129], v[174:181], v[182:189], v[122:129]
ds_load_b128 v[202:205], v131 offset:9312
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[114:121], v[198:205], v[182:189], v[114:121]
ds_load_b128 v[206:209], v131 offset:13888
ds_load_b128 v[210:213], v131 offset:13920
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[98:105], v[206:213], v[182:189], v[98:105]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[182:185], v130 offset:4672
ds_load_b128 v[186:189], v130 offset:4704
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[90:97], v[190:197], v[182:189], v[90:97]
v_wmma_f32_16x16x32_bf16 v[82:89], v[174:181], v[182:189], v[82:89]
v_wmma_f32_16x16x32_bf16 v[74:81], v[198:205], v[182:189], v[74:81]
v_wmma_f32_16x16x32_bf16 v[66:73], v[206:213], v[182:189], v[66:73]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[182:185], v130 offset:9280
ds_load_b128 v[186:189], v130 offset:9312
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[58:65], v[190:197], v[182:189], v[58:65]
v_wmma_f32_16x16x32_bf16 v[50:57], v[174:181], v[182:189], v[50:57]
v_wmma_f32_16x16x32_bf16 v[42:49], v[198:205], v[182:189], v[42:49]
v_wmma_f32_16x16x32_bf16 v[34:41], v[206:213], v[182:189], v[34:41]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[182:185], v130 offset:13888
ds_load_b128 v[186:189], v130 offset:13920
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[26:33], v[190:197], v[182:189], v[26:33]
s_wait_tensorcnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[18:25], v[174:181], v[182:189], v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[198:205], v[182:189], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[206:213], v[182:189], v[2:9]
s_barrier_wait -1
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[174:177], v172
ds_load_b128 v[178:181], v172 offset:32
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[182:185], v172 offset:64
ds_load_b128 v[186:189], v172 offset:96
ds_load_b128 v[190:193], v158
ds_load_b128 v[194:197], v158 offset:32
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[130:133], v158 offset:64
ds_load_b128 v[134:137], v158 offset:96
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[106:113], v[190:197], v[174:181], v[106:113]
s_wait_dscnt 0x0
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_4) | instid1(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[106:113], v[130:137], v[182:189], v[106:113]
v_nop
v_nop
v_nop
v_nop
v_cvt_pk_bf16_f32 v106, v106, v107
s_delay_alu instid0(TRANS32_DEP_1) | instskip(NEXT) | instid1(TRANS32_DEP_1)
v_cvt_pk_bf16_f32 v107, v108, v109
v_cvt_pk_bf16_f32 v108, v110, v111
v_cvt_pk_bf16_f32 v109, v112, v113
ds_load_b128 v[198:201], v158 offset:4608
s_wait_alu depctr_va_vdst(0)
buffer_store_b128 v[106:109], v138, s[40:43], null offen
ds_load_b128 v[202:205], v158 offset:4640
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[122:129], v[198:205], v[174:181], v[122:129]
s_wait_xcnt 0x0
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[138:141], v158 offset:4672
ds_load_b128 v[142:145], v158 offset:4704
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[122:129], v[138:145], v[182:189], v[122:129]
v_nop
v_nop
v_nop
v_nop
s_delay_alu instid0(TRANS32_DEP_1) | instskip(NEXT) | instid1(TRANS32_DEP_1)
v_cvt_pk_bf16_f32 v106, v122, v123
v_cvt_pk_bf16_f32 v107, v124, v125
s_delay_alu instid0(TRANS32_DEP_1)
v_cvt_pk_bf16_f32 v108, v126, v127
v_cvt_pk_bf16_f32 v109, v128, v129
s_wait_alu depctr_va_vdst(0)
buffer_store_b128 v[106:109], v146, s[40:43], null offen
ds_load_b128 v[122:125], v158 offset:9216
ds_load_b128 v[126:129], v158 offset:9248
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[114:121], v[122:129], v[174:181], v[114:121]
s_wait_xcnt 0x0
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[146:149], v158 offset:9280
ds_load_b128 v[150:153], v158 offset:9312
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[114:121], v[146:153], v[182:189], v[114:121]
v_nop
v_nop
v_nop
v_nop
s_delay_alu instid0(TRANS32_DEP_1) | instskip(NEXT) | instid1(TRANS32_DEP_1)
v_cvt_pk_bf16_f32 v106, v114, v115
v_cvt_pk_bf16_f32 v107, v116, v117
s_delay_alu instid0(TRANS32_DEP_1)
v_cvt_pk_bf16_f32 v108, v118, v119
v_cvt_pk_bf16_f32 v109, v120, v121
s_wait_alu depctr_va_vdst(0)
buffer_store_b128 v[106:109], v154, s[40:43], null offen
ds_load_b128 v[114:117], v158 offset:13824
ds_load_b128 v[118:121], v158 offset:13856
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[98:105], v[114:121], v[174:181], v[98:105]
s_wait_xcnt 0x0
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[154:157], v158 offset:13888
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[158:161], v158 offset:13920
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[98:105], v[154:161], v[182:189], v[98:105]
v_nop
v_nop
v_nop
v_nop
s_delay_alu instid0(TRANS32_DEP_1) | instskip(NEXT) | instid1(TRANS32_DEP_1)
v_cvt_pk_bf16_f32 v98, v98, v99
v_cvt_pk_bf16_f32 v99, v100, v101
s_delay_alu instid0(TRANS32_DEP_1)
v_cvt_pk_bf16_f32 v100, v102, v103
v_cvt_pk_bf16_f32 v101, v104, v105
s_wait_alu depctr_va_vdst(0)
buffer_store_b128 v[98:101], v173, s[40:43], null offen
s_wait_xcnt 0x0
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[98:101], v172 offset:4608
ds_load_b128 v[102:105], v172 offset:4640
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[90:97], v[190:197], v[98:105], v[90:97]
v_wmma_f32_16x16x32_bf16 v[82:89], v[198:205], v[98:105], v[82:89]
v_wmma_f32_16x16x32_bf16 v[74:81], v[122:129], v[98:105], v[74:81]
v_wmma_f32_16x16x32_bf16 v[66:73], v[114:121], v[98:105], v[66:73]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[98:101], v172 offset:4672
ds_load_b128 v[102:105], v172 offset:4704
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[90:97], v[130:137], v[98:105], v[90:97]
v_nop
v_nop
v_nop
v_nop
s_delay_alu instid0(TRANS32_DEP_1) | instskip(NEXT) | instid1(TRANS32_DEP_1)
v_cvt_pk_bf16_f32 v90, v90, v91
v_cvt_pk_bf16_f32 v91, v92, v93
v_wmma_f32_16x16x32_bf16 v[82:89], v[138:145], v[98:105], v[82:89]
v_cvt_pk_bf16_f32 v92, v94, v95
v_cvt_pk_bf16_f32 v93, v96, v97
v_wmma_f32_16x16x32_bf16 v[74:81], v[146:153], v[98:105], v[74:81]
v_nop
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v94, v82, v83
v_cvt_pk_bf16_f32 v95, v84, v85
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[82:85], v172 offset:9216
v_cvt_pk_bf16_f32 v96, v86, v87
v_cvt_pk_bf16_f32 v97, v88, v89
v_wmma_f32_16x16x32_bf16 v[66:73], v[154:161], v[98:105], v[66:73]
v_nop
v_nop
v_nop
v_nop
v_cvt_pk_bf16_f32 v98, v74, v75
v_cvt_pk_bf16_f32 v99, v76, v77
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[86:89], v172 offset:9248
v_cvt_pk_bf16_f32 v100, v78, v79
v_cvt_pk_bf16_f32 v101, v80, v81
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[74:77], v172 offset:13824
v_cvt_pk_bf16_f32 v102, v66, v67
v_cvt_pk_bf16_f32 v103, v68, v69
v_cvt_pk_bf16_f32 v104, v70, v71
v_cvt_pk_bf16_f32 v105, v72, v73
s_wait_alu depctr_va_vdst(4)
ds_load_b128 v[78:81], v172 offset:13856
s_wait_alu depctr_va_vdst(2)
ds_load_b128 v[66:69], v172 offset:9280
buffer_store_b128 v[90:93], v170, s[40:43], null offen
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[70:73], v172 offset:9312
buffer_store_b128 v[94:97], v171, s[40:43], null offen
ds_load_b128 v[106:109], v172 offset:13888
ds_load_b128 v[110:113], v172 offset:13920
s_clause 0x1
buffer_store_b128 v[98:101], v168, s[40:43], null offen
buffer_store_b128 v[102:105], v169, s[40:43], null offen
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[58:65], v[190:197], v[82:89], v[58:65]
v_wmma_f32_16x16x32_bf16 v[50:57], v[198:205], v[82:89], v[50:57]
v_wmma_f32_16x16x32_bf16 v[42:49], v[122:129], v[82:89], v[42:49]
v_wmma_f32_16x16x32_bf16 v[34:41], v[114:121], v[82:89], v[34:41]
s_wait_dscnt 0x4
v_wmma_f32_16x16x32_bf16 v[26:33], v[190:197], v[74:81], v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[198:205], v[74:81], v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[122:129], v[74:81], v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[114:121], v[74:81], v[2:9]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[58:65], v[130:137], v[66:73], v[58:65]
v_wmma_f32_16x16x32_bf16 v[50:57], v[138:145], v[66:73], v[50:57]
v_nop
v_nop
v_nop
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v58, v58, v59
v_cvt_pk_bf16_f32 v59, v60, v61
s_delay_alu instid0(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v60, v62, v63
v_cvt_pk_bf16_f32 v61, v64, v65
v_wmma_f32_16x16x32_bf16 v[42:49], v[146:153], v[66:73], v[42:49]
v_cvt_pk_bf16_f32 v50, v50, v51
v_cvt_pk_bf16_f32 v51, v52, v53
v_cvt_pk_bf16_f32 v52, v54, v55
v_cvt_pk_bf16_f32 v53, v56, v57
v_wmma_f32_16x16x32_bf16 v[34:41], v[154:161], v[66:73], v[34:41]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v42, v42, v43
v_cvt_pk_bf16_f32 v43, v44, v45
v_cvt_pk_bf16_f32 v44, v46, v47
v_cvt_pk_bf16_f32 v45, v48, v49
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[26:33], v[130:137], v[106:113], v[26:33]
s_delay_alu instid0(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v34, v34, v35
v_cvt_pk_bf16_f32 v35, v36, v37
v_cvt_pk_bf16_f32 v36, v38, v39
v_cvt_pk_bf16_f32 v37, v40, v41
v_wmma_f32_16x16x32_bf16 v[18:25], v[138:145], v[106:113], v[18:25]
s_wait_alu depctr_va_vdst(14)
buffer_store_b128 v[58:61], v167, s[40:43], null offen
v_cvt_pk_bf16_f32 v26, v26, v27
v_cvt_pk_bf16_f32 v27, v28, v29
v_cvt_pk_bf16_f32 v28, v30, v31
v_cvt_pk_bf16_f32 v29, v32, v33
v_wmma_f32_16x16x32_bf16 v[10:17], v[146:153], v[106:113], v[10:17]
s_wait_alu depctr_va_vdst(14)
buffer_store_b128 v[50:53], v166, s[40:43], null offen
v_cvt_pk_bf16_f32 v18, v18, v19
v_cvt_pk_bf16_f32 v19, v20, v21
v_cvt_pk_bf16_f32 v20, v22, v23
v_cvt_pk_bf16_f32 v21, v24, v25
v_wmma_f32_16x16x32_bf16 v[2:9], v[154:161], v[106:113], v[2:9]
s_wait_alu depctr_va_vdst(14)
buffer_store_b128 v[42:45], v165, s[40:43], null offen
v_cvt_pk_bf16_f32 v10, v10, v11
v_cvt_pk_bf16_f32 v11, v12, v13
v_cvt_pk_bf16_f32 v12, v14, v15
v_cvt_pk_bf16_f32 v13, v16, v17
s_wait_alu depctr_va_vdst(14)
buffer_store_b128 v[34:37], v164, s[40:43], null offen
v_cvt_pk_bf16_f32 v2, v2, v3
v_cvt_pk_bf16_f32 v3, v4, v5
v_cvt_pk_bf16_f32 v4, v6, v7
v_cvt_pk_bf16_f32 v5, v8, v9
s_wait_alu depctr_va_vdst(13)
buffer_store_b128 v[26:29], v163, s[40:43], null offen
s_wait_alu depctr_va_vdst(8)
buffer_store_b128 v[18:21], v162, s[40:43], null offen
s_wait_alu depctr_va_vdst(4)
buffer_store_b128 v[10:13], v1, s[40:43], null offen
s_wait_alu depctr_va_vdst(0)
buffer_store_b128 v[2:5], v0, s[40:43], null offen
s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
s_endpgm
"""
