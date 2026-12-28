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
s_bfe_u32 s33, ttmp8, 0x50019
s_ashr_i32 s1, s0, 31
s_abs_i32 s11, ttmp9
s_lshr_b32 s1, s1, 25
s_mov_b32 s19, 0
s_add_co_i32 s1, s0, s1
s_mov_b32 s0, 1
s_ashr_i32 s1, s1, 7
s_mov_b32 s16, 64
s_abs_i32 s13, s1
s_mov_b32 s12, 0x7510000
s_cvt_f32_u32 s15, s13
s_mov_b32 s14, s17
s_mov_b32 s23, s19
s_xor_b32 s18, ttmp9, s1
v_s_rcp_f32 s15, s15
s_set_vgpr_msb 64
v_and_b32_e32 v50 /*v306*/, 16, v0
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
s_and_b32 s22, s33, 1
s_xor_b32 s11, s11, s21
s_and_b32 s18, s13, 0xffff
s_sub_co_i32 s11, s11, s21
s_mov_b32 s15, s18
s_mul_i32 s1, s11, s1
s_lshl_b32 s35, s22, 6
s_sub_co_i32 s1, ttmp9, s1
s_mul_i32 s47, s22, 0x2200
s_lshl_b32 s44, s1, 7
s_lshl1_add_u32 s1, s47, 0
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
s_and_b32 s45, s49, 0x7fff0000
s_lshl_b32 s22, s22, 7
s_or_b32 s2, s2, s45
s_mul_u64 s[40:41], s[14:15], s[22:23]
s_sub_co_i32 s13, s2, s35
s_add_nc_u64 s[2:3], s[36:37], s[40:41]
s_max_i32 s14, s13, 0
s_lshl_b32 s13, s48, 16
s_lshl_b32 s15, s14, 16
s_lshr_b32 s26, s14, 16
s_or_b32 s14, s15, s21
s_or_b32 s15, s26, 0x800000
s_ashr_i32 s21, s25, 31
tensor_load_to_lds s[0:3], s[12:19]
s_lshl_b32 s46, s11, 7
s_and_b32 s26, s21, 0xffff
s_mul_i32 s2, s46, s25
s_sub_co_i32 s11, s9, s46
s_ashr_i32 s3, s2, 31
s_mov_b32 s31, s26
s_lshl_b64 s[2:3], s[2:3], 1
s_max_i32 s39, s11, 0
s_add_nc_u64 s[4:5], s[4:5], s[2:3]
s_mov_b32 s38, s48
s_bitset1_b32 s5, 31
s_lshr_b64 s[2:3], s[38:39], 16
s_and_b32 s0, s39, 0x7fff0000
s_and_b32 s3, s2, 0x7fff
s_lshr_b32 s2, s2, 16
s_add_co_i32 s29, s1, 0x10ff0
s_or_b32 s2, s2, s0
s_mul_u64 s[50:51], s[30:31], s[22:23]
s_sub_co_i32 s0, s2, s35
s_add_nc_u64 s[30:31], s[4:5], s[50:51]
s_max_i32 s0, s0, 0
s_mov_b32 s21, s13
s_lshl_b32 s2, s0, 16
s_lshr_b32 s0, s0, 16
s_or_b32 s22, s2, s3
s_or_b32 s23, s0, 0x800000
s_add_co_i32 s38, s10, 0x7f
s_wait_tensorcnt 0xa
tensor_load_to_lds s[28:31], s[20:27]
s_ashr_i32 s0, s38, 31
s_add_nc_u64 s[2:3], s[36:37], 0x100
s_lshr_b32 s0, s0, 25
s_add_nc_u64 s[30:31], s[4:5], 0x100
s_add_co_i32 s0, s38, s0
s_cmp_gt_i32 s38, 0x17f
s_set_vgpr_msb 0x4000
s_cbranch_scc1 .Lp0103_gluon_band_bb0_2
s_set_vgpr_msb 64
v_and_b32_e32 v2 /*v258*/, 16, v0
s_lshl_b32 s5, s33, 12
s_mov_b32 s4, 0
s_set_vgpr_msb 0x4000
v_bitop3_b32 v1, v0, 0x1010, s5 bitop3:0xc8
s_branch .Lp0103_gluon_band_bb0_3
.Lp0103_gluon_band_bb0_2:
s_mov_b32 s4, -1
.Lp0103_gluon_band_bb0_3:
s_and_b32 s28, s11, 0xffff0000
s_ashr_i32 s0, s0, 7
s_and_b32 s4, s4, exec_lo
s_cselect_b32 s4, 1, 0
s_delay_alu instid0(SALU_CYCLE_1)
s_cmp_lg_u32 s4, 1
s_cbranch_scc1 .Lp0103_gluon_band_bb0_7
v_lshlrev_b32_e32 v2, 8, v0
s_set_vgpr_msb 0x44
v_add_nc_u32_e32 v2 /*v258*/, 0, v50 /*v306*/
s_set_vgpr_msb 0x4400
v_mov_b32_e32 v250, 0
s_lshl_b32 s37, s33, 12
s_lshr_b64 s[22:23], s[10:11], 16
s_mov_b32 s27, 0
s_lshl_b32 s21, s10, 16
s_mov_b32 s24, 64
s_mov_b32 s20, 0x7510000
s_max_i32 s5, s0, 3
s_movk_i32 s4, 0x4000
s_mov_b32 s36, 1
s_lshr_b32 s23, s22, 16
s_lshl_b32 s22, s22, 16
s_add_co_i32 s5, s5, -2
s_mov_b32 s42, s27
s_or_b32 s23, s23, s28
v_bitop3_b32 v1, v0, 0x1010, s37 bitop3:0xc8
s_set_vgpr_msb 64
v_and_b32_e32 v3 /*v259*/, 0xf00, v2
s_set_vgpr_msb 0x4000
v_dual_mov_b32 v251, v250 :: v_dual_mov_b32 v252, v250
v_dual_mov_b32 v253, v250 :: v_dual_mov_b32 v254, v250
v_mov_b32_e32 v255, v250
s_set_vgpr_msb 64
v_dual_mov_b32 v0 /*v256*/, v250 :: v_dual_mov_b32 v1 /*v257*/, v250
s_max_i32 s23, s23, 0
s_set_vgpr_msb 0x4000
v_mov_b32_e32 v242, v250
s_lshr_b64 s[38:39], s[22:23], 16
s_and_b32 s23, s23, 0x7fff0000
s_and_b32 s22, s38, 0x7fff
s_lshr_b32 s37, s38, 16
v_mov_b32_e32 v243, v250
s_or_b32 s37, s37, s23
v_mov_b32_e32 v244, v250
s_sub_co_i32 s23, s37, s35
v_dual_mov_b32 v245, v250 :: v_dual_mov_b32 v246, v250
v_dual_mov_b32 v247, v250 :: v_dual_mov_b32 v248, v250
v_dual_mov_b32 v249, v250 :: v_dual_mov_b32 v234, v250
v_dual_mov_b32 v235, v250 :: v_dual_mov_b32 v236, v250
v_dual_mov_b32 v237, v250 :: v_dual_mov_b32 v238, v250
v_dual_mov_b32 v239, v250 :: v_dual_mov_b32 v240, v250
v_dual_mov_b32 v241, v250 :: v_dual_mov_b32 v226, v250
v_dual_mov_b32 v227, v250 :: v_dual_mov_b32 v228, v250
v_dual_mov_b32 v229, v250 :: v_dual_mov_b32 v230, v250
v_dual_mov_b32 v231, v250 :: v_dual_mov_b32 v232, v250
v_dual_mov_b32 v233, v250 :: v_dual_mov_b32 v218, v250
v_dual_mov_b32 v219, v250 :: v_dual_mov_b32 v220, v250
v_dual_mov_b32 v221, v250 :: v_dual_mov_b32 v222, v250
v_dual_mov_b32 v223, v250 :: v_dual_mov_b32 v224, v250
v_dual_mov_b32 v225, v250 :: v_dual_mov_b32 v210, v250
v_dual_mov_b32 v211, v250 :: v_dual_mov_b32 v212, v250
v_dual_mov_b32 v213, v250 :: v_dual_mov_b32 v214, v250
v_dual_mov_b32 v215, v250 :: v_dual_mov_b32 v216, v250
v_dual_mov_b32 v217, v250 :: v_dual_mov_b32 v202, v250
v_dual_mov_b32 v203, v250 :: v_dual_mov_b32 v204, v250
v_dual_mov_b32 v205, v250 :: v_dual_mov_b32 v206, v250
v_dual_mov_b32 v207, v250 :: v_dual_mov_b32 v208, v250
v_dual_mov_b32 v209, v250 :: v_dual_mov_b32 v194, v250
v_dual_mov_b32 v195, v250 :: v_dual_mov_b32 v196, v250
v_dual_mov_b32 v197, v250 :: v_dual_mov_b32 v198, v250
v_dual_mov_b32 v199, v250 :: v_dual_mov_b32 v200, v250
v_dual_mov_b32 v201, v250 :: v_dual_mov_b32 v186, v250
v_dual_mov_b32 v187, v250 :: v_dual_mov_b32 v188, v250
v_dual_mov_b32 v189, v250 :: v_dual_mov_b32 v190, v250
v_dual_mov_b32 v191, v250 :: v_dual_mov_b32 v192, v250
v_dual_mov_b32 v193, v250 :: v_dual_mov_b32 v178, v250
v_dual_mov_b32 v179, v250 :: v_dual_mov_b32 v180, v250
v_dual_mov_b32 v181, v250 :: v_dual_mov_b32 v182, v250
v_dual_mov_b32 v183, v250 :: v_dual_mov_b32 v184, v250
v_dual_mov_b32 v185, v250 :: v_dual_mov_b32 v170, v250
v_dual_mov_b32 v171, v250 :: v_dual_mov_b32 v172, v250
v_dual_mov_b32 v173, v250 :: v_dual_mov_b32 v174, v250
v_dual_mov_b32 v175, v250 :: v_dual_mov_b32 v176, v250
v_dual_mov_b32 v177, v250 :: v_dual_mov_b32 v162, v250
v_dual_mov_b32 v163, v250 :: v_dual_mov_b32 v164, v250
v_dual_mov_b32 v165, v250 :: v_dual_mov_b32 v166, v250
v_dual_mov_b32 v167, v250 :: v_dual_mov_b32 v168, v250
v_dual_mov_b32 v169, v250 :: v_dual_mov_b32 v154, v250
v_dual_mov_b32 v155, v250 :: v_dual_mov_b32 v156, v250
v_dual_mov_b32 v157, v250 :: v_dual_mov_b32 v158, v250
v_dual_mov_b32 v159, v250 :: v_dual_mov_b32 v160, v250
v_dual_mov_b32 v161, v250 :: v_dual_mov_b32 v146, v250
v_dual_mov_b32 v147, v250 :: v_dual_mov_b32 v148, v250
v_dual_mov_b32 v149, v250 :: v_dual_mov_b32 v150, v250
v_dual_mov_b32 v151, v250 :: v_dual_mov_b32 v152, v250
v_dual_mov_b32 v153, v250 :: v_dual_mov_b32 v138, v250
v_dual_mov_b32 v139, v250 :: v_dual_mov_b32 v140, v250
v_dual_mov_b32 v141, v250 :: v_dual_mov_b32 v142, v250
v_dual_mov_b32 v143, v250 :: v_dual_mov_b32 v144, v250
v_dual_mov_b32 v145, v250 :: v_dual_mov_b32 v130, v250
v_dual_mov_b32 v131, v250 :: v_dual_mov_b32 v132, v250
v_dual_mov_b32 v133, v250 :: v_dual_mov_b32 v134, v250
v_dual_mov_b32 v135, v250 :: v_dual_mov_b32 v136, v250
v_dual_mov_b32 v137, v250 :: v_dual_mov_b32 v122, v250
v_dual_mov_b32 v123, v250 :: v_dual_mov_b32 v124, v250
v_dual_mov_b32 v125, v250 :: v_dual_mov_b32 v126, v250
v_dual_mov_b32 v127, v250 :: v_dual_mov_b32 v128, v250
v_dual_mov_b32 v129, v250 :: v_dual_mov_b32 v114, v250
v_dual_mov_b32 v115, v250 :: v_dual_mov_b32 v116, v250
v_dual_mov_b32 v117, v250 :: v_dual_mov_b32 v118, v250
v_dual_mov_b32 v119, v250 :: v_dual_mov_b32 v120, v250
v_dual_mov_b32 v121, v250 :: v_dual_mov_b32 v106, v250
v_dual_mov_b32 v107, v250 :: v_dual_mov_b32 v108, v250
v_dual_mov_b32 v109, v250 :: v_dual_mov_b32 v110, v250
v_dual_mov_b32 v111, v250 :: v_dual_mov_b32 v112, v250
v_dual_mov_b32 v113, v250 :: v_dual_mov_b32 v98, v250
v_dual_mov_b32 v99, v250 :: v_dual_mov_b32 v100, v250
v_dual_mov_b32 v101, v250 :: v_dual_mov_b32 v102, v250
v_dual_mov_b32 v103, v250 :: v_dual_mov_b32 v104, v250
v_dual_mov_b32 v105, v250 :: v_dual_mov_b32 v90, v250
v_dual_mov_b32 v91, v250 :: v_dual_mov_b32 v92, v250
v_dual_mov_b32 v93, v250 :: v_dual_mov_b32 v94, v250
v_dual_mov_b32 v95, v250 :: v_dual_mov_b32 v96, v250
v_dual_mov_b32 v97, v250 :: v_dual_mov_b32 v82, v250
v_dual_mov_b32 v83, v250 :: v_dual_mov_b32 v84, v250
v_dual_mov_b32 v85, v250 :: v_dual_mov_b32 v86, v250
v_dual_mov_b32 v87, v250 :: v_dual_mov_b32 v88, v250
v_dual_mov_b32 v89, v250 :: v_dual_mov_b32 v74, v250
v_dual_mov_b32 v75, v250 :: v_dual_mov_b32 v76, v250
v_dual_mov_b32 v77, v250 :: v_dual_mov_b32 v78, v250
v_dual_mov_b32 v79, v250 :: v_dual_mov_b32 v80, v250
v_dual_mov_b32 v81, v250 :: v_dual_mov_b32 v66, v250
v_dual_mov_b32 v67, v250 :: v_dual_mov_b32 v68, v250
v_dual_mov_b32 v69, v250 :: v_dual_mov_b32 v70, v250
v_dual_mov_b32 v71, v250 :: v_dual_mov_b32 v72, v250
v_dual_mov_b32 v73, v250 :: v_dual_mov_b32 v58, v250
v_dual_mov_b32 v59, v250 :: v_dual_mov_b32 v60, v250
v_dual_mov_b32 v61, v250 :: v_dual_mov_b32 v62, v250
v_dual_mov_b32 v63, v250 :: v_dual_mov_b32 v64, v250
v_dual_mov_b32 v65, v250 :: v_dual_mov_b32 v50, v250
v_dual_mov_b32 v51, v250 :: v_dual_mov_b32 v52, v250
v_dual_mov_b32 v53, v250 :: v_dual_mov_b32 v54, v250
v_dual_mov_b32 v55, v250 :: v_dual_mov_b32 v56, v250
v_dual_mov_b32 v57, v250 :: v_dual_mov_b32 v42, v250
v_dual_mov_b32 v43, v250 :: v_dual_mov_b32 v44, v250
v_dual_mov_b32 v45, v250 :: v_dual_mov_b32 v46, v250
v_dual_mov_b32 v47, v250 :: v_dual_mov_b32 v48, v250
v_dual_mov_b32 v49, v250 :: v_dual_mov_b32 v34, v250
v_dual_mov_b32 v35, v250 :: v_dual_mov_b32 v36, v250
v_dual_mov_b32 v37, v250 :: v_dual_mov_b32 v38, v250
v_dual_mov_b32 v39, v250 :: v_dual_mov_b32 v40, v250
v_dual_mov_b32 v41, v250 :: v_dual_mov_b32 v26, v250
v_dual_mov_b32 v27, v250 :: v_dual_mov_b32 v28, v250
v_dual_mov_b32 v29, v250 :: v_dual_mov_b32 v30, v250
v_dual_mov_b32 v31, v250 :: v_dual_mov_b32 v32, v250
v_dual_mov_b32 v33, v250 :: v_dual_mov_b32 v18, v250
v_dual_mov_b32 v19, v250 :: v_dual_mov_b32 v20, v250
v_dual_mov_b32 v21, v250 :: v_dual_mov_b32 v22, v250
v_dual_mov_b32 v23, v250 :: v_dual_mov_b32 v24, v250
v_dual_mov_b32 v25, v250 :: v_dual_mov_b32 v10, v250
v_dual_mov_b32 v11, v250 :: v_dual_mov_b32 v12, v250
v_dual_mov_b32 v13, v250 :: v_dual_mov_b32 v14, v250
v_dual_mov_b32 v15, v250 :: v_dual_mov_b32 v16, v250
v_dual_mov_b32 v17, v250 :: v_dual_mov_b32 v2, v250
v_dual_mov_b32 v3, v250 :: v_dual_mov_b32 v4, v250
v_dual_mov_b32 v5, v250 :: v_dual_mov_b32 v6, v250
v_dual_mov_b32 v7, v250 :: v_dual_mov_b32 v8, v250
v_mov_b32_e32 v9, v250
s_set_vgpr_msb 0x44
v_lshrrev_b32_e32 v4 /*v260*/, 4, v3 /*v259*/
s_max_i32 s23, s23, 0
v_or_b32_e32 v5 /*v261*/, v1, v3 /*v259*/
s_lshl_b32 s37, s23, 16
s_lshr_b32 s23, s23, 16
s_set_vgpr_msb 0x4455
v_add3_u32 v51 /*v307*/, v2 /*v258*/, v3 /*v259*/, v4 /*v260*/
s_or_b32 s22, s37, s22
v_lshrrev_b32_e32 v2 /*v258*/, 4, v5 /*v261*/
s_bitset1_b32 s23, 23
s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
v_and_b32_e32 v2 /*v258*/, 0x1f0, v2 /*v258*/
v_add3_u32 v52 /*v308*/, 0x10ff0, v5 /*v261*/, v2 /*v258*/
s_set_vgpr_msb 0x5500
.Lp0103_gluon_band_bb0_5:
s_barrier_signal -1
s_add_nc_u64 s[38:39], s[2:3], s[40:41]
s_and_b32 s37, s4, 0x4000
s_add_nc_u64 s[2:3], s[2:3], 0x100
s_lshr_b32 s43, s37, 4
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_or_b32 s43, s43, s37
s_lshl_b32 s43, s43, 1
s_delay_alu instid0(SALU_CYCLE_1)
s_add_co_i32 s37, s1, s43
s_barrier_wait -1
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[12:19]
s_add_nc_u64 s[38:39], s[30:31], s[50:51]
s_add_co_i32 s37, s29, s43
s_bitcmp1_b32 s42, 0
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[20:27]
s_wait_tensorcnt 0x2
s_barrier_signal -1
s_cselect_b32 s37, 0x8800, 0
s_add_nc_u64 s[30:31], s[30:31], 0x100
s_add_co_i32 s42, s42, 1
s_addk_co_i32 s4, 0x4000
s_wait_alu depctr_vm_vsrc(0)
s_set_vgpr_msb 0x45
v_dual_add_nc_u32 v26 /*v282*/, s37, v51 /*v307*/ :: v_dual_add_nc_u32 v53 /*v309*/, s37, v52 /*v308*/
s_cmp_lg_u32 s5, s42
s_barrier_wait -1
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[2:5] /*v[258:261]*/, v26 /*v282*/
ds_load_b128 v[6:9] /*v[262:265]*/, v26 /*v282*/ offset:32
ds_load_b128 v[54:57] /*v[310:313]*/, v53 /*v309*/
ds_load_b128 v[58:61] /*v[314:317]*/, v53 /*v309*/ offset:32
ds_load_b128 v[62:65] /*v[318:321]*/, v53 /*v309*/ offset:8704
ds_load_b128 v[66:69] /*v[322:325]*/, v53 /*v309*/ offset:8736
ds_load_b128 v[70:73] /*v[326:329]*/, v53 /*v309*/ offset:17408
ds_load_b128 v[74:77] /*v[330:333]*/, v53 /*v309*/ offset:17440
ds_load_b128 v[78:81] /*v[334:337]*/, v53 /*v309*/ offset:26112
ds_load_b128 v[82:85] /*v[338:341]*/, v53 /*v309*/ offset:26144
ds_load_b128 v[10:13] /*v[266:269]*/, v26 /*v282*/ offset:4352
ds_load_b128 v[14:17] /*v[270:273]*/, v26 /*v282*/ offset:4384
ds_load_b128 v[18:21] /*v[274:277]*/, v26 /*v282*/ offset:8704
ds_load_b128 v[22:25] /*v[278:281]*/, v26 /*v282*/ offset:8736
ds_load_b128 v[86:89] /*v[342:345]*/, v26 /*v282*/ offset:13056
ds_load_b128 v[90:93] /*v[346:349]*/, v26 /*v282*/ offset:13088
ds_load_b128 v[94:97] /*v[350:353]*/, v26 /*v282*/ offset:17408
ds_load_b128 v[98:101] /*v[354:357]*/, v26 /*v282*/ offset:17440
ds_load_b128 v[102:105] /*v[358:361]*/, v26 /*v282*/ offset:21760
s_set_vgpr_msb 0x4505
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[250:257], v[54:61] /*v[310:317]*/, v[2:9] /*v[258:265]*/, v[250:257]
s_wait_dscnt 0xd
v_wmma_f32_16x16x32_bf16 v[242:249], v[62:69] /*v[318:325]*/, v[2:9] /*v[258:265]*/, v[242:249]
s_wait_dscnt 0xb
v_wmma_f32_16x16x32_bf16 v[234:241], v[70:77] /*v[326:333]*/, v[2:9] /*v[258:265]*/, v[234:241]
s_wait_dscnt 0x9
v_wmma_f32_16x16x32_bf16 v[226:233], v[78:85] /*v[334:341]*/, v[2:9] /*v[258:265]*/, v[226:233]
s_wait_alu depctr_va_vdst(3)
s_set_vgpr_msb 0x541
ds_load_b128 v[106:109] /*v[362:365]*/, v26 /*v282*/ offset:21792
ds_load_b128 v[110:113] /*v[366:369]*/, v26 /*v282*/ offset:26112
ds_load_b128 v[114:117] /*v[370:373]*/, v26 /*v282*/ offset:26144
ds_load_b128 v[118:121] /*v[374:377]*/, v26 /*v282*/ offset:30464
ds_load_b128 v[122:125] /*v[378:381]*/, v26 /*v282*/ offset:30496
ds_load_b128 v[126:129] /*v[382:385]*/, v26 /*v282*/ offset:64
ds_load_b128 v[130:133] /*v[386:389]*/, v26 /*v282*/ offset:96
s_set_vgpr_msb 0x4105
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[218:225], v[54:61] /*v[310:317]*/, v[10:17] /*v[266:273]*/, v[218:225]
s_set_vgpr_msb 0x541
ds_load_b128 v[134:137] /*v[390:393]*/, v53 /*v309*/ offset:64
ds_load_b128 v[138:141] /*v[394:397]*/, v53 /*v309*/ offset:96
ds_load_b128 v[142:145] /*v[398:401]*/, v53 /*v309*/ offset:8768
ds_load_b128 v[146:149] /*v[402:405]*/, v53 /*v309*/ offset:8800
ds_load_b128 v[150:153] /*v[406:409]*/, v53 /*v309*/ offset:17472
ds_load_b128 v[154:157] /*v[410:413]*/, v53 /*v309*/ offset:17504
ds_load_b128 v[158:161] /*v[414:417]*/, v53 /*v309*/ offset:26176
s_set_vgpr_msb 0x4105
v_wmma_f32_16x16x32_bf16 v[210:217], v[62:69] /*v[318:325]*/, v[10:17] /*v[266:273]*/, v[210:217]
s_set_vgpr_msb 0x541
ds_load_b128 v[162:165] /*v[418:421]*/, v53 /*v309*/ offset:26208
ds_load_b128 v[166:169] /*v[422:425]*/, v26 /*v282*/ offset:4416
s_set_vgpr_msb 0x4105
v_wmma_f32_16x16x32_bf16 v[202:209], v[70:77] /*v[326:333]*/, v[10:17] /*v[266:273]*/, v[202:209]
v_wmma_f32_16x16x32_bf16 v[194:201], v[78:85] /*v[334:341]*/, v[10:17] /*v[266:273]*/, v[194:201]
s_wait_dscnt 0x15
v_wmma_f32_16x16x32_bf16 v[186:193], v[54:61] /*v[310:317]*/, v[18:25] /*v[274:281]*/, v[186:193]
v_wmma_f32_16x16x32_bf16 v[178:185], v[62:69] /*v[318:325]*/, v[18:25] /*v[274:281]*/, v[178:185]
v_wmma_f32_16x16x32_bf16 v[170:177], v[70:77] /*v[326:333]*/, v[18:25] /*v[274:281]*/, v[170:177]
s_set_vgpr_msb 0x541
ds_load_b128 v[170:173] /*v[426:429]*/, v26 /*v282*/ offset:4448
ds_load_b128 v[174:177] /*v[430:433]*/, v26 /*v282*/ offset:8768
ds_load_b128 v[178:181] /*v[434:437]*/, v26 /*v282*/ offset:8800
s_set_vgpr_msb 0x4105
v_wmma_f32_16x16x32_bf16 v[162:169], v[78:85] /*v[334:341]*/, v[18:25] /*v[274:281]*/, v[162:169]
s_set_vgpr_msb 0x541
ds_load_b128 v[182:185] /*v[438:441]*/, v26 /*v282*/ offset:13120
ds_load_b128 v[186:189] /*v[442:445]*/, v26 /*v282*/ offset:13152
ds_load_b128 v[190:193] /*v[446:449]*/, v26 /*v282*/ offset:128
ds_load_b128 v[194:197] /*v[450:453]*/, v26 /*v282*/ offset:160
ds_load_b128 v[198:201] /*v[454:457]*/, v26 /*v282*/ offset:192
ds_load_b128 v[202:205] /*v[458:461]*/, v26 /*v282*/ offset:224
ds_load_b128 v[206:209] /*v[462:465]*/, v26 /*v282*/ offset:4480
s_set_vgpr_msb 0x4105
s_wait_dscnt 0x1d
v_wmma_f32_16x16x32_bf16 v[154:161], v[54:61] /*v[310:317]*/, v[86:93] /*v[342:349]*/, v[154:161]
s_set_vgpr_msb 0x541
ds_load_b128 v[210:213] /*v[466:469]*/, v26 /*v282*/ offset:4512
ds_load_b128 v[214:217] /*v[470:473]*/, v26 /*v282*/ offset:4544
ds_load_b128 v[218:221] /*v[474:477]*/, v26 /*v282*/ offset:4576
ds_load_b128 v[222:225] /*v[478:481]*/, v26 /*v282*/ offset:8832
ds_load_b128 v[226:229] /*v[482:485]*/, v26 /*v282*/ offset:8864
ds_load_b128 v[230:233] /*v[486:489]*/, v26 /*v282*/ offset:8896
s_set_vgpr_msb 0x4105
v_wmma_f32_16x16x32_bf16 v[146:153], v[62:69] /*v[318:325]*/, v[86:93] /*v[342:349]*/, v[146:153]
v_wmma_f32_16x16x32_bf16 v[138:145], v[70:77] /*v[326:333]*/, v[86:93] /*v[342:349]*/, v[138:145]
v_wmma_f32_16x16x32_bf16 v[130:137], v[78:85] /*v[334:341]*/, v[86:93] /*v[342:349]*/, v[130:137]
s_wait_dscnt 0x21
v_wmma_f32_16x16x32_bf16 v[122:129], v[54:61] /*v[310:317]*/, v[94:101] /*v[350:357]*/, v[122:129]
v_wmma_f32_16x16x32_bf16 v[114:121], v[62:69] /*v[318:325]*/, v[94:101] /*v[350:357]*/, v[114:121]
s_set_vgpr_msb 0x541
ds_load_b128 v[238:241] /*v[494:497]*/, v26 /*v282*/ offset:17472
ds_load_b128 v[242:245] /*v[498:501]*/, v26 /*v282*/ offset:17504
ds_load_b128 v[234:237] /*v[490:493]*/, v26 /*v282*/ offset:8928
s_set_vgpr_msb 0x4105
v_wmma_f32_16x16x32_bf16 v[106:113], v[70:77] /*v[326:333]*/, v[94:101] /*v[350:357]*/, v[106:113]
s_set_vgpr_msb 0x541
ds_load_b128 v[246:249] /*v[502:505]*/, v26 /*v282*/ offset:13184
ds_load_b128 v[250:253] /*v[506:509]*/, v26 /*v282*/ offset:13216
ds_load_b128 v[254:257] /*v[510:513]*/, v26 /*v282*/ offset:13248
s_set_vgpr_msb 0x4105
v_wmma_f32_16x16x32_bf16 v[98:105], v[78:85] /*v[334:341]*/, v[94:101] /*v[350:357]*/, v[98:105]
s_set_vgpr_msb 0x581
ds_load_b128 v[6:9] /*v[518:521]*/, v26 /*v282*/ offset:21824
ds_load_b128 v[10:13] /*v[522:525]*/, v26 /*v282*/ offset:21856
ds_load_b128 v[2:5] /*v[514:517]*/, v26 /*v282*/ offset:13280
ds_load_b128 v[14:17] /*v[526:529]*/, v26 /*v282*/ offset:17536
ds_load_b128 v[18:21] /*v[530:533]*/, v26 /*v282*/ offset:17568
ds_load_b128 v[22:25] /*v[534:537]*/, v26 /*v282*/ offset:17600
ds_load_b128 v[26:29] /*v[538:541]*/, v26 /*v282*/ offset:17632
s_set_vgpr_msb 0x8105
s_wait_dscnt 0x2c
v_wmma_f32_16x16x32_bf16 v[90:97], v[54:61] /*v[310:317]*/, v[102:109] /*v[358:365]*/, v[90:97]
s_set_vgpr_msb 0x581
ds_load_b128 v[30:33] /*v[542:545]*/, v26 /*v282*/ offset:21888
ds_load_b128 v[34:37] /*v[546:549]*/, v26 /*v282*/ offset:21920
ds_load_b128 v[38:41] /*v[550:553]*/, v26 /*v282*/ offset:21952
s_set_vgpr_msb 0x8105
v_wmma_f32_16x16x32_bf16 v[82:89], v[62:69] /*v[318:325]*/, v[102:109] /*v[358:365]*/, v[82:89]
v_wmma_f32_16x16x32_bf16 v[74:81], v[70:77] /*v[326:333]*/, v[102:109] /*v[358:365]*/, v[74:81]
v_wmma_f32_16x16x32_bf16 v[66:73], v[78:85] /*v[334:341]*/, v[102:109] /*v[358:365]*/, v[66:73]
s_wait_dscnt 0x2d
v_wmma_f32_16x16x32_bf16 v[58:65], v[54:61] /*v[310:317]*/, v[110:117] /*v[366:373]*/, v[58:65]
s_set_vgpr_msb 0x581
ds_load_b128 v[46:49] /*v[558:561]*/, v26 /*v282*/ offset:26176
ds_load_b128 v[50:53] /*v[562:565]*/, v26 /*v282*/ offset:26208
ds_load_b128 v[42:45] /*v[554:557]*/, v26 /*v282*/ offset:21984
s_set_vgpr_msb 0x8105
v_wmma_f32_16x16x32_bf16 v[50:57], v[62:69] /*v[318:325]*/, v[110:117] /*v[366:373]*/, v[50:57]
s_set_vgpr_msb 0x581
ds_load_b128 v[54:57] /*v[566:569]*/, v26 /*v282*/ offset:26240
ds_load_b128 v[58:61] /*v[570:573]*/, v26 /*v282*/ offset:26272
s_set_vgpr_msb 0x8141
ds_load_b128 v[42:45] /*v[298:301]*/, v26 /*v282*/ offset:26304
s_set_vgpr_msb 0x4105
v_wmma_f32_16x16x32_bf16 v[42:49], v[70:77] /*v[326:333]*/, v[110:117] /*v[366:373]*/, v[42:49]
s_set_vgpr_msb 0x541
ds_load_b128 v[46:49] /*v[302:305]*/, v26 /*v282*/ offset:26336
s_set_vgpr_msb 0x4181
ds_load_b128 v[62:65] /*v[574:577]*/, v26 /*v282*/ offset:30528
ds_load_b128 v[66:69] /*v[578:581]*/, v26 /*v282*/ offset:30560
s_set_vgpr_msb 0x8105
v_wmma_f32_16x16x32_bf16 v[34:41], v[78:85] /*v[334:341]*/, v[110:117] /*v[366:373]*/, v[34:41]
s_set_vgpr_msb 0x581
ds_load_b128 v[70:73] /*v[582:585]*/, v26 /*v282*/ offset:30592
ds_load_b128 v[74:77] /*v[586:589]*/, v26 /*v282*/ offset:30624
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x8141
ds_load_b128 v[2:5] /*v[258:261]*/, v26 /*v282*/ offset:30656
ds_load_b128 v[6:9] /*v[262:265]*/, v26 /*v282*/ offset:30688
s_set_vgpr_msb 0x4181
ds_load_b128 v[78:81] /*v[590:593]*/, v53 /*v309*/ offset:128
ds_load_b128 v[82:85] /*v[594:597]*/, v53 /*v309*/ offset:160
s_set_vgpr_msb 0x8141
ds_load_b128 v[34:37] /*v[290:293]*/, v53 /*v309*/ offset:192
s_set_vgpr_msb 0x4105
s_wait_dscnt 0x3b
v_wmma_f32_16x16x32_bf16 v[26:33], v[54:61] /*v[310:317]*/, v[118:125] /*v[374:381]*/, v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[62:69] /*v[318:325]*/, v[118:125] /*v[374:381]*/, v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[70:77] /*v[326:333]*/, v[118:125] /*v[374:381]*/, v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[78:85] /*v[334:341]*/, v[118:125] /*v[374:381]*/, v[2:9]
s_set_vgpr_msb 0x541
ds_load_b128 v[38:41] /*v[294:297]*/, v53 /*v309*/ offset:224
s_set_vgpr_msb 0x4181
ds_load_b128 v[86:89] /*v[598:601]*/, v53 /*v309*/ offset:8832
ds_load_b128 v[90:93] /*v[602:605]*/, v53 /*v309*/ offset:8864
s_set_vgpr_msb 0x8105
s_wait_dscnt 0x3a
v_wmma_f32_16x16x32_bf16 v[250:257], v[134:141] /*v[390:397]*/, v[126:133] /*v[382:389]*/, v[250:257]
s_wait_alu depctr_vm_vsrc(6)
s_set_vgpr_msb 0x541
ds_load_b128 v[26:29] /*v[282:285]*/, v53 /*v309*/ offset:8896
ds_load_b128 v[30:33] /*v[286:289]*/, v53 /*v309*/ offset:8928
s_set_vgpr_msb 0x4181
ds_load_b128 v[94:97] /*v[606:609]*/, v53 /*v309*/ offset:17536
s_set_vgpr_msb 0x8105
s_wait_dscnt 0x3b
v_wmma_f32_16x16x32_bf16 v[242:249], v[142:149] /*v[398:405]*/, v[126:133] /*v[382:389]*/, v[242:249]
s_set_vgpr_msb 0x581
ds_load_b128 v[98:101] /*v[610:613]*/, v53 /*v309*/ offset:17568
s_set_vgpr_msb 0x8141
ds_load_b128 v[18:21] /*v[274:277]*/, v53 /*v309*/ offset:17600
ds_load_b128 v[22:25] /*v[278:281]*/, v53 /*v309*/ offset:17632
s_set_vgpr_msb 0x4105
s_wait_dscnt 0x3c
v_wmma_f32_16x16x32_bf16 v[234:241], v[150:157] /*v[406:413]*/, v[126:133] /*v[382:389]*/, v[234:241]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x541
ds_load_b128 v[86:89] /*v[342:345]*/, v53 /*v309*/ offset:26240
ds_load_b128 v[90:93] /*v[346:349]*/, v53 /*v309*/ offset:26272
ds_load_b128 v[10:13] /*v[266:269]*/, v53 /*v309*/ offset:26304
s_set_vgpr_msb 0x4105
s_wait_dscnt 0x3d
v_wmma_f32_16x16x32_bf16 v[226:233], v[158:165] /*v[414:421]*/, v[126:133] /*v[382:389]*/, v[226:233]
s_set_vgpr_msb 0x541
ds_load_b128 v[14:17] /*v[270:273]*/, v53 /*v309*/ offset:26336
s_set_vgpr_msb 0x4105
s_wait_dscnt 0x3c
v_wmma_f32_16x16x32_bf16 v[218:225], v[134:141] /*v[390:397]*/, v[166:173] /*v[422:429]*/, v[218:225]
v_wmma_f32_16x16x32_bf16 v[210:217], v[142:149] /*v[398:405]*/, v[166:173] /*v[422:429]*/, v[210:217]
v_wmma_f32_16x16x32_bf16 v[202:209], v[150:157] /*v[406:413]*/, v[166:173] /*v[422:429]*/, v[202:209]
v_wmma_f32_16x16x32_bf16 v[194:201], v[158:165] /*v[414:421]*/, v[166:173] /*v[422:429]*/, v[194:201]
s_wait_dscnt 0x3a
v_wmma_f32_16x16x32_bf16 v[186:193], v[134:141] /*v[390:397]*/, v[174:181] /*v[430:437]*/, v[186:193]
v_wmma_f32_16x16x32_bf16 v[178:185], v[142:149] /*v[398:405]*/, v[174:181] /*v[430:437]*/, v[178:185]
v_wmma_f32_16x16x32_bf16 v[170:177], v[150:157] /*v[406:413]*/, v[174:181] /*v[430:437]*/, v[170:177]
v_wmma_f32_16x16x32_bf16 v[162:169], v[158:165] /*v[414:421]*/, v[174:181] /*v[430:437]*/, v[162:169]
s_wait_dscnt 0x38
v_wmma_f32_16x16x32_bf16 v[154:161], v[134:141] /*v[390:397]*/, v[182:189] /*v[438:445]*/, v[154:161]
v_wmma_f32_16x16x32_bf16 v[146:153], v[142:149] /*v[398:405]*/, v[182:189] /*v[438:445]*/, v[146:153]
v_wmma_f32_16x16x32_bf16 v[138:145], v[150:157] /*v[406:413]*/, v[182:189] /*v[438:445]*/, v[138:145]
v_wmma_f32_16x16x32_bf16 v[130:137], v[158:165] /*v[414:421]*/, v[182:189] /*v[438:445]*/, v[130:137]
s_wait_dscnt 0x2b
v_wmma_f32_16x16x32_bf16 v[122:129], v[134:141] /*v[390:397]*/, v[238:245] /*v[494:501]*/, v[122:129]
v_wmma_f32_16x16x32_bf16 v[114:121], v[142:149] /*v[398:405]*/, v[238:245] /*v[494:501]*/, v[114:121]
v_wmma_f32_16x16x32_bf16 v[106:113], v[150:157] /*v[406:413]*/, v[238:245] /*v[494:501]*/, v[106:113]
v_wmma_f32_16x16x32_bf16 v[98:105], v[158:165] /*v[414:421]*/, v[238:245] /*v[494:501]*/, v[98:105]
s_set_vgpr_msb 0x509
s_wait_dscnt 0x25
v_wmma_f32_16x16x32_bf16 v[90:97], v[134:141] /*v[390:397]*/, v[6:13] /*v[518:525]*/, v[90:97]
v_wmma_f32_16x16x32_bf16 v[82:89], v[142:149] /*v[398:405]*/, v[6:13] /*v[518:525]*/, v[82:89]
v_wmma_f32_16x16x32_bf16 v[74:81], v[150:157] /*v[406:413]*/, v[6:13] /*v[518:525]*/, v[74:81]
v_wmma_f32_16x16x32_bf16 v[66:73], v[158:165] /*v[414:421]*/, v[6:13] /*v[518:525]*/, v[66:73]
s_wait_dscnt 0x1b
v_wmma_f32_16x16x32_bf16 v[58:65], v[134:141] /*v[390:397]*/, v[46:53] /*v[558:565]*/, v[58:65]
v_wmma_f32_16x16x32_bf16 v[50:57], v[142:149] /*v[398:405]*/, v[46:53] /*v[558:565]*/, v[50:57]
v_wmma_f32_16x16x32_bf16 v[42:49], v[150:157] /*v[406:413]*/, v[46:53] /*v[558:565]*/, v[42:49]
v_wmma_f32_16x16x32_bf16 v[34:41], v[158:165] /*v[414:421]*/, v[46:53] /*v[558:565]*/, v[34:41]
s_wait_dscnt 0x14
v_wmma_f32_16x16x32_bf16 v[26:33], v[134:141] /*v[390:397]*/, v[62:69] /*v[574:581]*/, v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[142:149] /*v[398:405]*/, v[62:69] /*v[574:581]*/, v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[150:157] /*v[406:413]*/, v[62:69] /*v[574:581]*/, v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[158:165] /*v[414:421]*/, v[62:69] /*v[574:581]*/, v[2:9]
s_set_vgpr_msb 0x906
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[250:257], v[78:85] /*v[590:597]*/, v[190:197] /*v[446:453]*/, v[250:257]
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[242:249], v[86:93] /*v[598:605]*/, v[190:197] /*v[446:453]*/, v[242:249]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[234:241], v[94:101] /*v[606:613]*/, v[190:197] /*v[446:453]*/, v[234:241]
s_set_vgpr_msb 0x605
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[226:233], v[86:93] /*v[342:349]*/, v[190:197] /*v[446:453]*/, v[226:233]
s_set_vgpr_msb 0x506
v_wmma_f32_16x16x32_bf16 v[218:225], v[78:85] /*v[590:597]*/, v[206:213] /*v[462:469]*/, v[218:225]
v_wmma_f32_16x16x32_bf16 v[210:217], v[86:93] /*v[598:605]*/, v[206:213] /*v[462:469]*/, v[210:217]
v_wmma_f32_16x16x32_bf16 v[202:209], v[94:101] /*v[606:613]*/, v[206:213] /*v[462:469]*/, v[202:209]
s_set_vgpr_msb 0x605
v_wmma_f32_16x16x32_bf16 v[194:201], v[86:93] /*v[342:349]*/, v[206:213] /*v[462:469]*/, v[194:201]
s_set_vgpr_msb 0x506
v_wmma_f32_16x16x32_bf16 v[186:193], v[78:85] /*v[590:597]*/, v[222:229] /*v[478:485]*/, v[186:193]
v_wmma_f32_16x16x32_bf16 v[178:185], v[86:93] /*v[598:605]*/, v[222:229] /*v[478:485]*/, v[178:185]
v_wmma_f32_16x16x32_bf16 v[170:177], v[94:101] /*v[606:613]*/, v[222:229] /*v[478:485]*/, v[170:177]
s_set_vgpr_msb 0x605
v_wmma_f32_16x16x32_bf16 v[162:169], v[86:93] /*v[342:349]*/, v[222:229] /*v[478:485]*/, v[162:169]
s_set_vgpr_msb 0x506
v_wmma_f32_16x16x32_bf16 v[154:161], v[78:85] /*v[590:597]*/, v[246:253] /*v[502:509]*/, v[154:161]
v_wmma_f32_16x16x32_bf16 v[146:153], v[86:93] /*v[598:605]*/, v[246:253] /*v[502:509]*/, v[146:153]
v_wmma_f32_16x16x32_bf16 v[138:145], v[94:101] /*v[606:613]*/, v[246:253] /*v[502:509]*/, v[138:145]
s_set_vgpr_msb 0x605
v_wmma_f32_16x16x32_bf16 v[130:137], v[86:93] /*v[342:349]*/, v[246:253] /*v[502:509]*/, v[130:137]
s_set_vgpr_msb 0x50a
v_wmma_f32_16x16x32_bf16 v[122:129], v[78:85] /*v[590:597]*/, v[14:21] /*v[526:533]*/, v[122:129]
v_wmma_f32_16x16x32_bf16 v[114:121], v[86:93] /*v[598:605]*/, v[14:21] /*v[526:533]*/, v[114:121]
v_wmma_f32_16x16x32_bf16 v[106:113], v[94:101] /*v[606:613]*/, v[14:21] /*v[526:533]*/, v[106:113]
s_set_vgpr_msb 0xa09
v_wmma_f32_16x16x32_bf16 v[98:105], v[86:93] /*v[342:349]*/, v[14:21] /*v[526:533]*/, v[98:105]
s_set_vgpr_msb 0x90a
v_wmma_f32_16x16x32_bf16 v[90:97], v[78:85] /*v[590:597]*/, v[30:37] /*v[542:549]*/, v[90:97]
v_wmma_f32_16x16x32_bf16 v[82:89], v[86:93] /*v[598:605]*/, v[30:37] /*v[542:549]*/, v[82:89]
v_wmma_f32_16x16x32_bf16 v[74:81], v[94:101] /*v[606:613]*/, v[30:37] /*v[542:549]*/, v[74:81]
s_set_vgpr_msb 0xa09
v_wmma_f32_16x16x32_bf16 v[66:73], v[86:93] /*v[342:349]*/, v[30:37] /*v[542:549]*/, v[66:73]
s_set_vgpr_msb 0x90a
v_wmma_f32_16x16x32_bf16 v[58:65], v[78:85] /*v[590:597]*/, v[54:61] /*v[566:573]*/, v[58:65]
v_wmma_f32_16x16x32_bf16 v[50:57], v[86:93] /*v[598:605]*/, v[54:61] /*v[566:573]*/, v[50:57]
v_wmma_f32_16x16x32_bf16 v[42:49], v[94:101] /*v[606:613]*/, v[54:61] /*v[566:573]*/, v[42:49]
s_set_vgpr_msb 0xa09
v_wmma_f32_16x16x32_bf16 v[34:41], v[86:93] /*v[342:349]*/, v[54:61] /*v[566:573]*/, v[34:41]
s_set_vgpr_msb 0x90a
v_wmma_f32_16x16x32_bf16 v[26:33], v[78:85] /*v[590:597]*/, v[70:77] /*v[582:589]*/, v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[86:93] /*v[598:605]*/, v[70:77] /*v[582:589]*/, v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[94:101] /*v[606:613]*/, v[70:77] /*v[582:589]*/, v[10:17]
s_set_vgpr_msb 0xa09
v_wmma_f32_16x16x32_bf16 v[2:9], v[86:93] /*v[342:349]*/, v[70:77] /*v[582:589]*/, v[2:9]
s_set_vgpr_msb 0x905
v_wmma_f32_16x16x32_bf16 v[250:257], v[34:41] /*v[290:297]*/, v[198:205] /*v[454:461]*/, v[250:257]
v_wmma_f32_16x16x32_bf16 v[242:249], v[26:33] /*v[282:289]*/, v[198:205] /*v[454:461]*/, v[242:249]
v_wmma_f32_16x16x32_bf16 v[234:241], v[18:25] /*v[274:281]*/, v[198:205] /*v[454:461]*/, v[234:241]
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[226:233], v[10:17] /*v[266:273]*/, v[198:205] /*v[454:461]*/, v[226:233]
v_wmma_f32_16x16x32_bf16 v[218:225], v[34:41] /*v[290:297]*/, v[214:221] /*v[470:477]*/, v[218:225]
v_wmma_f32_16x16x32_bf16 v[210:217], v[26:33] /*v[282:289]*/, v[214:221] /*v[470:477]*/, v[210:217]
v_wmma_f32_16x16x32_bf16 v[202:209], v[18:25] /*v[274:281]*/, v[214:221] /*v[470:477]*/, v[202:209]
v_wmma_f32_16x16x32_bf16 v[194:201], v[10:17] /*v[266:273]*/, v[214:221] /*v[470:477]*/, v[194:201]
v_wmma_f32_16x16x32_bf16 v[186:193], v[34:41] /*v[290:297]*/, v[230:237] /*v[486:493]*/, v[186:193]
v_wmma_f32_16x16x32_bf16 v[178:185], v[26:33] /*v[282:289]*/, v[230:237] /*v[486:493]*/, v[178:185]
v_wmma_f32_16x16x32_bf16 v[170:177], v[18:25] /*v[274:281]*/, v[230:237] /*v[486:493]*/, v[170:177]
v_wmma_f32_16x16x32_bf16 v[162:169], v[10:17] /*v[266:273]*/, v[230:237] /*v[486:493]*/, v[162:169]
v_wmma_f32_16x16x32_bf16 v[154:161], v[34:41] /*v[290:297]*/, v[254:261] /*v[510:517]*/, v[154:161]
v_wmma_f32_16x16x32_bf16 v[146:153], v[26:33] /*v[282:289]*/, v[254:261] /*v[510:517]*/, v[146:153]
v_wmma_f32_16x16x32_bf16 v[138:145], v[18:25] /*v[274:281]*/, v[254:261] /*v[510:517]*/, v[138:145]
v_wmma_f32_16x16x32_bf16 v[130:137], v[10:17] /*v[266:273]*/, v[254:261] /*v[510:517]*/, v[130:137]
s_set_vgpr_msb 0x509
v_wmma_f32_16x16x32_bf16 v[122:129], v[34:41] /*v[290:297]*/, v[22:29] /*v[534:541]*/, v[122:129]
v_wmma_f32_16x16x32_bf16 v[114:121], v[26:33] /*v[282:289]*/, v[22:29] /*v[534:541]*/, v[114:121]
v_wmma_f32_16x16x32_bf16 v[106:113], v[18:25] /*v[274:281]*/, v[22:29] /*v[534:541]*/, v[106:113]
v_wmma_f32_16x16x32_bf16 v[98:105], v[10:17] /*v[266:273]*/, v[22:29] /*v[534:541]*/, v[98:105]
v_wmma_f32_16x16x32_bf16 v[90:97], v[34:41] /*v[290:297]*/, v[38:45] /*v[550:557]*/, v[90:97]
v_wmma_f32_16x16x32_bf16 v[82:89], v[26:33] /*v[282:289]*/, v[38:45] /*v[550:557]*/, v[82:89]
v_wmma_f32_16x16x32_bf16 v[74:81], v[18:25] /*v[274:281]*/, v[38:45] /*v[550:557]*/, v[74:81]
v_wmma_f32_16x16x32_bf16 v[66:73], v[10:17] /*v[266:273]*/, v[38:45] /*v[550:557]*/, v[66:73]
s_set_vgpr_msb 0x905
v_wmma_f32_16x16x32_bf16 v[58:65], v[34:41] /*v[290:297]*/, v[42:49] /*v[298:305]*/, v[58:65]
v_wmma_f32_16x16x32_bf16 v[50:57], v[26:33] /*v[282:289]*/, v[42:49] /*v[298:305]*/, v[50:57]
v_wmma_f32_16x16x32_bf16 v[42:49], v[18:25] /*v[274:281]*/, v[42:49] /*v[298:305]*/, v[42:49]
v_wmma_f32_16x16x32_bf16 v[34:41], v[10:17] /*v[266:273]*/, v[42:49] /*v[298:305]*/, v[34:41]
v_wmma_f32_16x16x32_bf16 v[26:33], v[34:41] /*v[290:297]*/, v[2:9] /*v[258:265]*/, v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[26:33] /*v[282:289]*/, v[2:9] /*v[258:265]*/, v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[18:25] /*v[274:281]*/, v[2:9] /*v[258:265]*/, v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17] /*v[266:273]*/, v[2:9] /*v[258:265]*/, v[2:9]
s_set_vgpr_msb 0x500
s_cbranch_scc1 .Lp0103_gluon_band_bb0_5
s_not_b32 s1, s42
s_mov_b32 s19, s5
s_lshl_b32 s1, s1, 14
v_nop
v_nop
v_nop
v_nop
s_set_vgpr_msb 0x41
v_mov_b32_e32 v2 /*v258*/, v50 /*v306*/
s_and_b32 s13, s1, 0x4000
s_set_vgpr_msb 0x4100
s_branch .Lp0103_gluon_band_bb0_8
.Lp0103_gluon_band_bb0_7:
v_mov_b32_e32 v9, 0
s_movk_i32 s13, 0x4000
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
v_dual_mov_b32 v122, v9 :: v_dual_mov_b32 v137, v9
v_dual_mov_b32 v136, v9 :: v_dual_mov_b32 v135, v9
v_dual_mov_b32 v134, v9 :: v_dual_mov_b32 v133, v9
v_dual_mov_b32 v132, v9 :: v_dual_mov_b32 v131, v9
v_dual_mov_b32 v130, v9 :: v_dual_mov_b32 v145, v9
v_dual_mov_b32 v144, v9 :: v_dual_mov_b32 v143, v9
v_dual_mov_b32 v142, v9 :: v_dual_mov_b32 v141, v9
v_dual_mov_b32 v140, v9 :: v_dual_mov_b32 v139, v9
v_dual_mov_b32 v138, v9 :: v_dual_mov_b32 v153, v9
v_dual_mov_b32 v152, v9 :: v_dual_mov_b32 v151, v9
v_dual_mov_b32 v150, v9 :: v_dual_mov_b32 v149, v9
v_dual_mov_b32 v148, v9 :: v_dual_mov_b32 v147, v9
v_dual_mov_b32 v146, v9 :: v_dual_mov_b32 v161, v9
v_dual_mov_b32 v160, v9 :: v_dual_mov_b32 v159, v9
v_dual_mov_b32 v158, v9 :: v_dual_mov_b32 v157, v9
v_dual_mov_b32 v156, v9 :: v_dual_mov_b32 v155, v9
v_dual_mov_b32 v154, v9 :: v_dual_mov_b32 v169, v9
v_dual_mov_b32 v168, v9 :: v_dual_mov_b32 v167, v9
v_dual_mov_b32 v166, v9 :: v_dual_mov_b32 v165, v9
v_dual_mov_b32 v164, v9 :: v_dual_mov_b32 v163, v9
v_dual_mov_b32 v162, v9 :: v_dual_mov_b32 v177, v9
v_dual_mov_b32 v176, v9 :: v_dual_mov_b32 v175, v9
v_dual_mov_b32 v174, v9 :: v_dual_mov_b32 v173, v9
v_dual_mov_b32 v172, v9 :: v_dual_mov_b32 v171, v9
v_dual_mov_b32 v170, v9 :: v_dual_mov_b32 v185, v9
v_dual_mov_b32 v184, v9 :: v_dual_mov_b32 v183, v9
v_dual_mov_b32 v182, v9 :: v_dual_mov_b32 v181, v9
v_dual_mov_b32 v180, v9 :: v_dual_mov_b32 v179, v9
v_dual_mov_b32 v178, v9 :: v_dual_mov_b32 v193, v9
v_dual_mov_b32 v192, v9 :: v_dual_mov_b32 v191, v9
v_dual_mov_b32 v190, v9 :: v_dual_mov_b32 v189, v9
v_dual_mov_b32 v188, v9 :: v_dual_mov_b32 v187, v9
v_dual_mov_b32 v186, v9 :: v_dual_mov_b32 v201, v9
v_dual_mov_b32 v200, v9 :: v_dual_mov_b32 v199, v9
v_dual_mov_b32 v198, v9 :: v_dual_mov_b32 v197, v9
v_dual_mov_b32 v196, v9 :: v_dual_mov_b32 v195, v9
v_dual_mov_b32 v194, v9 :: v_dual_mov_b32 v209, v9
v_dual_mov_b32 v208, v9 :: v_dual_mov_b32 v207, v9
v_dual_mov_b32 v206, v9 :: v_dual_mov_b32 v205, v9
v_dual_mov_b32 v204, v9 :: v_dual_mov_b32 v203, v9
v_dual_mov_b32 v202, v9 :: v_dual_mov_b32 v217, v9
v_dual_mov_b32 v216, v9 :: v_dual_mov_b32 v215, v9
v_dual_mov_b32 v214, v9 :: v_dual_mov_b32 v213, v9
v_dual_mov_b32 v212, v9 :: v_dual_mov_b32 v211, v9
v_dual_mov_b32 v210, v9 :: v_dual_mov_b32 v225, v9
v_dual_mov_b32 v224, v9 :: v_dual_mov_b32 v223, v9
v_dual_mov_b32 v222, v9 :: v_dual_mov_b32 v221, v9
v_dual_mov_b32 v220, v9 :: v_dual_mov_b32 v219, v9
v_dual_mov_b32 v218, v9 :: v_dual_mov_b32 v233, v9
v_dual_mov_b32 v232, v9 :: v_dual_mov_b32 v231, v9
v_dual_mov_b32 v230, v9 :: v_dual_mov_b32 v229, v9
v_dual_mov_b32 v228, v9 :: v_dual_mov_b32 v227, v9
v_dual_mov_b32 v226, v9 :: v_dual_mov_b32 v241, v9
v_dual_mov_b32 v240, v9 :: v_dual_mov_b32 v239, v9
v_dual_mov_b32 v238, v9 :: v_dual_mov_b32 v237, v9
v_dual_mov_b32 v236, v9 :: v_dual_mov_b32 v235, v9
v_dual_mov_b32 v234, v9 :: v_dual_mov_b32 v249, v9
v_dual_mov_b32 v248, v9 :: v_dual_mov_b32 v247, v9
v_dual_mov_b32 v246, v9 :: v_dual_mov_b32 v245, v9
v_dual_mov_b32 v244, v9 :: v_dual_mov_b32 v243, v9
v_mov_b32_e32 v242, v9
s_set_vgpr_msb 64
v_dual_mov_b32 v1 /*v257*/, v9 :: v_dual_mov_b32 v0 /*v256*/, v9
s_set_vgpr_msb 0x4000
v_dual_mov_b32 v255, v9 :: v_dual_mov_b32 v254, v9
v_dual_mov_b32 v253, v9 :: v_dual_mov_b32 v252, v9
v_dual_mov_b32 v251, v9 :: v_dual_mov_b32 v250, v9
.Lp0103_gluon_band_bb0_8:
s_barrier_signal -1
v_and_b32_e32 v0, 15, v0
s_lshl_b32 s14, s0, 7
s_lshr_b32 s15, s13, 4
s_mov_b32 s43, 0
s_add_nc_u64 s[22:23], s[2:3], s[40:41]
s_set_vgpr_msb 0x50
v_mul_lo_u32 v98 /*v354*/, s34, v0
v_dual_lshlrev_b32 v3 /*v259*/, 8, v0 :: v_dual_bitop2_b32 v66 /*v322*/, s44, v0 bitop3:0x54
s_delay_alu instid0(VALU_DEP_2)
v_mad_u32 v99 /*v355*/, s34, 48, v98 /*v354*/
v_mad_u32 v100 /*v356*/, 0x50, s34, v98 /*v354*/
v_mad_u32 v101 /*v357*/, 0x60, s34, v98 /*v354*/
v_mad_u32 v102 /*v358*/, 0x70, s34, v98 /*v354*/
s_set_vgpr_msb 0x5045
v_or_b32_e32 v67 /*v323*/, v3 /*v259*/, v2 /*v258*/
s_set_vgpr_msb 0x4504
v_or_b32_e32 v1, v1, v3 /*v259*/
v_cmp_gt_i32_e64 s12, s8, v66 /*v322*/
s_set_vgpr_msb 0x444
v_or_b32_e32 v82 /*v338*/, 16, v66 /*v322*/
v_or_b32_e32 v83 /*v339*/, 32, v66 /*v322*/
s_set_vgpr_msb 0x4410
v_lshl_add_u32 v0, v0, 4, v67 /*v323*/
s_set_vgpr_msb 0x1040
v_lshrrev_b32_e32 v84 /*v340*/, 4, v1
s_set_vgpr_msb 0x4054
v_or_b32_e32 v85 /*v341*/, 48, v66 /*v322*/
v_or_b32_e32 v86 /*v342*/, 64, v66 /*v322*/
v_or_b32_e32 v87 /*v343*/, 0x50, v66 /*v322*/
v_or_b32_e32 v88 /*v344*/, 0x60, v66 /*v322*/
v_and_b32_e32 v84 /*v340*/, 0x1f0, v84 /*v340*/
v_or_b32_e32 v89 /*v345*/, 0x70, v66 /*v322*/
v_lshl_add_u32 v103 /*v359*/, s34, 4, v98 /*v354*/
v_lshl_add_u32 v104 /*v360*/, s34, 5, v98 /*v354*/
v_lshl_add_u32 v105 /*v361*/, s34, 6, v98 /*v354*/
s_set_vgpr_msb 0x5401
v_add_nc_u32_e32 v1, v84 /*v340*/, v1
v_cmp_lt_i32_e64 s5, v82 /*v338*/, s8
v_cmp_lt_i32_e64 s4, v83 /*v339*/, s8
v_cmp_lt_i32_e64 s3, v85 /*v341*/, s8
v_cmp_lt_i32_e64 s2, v86 /*v342*/, s8
v_cmp_lt_i32_e64 s1, v87 /*v343*/, s8
v_cmp_lt_i32_e64 s0, v88 /*v344*/, s8
s_set_vgpr_msb 0x104
v_cmp_gt_i32_e32 vcc_lo, s8, v89 /*v345*/
s_barrier_wait -1
s_mov_b32 s20, 1
s_mov_b32 s40, 64
s_mov_b32 s36, 0x7510000
s_mov_b32 s41, s17
s_mov_b32 s42, s18
s_sub_co_i32 s8, s10, s14
s_or_b32 s15, s15, s13
s_add_co_i32 s10, s8, 0x80
s_lshl1_add_u32 s8, s15, 0
s_max_i32 s48, s10, 0
s_lshl1_add_u32 s21, s47, s8
s_lshr_b64 s[14:15], s[48:49], 16
s_lshl_b32 s37, s48, 16
s_and_b32 s8, s14, 0x7fff
s_lshr_b32 s13, s14, 16
s_lshr_b64 s[14:15], s[10:11], 16
s_or_b32 s13, s13, s45
s_and_b32 s10, s10, 0xffff
s_sub_co_i32 s11, s13, s35
s_lshr_b32 s13, s14, 16
s_max_i32 s11, s11, 0
s_lshl_b32 s14, s14, 16
s_lshl_b32 s15, s11, 16
s_lshr_b32 s11, s11, 16
s_or_b32 s38, s15, s8
s_or_b32 s39, s11, 0x800000
s_or_b32 s13, s13, s28
s_wait_tensorcnt 0xa
tensor_load_to_lds s[20:23], s[36:43]
s_or_b32 s14, s14, s10
s_max_i32 s11, s13, 0
s_max_i32 s10, s14, 0
s_and_b32 s8, s11, 0x7fff0000
s_lshr_b64 s[14:15], s[10:11], 16
s_add_co_i32 s21, s21, 0x10ff0
s_and_b32 s11, s14, 0x7fff
s_lshr_b32 s13, s14, 16
s_lshl_b32 s37, s10, 16
s_or_b32 s13, s13, s8
s_add_nc_u64 s[22:23], s[30:31], s[50:51]
s_sub_co_i32 s8, s13, s35
s_mov_b32 s41, s25
s_max_i32 s8, s8, 0
s_mov_b32 s42, s26
s_lshl_b32 s10, s8, 16
s_lshr_b32 s8, s8, 16
s_or_b32 s38, s10, s11
s_or_b32 s39, s8, 0x800000
s_bitcmp1_b32 s19, 0
s_wait_tensorcnt 0xa
tensor_load_to_lds s[20:23], s[36:43]
s_wait_tensorcnt 0x2
s_barrier_signal -1
s_cselect_b32 s8, 0x8800, 0
s_lshl_b32 s10, s33, 5
s_set_vgpr_msb 0x450
v_add_nc_u32_e32 v114 /*v370*/, s8, v0
v_add3_u32 v115 /*v371*/, s8, v1, 0x10ff0
v_and_or_b32 v116 /*v372*/, s10, 32, v2 /*v258*/
s_set_vgpr_msb 0x5045
s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)
v_lshrrev_b32_e32 v116 /*v372*/, 1, v116 /*v372*/
s_not_b32 s14, s19
v_or_b32_e32 v117 /*v373*/, s46, v116 /*v372*/
v_add_lshl_u32 v118 /*v374*/, v98 /*v354*/, v116 /*v372*/, 1
v_or_b32_e32 v119 /*v375*/, 32, v116 /*v372*/
v_or_b32_e32 v120 /*v376*/, 64, v116 /*v372*/
v_or_b32_e32 v121 /*v377*/, 0x60, v116 /*v372*/
v_cmp_gt_i32_e64 s13, s9, v117 /*v373*/
v_add_lshl_u32 v117 /*v373*/, v103 /*v359*/, v116 /*v372*/, 1
v_add_lshl_u32 v122 /*v378*/, v104 /*v360*/, v116 /*v372*/, 1
v_add_lshl_u32 v123 /*v379*/, v99 /*v355*/, v116 /*v372*/, 1
v_add_lshl_u32 v124 /*v380*/, v105 /*v361*/, v116 /*v372*/, 1
v_add_lshl_u32 v125 /*v381*/, v100 /*v356*/, v116 /*v372*/, 1
v_add_lshl_u32 v126 /*v382*/, v101 /*v357*/, v116 /*v372*/, 1
v_add_lshl_u32 v116 /*v372*/, v102 /*v358*/, v116 /*v372*/, 1
v_or_b32_e32 v127 /*v383*/, s46, v119 /*v375*/
v_or_b32_e32 v128 /*v384*/, s46, v120 /*v376*/
v_or_b32_e32 v129 /*v385*/, s46, v121 /*v377*/
v_add_lshl_u32 v130 /*v386*/, v98 /*v354*/, v119 /*v375*/, 1
v_add_lshl_u32 v131 /*v387*/, v98 /*v354*/, v120 /*v376*/, 1
v_cmp_gt_i32_e64 s11, s9, v127 /*v383*/
v_cmp_gt_i32_e64 s10, s9, v128 /*v384*/
v_cmp_gt_i32_e64 s8, s9, v129 /*v385*/
v_add_lshl_u32 v98 /*v354*/, v98 /*v354*/, v121 /*v377*/, 1
v_add_lshl_u32 v127 /*v383*/, v103 /*v359*/, v119 /*v375*/, 1
v_add_lshl_u32 v128 /*v384*/, v103 /*v359*/, v120 /*v376*/, 1
v_add_lshl_u32 v103 /*v359*/, v103 /*v359*/, v121 /*v377*/, 1
v_add_lshl_u32 v129 /*v385*/, v104 /*v360*/, v119 /*v375*/, 1
v_add_lshl_u32 v132 /*v388*/, v104 /*v360*/, v120 /*v376*/, 1
v_add_lshl_u32 v104 /*v360*/, v104 /*v360*/, v121 /*v377*/, 1
v_add_lshl_u32 v133 /*v389*/, v99 /*v355*/, v119 /*v375*/, 1
v_add_lshl_u32 v134 /*v390*/, v99 /*v355*/, v120 /*v376*/, 1
v_add_lshl_u32 v99 /*v355*/, v99 /*v355*/, v121 /*v377*/, 1
v_add_lshl_u32 v135 /*v391*/, v105 /*v361*/, v119 /*v375*/, 1
v_add_lshl_u32 v136 /*v392*/, v105 /*v361*/, v120 /*v376*/, 1
v_add_lshl_u32 v105 /*v361*/, v105 /*v361*/, v121 /*v377*/, 1
v_add_lshl_u32 v137 /*v393*/, v100 /*v356*/, v119 /*v375*/, 1
v_add_lshl_u32 v146 /*v402*/, v100 /*v356*/, v120 /*v376*/, 1
v_add_lshl_u32 v100 /*v356*/, v100 /*v356*/, v121 /*v377*/, 1
s_barrier_wait -1
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[2:5] /*v[258:261]*/, v114 /*v370*/
ds_load_b128 v[6:9] /*v[262:265]*/, v114 /*v370*/ offset:32
ds_load_b128 v[10:13] /*v[266:269]*/, v115 /*v371*/
ds_load_b128 v[14:17] /*v[270:273]*/, v115 /*v371*/ offset:32
ds_load_b128 v[18:21] /*v[274:277]*/, v115 /*v371*/ offset:8704
ds_load_b128 v[22:25] /*v[278:281]*/, v115 /*v371*/ offset:8736
ds_load_b128 v[26:29] /*v[282:285]*/, v115 /*v371*/ offset:17408
ds_load_b128 v[30:33] /*v[286:289]*/, v115 /*v371*/ offset:17440
ds_load_b128 v[34:37] /*v[290:293]*/, v115 /*v371*/ offset:26112
ds_load_b128 v[38:41] /*v[294:297]*/, v115 /*v371*/ offset:26144
ds_load_b128 v[42:45] /*v[298:301]*/, v114 /*v370*/ offset:4352
ds_load_b128 v[46:49] /*v[302:305]*/, v114 /*v370*/ offset:4384
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[50:53] /*v[306:309]*/, v114 /*v370*/ offset:8704
ds_load_b128 v[54:57] /*v[310:313]*/, v114 /*v370*/ offset:8736
ds_load_b128 v[58:61] /*v[314:317]*/, v114 /*v370*/ offset:13056
ds_load_b128 v[62:65] /*v[318:321]*/, v114 /*v370*/ offset:13088
v_add_lshl_u32 v147 /*v403*/, v101 /*v357*/, v119 /*v375*/, 1
v_add_lshl_u32 v148 /*v404*/, v101 /*v357*/, v120 /*v376*/, 1
v_add_lshl_u32 v101 /*v357*/, v101 /*v357*/, v121 /*v377*/, 1
v_add_lshl_u32 v119 /*v375*/, v102 /*v358*/, v119 /*v375*/, 1
v_add_lshl_u32 v149 /*v405*/, v102 /*v358*/, v120 /*v376*/, 1
v_add_lshl_u32 v150 /*v406*/, v102 /*v358*/, v121 /*v377*/, 1
s_and_b32 s9, s12, s13
s_lshl_b32 s14, s14, 14
s_set_vgpr_msb 0x4584
v_cndmask_b32_e64 v171 /*v683*/, 0x80000000, v118 /*v374*/, s9
s_and_b32 s9, s12, s11
s_and_b32 s14, s14, 0x4000
s_set_vgpr_msb 0x84c4
v_cndmask_b32_e64 v76 /*v844*/, 0x80000000, v130 /*v386*/, s9
s_and_b32 s9, s12, s10
s_lshr_b32 s15, s14, 4
v_cndmask_b32_e64 v77 /*v845*/, 0x80000000, v131 /*v387*/, s9
s_and_b32 s9, s12, s8
s_or_b32 s15, s15, s14
v_cndmask_b32_e64 v78 /*v846*/, 0x80000000, v98 /*v354*/, s9
s_set_vgpr_msb 0xc441
ds_load_b128 v[66:69] /*v[322:325]*/, v114 /*v370*/ offset:17408
ds_load_b128 v[70:73] /*v[326:329]*/, v114 /*v370*/ offset:17440
ds_load_b128 v[74:77] /*v[330:333]*/, v114 /*v370*/ offset:21760
ds_load_b128 v[78:81] /*v[334:337]*/, v114 /*v370*/ offset:21792
s_set_vgpr_msb 0x4105
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[250:257], v[10:17] /*v[266:273]*/, v[2:9] /*v[258:265]*/, v[250:257]
s_lshl1_add_u32 s9, s15, 0
s_mov_b32 s42, 0xffffff
s_ashr_i32 s45, s44, 31
s_set_vgpr_msb 0x580
v_add_nc_u32_e32 v90 /*v602*/, s9, v0
s_set_vgpr_msb 0x80c0
v_add3_u32 v79 /*v847*/, s9, v1, 0x10ff0
s_set_vgpr_msb 0xc005
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[242:249], v[18:25] /*v[274:281]*/, v[2:9] /*v[258:265]*/, v[242:249]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[234:241], v[26:33] /*v[282:289]*/, v[2:9] /*v[258:265]*/, v[234:241]
s_and_b32 s9, s5, s13
s_ashr_i32 s35, s34, 31
s_set_vgpr_msb 0x5c4
v_cndmask_b32_e64 v80 /*v848*/, 0x80000000, v117 /*v373*/, s9
s_set_vgpr_msb 0xc405
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[226:233], v[34:41] /*v[290:297]*/, v[2:9] /*v[258:265]*/, v[226:233]
s_wait_alu depctr_va_vdst(6)
s_set_vgpr_msb 0x541
ds_load_b128 v[82:85] /*v[338:341]*/, v114 /*v370*/ offset:26112
ds_load_b128 v[86:89] /*v[342:345]*/, v114 /*v370*/ offset:26144
ds_load_b128 v[90:93] /*v[346:349]*/, v114 /*v370*/ offset:30464
ds_load_b128 v[94:97] /*v[350:353]*/, v114 /*v370*/ offset:30496
s_and_b32 s9, s4, s13
s_ashr_i32 s47, s46, 31
ds_load_b128 v[106:109] /*v[362:365]*/, v114 /*v370*/ offset:64
s_set_vgpr_msb 0x4105
s_wait_dscnt 0xd
v_wmma_f32_16x16x32_bf16 v[218:225], v[10:17] /*v[266:273]*/, v[42:49] /*v[298:305]*/, v[218:225]
s_mul_u64 s[14:15], s[44:45], s[34:35]
s_set_vgpr_msb 0x5c4
v_cndmask_b32_e64 v81 /*v849*/, 0x80000000, v122 /*v378*/, s9
s_set_vgpr_msb 0xc441
ds_load_b128 v[110:113] /*v[366:369]*/, v114 /*v370*/ offset:96
ds_load_b128 v[234:237] /*v[490:493]*/, v115 /*v371*/ offset:64
ds_load_b128 v[238:241] /*v[494:497]*/, v115 /*v371*/ offset:96
ds_load_b128 v[250:253] /*v[506:509]*/, v115 /*v371*/ offset:8768
ds_load_b128 v[254:257] /*v[510:513]*/, v115 /*v371*/ offset:8800
s_set_vgpr_msb 0x4105
v_wmma_f32_16x16x32_bf16 v[210:217], v[18:25] /*v[274:281]*/, v[42:49] /*v[298:305]*/, v[210:217]
s_set_vgpr_msb 0x581
ds_load_b128 v[2:5] /*v[514:517]*/, v115 /*v371*/ offset:17472
s_and_b32 s9, s3, s13
ds_load_b128 v[6:9] /*v[518:521]*/, v115 /*v371*/ offset:17504
s_lshl_b64 s[16:17], s[46:47], 1
s_set_vgpr_msb 0x81c4
v_cndmask_b32_e64 v82 /*v850*/, 0x80000000, v123 /*v379*/, s9
s_set_vgpr_msb 0xc405
v_wmma_f32_16x16x32_bf16 v[202:209], v[26:33] /*v[282:289]*/, v[42:49] /*v[298:305]*/, v[202:209]
s_and_b32 s9, s2, s13
v_wmma_f32_16x16x32_bf16 v[194:201], v[34:41] /*v[290:297]*/, v[42:49] /*v[298:305]*/, v[194:201]
s_lshl_b64 s[14:15], s[14:15], 1
s_set_vgpr_msb 0x5c4
v_cndmask_b32_e64 v83 /*v851*/, 0x80000000, v124 /*v380*/, s9
s_set_vgpr_msb 0xc481
ds_load_b128 v[26:29] /*v[538:541]*/, v115 /*v371*/ offset:26176
ds_load_b128 v[30:33] /*v[542:545]*/, v115 /*v371*/ offset:26208
s_set_vgpr_msb 0x8141
ds_load_b128 v[138:141] /*v[394:397]*/, v114 /*v370*/ offset:4416
ds_load_b128 v[142:145] /*v[398:401]*/, v114 /*v370*/ offset:4448
s_set_vgpr_msb 0x4105
s_wait_dscnt 0x16
v_wmma_f32_16x16x32_bf16 v[186:193], v[10:17] /*v[266:273]*/, v[50:57] /*v[306:313]*/, v[186:193]
s_and_b32 s9, s1, s13
s_add_nc_u64 s[14:15], s[6:7], s[14:15]
s_and_b32 s6, s0, s13
s_set_vgpr_msb 0x584
v_cndmask_b32_e64 v167 /*v679*/, 0x80000000, v125 /*v381*/, s9
v_cndmask_b32_e64 v165 /*v677*/, 0x80000000, v126 /*v382*/, s6
s_set_vgpr_msb 0x8405
v_wmma_f32_16x16x32_bf16 v[178:185], v[18:25] /*v[274:281]*/, v[50:57] /*v[306:313]*/, v[178:185]
v_wmma_f32_16x16x32_bf16 v[170:177], v[26:33] /*v[282:289]*/, v[50:57] /*v[306:313]*/, v[170:177]
s_and_b32 s6, vcc_lo, s13
s_add_nc_u64 s[12:13], s[14:15], s[16:17]
v_cndmask_b32_e64 v0, 0x80000000, v116 /*v372*/, s6
s_set_vgpr_msb 0x541
ds_load_b128 v[178:181] /*v[434:437]*/, v114 /*v370*/ offset:8768
ds_load_b128 v[182:185] /*v[438:441]*/, v114 /*v370*/ offset:8800
s_set_vgpr_msb 0x4105
v_wmma_f32_16x16x32_bf16 v[162:169], v[34:41] /*v[290:297]*/, v[50:57] /*v[306:313]*/, v[162:169]
s_set_vgpr_msb 0x541
ds_load_b128 v[210:213] /*v[466:469]*/, v114 /*v370*/ offset:13120
ds_load_b128 v[214:217] /*v[470:473]*/, v114 /*v370*/ offset:13152
s_set_vgpr_msb 0x4181
ds_load_b128 v[172:175] /*v[684:687]*/, v114 /*v370*/ offset:128
s_and_b32 s6, s5, s11
s_or_b64 s[40:41], s[12:13], 0xfc00000000000000
s_set_vgpr_msb 0x81c4
v_cndmask_b32_e64 v84 /*v852*/, 0x80000000, v127 /*v383*/, s6
s_set_vgpr_msb 0xc481
ds_load_b128 v[176:179] /*v[688:691]*/, v114 /*v370*/ offset:160
s_set_vgpr_msb 0x8105
s_wait_dscnt 0x1a
v_wmma_f32_16x16x32_bf16 v[154:161], v[10:17] /*v[266:273]*/, v[58:65] /*v[314:321]*/, v[154:161]
s_set_vgpr_msb 0x581
ds_load_b128 v[180:183] /*v[692:695]*/, v114 /*v370*/ offset:192
ds_load_b128 v[184:187] /*v[696:699]*/, v114 /*v370*/ offset:224
ds_load_b128 v[188:191] /*v[700:703]*/, v114 /*v370*/ offset:4480
ds_load_b128 v[192:195] /*v[704:707]*/, v114 /*v370*/ offset:4512
ds_load_b128 v[196:199] /*v[708:711]*/, v114 /*v370*/ offset:4544
s_and_b32 s6, s5, s10
s_set_vgpr_msb 0x8105
v_wmma_f32_16x16x32_bf16 v[146:153], v[18:25] /*v[274:281]*/, v[58:65] /*v[314:321]*/, v[146:153]
s_and_b32 s5, s5, s8
s_set_vgpr_msb 0x5c4
v_cndmask_b32_e64 v85 /*v853*/, 0x80000000, v128 /*v384*/, s6
v_cndmask_b32_e64 v86 /*v854*/, 0x80000000, v103 /*v359*/, s5
s_set_vgpr_msb 0xc481
ds_load_b128 v[200:203] /*v[712:715]*/, v114 /*v370*/ offset:4576
s_set_vgpr_msb 0x8105
v_wmma_f32_16x16x32_bf16 v[138:145], v[26:33] /*v[282:289]*/, v[58:65] /*v[314:321]*/, v[138:145]
s_and_b32 s5, s4, s11
s_and_b32 s6, s4, s10
s_set_vgpr_msb 0x5c4
v_cndmask_b32_e64 v87 /*v855*/, 0x80000000, v129 /*v385*/, s5
s_set_vgpr_msb 0xc481
ds_load_b128 v[204:207] /*v[716:719]*/, v114 /*v370*/ offset:8832
s_set_vgpr_msb 0x8105
v_wmma_f32_16x16x32_bf16 v[130:137], v[34:41] /*v[290:297]*/, v[58:65] /*v[314:321]*/, v[130:137]
s_set_vgpr_msb 0x5c4
v_cndmask_b32_e64 v88 /*v856*/, 0x80000000, v132 /*v388*/, s6
s_set_vgpr_msb 0xc441
ds_load_b128 v[218:221] /*v[474:477]*/, v114 /*v370*/ offset:17472
ds_load_b128 v[222:225] /*v[478:481]*/, v114 /*v370*/ offset:17504
s_set_vgpr_msb 0x4181
ds_load_b128 v[208:211] /*v[720:723]*/, v114 /*v370*/ offset:8864
s_set_vgpr_msb 0x8105
s_wait_dscnt 0x22
v_wmma_f32_16x16x32_bf16 v[122:129], v[10:17] /*v[266:273]*/, v[66:73] /*v[322:329]*/, v[122:129]
s_and_b32 s4, s4, s8
s_and_b32 s5, s3, s11
s_and_b32 s6, s3, s10
s_set_vgpr_msb 0x5c4
v_cndmask_b32_e64 v89 /*v857*/, 0x80000000, v104 /*v360*/, s4
v_cndmask_b32_e64 v90 /*v858*/, 0x80000000, v133 /*v389*/, s5
s_set_vgpr_msb 0xc405
v_wmma_f32_16x16x32_bf16 v[114:121], v[18:25] /*v[274:281]*/, v[66:73] /*v[322:329]*/, v[114:121]
s_set_vgpr_msb 0x5c4
v_cndmask_b32_e64 v91 /*v859*/, 0x80000000, v134 /*v390*/, s6
s_set_vgpr_msb 0xc405
v_wmma_f32_16x16x32_bf16 v[106:113], v[26:33] /*v[282:289]*/, v[66:73] /*v[322:329]*/, v[106:113]
s_set_vgpr_msb 0x581
ds_load_b128 v[212:215] /*v[724:727]*/, v114 /*v370*/ offset:8896
s_and_b32 s3, s3, s8
ds_load_b128 v[216:219] /*v[728:731]*/, v114 /*v370*/ offset:8928
s_and_b32 s4, s2, s11
s_set_vgpr_msb 0x81c4
v_cndmask_b32_e64 v92 /*v860*/, 0x80000000, v99 /*v355*/, s3
s_set_vgpr_msb 0xc481
ds_load_b128 v[220:223] /*v[732:735]*/, v114 /*v370*/ offset:13184
s_set_vgpr_msb 0x8105
v_wmma_f32_16x16x32_bf16 v[98:105], v[34:41] /*v[290:297]*/, v[66:73] /*v[322:329]*/, v[98:105]
s_set_vgpr_msb 0x5c4
v_cndmask_b32_e64 v93 /*v861*/, 0x80000000, v135 /*v391*/, s4
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0xc441
ds_load_b128 v[42:45] /*v[298:301]*/, v114 /*v370*/ offset:21824
ds_load_b128 v[46:49] /*v[302:305]*/, v114 /*v370*/ offset:21856
s_set_vgpr_msb 0x4181
ds_load_b128 v[224:227] /*v[736:739]*/, v114 /*v370*/ offset:13216
ds_load_b128 v[228:231] /*v[740:743]*/, v114 /*v370*/ offset:13248
ds_load_b128 v[232:235] /*v[744:747]*/, v114 /*v370*/ offset:13280
s_set_vgpr_msb 0x8105
s_wait_dscnt 0x28
v_wmma_f32_16x16x32_bf16 v[90:97], v[10:17] /*v[266:273]*/, v[74:81] /*v[330:337]*/, v[90:97]
s_set_vgpr_msb 0x581
ds_load_b128 v[236:239] /*v[748:751]*/, v114 /*v370*/ offset:17536
s_and_b32 s3, s2, s10
ds_load_b128 v[240:243] /*v[752:755]*/, v114 /*v370*/ offset:17568
s_and_b32 s2, s2, s8
s_set_vgpr_msb 0x81c4
v_cndmask_b32_e64 v94 /*v862*/, 0x80000000, v136 /*v392*/, s3
s_set_vgpr_msb 0xc481
ds_load_b128 v[244:247] /*v[756:759]*/, v114 /*v370*/ offset:17600
s_set_vgpr_msb 0x8105
v_wmma_f32_16x16x32_bf16 v[82:89], v[18:25] /*v[274:281]*/, v[74:81] /*v[330:337]*/, v[82:89]
s_set_vgpr_msb 0x5c4
v_cndmask_b32_e64 v95 /*v863*/, 0x80000000, v105 /*v361*/, s2
s_set_vgpr_msb 0xc481
ds_load_b128 v[248:251] /*v[760:763]*/, v114 /*v370*/ offset:17632
s_set_vgpr_msb 0x8105
v_wmma_f32_16x16x32_bf16 v[74:81], v[26:33] /*v[282:289]*/, v[74:81] /*v[330:337]*/, v[74:81]
s_and_b32 s2, s1, s11
s_set_vgpr_msb 0x581
ds_load_b128 v[252:255] /*v[764:767]*/, v114 /*v370*/ offset:21888
s_and_b32 s3, s1, s10
s_set_vgpr_msb 0x81c5
v_cndmask_b32_e64 v96 /*v864*/, 0x80000000, v137 /*v393*/, s2
ds_load_b128 v[0:3] /*v[768:771]*/, v114 /*v370*/ offset:21920
s_set_vgpr_msb 0xc505
v_wmma_f32_16x16x32_bf16 v[66:73], v[34:41] /*v[290:297]*/, v[74:81] /*v[330:337]*/, v[66:73]
s_set_vgpr_msb 0x585
v_cndmask_b32_e64 v170 /*v682*/, 0x80000000, v146 /*v402*/, s3
ds_load_b128 v[50:53] /*v[562:565]*/, v114 /*v370*/ offset:26176
ds_load_b128 v[54:57] /*v[566:569]*/, v114 /*v370*/ offset:26208
s_set_vgpr_msb 0x8505
s_wait_dscnt 0x2e
v_wmma_f32_16x16x32_bf16 v[58:65], v[10:17] /*v[266:273]*/, v[82:89] /*v[338:345]*/, v[58:65]
s_and_b32 s1, s1, s8
s_and_b32 s2, s0, s11
s_and_b32 s3, s0, s10
s_set_vgpr_msb 0x584
v_cndmask_b32_e64 v169 /*v681*/, 0x80000000, v100 /*v356*/, s1
v_cndmask_b32_e64 v168 /*v680*/, 0x80000000, v147 /*v403*/, s2
s_set_vgpr_msb 0x8405
v_wmma_f32_16x16x32_bf16 v[50:57], v[18:25] /*v[274:281]*/, v[82:89] /*v[338:345]*/, v[50:57]
s_set_vgpr_msb 0x584
v_cndmask_b32_e64 v166 /*v678*/, 0x80000000, v148 /*v404*/, s3
s_set_vgpr_msb 0x84c1
ds_load_b128 v[4:7] /*v[772:775]*/, v114 /*v370*/ offset:21952
s_set_vgpr_msb 0xc105
v_wmma_f32_16x16x32_bf16 v[42:49], v[26:33] /*v[282:289]*/, v[82:89] /*v[338:345]*/, v[42:49]
s_set_vgpr_msb 0x5c1
ds_load_b128 v[8:11] /*v[776:779]*/, v114 /*v370*/ offset:21984
s_and_b32 s0, s0, s8
ds_load_b128 v[12:15] /*v[780:783]*/, v114 /*v370*/ offset:26240
s_and_b32 s1, vcc_lo, s11
s_set_vgpr_msb 0xc184
v_cndmask_b32_e64 v164 /*v676*/, 0x80000000, v101 /*v357*/, s0
s_set_vgpr_msb 0x84c1
ds_load_b128 v[16:19] /*v[784:787]*/, v114 /*v370*/ offset:26272
s_set_vgpr_msb 0xc105
v_wmma_f32_16x16x32_bf16 v[34:41], v[34:41] /*v[290:297]*/, v[82:89] /*v[338:345]*/, v[34:41]
v_cndmask_b32_e64 v1, 0x80000000, v119 /*v375*/, s1
s_set_vgpr_msb 0x581
ds_load_b128 v[66:69] /*v[578:581]*/, v114 /*v370*/ offset:30528
ds_load_b128 v[70:73] /*v[582:585]*/, v114 /*v370*/ offset:30560
ds_load_b128 v[154:157] /*v[666:669]*/, v114 /*v370*/ offset:26304
ds_load_b128 v[158:161] /*v[670:673]*/, v114 /*v370*/ offset:26336
s_set_vgpr_msb 0x81c1
ds_load_b128 v[20:23] /*v[788:791]*/, v114 /*v370*/ offset:30592
s_set_vgpr_msb 0xc105
s_wait_dscnt 0x35
v_wmma_f32_16x16x32_bf16 v[26:33], v[10:17] /*v[266:273]*/, v[90:97] /*v[346:353]*/, v[26:33]
s_set_vgpr_msb 0x5c1
ds_load_b128 v[24:27] /*v[792:795]*/, v114 /*v370*/ offset:30624
s_and_b32 s0, vcc_lo, s10
s_set_vgpr_msb 0xc185
ds_load_b128 v[18:21] /*v[530:533]*/, v114 /*v370*/ offset:30656
s_and_b32 vcc_lo, vcc_lo, s8
v_cndmask_b32_e64 v163 /*v675*/, 0x80000000, v149 /*v405*/, s0
ds_load_b128 v[22:25] /*v[534:537]*/, v114 /*v370*/ offset:30688
s_set_vgpr_msb 0x8505
v_wmma_f32_16x16x32_bf16 v[18:25], v[18:25] /*v[274:281]*/, v[90:97] /*v[346:353]*/, v[18:25]
s_set_vgpr_msb 0x584
v_cndmask_b32_e32 v162 /*v674*/, 0x80000000, v150 /*v406*/, vcc_lo
s_set_vgpr_msb 0x8405
v_wmma_f32_16x16x32_bf16 v[10:17], v[26:33] /*v[282:289]*/, v[90:97] /*v[346:353]*/, v[10:17]
s_set_vgpr_msb 0x5c1
ds_load_b128 v[28:31] /*v[796:799]*/, v115 /*v371*/ offset:128
ds_load_b128 v[32:35] /*v[800:803]*/, v115 /*v371*/ offset:160
s_set_vgpr_msb 0xc181
ds_load_b128 v[122:125] /*v[634:637]*/, v115 /*v371*/ offset:192
s_set_vgpr_msb 0x8105
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41] /*v[290:297]*/, v[90:97] /*v[346:353]*/, v[2:9]
s_set_vgpr_msb 0x581
ds_load_b128 v[126:129] /*v[638:641]*/, v115 /*v371*/ offset:224
s_set_vgpr_msb 0x8105
s_wait_dscnt 0x38
v_wmma_f32_16x16x32_bf16 v[250:257], v[234:241] /*v[490:497]*/, v[106:113] /*v[362:369]*/, v[250:257]
s_wait_dscnt 0x36
v_wmma_f32_16x16x32_bf16 v[242:249], v[250:257] /*v[506:513]*/, v[106:113] /*v[362:369]*/, v[242:249]
s_set_vgpr_msb 0x5c1
ds_load_b128 v[36:39] /*v[804:807]*/, v115 /*v371*/ offset:8832
ds_load_b128 v[40:43] /*v[808:811]*/, v115 /*v371*/ offset:8864
s_set_vgpr_msb 0xc106
s_wait_dscnt 0x36
v_wmma_f32_16x16x32_bf16 v[234:241], v[2:9] /*v[514:521]*/, v[106:113] /*v[362:369]*/, v[234:241]
s_set_vgpr_msb 0x6c1
ds_load_b128 v[44:47] /*v[812:815]*/, v115 /*v371*/ offset:17536
ds_load_b128 v[48:51] /*v[816:819]*/, v115 /*v371*/ offset:17568
ds_load_b128 v[52:55] /*v[820:823]*/, v115 /*v371*/ offset:26240
s_set_vgpr_msb 0xc106
s_wait_dscnt 0x37
v_wmma_f32_16x16x32_bf16 v[226:233], v[26:33] /*v[538:545]*/, v[106:113] /*v[362:369]*/, v[226:233]
s_set_vgpr_msb 0x6c1
ds_load_b128 v[56:59] /*v[824:827]*/, v115 /*v371*/ offset:26272
s_set_vgpr_msb 0xc181
ds_load_b128 v[130:133] /*v[642:645]*/, v115 /*v371*/ offset:8896
ds_load_b128 v[134:137] /*v[646:649]*/, v115 /*v371*/ offset:8928
ds_load_b128 v[106:109] /*v[618:621]*/, v115 /*v371*/ offset:17600
ds_load_b128 v[110:113] /*v[622:625]*/, v115 /*v371*/ offset:17632
s_set_vgpr_msb 0x8105
s_wait_dscnt 0x3a
v_wmma_f32_16x16x32_bf16 v[218:225], v[234:241] /*v[490:497]*/, v[138:145] /*v[394:401]*/, v[218:225]
s_set_vgpr_msb 0x581
ds_load_b128 v[82:85] /*v[594:597]*/, v115 /*v371*/ offset:26304
ds_load_b128 v[86:89] /*v[598:601]*/, v115 /*v371*/ offset:26336
s_set_vgpr_msb 0x8105
v_wmma_f32_16x16x32_bf16 v[210:217], v[250:257] /*v[506:513]*/, v[138:145] /*v[394:401]*/, v[210:217]
s_set_vgpr_msb 0x506
v_wmma_f32_16x16x32_bf16 v[202:209], v[2:9] /*v[514:521]*/, v[138:145] /*v[394:401]*/, v[202:209]
v_wmma_f32_16x16x32_bf16 v[194:201], v[26:33] /*v[538:545]*/, v[138:145] /*v[394:401]*/, v[194:201]
s_set_vgpr_msb 0x605
s_wait_dscnt 0x3a
v_wmma_f32_16x16x32_bf16 v[186:193], v[234:241] /*v[490:497]*/, v[178:185] /*v[434:441]*/, v[186:193]
v_wmma_f32_16x16x32_bf16 v[178:185], v[250:257] /*v[506:513]*/, v[178:185] /*v[434:441]*/, v[178:185]
s_set_vgpr_msb 0x506
v_wmma_f32_16x16x32_bf16 v[170:177], v[2:9] /*v[514:521]*/, v[178:185] /*v[434:441]*/, v[170:177]
v_wmma_f32_16x16x32_bf16 v[162:169], v[26:33] /*v[538:545]*/, v[178:185] /*v[434:441]*/, v[162:169]
s_wait_tensorcnt 0x0
s_set_vgpr_msb 0x605
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[154:161], v[234:241] /*v[490:497]*/, v[210:217] /*v[466:473]*/, v[154:161]
v_wmma_f32_16x16x32_bf16 v[146:153], v[250:257] /*v[506:513]*/, v[210:217] /*v[466:473]*/, v[146:153]
s_set_vgpr_msb 0x506
v_wmma_f32_16x16x32_bf16 v[138:145], v[2:9] /*v[514:521]*/, v[210:217] /*v[466:473]*/, v[138:145]
v_wmma_f32_16x16x32_bf16 v[130:137], v[26:33] /*v[538:545]*/, v[210:217] /*v[466:473]*/, v[130:137]
s_set_vgpr_msb 0x605
s_barrier_wait -1
v_wmma_f32_16x16x32_bf16 v[122:129], v[234:241] /*v[490:497]*/, v[218:225] /*v[474:481]*/, v[122:129]
s_set_vgpr_msb 0x542
ds_load_b128 v[194:197] /*v[450:453]*/, v90 /*v602*/
ds_load_b128 v[198:201] /*v[454:457]*/, v90 /*v602*/ offset:32
ds_load_b128 v[154:157] /*v[410:413]*/, v90 /*v602*/ offset:64
ds_load_b128 v[158:161] /*v[414:417]*/, v90 /*v602*/ offset:96
s_wait_alu depctr_vm_vsrc(4)
ds_load_b128 v[114:117] /*v[370:373]*/, v90 /*v602*/ offset:128
s_wait_alu depctr_va_vdst(14)
ds_load_b128 v[118:121] /*v[374:377]*/, v90 /*v602*/ offset:160
ds_load_b128 v[90:93] /*v[346:349]*/, v90 /*v602*/ offset:192
s_set_vgpr_msb 0x4205
v_wmma_f32_16x16x32_bf16 v[114:121], v[250:257] /*v[506:513]*/, v[218:225] /*v[474:481]*/, v[114:121]
s_set_vgpr_msb 0x542
ds_load_b128 v[94:97] /*v[350:353]*/, v90 /*v602*/ offset:224
s_set_vgpr_msb 0x4243
ds_load_b128 v[170:173] /*v[426:429]*/, v79 /*v847*/
ds_load_b128 v[174:177] /*v[430:433]*/, v79 /*v847*/ offset:32
ds_load_b128 v[130:133] /*v[386:389]*/, v79 /*v847*/ offset:64
ds_load_b128 v[134:137] /*v[390:393]*/, v79 /*v847*/ offset:96
ds_load_b128 v[98:101] /*v[354:357]*/, v79 /*v847*/ offset:128
ds_load_b128 v[102:105] /*v[358:361]*/, v79 /*v847*/ offset:160
s_set_vgpr_msb 0x4306
v_wmma_f32_16x16x32_bf16 v[106:113], v[2:9] /*v[514:521]*/, v[218:225] /*v[474:481]*/, v[106:113]
s_set_vgpr_msb 0x643
ds_load_b128 v[2:5] /*v[258:261]*/, v79 /*v847*/ offset:192
ds_load_b128 v[6:9] /*v[262:265]*/, v79 /*v847*/ offset:224
s_set_vgpr_msb 0x4306
v_wmma_f32_16x16x32_bf16 v[98:105], v[26:33] /*v[538:545]*/, v[218:225] /*v[474:481]*/, v[98:105]
s_set_vgpr_msb 0x605
v_wmma_f32_16x16x32_bf16 v[90:97], v[234:241] /*v[490:497]*/, v[42:49] /*v[298:305]*/, v[90:97]
v_wmma_f32_16x16x32_bf16 v[82:89], v[250:257] /*v[506:513]*/, v[42:49] /*v[298:305]*/, v[82:89]
s_set_vgpr_msb 0x506
v_wmma_f32_16x16x32_bf16 v[74:81], v[2:9] /*v[514:521]*/, v[42:49] /*v[298:305]*/, v[74:81]
v_wmma_f32_16x16x32_bf16 v[66:73], v[26:33] /*v[538:545]*/, v[42:49] /*v[298:305]*/, v[66:73]
s_set_vgpr_msb 0x643
ds_load_b128 v[186:189] /*v[442:445]*/, v79 /*v847*/ offset:8704
ds_load_b128 v[190:193] /*v[446:449]*/, v79 /*v847*/ offset:8736
ds_load_b128 v[146:149] /*v[402:405]*/, v79 /*v847*/ offset:8768
s_set_vgpr_msb 0x4309
v_wmma_f32_16x16x32_bf16 v[58:65], v[234:241] /*v[490:497]*/, v[50:57] /*v[562:569]*/, v[58:65]
s_set_vgpr_msb 0x943
ds_load_b128 v[150:153] /*v[406:409]*/, v79 /*v847*/ offset:8800
s_wait_alu depctr_va_vdst(14)
ds_load_b128 v[106:109] /*v[362:365]*/, v79 /*v847*/ offset:8832
ds_load_b128 v[110:113] /*v[366:369]*/, v79 /*v847*/ offset:8864
ds_load_b128 v[10:13] /*v[266:269]*/, v79 /*v847*/ offset:8896
ds_load_b128 v[14:17] /*v[270:273]*/, v79 /*v847*/ offset:8928
s_set_vgpr_msb 0x4342
ds_load_b128 v[226:229] /*v[482:485]*/, v90 /*v602*/ offset:4352
ds_load_b128 v[230:233] /*v[486:489]*/, v90 /*v602*/ offset:4384
s_set_vgpr_msb 0x4209
v_wmma_f32_16x16x32_bf16 v[50:57], v[250:257] /*v[506:513]*/, v[50:57] /*v[562:569]*/, v[50:57]
s_set_vgpr_msb 0x942
ds_load_b128 v[162:165] /*v[418:421]*/, v90 /*v602*/ offset:4416
ds_load_b128 v[166:169] /*v[422:425]*/, v90 /*v602*/ offset:4448
ds_load_b128 v[122:125] /*v[378:381]*/, v90 /*v602*/ offset:4480
ds_load_b128 v[126:129] /*v[382:385]*/, v90 /*v602*/ offset:4512
ds_load_b128 v[82:85] /*v[338:341]*/, v90 /*v602*/ offset:4544
ds_load_b128 v[86:89] /*v[342:345]*/, v90 /*v602*/ offset:4576
s_set_vgpr_msb 0x420a
v_wmma_f32_16x16x32_bf16 v[42:49], v[2:9] /*v[514:521]*/, v[50:57] /*v[562:569]*/, v[42:49]
v_wmma_f32_16x16x32_bf16 v[34:41], v[26:33] /*v[538:545]*/, v[50:57] /*v[562:569]*/, v[34:41]
s_set_vgpr_msb 0xa09
v_wmma_f32_16x16x32_bf16 v[26:33], v[234:241] /*v[490:497]*/, v[66:73] /*v[578:585]*/, v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[250:257] /*v[506:513]*/, v[66:73] /*v[578:585]*/, v[18:25]
s_set_vgpr_msb 0x90a
v_wmma_f32_16x16x32_bf16 v[10:17], v[2:9] /*v[514:521]*/, v[66:73] /*v[578:585]*/, v[10:17]
s_set_vgpr_msb 0xa42
ds_load_b128 v[242:245] /*v[498:501]*/, v90 /*v602*/ offset:8704
ds_load_b128 v[246:249] /*v[502:505]*/, v90 /*v602*/ offset:8736
s_wait_alu depctr_va_vdst(14)
ds_load_b128 v[178:181] /*v[434:437]*/, v90 /*v602*/ offset:8768
s_set_vgpr_msb 0x420a
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33] /*v[538:545]*/, v[66:73] /*v[578:585]*/, v[2:9]
s_set_vgpr_msb 0xa42
ds_load_b128 v[182:185] /*v[438:441]*/, v90 /*v602*/ offset:8800
ds_load_b128 v[138:141] /*v[394:397]*/, v90 /*v602*/ offset:8832
ds_load_b128 v[142:145] /*v[398:401]*/, v90 /*v602*/ offset:8864
s_set_vgpr_msb 0x420b
v_wmma_f32_16x16x32_bf16 v[250:257], v[28:35] /*v[796:803]*/, v[172:179] /*v[684:691]*/, v[250:257]
s_set_vgpr_msb 0xb42
ds_load_b128 v[74:77] /*v[330:333]*/, v90 /*v602*/ offset:8896
ds_load_b128 v[78:81] /*v[334:337]*/, v90 /*v602*/ offset:8928
s_set_vgpr_msb 0x4282
ds_load_b128 v[74:77] /*v[586:589]*/, v90 /*v602*/ offset:13056
ds_load_b128 v[78:81] /*v[590:593]*/, v90 /*v602*/ offset:13088
ds_load_b128 v[10:13] /*v[522:525]*/, v90 /*v602*/ offset:13120
ds_load_b128 v[14:17] /*v[526:529]*/, v90 /*v602*/ offset:13152
s_set_vgpr_msb 0x8242
ds_load_b128 v[202:205] /*v[458:461]*/, v90 /*v602*/ offset:13184
s_set_vgpr_msb 0x420b
v_wmma_f32_16x16x32_bf16 v[242:249], v[36:43] /*v[804:811]*/, v[172:179] /*v[684:691]*/, v[242:249]
s_set_vgpr_msb 0xb42
ds_load_b128 v[206:209] /*v[462:465]*/, v90 /*v602*/ offset:13216
ds_load_b128 v[66:69] /*v[322:325]*/, v90 /*v602*/ offset:13248
ds_load_b128 v[70:73] /*v[326:329]*/, v90 /*v602*/ offset:13280
s_set_vgpr_msb 0x420b
v_wmma_f32_16x16x32_bf16 v[234:241], v[44:51] /*v[812:819]*/, v[172:179] /*v[684:691]*/, v[234:241]
v_wmma_f32_16x16x32_bf16 v[226:233], v[52:59] /*v[820:827]*/, v[172:179] /*v[684:691]*/, v[226:233]
v_wmma_f32_16x16x32_bf16 v[218:225], v[28:35] /*v[796:803]*/, v[188:195] /*v[700:707]*/, v[218:225]
v_wmma_f32_16x16x32_bf16 v[210:217], v[36:43] /*v[804:811]*/, v[188:195] /*v[700:707]*/, v[210:217]
s_set_vgpr_msb 0xb82
ds_load_b128 v[98:101] /*v[610:613]*/, v90 /*v602*/ offset:17408
ds_load_b128 v[102:105] /*v[614:617]*/, v90 /*v602*/ offset:17440
ds_load_b128 v[34:37] /*v[546:549]*/, v90 /*v602*/ offset:17472
s_set_vgpr_msb 0x820b
v_wmma_f32_16x16x32_bf16 v[202:209], v[44:51] /*v[812:819]*/, v[188:195] /*v[700:707]*/, v[202:209]
s_set_vgpr_msb 0xb82
ds_load_b128 v[38:41] /*v[550:553]*/, v90 /*v602*/ offset:17504
s_set_vgpr_msb 0x8242
ds_load_b128 v[210:213] /*v[466:469]*/, v90 /*v602*/ offset:17536
ds_load_b128 v[214:217] /*v[470:473]*/, v90 /*v602*/ offset:17568
s_set_vgpr_msb 0x420b
v_wmma_f32_16x16x32_bf16 v[194:201], v[52:59] /*v[820:827]*/, v[188:195] /*v[700:707]*/, v[194:201]
s_set_vgpr_msb 0xb42
ds_load_b128 v[58:61] /*v[314:317]*/, v90 /*v602*/ offset:17600
ds_load_b128 v[62:65] /*v[318:321]*/, v90 /*v602*/ offset:17632
s_set_vgpr_msb 0x4282
ds_load_b128 v[114:117] /*v[626:629]*/, v90 /*v602*/ offset:21760
s_set_vgpr_msb 0x820b
v_wmma_f32_16x16x32_bf16 v[186:193], v[28:35] /*v[796:803]*/, v[204:211] /*v[716:723]*/, v[186:193]
s_set_vgpr_msb 0xb82
ds_load_b128 v[118:121] /*v[630:633]*/, v90 /*v602*/ offset:21792
ds_load_b128 v[42:45] /*v[554:557]*/, v90 /*v602*/ offset:21824
ds_load_b128 v[46:49] /*v[558:561]*/, v90 /*v602*/ offset:21856
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x8242
ds_load_b128 v[218:221] /*v[474:477]*/, v90 /*v602*/ offset:21888
ds_load_b128 v[222:225] /*v[478:481]*/, v90 /*v602*/ offset:21920
ds_load_b128 v[50:53] /*v[306:309]*/, v90 /*v602*/ offset:21952
ds_load_b128 v[54:57] /*v[310:313]*/, v90 /*v602*/ offset:21984
s_set_vgpr_msb 0x420b
v_wmma_f32_16x16x32_bf16 v[178:185], v[36:43] /*v[804:811]*/, v[204:211] /*v[716:723]*/, v[178:185]
v_wmma_f32_16x16x32_bf16 v[170:177], v[44:51] /*v[812:819]*/, v[204:211] /*v[716:723]*/, v[170:177]
v_wmma_f32_16x16x32_bf16 v[162:169], v[52:59] /*v[820:827]*/, v[204:211] /*v[716:723]*/, v[162:169]
v_wmma_f32_16x16x32_bf16 v[154:161], v[28:35] /*v[796:803]*/, v[220:227] /*v[732:739]*/, v[154:161]
s_set_vgpr_msb 0xb82
ds_load_b128 v[138:141] /*v[650:653]*/, v90 /*v602*/ offset:26112
ds_load_b128 v[142:145] /*v[654:657]*/, v90 /*v602*/ offset:26144
s_wait_alu depctr_va_vdst(14)
ds_load_b128 v[50:53] /*v[562:565]*/, v90 /*v602*/ offset:26176
s_set_vgpr_msb 0x820b
v_wmma_f32_16x16x32_bf16 v[146:153], v[36:43] /*v[804:811]*/, v[220:227] /*v[732:739]*/, v[146:153]
s_set_vgpr_msb 0xb82
ds_load_b128 v[54:57] /*v[566:569]*/, v90 /*v602*/ offset:26208
s_set_vgpr_msb 0x8242
ds_load_b128 v[234:237] /*v[490:493]*/, v90 /*v602*/ offset:26240
ds_load_b128 v[238:241] /*v[494:497]*/, v90 /*v602*/ offset:26272
s_set_vgpr_msb 0x420b
v_wmma_f32_16x16x32_bf16 v[138:145], v[44:51] /*v[812:819]*/, v[220:227] /*v[732:739]*/, v[138:145]
s_set_vgpr_msb 0xb42
ds_load_b128 v[42:45] /*v[298:301]*/, v90 /*v602*/ offset:26304
ds_load_b128 v[46:49] /*v[302:305]*/, v90 /*v602*/ offset:26336
s_set_vgpr_msb 0x4282
ds_load_b128 v[146:149] /*v[658:661]*/, v90 /*v602*/ offset:30464
s_set_vgpr_msb 0x820b
v_wmma_f32_16x16x32_bf16 v[130:137], v[52:59] /*v[820:827]*/, v[220:227] /*v[732:739]*/, v[130:137]
s_set_vgpr_msb 0xb82
ds_load_b128 v[150:153] /*v[662:665]*/, v90 /*v602*/ offset:30496
ds_load_b128 v[58:61] /*v[570:573]*/, v90 /*v602*/ offset:30528
ds_load_b128 v[62:65] /*v[574:577]*/, v90 /*v602*/ offset:30560
s_set_vgpr_msb 0x820b
v_wmma_f32_16x16x32_bf16 v[122:129], v[28:35] /*v[796:803]*/, v[236:243] /*v[748:755]*/, v[122:129]
s_set_vgpr_msb 0xb42
ds_load_b128 v[250:253] /*v[506:509]*/, v90 /*v602*/ offset:30592
ds_load_b128 v[254:257] /*v[510:513]*/, v90 /*v602*/ offset:30624
ds_load_b128 v[18:21] /*v[274:277]*/, v90 /*v602*/ offset:30656
ds_load_b128 v[22:25] /*v[278:281]*/, v90 /*v602*/ offset:30688
s_set_vgpr_msb 0x420b
v_wmma_f32_16x16x32_bf16 v[114:121], v[36:43] /*v[804:811]*/, v[236:243] /*v[748:755]*/, v[114:121]
v_wmma_f32_16x16x32_bf16 v[106:113], v[44:51] /*v[812:819]*/, v[236:243] /*v[748:755]*/, v[106:113]
v_wmma_f32_16x16x32_bf16 v[98:105], v[52:59] /*v[820:827]*/, v[236:243] /*v[748:755]*/, v[98:105]
s_set_vgpr_msb 0xbc3
ds_load_b128 v[60:63] /*v[828:831]*/, v79 /*v847*/ offset:17408
ds_load_b128 v[64:67] /*v[832:835]*/, v79 /*v847*/ offset:17440
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0xc383
ds_load_b128 v[66:69] /*v[578:581]*/, v79 /*v847*/ offset:17472
s_set_vgpr_msb 0x830b
v_wmma_f32_16x16x32_bf16 v[90:97], v[28:35] /*v[796:803]*/, v[252:259] /*v[764:771]*/, v[90:97]
s_set_vgpr_msb 0xb83
ds_load_b128 v[70:73] /*v[582:585]*/, v79 /*v847*/ offset:17504
ds_load_b128 v[2:5] /*v[514:517]*/, v79 /*v847*/ offset:17536
ds_load_b128 v[6:9] /*v[518:521]*/, v79 /*v847*/ offset:17568
s_set_vgpr_msb 0x830b
v_wmma_f32_16x16x32_bf16 v[82:89], v[36:43] /*v[804:811]*/, v[252:259] /*v[764:771]*/, v[82:89]
s_set_vgpr_msb 0xb43
ds_load_b128 v[34:37] /*v[290:293]*/, v79 /*v847*/ offset:17600
ds_load_b128 v[38:41] /*v[294:297]*/, v79 /*v847*/ offset:17632
s_set_vgpr_msb 0x43c3
ds_load_b128 v[68:71] /*v[836:839]*/, v79 /*v847*/ offset:26112
s_set_vgpr_msb 0xc30b
v_wmma_f32_16x16x32_bf16 v[74:81], v[44:51] /*v[812:819]*/, v[252:259] /*v[764:771]*/, v[74:81]
s_set_vgpr_msb 0xbc3
ds_load_b128 v[72:75] /*v[840:843]*/, v79 /*v847*/ offset:26144
s_wait_alu depctr_vm_vsrc(6)
s_set_vgpr_msb 0xc383
ds_load_b128 v[90:93] /*v[602:605]*/, v79 /*v847*/ offset:26176
ds_load_b128 v[94:97] /*v[606:609]*/, v79 /*v847*/ offset:26208
s_set_vgpr_msb 0x830b
v_wmma_f32_16x16x32_bf16 v[66:73], v[52:59] /*v[820:827]*/, v[252:259] /*v[764:771]*/, v[66:73]
s_set_vgpr_msb 0xb83
ds_load_b128 v[26:29] /*v[538:541]*/, v79 /*v847*/ offset:26240
ds_load_b128 v[30:33] /*v[542:545]*/, v79 /*v847*/ offset:26272
s_set_vgpr_msb 0x8343
ds_load_b128 v[26:29] /*v[282:285]*/, v79 /*v847*/ offset:26304
s_set_vgpr_msb 0x430f
v_wmma_f32_16x16x32_bf16 v[58:65], v[28:35] /*v[796:803]*/, v[12:19] /*v[780:787]*/, v[58:65]
s_set_vgpr_msb 0xf43
ds_load_b128 v[30:33] /*v[286:289]*/, v79 /*v847*/ offset:26336
s_set_vgpr_msb 0x430f
v_wmma_f32_16x16x32_bf16 v[50:57], v[36:43] /*v[804:811]*/, v[12:19] /*v[780:787]*/, v[50:57]
v_wmma_f32_16x16x32_bf16 v[42:49], v[44:51] /*v[812:819]*/, v[12:19] /*v[780:787]*/, v[42:49]
v_wmma_f32_16x16x32_bf16 v[34:41], v[52:59] /*v[820:827]*/, v[12:19] /*v[780:787]*/, v[34:41]
v_wmma_f32_16x16x32_bf16 v[26:33], v[28:35] /*v[796:803]*/, v[20:27] /*v[788:795]*/, v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[36:43] /*v[804:811]*/, v[20:27] /*v[788:795]*/, v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[44:51] /*v[812:819]*/, v[20:27] /*v[788:795]*/, v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[52:59] /*v[820:827]*/, v[20:27] /*v[788:795]*/, v[2:9]
s_set_vgpr_msb 0xf0a
v_wmma_f32_16x16x32_bf16 v[250:257], v[122:129] /*v[634:641]*/, v[180:187] /*v[692:699]*/, v[250:257]
v_wmma_f32_16x16x32_bf16 v[242:249], v[130:137] /*v[642:649]*/, v[180:187] /*v[692:699]*/, v[242:249]
v_wmma_f32_16x16x32_bf16 v[234:241], v[106:113] /*v[618:625]*/, v[180:187] /*v[692:699]*/, v[234:241]
v_wmma_f32_16x16x32_bf16 v[226:233], v[82:89] /*v[594:601]*/, v[180:187] /*v[692:699]*/, v[226:233]
v_wmma_f32_16x16x32_bf16 v[218:225], v[122:129] /*v[634:641]*/, v[196:203] /*v[708:715]*/, v[218:225]
v_wmma_f32_16x16x32_bf16 v[210:217], v[130:137] /*v[642:649]*/, v[196:203] /*v[708:715]*/, v[210:217]
v_wmma_f32_16x16x32_bf16 v[202:209], v[106:113] /*v[618:625]*/, v[196:203] /*v[708:715]*/, v[202:209]
v_wmma_f32_16x16x32_bf16 v[194:201], v[82:89] /*v[594:601]*/, v[196:203] /*v[708:715]*/, v[194:201]
v_wmma_f32_16x16x32_bf16 v[186:193], v[122:129] /*v[634:641]*/, v[212:219] /*v[724:731]*/, v[186:193]
v_wmma_f32_16x16x32_bf16 v[178:185], v[130:137] /*v[642:649]*/, v[212:219] /*v[724:731]*/, v[178:185]
v_wmma_f32_16x16x32_bf16 v[170:177], v[106:113] /*v[618:625]*/, v[212:219] /*v[724:731]*/, v[170:177]
v_wmma_f32_16x16x32_bf16 v[162:169], v[82:89] /*v[594:601]*/, v[212:219] /*v[724:731]*/, v[162:169]
v_wmma_f32_16x16x32_bf16 v[154:161], v[122:129] /*v[634:641]*/, v[228:235] /*v[740:747]*/, v[154:161]
v_wmma_f32_16x16x32_bf16 v[146:153], v[130:137] /*v[642:649]*/, v[228:235] /*v[740:747]*/, v[146:153]
v_wmma_f32_16x16x32_bf16 v[138:145], v[106:113] /*v[618:625]*/, v[228:235] /*v[740:747]*/, v[138:145]
v_wmma_f32_16x16x32_bf16 v[130:137], v[82:89] /*v[594:601]*/, v[228:235] /*v[740:747]*/, v[130:137]
v_wmma_f32_16x16x32_bf16 v[122:129], v[122:129] /*v[634:641]*/, v[244:251] /*v[756:763]*/, v[122:129]
v_wmma_f32_16x16x32_bf16 v[114:121], v[130:137] /*v[642:649]*/, v[244:251] /*v[756:763]*/, v[114:121]
v_wmma_f32_16x16x32_bf16 v[106:113], v[106:113] /*v[618:625]*/, v[244:251] /*v[756:763]*/, v[106:113]
v_wmma_f32_16x16x32_bf16 v[98:105], v[82:89] /*v[594:601]*/, v[244:251] /*v[756:763]*/, v[98:105]
s_set_vgpr_msb 0xa0e
v_wmma_f32_16x16x32_bf16 v[90:97], v[122:129] /*v[634:641]*/, v[4:11] /*v[772:779]*/, v[90:97]
v_wmma_f32_16x16x32_bf16 v[82:89], v[130:137] /*v[642:649]*/, v[4:11] /*v[772:779]*/, v[82:89]
v_wmma_f32_16x16x32_bf16 v[74:81], v[106:113] /*v[618:625]*/, v[4:11] /*v[772:779]*/, v[74:81]
v_wmma_f32_16x16x32_bf16 v[66:73], v[82:89] /*v[594:601]*/, v[4:11] /*v[772:779]*/, v[66:73]
s_set_vgpr_msb 0xe0a
v_wmma_f32_16x16x32_bf16 v[58:65], v[122:129] /*v[634:641]*/, v[154:161] /*v[666:673]*/, v[58:65]
v_wmma_f32_16x16x32_bf16 v[50:57], v[130:137] /*v[642:649]*/, v[154:161] /*v[666:673]*/, v[50:57]
v_wmma_f32_16x16x32_bf16 v[42:49], v[106:113] /*v[618:625]*/, v[154:161] /*v[666:673]*/, v[42:49]
v_wmma_f32_16x16x32_bf16 v[34:41], v[82:89] /*v[594:601]*/, v[154:161] /*v[666:673]*/, v[34:41]
v_wmma_f32_16x16x32_bf16 v[26:33], v[122:129] /*v[634:641]*/, v[18:25] /*v[530:537]*/, v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[130:137] /*v[642:649]*/, v[18:25] /*v[530:537]*/, v[18:25]
v_wmma_f32_16x16x32_bf16 v[10:17], v[106:113] /*v[618:625]*/, v[18:25] /*v[530:537]*/, v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[82:89] /*v[594:601]*/, v[18:25] /*v[530:537]*/, v[2:9]
s_set_vgpr_msb 0xa05
s_wait_dscnt 0x3e
v_wmma_f32_16x16x32_bf16 v[250:257], v[170:177] /*v[426:433]*/, v[194:201] /*v[450:457]*/, v[250:257]
v_wmma_f32_16x16x32_bf16 v[242:249], v[186:193] /*v[442:449]*/, v[194:201] /*v[450:457]*/, v[242:249]
s_set_vgpr_msb 0x507
s_wait_dscnt 0xe
v_wmma_f32_16x16x32_bf16 v[234:241], v[60:67] /*v[828:835]*/, v[194:201] /*v[450:457]*/, v[234:241]
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[226:233], v[68:75] /*v[836:843]*/, v[194:201] /*v[450:457]*/, v[226:233]
s_set_vgpr_msb 0x705
v_wmma_f32_16x16x32_bf16 v[218:225], v[170:177] /*v[426:433]*/, v[226:233] /*v[482:489]*/, v[218:225]
v_wmma_f32_16x16x32_bf16 v[210:217], v[186:193] /*v[442:449]*/, v[226:233] /*v[482:489]*/, v[210:217]
s_set_vgpr_msb 0x507
v_wmma_f32_16x16x32_bf16 v[202:209], v[60:67] /*v[828:835]*/, v[226:233] /*v[482:489]*/, v[202:209]
v_wmma_f32_16x16x32_bf16 v[194:201], v[68:75] /*v[836:843]*/, v[226:233] /*v[482:489]*/, v[194:201]
s_set_vgpr_msb 0x705
v_wmma_f32_16x16x32_bf16 v[186:193], v[170:177] /*v[426:433]*/, v[242:249] /*v[498:505]*/, v[186:193]
v_wmma_f32_16x16x32_bf16 v[178:185], v[186:193] /*v[442:449]*/, v[242:249] /*v[498:505]*/, v[178:185]
s_set_vgpr_msb 0x507
v_wmma_f32_16x16x32_bf16 v[170:177], v[60:67] /*v[828:835]*/, v[242:249] /*v[498:505]*/, v[170:177]
v_wmma_f32_16x16x32_bf16 v[162:169], v[68:75] /*v[836:843]*/, v[242:249] /*v[498:505]*/, v[162:169]
s_set_vgpr_msb 0x709
v_wmma_f32_16x16x32_bf16 v[154:161], v[170:177] /*v[426:433]*/, v[74:81] /*v[586:593]*/, v[154:161]
v_wmma_f32_16x16x32_bf16 v[146:153], v[186:193] /*v[442:449]*/, v[74:81] /*v[586:593]*/, v[146:153]
s_set_vgpr_msb 0x90b
v_wmma_f32_16x16x32_bf16 v[138:145], v[60:67] /*v[828:835]*/, v[74:81] /*v[586:593]*/, v[138:145]
v_wmma_f32_16x16x32_bf16 v[130:137], v[68:75] /*v[836:843]*/, v[74:81] /*v[586:593]*/, v[130:137]
s_set_vgpr_msb 0xb09
v_wmma_f32_16x16x32_bf16 v[122:129], v[170:177] /*v[426:433]*/, v[98:105] /*v[610:617]*/, v[122:129]
v_wmma_f32_16x16x32_bf16 v[114:121], v[186:193] /*v[442:449]*/, v[98:105] /*v[610:617]*/, v[114:121]
s_set_vgpr_msb 0x90b
v_wmma_f32_16x16x32_bf16 v[106:113], v[60:67] /*v[828:835]*/, v[98:105] /*v[610:617]*/, v[106:113]
v_wmma_f32_16x16x32_bf16 v[98:105], v[68:75] /*v[836:843]*/, v[98:105] /*v[610:617]*/, v[98:105]
s_set_vgpr_msb 0xb09
v_wmma_f32_16x16x32_bf16 v[90:97], v[170:177] /*v[426:433]*/, v[114:121] /*v[626:633]*/, v[90:97]
v_wmma_f32_16x16x32_bf16 v[82:89], v[186:193] /*v[442:449]*/, v[114:121] /*v[626:633]*/, v[82:89]
s_set_vgpr_msb 0x90b
v_wmma_f32_16x16x32_bf16 v[74:81], v[60:67] /*v[828:835]*/, v[114:121] /*v[626:633]*/, v[74:81]
v_wmma_f32_16x16x32_bf16 v[66:73], v[68:75] /*v[836:843]*/, v[114:121] /*v[626:633]*/, v[66:73]
s_set_vgpr_msb 0xb09
v_wmma_f32_16x16x32_bf16 v[58:65], v[170:177] /*v[426:433]*/, v[138:145] /*v[650:657]*/, v[58:65]
v_wmma_f32_16x16x32_bf16 v[50:57], v[186:193] /*v[442:449]*/, v[138:145] /*v[650:657]*/, v[50:57]
s_set_vgpr_msb 0x90b
v_wmma_f32_16x16x32_bf16 v[42:49], v[60:67] /*v[828:835]*/, v[138:145] /*v[650:657]*/, v[42:49]
v_wmma_f32_16x16x32_bf16 v[34:41], v[68:75] /*v[836:843]*/, v[138:145] /*v[650:657]*/, v[34:41]
s_set_vgpr_msb 0xb09
v_wmma_f32_16x16x32_bf16 v[26:33], v[170:177] /*v[426:433]*/, v[146:153] /*v[658:665]*/, v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[186:193] /*v[442:449]*/, v[146:153] /*v[658:665]*/, v[18:25]
s_set_vgpr_msb 0x90b
v_wmma_f32_16x16x32_bf16 v[10:17], v[60:67] /*v[828:835]*/, v[146:153] /*v[658:665]*/, v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[68:75] /*v[836:843]*/, v[146:153] /*v[658:665]*/, v[2:9]
s_set_vgpr_msb 0xb05
v_wmma_f32_16x16x32_bf16 v[250:257], v[130:137] /*v[386:393]*/, v[154:161] /*v[410:417]*/, v[250:257]
v_wmma_f32_16x16x32_bf16 v[242:249], v[146:153] /*v[402:409]*/, v[154:161] /*v[410:417]*/, v[242:249]
s_set_vgpr_msb 0x506
v_wmma_f32_16x16x32_bf16 v[234:241], v[66:73] /*v[578:585]*/, v[154:161] /*v[410:417]*/, v[234:241]
s_wait_dscnt 0x4
v_wmma_f32_16x16x32_bf16 v[226:233], v[90:97] /*v[602:609]*/, v[154:161] /*v[410:417]*/, v[226:233]
s_set_vgpr_msb 0x605
v_wmma_f32_16x16x32_bf16 v[218:225], v[130:137] /*v[386:393]*/, v[162:169] /*v[418:425]*/, v[218:225]
v_wmma_f32_16x16x32_bf16 v[210:217], v[146:153] /*v[402:409]*/, v[162:169] /*v[418:425]*/, v[210:217]
s_set_vgpr_msb 0x506
v_wmma_f32_16x16x32_bf16 v[202:209], v[66:73] /*v[578:585]*/, v[162:169] /*v[418:425]*/, v[202:209]
v_wmma_f32_16x16x32_bf16 v[194:201], v[90:97] /*v[602:609]*/, v[162:169] /*v[418:425]*/, v[194:201]
s_set_vgpr_msb 0x605
v_wmma_f32_16x16x32_bf16 v[186:193], v[130:137] /*v[386:393]*/, v[178:185] /*v[434:441]*/, v[186:193]
v_wmma_f32_16x16x32_bf16 v[178:185], v[146:153] /*v[402:409]*/, v[178:185] /*v[434:441]*/, v[178:185]
s_set_vgpr_msb 0x506
v_wmma_f32_16x16x32_bf16 v[170:177], v[66:73] /*v[578:585]*/, v[178:185] /*v[434:441]*/, v[170:177]
v_wmma_f32_16x16x32_bf16 v[162:169], v[90:97] /*v[602:609]*/, v[178:185] /*v[434:441]*/, v[162:169]
s_set_vgpr_msb 0x609
v_wmma_f32_16x16x32_bf16 v[154:161], v[130:137] /*v[386:393]*/, v[10:17] /*v[522:529]*/, v[154:161]
v_wmma_f32_16x16x32_bf16 v[146:153], v[146:153] /*v[402:409]*/, v[10:17] /*v[522:529]*/, v[146:153]
s_set_vgpr_msb 0x90a
v_wmma_f32_16x16x32_bf16 v[138:145], v[66:73] /*v[578:585]*/, v[10:17] /*v[522:529]*/, v[138:145]
v_wmma_f32_16x16x32_bf16 v[130:137], v[90:97] /*v[602:609]*/, v[10:17] /*v[522:529]*/, v[130:137]
s_set_vgpr_msb 0xa09
v_wmma_f32_16x16x32_bf16 v[122:129], v[130:137] /*v[386:393]*/, v[34:41] /*v[546:553]*/, v[122:129]
v_wmma_f32_16x16x32_bf16 v[114:121], v[146:153] /*v[402:409]*/, v[34:41] /*v[546:553]*/, v[114:121]
s_set_vgpr_msb 0x90a
v_wmma_f32_16x16x32_bf16 v[106:113], v[66:73] /*v[578:585]*/, v[34:41] /*v[546:553]*/, v[106:113]
v_wmma_f32_16x16x32_bf16 v[98:105], v[90:97] /*v[602:609]*/, v[34:41] /*v[546:553]*/, v[98:105]
s_set_vgpr_msb 0xa09
v_wmma_f32_16x16x32_bf16 v[90:97], v[130:137] /*v[386:393]*/, v[42:49] /*v[554:561]*/, v[90:97]
v_wmma_f32_16x16x32_bf16 v[82:89], v[146:153] /*v[402:409]*/, v[42:49] /*v[554:561]*/, v[82:89]
s_set_vgpr_msb 0x90a
v_wmma_f32_16x16x32_bf16 v[74:81], v[66:73] /*v[578:585]*/, v[42:49] /*v[554:561]*/, v[74:81]
v_wmma_f32_16x16x32_bf16 v[66:73], v[90:97] /*v[602:609]*/, v[42:49] /*v[554:561]*/, v[66:73]
s_set_vgpr_msb 0xa09
v_wmma_f32_16x16x32_bf16 v[58:65], v[130:137] /*v[386:393]*/, v[50:57] /*v[562:569]*/, v[58:65]
v_wmma_f32_16x16x32_bf16 v[50:57], v[146:153] /*v[402:409]*/, v[50:57] /*v[562:569]*/, v[50:57]
s_set_vgpr_msb 0x90a
v_wmma_f32_16x16x32_bf16 v[42:49], v[66:73] /*v[578:585]*/, v[50:57] /*v[562:569]*/, v[42:49]
v_wmma_f32_16x16x32_bf16 v[34:41], v[90:97] /*v[602:609]*/, v[50:57] /*v[562:569]*/, v[34:41]
s_set_vgpr_msb 0xa09
v_wmma_f32_16x16x32_bf16 v[26:33], v[130:137] /*v[386:393]*/, v[58:65] /*v[570:577]*/, v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[146:153] /*v[402:409]*/, v[58:65] /*v[570:577]*/, v[18:25]
s_set_vgpr_msb 0x90a
v_wmma_f32_16x16x32_bf16 v[10:17], v[66:73] /*v[578:585]*/, v[58:65] /*v[570:577]*/, v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[90:97] /*v[602:609]*/, v[58:65] /*v[570:577]*/, v[2:9]
s_set_vgpr_msb 0xa05
v_wmma_f32_16x16x32_bf16 v[250:257], v[98:105] /*v[354:361]*/, v[114:121] /*v[370:377]*/, v[250:257]
v_wmma_f32_16x16x32_bf16 v[242:249], v[106:113] /*v[362:369]*/, v[114:121] /*v[370:377]*/, v[242:249]
s_set_vgpr_msb 0x506
v_wmma_f32_16x16x32_bf16 v[234:241], v[2:9] /*v[514:521]*/, v[114:121] /*v[370:377]*/, v[234:241]
s_wait_dscnt 0x2
v_wmma_f32_16x16x32_bf16 v[226:233], v[26:33] /*v[538:545]*/, v[114:121] /*v[370:377]*/, v[226:233]
s_set_vgpr_msb 0x605
v_wmma_f32_16x16x32_bf16 v[218:225], v[98:105] /*v[354:361]*/, v[122:129] /*v[378:385]*/, v[218:225]
v_wmma_f32_16x16x32_bf16 v[210:217], v[106:113] /*v[362:369]*/, v[122:129] /*v[378:385]*/, v[210:217]
s_set_vgpr_msb 0x506
v_wmma_f32_16x16x32_bf16 v[202:209], v[2:9] /*v[514:521]*/, v[122:129] /*v[378:385]*/, v[202:209]
v_wmma_f32_16x16x32_bf16 v[194:201], v[26:33] /*v[538:545]*/, v[122:129] /*v[378:385]*/, v[194:201]
s_set_vgpr_msb 0x605
v_wmma_f32_16x16x32_bf16 v[186:193], v[98:105] /*v[354:361]*/, v[138:145] /*v[394:401]*/, v[186:193]
v_wmma_f32_16x16x32_bf16 v[178:185], v[106:113] /*v[362:369]*/, v[138:145] /*v[394:401]*/, v[178:185]
s_set_vgpr_msb 0x506
v_wmma_f32_16x16x32_bf16 v[170:177], v[2:9] /*v[514:521]*/, v[138:145] /*v[394:401]*/, v[170:177]
v_wmma_f32_16x16x32_bf16 v[162:169], v[26:33] /*v[538:545]*/, v[138:145] /*v[394:401]*/, v[162:169]
s_set_vgpr_msb 0x605
v_wmma_f32_16x16x32_bf16 v[154:161], v[98:105] /*v[354:361]*/, v[202:209] /*v[458:465]*/, v[154:161]
v_wmma_f32_16x16x32_bf16 v[146:153], v[106:113] /*v[362:369]*/, v[202:209] /*v[458:465]*/, v[146:153]
s_set_vgpr_msb 0x506
v_wmma_f32_16x16x32_bf16 v[138:145], v[2:9] /*v[514:521]*/, v[202:209] /*v[458:465]*/, v[138:145]
v_wmma_f32_16x16x32_bf16 v[130:137], v[26:33] /*v[538:545]*/, v[202:209] /*v[458:465]*/, v[130:137]
s_set_vgpr_msb 0x605
v_wmma_f32_16x16x32_bf16 v[122:129], v[98:105] /*v[354:361]*/, v[210:217] /*v[466:473]*/, v[122:129]
v_wmma_f32_16x16x32_bf16 v[114:121], v[106:113] /*v[362:369]*/, v[210:217] /*v[466:473]*/, v[114:121]
s_set_vgpr_msb 0x506
v_wmma_f32_16x16x32_bf16 v[106:113], v[2:9] /*v[514:521]*/, v[210:217] /*v[466:473]*/, v[106:113]
v_wmma_f32_16x16x32_bf16 v[98:105], v[26:33] /*v[538:545]*/, v[210:217] /*v[466:473]*/, v[98:105]
s_set_vgpr_msb 0x605
v_wmma_f32_16x16x32_bf16 v[90:97], v[98:105] /*v[354:361]*/, v[218:225] /*v[474:481]*/, v[90:97]
v_wmma_f32_16x16x32_bf16 v[82:89], v[106:113] /*v[362:369]*/, v[218:225] /*v[474:481]*/, v[82:89]
s_set_vgpr_msb 0x506
v_wmma_f32_16x16x32_bf16 v[74:81], v[2:9] /*v[514:521]*/, v[218:225] /*v[474:481]*/, v[74:81]
v_wmma_f32_16x16x32_bf16 v[66:73], v[26:33] /*v[538:545]*/, v[218:225] /*v[474:481]*/, v[66:73]
s_set_vgpr_msb 0x605
v_wmma_f32_16x16x32_bf16 v[58:65], v[98:105] /*v[354:361]*/, v[234:241] /*v[490:497]*/, v[58:65]
v_wmma_f32_16x16x32_bf16 v[50:57], v[106:113] /*v[362:369]*/, v[234:241] /*v[490:497]*/, v[50:57]
s_set_vgpr_msb 0x506
v_wmma_f32_16x16x32_bf16 v[42:49], v[2:9] /*v[514:521]*/, v[234:241] /*v[490:497]*/, v[42:49]
v_wmma_f32_16x16x32_bf16 v[34:41], v[26:33] /*v[538:545]*/, v[234:241] /*v[490:497]*/, v[34:41]
s_set_vgpr_msb 0x605
v_wmma_f32_16x16x32_bf16 v[26:33], v[98:105] /*v[354:361]*/, v[250:257] /*v[506:513]*/, v[26:33]
v_wmma_f32_16x16x32_bf16 v[18:25], v[106:113] /*v[362:369]*/, v[250:257] /*v[506:513]*/, v[18:25]
s_set_vgpr_msb 0x506
v_wmma_f32_16x16x32_bf16 v[10:17], v[2:9] /*v[514:521]*/, v[250:257] /*v[506:513]*/, v[10:17]
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33] /*v[538:545]*/, v[250:257] /*v[506:513]*/, v[2:9]
s_set_vgpr_msb 0x605
v_wmma_f32_16x16x32_bf16 v[250:257], v[2:9] /*v[258:265]*/, v[90:97] /*v[346:353]*/, v[250:257]
v_wmma_f32_16x16x32_bf16 v[242:249], v[10:17] /*v[266:273]*/, v[90:97] /*v[346:353]*/, v[242:249]
v_nop
v_nop
v_nop
s_set_vgpr_msb 0x500
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v250, v250, v251
v_cvt_pk_bf16_f32 v251, v252, v253
v_cvt_pk_bf16_f32 v252, v254, v255
s_set_vgpr_msb 5
v_cvt_pk_bf16_f32 v253, v0 /*v256*/, v1 /*v257*/
v_wmma_f32_16x16x32_bf16 v[234:241], v[34:41] /*v[290:297]*/, v[90:97] /*v[346:353]*/, v[234:241]
s_set_vgpr_msb 0x500
v_cvt_pk_bf16_f32 v242, v242, v243
v_cvt_pk_bf16_f32 v243, v244, v245
v_cvt_pk_bf16_f32 v244, v246, v247
v_cvt_pk_bf16_f32 v245, v248, v249
s_set_vgpr_msb 5
s_wait_dscnt 0x0
v_wmma_f32_16x16x32_bf16 v[226:233], v[26:33] /*v[282:289]*/, v[90:97] /*v[346:353]*/, v[226:233]
s_set_vgpr_msb 0x500
v_cvt_pk_bf16_f32 v234, v234, v235
v_cvt_pk_bf16_f32 v235, v236, v237
v_cvt_pk_bf16_f32 v236, v238, v239
v_cvt_pk_bf16_f32 v237, v240, v241
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[218:225], v[2:9] /*v[258:265]*/, v[82:89] /*v[338:345]*/, v[218:225]
s_set_vgpr_msb 0x500
v_cvt_pk_bf16_f32 v226, v226, v227
v_cvt_pk_bf16_f32 v227, v228, v229
v_cvt_pk_bf16_f32 v228, v230, v231
v_cvt_pk_bf16_f32 v229, v232, v233
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[210:217], v[10:17] /*v[266:273]*/, v[82:89] /*v[338:345]*/, v[210:217]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x502
buffer_store_b128 v[250:253], v171 /*v683*/, s[40:43], null offen
s_set_vgpr_msb 0x200
v_cvt_pk_bf16_f32 v218, v218, v219
v_cvt_pk_bf16_f32 v219, v220, v221
v_cvt_pk_bf16_f32 v220, v222, v223
v_cvt_pk_bf16_f32 v221, v224, v225
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[202:209], v[34:41] /*v[290:297]*/, v[82:89] /*v[338:345]*/, v[202:209]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x503
buffer_store_b128 v[242:245], v76 /*v844*/, s[40:43], null offen
s_set_vgpr_msb 0x300
v_cvt_pk_bf16_f32 v210, v210, v211
v_cvt_pk_bf16_f32 v211, v212, v213
v_cvt_pk_bf16_f32 v212, v214, v215
v_cvt_pk_bf16_f32 v213, v216, v217
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[194:201], v[26:33] /*v[282:289]*/, v[82:89] /*v[338:345]*/, v[194:201]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x503
buffer_store_b128 v[234:237], v77 /*v845*/, s[40:43], null offen
s_set_vgpr_msb 0x300
v_cvt_pk_bf16_f32 v202, v202, v203
v_cvt_pk_bf16_f32 v203, v204, v205
v_cvt_pk_bf16_f32 v204, v206, v207
v_cvt_pk_bf16_f32 v205, v208, v209
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[186:193], v[2:9] /*v[258:265]*/, v[74:81] /*v[330:337]*/, v[186:193]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x503
buffer_store_b128 v[226:229], v78 /*v846*/, s[40:43], null offen
s_set_vgpr_msb 0x300
v_cvt_pk_bf16_f32 v194, v194, v195
v_cvt_pk_bf16_f32 v195, v196, v197
v_cvt_pk_bf16_f32 v196, v198, v199
v_cvt_pk_bf16_f32 v197, v200, v201
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[178:185], v[10:17] /*v[266:273]*/, v[74:81] /*v[330:337]*/, v[178:185]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x503
buffer_store_b128 v[218:221], v80 /*v848*/, s[40:43], null offen
s_set_vgpr_msb 0x300
v_cvt_pk_bf16_f32 v186, v186, v187
v_cvt_pk_bf16_f32 v187, v188, v189
v_cvt_pk_bf16_f32 v188, v190, v191
v_cvt_pk_bf16_f32 v189, v192, v193
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[170:177], v[34:41] /*v[290:297]*/, v[74:81] /*v[330:337]*/, v[170:177]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x503
buffer_store_b128 v[210:213], v84 /*v852*/, s[40:43], null offen
s_set_vgpr_msb 0x300
v_cvt_pk_bf16_f32 v178, v178, v179
v_cvt_pk_bf16_f32 v179, v180, v181
v_cvt_pk_bf16_f32 v180, v182, v183
v_cvt_pk_bf16_f32 v181, v184, v185
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[162:169], v[26:33] /*v[282:289]*/, v[74:81] /*v[330:337]*/, v[162:169]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x503
buffer_store_b128 v[202:205], v85 /*v853*/, s[40:43], null offen
s_set_vgpr_msb 0x300
v_cvt_pk_bf16_f32 v170, v170, v171
v_cvt_pk_bf16_f32 v171, v172, v173
v_cvt_pk_bf16_f32 v172, v174, v175
v_cvt_pk_bf16_f32 v173, v176, v177
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[154:161], v[2:9] /*v[258:265]*/, v[66:73] /*v[322:329]*/, v[154:161]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x503
buffer_store_b128 v[194:197], v86 /*v854*/, s[40:43], null offen
s_set_vgpr_msb 0x300
v_cvt_pk_bf16_f32 v162, v162, v163
v_cvt_pk_bf16_f32 v163, v164, v165
v_cvt_pk_bf16_f32 v164, v166, v167
v_cvt_pk_bf16_f32 v165, v168, v169
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[146:153], v[10:17] /*v[266:273]*/, v[66:73] /*v[322:329]*/, v[146:153]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x503
buffer_store_b128 v[186:189], v81 /*v849*/, s[40:43], null offen
s_set_vgpr_msb 0x300
v_cvt_pk_bf16_f32 v154, v154, v155
v_cvt_pk_bf16_f32 v155, v156, v157
v_cvt_pk_bf16_f32 v156, v158, v159
v_cvt_pk_bf16_f32 v157, v160, v161
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[138:145], v[34:41] /*v[290:297]*/, v[66:73] /*v[322:329]*/, v[138:145]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x503
buffer_store_b128 v[178:181], v87 /*v855*/, s[40:43], null offen
s_set_vgpr_msb 0x300
v_cvt_pk_bf16_f32 v146, v146, v147
v_cvt_pk_bf16_f32 v147, v148, v149
v_cvt_pk_bf16_f32 v148, v150, v151
v_cvt_pk_bf16_f32 v149, v152, v153
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[130:137], v[26:33] /*v[282:289]*/, v[66:73] /*v[322:329]*/, v[130:137]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x503
buffer_store_b128 v[170:173], v88 /*v856*/, s[40:43], null offen
s_set_vgpr_msb 0x300
v_cvt_pk_bf16_f32 v138, v138, v139
v_cvt_pk_bf16_f32 v139, v140, v141
v_cvt_pk_bf16_f32 v140, v142, v143
v_cvt_pk_bf16_f32 v141, v144, v145
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[122:129], v[2:9] /*v[258:265]*/, v[58:65] /*v[314:321]*/, v[122:129]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x503
buffer_store_b128 v[162:165], v89 /*v857*/, s[40:43], null offen
s_set_vgpr_msb 0x300
v_cvt_pk_bf16_f32 v130, v130, v131
v_cvt_pk_bf16_f32 v131, v132, v133
v_cvt_pk_bf16_f32 v132, v134, v135
v_cvt_pk_bf16_f32 v133, v136, v137
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[114:121], v[10:17] /*v[266:273]*/, v[58:65] /*v[314:321]*/, v[114:121]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x503
buffer_store_b128 v[154:157], v82 /*v850*/, s[40:43], null offen
s_set_vgpr_msb 0x300
v_cvt_pk_bf16_f32 v122, v122, v123
v_cvt_pk_bf16_f32 v123, v124, v125
v_cvt_pk_bf16_f32 v124, v126, v127
v_cvt_pk_bf16_f32 v125, v128, v129
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[106:113], v[34:41] /*v[290:297]*/, v[58:65] /*v[314:321]*/, v[106:113]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x503
buffer_store_b128 v[146:149], v90 /*v858*/, s[40:43], null offen
s_set_vgpr_msb 0x300
v_cvt_pk_bf16_f32 v114, v114, v115
v_cvt_pk_bf16_f32 v115, v116, v117
v_cvt_pk_bf16_f32 v116, v118, v119
v_cvt_pk_bf16_f32 v117, v120, v121
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[98:105], v[26:33] /*v[282:289]*/, v[58:65] /*v[314:321]*/, v[98:105]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x503
buffer_store_b128 v[138:141], v91 /*v859*/, s[40:43], null offen
s_set_vgpr_msb 0x300
v_cvt_pk_bf16_f32 v106, v106, v107
v_cvt_pk_bf16_f32 v107, v108, v109
v_cvt_pk_bf16_f32 v108, v110, v111
v_cvt_pk_bf16_f32 v109, v112, v113
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[90:97], v[2:9] /*v[258:265]*/, v[50:57] /*v[306:313]*/, v[90:97]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x503
buffer_store_b128 v[130:133], v92 /*v860*/, s[40:43], null offen
s_set_vgpr_msb 0x300
v_cvt_pk_bf16_f32 v98, v98, v99
v_cvt_pk_bf16_f32 v99, v100, v101
v_cvt_pk_bf16_f32 v100, v102, v103
v_cvt_pk_bf16_f32 v101, v104, v105
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[82:89], v[10:17] /*v[266:273]*/, v[50:57] /*v[306:313]*/, v[82:89]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x503
buffer_store_b128 v[122:125], v83 /*v851*/, s[40:43], null offen
s_set_vgpr_msb 0x300
v_cvt_pk_bf16_f32 v90, v90, v91
v_cvt_pk_bf16_f32 v91, v92, v93
v_cvt_pk_bf16_f32 v92, v94, v95
v_cvt_pk_bf16_f32 v93, v96, v97
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[74:81], v[34:41] /*v[290:297]*/, v[50:57] /*v[306:313]*/, v[74:81]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x503
buffer_store_b128 v[114:117], v93 /*v861*/, s[40:43], null offen
s_set_vgpr_msb 0x300
v_cvt_pk_bf16_f32 v82, v82, v83
v_cvt_pk_bf16_f32 v83, v84, v85
v_cvt_pk_bf16_f32 v84, v86, v87
v_cvt_pk_bf16_f32 v85, v88, v89
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[66:73], v[26:33] /*v[282:289]*/, v[50:57] /*v[306:313]*/, v[66:73]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x503
buffer_store_b128 v[106:109], v94 /*v862*/, s[40:43], null offen
s_set_vgpr_msb 0x300
v_cvt_pk_bf16_f32 v74, v74, v75
v_cvt_pk_bf16_f32 v75, v76, v77
v_cvt_pk_bf16_f32 v76, v78, v79
v_cvt_pk_bf16_f32 v77, v80, v81
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[58:65], v[2:9] /*v[258:265]*/, v[42:49] /*v[298:305]*/, v[58:65]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x503
buffer_store_b128 v[98:101], v95 /*v863*/, s[40:43], null offen
s_set_vgpr_msb 0x300
v_cvt_pk_bf16_f32 v66, v66, v67
v_cvt_pk_bf16_f32 v67, v68, v69
v_cvt_pk_bf16_f32 v68, v70, v71
v_cvt_pk_bf16_f32 v69, v72, v73
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[50:57], v[10:17] /*v[266:273]*/, v[42:49] /*v[298:305]*/, v[50:57]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x502
buffer_store_b128 v[90:93], v167 /*v679*/, s[40:43], null offen
s_set_vgpr_msb 0x200
v_cvt_pk_bf16_f32 v58, v58, v59
v_cvt_pk_bf16_f32 v59, v60, v61
v_cvt_pk_bf16_f32 v60, v62, v63
v_cvt_pk_bf16_f32 v61, v64, v65
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[42:49], v[34:41] /*v[290:297]*/, v[42:49] /*v[298:305]*/, v[42:49]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x503
buffer_store_b128 v[82:85], v96 /*v864*/, s[40:43], null offen
s_set_vgpr_msb 0x300
v_cvt_pk_bf16_f32 v50, v50, v51
v_cvt_pk_bf16_f32 v51, v52, v53
v_cvt_pk_bf16_f32 v52, v54, v55
v_cvt_pk_bf16_f32 v53, v56, v57
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[34:41], v[26:33] /*v[282:289]*/, v[42:49] /*v[298:305]*/, v[34:41]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x502
buffer_store_b128 v[74:77], v170 /*v682*/, s[40:43], null offen
s_set_vgpr_msb 0x200
v_cvt_pk_bf16_f32 v42, v42, v43
v_cvt_pk_bf16_f32 v43, v44, v45
v_cvt_pk_bf16_f32 v44, v46, v47
v_cvt_pk_bf16_f32 v45, v48, v49
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[26:33], v[2:9] /*v[258:265]*/, v[18:25] /*v[274:281]*/, v[26:33]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x502
buffer_store_b128 v[66:69], v169 /*v681*/, s[40:43], null offen
s_set_vgpr_msb 0x200
v_cvt_pk_bf16_f32 v34, v34, v35
v_cvt_pk_bf16_f32 v35, v36, v37
v_cvt_pk_bf16_f32 v36, v38, v39
v_cvt_pk_bf16_f32 v37, v40, v41
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[18:25], v[10:17] /*v[266:273]*/, v[18:25] /*v[274:281]*/, v[18:25]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x502
buffer_store_b128 v[58:61], v165 /*v677*/, s[40:43], null offen
s_set_vgpr_msb 0x200
v_cvt_pk_bf16_f32 v26, v26, v27
v_cvt_pk_bf16_f32 v27, v28, v29
v_cvt_pk_bf16_f32 v28, v30, v31
v_cvt_pk_bf16_f32 v29, v32, v33
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[10:17], v[34:41] /*v[290:297]*/, v[18:25] /*v[274:281]*/, v[10:17]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x502
buffer_store_b128 v[50:53], v168 /*v680*/, s[40:43], null offen
s_set_vgpr_msb 0x200
v_cvt_pk_bf16_f32 v18, v18, v19
v_cvt_pk_bf16_f32 v19, v20, v21
v_cvt_pk_bf16_f32 v20, v22, v23
v_cvt_pk_bf16_f32 v21, v24, v25
s_set_vgpr_msb 5
v_wmma_f32_16x16x32_bf16 v[2:9], v[26:33] /*v[282:289]*/, v[18:25] /*v[274:281]*/, v[2:9]
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 0x502
buffer_store_b128 v[42:45], v166 /*v678*/, s[40:43], null offen
s_set_vgpr_msb 0x200
v_cvt_pk_bf16_f32 v10, v10, v11
v_cvt_pk_bf16_f32 v11, v12, v13
v_cvt_pk_bf16_f32 v12, v14, v15
v_cvt_pk_bf16_f32 v13, v16, v17
s_wait_alu depctr_va_vdst(14)
s_set_vgpr_msb 2
buffer_store_b128 v[34:37], v164 /*v676*/, s[40:43], null offen
s_set_vgpr_msb 0x200
v_cvt_pk_bf16_f32 v2, v2, v3
v_cvt_pk_bf16_f32 v3, v4, v5
v_cvt_pk_bf16_f32 v4, v6, v7
v_cvt_pk_bf16_f32 v5, v8, v9
s_wait_alu depctr_va_vdst(13)
buffer_store_b128 v[26:29], v0, s[40:43], null offen
s_wait_alu depctr_va_vdst(8)
buffer_store_b128 v[18:21], v1, s[40:43], null offen
s_wait_alu depctr_va_vdst(4)
s_set_vgpr_msb 2
buffer_store_b128 v[10:13], v163 /*v675*/, s[40:43], null offen
s_wait_alu depctr_va_vdst(0)
buffer_store_b128 v[2:5], v162 /*v674*/, s[40:43], null offen
s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
s_endpgm
"""
