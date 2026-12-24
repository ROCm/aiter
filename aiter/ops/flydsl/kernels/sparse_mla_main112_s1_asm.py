# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Complete native source literal and the exact metadata7 source schedule."""

from .sparse_mla_main112_s1_metadata_schedule import reorder_native_metadata

RAW_ASM_BODY = r"""    s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 25, 1), 1
    s_mov_b64 s[64:65], 0
    v_nop
    global_prefetch_b8 v0, s[64:65] scope:SCOPE_SE
    s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2
    s_bfe_u32 s5, ttmp6, 0x4000c
    s_and_b32 s3, ttmp6, 15
    s_add_co_i32 s5, s5, 1
    s_bfe_u32 s6, ttmp6, 0x40010
    s_mul_i32 s5, ttmp9, s5
    s_add_co_i32 s6, s6, 1
    s_add_co_i32 s3, s3, s5
    v_readfirstlane_b32 s5, v0
    s_bfe_u32 s7, ttmp6, 0x40004
    s_clause 0x2
    s_load_b512 s[36:51], s[0:1], 0x0 nv
    s_load_b32 s33, s[0:1], 0x4c nv
    s_load_b128 s[88:91], s[0:1], 0x54 nv
    s_mul_i32 s6, ttmp7, s6
    s_getreg_b32 s9, hwreg(HW_REG_IB_STS2, 6, 4)
    s_add_co_i32 s7, s7, s6
    s_lshr_b32 s5, s5, 5
    s_cmp_eq_u32 s9, 0
    s_mov_b32 s2, 0
    s_cselect_b32 s6, ttmp9, s3
    s_cselect_b32 s3, ttmp7, s7
    s_movk_i32 s10, 0x200
    s_mov_b32 s84, 1
    s_lshl_b32 s85, s5, 16
    s_lshl_b32 s3, s3, 6
    s_mov_b32 s8, 16
    s_ashr_i32 s7, s6, 31
    s_lshl4_add_u32 s66, s5, s3
    s_lshl_b64 s[14:15], s[6:7], 2
    s_sub_co_u32 s3, s10, s2
    s_max_i32 s16, s3, 0
    s_lshl_b32 s5, s16, 16
    s_wait_kmcnt 0x0
    s_ashr_i32 s19, s90, 31
    s_ashr_i32 s35, s91, 31
    s_mov_b32 s18, s90
    s_sub_co_u32 s3, s33, s66
    s_mul_u64 s[6:7], s[18:19], s[6:7]
    s_mov_b32 s18, s91
    s_mov_b32 s67, s2
    s_mov_b32 s19, s35
    s_max_i32 s17, s3, 0
    s_add_nc_u64 s[12:13], s[46:47], s[14:15]
    s_lshl_b64 s[46:47], s[6:7], 1
    s_lshr_b32 s3, s17, 16
    s_add_nc_u64 s[20:21], s[36:37], s[46:47]
    s_lshr_b64 s[6:7], s[16:17], 16
    s_or_b32 s7, s3, 0x2000000
    s_mov_b32 s4, 0x7d10000
    s_mul_u64 s[16:17], s[66:67], s[18:19]
    s_mov_b32 s11, s2
    s_lshl_b64 s[16:17], s[16:17], 1
    s_and_b32 s10, s35, 0xffff
    s_add_nc_u64 s[86:87], s[16:17], s[20:21]
    s_mov_b32 s9, s91
    s_and_b32 s3, s87, 0x1ffffff
    s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1
    s_or_b32 s87, s3, 0x80000000
    s_set_vgpr_msb 64
    v_and_b32_e32 v205 , 16, v0
    tensor_load_to_lds s[84:87], s[4:11] scope:SCOPE_DEV
    v_and_b32_e32 v204 , 15, v0
    s_set_vgpr_msb 0x4004
    v_dual_mov_b32 v97, 0 :: v_dual_mov_b32 v252, 0xff7fffff
    v_or_b32_e32 v226, s85, v205
    s_add_nc_u64 s[14:15], s[50:51], s[14:15]
    v_dual_mov_b32 v96, 0 :: v_dual_mov_b32 v95, 0
    v_dual_mov_b32 v94, 0 :: v_dual_mov_b32 v93, 0
    v_mad_u32_u24 v226, 0x410, v204 , v226
    v_dual_mov_b32 v92, 0 :: v_dual_mov_b32 v91, 0
    v_dual_mov_b32 v90, 0 :: v_dual_mov_b32 v89, 0
    v_dual_mov_b32 v88, 0 :: v_dual_mov_b32 v87, 0
    v_dual_mov_b32 v86, 0 :: v_dual_mov_b32 v85, 0
    v_dual_mov_b32 v84, 0 :: v_dual_mov_b32 v83, 0
    v_dual_mov_b32 v82, 0 :: v_dual_mov_b32 v81, 0
    v_dual_mov_b32 v80, 0 :: v_dual_mov_b32 v79, 0
    v_dual_mov_b32 v78, 0 :: v_dual_mov_b32 v77, 0
    v_dual_mov_b32 v76, 0 :: v_dual_mov_b32 v75, 0
    v_dual_mov_b32 v74, 0 :: v_dual_mov_b32 v73, 0
    v_dual_mov_b32 v72, 0 :: v_dual_mov_b32 v71, 0
    v_dual_mov_b32 v70, 0 :: v_dual_mov_b32 v69, 0
    v_dual_mov_b32 v68, 0 :: v_dual_mov_b32 v67, 0
    v_dual_mov_b32 v66, 0 :: v_dual_mov_b32 v33, 0
    v_dual_mov_b32 v32, 0 :: v_dual_mov_b32 v31, 0
    v_dual_mov_b32 v30, 0 :: v_dual_mov_b32 v29, 0
    v_dual_mov_b32 v28, 0 :: v_dual_mov_b32 v27, 0
    v_dual_mov_b32 v26, 0 :: v_dual_mov_b32 v25, 0
    v_dual_mov_b32 v24, 0 :: v_dual_mov_b32 v23, 0
    v_dual_mov_b32 v22, 0 :: v_dual_mov_b32 v21, 0
    v_dual_mov_b32 v20, 0 :: v_dual_mov_b32 v19, 0
    v_dual_mov_b32 v18, 0 :: v_dual_mov_b32 v17, 0
    v_dual_mov_b32 v16, 0 :: v_dual_mov_b32 v15, 0
    v_dual_mov_b32 v14, 0 :: v_dual_mov_b32 v13, 0
    v_dual_mov_b32 v12, 0 :: v_dual_mov_b32 v11, 0
    v_dual_mov_b32 v10, 0 :: v_dual_mov_b32 v9, 0
    v_dual_mov_b32 v8, 0 :: v_dual_mov_b32 v7, 0
    v_dual_mov_b32 v6, 0 :: v_dual_mov_b32 v5, 0
    v_dual_mov_b32 v4, 0 :: v_dual_mov_b32 v3, 0
    v_dual_mov_b32 v2, 0 :: v_dual_mov_b32 v65, 0
    v_dual_mov_b32 v64, 0 :: v_dual_mov_b32 v63, 0
    v_dual_mov_b32 v62, 0 :: v_dual_mov_b32 v61, 0
    v_dual_mov_b32 v60, 0 :: v_dual_mov_b32 v59, 0
    v_dual_mov_b32 v58, 0 :: v_dual_mov_b32 v57, 0
    v_dual_mov_b32 v56, 0 :: v_dual_mov_b32 v55, 0
    v_dual_mov_b32 v54, 0 :: v_dual_mov_b32 v53, 0
    v_dual_mov_b32 v52, 0 :: v_dual_mov_b32 v51, 0
    v_dual_mov_b32 v50, 0 :: v_dual_mov_b32 v49, 0
    v_dual_mov_b32 v48, 0 :: v_dual_mov_b32 v47, 0
    v_dual_mov_b32 v46, 0 :: v_dual_mov_b32 v45, 0
    v_dual_mov_b32 v44, 0 :: v_dual_mov_b32 v43, 0
    v_dual_mov_b32 v42, 0 :: v_dual_mov_b32 v41, 0
    v_dual_mov_b32 v40, 0 :: v_dual_mov_b32 v39, 0
    v_dual_mov_b32 v38, 0 :: v_dual_mov_b32 v37, 0
    v_dual_mov_b32 v36, 0 :: v_dual_mov_b32 v35, 0
    v_dual_mov_b32 v34, 0 :: v_dual_mov_b32 v129, 0
    v_dual_mov_b32 v128, 0 :: v_dual_mov_b32 v127, 0
    v_dual_mov_b32 v126, 0 :: v_dual_mov_b32 v125, 0
    v_dual_mov_b32 v124, 0 :: v_dual_mov_b32 v123, 0
    v_dual_mov_b32 v122, 0 :: v_dual_mov_b32 v121, 0
    v_dual_mov_b32 v120, 0 :: v_dual_mov_b32 v119, 0
    v_dual_mov_b32 v118, 0 :: v_dual_mov_b32 v117, 0
    v_dual_mov_b32 v116, 0 :: v_dual_mov_b32 v115, 0
    v_dual_mov_b32 v114, 0 :: v_dual_mov_b32 v113, 0
    v_dual_mov_b32 v112, 0 :: v_dual_mov_b32 v111, 0
    v_dual_mov_b32 v110, 0 :: v_dual_mov_b32 v109, 0
    v_dual_mov_b32 v108, 0 :: v_dual_mov_b32 v107, 0
    v_dual_mov_b32 v106, 0 :: v_dual_mov_b32 v105, 0
    v_dual_mov_b32 v104, 0 :: v_dual_mov_b32 v103, 0
    v_dual_mov_b32 v102, 0 :: v_dual_mov_b32 v101, 0
    v_dual_mov_b32 v100, 0 :: v_dual_mov_b32 v99, 0
    v_dual_mov_b32 v98, 0 :: v_dual_mov_b32 v161, 0
    v_dual_mov_b32 v160, 0 :: v_dual_mov_b32 v159, 0
    v_dual_mov_b32 v158, 0 :: v_dual_mov_b32 v157, 0
    v_dual_mov_b32 v156, 0 :: v_dual_mov_b32 v155, 0
    v_dual_mov_b32 v154, 0 :: v_dual_mov_b32 v153, 0
    v_dual_mov_b32 v152, 0 :: v_dual_mov_b32 v151, 0
    v_dual_mov_b32 v150, 0 :: v_dual_mov_b32 v149, 0
    v_dual_mov_b32 v148, 0 :: v_dual_mov_b32 v147, 0
    v_dual_mov_b32 v146, 0 :: v_dual_mov_b32 v145, 0
    v_dual_mov_b32 v144, 0 :: v_dual_mov_b32 v143, 0
    v_dual_mov_b32 v142, 0 :: v_dual_mov_b32 v141, 0
    v_dual_mov_b32 v140, 0 :: v_dual_mov_b32 v139, 0
    v_dual_mov_b32 v138, 0 :: v_dual_mov_b32 v137, 0
    v_dual_mov_b32 v136, 0 :: v_dual_mov_b32 v135, 0
    v_dual_mov_b32 v134, 0 :: v_dual_mov_b32 v133, 0
    v_dual_mov_b32 v132, 0 :: v_dual_mov_b32 v131, 0
    v_dual_mov_b32 v130, 0 :: v_dual_mov_b32 v225, 0
    v_dual_mov_b32 v224, 0 :: v_dual_mov_b32 v223, 0
    v_dual_mov_b32 v222, 0 :: v_dual_mov_b32 v221, 0
    v_dual_mov_b32 v220, 0 :: v_dual_mov_b32 v219, 0
    v_dual_mov_b32 v218, 0 :: v_dual_mov_b32 v217, 0
    v_dual_mov_b32 v216, 0 :: v_dual_mov_b32 v215, 0
    v_dual_mov_b32 v214, 0 :: v_dual_mov_b32 v213, 0
    v_dual_mov_b32 v212, 0 :: v_dual_mov_b32 v211, 0
    v_dual_mov_b32 v210, 0 :: v_dual_mov_b32 v209, 0
    v_dual_mov_b32 v208, 0 :: v_dual_mov_b32 v207, 0
    v_dual_mov_b32 v206, 0 :: v_dual_mov_b32 v205, 0
    v_dual_mov_b32 v204, 0 :: v_dual_mov_b32 v203, 0
    v_dual_mov_b32 v202, 0 :: v_dual_mov_b32 v201, 0
    v_dual_mov_b32 v200, 0 :: v_dual_mov_b32 v199, 0
    v_dual_mov_b32 v198, 0 :: v_dual_mov_b32 v197, 0
    v_dual_mov_b32 v196, 0 :: v_dual_mov_b32 v195, 0
    v_dual_mov_b32 v194, 0 :: v_dual_mov_b32 v193, 0
    s_set_vgpr_msb 0x440
    v_dual_mov_b32 v33 , 0 :: v_dual_mov_b32 v32 , 0
    v_dual_mov_b32 v31 , 0 :: v_dual_mov_b32 v30 , 0
    v_dual_mov_b32 v29 , 0 :: v_dual_mov_b32 v28 , 0
    v_dual_mov_b32 v27 , 0 :: v_dual_mov_b32 v26 , 0
    v_dual_mov_b32 v25 , 0 :: v_dual_mov_b32 v24 , 0
    v_dual_mov_b32 v23 , 0 :: v_dual_mov_b32 v22 , 0
    v_dual_mov_b32 v21 , 0 :: v_dual_mov_b32 v20 , 0
    v_dual_mov_b32 v19 , 0 :: v_dual_mov_b32 v18 , 0
    v_dual_mov_b32 v17 , 0 :: v_dual_mov_b32 v16 , 0
    v_dual_mov_b32 v15 , 0 :: v_dual_mov_b32 v14 , 0
    v_dual_mov_b32 v13 , 0 :: v_dual_mov_b32 v12 , 0
    v_dual_mov_b32 v11 , 0 :: v_dual_mov_b32 v10 , 0
    v_dual_mov_b32 v9 , 0 :: v_dual_mov_b32 v8 , 0
    v_dual_mov_b32 v7 , 0 :: v_dual_mov_b32 v6 , 0
    v_dual_mov_b32 v5 , 0 :: v_dual_mov_b32 v4 , 0
    v_dual_mov_b32 v3 , 0 :: v_dual_mov_b32 v2 , 0
    s_set_vgpr_msb 0x4000
    v_dual_mov_b32 v192, 0 :: v_dual_mov_b32 v191, 0
    v_dual_mov_b32 v190, 0 :: v_dual_mov_b32 v189, 0
    v_dual_mov_b32 v188, 0 :: v_dual_mov_b32 v187, 0
    v_dual_mov_b32 v186, 0 :: v_dual_mov_b32 v185, 0
    v_dual_mov_b32 v184, 0 :: v_dual_mov_b32 v183, 0
    v_dual_mov_b32 v182, 0 :: v_dual_mov_b32 v181, 0
    v_dual_mov_b32 v180, 0 :: v_dual_mov_b32 v179, 0
    v_dual_mov_b32 v178, 0 :: v_dual_mov_b32 v177, 0
    v_dual_mov_b32 v176, 0 :: v_dual_mov_b32 v175, 0
    v_dual_mov_b32 v174, 0 :: v_dual_mov_b32 v173, 0
    v_dual_mov_b32 v172, 0 :: v_dual_mov_b32 v171, 0
    v_dual_mov_b32 v170, 0 :: v_dual_mov_b32 v169, 0
    v_dual_mov_b32 v168, 0 :: v_dual_mov_b32 v167, 0
    v_dual_mov_b32 v166, 0 :: v_dual_mov_b32 v165, 0
    v_dual_mov_b32 v164, 0 :: v_dual_mov_b32 v163, 0
    v_dual_mov_b32 v162, 0 :: v_dual_mov_b32 v1, 0
    v_bfe_u32 v253, v0, 4, 1
    s_set_vgpr_msb 0x44
    v_mul_u32_u24_e32 v1 , 0x410, v204
    s_mov_b32 s34, s91
    s_wait_tensorcnt 0x0
    s_wait_alu depctr_va_vdst(14)
    s_set_vgpr_msb 0x4400
    ds_load_b128 v[240:243], v226 offset:992
    s_set_vgpr_msb 64
    ds_load_b128 v[174:177] , v226
    ds_load_b128 v[178:181] , v226 offset:32
    ds_load_b128 v[166:169] , v226 offset:64
    ds_load_b128 v[170:173] , v226 offset:96
    ds_load_b128 v[158:161] , v226 offset:128
    ds_load_b128 v[162:165] , v226 offset:160
    ds_load_b128 v[150:153] , v226 offset:192
    ds_load_b128 v[154:157] , v226 offset:224
    ds_load_b128 v[142:145] , v226 offset:256
    ds_load_b128 v[146:149] , v226 offset:288
    ds_load_b128 v[134:137] , v226 offset:320
    ds_load_b128 v[138:141] , v226 offset:352
    ds_load_b128 v[126:129] , v226 offset:384
    ds_load_b128 v[130:133] , v226 offset:416
    ds_load_b128 v[118:121] , v226 offset:448
    ds_load_b128 v[122:125] , v226 offset:480
    ds_load_b128 v[110:113] , v226 offset:512
    ds_load_b128 v[114:117] , v226 offset:544
    ds_load_b128 v[102:105] , v226 offset:576
    ds_load_b128 v[106:109] , v226 offset:608
    ds_load_b128 v[94:97] , v226 offset:640
    ds_load_b128 v[98:101] , v226 offset:672
    ds_load_b128 v[86:89] , v226 offset:704
    ds_load_b128 v[90:93] , v226 offset:736
    ds_load_b128 v[78:81] , v226 offset:768
    ds_load_b128 v[82:85] , v226 offset:800
    ds_load_b128 v[70:73] , v226 offset:832
    ds_load_b128 v[74:77] , v226 offset:864
    s_set_vgpr_msb 0x4000
    ds_load_b128 v[244:247], v226 offset:896
    ds_load_b128 v[248:251], v226 offset:928
    ds_load_b128 v[236:239], v226 offset:960
    s_wait_dscnt 0x0
    s_barrier_signal -1
    s_barrier_wait 0xffff
    s_wait_alu depctr_vm_vsrc(0)
    s_clause 0x1
    global_load_b64 v[226:227], v97, s[12:13]
    global_load_b64 v[228:229], v97, s[14:15]
    s_wait_loadcnt 0x1
    v_readfirstlane_b32 s4, v226
    v_readfirstlane_b32 s3, v227
    s_wait_loadcnt 0x0
    v_readfirstlane_b32 s6, v228
    v_readfirstlane_b32 s5, v229
    s_sub_co_i32 s67, s3, s4
    s_sub_co_i32 s84, s5, s6
    s_add_co_i32 s3, s67, 63
    s_add_co_i32 s5, s84, 63
    s_ashr_i32 s7, s3, 31
    s_ashr_i32 s8, s5, 31
    s_lshr_b32 s7, s7, 26
    s_lshr_b32 s8, s8, 26
    s_add_co_i32 s3, s3, s7
    s_add_co_i32 s5, s5, s8
    s_ashr_i32 s98, s3, 6
    s_ashr_i32 s100, s5, 6
    s_add_co_i32 s100, s100, s98
    s_cmp_lt_i32 s100, 1
    s_cbranch_scc1 7819
    s_load_b64 s[92:93], s[0:1], 0x64 nv
    s_ashr_i32 s5, s4, 31
    s_wait_xcnt 0x0
    s_load_b64 s[0:1], s[0:1], 0x40 nv
    s_ashr_i32 s7, s6, 31
    s_lshl_b64 s[4:5], s[4:5], 2
    v_readfirstlane_b32 s8, v0
    s_lshl_b32 s3, s67, 27
    s_lshl_b64 s[6:7], s[6:7], 2
    s_add_nc_u64 s[4:5], s[48:49], s[4:5]
    s_bfe_u32 s101, s67, 0x190005
    s_or_b64 s[64:65], s[4:5], s[2:3]
    s_lshl_b32 s3, s84, 27
    s_and_b32 s78, 32, s8
    s_bfe_u32 s102, s84, 0x190005
    s_lshr_b32 s9, s8, 5
    s_lshr_b32 s4, s8, 6
    s_mov_b32 s72, 8
    s_mul_i32 s4, s4, 0x28000
    s_wait_kmcnt 0x0
    s_mov_b32 s94, s92
    s_add_nc_u64 s[0:1], s[0:1], s[6:7]
    s_or_b64 s[86:87], s[0:1], s[2:3]
    s_cmp_lg_u32 s78, 0
    s_cselect_b32 s77, -1, 0
    s_and_b32 s0, s77, exec_lo
    s_cselect_b32 s0, 0x4100, 0
    s_or_b32 s37, s4, s0
    s_cmp_gt_i32 s67, 0
    s_cselect_b32 s53, 0, s98
    s_cselect_b32 s90, s38, s40
    s_cselect_b32 s91, s39, s41
    s_cselect_b32 s1, s88, s89
    s_cselect_b32 s7, 0, 0
    s_cselect_b32 s6, s101, s102
    s_cselect_b32 s5, s65, s87
    s_cselect_b32 s4, s64, s86
    s_cselect_b32 s76, s67, s84
    s_lshl_b32 s103, s9, 6
    s_lshl_b32 s0, s53, 8
    s_set_vgpr_msb 64
    v_writelane_b32 v0 , s1, 0
    s_sub_co_u32 s1, s1, s2
    s_sub_co_i32 s0, s103, s0
    s_max_i32 s97, s1, 0
    s_cmp_gt_i32 s67, 64
    s_buffer_load_b512 s[16:31], s[4:7], s0 offset:0x0 nv
    s_cselect_b32 s51, -1, 0
    s_wait_kmcnt 0x0
    s_and_b32 s0, s51, exec_lo
    s_cselect_b32 s54, 0, s98
    s_cselect_b32 s59, 0, 0
    s_cselect_b32 s58, s101, s102
    s_cselect_b32 s57, s65, s87
    s_cselect_b32 s56, s64, s86
    s_lshl_b32 s104, s9, 4
    s_lshl_b32 s0, s53, 6
    s_sub_co_i32 s36, s76, s104
    s_add_co_i32 s52, s103, 0x100
    s_lshl_b32 s1, s54, 8
    s_add_co_i32 s36, s36, s0
    s_sub_co_i32 s38, s52, s1
    s_cmp_gt_i32 s36, 15
    s_buffer_load_b512 s[0:15], s[56:59], s38 offset:0x0 nv
    s_cselect_b32 s38, -1, 0
    s_add_co_i32 s39, s67, 0x7e
    s_cmp_gt_u32 s39, 0x7e
    s_cselect_b32 s39, -1, 0
    s_and_b32 s38, s39, s38
    s_and_b32 vcc_lo, exec_lo, s38
    s_set_vgpr_msb 0x4000
    s_cbranch_vccz 8452
    s_ashr_i32 s95, s92, 31
    s_and_b32 s38, s91, 0x1ffffff
    s_lshr_b32 s55, s97, 16
    s_movk_i32 s48, 0x200
    s_mov_b32 s75, 0
    s_sub_co_u32 s56, s48, s75
    s_max_i32 s96, s56, 0
    s_lshr_b64 s[70:71], s[96:97], 16
    s_add_co_i32 s49, s37, 0x2080
    s_or_b32 s39, s38, 0x80000000
    s_and_b32 s74, s95, 0xffff
    s_lshl_b32 s69, s96, 16
    s_or_b32 s71, s55, 0x2000000
    s_and_b32 s51, s51, exec_lo
    s_cselect_b32 s51, s67, s84
    s_mov_b32 s36, 0xc0000001
    s_lshl_b32 s54, s54, 6
    s_sub_co_i32 s51, s51, s104
    s_mov_b32 s68, 0x7d10000
    s_mov_b32 s38, s90
    s_mov_b32 s73, s94
    s_mov_b32 s50, s90
    s_mov_b32 s48, s36
    s_add_co_i32 s54, s54, s51
    s_mov_b32 s51, s39
    tensor_load_to_lds s[36:39], s[68:75], s[16:19], s[20:23]
    s_wait_tensorcnt 0xa
    tensor_load_to_lds s[48:51], s[68:75], s[24:27], s[28:31]
    s_sub_co_i32 s19, s54, 64
    s_wait_kmcnt 0x0
    s_cmp_gt_i32 s19, 15
    s_cselect_b32 s17, -1, 0
    s_add_co_i32 s18, s67, -1
    s_cmp_lt_u32 s18, 64
    s_cselect_b32 s16, -1, 0
    s_cmp_gt_u32 s18, 63
    s_cselect_b32 s18, -1, 0
    s_and_b32 s17, s18, s17
    s_and_b32 vcc_lo, exec_lo, s17
    s_cbranch_vccz 8438
    s_mov_b64 s[72:73], s[94:95]
    s_mov_b32 s18, s90
    s_sub_co_i32 s20, 0, s53
    s_and_b32 s16, s77, exec_lo
    s_movk_i32 s17, 0x200
    s_mov_b32 s31, 0
    s_cselect_b32 s75, 0x28000, 0
    s_sub_co_u32 s17, s17, s31
    s_max_i32 s96, s17, 0
    s_lshr_b64 s[26:27], s[96:97], 16
    s_mov_b32 s19, s39
    s_mov_b32 s29, s72
    s_mov_b32 s16, 0xc0000001
    s_mov_b32 s28, 8
    s_mov_b32 s24, 0x7d10000
    s_add_co_i32 s17, s37, 0x8200
    s_and_b32 s30, s73, 0xffff
    s_lshl_b32 s25, s96, 16
    s_mov_b32 s27, s71
    s_set_vgpr_msb 4
    v_or_b32_e32 v1, s75, v205
    s_wait_tensorcnt 0xa
    tensor_load_to_lds s[16:19], s[24:31], s[0:3], s[4:7]
    s_add_co_i32 s17, s37, 0xa280
    s_cmp_gt_i32 s67, 0x80
    s_wait_tensorcnt 0xa
    tensor_load_to_lds s[16:19], s[24:31], s[8:11], s[12:15]
    s_cselect_b32 s0, 0, s98
    s_cselect_b32 s27, 0, 0
    s_cselect_b32 s26, s101, s102
    s_cselect_b32 s25, s65, s87
    s_cselect_b32 s24, s64, s86
    s_cselect_b32 s1, s67, s84
    s_lshl_b32 s2, s0, 8
    s_lshl_b32 s0, s0, 6
    s_sub_co_i32 s1, s1, s104
    s_sub_co_i32 s2, s52, s2
    s_add_co_i32 s19, s0, s1
    s_add_co_i32 s16, s2, 0x100
    s_buffer_load_b512 s[0:15], s[24:27], s16 offset:0x0 nv
    s_wait_tensorcnt 0x2
    s_barrier_signal -1
    v_add_nc_u32_e32 v1, v1, v1
    s_addk_co_i32 s19, 0xff80
    s_cmp_gt_i32 s19, 15
    s_cselect_b32 s16, -1, 0
    s_add_co_i32 s17, s67, 0xffffffbf
    s_cmp_lt_u32 s17, 64
    s_cselect_b32 s21, -1, 0
    s_cmp_gt_u32 s17, 63
    s_cselect_b32 s17, -1, 0
    s_barrier_wait 0xffff
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x480
    ds_load_b128 v[0:3] , v1
    ds_load_b128 v[4:7] , v1 offset:32
    ds_load_b128 v[8:11] , v1 offset:64
    ds_load_b128 v[12:15] , v1 offset:96
    ds_load_b128 v[16:19] , v1 offset:128
    ds_load_b128 v[20:23] , v1 offset:160
    ds_load_b128 v[24:27] , v1 offset:192
    ds_load_b128 v[28:31] , v1 offset:224
    ds_load_b128 v[32:35] , v1 offset:256
    ds_load_b128 v[36:39] , v1 offset:288
    ds_load_b128 v[40:43] , v1 offset:320
    ds_load_b128 v[44:47] , v1 offset:352
    ds_load_b128 v[48:51] , v1 offset:384
    ds_load_b128 v[52:55] , v1 offset:416
    ds_load_b128 v[56:59] , v1 offset:448
    ds_load_b128 v[60:63] , v1 offset:480
    ds_load_b128 v[64:67] , v1 offset:512
    ds_load_b128 v[68:71] , v1 offset:544
    ds_load_b128 v[72:75] , v1 offset:576
    ds_load_b128 v[76:79] , v1 offset:608
    ds_load_b128 v[80:83] , v1 offset:640
    ds_load_b128 v[84:87] , v1 offset:672
    ds_load_b128 v[88:91] , v1 offset:704
    ds_load_b128 v[92:95] , v1 offset:736
    ds_load_b128 v[96:99] , v1 offset:768
    ds_load_b128 v[100:103] , v1 offset:800
    ds_load_b128 v[104:107] , v1 offset:832
    ds_load_b128 v[108:111] , v1 offset:864
    ds_load_b128 v[112:115] , v1 offset:896
    ds_load_b128 v[116:119] , v1 offset:928
    ds_load_b128 v[120:123] , v1 offset:960
    ds_load_b128 v[124:127] , v1 offset:992
    s_and_b32 s16, s17, s16
    s_wait_kmcnt 0x0
    s_and_b32 vcc_lo, exec_lo, s16
    s_set_vgpr_msb 0x8000
    s_cbranch_vccz 8367
    s_mov_b32 s29, s72
    s_movk_i32 s21, 0x200
    s_sub_co_u32 s21, s21, s31
    s_max_i32 s96, s21, 0
    s_lshr_b64 s[26:27], s[96:97], 16
    s_mov_b32 s19, s39
    s_add_co_i32 s17, s37, 0x10400
    s_mov_b32 s16, 0xc0000001
    s_mov_b32 s24, 0x7d10000
    s_mov_b32 s27, s71
    s_lshl_b32 s25, s96, 16
    s_lshl_b32 s21, s98, 8
    tensor_load_to_lds s[16:19], s[24:31], s[0:3], s[4:7]
    s_add_co_i32 s17, s37, 0x12480
    s_set_vgpr_msb 6
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[0:7] , v[174:181] , 0
    s_sub_co_i32 s36, 0x28000, s75
    s_wait_tensorcnt 0xa
    tensor_load_to_lds s[16:19], s[24:31], s[8:11], s[12:15]
    s_sub_co_i32 s21, 0x300, s21
    s_cmp_gt_i32 s67, 0xc0
    s_cselect_b32 s4, 0x300, s21
    s_cselect_b32 s3, 0, 0
    s_cselect_b32 s2, s101, s102
    s_cselect_b32 s1, s65, s87
    s_cselect_b32 s0, s64, s86
    s_add_co_i32 s4, s103, s4
    s_buffer_load_b512 s[48:63], s[0:3], s4 offset:0x0 nv
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[18:25], v[8:15] , v[166:173] , v[18:25]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[128:131] , v1 offset:16640
    ds_load_b128 v[132:135] , v1 offset:16672
    ds_load_b128 v[244:247] , v1 offset:17568
    ds_load_b128 v[240:243] , v1 offset:17536
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[16:23] , v[158:165] , v[18:25]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[136:139] , v1 offset:16704
    ds_load_b128 v[140:143] , v1 offset:16736
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[24:31] , v[150:157] , v[18:25]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[144:147] , v1 offset:16768
    ds_load_b128 v[148:151] , v1 offset:16800
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[32:39] , v[142:149] , v[18:25]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[152:155] , v1 offset:16832
    ds_load_b128 v[156:159] , v1 offset:16864
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[40:47] , v[134:141] , v[18:25]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[160:163] , v1 offset:16896
    ds_load_b128 v[164:167] , v1 offset:16928
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[48:55] , v[126:133] , v[18:25]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[168:171] , v1 offset:16960
    ds_load_b128 v[172:175] , v1 offset:16992
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[56:63] , v[118:125] , v[18:25]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[176:179] , v1 offset:17024
    ds_load_b128 v[180:183] , v1 offset:17056
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[64:71] , v[110:117] , v[18:25]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[184:187] , v1 offset:17088
    ds_load_b128 v[188:191] , v1 offset:17120
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[72:79] , v[102:109] , v[18:25]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[192:195] , v1 offset:17152
    ds_load_b128 v[196:199] , v1 offset:17184
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[80:87] , v[94:101] , v[18:25]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[200:203] , v1 offset:17216
    ds_load_b128 v[204:207] , v1 offset:17248
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[88:95] , v[86:93] , v[18:25]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[208:211] , v1 offset:17280
    ds_load_b128 v[212:215] , v1 offset:17312
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[96:103] , v[78:85] , v[18:25]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[216:219] , v1 offset:17344
    ds_load_b128 v[220:223] , v1 offset:17376
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[104:111] , v[70:77] , v[18:25]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[224:227] , v1 offset:17408
    ds_load_b128 v[228:231] , v1 offset:17440
    s_set_vgpr_msb 0x8002
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[112:119] , v[244:251], v[18:25]
    s_set_vgpr_msb 0x280
    ds_load_b128 v[232:235] , v1 offset:17472
    ds_load_b128 v[236:239] , v1 offset:17504
    s_set_vgpr_msb 0x8002
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[120:127] , v[236:243], v[18:25]
    s_set_vgpr_msb 0x280
    ds_load_b128 v[252:255] , v1 offset:17632
    ds_load_b128 v[248:251] , v1 offset:17600
    s_set_vgpr_msb 0x8016
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[26:33], v[128:135] , v[174:181] , 0
    v_add3_u32 v2, s36, v205 , v1
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x1680
    ds_load_b128 v[4:7] , v2 offset:32
    ds_load_b128 v[0:3] , v2
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[26:33], v[136:143] , v[166:173] , v[26:33]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[8:11] , v2 offset:64
    ds_load_b128 v[12:15] , v2 offset:96
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[26:33], v[144:151] , v[158:165] , v[26:33]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[16:19] , v2 offset:128
    ds_load_b128 v[20:23] , v2 offset:160
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[26:33], v[152:159] , v[150:157] , v[26:33]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[24:27] , v2 offset:192
    ds_load_b128 v[28:31] , v2 offset:224
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[26:33], v[160:167] , v[142:149] , v[26:33]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[32:35] , v2 offset:256
    ds_load_b128 v[36:39] , v2 offset:288
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[26:33], v[168:175] , v[134:141] , v[26:33]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[40:43] , v2 offset:320
    ds_load_b128 v[44:47] , v2 offset:352
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[26:33], v[176:183] , v[126:133] , v[26:33]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[48:51] , v2 offset:384
    ds_load_b128 v[52:55] , v2 offset:416
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[26:33], v[184:191] , v[118:125] , v[26:33]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[56:59] , v2 offset:448
    ds_load_b128 v[60:63] , v2 offset:480
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[26:33], v[192:199] , v[110:117] , v[26:33]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[64:67] , v2 offset:512
    ds_load_b128 v[68:71] , v2 offset:544
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[26:33], v[200:207] , v[102:109] , v[26:33]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[72:75] , v2 offset:576
    ds_load_b128 v[76:79] , v2 offset:608
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[26:33], v[208:215] , v[94:101] , v[26:33]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[80:83] , v2 offset:640
    ds_load_b128 v[84:87] , v2 offset:672
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[26:33], v[216:223] , v[86:93] , v[26:33]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[88:91] , v2 offset:704
    ds_load_b128 v[92:95] , v2 offset:736
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[26:33], v[224:231] , v[78:85] , v[26:33]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[96:99] , v2 offset:768
    ds_load_b128 v[100:103] , v2 offset:800
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[26:33], v[232:239] , v[70:77] , v[26:33]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[104:107] , v2 offset:832
    ds_load_b128 v[108:111] , v2 offset:864
    s_set_vgpr_msb 0x8002
    v_wmma_f32_16x16x32_bf16 v[26:33], v[240:247] , v[244:251], v[26:33]
    s_set_vgpr_msb 0x280
    ds_load_b128 v[112:115] , v2 offset:896
    ds_load_b128 v[116:119] , v2 offset:928
    s_set_vgpr_msb 0x8002
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[26:33], v[248:255] , v[236:243], v[26:33]
    s_set_vgpr_msb 0x280
    ds_load_b128 v[120:123] , v2 offset:960
    ds_load_b128 v[124:127] , v2 offset:992
    ds_load_b128 v[128:131] , v2 offset:16640
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[0:7] , v[174:181] , 0
    s_set_vgpr_msb 0x680
    ds_load_b128 v[132:135] , v2 offset:16672
    s_wait_alu depctr_va_vdst(14)
    ds_load_b128 v[136:139] , v2 offset:16704
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[8:15] , v[166:173] , v[34:41]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[140:143] , v2 offset:16736
    ds_load_b128 v[144:147] , v2 offset:16768
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[16:23] , v[158:165] , v[34:41]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[148:151] , v2 offset:16800
    s_wait_alu depctr_va_vdst(14)
    ds_load_b128 v[152:155] , v2 offset:16832
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[24:31] , v[150:157] , v[34:41]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[156:159] , v2 offset:16864
    ds_load_b128 v[160:163] , v2 offset:16896
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[32:39] , v[142:149] , v[34:41]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[164:167] , v2 offset:16928
    s_wait_alu depctr_va_vdst(14)
    ds_load_b128 v[168:171] , v2 offset:16960
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[40:47] , v[134:141] , v[34:41]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[172:175] , v2 offset:16992
    ds_load_b128 v[176:179] , v2 offset:17024
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[48:55] , v[126:133] , v[34:41]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[180:183] , v2 offset:17056
    s_wait_alu depctr_va_vdst(14)
    ds_load_b128 v[184:187] , v2 offset:17088
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[56:63] , v[118:125] , v[34:41]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[188:191] , v2 offset:17120
    ds_load_b128 v[192:195] , v2 offset:17152
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[64:71] , v[110:117] , v[34:41]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[196:199] , v2 offset:17184
    s_wait_alu depctr_va_vdst(14)
    ds_load_b128 v[200:203] , v2 offset:17216
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[72:79] , v[102:109] , v[34:41]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[204:207] , v2 offset:17248
    ds_load_b128 v[208:211] , v2 offset:17280
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[80:87] , v[94:101] , v[34:41]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[212:215] , v2 offset:17312
    s_wait_alu depctr_va_vdst(14)
    ds_load_b128 v[216:219] , v2 offset:17344
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[88:95] , v[86:93] , v[34:41]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[220:223] , v2 offset:17376
    ds_load_b128 v[224:227] , v2 offset:17408
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[96:103] , v[78:85] , v[34:41]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[228:231] , v2 offset:17440
    s_wait_alu depctr_va_vdst(14)
    ds_load_b128 v[232:235] , v2 offset:17472
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[104:111] , v[70:77] , v[34:41]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[236:239] , v2 offset:17504
    ds_load_b128 v[240:243] , v2 offset:17536
    s_set_vgpr_msb 0x8002
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[112:119] , v[244:251], v[34:41]
    s_set_vgpr_msb 0x280
    ds_load_b128 v[244:247] , v2 offset:17568
    s_wait_alu depctr_va_vdst(14)
    ds_load_b128 v[248:251] , v2 offset:17600
    s_set_vgpr_msb 0x8002
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[120:127] , v[236:243], v[34:41]
    s_set_vgpr_msb 0x280
    ds_load_b128 v[252:255] , v2 offset:17632
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[42:49], v[128:135] , v[174:181] , 0
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[42:49], v[136:143] , v[166:173] , v[42:49]
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[42:49], v[144:151] , v[158:165] , v[42:49]
    s_wait_dscnt 0x18
    v_wmma_f32_16x16x32_bf16 v[42:49], v[152:159] , v[150:157] , v[42:49]
    s_wait_dscnt 0x16
    v_wmma_f32_16x16x32_bf16 v[42:49], v[160:167] , v[142:149] , v[42:49]
    s_wait_dscnt 0x14
    v_wmma_f32_16x16x32_bf16 v[42:49], v[168:175] , v[134:141] , v[42:49]
    s_wait_dscnt 0x12
    v_wmma_f32_16x16x32_bf16 v[42:49], v[176:183] , v[126:133] , v[42:49]
    s_wait_dscnt 0x10
    v_wmma_f32_16x16x32_bf16 v[42:49], v[184:191] , v[118:125] , v[42:49]
    s_wait_dscnt 0xe
    v_wmma_f32_16x16x32_bf16 v[42:49], v[192:199] , v[110:117] , v[42:49]
    s_wait_dscnt 0xc
    v_wmma_f32_16x16x32_bf16 v[42:49], v[200:207] , v[102:109] , v[42:49]
    s_wait_dscnt 0xa
    v_wmma_f32_16x16x32_bf16 v[42:49], v[208:215] , v[94:101] , v[42:49]
    s_wait_dscnt 0x8
    v_wmma_f32_16x16x32_bf16 v[42:49], v[216:223] , v[86:93] , v[42:49]
    s_wait_dscnt 0x6
    v_wmma_f32_16x16x32_bf16 v[42:49], v[224:231] , v[78:85] , v[42:49]
    s_wait_dscnt 0x4
    v_wmma_f32_16x16x32_bf16 v[42:49], v[232:239] , v[70:77] , v[42:49]
    s_set_vgpr_msb 0x602
    s_wait_dscnt 0x2
    v_wmma_f32_16x16x32_bf16 v[42:49], v[240:247] , v[244:251], v[42:49]
    s_wait_dscnt 0x0
    v_wmma_f32_16x16x32_bf16 v[42:49], v[248:255] , v[236:243], v[42:49]
    s_lshl_b32 s0, s20, 6
    s_add_co_i32 s1, s0, 64
    s_cmp_le_i32 s1, s76
    s_set_vgpr_msb 0x200
    s_cbranch_scc0 7901
    s_set_vgpr_msb 64
    v_and_b32_e32 v206 , 7, v0
    s_mul_f32 s38, s93, 0x3fb8aa3b
    s_mov_b32 s22, 0x8200
    s_add_co_i32 s21, s75, 0x8200
    s_add_co_i32 s19, s36, 0x8200
    s_wait_alu depctr_vm_vsrc(0)
    s_set_vgpr_msb 0x4000
    v_bfe_u32 v2, v0, 3, 1
    s_wait_tensorcnt 0x2
    s_set_vgpr_msb 0x80
    s_barrier_signal -1
    s_barrier_wait 0xffff
    ds_load_b128 v[0:3] , v1 offset:33280
    ds_load_b128 v[4:7] , v1 offset:33312
    s_set_vgpr_msb 0x8000
    v_max3_num_f32 v3, v18, v19, v20
    v_max3_num_f32 v4, v22, v23, v24
    v_max3_num_f32 v5, v26, v27, v28
    v_max3_num_f32 v6, v30, v31, v32
    v_max3_num_f32 v7, v34, v35, v36
    v_max3_num_f32 v8, v38, v39, v40
    v_max3_num_f32 v9, v42, v43, v44
    v_max3_num_f32 v11, v46, v47, v48
    s_set_vgpr_msb 64
    v_lshlrev_b32_e32 v207 , 6, v2
    s_set_vgpr_msb 0x4000
    v_max3_num_f32 v2, v3, v21, v4
    v_max3_num_f32 v3, v5, v29, v6
    v_max3_num_f32 v4, v7, v37, v8
    v_max3_num_f32 v5, v9, v45, v11
    v_max_num_f32_e32 v10, v33, v33
    v_max_num_f32_e32 v12, v49, v49
    v_max3_num_f32 v11, v2, v25, v3
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x80
    ds_load_b128 v[12:15] , v1 offset:33376
    ds_load_b128 v[8:11] , v1 offset:33344
    s_set_vgpr_msb 0x8000
    v_max3_num_f32 v13, v4, v41, v5
    s_set_vgpr_msb 0x80
    ds_load_b128 v[20:23] , v1 offset:33440
    ds_load_b128 v[16:19] , v1 offset:33408
    s_set_vgpr_msb 0x8002
    s_wait_dscnt 0x4
    v_mov_b64_e32 v[4:5], v[2:3]
    s_set_vgpr_msb 0x200
    v_max_num_f32_e32 v50, v11, v10
    s_set_vgpr_msb 2
    v_mov_b64_e32 v[2:3], v[0:1]
    s_set_vgpr_msb 0x200
    v_max_num_f32_e32 v51, v13, v12
    s_set_vgpr_msb 2
    v_mov_b64_e32 v[6:7], v[4:5]
    v_mov_b64_e32 v[8:9], v[6:7]
    s_set_vgpr_msb 0x280
    v_mov_b16_e64 v2.l , v4.l
    s_set_vgpr_msb 0x8000
    v_lshrrev_b32_e32 v4, 16, v4
    v_max3_num_f32 v50, v50, v51, 0xff7fffff
    s_set_vgpr_msb 0x80
    v_mov_b16_e64 v0.l , v2.l
    s_set_vgpr_msb 0x8000
    v_lshrrev_b32_e32 v2, 16, v2
    s_set_vgpr_msb 0x80
    v_mov_b16_e64 v1.l , v3.l
    v_mov_b16_e64 v2.h , v4.l op_sel:[0,1]
    s_set_vgpr_msb 0x8000
    v_permlane_xor_b32 v51, v50, 16, 32
    v_lshrrev_b32_e32 v3, 16, v3
    s_set_vgpr_msb 0x80
    v_mov_b16_e64 v0.h , v2.l op_sel:[0,1]
    ds_load_b128 v[28:31] , v1 offset:33504
    ds_load_b128 v[24:27] , v1 offset:33472
    ds_load_b128 v[32:35] , v1 offset:33536
    ds_load_b128 v[36:39] , v1 offset:33568
    s_set_vgpr_msb 0x8000
    v_max_num_f32_e32 v4, v51, v51
    s_set_vgpr_msb 0x80
    v_mov_b16_e64 v1.h , v3.l op_sel:[0,1]
    ds_load_b128 v[40:43] , v1 offset:33600
    ds_load_b128 v[44:47] , v1 offset:33632
    ds_load_b128 v[48:51] , v1 offset:33664
    ds_load_b128 v[52:55] , v1 offset:33696
    ds_load_b128 v[56:59] , v1 offset:33728
    ds_load_b128 v[60:63] , v1 offset:33760
    ds_load_b128 v[64:67] , v1 offset:33792
    ds_load_b128 v[68:71] , v1 offset:33824
    ds_load_b128 v[72:75] , v1 offset:33856
    ds_load_b128 v[76:79] , v1 offset:33888
    ds_load_b128 v[80:83] , v1 offset:33920
    ds_load_b128 v[84:87] , v1 offset:33952
    ds_load_b128 v[88:91] , v1 offset:33984
    ds_load_b128 v[92:95] , v1 offset:34016
    ds_load_b128 v[96:99] , v1 offset:34048
    ds_load_b128 v[100:103] , v1 offset:34080
    ds_load_b128 v[104:107] , v1 offset:34112
    ds_load_b128 v[108:111] , v1 offset:34144
    ds_load_b128 v[112:115] , v1 offset:34176
    ds_load_b128 v[116:119] , v1 offset:34208
    ds_load_b128 v[120:123] , v1 offset:34240
    ds_load_b128 v[124:127] , v1 offset:34272
    s_set_vgpr_msb 0x8000
    v_max_num_f32_e32 v2, v50, v4
    s_set_vgpr_msb 0x80
    v_mov_b16_e64 v4.l , v6.l
    v_mov_b16_e64 v3.l , v5.l
    s_set_vgpr_msb 0x8002
    v_dual_lshrrev_b32 v6, 16, v6 :: v_dual_lshrrev_b32 v5, 16, v5
    v_dual_mul_f32 v3, s38, v2 :: v_dual_fmaak_f32 v2, s38, v2, 0x7f7fffff
    s_wait_dscnt 0x1c
    v_mov_b64_e32 v[10:11], v[8:9]
    s_set_vgpr_msb 0x280
    v_mov_b16_e64 v4.h , v6.l op_sel:[0,1]
    v_mov_b16_e64 v3.h , v5.l op_sel:[0,1]
    s_set_vgpr_msb 0x8002
    v_mov_b64_e32 v[12:13], v[10:11]
    v_cmp_ge_f32_e32 vcc_lo, 0x41000000, v2
    v_max_num_f32_e32 v2, 0xff7fffff, v3
    v_mov_b64_e32 v[14:15], v[12:13]
    v_mov_b64_e32 v[16:17], v[14:15]
    s_set_vgpr_msb 0x280
    v_mov_b16_e64 v7.l , v9.l
    s_cmp_eq_u32 vcc_lo, exec_lo
    v_mov_b16_e64 v6.l , v8.l
    s_cselect_b32 s0, -1, 0
    v_mov_b16_e64 v5.l , v7.l
    s_set_vgpr_msb 0x8000
    v_cndmask_b32_e64 v252, v2, 0xff7fffff, s0
    s_set_vgpr_msb 0x80
    v_mov_b16_e64 v15.l , v17.l
    v_mov_b16_e64 v14.l , v16.l
    v_mov_b16_e64 v13.l , v15.l
    v_mov_b16_e64 v12.l , v14.l
    s_wait_alu depctr_vm_vsrc(0)
    s_set_vgpr_msb 0x8000
    v_fma_f32 v1, v18, s38, -v252
    v_fma_f32 v2, v19, s38, -v252
    v_fma_f32 v3, v20, s38, -v252
    v_fma_f32 v4, v21, s38, -v252
    v_fma_f32 v5, v22, s38, -v252
    v_exp_f32_e32 v254, v1
    v_fma_f32 v6, v23, s38, -v252
    v_exp_f32_e32 v1, v2
    v_nop
    v_fma_f32 v2, v24, s38, -v252
    s_set_vgpr_msb 64
    v_exp_f32_e32 v66 , v3
    v_nop
    s_set_vgpr_msb 0x4000
    v_fma_f32 v3, v25, s38, -v252
    s_set_vgpr_msb 64
    v_exp_f32_e32 v67 , v4
    v_nop
    s_set_vgpr_msb 0x4000
    v_fma_f32 v4, v26, s38, -v252
    v_exp_f32_e32 v226, v2
    v_nop
    v_fma_f32 v2, v29, s38, -v252
    s_set_vgpr_msb 64
    v_exp_f32_e32 v68 , v5
    v_nop
    s_set_vgpr_msb 0x4000
    v_fma_f32 v5, v27, s38, -v252
    s_set_vgpr_msb 64
    v_exp_f32_e32 v69 , v6
    v_nop
    s_set_vgpr_msb 0x4000
    v_fma_f32 v6, v28, s38, -v252
    v_exp_f32_e32 v233, v2
    v_nop
    v_sub_f32_e32 v2, 0xff7fffff, v252
    v_exp_f32_e32 v227, v3
    v_nop
    v_fma_f32 v3, v30, s38, -v252
    v_exp_f32_e32 v228, v4
    v_nop
    v_fma_f32 v4, v31, s38, -v252
    v_exp_f32_e32 v2, v2
    s_set_vgpr_msb 0x80
    v_mov_b16_e64 v11.l , v13.l
    s_set_vgpr_msb 0x8000
    v_exp_f32_e32 v229, v5
    v_nop
    v_fma_f32 v5, v32, s38, -v252
    v_exp_f32_e32 v234, v6
    v_nop
    v_fma_f32 v6, v33, s38, -v252
    s_set_vgpr_msb 0x80
    v_mov_b16_e64 v10.l , v12.l
    v_mov_b16_e64 v9.l , v11.l
    s_set_vgpr_msb 0x8000
    v_mul_f32_e32 v2, 0, v2
    s_set_vgpr_msb 0x80
    v_mov_b16_e64 v8.l , v10.l
    s_set_vgpr_msb 0x8000
    v_dual_lshrrev_b32 v17, 16, v17 :: v_dual_lshrrev_b32 v16, 16, v16
    v_lshrrev_b32_e32 v15, 16, v15
    s_set_vgpr_msb 64
    v_cndmask_b32_e64 v34 , v2, 0, s0
    s_set_vgpr_msb 0x4000
    v_dual_lshrrev_b32 v14, 16, v14 :: v_dual_lshrrev_b32 v13, 16, v13
    v_dual_lshrrev_b32 v12, 16, v12 :: v_dual_lshrrev_b32 v11, 16, v11
    s_set_vgpr_msb 0x41
    v_dual_mov_b32 v35 , v34 :: v_dual_mov_b32 v36 , v34
    v_dual_mov_b32 v37 , v34 :: v_dual_mov_b32 v38 , v34
    v_dual_mov_b32 v39 , v34 :: v_dual_mov_b32 v40 , v34
    v_dual_mov_b32 v41 , v34 :: v_dual_mov_b32 v42 , v34
    v_dual_mov_b32 v43 , v34 :: v_dual_mov_b32 v44 , v34
    v_dual_mov_b32 v45 , v34 :: v_dual_mov_b32 v46 , v34
    v_dual_mov_b32 v47 , v34 :: v_dual_mov_b32 v48 , v34
    v_dual_mov_b32 v49 , v34 :: v_dual_mov_b32 v50 , v34
    v_dual_mov_b32 v51 , v34 :: v_dual_mov_b32 v52 , v34
    v_dual_mov_b32 v53 , v34 :: v_dual_mov_b32 v54 , v34
    v_dual_mov_b32 v55 , v34 :: v_dual_mov_b32 v56 , v34
    v_dual_mov_b32 v57 , v34 :: v_dual_mov_b32 v58 , v34
    v_dual_mov_b32 v59 , v34 :: v_dual_mov_b32 v60 , v34
    v_dual_mov_b32 v61 , v34 :: v_dual_mov_b32 v62 , v34
    v_dual_mov_b32 v63 , v34 :: v_dual_mov_b32 v64 , v34
    v_mov_b32_e32 v65 , v34
    s_set_vgpr_msb 0x4100
    v_dual_lshrrev_b32 v10, 16, v10 :: v_dual_lshrrev_b32 v9, 16, v9
    v_dual_lshrrev_b32 v8, 16, v8 :: v_dual_lshrrev_b32 v7, 16, v7
    v_exp_f32_e32 v232, v3
    s_set_vgpr_msb 1
    v_mov_b64_e32 v[162:163], v[34:35]
    s_set_vgpr_msb 0x100
    v_exp_f32_e32 v235, v4
    s_set_vgpr_msb 1
    v_mov_b64_e32 v[164:165], v[36:37]
    s_set_vgpr_msb 0x100
    v_exp_f32_e32 v230, v5
    s_set_vgpr_msb 1
    v_mov_b64_e32 v[166:167], v[38:39]
    s_set_vgpr_msb 0x100
    v_exp_f32_e32 v231, v6
    s_set_vgpr_msb 1
    v_mov_b64_e32 v[168:169], v[40:41]
    v_mov_b64_e32 v[170:171], v[42:43]
    v_mov_b64_e32 v[172:173], v[44:45]
    v_mov_b64_e32 v[174:175], v[46:47]
    v_mov_b64_e32 v[176:177], v[48:49]
    v_mov_b64_e32 v[178:179], v[50:51]
    v_mov_b64_e32 v[180:181], v[52:53]
    v_mov_b64_e32 v[182:183], v[54:55]
    v_mov_b64_e32 v[184:185], v[56:57]
    v_mov_b64_e32 v[186:187], v[58:59]
    v_mov_b64_e32 v[188:189], v[60:61]
    v_mov_b64_e32 v[190:191], v[62:63]
    v_mov_b64_e32 v[192:193], v[64:65]
    s_mov_b32 s39, s38
    s_set_vgpr_msb 0x140
    v_mul_u32_u24_e32 v208 , 0x1040, v253
    s_set_vgpr_msb 0x4080
    v_mov_b16_e64 v15.h , v17.l op_sel:[0,1]
    v_mov_b16_e64 v14.h , v16.l op_sel:[0,1]
    v_mov_b16_e64 v13.h , v15.l op_sel:[0,1]
    v_mov_b16_e64 v12.h , v14.l op_sel:[0,1]
    v_mov_b16_e64 v11.h , v13.l op_sel:[0,1]
    v_mov_b16_e64 v10.h , v12.l op_sel:[0,1]
    v_mov_b16_e64 v9.h , v11.l op_sel:[0,1]
    v_mov_b16_e64 v8.h , v10.l op_sel:[0,1]
    v_mov_b16_e64 v7.h , v9.l op_sel:[0,1]
    v_mov_b16_e64 v6.h , v8.l op_sel:[0,1]
    v_mov_b16_e64 v5.h , v7.l op_sel:[0,1]
    s_set_vgpr_msb 0x8040
    v_pk_fma_f32 v[202:203] , v[34:35], s[38:39], v[252:253] op_sel_hi:[1,0,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    v_pk_fma_f32 v[200:201] , v[36:37], s[38:39], v[252:253] op_sel_hi:[1,0,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    v_pk_fma_f32 v[198:199] , v[38:39], s[38:39], v[252:253] op_sel_hi:[1,0,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    v_pk_fma_f32 v[196:197] , v[40:41], s[38:39], v[252:253] op_sel_hi:[1,0,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    v_pk_fma_f32 v[194:195] , v[42:43], s[38:39], v[252:253] op_sel_hi:[1,0,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    v_pk_fma_f32 v[192:193] , v[44:45], s[38:39], v[252:253] op_sel_hi:[1,0,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    v_pk_fma_f32 v[190:191] , v[46:47], s[38:39], v[252:253] op_sel_hi:[1,0,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    v_pk_fma_f32 v[188:189] , v[48:49], s[38:39], v[252:253] op_sel_hi:[1,0,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_cmp_lt_u32 s100, 3
    s_set_vgpr_msb 0x4000
    s_cbranch_scc1 4325
    s_cmp_gt_i32 s84, 0
    s_set_vgpr_msb 64
    v_lshrrev_b32_e32 v35 , 1, v0
    s_cselect_b32 s8, -1, 0
    s_xor_b32 s0, s78, 32
    s_and_b32 s1, s77, exec_lo
    s_cselect_b32 s1, 1, 0
    s_sub_co_i32 s9, 0, s0
    s_lshl_b32 s0, s1, 1
    v_mov_b32_e32 v182 , v1
    s_and_not1_b32 s0, 2, s0
    s_set_vgpr_msb 0x4014
    v_mad_u32_u24 v1, 0x208, v206 , v207
    s_lshl_b32 s0, s0, 4
    s_set_vgpr_msb 0x1440
    v_mov_b32_e32 v187 , v232
    s_set_vgpr_msb 0x4004
    v_and_b32_e32 v232, 8, v35
    s_sub_co_i32 s10, 0, s0
    s_and_b32 s0, s77, exec_lo
    s_set_vgpr_msb 0x440
    v_mov_b64_e32 v[32:33] , v[192:193]
    v_mov_b64_e32 v[30:31] , v[190:191]
    v_mov_b64_e32 v[28:29] , v[188:189]
    v_mov_b64_e32 v[26:27] , v[186:187]
    v_mov_b64_e32 v[24:25] , v[184:185]
    v_mov_b64_e32 v[22:23] , v[182:183]
    v_mov_b64_e32 v[20:21] , v[180:181]
    v_mov_b64_e32 v[18:19] , v[178:179]
    v_mov_b64_e32 v[16:17] , v[176:177]
    v_mov_b64_e32 v[14:15] , v[174:175]
    v_mov_b64_e32 v[12:13] , v[172:173]
    v_mov_b64_e32 v[10:11] , v[170:171]
    v_mov_b64_e32 v[8:9] , v[168:169]
    v_mov_b64_e32 v[6:7] , v[166:167]
    v_mov_b64_e32 v[4:5] , v[164:165]
    v_mov_b64_e32 v[2:3] , v[162:163]
    s_set_vgpr_msb 0x4000
    v_mov_b64_e32 v[224:225], v[192:193]
    v_mov_b64_e32 v[222:223], v[190:191]
    v_mov_b64_e32 v[220:221], v[188:189]
    v_mov_b64_e32 v[218:219], v[186:187]
    v_mov_b64_e32 v[216:217], v[184:185]
    v_mov_b64_e32 v[214:215], v[182:183]
    v_mov_b64_e32 v[212:213], v[180:181]
    v_mov_b64_e32 v[210:211], v[178:179]
    v_mov_b64_e32 v[208:209], v[176:177]
    v_mov_b64_e32 v[206:207], v[174:175]
    v_mov_b64_e32 v[204:205], v[172:173]
    v_mov_b64_e32 v[202:203], v[170:171]
    v_mov_b64_e32 v[200:201], v[168:169]
    v_mov_b64_e32 v[198:199], v[166:167]
    v_mov_b64_e32 v[196:197], v[164:165]
    v_mov_b64_e32 v[194:195], v[162:163]
    v_mov_b64_e32 v[130:131], v[162:163]
    v_mov_b64_e32 v[132:133], v[164:165]
    v_mov_b64_e32 v[134:135], v[166:167]
    v_mov_b64_e32 v[136:137], v[168:169]
    v_mov_b64_e32 v[138:139], v[170:171]
    v_mov_b64_e32 v[140:141], v[172:173]
    v_mov_b64_e32 v[142:143], v[174:175]
    v_mov_b64_e32 v[144:145], v[176:177]
    v_mov_b64_e32 v[146:147], v[178:179]
    v_mov_b64_e32 v[148:149], v[180:181]
    v_mov_b64_e32 v[150:151], v[182:183]
    v_mov_b64_e32 v[152:153], v[184:185]
    v_mov_b64_e32 v[154:155], v[186:187]
    v_mov_b64_e32 v[156:157], v[188:189]
    v_mov_b64_e32 v[158:159], v[190:191]
    v_mov_b64_e32 v[160:161], v[192:193]
    v_mov_b64_e32 v[98:99], v[162:163]
    v_mov_b64_e32 v[100:101], v[164:165]
    v_mov_b64_e32 v[102:103], v[166:167]
    v_mov_b64_e32 v[104:105], v[168:169]
    v_mov_b64_e32 v[106:107], v[170:171]
    v_mov_b64_e32 v[108:109], v[172:173]
    v_mov_b64_e32 v[110:111], v[174:175]
    v_mov_b64_e32 v[112:113], v[176:177]
    v_mov_b64_e32 v[114:115], v[178:179]
    v_mov_b64_e32 v[116:117], v[180:181]
    v_mov_b64_e32 v[118:119], v[182:183]
    v_mov_b64_e32 v[120:121], v[184:185]
    v_mov_b64_e32 v[122:123], v[186:187]
    v_mov_b64_e32 v[124:125], v[188:189]
    v_mov_b64_e32 v[126:127], v[190:191]
    v_mov_b64_e32 v[128:129], v[192:193]
    v_mov_b64_e32 v[34:35], v[162:163]
    v_mov_b64_e32 v[36:37], v[164:165]
    v_mov_b64_e32 v[38:39], v[166:167]
    v_mov_b64_e32 v[40:41], v[168:169]
    v_mov_b64_e32 v[42:43], v[170:171]
    v_mov_b64_e32 v[44:45], v[172:173]
    v_mov_b64_e32 v[46:47], v[174:175]
    v_mov_b64_e32 v[48:49], v[176:177]
    v_mov_b64_e32 v[50:51], v[178:179]
    v_mov_b64_e32 v[52:53], v[180:181]
    v_mov_b64_e32 v[54:55], v[182:183]
    v_mov_b64_e32 v[56:57], v[184:185]
    v_mov_b64_e32 v[58:59], v[186:187]
    v_mov_b64_e32 v[60:61], v[188:189]
    v_mov_b64_e32 v[62:63], v[190:191]
    v_mov_b64_e32 v[64:65], v[192:193]
    v_mov_b64_e32 v[2:3], v[162:163]
    v_mov_b64_e32 v[4:5], v[164:165]
    v_mov_b64_e32 v[6:7], v[166:167]
    v_mov_b64_e32 v[8:9], v[168:169]
    v_mov_b64_e32 v[10:11], v[170:171]
    v_mov_b64_e32 v[12:13], v[172:173]
    v_mov_b64_e32 v[14:15], v[174:175]
    v_mov_b64_e32 v[16:17], v[176:177]
    v_mov_b64_e32 v[18:19], v[178:179]
    v_mov_b64_e32 v[20:21], v[180:181]
    v_mov_b64_e32 v[22:23], v[182:183]
    v_mov_b64_e32 v[24:25], v[184:185]
    v_mov_b64_e32 v[26:27], v[186:187]
    v_mov_b64_e32 v[28:29], v[188:189]
    v_mov_b64_e32 v[30:31], v[190:191]
    v_mov_b64_e32 v[32:33], v[192:193]
    v_mov_b64_e32 v[66:67], v[162:163]
    v_mov_b64_e32 v[68:69], v[164:165]
    v_mov_b64_e32 v[70:71], v[166:167]
    v_mov_b64_e32 v[72:73], v[168:169]
    v_mov_b64_e32 v[74:75], v[170:171]
    v_mov_b64_e32 v[76:77], v[172:173]
    v_mov_b64_e32 v[78:79], v[174:175]
    v_mov_b64_e32 v[80:81], v[176:177]
    v_mov_b64_e32 v[82:83], v[178:179]
    v_mov_b64_e32 v[84:85], v[180:181]
    v_mov_b64_e32 v[86:87], v[182:183]
    v_mov_b64_e32 v[88:89], v[184:185]
    v_mov_b64_e32 v[90:91], v[186:187]
    v_mov_b64_e32 v[92:93], v[188:189]
    v_mov_b64_e32 v[94:95], v[190:191]
    v_mov_b64_e32 v[96:97], v[192:193]
    s_cselect_b32 s0, 1, 0
    s_set_vgpr_msb 0x41
    v_writelane_b32 v0 , s78, 1
    v_mov_b32_e32 v183 , v66
    s_set_vgpr_msb 0x4101
    v_mov_b32_e32 v255, v67
    s_set_vgpr_msb 0x141
    v_mov_b32_e32 v185 , v68
    s_set_vgpr_msb 0x4140
    v_mov_b32_e32 v186 , v233
    s_set_vgpr_msb 0x4004
    v_add_lshl_u32 v1, v1, v208 , 1
    s_set_vgpr_msb 0x440
    v_sub_nc_u32_e32 v35 , 0, v232
    s_mov_b32 s83, 0
    s_lshl_b32 s0, s0, 5
    s_mov_b32 s20, 2
    s_mov_b32 s80, 8
    s_movk_i32 s26, 0xc0
    s_mov_b32 s27, -4
    s_mov_b32 s68, 0xc0000001
    s_movk_i32 s28, 0x200
    s_mov_b32 s76, 0x7d10000
    s_mov_b32 s25, 2
    s_sub_co_i32 vcc_hi, 0, s98
    s_add_co_i32 s30, s103, 0x400
    s_sub_co_i32 s11, 0, s0
    s_mov_b32 s31, s83
    s_set_vgpr_msb 0x4000
    s_add_co_i32 s0, s20, 1
    s_add_co_i32 s23, vcc_hi, s20
    s_cmp_lt_i32 s0, s98
    s_wait_kmcnt 0x0
    s_cselect_b32 s1, 0, s98
    s_cselect_b32 s0, s67, s84
    s_add_co_i32 s1, s1, s27
    s_sub_co_i32 s0, s0, s104
    s_lshl_b32 s1, s1, 6
    s_add_co_i32 s0, s1, s0
    s_add_co_i32 s0, s0, 64
    s_cmp_lt_i32 s0, 16
    s_cselect_b32 s2, -1, 0
    s_cmp_eq_u32 s23, -1
    s_cselect_b32 s1, -1, 0
    s_or_b32 s2, s2, s1
    s_and_b32 s2, s2, exec_lo
    s_cselect_b32 s2, 1, 0
    s_cmp_lg_u32 s2, 1
    s_cbranch_scc0 3099
    s_add_co_i32 s1, s25, 1
    s_and_b32 s2, s91, 0x1ffffff
    s_and_b32 s1, s1, 3
    s_lshr_b32 s3, s97, 16
    s_mul_i32 s1, s1, 0x8200
    s_sub_co_u32 s0, s28, s83
    s_max_i32 s96, s0, 0
    s_lshr_b64 s[78:79], s[96:97], 16
    s_mov_b32 s70, s90
    s_mov_b32 s81, s72
    s_and_b32 s82, s73, 0xffff
    s_or_b32 s71, s2, 0x80000000
    s_lshl_b32 s77, s96, 16
    s_or_b32 s79, s3, 0x2000000
    s_add_co_i32 s69, s37, s1
    s_add_co_i32 s94, s20, 2
    tensor_load_to_lds s[68:71], s[76:83], s[48:51], s[52:55]
    s_addk_co_i32 s69, 0x2080
    s_set_vgpr_msb 0x46
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[0:7] , v[174:181] , 0
    s_add_co_i32 s0, s20, -1
    s_set_vgpr_msb 0x4601
    v_exp_f32_e32 v232, v202
    s_cmp_lt_i32 s94, s98
    s_cselect_b32 s24, -1, 0
    s_set_vgpr_msb 0x156
    v_add3_u32 v44 , s21, v205 , v1
    s_wait_tensorcnt 0xa
    tensor_load_to_lds s[68:71], s[76:83], s[56:59], s[60:63]
    s_and_b32 s1, s24, exec_lo
    s_cselect_b32 s93, 0, s98
    s_cselect_b32 s7, 0, 0
    s_cselect_b32 s6, s101, s102
    s_cselect_b32 s5, s65, s87
    s_cselect_b32 s4, s64, s86
    s_lshl_b32 s1, s93, 8
    s_sub_co_i32 s1, s30, s1
    s_buffer_load_b512 s[48:63], s[4:7], s1 offset:0x0 nv
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[8:15] , v[166:173] , v[36:43]
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[240:243] , v44 offset:17536
    s_set_vgpr_msb 0x8101
    v_exp_f32_e32 v233, v203
    s_set_vgpr_msb 0x181
    ds_load_b128 v[244:247] , v44 offset:17568
    s_set_vgpr_msb 0x8141
    v_exp_f32_e32 v200 , v200
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[248:251] , v44 offset:17600
    ds_load_b128 v[252:255] , v44 offset:17632
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[16:23] , v[158:165] , v[36:43]
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v201 , v201
    v_exp_f32_e32 v198 , v198
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[128:131] , v44 offset:16640
    ds_load_b128 v[132:135] , v44 offset:16672
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[24:31] , v[150:157] , v[36:43]
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v199 , v199
    v_exp_f32_e32 v196 , v196
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[136:139] , v44 offset:16704
    ds_load_b128 v[140:143] , v44 offset:16736
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[32:39] , v[142:149] , v[36:43]
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v197 , v197
    v_exp_f32_e32 v194 , v194
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[144:147] , v44 offset:16768
    ds_load_b128 v[148:151] , v44 offset:16800
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[40:47] , v[134:141] , v[36:43]
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v195 , v195
    v_exp_f32_e32 v192 , v192
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[152:155] , v44 offset:16832
    ds_load_b128 v[156:159] , v44 offset:16864
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[48:55] , v[126:133] , v[36:43]
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v193 , v193
    v_exp_f32_e32 v190 , v190
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[160:163] , v44 offset:16896
    ds_load_b128 v[164:167] , v44 offset:16928
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[56:63] , v[118:125] , v[36:43]
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v191 , v191
    v_exp_f32_e32 v188 , v188
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[168:171] , v44 offset:16960
    ds_load_b128 v[172:175] , v44 offset:16992
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[64:71] , v[110:117] , v[36:43]
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v189 , v189
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[176:179] , v44 offset:17024
    ds_load_b128 v[180:183] , v44 offset:17056
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[72:79] , v[102:109] , v[36:43]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[184:187] , v44 offset:17088
    ds_load_b128 v[188:191] , v44 offset:17120
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[80:87] , v[94:101] , v[36:43]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[192:195] , v44 offset:17152
    ds_load_b128 v[196:199] , v44 offset:17184
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[88:95] , v[86:93] , v[36:43]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[200:203] , v44 offset:17216
    ds_load_b128 v[204:207] , v44 offset:17248
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[96:103] , v[78:85] , v[36:43]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[208:211] , v44 offset:17280
    ds_load_b128 v[212:215] , v44 offset:17312
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[104:111] , v[70:77] , v[36:43]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[216:219] , v44 offset:17344
    ds_load_b128 v[220:223] , v44 offset:17376
    s_set_vgpr_msb 0x8152
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[112:119] , v[244:251], v[36:43]
    s_set_vgpr_msb 0x5281
    ds_load_b128 v[224:227] , v44 offset:17408
    ds_load_b128 v[228:231] , v44 offset:17440
    s_set_vgpr_msb 0x8152
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[120:127] , v[236:243], v[36:43]
    s_set_vgpr_msb 0x5281
    ds_load_b128 v[232:235] , v44 offset:17472
    ds_load_b128 v[236:239] , v44 offset:17504
    s_wait_dscnt 0x1a
    s_wait_alu depctr_vm_vsrc(0)
    s_set_vgpr_msb 0x8156
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[128:135] , v[174:181] , 0
    v_add3_u32 v60 , s19, v205 , v1
    s_set_vgpr_msb 0x5641
    v_pk_add_f32 v[52:53] , v[182:183] , v[254:255]
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[4:7] , v60 offset:32
    ds_load_b128 v[0:3] , v60
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[136:143] , v[166:173] , v[44:51]
    s_set_vgpr_msb 0x5641
    v_dual_mov_b32 v184 , v52 :: v_dual_mov_b32 v68 , v53
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[8:11] , v60 offset:64
    ds_load_b128 v[12:15] , v60 offset:96
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[144:151] , v[158:165] , v[44:51]
    s_set_vgpr_msb 0x5640
    v_add_f32_e32 v54 , v226, v227
    s_set_vgpr_msb 0x4045
    v_pk_add_f32 v[52:53] , v[184:185] , v[68:69]
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[16:19] , v60 offset:128
    ds_load_b128 v[20:23] , v60 offset:160
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[152:159] , v[150:157] , v[44:51]
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v53 , v53 , v54
    v_add_f32_e32 v54 , v52 , v53
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[24:27] , v60 offset:192
    ds_load_b128 v[28:31] , v60 offset:224
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[160:167] , v[142:149] , v[44:51]
    s_set_vgpr_msb 0x5640
    v_add_f32_e32 v55 , v228, v229
    s_set_vgpr_msb 0x4041
    v_pk_add_f32 v[52:53] , v[186:187] , v[234:235]
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[32:35] , v60 offset:256
    ds_load_b128 v[36:39] , v60 offset:288
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[168:175] , v[134:141] , v[44:51]
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v52 , v55 , v52
    s_set_vgpr_msb 0x4540
    v_add_f32_e32 v55 , v230, v231
    s_set_vgpr_msb 0x4081
    ds_load_b128 v[40:43] , v60 offset:320
    ds_load_b128 v[44:47] , v60 offset:352
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[176:183] , v[126:133] , v[44:51]
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v53 , v53 , v55
    v_add_f32_e32 v52 , v52 , v53
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[48:51] , v60 offset:384
    ds_load_b128 v[52:55] , v60 offset:416
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[184:191] , v[118:125] , v[44:51]
    s_set_vgpr_msb 0x5640
    v_add_f32_e32 v53 , v232, v233
    s_set_vgpr_msb 0x4045
    v_add_f32_e32 v52 , v54 , v52
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[56:59] , v60 offset:448
    ds_load_b128 v[60:63] , v60 offset:480
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[192:199] , v[110:117] , v[44:51]
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v54 , v200 , v201
    v_add_f32_e32 v53 , v53 , v54
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[64:67] , v60 offset:512
    ds_load_b128 v[68:71] , v60 offset:544
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[200:207] , v[102:109] , v[44:51]
    s_set_vgpr_msb 0x5645
    v_dual_add_f32 v54 , v198 , v199 :: v_dual_add_f32 v55 , v196 , v197
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[72:75] , v60 offset:576
    ds_load_b128 v[76:79] , v60 offset:608
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[208:215] , v[94:101] , v[44:51]
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v54 , v54 , v55
    v_add_f32_e32 v53 , v53 , v54
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[80:83] , v60 offset:640
    ds_load_b128 v[84:87] , v60 offset:672
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[216:223] , v[86:93] , v[44:51]
    s_set_vgpr_msb 0x5645
    v_dual_add_f32 v54 , v194 , v195 :: v_dual_add_f32 v55 , v192 , v193
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[88:91] , v60 offset:704
    ds_load_b128 v[92:95] , v60 offset:736
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[224:231] , v[78:85] , v[44:51]
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v54 , v54 , v55
    v_add_f32_e32 v55 , v190 , v191
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[96:99] , v60 offset:768
    ds_load_b128 v[100:103] , v60 offset:800
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[232:239] , v[70:77] , v[44:51]
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v56 , v188 , v189
    v_add_f32_e32 v55 , v55 , v56
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[104:107] , v60 offset:832
    ds_load_b128 v[108:111] , v60 offset:864
    s_set_vgpr_msb 0x8152
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[240:247] , v[244:251], v[44:51]
    s_set_vgpr_msb 0x5245
    v_add_f32_e32 v54 , v54 , v55
    v_add_f32_e32 v53 , v53 , v54
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[112:115] , v60 offset:896
    ds_load_b128 v[116:119] , v60 offset:928
    s_set_vgpr_msb 0x8152
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[248:255] , v[236:243], v[44:51]
    s_set_vgpr_msb 0x5245
    v_add_f32_e32 v68 , v52 , v53
    v_permlane_xor_b32 v184 , v68 , 16, 32
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[120:123] , v60 offset:960
    ds_load_b128 v[124:127] , v60 offset:992
    ds_load_b128 v[128:131] , v60 offset:16640
    s_set_vgpr_msb 0x8146
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[0:7] , v[174:181] , 0
    s_set_vgpr_msb 0x4681
    ds_load_b128 v[132:135] , v60 offset:16672
    s_wait_alu depctr_va_vdst(0)
    ds_load_b128 v[136:139] , v60 offset:16704
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[8:15] , v[166:173] , v[52:59]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[140:143] , v60 offset:16736
    ds_load_b128 v[144:147] , v60 offset:16768
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[16:23] , v[158:165] , v[52:59]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[148:151] , v60 offset:16800
    ds_load_b128 v[152:155] , v60 offset:16832
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[24:31] , v[150:157] , v[52:59]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[156:159] , v60 offset:16864
    ds_load_b128 v[160:163] , v60 offset:16896
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[32:39] , v[142:149] , v[52:59]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[164:167] , v60 offset:16928
    ds_load_b128 v[168:171] , v60 offset:16960
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[40:47] , v[134:141] , v[52:59]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[172:175] , v60 offset:16992
    ds_load_b128 v[176:179] , v60 offset:17024
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[48:55] , v[126:133] , v[52:59]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[180:183] , v60 offset:17056
    ds_load_b128 v[184:187] , v60 offset:17088
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[56:63] , v[118:125] , v[52:59]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[188:191] , v60 offset:17120
    ds_load_b128 v[192:195] , v60 offset:17152
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[64:71] , v[110:117] , v[52:59]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[196:199] , v60 offset:17184
    ds_load_b128 v[200:203] , v60 offset:17216
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[72:79] , v[102:109] , v[52:59]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[204:207] , v60 offset:17248
    ds_load_b128 v[208:211] , v60 offset:17280
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[80:87] , v[94:101] , v[52:59]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[212:215] , v60 offset:17312
    ds_load_b128 v[216:219] , v60 offset:17344
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[88:95] , v[86:93] , v[52:59]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[220:223] , v60 offset:17376
    ds_load_b128 v[224:227] , v60 offset:17408
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[96:103] , v[78:85] , v[52:59]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[228:231] , v60 offset:17440
    ds_load_b128 v[232:235] , v60 offset:17472
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[104:111] , v[70:77] , v[52:59]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[236:239] , v60 offset:17504
    ds_load_b128 v[240:243] , v60 offset:17536
    s_set_vgpr_msb 0x8152
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[112:119] , v[244:251], v[52:59]
    s_set_vgpr_msb 0x5281
    ds_load_b128 v[244:247] , v60 offset:17568
    ds_load_b128 v[248:251] , v60 offset:17600
    s_set_vgpr_msb 0x8152
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[120:127] , v[236:243], v[52:59]
    s_set_vgpr_msb 0x5281
    ds_load_b128 v[252:255] , v60 offset:17632
    s_wait_dscnt 0x1e
    s_wait_alu depctr_vm_vsrc(0)
    s_set_vgpr_msb 0x8146
    v_wmma_f32_16x16x32_bf16 v[60:67] , v[128:135] , v[174:181] , 0
    s_set_vgpr_msb 0x4640
    v_add_nc_u32_e32 v202 , s75, v1
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x40c1
    ds_load_tr16_b128 v[0:3] , v202
    ds_load_tr16_b128 v[4:7] , v202 offset:16640
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] , v[136:143] , v[166:173] , v[60:67]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[8:11] , v202 offset:16
    ds_load_tr16_b128 v[16:19] , v202 offset:32
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] , v[144:151] , v[158:165] , v[60:67]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[24:27] , v202 offset:48
    ds_load_tr16_b128 v[12:15] , v202 offset:16656
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] , v[152:159] , v[150:157] , v[60:67]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[20:23] , v202 offset:16672
    ds_load_tr16_b128 v[28:31] , v202 offset:16688
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] , v[160:167] , v[142:149] , v[60:67]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[32:35] , v202 offset:64
    ds_load_tr16_b128 v[36:39] , v202 offset:16704
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] , v[168:175] , v[134:141] , v[60:67]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[40:43] , v202 offset:80
    ds_load_tr16_b128 v[44:47] , v202 offset:16720
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] , v[176:183] , v[126:133] , v[60:67]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[48:51] , v202 offset:96
    ds_load_tr16_b128 v[52:55] , v202 offset:16736
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] , v[184:191] , v[118:125] , v[60:67]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[56:59] , v202 offset:112
    ds_load_tr16_b128 v[60:63] , v202 offset:16752
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] , v[192:199] , v[110:117] , v[60:67]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[64:67] , v202 offset:256
    ds_load_tr16_b128 v[68:71] , v202 offset:16896
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] , v[200:207] , v[102:109] , v[60:67]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[72:75] , v202 offset:272
    ds_load_tr16_b128 v[76:79] , v202 offset:16912
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] , v[208:215] , v[94:101] , v[60:67]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[80:83] , v202 offset:288
    ds_load_tr16_b128 v[84:87] , v202 offset:16928
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] , v[216:223] , v[86:93] , v[60:67]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[88:91] , v202 offset:304
    ds_load_tr16_b128 v[92:95] , v202 offset:16944
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] , v[224:231] , v[78:85] , v[60:67]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[96:99] , v202 offset:320
    ds_load_tr16_b128 v[100:103] , v202 offset:16960
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] , v[232:239] , v[70:77] , v[60:67]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[104:107] , v202 offset:336
    ds_load_tr16_b128 v[108:111] , v202 offset:16976
    s_set_vgpr_msb 0xc152
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] , v[240:247] , v[244:251], v[60:67]
    s_set_vgpr_msb 0x52c1
    ds_load_tr16_b128 v[112:115] , v202 offset:352
    ds_load_tr16_b128 v[116:119] , v202 offset:16992
    s_set_vgpr_msb 0xc152
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] , v[248:255] , v[236:243], v[60:67]
    s_set_vgpr_msb 0x52c1
    ds_load_tr16_b128 v[120:123] , v202 offset:368
    ds_load_tr16_b128 v[124:127] , v202 offset:17008
    s_cmp_lt_i32 s0, s98
    s_cselect_b32 s1, 0, s98
    s_cselect_b32 s0, s67, s84
    s_lshl_b32 s1, s1, 6
    s_sub_co_i32 s2, s26, s1
    s_sub_co_i32 s2, s2, 64
    s_cmp_le_i32 s2, s0
    s_set_vgpr_msb 0xc100
    s_cbranch_scc0 2501
    s_add_co_i32 s0, s22, 0x8200
    s_set_vgpr_msb 0x45
    v_add_f32_e32 v68 , v68 , v184
    s_cmp_lg_u32 s0, 0x20800
    s_cselect_b32 s29, s0, 0
    v_add_f32_e32 v34 , v34 , v68
    s_sub_co_i32 s4, s29, s22
    s_add_co_i32 s99, s21, s4
    s_set_vgpr_msb 0x45c1
    ds_load_tr16_b128 v[132:135] , v202 offset:17152
    s_set_vgpr_msb 0xc145
    v_cvt_pk_bf16_f32 v212 , v185 , v69
    s_set_vgpr_msb 0x4541
    v_cvt_pk_bf16_f32 v211 , v183 , v255
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[156:159] , v202 offset:17200
    ds_load_tr16_b128 v[160:163] , v202 offset:576
    s_set_vgpr_msb 0xc144
    v_cvt_pk_bf16_f32 v210 , v254, v182
    s_set_vgpr_msb 0x4440
    v_cvt_pk_bf16_f32 v217 , v230, v231
    s_set_vgpr_msb 0x40c1
    ds_load_tr16_b128 v[164:167] , v202 offset:17216
    ds_load_tr16_b128 v[168:171] , v202 offset:592
    s_set_vgpr_msb 0xc141
    v_cvt_pk_bf16_f32 v216 , v187 , v235
    s_set_vgpr_msb 0x4144
    v_cvt_pk_bf16_f32 v215 , v234, v186
    s_set_vgpr_msb 0x44c1
    ds_load_tr16_b128 v[172:175] , v202 offset:17232
    ds_load_tr16_b128 v[176:179] , v202 offset:608
    s_set_vgpr_msb 0xc140
    v_cvt_pk_bf16_f32 v214 , v228, v229
    v_cvt_pk_bf16_f32 v213 , v226, v227
    s_set_vgpr_msb 0x40c1
    ds_load_tr16_b128 v[180:183] , v202 offset:17248
    ds_load_tr16_b128 v[184:187] , v202 offset:624
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x22
    v_wmma_f32_16x16x32_bf16 v[178:185], v[16:23] , v[210:217] , v[178:185]
    s_set_vgpr_msb 0x715
    v_max3_num_f32 v226, v36 , v37 , v38
    v_max3_num_f32 v227, v40 , v41 , v42
    s_set_vgpr_msb 0x15c1
    ds_load_tr16_b128 v[188:191] , v202 offset:17264
    ds_load_tr16_b128 v[192:195] , v202 offset:768
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[186:193], v[24:31] , v[210:217] , v[186:193]
    s_set_vgpr_msb 0x715
    v_max3_num_f32 v228, v44 , v45 , v46
    s_set_vgpr_msb 0x1504
    v_max3_num_f32 v226, v226, v39 , v227
    s_set_vgpr_msb 0x4c1
    ds_load_tr16_b128 v[196:199] , v202 offset:17408
    ds_load_tr16_b128 v[200:203] , v202 offset:784
    s_set_vgpr_msb 0xc157
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[2:9] , v[32:39] , v[210:217] , v[2:9]
    s_set_vgpr_msb 0x5715
    v_max3_num_f32 v227, v48 , v49 , v50
    s_set_vgpr_msb 0x1504
    v_max3_num_f32 v227, v228, v47 , v227
    s_set_vgpr_msb 0x4c1
    ds_load_tr16_b128 v[204:207] , v202 offset:17424
    ds_load_tr16_b128 v[208:211] , v202 offset:800
    s_set_vgpr_msb 0xc157
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[10:17] , v[40:47] , v[210:217] , v[10:17]
    s_set_vgpr_msb 0x5705
    v_max_num_f32_e32 v228, v51 , v51
    s_set_vgpr_msb 0x504
    v_max3_num_f32 v226, v226, v43 , v227
    s_set_vgpr_msb 0x4c1
    ds_load_tr16_b128 v[212:215] , v202 offset:17440
    ds_load_tr16_b128 v[216:219] , v202 offset:816
    s_set_vgpr_msb 0xc157
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[18:25] , v[48:55] , v[210:217] , v[18:25]
    s_set_vgpr_msb 0x5715
    v_max3_num_f32 v227, v52 , v53 , v54
    s_set_vgpr_msb 0x1500
    v_max_num_f32_e32 v226, v226, v228
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[220:223] , v202 offset:17456
    ds_load_tr16_b128 v[224:227] , v202 offset:832
    s_set_vgpr_msb 0xc157
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[26:33] , v[56:63] , v[210:217] , v[26:33]
    s_set_vgpr_msb 0x5715
    v_max3_num_f32 v228, v56 , v57 , v58
    s_set_vgpr_msb 0x1504
    v_max3_num_f32 v227, v227, v55 , v228
    s_set_vgpr_msb 0x4c1
    ds_load_tr16_b128 v[228:231] , v202 offset:17472
    ds_load_tr16_b128 v[232:235] , v202 offset:848
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[194:201], v[64:71] , v[210:217] , v[194:201]
    s_set_vgpr_msb 0x715
    v_max3_num_f32 v228, v60 , v61 , v62
    v_max3_num_f32 v229, v64 , v65 , v66
    s_set_vgpr_msb 0x15c1
    ds_load_tr16_b128 v[236:239] , v202 offset:17488
    ds_load_tr16_b128 v[240:243] , v202 offset:864
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[202:209], v[72:79] , v[210:217] , v[202:209]
    s_set_vgpr_msb 0x704
    v_max3_num_f32 v228, v228, v63 , v229
    v_max3_num_f32 v227, v227, v59 , v228
    s_set_vgpr_msb 0x4c1
    ds_load_tr16_b128 v[244:247] , v202 offset:17504
    ds_load_tr16_b128 v[248:251] , v202 offset:880
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[210:217], v[80:87] , v[210:217] , v[210:217]
    s_set_vgpr_msb 0x705
    v_max_num_f32_e32 v228, v67 , v67
    s_set_vgpr_msb 0x500
    v_max_num_f32_e32 v227, v227, v228
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[252:255] , v202 offset:17520
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x22
    v_wmma_f32_16x16x32_bf16 v[218:225], v[88:95] , v[210:217] , v[218:225]
    s_set_vgpr_msb 0x700
    v_max_num_f32_e32 v228, v252, v252
    v_max3_num_f32 v226, v226, v227, 0xff7fffff
    v_permlane_xor_b32 v227, v226, 16, 32
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[140:143] , v202 offset:17168
    ds_load_tr16_b128 v[148:151] , v202 offset:17184
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x22
    v_wmma_f32_16x16x32_bf16 v[130:137], v[96:103] , v[210:217] , v[130:137]
    s_set_vgpr_msb 0x700
    v_max_num_f32_e32 v227, v227, v227
    v_max_num_f32_e32 v226, v226, v227
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[144:147] , v202 offset:544
    ds_load_tr16_b128 v[152:155] , v202 offset:560
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x22
    v_wmma_f32_16x16x32_bf16 v[138:145], v[104:111] , v[210:217] , v[138:145]
    s_set_vgpr_msb 0x700
    v_dual_mul_f32 v227, s38, v226 :: v_dual_fma_f32 v226, s38, v226, -v252
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[128:131] , v202 offset:512
    ds_load_tr16_b128 v[136:139] , v202 offset:528
    s_set_vgpr_msb 0xc100
    v_max_num_f32_e32 v235, v228, v227
    s_set_vgpr_msb 7
    s_wait_dscnt 0x22
    v_wmma_f32_16x16x32_bf16 v[146:153], v[112:119] , v[210:217] , v[146:153]
    s_set_vgpr_msb 0x700
    v_cmp_ge_f32_e32 vcc_lo, 0x41000000, v226
    s_cmp_eq_u32 vcc_lo, exec_lo
    s_set_vgpr_msb 7
    s_wait_dscnt 0x20
    v_wmma_f32_16x16x32_bf16 v[154:161], v[120:127] , v[210:217] , v[154:161]
    s_cselect_b32 vcc_lo, -1, 0
    v_wmma_f32_16x16x32_bf16 v[170:177], v[8:15] , v[210:217] , v[170:177]
    v_wmma_f32_16x16x32_bf16 v[162:169], v[0:7] , v[210:217] , v[162:169]
    s_wait_dscnt 0x1
    v_wmma_f32_16x16x32_bf16 v[98:105], v[128:135] , v[210:217] , v[98:105]
    s_set_vgpr_msb 0x700
    v_add_nc_u32_e32 v226, s36, v1
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0xc0
    ds_load_tr16_b128 v[0:3] , v226
    ds_load_tr16_b128 v[4:7] , v226 offset:16640
    s_set_vgpr_msb 0xc007
    s_wait_dscnt 0x2
    v_wmma_f32_16x16x32_bf16 v[106:113], v[136:143] , v[210:217] , v[106:113]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[8:11] , v226 offset:16
    ds_load_tr16_b128 v[16:19] , v226 offset:32
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[114:121], v[144:151] , v[210:217] , v[114:121]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[24:27] , v226 offset:48
    ds_load_tr16_b128 v[12:15] , v226 offset:16656
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[122:129], v[152:159] , v[210:217] , v[122:129]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[20:23] , v226 offset:16672
    ds_load_tr16_b128 v[28:31] , v226 offset:16688
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[34:41], v[160:167] , v[210:217] , v[34:41]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[32:35] , v226 offset:64
    ds_load_tr16_b128 v[36:39] , v226 offset:16704
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[42:49], v[168:175] , v[210:217] , v[42:49]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[40:43] , v226 offset:80
    ds_load_tr16_b128 v[44:47] , v226 offset:16720
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[50:57], v[176:183] , v[210:217] , v[50:57]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[48:51] , v226 offset:96
    ds_load_tr16_b128 v[52:55] , v226 offset:16736
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[58:65], v[184:191] , v[210:217] , v[58:65]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[56:59] , v226 offset:112
    ds_load_tr16_b128 v[60:63] , v226 offset:16752
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[2:9], v[192:199] , v[210:217] , v[2:9]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[64:67] , v226 offset:256
    ds_load_tr16_b128 v[68:71] , v226 offset:16896
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[10:17], v[200:207] , v[210:217] , v[10:17]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[72:75] , v226 offset:272
    ds_load_tr16_b128 v[76:79] , v226 offset:16912
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[18:25], v[208:215] , v[210:217] , v[18:25]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[80:83] , v226 offset:288
    ds_load_tr16_b128 v[84:87] , v226 offset:16928
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[26:33], v[216:223] , v[210:217] , v[26:33]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[88:91] , v226 offset:304
    ds_load_tr16_b128 v[92:95] , v226 offset:16944
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[66:73], v[224:231] , v[210:217] , v[66:73]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[96:99] , v226 offset:320
    ds_load_tr16_b128 v[100:103] , v226 offset:16960
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[74:81], v[232:239] , v[210:217] , v[74:81]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[104:107] , v226 offset:336
    ds_load_tr16_b128 v[108:111] , v226 offset:16976
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[82:89], v[240:247] , v[210:217] , v[82:89]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[112:115] , v226 offset:352
    ds_load_tr16_b128 v[116:119] , v226 offset:16992
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[90:97], v[248:255] , v[210:217] , v[90:97]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[120:123] , v226 offset:368
    ds_load_tr16_b128 v[124:127] , v226 offset:17008
    ds_load_tr16_b128 v[132:135] , v226 offset:17152
    v_nop
    v_nop
    v_nop
    v_nop
    s_set_vgpr_msb 0xc045
    v_cvt_pk_bf16_f32 v217 , v188 , v189
    v_cvt_pk_bf16_f32 v216 , v190 , v191
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x45c0
    ds_load_tr16_b128 v[252:255] , v226 offset:17520
    s_set_vgpr_msb 0xc045
    v_cvt_pk_bf16_f32 v215 , v192 , v193
    v_cvt_pk_bf16_f32 v214 , v194 , v195
    s_set_vgpr_msb 0x45c0
    ds_load_tr16_b128 v[244:247] , v226 offset:17504
    ds_load_tr16_b128 v[248:251] , v226 offset:880
    s_set_vgpr_msb 0xc045
    v_cvt_pk_bf16_f32 v213 , v196 , v197
    v_cvt_pk_bf16_f32 v212 , v198 , v199
    s_set_vgpr_msb 0x45c0
    ds_load_tr16_b128 v[236:239] , v226 offset:17488
    ds_load_tr16_b128 v[240:243] , v226 offset:864
    s_set_vgpr_msb 0xc045
    v_cvt_pk_bf16_f32 v211 , v200 , v201
    s_set_vgpr_msb 0x4540
    v_cvt_pk_bf16_f32 v210 , v232, v233
    s_set_vgpr_msb 0x40c0
    ds_load_tr16_b128 v[128:131] , v226 offset:512
    ds_load_tr16_b128 v[136:139] , v226 offset:528
    s_set_vgpr_msb 0xc007
    s_wait_dscnt 0x8
    v_wmma_f32_16x16x32_bf16 v[154:161], v[120:127] , v[210:217] , v[154:161]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[144:147] , v226 offset:544
    ds_load_tr16_b128 v[152:155] , v226 offset:560
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[146:153], v[112:119] , v[210:217] , v[146:153]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[140:143] , v226 offset:17168
    ds_load_tr16_b128 v[148:151] , v226 offset:17184
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[138:145], v[104:111] , v[210:217] , v[138:145]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[156:159] , v226 offset:17200
    ds_load_tr16_b128 v[160:163] , v226 offset:576
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[130:137], v[96:103] , v[210:217] , v[130:137]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[164:167] , v226 offset:17216
    ds_load_tr16_b128 v[168:171] , v226 offset:592
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[162:169], v[0:7] , v[210:217] , v[162:169]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[172:175] , v226 offset:17232
    ds_load_tr16_b128 v[176:179] , v226 offset:608
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[170:177], v[8:15] , v[210:217] , v[170:177]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[180:183] , v226 offset:17248
    ds_load_tr16_b128 v[184:187] , v226 offset:624
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[178:185], v[16:23] , v[210:217] , v[178:185]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[188:191] , v226 offset:17264
    ds_load_tr16_b128 v[192:195] , v226 offset:768
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[186:193], v[24:31] , v[210:217] , v[186:193]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[196:199] , v226 offset:17408
    ds_load_tr16_b128 v[200:203] , v226 offset:784
    s_set_vgpr_msb 0xc057
    v_wmma_f32_16x16x32_bf16 v[2:9] , v[32:39] , v[210:217] , v[2:9]
    s_set_vgpr_msb 0x57c0
    ds_load_tr16_b128 v[204:207] , v226 offset:17424
    ds_load_tr16_b128 v[208:211] , v226 offset:800
    s_set_vgpr_msb 0xc057
    v_wmma_f32_16x16x32_bf16 v[10:17] , v[40:47] , v[210:217] , v[10:17]
    s_set_vgpr_msb 0x57c0
    ds_load_tr16_b128 v[212:215] , v226 offset:17440
    ds_load_tr16_b128 v[216:219] , v226 offset:816
    s_set_vgpr_msb 0xc057
    v_wmma_f32_16x16x32_bf16 v[18:25] , v[48:55] , v[210:217] , v[18:25]
    s_set_vgpr_msb 0x57c0
    ds_load_tr16_b128 v[220:223] , v226 offset:17456
    ds_load_tr16_b128 v[224:227] , v226 offset:832
    s_set_vgpr_msb 0xc057
    v_wmma_f32_16x16x32_bf16 v[26:33] , v[56:63] , v[210:217] , v[26:33]
    s_set_vgpr_msb 0x57c0
    ds_load_tr16_b128 v[228:231] , v226 offset:17472
    ds_load_tr16_b128 v[232:235] , v226 offset:848
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[194:201], v[64:71] , v[210:217] , v[194:201]
    v_wmma_f32_16x16x32_bf16 v[202:209], v[72:79] , v[210:217] , v[202:209]
    v_wmma_f32_16x16x32_bf16 v[210:217], v[80:87] , v[210:217] , v[210:217]
    v_wmma_f32_16x16x32_bf16 v[218:225], v[88:95] , v[210:217] , v[218:225]
    s_wait_dscnt 0x19
    v_wmma_f32_16x16x32_bf16 v[98:105], v[128:135] , v[210:217] , v[98:105]
    s_set_vgpr_msb 0x754
    s_wait_dscnt 0x0
    v_add3_u32 v184 , s99, v205 , v1
    s_wait_tensorcnt 0x2
    s_barrier_signal -1
    s_barrier_wait 0xffff
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x5481
    ds_load_b128 v[4:7] , v184 offset:32
    ds_load_b128 v[0:3] , v184
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[106:113], v[136:143] , v[210:217] , v[106:113]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[8:11] , v184 offset:64
    ds_load_b128 v[12:15] , v184 offset:96
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[114:121], v[144:151] , v[210:217] , v[114:121]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[16:19] , v184 offset:128
    ds_load_b128 v[20:23] , v184 offset:160
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[122:129], v[152:159] , v[210:217] , v[122:129]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[24:27] , v184 offset:192
    ds_load_b128 v[28:31] , v184 offset:224
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[34:41], v[160:167] , v[210:217] , v[34:41]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[32:35] , v184 offset:256
    ds_load_b128 v[36:39] , v184 offset:288
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[42:49], v[168:175] , v[210:217] , v[42:49]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[40:43] , v184 offset:320
    ds_load_b128 v[44:47] , v184 offset:352
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[50:57], v[176:183] , v[210:217] , v[50:57]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[48:51] , v184 offset:384
    ds_load_b128 v[52:55] , v184 offset:416
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[58:65], v[184:191] , v[210:217] , v[58:65]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[56:59] , v184 offset:448
    ds_load_b128 v[60:63] , v184 offset:480
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[2:9], v[192:199] , v[210:217] , v[2:9]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[64:67] , v184 offset:512
    ds_load_b128 v[68:71] , v184 offset:544
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[10:17], v[200:207] , v[210:217] , v[10:17]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[72:75] , v184 offset:576
    ds_load_b128 v[76:79] , v184 offset:608
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[18:25], v[208:215] , v[210:217] , v[18:25]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[80:83] , v184 offset:640
    ds_load_b128 v[84:87] , v184 offset:672
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[26:33], v[216:223] , v[210:217] , v[26:33]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[88:91] , v184 offset:704
    ds_load_b128 v[92:95] , v184 offset:736
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[66:73], v[224:231] , v[210:217] , v[66:73]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[96:99] , v184 offset:768
    ds_load_b128 v[100:103] , v184 offset:800
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[74:81], v[232:239] , v[210:217] , v[74:81]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[104:107] , v184 offset:832
    ds_load_b128 v[108:111] , v184 offset:864
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[82:89], v[240:247] , v[210:217] , v[82:89]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[112:115] , v184 offset:896
    ds_load_b128 v[116:119] , v184 offset:928
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[90:97], v[248:255] , v[210:217] , v[90:97]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[120:123] , v184 offset:960
    ds_load_b128 v[124:127] , v184 offset:992
    s_set_vgpr_msb 0x8100
    s_cbranch_vccz 2015
    v_mov_b32_e32 v234, v252
    s_and_b32 s0, s24, exec_lo
    s_cselect_b32 s0, s67, s84
    s_add_co_i32 s93, s93, s27
    s_sub_co_i32 s0, s0, s104
    s_lshl_b32 s1, s93, 6
    s_wait_kmcnt 0x0
    s_add_co_i32 s5, s1, s0
    s_cmp_lt_i32 s5, 16
    s_cselect_b32 s1, -1, 0
    s_cmp_eq_u32 s23, -2
    s_cselect_b32 s0, -1, 0
    s_or_b32 s1, s1, s0
    s_and_b32 s1, s1, exec_lo
    s_cselect_b32 s1, 1, 0
    s_cmp_lg_u32 s1, 1
    s_cbranch_scc0 1752
    s_mov_b32 s70, s90
    s_mov_b32 s81, s72
    s_add_co_i32 s0, s31, 0x8200
    s_cmp_lg_u32 s0, 0x20800
    s_cselect_b32 s93, s0, 0
    s_xor_b32 s25, s25, 2
    s_sub_co_u32 s0, s28, s83
    s_max_i32 s96, s0, 0
    s_mul_i32 s3, s25, 0x8200
    s_lshr_b64 s[0:1], s[96:97], 16
    s_lshl_b32 s77, s96, 16
    s_mov_b32 s78, s0
    s_add_co_i32 s69, s37, s3
    s_sub_co_i32 s31, s93, s31
    tensor_load_to_lds s[68:71], s[76:83], s[48:51], s[52:55]
    s_wait_dscnt 0x1e
    s_wait_alu depctr_vm_vsrc(6)
    s_set_vgpr_msb 6
    v_wmma_f32_16x16x32_bf16 v[226:233], v[0:7] , v[174:181] , 0
    s_addk_co_i32 s69, 0x2080
    s_set_vgpr_msb 0x640
    v_cndmask_b32_e32 v201 , v235, v252, vcc_lo
    s_add_co_i32 s2, s20, 3
    s_add_co_i32 s88, s19, s4
    s_add_co_i32 s75, s75, s31
    s_cmp_lt_i32 s2, s98
    s_set_vgpr_msb 0x4011
    v_fma_f32 v235, v36 , s38, -v201
    s_cselect_b32 s4, 0, s98
    s_wait_tensorcnt 0xa
    tensor_load_to_lds s[68:71], s[76:83], s[56:59], s[60:63]
    s_cselect_b32 s3, 0, 0
    s_cselect_b32 s2, s101, s102
    s_cselect_b32 s1, s65, s87
    s_cselect_b32 s0, s64, s86
    s_lshl_b32 s4, s4, 8
    s_set_vgpr_msb 0x1151
    v_fma_f32 v36 , v55 , s38, -v201
    s_sub_co_i32 s4, s30, s4
    s_set_vgpr_msb 0x5111
    v_fma_f32 v255, v54 , s38, -v201
    s_addk_co_i32 s4, 0x100
    s_buffer_load_b512 s[48:63], s[0:3], s4 offset:0x0 nv
    s_set_vgpr_msb 0x1106
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[226:233], v[8:15] , v[166:173] , v[226:233]
    s_set_vgpr_msb 0x681
    ds_load_b128 v[240:243] , v184 offset:17536
    s_set_vgpr_msb 0x8111
    v_fma_f32 v252, v67 , s38, -v201
    s_set_vgpr_msb 0x1140
    v_exp_f32_e32 v185 , v235
    s_set_vgpr_msb 0x4081
    ds_load_b128 v[248:251] , v184 offset:17600
    ds_load_b128 v[252:255] , v184 offset:17632
    s_set_vgpr_msb 0x8141
    v_exp_f32_e32 v67 , v36
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[244:247] , v184 offset:17568
    s_set_vgpr_msb 0x8106
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[16:23] , v[158:165] , v[226:233]
    s_set_vgpr_msb 0x600
    v_exp_f32_e32 v235, v252
    v_nop
    s_set_vgpr_msb 17
    v_fma_f32 v252, v37 , s38, -v201
    s_set_vgpr_msb 0x1181
    ds_load_b128 v[128:131] , v184 offset:16640
    ds_load_b128 v[132:135] , v184 offset:16672
    s_set_vgpr_msb 0x8106
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[24:31] , v[150:157] , v[226:233]
    s_set_vgpr_msb 0x611
    v_fma_f32 v254, v38 , s38, -v201
    s_set_vgpr_msb 0x1140
    v_exp_f32_e32 v186 , v252
    s_set_vgpr_msb 0x4081
    ds_load_b128 v[136:139] , v184 offset:16704
    ds_load_b128 v[140:143] , v184 offset:16736
    s_set_vgpr_msb 0x8151
    v_fma_f32 v37 , v56 , s38, -v201
    v_fma_f32 v36 , v57 , s38, -v201
    s_set_vgpr_msb 0x5106
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[32:39] , v[142:149] , v[226:233]
    s_set_vgpr_msb 0x640
    v_exp_f32_e32 v187 , v254
    s_set_vgpr_msb 0x4011
    v_fma_f32 v252, v39 , s38, -v201
    s_set_vgpr_msb 0x1181
    ds_load_b128 v[144:147] , v184 offset:16768
    ds_load_b128 v[148:151] , v184 offset:16800
    s_set_vgpr_msb 0x8106
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[40:47] , v[134:141] , v[226:233]
    s_set_vgpr_msb 0x611
    v_fma_f32 v254, v40 , s38, -v201
    s_set_vgpr_msb 0x1140
    v_exp_f32_e32 v188 , v252
    s_set_vgpr_msb 0x4081
    ds_load_b128 v[152:155] , v184 offset:16832
    ds_load_b128 v[156:159] , v184 offset:16864
    s_set_vgpr_msb 0x8141
    v_exp_f32_e32 v68 , v37
    s_set_vgpr_msb 0x4106
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[48:55] , v[126:133] , v[226:233]
    s_set_vgpr_msb 0x640
    v_exp_f32_e32 v189 , v254
    s_set_vgpr_msb 0x4011
    v_fma_f32 v252, v41 , s38, -v201
    s_set_vgpr_msb 0x1181
    ds_load_b128 v[160:163] , v184 offset:16896
    ds_load_b128 v[164:167] , v184 offset:16928
    s_set_vgpr_msb 0x8106
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[56:63] , v[118:125] , v[226:233]
    s_set_vgpr_msb 0x611
    v_fma_f32 v254, v42 , s38, -v201
    s_set_vgpr_msb 0x1140
    v_exp_f32_e32 v191 , v252
    s_set_vgpr_msb 0x4081
    ds_load_b128 v[168:171] , v184 offset:16960
    ds_load_b128 v[172:175] , v184 offset:16992
    s_set_vgpr_msb 0x8151
    v_fma_f32 v37 , v58 , s38, -v201
    v_exp_f32_e32 v69 , v36
    s_set_vgpr_msb 0x5106
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[64:71] , v[110:117] , v[226:233]
    s_set_vgpr_msb 0x640
    v_exp_f32_e32 v190 , v254
    s_set_vgpr_msb 0x4011
    v_fma_f32 v252, v43 , s38, -v201
    s_set_vgpr_msb 0x1181
    ds_load_b128 v[176:179] , v184 offset:17024
    ds_load_b128 v[180:183] , v184 offset:17056
    s_set_vgpr_msb 0x8106
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[72:79] , v[102:109] , v[226:233]
    s_set_vgpr_msb 0x611
    v_fma_f32 v254, v44 , s38, -v201
    s_set_vgpr_msb 0x1140
    v_exp_f32_e32 v192 , v252
    s_set_vgpr_msb 0x4081
    ds_load_b128 v[184:187] , v184 offset:17088
    ds_load_b128 v[188:191] , v184 offset:17120
    s_set_vgpr_msb 0x8141
    v_exp_f32_e32 v182 , v37
    s_set_vgpr_msb 0x4106
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[80:87] , v[94:101] , v[226:233]
    s_set_vgpr_msb 0x640
    v_exp_f32_e32 v193 , v254
    s_set_vgpr_msb 0x4011
    v_fma_f32 v252, v45 , s38, -v201
    s_set_vgpr_msb 0x1181
    ds_load_b128 v[192:195] , v184 offset:17152
    ds_load_b128 v[196:199] , v184 offset:17184
    s_set_vgpr_msb 0x8106
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[88:95] , v[86:93] , v[226:233]
    s_set_vgpr_msb 0x611
    v_fma_f32 v254, v46 , s38, -v201
    s_set_vgpr_msb 0x1140
    v_exp_f32_e32 v194 , v252
    s_set_vgpr_msb 0x4081
    ds_load_b128 v[200:203] , v184 offset:17216
    ds_load_b128 v[204:207] , v184 offset:17248
    s_set_vgpr_msb 0x8151
    v_fma_f32 v36 , v59 , s38, -v201
    v_fma_f32 v37 , v60 , s38, -v201
    s_set_vgpr_msb 0x5106
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[96:103] , v[78:85] , v[226:233]
    s_set_vgpr_msb 0x640
    v_exp_f32_e32 v195 , v254
    s_set_vgpr_msb 0x4011
    v_fma_f32 v252, v47 , s38, -v201
    s_set_vgpr_msb 0x1181
    ds_load_b128 v[208:211] , v184 offset:17280
    ds_load_b128 v[212:215] , v184 offset:17312
    s_set_vgpr_msb 0x8106
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[104:111] , v[70:77] , v[226:233]
    s_set_vgpr_msb 0x611
    v_fma_f32 v254, v48 , s38, -v201
    s_set_vgpr_msb 0x1140
    v_exp_f32_e32 v196 , v252
    s_set_vgpr_msb 0x4081
    ds_load_b128 v[216:219] , v184 offset:17344
    ds_load_b128 v[220:223] , v184 offset:17376
    s_set_vgpr_msb 0x8141
    v_exp_f32_e32 v60 , v36
    s_set_vgpr_msb 0x4102
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[112:119] , v[244:251], v[226:233]
    s_set_vgpr_msb 0x211
    v_fma_f32 v252, v49 , s38, -v201
    s_set_vgpr_msb 0x1140
    v_exp_f32_e32 v197 , v254
    s_set_vgpr_msb 0x4081
    ds_load_b128 v[224:227] , v184 offset:17408
    ds_load_b128 v[228:231] , v184 offset:17440
    s_set_vgpr_msb 0x8141
    v_exp_f32_e32 v183 , v37
    s_set_vgpr_msb 0x4102
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[120:127] , v[236:243], v[226:233]
    s_set_vgpr_msb 0x211
    v_fma_f32 v254, v50 , s38, -v201
    s_set_vgpr_msb 0x1151
    v_fma_f32 v36 , v61 , s38, -v201
    v_fma_f32 v37 , v62 , s38, -v201
    s_set_vgpr_msb 0x5140
    v_exp_f32_e32 v198 , v252
    s_set_vgpr_msb 0x4081
    ds_load_b128 v[232:235] , v184 offset:17472
    ds_load_b128 v[236:239] , v184 offset:17504
    s_set_vgpr_msb 0x8140
    v_exp_f32_e32 v199 , v254
    s_set_vgpr_msb 0x4011
    v_fma_f32 v252, v51 , s38, -v201
    v_fma_f32 v254, v52 , s38, -v201
    s_set_vgpr_msb 0x1151
    v_exp_f32_e32 v61 , v36
    v_nop
    v_fma_f32 v36 , v63 , s38, -v201
    v_exp_f32_e32 v62 , v37
    v_nop
    v_fma_f32 v37 , v64 , s38, -v201
    s_set_vgpr_msb 0x5140
    v_exp_f32_e32 v200 , v252
    s_set_vgpr_msb 0x4000
    v_exp_f32_e32 v252, v254
    v_nop
    s_set_vgpr_msb 17
    v_fma_f32 v254, v53 , s38, -v201
    s_set_vgpr_msb 0x1151
    v_exp_f32_e32 v63 , v36
    v_nop
    v_fma_f32 v36 , v65 , s38, -v201
    v_exp_f32_e32 v64 , v37
    v_nop
    v_fma_f32 v37 , v66 , s38, -v201
    s_set_vgpr_msb 0x5100
    v_exp_f32_e32 v254, v254
    v_exp_f32_e32 v255, v255
    s_set_vgpr_msb 0x41
    v_exp_f32_e32 v65 , v36
    v_exp_f32_e32 v66 , v37
    s_wait_dscnt 0x1a
    v_nop
    s_set_vgpr_msb 0x4156
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[128:135] , v[174:181] , 0
    v_add3_u32 v52 , s88, v205 , v1
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v44 , v185 , v186
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[4:7] , v52 offset:32
    ds_load_b128 v[0:3] , v52
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[136:143] , v[166:173] , v[36:43]
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v45 , v187 , v188
    v_add_f32_e32 v44 , v44 , v45
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[8:11] , v52 offset:64
    ds_load_b128 v[12:15] , v52 offset:96
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[144:151] , v[158:165] , v[36:43]
    s_set_vgpr_msb 0x5645
    v_dual_add_f32 v45 , v189 , v191 :: v_dual_add_f32 v46 , v190 , v192
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[16:19] , v52 offset:128
    ds_load_b128 v[20:23] , v52 offset:160
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[152:159] , v[150:157] , v[36:43]
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v45 , v45 , v46
    v_add_f32_e32 v44 , v44 , v45
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[24:27] , v52 offset:192
    ds_load_b128 v[28:31] , v52 offset:224
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[160:167] , v[142:149] , v[36:43]
    s_set_vgpr_msb 0x5645
    v_dual_add_f32 v45 , v193 , v194 :: v_dual_add_f32 v46 , v195 , v196
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[32:35] , v52 offset:256
    ds_load_b128 v[36:39] , v52 offset:288
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[168:175] , v[134:141] , v[36:43]
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v45 , v45 , v46
    v_add_f32_e32 v46 , v197 , v198
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[40:43] , v52 offset:320
    ds_load_b128 v[44:47] , v52 offset:352
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[176:183] , v[126:133] , v[36:43]
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v47 , v199 , v200
    v_add_f32_e32 v46 , v46 , v47
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[48:51] , v52 offset:384
    ds_load_b128 v[52:55] , v52 offset:416
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[184:191] , v[118:125] , v[36:43]
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v45 , v45 , v46
    v_add_f32_e32 v44 , v44 , v45
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[56:59] , v52 offset:448
    ds_load_b128 v[60:63] , v52 offset:480
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[192:199] , v[110:117] , v[36:43]
    s_set_vgpr_msb 0x5640
    v_add_f32_e32 v45 , v252, v254
    s_set_vgpr_msb 0x4044
    v_add_f32_e32 v46 , v255, v67
    s_set_vgpr_msb 0x4481
    ds_load_b128 v[64:67] , v52 offset:512
    ds_load_b128 v[68:71] , v52 offset:544
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[200:207] , v[102:109] , v[36:43]
    s_set_vgpr_msb 0x5645
    v_dual_add_f32 v45 , v45 , v46 :: v_dual_add_f32 v46 , v68 , v69
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[72:75] , v52 offset:576
    ds_load_b128 v[76:79] , v52 offset:608
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[208:215] , v[94:101] , v[36:43]
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v47 , v182 , v60
    v_add_f32_e32 v46 , v46 , v47
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[80:83] , v52 offset:640
    ds_load_b128 v[84:87] , v52 offset:672
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[216:223] , v[86:93] , v[36:43]
    s_set_vgpr_msb 0x5645
    v_dual_add_f32 v47 , v183 , v61 :: v_dual_add_f32 v45 , v45 , v46
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[88:91] , v52 offset:704
    ds_load_b128 v[92:95] , v52 offset:736
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[224:231] , v[78:85] , v[36:43]
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v46 , v62 , v63
    v_add_f32_e32 v46 , v47 , v46
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[96:99] , v52 offset:768
    ds_load_b128 v[100:103] , v52 offset:800
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[232:239] , v[70:77] , v[36:43]
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v47 , v64 , v65
    s_set_vgpr_msb 0x4541
    v_add_f32_e32 v48 , v66 , v235
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[104:107] , v52 offset:832
    ds_load_b128 v[108:111] , v52 offset:864
    s_set_vgpr_msb 0x8152
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[240:247] , v[244:251], v[36:43]
    s_set_vgpr_msb 0x5245
    v_add_f32_e32 v47 , v47 , v48
    v_add_f32_e32 v46 , v46 , v47
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[112:115] , v52 offset:896
    ds_load_b128 v[116:119] , v52 offset:928
    s_set_vgpr_msb 0x8152
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[248:255] , v[236:243], v[36:43]
    s_set_vgpr_msb 0x5245
    v_add_f32_e32 v45 , v45 , v46
    s_wait_alu depctr_vm_vsrc(6)
    v_add_f32_e32 v184 , v44 , v45
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[120:123] , v52 offset:960
    ds_load_b128 v[124:127] , v52 offset:992
    s_set_vgpr_msb 0x8141
    v_permlane_xor_b32 v201 , v184 , 16, 32
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[128:131] , v52 offset:16640
    s_set_vgpr_msb 0x8146
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[0:7] , v[174:181] , 0
    s_set_vgpr_msb 0x4681
    ds_load_b128 v[132:135] , v52 offset:16672
    s_wait_alu depctr_va_vdst(0)
    ds_load_b128 v[136:139] , v52 offset:16704
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[8:15] , v[166:173] , v[44:51]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[140:143] , v52 offset:16736
    ds_load_b128 v[144:147] , v52 offset:16768
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[16:23] , v[158:165] , v[44:51]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[148:151] , v52 offset:16800
    ds_load_b128 v[152:155] , v52 offset:16832
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[24:31] , v[150:157] , v[44:51]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[156:159] , v52 offset:16864
    ds_load_b128 v[160:163] , v52 offset:16896
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[32:39] , v[142:149] , v[44:51]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[164:167] , v52 offset:16928
    ds_load_b128 v[168:171] , v52 offset:16960
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[40:47] , v[134:141] , v[44:51]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[172:175] , v52 offset:16992
    ds_load_b128 v[176:179] , v52 offset:17024
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[48:55] , v[126:133] , v[44:51]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[180:183] , v52 offset:17056
    ds_load_b128 v[184:187] , v52 offset:17088
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[56:63] , v[118:125] , v[44:51]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[188:191] , v52 offset:17120
    ds_load_b128 v[192:195] , v52 offset:17152
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[64:71] , v[110:117] , v[44:51]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[196:199] , v52 offset:17184
    ds_load_b128 v[200:203] , v52 offset:17216
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[72:79] , v[102:109] , v[44:51]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[204:207] , v52 offset:17248
    ds_load_b128 v[208:211] , v52 offset:17280
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[80:87] , v[94:101] , v[44:51]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[212:215] , v52 offset:17312
    ds_load_b128 v[216:219] , v52 offset:17344
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[88:95] , v[86:93] , v[44:51]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[220:223] , v52 offset:17376
    ds_load_b128 v[224:227] , v52 offset:17408
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[96:103] , v[78:85] , v[44:51]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[228:231] , v52 offset:17440
    ds_load_b128 v[232:235] , v52 offset:17472
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[104:111] , v[70:77] , v[44:51]
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[236:239] , v52 offset:17504
    ds_load_b128 v[240:243] , v52 offset:17536
    s_set_vgpr_msb 0x8152
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[112:119] , v[244:251], v[44:51]
    s_set_vgpr_msb 0x5281
    ds_load_b128 v[244:247] , v52 offset:17568
    ds_load_b128 v[248:251] , v52 offset:17600
    s_set_vgpr_msb 0x8152
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[120:127] , v[236:243], v[44:51]
    s_set_vgpr_msb 0x5281
    ds_load_b128 v[252:255] , v52 offset:17632
    s_wait_dscnt 0x1e
    s_wait_alu depctr_vm_vsrc(0)
    s_set_vgpr_msb 0x8146
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[128:135] , v[174:181] , 0
    s_set_vgpr_msb 0x4640
    v_add_nc_u32_e32 v202 , s75, v1
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x40c1
    ds_load_tr16_b128 v[0:3] , v202
    ds_load_tr16_b128 v[4:7] , v202 offset:16640
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[136:143] , v[166:173] , v[52:59]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[8:11] , v202 offset:16
    ds_load_tr16_b128 v[16:19] , v202 offset:32
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[144:151] , v[158:165] , v[52:59]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[24:27] , v202 offset:48
    ds_load_tr16_b128 v[12:15] , v202 offset:16656
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[152:159] , v[150:157] , v[52:59]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[20:23] , v202 offset:16672
    ds_load_tr16_b128 v[28:31] , v202 offset:16688
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[160:167] , v[142:149] , v[52:59]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[32:35] , v202 offset:64
    ds_load_tr16_b128 v[36:39] , v202 offset:16704
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[168:175] , v[134:141] , v[52:59]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[40:43] , v202 offset:80
    ds_load_tr16_b128 v[44:47] , v202 offset:16720
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[176:183] , v[126:133] , v[52:59]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[48:51] , v202 offset:96
    ds_load_tr16_b128 v[52:55] , v202 offset:16736
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[184:191] , v[118:125] , v[52:59]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[56:59] , v202 offset:112
    ds_load_tr16_b128 v[60:63] , v202 offset:16752
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[192:199] , v[110:117] , v[52:59]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[64:67] , v202 offset:256
    ds_load_tr16_b128 v[68:71] , v202 offset:16896
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[200:207] , v[102:109] , v[52:59]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[72:75] , v202 offset:272
    ds_load_tr16_b128 v[76:79] , v202 offset:16912
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[208:215] , v[94:101] , v[52:59]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[80:83] , v202 offset:288
    ds_load_tr16_b128 v[84:87] , v202 offset:16928
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[216:223] , v[86:93] , v[52:59]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[88:91] , v202 offset:304
    ds_load_tr16_b128 v[92:95] , v202 offset:16944
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[224:231] , v[78:85] , v[52:59]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[96:99] , v202 offset:320
    ds_load_tr16_b128 v[100:103] , v202 offset:16960
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[232:239] , v[70:77] , v[52:59]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[104:107] , v202 offset:336
    ds_load_tr16_b128 v[108:111] , v202 offset:16976
    s_set_vgpr_msb 0xc152
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[240:247] , v[244:251], v[52:59]
    s_set_vgpr_msb 0x52c1
    ds_load_tr16_b128 v[112:115] , v202 offset:352
    ds_load_tr16_b128 v[116:119] , v202 offset:16992
    s_set_vgpr_msb 0xc152
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[248:255] , v[236:243], v[52:59]
    s_set_vgpr_msb 0x52c1
    ds_load_tr16_b128 v[120:123] , v202 offset:368
    ds_load_tr16_b128 v[124:127] , v202 offset:17008
    s_cmp_lt_i32 s20, s98
    s_cselect_b32 s1, 0, s98
    s_cselect_b32 s0, s67, s84
    s_lshl_b32 s1, s1, 6
    s_sub_co_i32 s2, s26, s1
    s_cmp_le_i32 s2, s0
    s_set_vgpr_msb 0xc100
    s_cbranch_scc0 1426
    s_add_co_i32 s0, s29, 0x8200
    s_set_vgpr_msb 0x45
    v_add_f32_e32 v184 , v184 , v201
    s_cmp_lg_u32 s0, 0x20800
    s_cselect_b32 s22, s0, 0
    s_add_co_i32 s0, s36, s31
    v_add_f32_e32 v34 , v34 , v184
    s_sub_co_i32 s1, s22, s29
    s_add_co_i32 s21, s99, s1
    s_set_vgpr_msb 0x45c1
    ds_load_tr16_b128 v[132:135] , v202 offset:17152
    s_set_vgpr_msb 0xc145
    v_cvt_pk_bf16_f32 v212 , v189 , v191
    v_cvt_pk_bf16_f32 v211 , v187 , v188
    s_set_vgpr_msb 0x45c1
    ds_load_tr16_b128 v[156:159] , v202 offset:17200
    ds_load_tr16_b128 v[160:163] , v202 offset:576
    s_set_vgpr_msb 0xc145
    v_cvt_pk_bf16_f32 v210 , v185 , v186
    v_cvt_pk_bf16_f32 v217 , v199 , v200
    s_set_vgpr_msb 0x45c1
    ds_load_tr16_b128 v[164:167] , v202 offset:17216
    ds_load_tr16_b128 v[168:171] , v202 offset:592
    s_set_vgpr_msb 0xc145
    v_cvt_pk_bf16_f32 v216 , v197 , v198
    v_cvt_pk_bf16_f32 v215 , v195 , v196
    s_set_vgpr_msb 0x45c1
    ds_load_tr16_b128 v[172:175] , v202 offset:17232
    ds_load_tr16_b128 v[176:179] , v202 offset:608
    s_set_vgpr_msb 0xc145
    v_cvt_pk_bf16_f32 v214 , v193 , v194
    v_cvt_pk_bf16_f32 v213 , v190 , v192
    s_set_vgpr_msb 0x45c1
    ds_load_tr16_b128 v[180:183] , v202 offset:17248
    ds_load_tr16_b128 v[184:187] , v202 offset:624
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x22
    v_wmma_f32_16x16x32_bf16 v[178:185], v[16:23] , v[210:217] , v[178:185]
    s_set_vgpr_msb 0x740
    v_max3_num_f32 v184 , v226, v227, v228
    v_max3_num_f32 v185 , v230, v231, v232
    s_set_vgpr_msb 0x40c1
    ds_load_tr16_b128 v[188:191] , v202 offset:17264
    ds_load_tr16_b128 v[192:195] , v202 offset:768
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[186:193], v[24:31] , v[210:217] , v[186:193]
    s_set_vgpr_msb 0x755
    v_max3_num_f32 v186 , v36 , v37 , v38
    s_set_vgpr_msb 0x5551
    v_max3_num_f32 v184 , v184 , v229, v185
    s_set_vgpr_msb 0x51c1
    ds_load_tr16_b128 v[196:199] , v202 offset:17408
    ds_load_tr16_b128 v[200:203] , v202 offset:784
    s_set_vgpr_msb 0xc157
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[2:9] , v[32:39] , v[210:217] , v[2:9]
    s_set_vgpr_msb 0x5755
    v_max3_num_f32 v185 , v40 , v41 , v42
    v_max3_num_f32 v185 , v186 , v39 , v185
    s_set_vgpr_msb 0x55c1
    ds_load_tr16_b128 v[204:207] , v202 offset:17424
    ds_load_tr16_b128 v[208:211] , v202 offset:800
    s_set_vgpr_msb 0xc157
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[10:17] , v[40:47] , v[210:217] , v[10:17]
    s_set_vgpr_msb 0x5745
    v_max_num_f32_e32 v186 , v43 , v43
    s_set_vgpr_msb 0x4551
    v_max3_num_f32 v184 , v184 , v233, v185
    s_set_vgpr_msb 0x51c1
    ds_load_tr16_b128 v[212:215] , v202 offset:17440
    ds_load_tr16_b128 v[216:219] , v202 offset:816
    s_set_vgpr_msb 0xc157
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[18:25] , v[48:55] , v[210:217] , v[18:25]
    s_set_vgpr_msb 0x5755
    v_max3_num_f32 v185 , v44 , v45 , v46
    v_max_num_f32_e32 v184 , v184 , v186
    s_set_vgpr_msb 0x55c1
    ds_load_tr16_b128 v[220:223] , v202 offset:17456
    ds_load_tr16_b128 v[224:227] , v202 offset:832
    s_set_vgpr_msb 0xc157
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[26:33] , v[56:63] , v[210:217] , v[26:33]
    s_set_vgpr_msb 0x5755
    v_max3_num_f32 v186 , v48 , v49 , v50
    v_max3_num_f32 v185 , v185 , v47 , v186
    s_set_vgpr_msb 0x55c1
    ds_load_tr16_b128 v[228:231] , v202 offset:17472
    ds_load_tr16_b128 v[232:235] , v202 offset:848
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[194:201], v[64:71] , v[210:217] , v[194:201]
    s_set_vgpr_msb 0x755
    v_max3_num_f32 v186 , v52 , v53 , v54
    v_max3_num_f32 v187 , v56 , v57 , v58
    s_set_vgpr_msb 0x55c1
    ds_load_tr16_b128 v[236:239] , v202 offset:17488
    ds_load_tr16_b128 v[240:243] , v202 offset:864
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[202:209], v[72:79] , v[210:217] , v[202:209]
    s_set_vgpr_msb 0x755
    v_max3_num_f32 v186 , v186 , v55 , v187
    v_max3_num_f32 v185 , v185 , v51 , v186
    s_set_vgpr_msb 0x55c1
    ds_load_tr16_b128 v[244:247] , v202 offset:17504
    ds_load_tr16_b128 v[248:251] , v202 offset:880
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[210:217], v[80:87] , v[210:217] , v[210:217]
    s_set_vgpr_msb 0x745
    v_max_num_f32_e32 v186 , v59 , v59
    v_max_num_f32_e32 v185 , v185 , v186
    s_set_vgpr_msb 0x45c1
    ds_load_tr16_b128 v[252:255] , v202 offset:17520
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x22
    v_wmma_f32_16x16x32_bf16 v[218:225], v[88:95] , v[210:217] , v[218:225]
    s_set_vgpr_msb 0x740
    v_max_num_f32_e32 v186 , v234, v234
    s_set_vgpr_msb 0x4045
    v_max3_num_f32 v184 , v184 , v185 , 0xff7fffff
    v_permlane_xor_b32 v185 , v184 , 16, 32
    s_set_vgpr_msb 0x45c1
    ds_load_tr16_b128 v[140:143] , v202 offset:17168
    ds_load_tr16_b128 v[148:151] , v202 offset:17184
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x22
    v_wmma_f32_16x16x32_bf16 v[130:137], v[96:103] , v[210:217] , v[130:137]
    s_set_vgpr_msb 0x745
    v_max_num_f32_e32 v185 , v185 , v185
    v_max_num_f32_e32 v184 , v184 , v185
    s_set_vgpr_msb 0x45c1
    ds_load_tr16_b128 v[144:147] , v202 offset:544
    ds_load_tr16_b128 v[152:155] , v202 offset:560
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x22
    v_wmma_f32_16x16x32_bf16 v[138:145], v[104:111] , v[210:217] , v[138:145]
    s_set_vgpr_msb 0x744
    v_dual_mul_f32 v185 , s38, v184 :: v_dual_fma_f32 v184 , s38, v184 , -v234
    s_set_vgpr_msb 0x44c5
    ds_load_tr16_b128 v[128:131] , v202 offset:512
    ds_load_tr16_b128 v[136:139] , v202 offset:528
    v_cmp_ge_f32_e32 vcc_lo, 0x41000000, v184
    s_set_vgpr_msb 0xc507
    s_wait_dscnt 0x22
    v_wmma_f32_16x16x32_bf16 v[146:153], v[112:119] , v[210:217] , v[146:153]
    s_cmp_eq_u32 vcc_lo, exec_lo
    s_cselect_b32 vcc_lo, -1, 0
    s_set_vgpr_msb 0x745
    v_max_num_f32_e32 v184 , v186 , v185
    s_set_vgpr_msb 0x4507
    s_wait_dscnt 0x20
    v_wmma_f32_16x16x32_bf16 v[154:161], v[120:127] , v[210:217] , v[154:161]
    v_wmma_f32_16x16x32_bf16 v[170:177], v[8:15] , v[210:217] , v[170:177]
    v_wmma_f32_16x16x32_bf16 v[162:169], v[0:7] , v[210:217] , v[162:169]
    s_wait_dscnt 0x1
    v_wmma_f32_16x16x32_bf16 v[98:105], v[128:135] , v[210:217] , v[98:105]
    s_set_vgpr_msb 0x740
    v_add_nc_u32_e32 v185 , s0, v1
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x40c1
    ds_load_tr16_b128 v[0:3] , v185
    ds_load_tr16_b128 v[4:7] , v185 offset:16640
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x2
    v_wmma_f32_16x16x32_bf16 v[106:113], v[136:143] , v[210:217] , v[106:113]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[8:11] , v185 offset:16
    ds_load_tr16_b128 v[16:19] , v185 offset:32
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[114:121], v[144:151] , v[210:217] , v[114:121]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[24:27] , v185 offset:48
    ds_load_tr16_b128 v[12:15] , v185 offset:16656
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[122:129], v[152:159] , v[210:217] , v[122:129]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[20:23] , v185 offset:16672
    ds_load_tr16_b128 v[28:31] , v185 offset:16688
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[34:41], v[160:167] , v[210:217] , v[34:41]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[32:35] , v185 offset:64
    ds_load_tr16_b128 v[36:39] , v185 offset:16704
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[42:49], v[168:175] , v[210:217] , v[42:49]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[40:43] , v185 offset:80
    ds_load_tr16_b128 v[44:47] , v185 offset:16720
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[50:57], v[176:183] , v[210:217] , v[50:57]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[48:51] , v185 offset:96
    ds_load_tr16_b128 v[52:55] , v185 offset:16736
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[58:65], v[184:191] , v[210:217] , v[58:65]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[56:59] , v185 offset:112
    ds_load_tr16_b128 v[60:63] , v185 offset:16752
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[2:9], v[192:199] , v[210:217] , v[2:9]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[64:67] , v185 offset:256
    ds_load_tr16_b128 v[68:71] , v185 offset:16896
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[10:17], v[200:207] , v[210:217] , v[10:17]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[72:75] , v185 offset:272
    ds_load_tr16_b128 v[76:79] , v185 offset:16912
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[18:25], v[208:215] , v[210:217] , v[18:25]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[80:83] , v185 offset:288
    ds_load_tr16_b128 v[84:87] , v185 offset:16928
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[26:33], v[216:223] , v[210:217] , v[26:33]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[88:91] , v185 offset:304
    ds_load_tr16_b128 v[92:95] , v185 offset:16944
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[66:73], v[224:231] , v[210:217] , v[66:73]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[96:99] , v185 offset:320
    ds_load_tr16_b128 v[100:103] , v185 offset:16960
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[74:81], v[232:239] , v[210:217] , v[74:81]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[104:107] , v185 offset:336
    ds_load_tr16_b128 v[108:111] , v185 offset:16976
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[82:89], v[240:247] , v[210:217] , v[82:89]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[112:115] , v185 offset:352
    ds_load_tr16_b128 v[116:119] , v185 offset:16992
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[90:97], v[248:255] , v[210:217] , v[90:97]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[120:123] , v185 offset:368
    ds_load_tr16_b128 v[124:127] , v185 offset:17008
    ds_load_tr16_b128 v[132:135] , v185 offset:17152
    s_set_vgpr_msb 0xc141
    v_cvt_pk_bf16_f32 v193 , v66 , v235
    s_set_vgpr_msb 0x4145
    v_cvt_pk_bf16_f32 v192 , v64 , v65
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x45c1
    ds_load_tr16_b128 v[252:255] , v185 offset:17520
    s_set_vgpr_msb 0xc145
    v_cvt_pk_bf16_f32 v191 , v62 , v63
    v_cvt_pk_bf16_f32 v190 , v183 , v61
    s_set_vgpr_msb 0x45c1
    ds_load_tr16_b128 v[244:247] , v185 offset:17504
    ds_load_tr16_b128 v[248:251] , v185 offset:880
    s_set_vgpr_msb 0xc145
    v_cvt_pk_bf16_f32 v189 , v182 , v60
    v_cvt_pk_bf16_f32 v188 , v68 , v69
    s_set_vgpr_msb 0x45c1
    ds_load_tr16_b128 v[236:239] , v185 offset:17488
    ds_load_tr16_b128 v[240:243] , v185 offset:864
    s_set_vgpr_msb 0xc144
    v_cvt_pk_bf16_f32 v187 , v255, v67
    s_set_vgpr_msb 0x4440
    v_cvt_pk_bf16_f32 v186 , v252, v254
    s_set_vgpr_msb 0x40c1
    ds_load_tr16_b128 v[128:131] , v185 offset:512
    ds_load_tr16_b128 v[136:139] , v185 offset:528
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x8
    v_wmma_f32_16x16x32_bf16 v[154:161], v[120:127] , v[186:193] , v[154:161]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[144:147] , v185 offset:544
    ds_load_tr16_b128 v[152:155] , v185 offset:560
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[146:153], v[112:119] , v[186:193] , v[146:153]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[140:143] , v185 offset:17168
    ds_load_tr16_b128 v[148:151] , v185 offset:17184
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[138:145], v[104:111] , v[186:193] , v[138:145]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[156:159] , v185 offset:17200
    ds_load_tr16_b128 v[160:163] , v185 offset:576
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[130:137], v[96:103] , v[186:193] , v[130:137]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[164:167] , v185 offset:17216
    ds_load_tr16_b128 v[168:171] , v185 offset:592
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[162:169], v[0:7] , v[186:193] , v[162:169]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[172:175] , v185 offset:17232
    ds_load_tr16_b128 v[176:179] , v185 offset:608
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[170:177], v[8:15] , v[186:193] , v[170:177]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[180:183] , v185 offset:17248
    ds_load_tr16_b128 v[184:187] , v185 offset:624
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[178:185], v[16:23] , v[186:193] , v[178:185]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[188:191] , v185 offset:17264
    ds_load_tr16_b128 v[192:195] , v185 offset:768
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[186:193], v[24:31] , v[186:193] , v[186:193]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[196:199] , v185 offset:17408
    ds_load_tr16_b128 v[200:203] , v185 offset:784
    s_set_vgpr_msb 0xc157
    v_wmma_f32_16x16x32_bf16 v[2:9] , v[32:39] , v[186:193] , v[2:9]
    s_set_vgpr_msb 0x57c1
    ds_load_tr16_b128 v[204:207] , v185 offset:17424
    ds_load_tr16_b128 v[208:211] , v185 offset:800
    s_set_vgpr_msb 0xc157
    v_wmma_f32_16x16x32_bf16 v[10:17] , v[40:47] , v[186:193] , v[10:17]
    s_set_vgpr_msb 0x57c1
    ds_load_tr16_b128 v[212:215] , v185 offset:17440
    ds_load_tr16_b128 v[216:219] , v185 offset:816
    s_set_vgpr_msb 0xc157
    v_wmma_f32_16x16x32_bf16 v[18:25] , v[48:55] , v[186:193] , v[18:25]
    s_set_vgpr_msb 0x57c1
    ds_load_tr16_b128 v[220:223] , v185 offset:17456
    ds_load_tr16_b128 v[224:227] , v185 offset:832
    s_set_vgpr_msb 0xc157
    v_wmma_f32_16x16x32_bf16 v[26:33] , v[56:63] , v[186:193] , v[26:33]
    s_set_vgpr_msb 0x57c1
    ds_load_tr16_b128 v[228:231] , v185 offset:17472
    ds_load_tr16_b128 v[232:235] , v185 offset:848
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[194:201], v[64:71] , v[186:193] , v[194:201]
    v_wmma_f32_16x16x32_bf16 v[202:209], v[72:79] , v[186:193] , v[202:209]
    v_wmma_f32_16x16x32_bf16 v[210:217], v[80:87] , v[186:193] , v[210:217]
    v_wmma_f32_16x16x32_bf16 v[218:225], v[88:95] , v[186:193] , v[218:225]
    s_wait_dscnt 0x19
    v_wmma_f32_16x16x32_bf16 v[98:105], v[128:135] , v[186:193] , v[98:105]
    s_set_vgpr_msb 0x714
    s_wait_dscnt 0x0
    v_add3_u32 v235, s21, v205 , v1
    s_wait_tensorcnt 0x2
    s_barrier_signal -1
    s_barrier_wait 0xffff
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x1480
    ds_load_b128 v[4:7] , v235 offset:32
    ds_load_b128 v[0:3] , v235
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[106:113], v[136:143] , v[186:193] , v[106:113]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[8:11] , v235 offset:64
    ds_load_b128 v[12:15] , v235 offset:96
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[114:121], v[144:151] , v[186:193] , v[114:121]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[16:19] , v235 offset:128
    ds_load_b128 v[20:23] , v235 offset:160
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[122:129], v[152:159] , v[186:193] , v[122:129]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[24:27] , v235 offset:192
    ds_load_b128 v[28:31] , v235 offset:224
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[34:41], v[160:167] , v[186:193] , v[34:41]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[32:35] , v235 offset:256
    ds_load_b128 v[36:39] , v235 offset:288
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[42:49], v[168:175] , v[186:193] , v[42:49]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[40:43] , v235 offset:320
    ds_load_b128 v[44:47] , v235 offset:352
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[50:57], v[176:183] , v[186:193] , v[50:57]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[48:51] , v235 offset:384
    ds_load_b128 v[52:55] , v235 offset:416
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[58:65], v[184:191] , v[186:193] , v[58:65]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[56:59] , v235 offset:448
    ds_load_b128 v[60:63] , v235 offset:480
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[2:9], v[192:199] , v[186:193] , v[2:9]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[64:67] , v235 offset:512
    ds_load_b128 v[68:71] , v235 offset:544
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[10:17], v[200:207] , v[186:193] , v[10:17]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[72:75] , v235 offset:576
    ds_load_b128 v[76:79] , v235 offset:608
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[18:25], v[208:215] , v[186:193] , v[18:25]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[80:83] , v235 offset:640
    ds_load_b128 v[84:87] , v235 offset:672
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[26:33], v[216:223] , v[186:193] , v[26:33]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[88:91] , v235 offset:704
    ds_load_b128 v[92:95] , v235 offset:736
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[66:73], v[224:231] , v[186:193] , v[66:73]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[96:99] , v235 offset:768
    ds_load_b128 v[100:103] , v235 offset:800
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[74:81], v[232:239] , v[186:193] , v[74:81]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[104:107] , v235 offset:832
    ds_load_b128 v[108:111] , v235 offset:864
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[82:89], v[240:247] , v[186:193] , v[82:89]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[112:115] , v235 offset:896
    ds_load_b128 v[116:119] , v235 offset:928
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[90:97], v[248:255] , v[186:193] , v[90:97]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[120:123] , v235 offset:960
    ds_load_b128 v[124:127] , v235 offset:992
    s_set_vgpr_msb 0x8000
    s_cbranch_vccz 969
    v_mov_b32_e32 v252, v234
    s_set_vgpr_msb 0x41
    v_cndmask_b32_e32 v60 , v184 , v234, vcc_lo
    s_set_vgpr_msb 0x4108
    s_wait_dscnt 0x1e
    v_lshrrev_b32_e32 v234, 16, v3
    v_nop
    s_set_vgpr_msb 0x848
    v_dual_lshrrev_b32 v186 , 16, v4 :: v_dual_lshrrev_b32 v187 , 16, v2
    s_wait_alu depctr_vm_vsrc(0)
    s_set_vgpr_msb 0x4818
    v_lshrrev_b32_e32 v235, 16, v5
    v_fma_f32 v226, v226, s38, -v60
    v_fma_f32 v227, v227, s38, -v60
    v_fma_f32 v228, v228, s38, -v60
    v_fma_f32 v229, v229, s38, -v60
    v_fma_f32 v230, v230, s38, -v60
    v_exp_f32_e32 v254, v226
    v_nop
    v_fma_f32 v226, v231, s38, -v60
    s_set_vgpr_msb 0x1840
    v_exp_f32_e32 v182 , v227
    v_nop
    s_set_vgpr_msb 0x4010
    v_fma_f32 v227, v232, s38, -v60
    s_set_vgpr_msb 0x1040
    v_exp_f32_e32 v183 , v228
    v_nop
    s_set_vgpr_msb 0x4010
    v_fma_f32 v228, v233, s38, -v60
    v_exp_f32_e32 v255, v229
    v_nop
    s_set_vgpr_msb 0x1011
    v_fma_f32 v229, v36 , s38, -v60
    s_set_vgpr_msb 0x1140
    v_exp_f32_e32 v185 , v230
    v_nop
    s_set_vgpr_msb 0x4011
    v_fma_f32 v230, v37 , s38, -v60
    v_fma_f32 v231, v38 , s38, -v60
    s_set_vgpr_msb 0x1140
    v_exp_f32_e32 v69 , v226
    s_set_vgpr_msb 0x4080
    v_mov_b16_e64 v3.h , v234.l op_sel:[0,1]
    s_set_vgpr_msb 0x8000
    v_exp_f32_e32 v226, v227
    s_set_vgpr_msb 0x81
    v_mov_b16_e64 v2.h , v187.l op_sel:[0,1]
    s_set_vgpr_msb 0x8100
    v_exp_f32_e32 v227, v228
    s_set_vgpr_msb 0x81
    v_mov_b16_e64 v4.h , v186.l op_sel:[0,1]
    s_set_vgpr_msb 0x8100
    v_exp_f32_e32 v228, v229
    s_set_vgpr_msb 17
    v_fma_f32 v232, v43 , s38, -v60
    s_set_vgpr_msb 0x1100
    v_exp_f32_e32 v229, v230
    v_nop
    s_set_vgpr_msb 17
    v_fma_f32 v230, v39 , s38, -v60
    s_set_vgpr_msb 0x1100
    v_exp_f32_e32 v234, v231
    v_nop
    s_set_vgpr_msb 17
    v_fma_f32 v231, v40 , s38, -v60
    s_set_vgpr_msb 0x1140
    v_mov_b64_e32 v[62:63] , s[38:39]
    s_add_co_i32 s19, s88, s1
    v_exp_f32_e32 v186 , v230
    v_nop
    s_set_vgpr_msb 0x4011
    v_fma_f32 v230, v41 , s38, -v60
    s_set_vgpr_msb 0x1140
    v_exp_f32_e32 v187 , v231
    v_nop
    s_set_vgpr_msb 0x4011
    v_fma_f32 v231, v42 , s38, -v60
    s_add_co_i32 s1, s93, 0x8200
    s_set_vgpr_msb 0x1148
    s_wait_dscnt 0x1c
    v_dual_lshrrev_b32 v61 , 16, v15 :: v_dual_lshrrev_b32 v64 , 16, v14
    v_dual_lshrrev_b32 v65 , 16, v13 :: v_dual_lshrrev_b32 v66 , 16, v12
    v_dual_lshrrev_b32 v67 , 16, v11 :: v_dual_lshrrev_b32 v68 , 16, v10
    v_dual_lshrrev_b32 v184 , 16, v9 :: v_dual_lshrrev_b32 v188 , 16, v8
    v_dual_lshrrev_b32 v189 , 16, v7 :: v_dual_lshrrev_b32 v190 , 16, v6
    v_dual_lshrrev_b32 v191 , 16, v1 :: v_dual_lshrrev_b32 v192 , 16, v0
    s_cmp_lg_u32 s1, 0x20800
    s_set_vgpr_msb 0x4880
    v_mov_b16_e64 v5.h , v235.l op_sel:[0,1]
    s_set_vgpr_msb 0x8000
    v_exp_f32_e32 v235, v230
    s_cselect_b32 s31, s1, 0
    v_exp_f32_e32 v230, v231
    s_set_vgpr_msb 0x44
    v_add_nc_u32_e32 v35 , 0xffffff80, v35
    s_set_vgpr_msb 0x4400
    v_exp_f32_e32 v231, v232
    s_set_vgpr_msb 0x81
    v_mov_b16_e64 v0.h , v192.l op_sel:[0,1]
    v_mov_b16_e64 v1.h , v191.l op_sel:[0,1]
    v_mov_b16_e64 v6.h , v190.l op_sel:[0,1]
    v_mov_b16_e64 v7.h , v189.l op_sel:[0,1]
    s_set_vgpr_msb 0x8155
    v_pk_fma_f32 v[202:203] , v[44:45] , v[62:63] , v[60:61] op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x5581
    v_mov_b16_e64 v8.h , v188.l op_sel:[0,1]
    s_set_vgpr_msb 0x8155
    v_pk_fma_f32 v[200:201] , v[46:47] , v[62:63] , v[60:61] op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x5581
    v_mov_b16_e64 v9.h , v184.l op_sel:[0,1]
    s_set_vgpr_msb 0x8155
    v_pk_fma_f32 v[198:199] , v[48:49] , v[62:63] , v[60:61] op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x5581
    v_mov_b16_e64 v10.h , v68.l op_sel:[0,1]
    s_set_vgpr_msb 0x8155
    v_pk_fma_f32 v[196:197] , v[50:51] , v[62:63] , v[60:61] op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x5581
    v_mov_b16_e64 v11.h , v67.l op_sel:[0,1]
    s_set_vgpr_msb 0x8155
    v_pk_fma_f32 v[194:195] , v[52:53] , v[62:63] , v[60:61] op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_sub_co_i32 s1, s31, s93
    s_set_vgpr_msb 0x5581
    v_mov_b16_e64 v12.h , v66.l op_sel:[0,1]
    s_set_vgpr_msb 0x8155
    v_pk_fma_f32 v[192:193] , v[54:55] , v[62:63] , v[60:61] op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x5581
    v_mov_b16_e64 v13.h , v65.l op_sel:[0,1]
    s_set_vgpr_msb 0x8155
    v_pk_fma_f32 v[190:191] , v[56:57] , v[62:63] , v[60:61] op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x5581
    v_mov_b16_e64 v14.h , v64.l op_sel:[0,1]
    s_set_vgpr_msb 0x8155
    v_pk_fma_f32 v[188:189] , v[58:59] , v[62:63] , v[60:61] op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x5581
    v_mov_b16_e64 v15.h , v61.l op_sel:[0,1]
    s_addk_co_i32 s26, 0x80
    s_add_co_i32 s27, s27, -2
    s_addk_co_i32 s30, 0x200
    s_add_co_i32 s75, s75, s1
    s_add_co_i32 s36, s0, s1
    s_mov_b32 s20, s94
    s_cmp_lt_i32 s94, s100
    s_set_vgpr_msb 0x8100
    s_cbranch_scc1 -3118
    s_branch 1161
    s_and_b32 s1, s8, s1
    s_and_b32 s1, s1, exec_lo
    s_cselect_b32 s1, 1, 0
    s_cmp_lg_u32 s1, 1
    s_cbranch_scc1 10
    s_mov_b32 s2, s89
    s_mov_b32 s93, s95
    s_set_vgpr_msb 64
    v_writelane_b32 v0 , s2, 0
    s_mov_b64 s[90:91], s[40:41]
    s_mov_b64 s[72:73], s[92:93]
    s_sub_co_u32 s1, s89, s83
    s_max_i32 s97, s1, 0
    s_set_vgpr_msb 0x4000
    s_set_vgpr_msb 1
    v_readlane_b32 s1, v0 , 0
    s_cmp_gt_i32 s0, 0
    s_cselect_b32 s48, s48, s1
    s_cmp_gt_i32 s0, 1
    s_cselect_b32 s49, s49, s1
    s_cmp_gt_i32 s0, 2
    s_cselect_b32 s50, s50, s1
    s_cmp_gt_i32 s0, 3
    s_cselect_b32 s51, s51, s1
    s_cmp_gt_i32 s0, 4
    s_cselect_b32 s52, s52, s1
    s_cmp_gt_i32 s0, 5
    s_cselect_b32 s53, s53, s1
    s_cmp_gt_i32 s0, 6
    s_cselect_b32 s54, s54, s1
    s_cmp_gt_i32 s0, 7
    s_cselect_b32 s55, s55, s1
    s_cmp_gt_i32 s0, 8
    s_cselect_b32 s56, s56, s1
    s_cmp_gt_i32 s0, 9
    s_cselect_b32 s57, s57, s1
    s_cmp_gt_i32 s0, 10
    s_cselect_b32 s58, s58, s1
    s_cmp_gt_i32 s0, 11
    s_cselect_b32 s59, s59, s1
    s_cmp_gt_i32 s0, 12
    s_cselect_b32 s60, s60, s1
    s_cmp_gt_i32 s0, 13
    s_cselect_b32 s61, s61, s1
    s_cmp_gt_i32 s0, 14
    s_cselect_b32 s62, s62, s1
    s_cmp_gt_i32 s0, 15
    s_cselect_b32 s63, s63, s1
    s_set_vgpr_msb 0x100
    s_branch -3151
    s_and_b32 s0, s8, s0
    s_mov_b64 s[2:3], s[72:73]
    s_and_b32 s0, s0, exec_lo
    s_cselect_b32 s6, 1, 0
    s_mov_b64 s[0:1], s[90:91]
    s_cmp_lg_u32 s6, 1
    s_cbranch_scc1 20
    s_mov_b32 s3, s89
    s_mov_b32 s93, s95
    s_set_vgpr_msb 64
    v_writelane_b32 v0 , s3, 0
    s_sub_co_u32 s2, s89, s83
    s_and_b32 s0, s41, 0x1ffffff
    s_max_i32 s97, s2, 0
    s_lshr_b32 s6, s97, 16
    s_mov_b32 s82, s74
    s_mov_b32 s72, s92
    s_mov_b32 s90, s40
    s_or_b32 s71, s0, 0x80000000
    s_mov_b64 s[0:1], s[40:41]
    s_mov_b64 s[2:3], s[92:93]
    s_or_b32 s79, s6, 0x2000000
    s_set_vgpr_msb 0x4000
    s_set_vgpr_msb 1
    v_readlane_b32 s6, v0 , 0
    s_cmp_gt_i32 s5, 0
    s_mov_b32 s70, s90
    s_mov_b32 s81, s72
    s_mov_b64 s[90:91], s[0:1]
    s_cselect_b32 s48, s48, s6
    s_cmp_gt_i32 s5, 1
    s_mov_b64 s[72:73], s[2:3]
    s_cselect_b32 s49, s49, s6
    s_cmp_gt_i32 s5, 2
    s_cselect_b32 s50, s50, s6
    s_cmp_gt_i32 s5, 3
    s_cselect_b32 s51, s51, s6
    s_cmp_gt_i32 s5, 4
    s_cselect_b32 s52, s52, s6
    s_cmp_gt_i32 s5, 5
    s_cselect_b32 s53, s53, s6
    s_cmp_gt_i32 s5, 6
    s_cselect_b32 s54, s54, s6
    s_cmp_gt_i32 s5, 7
    s_cselect_b32 s55, s55, s6
    s_cmp_gt_i32 s5, 8
    s_cselect_b32 s56, s56, s6
    s_cmp_gt_i32 s5, 9
    s_cselect_b32 s57, s57, s6
    s_cmp_gt_i32 s5, 10
    s_cselect_b32 s58, s58, s6
    s_cmp_gt_i32 s5, 11
    s_cselect_b32 s59, s59, s6
    s_cmp_gt_i32 s5, 12
    s_cselect_b32 s60, s60, s6
    s_cmp_gt_i32 s5, 13
    s_cselect_b32 s61, s61, s6
    s_cmp_gt_i32 s5, 14
    s_cselect_b32 s62, s62, s6
    s_cmp_gt_i32 s5, 15
    s_cselect_b32 s63, s63, s6
    s_set_vgpr_msb 0x100
    s_branch -1818
    s_add_co_i32 s0, s0, s1
    s_mov_b32 s29, s8
    s_set_vgpr_msb 0x54
    v_add3_u32 v203 , s0, s11, v35
    s_add_co_i32 s1, s0, s9
    s_add_co_i32 s0, s0, s10
    v_add3_u32 v209 , s1, v35 , 0xffffffbf
    v_add3_u32 v210 , s0, v35 , 0xffffffaf
    v_add_nc_u32_e32 v211 , 0xffffffbf, v203
    v_add_nc_u32_e32 v203 , 0xffffffaf, v203
    s_mov_b32 s69, s9
    v_cmp_lt_i32_e32 vcc_lo, -1, v209
    v_cmp_lt_i32_e64 s0, 0, v209
    v_cmp_lt_i32_e64 s15, -1, v211
    v_cmp_lt_i32_e64 s16, 0, v211
    v_cmp_lt_i32_e64 s17, 1, v211
    v_cmp_lt_i32_e64 s18, 2, v211
    v_cndmask_b32_e32 v52 , 0xff800000, v52 , vcc_lo
    v_cmp_lt_i32_e32 vcc_lo, 3, v211
    v_cndmask_b32_e64 v36 , 0xff800000, v36 , s15
    v_cmp_lt_i32_e64 s15, 4, v211
    v_cndmask_b32_e64 v37 , 0xff800000, v37 , s16
    v_cmp_lt_i32_e64 s16, 5, v211
    v_cndmask_b32_e64 v38 , 0xff800000, v38 , s17
    v_cmp_lt_i32_e64 s17, 6, v211
    v_cndmask_b32_e64 v39 , 0xff800000, v39 , s18
    v_cmp_lt_i32_e64 s18, -1, v203
    v_cndmask_b32_e32 v40 , 0xff800000, v40 , vcc_lo
    v_cmp_lt_i32_e32 vcc_lo, 0, v203
    v_cndmask_b32_e64 v41 , 0xff800000, v41 , s15
    v_cmp_lt_i32_e64 s15, 1, v203
    v_cmp_lt_i32_e64 s1, 1, v209
    v_cmp_lt_i32_e64 s2, 2, v209
    v_cmp_lt_i32_e64 s3, 3, v209
    v_cmp_lt_i32_e64 s4, 4, v209
    v_cmp_lt_i32_e64 s5, 5, v209
    v_cmp_lt_i32_e64 s6, 6, v209
    v_cmp_lt_i32_e64 s7, -1, v210
    v_cmp_lt_i32_e64 s8, 0, v210
    v_cmp_lt_i32_e64 s9, 1, v210
    s_mov_b32 s70, s10
    v_cmp_lt_i32_e64 s10, 2, v210
    s_mov_b32 s77, s11
    v_cmp_lt_i32_e64 s11, 3, v210
    v_cmp_lt_i32_e64 s12, 4, v210
    v_cmp_lt_i32_e64 s13, 5, v210
    v_cmp_lt_i32_e64 s14, 6, v210
    v_cndmask_b32_e64 v42 , 0xff800000, v42 , s16
    v_cmp_lt_i32_e64 s16, 2, v203
    v_cndmask_b32_e64 v43 , 0xff800000, v43 , s17
    v_cmp_lt_i32_e64 s17, 3, v203
    v_cndmask_b32_e64 v44 , 0xff800000, v44 , s18
    v_cmp_lt_i32_e64 s18, 4, v203
    v_cndmask_b32_e32 v45 , 0xff800000, v45 , vcc_lo
    v_cmp_lt_i32_e32 vcc_lo, 5, v203
    v_cndmask_b32_e64 v46 , 0xff800000, v46 , s15
    v_cmp_lt_i32_e64 s15, 6, v203
    v_cndmask_b32_e64 v53 , 0xff800000, v53 , s0
    v_cndmask_b32_e64 v54 , 0xff800000, v54 , s1
    v_cndmask_b32_e64 v55 , 0xff800000, v55 , s2
    v_cndmask_b32_e64 v56 , 0xff800000, v56 , s3
    v_cndmask_b32_e64 v57 , 0xff800000, v57 , s4
    v_cndmask_b32_e64 v58 , 0xff800000, v58 , s5
    v_cndmask_b32_e64 v59 , 0xff800000, v59 , s6
    v_cndmask_b32_e64 v60 , 0xff800000, v60 , s7
    v_cndmask_b32_e64 v61 , 0xff800000, v61 , s8
    v_cndmask_b32_e64 v62 , 0xff800000, v62 , s9
    v_cndmask_b32_e64 v63 , 0xff800000, v63 , s10
    v_cndmask_b32_e64 v64 , 0xff800000, v64 , s11
    v_cndmask_b32_e64 v65 , 0xff800000, v65 , s12
    v_cndmask_b32_e64 v66 , 0xff800000, v66 , s13
    v_cndmask_b32_e64 v67 , 0xff800000, v67 , s14
    v_cndmask_b32_e64 v47 , 0xff800000, v47 , s16
    v_cndmask_b32_e64 v48 , 0xff800000, v48 , s17
    v_cndmask_b32_e64 v49 , 0xff800000, v49 , s18
    v_cndmask_b32_e32 v50 , 0xff800000, v50 , vcc_lo
    v_cndmask_b32_e64 v51 , 0xff800000, v51 , s15
    s_mov_b32 s8, s29
    s_mov_b32 s9, s69
    s_mov_b32 s10, s70
    s_mov_b32 s11, s77
    s_set_vgpr_msb 0x5400
    s_branch -2679
    s_wait_alu depctr_vm_vsrc(6)
    v_dual_sub_f32 v226, v252, v235 :: v_dual_mov_b32 v234, v235
    v_exp_f32_e32 v226, v226
    v_nop
    s_set_vgpr_msb 0x41
    v_mul_f32_e32 v34 , v34 , v226
    s_set_vgpr_msb 0x4100
    v_pk_mul_f32 v[96:97], v[226:227], v[96:97] op_sel_hi:[0,1]
    v_pk_mul_f32 v[94:95], v[226:227], v[94:95] op_sel_hi:[0,1]
    v_pk_mul_f32 v[92:93], v[226:227], v[92:93] op_sel_hi:[0,1]
    v_pk_mul_f32 v[88:89], v[226:227], v[88:89] op_sel_hi:[0,1]
    v_pk_mul_f32 v[86:87], v[226:227], v[86:87] op_sel_hi:[0,1]
    v_pk_mul_f32 v[84:85], v[226:227], v[84:85] op_sel_hi:[0,1]
    v_pk_mul_f32 v[80:81], v[226:227], v[80:81] op_sel_hi:[0,1]
    v_pk_mul_f32 v[78:79], v[226:227], v[78:79] op_sel_hi:[0,1]
    v_pk_mul_f32 v[76:77], v[226:227], v[76:77] op_sel_hi:[0,1]
    v_pk_mul_f32 v[72:73], v[226:227], v[72:73] op_sel_hi:[0,1]
    v_pk_mul_f32 v[70:71], v[226:227], v[70:71] op_sel_hi:[0,1]
    v_pk_mul_f32 v[68:69], v[226:227], v[68:69] op_sel_hi:[0,1]
    v_pk_mul_f32 v[32:33], v[226:227], v[32:33] op_sel_hi:[0,1]
    v_pk_mul_f32 v[30:31], v[226:227], v[30:31] op_sel_hi:[0,1]
    v_pk_mul_f32 v[28:29], v[226:227], v[28:29] op_sel_hi:[0,1]
    v_pk_mul_f32 v[24:25], v[226:227], v[24:25] op_sel_hi:[0,1]
    v_pk_mul_f32 v[22:23], v[226:227], v[22:23] op_sel_hi:[0,1]
    v_pk_mul_f32 v[20:21], v[226:227], v[20:21] op_sel_hi:[0,1]
    v_pk_mul_f32 v[16:17], v[226:227], v[16:17] op_sel_hi:[0,1]
    v_pk_mul_f32 v[14:15], v[226:227], v[14:15] op_sel_hi:[0,1]
    v_pk_mul_f32 v[12:13], v[226:227], v[12:13] op_sel_hi:[0,1]
    v_pk_mul_f32 v[8:9], v[226:227], v[8:9] op_sel_hi:[0,1]
    v_pk_mul_f32 v[6:7], v[226:227], v[6:7] op_sel_hi:[0,1]
    v_pk_mul_f32 v[4:5], v[226:227], v[4:5] op_sel_hi:[0,1]
    v_pk_mul_f32 v[64:65], v[226:227], v[64:65] op_sel_hi:[0,1]
    v_pk_mul_f32 v[62:63], v[226:227], v[62:63] op_sel_hi:[0,1]
    v_pk_mul_f32 v[60:61], v[226:227], v[60:61] op_sel_hi:[0,1]
    v_pk_mul_f32 v[56:57], v[226:227], v[56:57] op_sel_hi:[0,1]
    v_pk_mul_f32 v[54:55], v[226:227], v[54:55] op_sel_hi:[0,1]
    v_pk_mul_f32 v[52:53], v[226:227], v[52:53] op_sel_hi:[0,1]
    v_pk_mul_f32 v[48:49], v[226:227], v[48:49] op_sel_hi:[0,1]
    v_pk_mul_f32 v[46:47], v[226:227], v[46:47] op_sel_hi:[0,1]
    v_pk_mul_f32 v[44:45], v[226:227], v[44:45] op_sel_hi:[0,1]
    v_pk_mul_f32 v[40:41], v[226:227], v[40:41] op_sel_hi:[0,1]
    v_pk_mul_f32 v[38:39], v[226:227], v[38:39] op_sel_hi:[0,1]
    v_pk_mul_f32 v[36:37], v[226:227], v[36:37] op_sel_hi:[0,1]
    v_pk_mul_f32 v[128:129], v[226:227], v[128:129] op_sel_hi:[0,1]
    v_pk_mul_f32 v[126:127], v[226:227], v[126:127] op_sel_hi:[0,1]
    v_pk_mul_f32 v[124:125], v[226:227], v[124:125] op_sel_hi:[0,1]
    v_pk_mul_f32 v[120:121], v[226:227], v[120:121] op_sel_hi:[0,1]
    v_pk_mul_f32 v[118:119], v[226:227], v[118:119] op_sel_hi:[0,1]
    v_pk_mul_f32 v[116:117], v[226:227], v[116:117] op_sel_hi:[0,1]
    v_pk_mul_f32 v[112:113], v[226:227], v[112:113] op_sel_hi:[0,1]
    v_pk_mul_f32 v[110:111], v[226:227], v[110:111] op_sel_hi:[0,1]
    v_pk_mul_f32 v[108:109], v[226:227], v[108:109] op_sel_hi:[0,1]
    v_pk_mul_f32 v[104:105], v[226:227], v[104:105] op_sel_hi:[0,1]
    v_pk_mul_f32 v[102:103], v[226:227], v[102:103] op_sel_hi:[0,1]
    v_pk_mul_f32 v[100:101], v[226:227], v[100:101] op_sel_hi:[0,1]
    v_pk_mul_f32 v[160:161], v[226:227], v[160:161] op_sel_hi:[0,1]
    v_pk_mul_f32 v[158:159], v[226:227], v[158:159] op_sel_hi:[0,1]
    v_pk_mul_f32 v[156:157], v[226:227], v[156:157] op_sel_hi:[0,1]
    v_pk_mul_f32 v[152:153], v[226:227], v[152:153] op_sel_hi:[0,1]
    v_pk_mul_f32 v[150:151], v[226:227], v[150:151] op_sel_hi:[0,1]
    v_pk_mul_f32 v[148:149], v[226:227], v[148:149] op_sel_hi:[0,1]
    v_pk_mul_f32 v[144:145], v[226:227], v[144:145] op_sel_hi:[0,1]
    v_pk_mul_f32 v[142:143], v[226:227], v[142:143] op_sel_hi:[0,1]
    v_pk_mul_f32 v[140:141], v[226:227], v[140:141] op_sel_hi:[0,1]
    v_pk_mul_f32 v[136:137], v[226:227], v[136:137] op_sel_hi:[0,1]
    v_pk_mul_f32 v[134:135], v[226:227], v[134:135] op_sel_hi:[0,1]
    v_pk_mul_f32 v[132:133], v[226:227], v[132:133] op_sel_hi:[0,1]
    v_pk_mul_f32 v[224:225], v[226:227], v[224:225] op_sel_hi:[0,1]
    v_pk_mul_f32 v[222:223], v[226:227], v[222:223] op_sel_hi:[0,1]
    v_pk_mul_f32 v[220:221], v[226:227], v[220:221] op_sel_hi:[0,1]
    v_pk_mul_f32 v[216:217], v[226:227], v[216:217] op_sel_hi:[0,1]
    v_pk_mul_f32 v[214:215], v[226:227], v[214:215] op_sel_hi:[0,1]
    v_pk_mul_f32 v[212:213], v[226:227], v[212:213] op_sel_hi:[0,1]
    v_pk_mul_f32 v[208:209], v[226:227], v[208:209] op_sel_hi:[0,1]
    v_pk_mul_f32 v[206:207], v[226:227], v[206:207] op_sel_hi:[0,1]
    v_pk_mul_f32 v[204:205], v[226:227], v[204:205] op_sel_hi:[0,1]
    v_pk_mul_f32 v[200:201], v[226:227], v[200:201] op_sel_hi:[0,1]
    v_pk_mul_f32 v[198:199], v[226:227], v[198:199] op_sel_hi:[0,1]
    v_pk_mul_f32 v[196:197], v[226:227], v[196:197] op_sel_hi:[0,1]
    s_set_vgpr_msb 0x44
    v_pk_mul_f32 v[32:33] , v[226:227], v[32:33] op_sel_hi:[0,1]
    v_pk_mul_f32 v[30:31] , v[226:227], v[30:31] op_sel_hi:[0,1]
    v_pk_mul_f32 v[28:29] , v[226:227], v[28:29] op_sel_hi:[0,1]
    v_pk_mul_f32 v[24:25] , v[226:227], v[24:25] op_sel_hi:[0,1]
    v_pk_mul_f32 v[22:23] , v[226:227], v[22:23] op_sel_hi:[0,1]
    v_pk_mul_f32 v[20:21] , v[226:227], v[20:21] op_sel_hi:[0,1]
    v_pk_mul_f32 v[16:17] , v[226:227], v[16:17] op_sel_hi:[0,1]
    v_pk_mul_f32 v[14:15] , v[226:227], v[14:15] op_sel_hi:[0,1]
    v_pk_mul_f32 v[12:13] , v[226:227], v[12:13] op_sel_hi:[0,1]
    v_pk_mul_f32 v[8:9] , v[226:227], v[8:9] op_sel_hi:[0,1]
    v_pk_mul_f32 v[6:7] , v[226:227], v[6:7] op_sel_hi:[0,1]
    v_pk_mul_f32 v[4:5] , v[226:227], v[4:5] op_sel_hi:[0,1]
    s_set_vgpr_msb 0x4400
    v_pk_mul_f32 v[192:193], v[226:227], v[192:193] op_sel_hi:[0,1]
    v_pk_mul_f32 v[190:191], v[226:227], v[190:191] op_sel_hi:[0,1]
    v_pk_mul_f32 v[188:189], v[226:227], v[188:189] op_sel_hi:[0,1]
    v_pk_mul_f32 v[184:185], v[226:227], v[184:185] op_sel_hi:[0,1]
    v_pk_mul_f32 v[182:183], v[226:227], v[182:183] op_sel_hi:[0,1]
    v_pk_mul_f32 v[180:181], v[226:227], v[180:181] op_sel_hi:[0,1]
    v_pk_mul_f32 v[176:177], v[226:227], v[176:177] op_sel_hi:[0,1]
    v_pk_mul_f32 v[174:175], v[226:227], v[174:175] op_sel_hi:[0,1]
    v_pk_mul_f32 v[172:173], v[226:227], v[172:173] op_sel_hi:[0,1]
    v_pk_mul_f32 v[168:169], v[226:227], v[168:169] op_sel_hi:[0,1]
    v_pk_mul_f32 v[166:167], v[226:227], v[166:167] op_sel_hi:[0,1]
    v_pk_mul_f32 v[164:165], v[226:227], v[164:165] op_sel_hi:[0,1]
    v_pk_mul_f32 v[90:91], v[226:227], v[90:91] op_sel_hi:[0,1]
    v_pk_mul_f32 v[82:83], v[226:227], v[82:83] op_sel_hi:[0,1]
    v_pk_mul_f32 v[74:75], v[226:227], v[74:75] op_sel_hi:[0,1]
    v_pk_mul_f32 v[66:67], v[226:227], v[66:67] op_sel_hi:[0,1]
    v_pk_mul_f32 v[26:27], v[226:227], v[26:27] op_sel_hi:[0,1]
    v_pk_mul_f32 v[18:19], v[226:227], v[18:19] op_sel_hi:[0,1]
    v_pk_mul_f32 v[10:11], v[226:227], v[10:11] op_sel_hi:[0,1]
    v_pk_mul_f32 v[2:3], v[226:227], v[2:3] op_sel_hi:[0,1]
    v_pk_mul_f32 v[58:59], v[226:227], v[58:59] op_sel_hi:[0,1]
    v_pk_mul_f32 v[50:51], v[226:227], v[50:51] op_sel_hi:[0,1]
    v_pk_mul_f32 v[42:43], v[226:227], v[42:43] op_sel_hi:[0,1]
    v_pk_mul_f32 v[34:35], v[226:227], v[34:35] op_sel_hi:[0,1]
    v_pk_mul_f32 v[122:123], v[226:227], v[122:123] op_sel_hi:[0,1]
    v_pk_mul_f32 v[114:115], v[226:227], v[114:115] op_sel_hi:[0,1]
    v_pk_mul_f32 v[106:107], v[226:227], v[106:107] op_sel_hi:[0,1]
    v_pk_mul_f32 v[98:99], v[226:227], v[98:99] op_sel_hi:[0,1]
    v_pk_mul_f32 v[154:155], v[226:227], v[154:155] op_sel_hi:[0,1]
    v_pk_mul_f32 v[146:147], v[226:227], v[146:147] op_sel_hi:[0,1]
    v_pk_mul_f32 v[138:139], v[226:227], v[138:139] op_sel_hi:[0,1]
    v_pk_mul_f32 v[130:131], v[226:227], v[130:131] op_sel_hi:[0,1]
    v_pk_mul_f32 v[218:219], v[226:227], v[218:219] op_sel_hi:[0,1]
    v_pk_mul_f32 v[210:211], v[226:227], v[210:211] op_sel_hi:[0,1]
    v_pk_mul_f32 v[202:203], v[226:227], v[202:203] op_sel_hi:[0,1]
    v_pk_mul_f32 v[194:195], v[226:227], v[194:195] op_sel_hi:[0,1]
    s_set_vgpr_msb 0x44
    v_pk_mul_f32 v[26:27] , v[226:227], v[26:27] op_sel_hi:[0,1]
    v_pk_mul_f32 v[18:19] , v[226:227], v[18:19] op_sel_hi:[0,1]
    v_pk_mul_f32 v[10:11] , v[226:227], v[10:11] op_sel_hi:[0,1]
    v_pk_mul_f32 v[2:3] , v[226:227], v[2:3] op_sel_hi:[0,1]
    s_set_vgpr_msb 0x4400
    v_pk_mul_f32 v[186:187], v[226:227], v[186:187] op_sel_hi:[0,1]
    v_pk_mul_f32 v[178:179], v[226:227], v[178:179] op_sel_hi:[0,1]
    v_pk_mul_f32 v[170:171], v[226:227], v[170:171] op_sel_hi:[0,1]
    v_pk_mul_f32 v[162:163], v[226:227], v[162:163] op_sel_hi:[0,1]
    s_branch -2284
    s_add_co_i32 s0, s0, s1
    s_mov_b32 s69, s8
    s_set_vgpr_msb 0x54
    v_add3_u32 v203 , s0, s11, v35
    s_add_co_i32 s1, s0, s9
    s_add_co_i32 s0, s0, s10
    v_add3_u32 v209 , s1, v35 , 0xffffff7f
    v_add3_u32 v210 , s0, v35 , 0xffffff6f
    v_add_nc_u32_e32 v211 , 0xffffff7f, v203
    v_add_nc_u32_e32 v203 , 0xffffff6f, v203
    s_mov_b32 s70, s9
    v_cmp_lt_i32_e32 vcc_lo, -1, v209
    v_cmp_lt_i32_e64 s0, 0, v209
    v_cmp_lt_i32_e64 s15, -1, v211
    v_cmp_lt_i32_e64 s16, 0, v211
    v_cmp_lt_i32_e64 s17, 1, v211
    v_cmp_lt_i32_e64 s18, 2, v211
    v_cmp_lt_i32_e64 s19, 3, v211
    v_cmp_lt_i32_e64 s20, 4, v211
    v_cmp_lt_i32_e64 s1, 1, v209
    v_cmp_lt_i32_e64 s2, 2, v209
    v_cmp_lt_i32_e64 s3, 3, v209
    v_cmp_lt_i32_e64 s4, 4, v209
    v_cmp_lt_i32_e64 s5, 5, v209
    v_cmp_lt_i32_e64 s6, 6, v209
    v_cmp_lt_i32_e64 s7, -1, v210
    v_cmp_lt_i32_e64 s8, 0, v210
    v_cmp_lt_i32_e64 s9, 1, v210
    s_mov_b32 s71, s10
    v_cmp_lt_i32_e64 s10, 2, v210
    s_mov_b32 s77, s11
    v_cmp_lt_i32_e64 s11, 3, v210
    v_cmp_lt_i32_e64 s12, 4, v210
    v_cmp_lt_i32_e64 s13, 5, v210
    v_cmp_lt_i32_e64 s14, 6, v210
    v_cmp_lt_i32_e64 s21, 5, v211
    v_cmp_lt_i32_e64 s22, 6, v211
    v_cmp_lt_i32_e64 s23, -1, v203
    v_cmp_lt_i32_e64 s24, 0, v203
    s_set_vgpr_msb 0x5400
    v_cndmask_b32_e64 v226, 0xff800000, v226, s15
    s_set_vgpr_msb 4
    v_cmp_lt_i32_e64 s15, 1, v203
    s_set_vgpr_msb 0x400
    v_cndmask_b32_e64 v227, 0xff800000, v227, s16
    s_set_vgpr_msb 4
    v_cmp_lt_i32_e64 s16, 2, v203
    s_set_vgpr_msb 0x400
    v_cndmask_b32_e64 v228, 0xff800000, v228, s17
    s_set_vgpr_msb 4
    v_cmp_lt_i32_e64 s17, 3, v203
    s_set_vgpr_msb 0x400
    v_cndmask_b32_e64 v229, 0xff800000, v229, s18
    s_set_vgpr_msb 4
    v_cmp_lt_i32_e64 s18, 4, v203
    s_set_vgpr_msb 0x400
    v_cndmask_b32_e64 v230, 0xff800000, v230, s19
    s_set_vgpr_msb 4
    v_cmp_lt_i32_e64 s19, 5, v203
    s_set_vgpr_msb 0x400
    v_cndmask_b32_e64 v231, 0xff800000, v231, s20
    s_set_vgpr_msb 0x44
    v_cmp_lt_i32_e64 s20, 6, v203
    v_cndmask_b32_e32 v44 , 0xff800000, v44 , vcc_lo
    v_cndmask_b32_e64 v45 , 0xff800000, v45 , s0
    v_cndmask_b32_e64 v46 , 0xff800000, v46 , s1
    v_cndmask_b32_e64 v47 , 0xff800000, v47 , s2
    v_cndmask_b32_e64 v48 , 0xff800000, v48 , s3
    v_cndmask_b32_e64 v49 , 0xff800000, v49 , s4
    v_cndmask_b32_e64 v50 , 0xff800000, v50 , s5
    v_cndmask_b32_e64 v51 , 0xff800000, v51 , s6
    v_cndmask_b32_e64 v52 , 0xff800000, v52 , s7
    v_cndmask_b32_e64 v53 , 0xff800000, v53 , s8
    v_cndmask_b32_e64 v54 , 0xff800000, v54 , s9
    v_cndmask_b32_e64 v55 , 0xff800000, v55 , s10
    v_cndmask_b32_e64 v56 , 0xff800000, v56 , s11
    v_cndmask_b32_e64 v57 , 0xff800000, v57 , s12
    v_cndmask_b32_e64 v58 , 0xff800000, v58 , s13
    v_cndmask_b32_e64 v59 , 0xff800000, v59 , s14
    s_set_vgpr_msb 0x4400
    v_cndmask_b32_e64 v232, 0xff800000, v232, s21
    v_cndmask_b32_e64 v233, 0xff800000, v233, s22
    s_set_vgpr_msb 0x44
    v_cndmask_b32_e64 v36 , 0xff800000, v36 , s23
    v_cndmask_b32_e64 v37 , 0xff800000, v37 , s24
    v_cndmask_b32_e64 v38 , 0xff800000, v38 , s15
    v_cndmask_b32_e64 v39 , 0xff800000, v39 , s16
    v_cndmask_b32_e64 v40 , 0xff800000, v40 , s17
    v_cndmask_b32_e64 v41 , 0xff800000, v41 , s18
    v_cndmask_b32_e64 v42 , 0xff800000, v42 , s19
    v_cndmask_b32_e64 v43 , 0xff800000, v43 , s20
    s_mov_b32 s8, s69
    s_mov_b32 s9, s70
    s_mov_b32 s10, s71
    s_mov_b32 s11, s77
    s_set_vgpr_msb 0x4400
    s_branch -1624
    s_wait_alu depctr_vm_vsrc(0)
    s_set_vgpr_msb 4
    v_sub_f32_e32 v235, v234, v184
    s_set_vgpr_msb 0x401
    v_mov_b32_e32 v252, v184
    s_set_vgpr_msb 0x100
    v_exp_f32_e32 v254, v235
    v_nop
    s_set_vgpr_msb 0x41
    v_mul_f32_e32 v34 , v34 , v254
    s_set_vgpr_msb 0x4100
    v_pk_mul_f32 v[96:97], v[254:255], v[96:97] op_sel_hi:[0,1]
    v_pk_mul_f32 v[94:95], v[254:255], v[94:95] op_sel_hi:[0,1]
    v_pk_mul_f32 v[92:93], v[254:255], v[92:93] op_sel_hi:[0,1]
    v_pk_mul_f32 v[88:89], v[254:255], v[88:89] op_sel_hi:[0,1]
    v_pk_mul_f32 v[86:87], v[254:255], v[86:87] op_sel_hi:[0,1]
    v_pk_mul_f32 v[84:85], v[254:255], v[84:85] op_sel_hi:[0,1]
    v_pk_mul_f32 v[80:81], v[254:255], v[80:81] op_sel_hi:[0,1]
    v_pk_mul_f32 v[78:79], v[254:255], v[78:79] op_sel_hi:[0,1]
    v_pk_mul_f32 v[76:77], v[254:255], v[76:77] op_sel_hi:[0,1]
    v_pk_mul_f32 v[72:73], v[254:255], v[72:73] op_sel_hi:[0,1]
    v_pk_mul_f32 v[70:71], v[254:255], v[70:71] op_sel_hi:[0,1]
    v_pk_mul_f32 v[68:69], v[254:255], v[68:69] op_sel_hi:[0,1]
    v_pk_mul_f32 v[90:91], v[254:255], v[90:91] op_sel_hi:[0,1]
    v_pk_mul_f32 v[82:83], v[254:255], v[82:83] op_sel_hi:[0,1]
    v_pk_mul_f32 v[74:75], v[254:255], v[74:75] op_sel_hi:[0,1]
    v_pk_mul_f32 v[66:67], v[254:255], v[66:67] op_sel_hi:[0,1]
    v_pk_mul_f32 v[32:33], v[254:255], v[32:33] op_sel_hi:[0,1]
    v_pk_mul_f32 v[30:31], v[254:255], v[30:31] op_sel_hi:[0,1]
    v_pk_mul_f32 v[28:29], v[254:255], v[28:29] op_sel_hi:[0,1]
    v_pk_mul_f32 v[24:25], v[254:255], v[24:25] op_sel_hi:[0,1]
    v_pk_mul_f32 v[22:23], v[254:255], v[22:23] op_sel_hi:[0,1]
    v_pk_mul_f32 v[20:21], v[254:255], v[20:21] op_sel_hi:[0,1]
    v_pk_mul_f32 v[16:17], v[254:255], v[16:17] op_sel_hi:[0,1]
    v_pk_mul_f32 v[14:15], v[254:255], v[14:15] op_sel_hi:[0,1]
    v_pk_mul_f32 v[12:13], v[254:255], v[12:13] op_sel_hi:[0,1]
    v_pk_mul_f32 v[8:9], v[254:255], v[8:9] op_sel_hi:[0,1]
    v_pk_mul_f32 v[6:7], v[254:255], v[6:7] op_sel_hi:[0,1]
    v_pk_mul_f32 v[4:5], v[254:255], v[4:5] op_sel_hi:[0,1]
    v_pk_mul_f32 v[26:27], v[254:255], v[26:27] op_sel_hi:[0,1]
    v_pk_mul_f32 v[18:19], v[254:255], v[18:19] op_sel_hi:[0,1]
    v_pk_mul_f32 v[10:11], v[254:255], v[10:11] op_sel_hi:[0,1]
    v_pk_mul_f32 v[2:3], v[254:255], v[2:3] op_sel_hi:[0,1]
    v_pk_mul_f32 v[64:65], v[254:255], v[64:65] op_sel_hi:[0,1]
    v_pk_mul_f32 v[62:63], v[254:255], v[62:63] op_sel_hi:[0,1]
    v_pk_mul_f32 v[60:61], v[254:255], v[60:61] op_sel_hi:[0,1]
    v_pk_mul_f32 v[56:57], v[254:255], v[56:57] op_sel_hi:[0,1]
    v_pk_mul_f32 v[54:55], v[254:255], v[54:55] op_sel_hi:[0,1]
    v_pk_mul_f32 v[52:53], v[254:255], v[52:53] op_sel_hi:[0,1]
    v_pk_mul_f32 v[48:49], v[254:255], v[48:49] op_sel_hi:[0,1]
    v_pk_mul_f32 v[46:47], v[254:255], v[46:47] op_sel_hi:[0,1]
    v_pk_mul_f32 v[44:45], v[254:255], v[44:45] op_sel_hi:[0,1]
    v_pk_mul_f32 v[40:41], v[254:255], v[40:41] op_sel_hi:[0,1]
    v_pk_mul_f32 v[38:39], v[254:255], v[38:39] op_sel_hi:[0,1]
    v_pk_mul_f32 v[36:37], v[254:255], v[36:37] op_sel_hi:[0,1]
    v_pk_mul_f32 v[58:59], v[254:255], v[58:59] op_sel_hi:[0,1]
    v_pk_mul_f32 v[50:51], v[254:255], v[50:51] op_sel_hi:[0,1]
    v_pk_mul_f32 v[42:43], v[254:255], v[42:43] op_sel_hi:[0,1]
    v_pk_mul_f32 v[34:35], v[254:255], v[34:35] op_sel_hi:[0,1]
    v_pk_mul_f32 v[128:129], v[254:255], v[128:129] op_sel_hi:[0,1]
    v_pk_mul_f32 v[126:127], v[254:255], v[126:127] op_sel_hi:[0,1]
    v_pk_mul_f32 v[124:125], v[254:255], v[124:125] op_sel_hi:[0,1]
    v_pk_mul_f32 v[120:121], v[254:255], v[120:121] op_sel_hi:[0,1]
    v_pk_mul_f32 v[118:119], v[254:255], v[118:119] op_sel_hi:[0,1]
    v_pk_mul_f32 v[116:117], v[254:255], v[116:117] op_sel_hi:[0,1]
    v_pk_mul_f32 v[112:113], v[254:255], v[112:113] op_sel_hi:[0,1]
    v_pk_mul_f32 v[110:111], v[254:255], v[110:111] op_sel_hi:[0,1]
    v_pk_mul_f32 v[108:109], v[254:255], v[108:109] op_sel_hi:[0,1]
    v_pk_mul_f32 v[104:105], v[254:255], v[104:105] op_sel_hi:[0,1]
    v_pk_mul_f32 v[102:103], v[254:255], v[102:103] op_sel_hi:[0,1]
    v_pk_mul_f32 v[100:101], v[254:255], v[100:101] op_sel_hi:[0,1]
    v_pk_mul_f32 v[122:123], v[254:255], v[122:123] op_sel_hi:[0,1]
    v_pk_mul_f32 v[114:115], v[254:255], v[114:115] op_sel_hi:[0,1]
    v_pk_mul_f32 v[106:107], v[254:255], v[106:107] op_sel_hi:[0,1]
    v_pk_mul_f32 v[98:99], v[254:255], v[98:99] op_sel_hi:[0,1]
    v_pk_mul_f32 v[160:161], v[254:255], v[160:161] op_sel_hi:[0,1]
    v_pk_mul_f32 v[158:159], v[254:255], v[158:159] op_sel_hi:[0,1]
    v_pk_mul_f32 v[156:157], v[254:255], v[156:157] op_sel_hi:[0,1]
    v_pk_mul_f32 v[152:153], v[254:255], v[152:153] op_sel_hi:[0,1]
    v_pk_mul_f32 v[150:151], v[254:255], v[150:151] op_sel_hi:[0,1]
    v_pk_mul_f32 v[148:149], v[254:255], v[148:149] op_sel_hi:[0,1]
    v_pk_mul_f32 v[144:145], v[254:255], v[144:145] op_sel_hi:[0,1]
    v_pk_mul_f32 v[142:143], v[254:255], v[142:143] op_sel_hi:[0,1]
    v_pk_mul_f32 v[140:141], v[254:255], v[140:141] op_sel_hi:[0,1]
    v_pk_mul_f32 v[136:137], v[254:255], v[136:137] op_sel_hi:[0,1]
    v_pk_mul_f32 v[134:135], v[254:255], v[134:135] op_sel_hi:[0,1]
    v_pk_mul_f32 v[132:133], v[254:255], v[132:133] op_sel_hi:[0,1]
    v_pk_mul_f32 v[154:155], v[254:255], v[154:155] op_sel_hi:[0,1]
    v_pk_mul_f32 v[146:147], v[254:255], v[146:147] op_sel_hi:[0,1]
    v_pk_mul_f32 v[138:139], v[254:255], v[138:139] op_sel_hi:[0,1]
    v_pk_mul_f32 v[130:131], v[254:255], v[130:131] op_sel_hi:[0,1]
    v_pk_mul_f32 v[224:225], v[254:255], v[224:225] op_sel_hi:[0,1]
    v_pk_mul_f32 v[222:223], v[254:255], v[222:223] op_sel_hi:[0,1]
    v_pk_mul_f32 v[220:221], v[254:255], v[220:221] op_sel_hi:[0,1]
    v_pk_mul_f32 v[216:217], v[254:255], v[216:217] op_sel_hi:[0,1]
    v_pk_mul_f32 v[214:215], v[254:255], v[214:215] op_sel_hi:[0,1]
    v_pk_mul_f32 v[212:213], v[254:255], v[212:213] op_sel_hi:[0,1]
    v_pk_mul_f32 v[208:209], v[254:255], v[208:209] op_sel_hi:[0,1]
    v_pk_mul_f32 v[206:207], v[254:255], v[206:207] op_sel_hi:[0,1]
    v_pk_mul_f32 v[204:205], v[254:255], v[204:205] op_sel_hi:[0,1]
    v_pk_mul_f32 v[200:201], v[254:255], v[200:201] op_sel_hi:[0,1]
    v_pk_mul_f32 v[198:199], v[254:255], v[198:199] op_sel_hi:[0,1]
    v_pk_mul_f32 v[196:197], v[254:255], v[196:197] op_sel_hi:[0,1]
    v_pk_mul_f32 v[218:219], v[254:255], v[218:219] op_sel_hi:[0,1]
    v_pk_mul_f32 v[210:211], v[254:255], v[210:211] op_sel_hi:[0,1]
    v_pk_mul_f32 v[202:203], v[254:255], v[202:203] op_sel_hi:[0,1]
    v_pk_mul_f32 v[194:195], v[254:255], v[194:195] op_sel_hi:[0,1]
    s_set_vgpr_msb 0x44
    v_pk_mul_f32 v[32:33] , v[254:255], v[32:33] op_sel_hi:[0,1]
    v_pk_mul_f32 v[30:31] , v[254:255], v[30:31] op_sel_hi:[0,1]
    v_pk_mul_f32 v[28:29] , v[254:255], v[28:29] op_sel_hi:[0,1]
    v_pk_mul_f32 v[24:25] , v[254:255], v[24:25] op_sel_hi:[0,1]
    v_pk_mul_f32 v[22:23] , v[254:255], v[22:23] op_sel_hi:[0,1]
    v_pk_mul_f32 v[20:21] , v[254:255], v[20:21] op_sel_hi:[0,1]
    v_pk_mul_f32 v[16:17] , v[254:255], v[16:17] op_sel_hi:[0,1]
    v_pk_mul_f32 v[14:15] , v[254:255], v[14:15] op_sel_hi:[0,1]
    v_pk_mul_f32 v[12:13] , v[254:255], v[12:13] op_sel_hi:[0,1]
    v_pk_mul_f32 v[8:9] , v[254:255], v[8:9] op_sel_hi:[0,1]
    v_pk_mul_f32 v[6:7] , v[254:255], v[6:7] op_sel_hi:[0,1]
    v_pk_mul_f32 v[4:5] , v[254:255], v[4:5] op_sel_hi:[0,1]
    v_pk_mul_f32 v[26:27] , v[254:255], v[26:27] op_sel_hi:[0,1]
    v_pk_mul_f32 v[18:19] , v[254:255], v[18:19] op_sel_hi:[0,1]
    v_pk_mul_f32 v[10:11] , v[254:255], v[10:11] op_sel_hi:[0,1]
    v_pk_mul_f32 v[2:3] , v[254:255], v[2:3] op_sel_hi:[0,1]
    s_set_vgpr_msb 0x4400
    v_pk_mul_f32 v[192:193], v[254:255], v[192:193] op_sel_hi:[0,1]
    v_pk_mul_f32 v[190:191], v[254:255], v[190:191] op_sel_hi:[0,1]
    v_pk_mul_f32 v[188:189], v[254:255], v[188:189] op_sel_hi:[0,1]
    v_pk_mul_f32 v[184:185], v[254:255], v[184:185] op_sel_hi:[0,1]
    v_pk_mul_f32 v[182:183], v[254:255], v[182:183] op_sel_hi:[0,1]
    v_pk_mul_f32 v[180:181], v[254:255], v[180:181] op_sel_hi:[0,1]
    v_pk_mul_f32 v[176:177], v[254:255], v[176:177] op_sel_hi:[0,1]
    v_pk_mul_f32 v[174:175], v[254:255], v[174:175] op_sel_hi:[0,1]
    v_pk_mul_f32 v[172:173], v[254:255], v[172:173] op_sel_hi:[0,1]
    v_pk_mul_f32 v[168:169], v[254:255], v[168:169] op_sel_hi:[0,1]
    v_pk_mul_f32 v[166:167], v[254:255], v[166:167] op_sel_hi:[0,1]
    v_pk_mul_f32 v[164:165], v[254:255], v[164:165] op_sel_hi:[0,1]
    v_pk_mul_f32 v[186:187], v[254:255], v[186:187] op_sel_hi:[0,1]
    v_pk_mul_f32 v[178:179], v[254:255], v[178:179] op_sel_hi:[0,1]
    v_pk_mul_f32 v[170:171], v[254:255], v[170:171] op_sel_hi:[0,1]
    v_pk_mul_f32 v[162:163], v[254:255], v[162:163] op_sel_hi:[0,1]
    s_branch -1238
    s_set_vgpr_msb 64
    v_mov_b64_e32 v[32:33] , v[192:193]
    v_mov_b64_e32 v[30:31] , v[190:191]
    v_mov_b64_e32 v[28:29] , v[188:189]
    v_mov_b64_e32 v[26:27] , v[186:187]
    v_mov_b64_e32 v[24:25] , v[184:185]
    v_mov_b64_e32 v[22:23] , v[182:183]
    v_mov_b64_e32 v[20:21] , v[180:181]
    v_mov_b64_e32 v[18:19] , v[178:179]
    v_mov_b64_e32 v[16:17] , v[176:177]
    v_mov_b64_e32 v[14:15] , v[174:175]
    v_mov_b64_e32 v[12:13] , v[172:173]
    v_mov_b64_e32 v[10:11] , v[170:171]
    v_mov_b64_e32 v[8:9] , v[168:169]
    v_mov_b64_e32 v[6:7] , v[166:167]
    v_mov_b64_e32 v[4:5] , v[164:165]
    v_mov_b64_e32 v[2:3] , v[162:163]
    s_set_vgpr_msb 0x4000
    v_mov_b64_e32 v[224:225], v[192:193]
    v_mov_b64_e32 v[222:223], v[190:191]
    v_mov_b64_e32 v[220:221], v[188:189]
    v_mov_b64_e32 v[218:219], v[186:187]
    v_mov_b64_e32 v[216:217], v[184:185]
    v_mov_b64_e32 v[214:215], v[182:183]
    v_mov_b64_e32 v[212:213], v[180:181]
    v_mov_b64_e32 v[210:211], v[178:179]
    v_mov_b64_e32 v[208:209], v[176:177]
    v_mov_b64_e32 v[206:207], v[174:175]
    v_mov_b64_e32 v[204:205], v[172:173]
    v_mov_b64_e32 v[202:203], v[170:171]
    v_mov_b64_e32 v[200:201], v[168:169]
    v_mov_b64_e32 v[198:199], v[166:167]
    v_mov_b64_e32 v[196:197], v[164:165]
    v_mov_b64_e32 v[194:195], v[162:163]
    v_mov_b64_e32 v[130:131], v[162:163]
    v_mov_b64_e32 v[132:133], v[164:165]
    v_mov_b64_e32 v[134:135], v[166:167]
    v_mov_b64_e32 v[136:137], v[168:169]
    v_mov_b64_e32 v[138:139], v[170:171]
    v_mov_b64_e32 v[140:141], v[172:173]
    v_mov_b64_e32 v[142:143], v[174:175]
    v_mov_b64_e32 v[144:145], v[176:177]
    v_mov_b64_e32 v[146:147], v[178:179]
    v_mov_b64_e32 v[148:149], v[180:181]
    v_mov_b64_e32 v[150:151], v[182:183]
    v_mov_b64_e32 v[152:153], v[184:185]
    v_mov_b64_e32 v[154:155], v[186:187]
    v_mov_b64_e32 v[156:157], v[188:189]
    v_mov_b64_e32 v[158:159], v[190:191]
    v_mov_b64_e32 v[160:161], v[192:193]
    v_mov_b64_e32 v[98:99], v[162:163]
    v_mov_b64_e32 v[100:101], v[164:165]
    v_mov_b64_e32 v[102:103], v[166:167]
    v_mov_b64_e32 v[104:105], v[168:169]
    v_mov_b64_e32 v[106:107], v[170:171]
    v_mov_b64_e32 v[108:109], v[172:173]
    v_mov_b64_e32 v[110:111], v[174:175]
    v_mov_b64_e32 v[112:113], v[176:177]
    v_mov_b64_e32 v[114:115], v[178:179]
    v_mov_b64_e32 v[116:117], v[180:181]
    v_mov_b64_e32 v[118:119], v[182:183]
    v_mov_b64_e32 v[120:121], v[184:185]
    v_mov_b64_e32 v[122:123], v[186:187]
    v_mov_b64_e32 v[124:125], v[188:189]
    v_mov_b64_e32 v[126:127], v[190:191]
    v_mov_b64_e32 v[128:129], v[192:193]
    v_mov_b64_e32 v[34:35], v[162:163]
    v_mov_b64_e32 v[36:37], v[164:165]
    v_mov_b64_e32 v[38:39], v[166:167]
    v_mov_b64_e32 v[40:41], v[168:169]
    v_mov_b64_e32 v[42:43], v[170:171]
    v_mov_b64_e32 v[44:45], v[172:173]
    v_mov_b64_e32 v[46:47], v[174:175]
    v_mov_b64_e32 v[48:49], v[176:177]
    v_mov_b64_e32 v[50:51], v[178:179]
    v_mov_b64_e32 v[52:53], v[180:181]
    v_mov_b64_e32 v[54:55], v[182:183]
    v_mov_b64_e32 v[56:57], v[184:185]
    v_mov_b64_e32 v[58:59], v[186:187]
    v_mov_b64_e32 v[60:61], v[188:189]
    v_mov_b64_e32 v[62:63], v[190:191]
    v_mov_b64_e32 v[64:65], v[192:193]
    s_mov_b32 s0, 0x18600
    v_mov_b64_e32 v[2:3], v[162:163]
    v_mov_b64_e32 v[4:5], v[164:165]
    v_mov_b64_e32 v[6:7], v[166:167]
    v_mov_b64_e32 v[8:9], v[168:169]
    v_mov_b64_e32 v[10:11], v[170:171]
    v_mov_b64_e32 v[12:13], v[172:173]
    v_mov_b64_e32 v[14:15], v[174:175]
    v_mov_b64_e32 v[16:17], v[176:177]
    v_mov_b64_e32 v[18:19], v[178:179]
    v_mov_b64_e32 v[20:21], v[180:181]
    v_mov_b64_e32 v[22:23], v[182:183]
    v_mov_b64_e32 v[24:25], v[184:185]
    v_mov_b64_e32 v[26:27], v[186:187]
    v_mov_b64_e32 v[28:29], v[188:189]
    v_mov_b64_e32 v[30:31], v[190:191]
    v_mov_b64_e32 v[32:33], v[192:193]
    s_mov_b32 s16, 1
    v_mov_b64_e32 v[66:67], v[162:163]
    v_mov_b64_e32 v[68:69], v[164:165]
    v_mov_b64_e32 v[70:71], v[166:167]
    v_mov_b64_e32 v[72:73], v[168:169]
    v_mov_b64_e32 v[74:75], v[170:171]
    v_mov_b64_e32 v[76:77], v[172:173]
    v_mov_b64_e32 v[78:79], v[174:175]
    v_mov_b64_e32 v[80:81], v[176:177]
    v_mov_b64_e32 v[82:83], v[178:179]
    v_mov_b64_e32 v[84:85], v[180:181]
    v_mov_b64_e32 v[86:87], v[182:183]
    v_mov_b64_e32 v[88:89], v[184:185]
    v_mov_b64_e32 v[90:91], v[186:187]
    v_mov_b64_e32 v[92:93], v[188:189]
    v_mov_b64_e32 v[94:95], v[190:191]
    v_mov_b64_e32 v[96:97], v[192:193]
    s_cmp_lt_i32 s16, s100
    s_cbranch_scc0 27
    s_mov_b32 s1, -1
    s_and_b32 s1, s1, exec_lo
    s_cselect_b32 s1, 1, 0
    s_cmp_lg_u32 s1, 1
    s_cbranch_scc0 34
    s_branch 1451
    s_add_co_i32 s0, s25, 1
    s_set_vgpr_msb 1
    v_dual_mov_b32 v232, v187 :: v_dual_mov_b32 v233, v186
    s_set_vgpr_msb 0x141
    v_mov_b32_e32 v68 , v185
    s_set_vgpr_msb 0x4140
    v_mov_b32_e32 v67 , v255
    s_set_vgpr_msb 0x4041
    v_mov_b32_e32 v66 , v183
    s_set_vgpr_msb 0x4101
    v_mov_b32_e32 v1, v182
    v_readlane_b32 s78, v0 , 1
    s_and_b32 s0, s0, 3
    s_add_co_i32 s16, s94, -1
    s_mul_i32 s0, s0, 0x8200
    s_cmp_lt_i32 s16, s100
    s_set_vgpr_msb 0x100
    s_cbranch_scc1 -27
    s_set_vgpr_msb 20
    v_mad_u32_u24 v255, 0x208, v206 , v207
    s_mov_b32 s1, 0
    v_add_lshl_u32 v255, v255, v208 , 1
    s_and_b32 s1, s1, exec_lo
    s_cselect_b32 s1, 1, 0
    s_cmp_lg_u32 s1, 1
    s_set_vgpr_msb 0x1400
    s_cbranch_scc1 1418
    s_add_co_i32 s2, s16, 2
    s_wait_kmcnt 0x0
    s_cmp_lt_i32 s2, s98
    s_cselect_b32 s3, 0, s98
    s_cselect_b32 s1, s67, s84
    s_sub_co_i32 s3, s3, s2
    s_sub_co_i32 s1, s1, s104
    s_lshl_b32 s3, s3, 6
    s_add_co_i32 s1, s3, s1
    s_cmp_lt_i32 s1, 16
    s_cselect_b32 s3, -1, 0
    s_cmp_eq_u32 s2, s98
    s_cselect_b32 s2, -1, 0
    s_or_b32 s3, s3, s2
    s_and_b32 s3, s3, exec_lo
    s_cselect_b32 s3, 1, 0
    s_cmp_lg_u32 s3, 1
    s_cbranch_scc0 3150
    s_add_co_i32 s89, s37, s0
    s_and_b32 s1, s91, 0x1ffffff
    s_movk_i32 s0, 0x200
    s_lshr_b32 s8, s97, 16
    s_mov_b32 s7, 0
    s_sub_co_u32 s0, s0, s7
    s_max_i32 s96, s0, 0
    s_lshr_b64 s[2:3], s[96:97], 16
    s_mov_b32 s5, s72
    s_mov_b32 s88, 0xc0000001
    s_and_b32 s6, s73, 0xffff
    s_mov_b32 s4, 8
    s_mov_b32 s0, 0x7d10000
    s_or_b32 s91, s1, 0x80000000
    s_lshl_b32 s1, s96, 16
    s_or_b32 s3, s8, 0x2000000
    s_add_co_i32 s9, s16, 3
    tensor_load_to_lds s[88:91], s[0:7], s[48:51], s[52:55]
    s_addk_co_i32 s89, 0x2080
    s_set_vgpr_msb 0x46
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[0:7] , v[174:181] , 0
    s_cmp_lt_i32 s9, s98
    s_set_vgpr_msb 0x4641
    v_exp_f32_e32 v35 , v202
    s_cselect_b32 s8, 0, s98
    s_cselect_b32 s27, 0, 0
    s_cselect_b32 s26, s101, s102
    s_set_vgpr_msb 0x4114
    v_add3_u32 v255, s21, v205 , v1
    s_wait_tensorcnt 0xa
    tensor_load_to_lds s[88:91], s[0:7], s[56:59], s[60:63]
    s_cselect_b32 s25, s65, s87
    s_cselect_b32 s24, s64, s86
    s_sub_co_i32 s8, s9, s8
    s_lshl_b32 s0, s8, 8
    s_add_co_i32 s17, s0, s103
    s_buffer_load_b512 s[0:15], s[24:27], s17 offset:0x0 nv
    s_set_vgpr_msb 0x1456
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[8:15] , v[166:173] , v[36:43]
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[240:243] , v255 offset:17536
    s_set_vgpr_msb 0x8041
    v_exp_f32_e32 v60 , v203
    s_set_vgpr_msb 0x4180
    ds_load_b128 v[244:247] , v255 offset:17568
    s_set_vgpr_msb 0x8041
    v_exp_f32_e32 v61 , v200
    s_set_vgpr_msb 0x4180
    ds_load_b128 v[248:251] , v255 offset:17600
    ds_load_b128 v[252:255] , v255 offset:17632
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[16:23] , v[158:165] , v[36:43]
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v62 , v201
    v_exp_f32_e32 v63 , v198
    s_set_vgpr_msb 0x4180
    ds_load_b128 v[128:131] , v255 offset:16640
    ds_load_b128 v[132:135] , v255 offset:16672
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[24:31] , v[150:157] , v[36:43]
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v64 , v199
    v_exp_f32_e32 v65 , v196
    s_set_vgpr_msb 0x4180
    ds_load_b128 v[136:139] , v255 offset:16704
    ds_load_b128 v[140:143] , v255 offset:16736
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[32:39] , v[142:149] , v[36:43]
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v196 , v197
    v_exp_f32_e32 v194 , v194
    s_set_vgpr_msb 0x4180
    ds_load_b128 v[144:147] , v255 offset:16768
    ds_load_b128 v[148:151] , v255 offset:16800
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[40:47] , v[134:141] , v[36:43]
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v195 , v195
    v_exp_f32_e32 v192 , v192
    s_set_vgpr_msb 0x4180
    ds_load_b128 v[152:155] , v255 offset:16832
    ds_load_b128 v[156:159] , v255 offset:16864
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[48:55] , v[126:133] , v[36:43]
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v193 , v193
    v_exp_f32_e32 v190 , v190
    s_set_vgpr_msb 0x4180
    ds_load_b128 v[160:163] , v255 offset:16896
    ds_load_b128 v[164:167] , v255 offset:16928
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[56:63] , v[118:125] , v[36:43]
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v191 , v191
    v_exp_f32_e32 v197 , v188
    s_set_vgpr_msb 0x4180
    ds_load_b128 v[168:171] , v255 offset:16960
    ds_load_b128 v[172:175] , v255 offset:16992
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[64:71] , v[110:117] , v[36:43]
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v198 , v189
    s_set_vgpr_msb 0x4180
    ds_load_b128 v[176:179] , v255 offset:17024
    ds_load_b128 v[180:183] , v255 offset:17056
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[72:79] , v[102:109] , v[36:43]
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[184:187] , v255 offset:17088
    ds_load_b128 v[188:191] , v255 offset:17120
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[80:87] , v[94:101] , v[36:43]
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[192:195] , v255 offset:17152
    ds_load_b128 v[196:199] , v255 offset:17184
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[88:95] , v[86:93] , v[36:43]
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[200:203] , v255 offset:17216
    ds_load_b128 v[204:207] , v255 offset:17248
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[96:103] , v[78:85] , v[36:43]
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[208:211] , v255 offset:17280
    ds_load_b128 v[212:215] , v255 offset:17312
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[104:111] , v[70:77] , v[36:43]
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[216:219] , v255 offset:17344
    ds_load_b128 v[220:223] , v255 offset:17376
    s_set_vgpr_msb 0x8052
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[112:119] , v[244:251], v[36:43]
    s_set_vgpr_msb 0x5280
    ds_load_b128 v[224:227] , v255 offset:17408
    ds_load_b128 v[228:231] , v255 offset:17440
    s_set_vgpr_msb 0x8052
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] , v[120:127] , v[236:243], v[36:43]
    s_set_vgpr_msb 0x5280
    ds_load_b128 v[232:235] , v255 offset:17472
    ds_load_b128 v[236:239] , v255 offset:17504
    s_set_vgpr_msb 0x8046
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[128:135] , v[174:181] , 0
    s_set_vgpr_msb 0x4640
    v_mov_b32_e32 v52 , v1
    s_set_vgpr_msb 0x4041
    v_mov_b32_e32 v53 , v66
    s_set_vgpr_msb 0x4156
    s_wait_dscnt 0x18
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[136:143] , v[166:173] , v[44:51]
    s_set_vgpr_msb 0x5640
    v_mov_b32_e32 v54 , v254
    s_set_vgpr_msb 0x4041
    v_mov_b32_e32 v55 , v67
    s_set_vgpr_msb 0x4156
    s_wait_dscnt 0x16
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[144:151] , v[158:165] , v[44:51]
    s_set_vgpr_msb 0x5641
    v_dual_mov_b32 v57 , v68 :: v_dual_mov_b32 v59 , v69
    s_set_vgpr_msb 0x4156
    s_wait_dscnt 0x14
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[152:159] , v[150:157] , v[44:51]
    s_set_vgpr_msb 0x5640
    v_dual_mov_b32 v182 , v233 :: v_dual_mov_b32 v183 , v232
    s_set_vgpr_msb 0x4056
    s_wait_dscnt 0x12
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[160:167] , v[142:149] , v[44:51]
    s_set_vgpr_msb 0x5640
    v_dual_mov_b32 v184 , v234 :: v_dual_mov_b32 v185 , v235
    s_set_vgpr_msb 0x4056
    s_wait_dscnt 0x10
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[168:175] , v[134:141] , v[44:51]
    s_wait_alu depctr_vm_vsrc(0)
    s_set_vgpr_msb 0x5614
    v_add3_u32 v255, s19, v205 , v1
    s_set_vgpr_msb 0x1445
    v_pk_add_f32 v[52:53] , v[52:53] , v[54:55]
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x4580
    ds_load_b128 v[4:7] , v255 offset:32
    ds_load_b128 v[0:3] , v255
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x10
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[176:183] , v[126:133] , v[44:51]
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[88:91] , v255 offset:704
    s_set_vgpr_msb 0x8041
    v_dual_mov_b32 v56 , v52 :: v_dual_mov_b32 v58 , v53
    s_set_vgpr_msb 0x4180
    ds_load_b128 v[8:11] , v255 offset:64
    ds_load_b128 v[12:15] , v255 offset:96
    ds_load_b128 v[92:95] , v255 offset:736
    ds_load_b128 v[96:99] , v255 offset:768
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x13
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[184:191] , v[118:125] , v[44:51]
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[100:103] , v255 offset:800
    s_set_vgpr_msb 0x8040
    v_add_f32_e32 v54 , v226, v227
    s_set_vgpr_msb 0x4045
    v_pk_add_f32 v[52:53] , v[56:57] , v[58:59]
    s_set_vgpr_msb 0x4580
    ds_load_b128 v[16:19] , v255 offset:128
    ds_load_b128 v[20:23] , v255 offset:160
    s_set_vgpr_msb 0x8045
    v_add_f32_e32 v56 , v197 , v198
    s_set_vgpr_msb 0x4580
    ds_load_b128 v[104:107] , v255 offset:832
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x15
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[192:199] , v[110:117] , v[44:51]
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[108:111] , v255 offset:864
    s_set_vgpr_msb 0x8045
    v_add_f32_e32 v53 , v53 , v54
    s_set_vgpr_msb 0x4580
    ds_load_b128 v[112:115] , v255 offset:896
    ds_load_b128 v[116:119] , v255 offset:928
    ds_load_b128 v[120:123] , v255 offset:960
    ds_load_b128 v[124:127] , v255 offset:992
    s_set_vgpr_msb 0x8045
    v_add_f32_e32 v54 , v52 , v53
    s_set_vgpr_msb 0x4580
    ds_load_b128 v[24:27] , v255 offset:192
    ds_load_b128 v[28:31] , v255 offset:224
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[200:207] , v[102:109] , v[44:51]
    s_set_vgpr_msb 0x5640
    v_add_f32_e32 v55 , v228, v229
    s_set_vgpr_msb 0x4045
    v_pk_add_f32 v[52:53] , v[182:183] , v[184:185]
    s_set_vgpr_msb 0x4580
    ds_load_b128 v[32:35] , v255 offset:256
    ds_load_b128 v[36:39] , v255 offset:288
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[208:215] , v[94:101] , v[44:51]
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v52 , v55 , v52
    s_set_vgpr_msb 0x4540
    v_add_f32_e32 v55 , v230, v231
    s_set_vgpr_msb 0x4080
    ds_load_b128 v[40:43] , v255 offset:320
    ds_load_b128 v[44:47] , v255 offset:352
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[216:223] , v[86:93] , v[44:51]
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v53 , v53 , v55
    v_add_f32_e32 v52 , v52 , v53
    s_set_vgpr_msb 0x4580
    ds_load_b128 v[48:51] , v255 offset:384
    ds_load_b128 v[52:55] , v255 offset:416
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[224:231] , v[78:85] , v[44:51]
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v53 , v35 , v60
    v_add_f32_e32 v52 , v54 , v52
    s_set_vgpr_msb 0x4580
    ds_load_b128 v[56:59] , v255 offset:448
    ds_load_b128 v[60:63] , v255 offset:480
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[232:239] , v[70:77] , v[44:51]
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v54 , v61 , v62
    v_add_f32_e32 v53 , v53 , v54
    s_set_vgpr_msb 0x4580
    ds_load_b128 v[64:67] , v255 offset:512
    ds_load_b128 v[68:71] , v255 offset:544
    s_set_vgpr_msb 0x8052
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[240:247] , v[244:251], v[44:51]
    s_set_vgpr_msb 0x5245
    v_add_f32_e32 v54 , v63 , v64
    v_add_f32_e32 v55 , v65 , v196
    s_set_vgpr_msb 0x4580
    ds_load_b128 v[72:75] , v255 offset:576
    ds_load_b128 v[76:79] , v255 offset:608
    s_set_vgpr_msb 0x8052
    v_wmma_f32_16x16x32_bf16 v[44:51] , v[248:255] , v[236:243], v[44:51]
    s_set_vgpr_msb 0x5245
    v_dual_add_f32 v54 , v54 , v55 :: v_dual_add_f32 v55 , v192 , v193
    v_add_f32_e32 v53 , v53 , v54
    s_set_vgpr_msb 0x4580
    ds_load_b128 v[80:83] , v255 offset:640
    s_set_vgpr_msb 0x8045
    v_add_f32_e32 v54 , v194 , v195
    s_set_vgpr_msb 0x4580
    ds_load_b128 v[84:87] , v255 offset:672
    s_set_vgpr_msb 0x8045
    v_add_f32_e32 v54 , v54 , v55
    v_add_f32_e32 v55 , v190 , v191
    v_add_f32_e32 v55 , v55 , v56
    v_add_f32_e32 v54 , v54 , v55
    v_add_f32_e32 v53 , v53 , v54
    v_add_f32_e32 v199 , v52 , v53
    v_permlane_xor_b32 v200 , v199 , 16, 32
    s_set_vgpr_msb 0x4580
    ds_load_b128 v[128:131] , v255 offset:16640
    s_set_vgpr_msb 0x8046
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[0:7] , v[174:181] , 0
    s_set_vgpr_msb 0x4680
    ds_load_b128 v[132:135] , v255 offset:16672
    ds_load_b128 v[136:139] , v255 offset:16704
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[8:15] , v[166:173] , v[52:59]
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[140:143] , v255 offset:16736
    ds_load_b128 v[144:147] , v255 offset:16768
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1b
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[16:23] , v[158:165] , v[52:59]
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[148:151] , v255 offset:16800
    ds_load_b128 v[152:155] , v255 offset:16832
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x15
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[24:31] , v[150:157] , v[52:59]
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[156:159] , v255 offset:16864
    ds_load_b128 v[160:163] , v255 offset:16896
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x15
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[32:39] , v[142:149] , v[52:59]
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[164:167] , v255 offset:16928
    ds_load_b128 v[168:171] , v255 offset:16960
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x15
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[40:47] , v[134:141] , v[52:59]
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[172:175] , v255 offset:16992
    s_wait_alu depctr_va_vdst(0)
    ds_load_b128 v[176:179] , v255 offset:17024
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x15
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[48:55] , v[126:133] , v[52:59]
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[180:183] , v255 offset:17056
    ds_load_b128 v[184:187] , v255 offset:17088
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x15
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[56:63] , v[118:125] , v[52:59]
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[188:191] , v255 offset:17120
    ds_load_b128 v[192:195] , v255 offset:17152
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x15
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[64:71] , v[110:117] , v[52:59]
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[196:199] , v255 offset:17184
    ds_load_b128 v[200:203] , v255 offset:17216
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x15
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[72:79] , v[102:109] , v[52:59]
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[204:207] , v255 offset:17248
    ds_load_b128 v[208:211] , v255 offset:17280
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x15
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[80:87] , v[94:101] , v[52:59]
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[212:215] , v255 offset:17312
    ds_load_b128 v[216:219] , v255 offset:17344
    s_set_vgpr_msb 0x8056
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[88:95] , v[86:93] , v[52:59]
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[220:223] , v255 offset:17376
    ds_load_b128 v[224:227] , v255 offset:17408
    s_set_vgpr_msb 0x8056
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[96:103] , v[78:85] , v[52:59]
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[228:231] , v255 offset:17440
    ds_load_b128 v[232:235] , v255 offset:17472
    s_set_vgpr_msb 0x8056
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[104:111] , v[70:77] , v[52:59]
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[236:239] , v255 offset:17504
    ds_load_b128 v[240:243] , v255 offset:17536
    s_set_vgpr_msb 0x8052
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[112:119] , v[244:251], v[52:59]
    s_set_vgpr_msb 0x5280
    ds_load_b128 v[244:247] , v255 offset:17568
    ds_load_b128 v[248:251] , v255 offset:17600
    s_set_vgpr_msb 0x8052
    v_wmma_f32_16x16x32_bf16 v[52:59] , v[120:127] , v[236:243], v[52:59]
    s_set_vgpr_msb 0x5280
    ds_load_b128 v[252:255] , v255 offset:17632
    s_set_vgpr_msb 0x8046
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] , v[128:135] , v[174:181] , 0
    s_wait_alu depctr_vm_vsrc(0)
    s_set_vgpr_msb 0x4614
    v_mad_u32_u24 v255, 0x208, v206 , v207
    v_add_lshl_u32 v255, v255, v208 , 1
    s_set_vgpr_msb 0x1456
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[182:189] , v[136:143] , v[166:173] , v[182:189]
    v_nop
    s_set_vgpr_msb 0x5640
    v_add_nc_u32_e32 v174 , s75, v255
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x40c1
    ds_load_tr16_b128 v[124:127] , v174 offset:17008
    ds_load_tr16_b128 v[120:123] , v174 offset:368
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[182:189] , v[144:151] , v[158:165] , v[182:189]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[4:7] , v174 offset:16640
    ds_load_tr16_b128 v[0:3] , v174
    ds_load_tr16_b128 v[112:115] , v174 offset:352
    ds_load_tr16_b128 v[116:119] , v174 offset:16992
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] , v[152:159] , v[150:157] , v[182:189]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[8:11] , v174 offset:16
    ds_load_tr16_b128 v[16:19] , v174 offset:32
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] , v[160:167] , v[142:149] , v[182:189]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[24:27] , v174 offset:48
    ds_load_tr16_b128 v[12:15] , v174 offset:16656
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] , v[168:175] , v[134:141] , v[182:189]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[20:23] , v174 offset:16672
    ds_load_tr16_b128 v[28:31] , v174 offset:16688
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] , v[176:183] , v[126:133] , v[182:189]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[32:35] , v174 offset:64
    ds_load_tr16_b128 v[36:39] , v174 offset:16704
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] , v[184:191] , v[118:125] , v[182:189]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[40:43] , v174 offset:80
    ds_load_tr16_b128 v[44:47] , v174 offset:16720
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] , v[192:199] , v[110:117] , v[182:189]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[48:51] , v174 offset:96
    ds_load_tr16_b128 v[52:55] , v174 offset:16736
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] , v[200:207] , v[102:109] , v[182:189]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[56:59] , v174 offset:112
    ds_load_tr16_b128 v[60:63] , v174 offset:16752
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] , v[208:215] , v[94:101] , v[182:189]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[64:67] , v174 offset:256
    ds_load_tr16_b128 v[68:71] , v174 offset:16896
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] , v[216:223] , v[86:93] , v[182:189]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[72:75] , v174 offset:272
    ds_load_tr16_b128 v[76:79] , v174 offset:16912
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] , v[224:231] , v[78:85] , v[182:189]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[80:83] , v174 offset:288
    ds_load_tr16_b128 v[84:87] , v174 offset:16928
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] , v[232:239] , v[70:77] , v[182:189]
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[88:91] , v174 offset:304
    ds_load_tr16_b128 v[92:95] , v174 offset:16944
    s_set_vgpr_msb 0xc152
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] , v[240:247] , v[244:251], v[182:189]
    s_set_vgpr_msb 0x52c1
    ds_load_tr16_b128 v[96:99] , v174 offset:320
    ds_load_tr16_b128 v[100:103] , v174 offset:16960
    s_set_vgpr_msb 0xc152
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] , v[248:255] , v[236:243], v[182:189]
    s_set_vgpr_msb 0x52c1
    ds_load_tr16_b128 v[104:107] , v174 offset:336
    ds_load_tr16_b128 v[108:111] , v174 offset:16976
    s_cmp_lt_i32 s16, s98
    s_cselect_b32 s1, 0, s98
    s_cselect_b32 s0, s67, s84
    s_sub_co_i32 s1, s16, s1
    s_lshl_b32 s1, s1, 6
    s_add_co_i32 s2, s1, 64
    s_cmp_le_i32 s2, s0
    s_set_vgpr_msb 0xc100
    s_cbranch_scc0 2465
    s_set_vgpr_msb 5
    v_add_f32_e32 v0, v199 , v200
    s_set_vgpr_msb 0x541
    v_add_f32_e32 v34 , v34 , v0
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[132:135] , v174 offset:17152
    v_nop
    v_nop
    s_set_vgpr_msb 0xc105
    v_cvt_pk_bf16_f32 v238, v68 , v69
    v_cvt_pk_bf16_f32 v237, v66 , v67
    s_set_vgpr_msb 0x5c1
    ds_load_tr16_b128 v[156:159] , v174 offset:17200
    ds_load_tr16_b128 v[160:163] , v174 offset:576
    s_set_vgpr_msb 0xc100
    v_cvt_pk_bf16_f32 v236, v254, v1
    v_cvt_pk_bf16_f32 v243, v230, v231
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[164:167] , v174 offset:17216
    ds_load_tr16_b128 v[168:171] , v174 offset:592
    s_set_vgpr_msb 0xc100
    v_cvt_pk_bf16_f32 v242, v232, v235
    v_cvt_pk_bf16_f32 v241, v234, v233
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[172:175] , v174 offset:17232
    ds_load_tr16_b128 v[176:179] , v174 offset:608
    s_set_vgpr_msb 0xc100
    v_cvt_pk_bf16_f32 v240, v228, v229
    v_cvt_pk_bf16_f32 v239, v226, v227
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[180:183] , v174 offset:17248
    ds_load_tr16_b128 v[184:187] , v174 offset:624
    s_set_vgpr_msb 0xc103
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[178:185], v[16:23] , v[236:243], v[178:185]
    s_set_vgpr_msb 0x315
    v_max3_num_f32 v0, v36 , v37 , v38
    v_max3_num_f32 v1, v40 , v41 , v42
    s_set_vgpr_msb 0x15c1
    ds_load_tr16_b128 v[188:191] , v174 offset:17264
    ds_load_tr16_b128 v[192:195] , v174 offset:768
    s_set_vgpr_msb 0xc103
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[186:193], v[24:31] , v[236:243], v[186:193]
    s_set_vgpr_msb 0x315
    v_max3_num_f32 v226, v44 , v45 , v46
    s_set_vgpr_msb 0x1504
    v_max3_num_f32 v0, v0, v39 , v1
    s_set_vgpr_msb 0x4c1
    ds_load_tr16_b128 v[196:199] , v174 offset:17408
    ds_load_tr16_b128 v[200:203] , v174 offset:784
    s_set_vgpr_msb 0xc153
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[2:9] , v[32:39] , v[236:243], v[2:9]
    s_set_vgpr_msb 0x5315
    v_max3_num_f32 v1, v48 , v49 , v50
    s_set_vgpr_msb 0x1504
    v_max3_num_f32 v1, v226, v47 , v1
    s_set_vgpr_msb 0x4c1
    ds_load_tr16_b128 v[204:207] , v174 offset:17424
    ds_load_tr16_b128 v[208:211] , v174 offset:800
    s_set_vgpr_msb 0xc153
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[10:17] , v[40:47] , v[236:243], v[10:17]
    s_set_vgpr_msb 0x5305
    v_max_num_f32_e32 v226, v51 , v51
    s_set_vgpr_msb 0x504
    v_max3_num_f32 v0, v0, v43 , v1
    s_set_vgpr_msb 0x4c1
    ds_load_tr16_b128 v[212:215] , v174 offset:17440
    ds_load_tr16_b128 v[216:219] , v174 offset:816
    s_set_vgpr_msb 0xc153
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[18:25] , v[48:55] , v[236:243], v[18:25]
    s_set_vgpr_msb 0x5315
    v_max3_num_f32 v1, v52 , v53 , v54
    s_set_vgpr_msb 0x1500
    v_max_num_f32_e32 v0, v0, v226
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[220:223] , v174 offset:17456
    ds_load_tr16_b128 v[224:227] , v174 offset:832
    s_set_vgpr_msb 0xc153
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[26:33] , v[56:63] , v[236:243], v[26:33]
    s_set_vgpr_msb 0x5315
    v_max3_num_f32 v226, v56 , v57 , v58
    s_set_vgpr_msb 0x1504
    v_max3_num_f32 v1, v1, v55 , v226
    s_set_vgpr_msb 0x4c1
    ds_load_tr16_b128 v[228:231] , v174 offset:17472
    ds_load_tr16_b128 v[232:235] , v174 offset:848
    s_set_vgpr_msb 0xc103
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[194:201], v[64:71] , v[236:243], v[194:201]
    s_set_vgpr_msb 0x315
    v_max3_num_f32 v226, v182 , v183 , v184
    v_max3_num_f32 v227, v186 , v187 , v188
    s_set_vgpr_msb 0x15c1
    ds_load_tr16_b128 v[236:239] , v174 offset:17488
    ds_load_tr16_b128 v[240:243] , v174 offset:864
    s_set_vgpr_msb 0xc103
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[202:209], v[72:79] , v[236:243], v[202:209]
    s_set_vgpr_msb 0x304
    v_max3_num_f32 v226, v226, v185 , v227
    v_max3_num_f32 v1, v1, v59 , v226
    s_set_vgpr_msb 0x4c1
    ds_load_tr16_b128 v[244:247] , v174 offset:17504
    ds_load_tr16_b128 v[248:251] , v174 offset:880
    s_set_vgpr_msb 0xc103
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[210:217], v[80:87] , v[236:243], v[210:217]
    s_set_vgpr_msb 0x305
    v_max_num_f32_e32 v226, v189 , v189
    s_set_vgpr_msb 0x500
    v_max_num_f32_e32 v1, v1, v226
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[252:255] , v174 offset:17520
    s_set_vgpr_msb 0xc103
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[218:225], v[88:95] , v[236:243], v[218:225]
    s_set_vgpr_msb 0x300
    v_max_num_f32_e32 v226, v252, v252
    v_max3_num_f32 v0, v0, v1, 0xff7fffff
    v_permlane_xor_b32 v1, v0, 16, 32
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[140:143] , v174 offset:17168
    ds_load_tr16_b128 v[148:151] , v174 offset:17184
    s_set_vgpr_msb 0xc103
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[130:137], v[96:103] , v[236:243], v[130:137]
    s_set_vgpr_msb 0x300
    v_max_num_f32_e32 v1, v1, v1
    v_max_num_f32_e32 v0, v0, v1
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[144:147] , v174 offset:544
    ds_load_tr16_b128 v[152:155] , v174 offset:560
    s_set_vgpr_msb 0xc103
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[138:145], v[104:111] , v[236:243], v[138:145]
    v_dual_mul_f32 v1, s38, v0 :: v_dual_fma_f32 v0, s38, v0, -v252
    s_set_vgpr_msb 0x3c1
    ds_load_tr16_b128 v[128:131] , v174 offset:512
    ds_load_tr16_b128 v[136:139] , v174 offset:528
    v_cmp_ge_f32_e32 vcc_lo, 0x41000000, v0
    s_set_vgpr_msb 0xc103
    v_wmma_f32_16x16x32_bf16 v[146:153], v[112:119] , v[236:243], v[146:153]
    s_cmp_eq_u32 vcc_lo, exec_lo
    s_cselect_b32 vcc_lo, -1, 0
    s_set_vgpr_msb 0x300
    v_max_num_f32_e32 v0, v226, v1
    s_set_vgpr_msb 3
    v_wmma_f32_16x16x32_bf16 v[154:161], v[120:127] , v[236:243], v[154:161]
    v_wmma_f32_16x16x32_bf16 v[170:177], v[8:15] , v[236:243], v[170:177]
    v_wmma_f32_16x16x32_bf16 v[162:169], v[0:7] , v[236:243], v[162:169]
    s_wait_dscnt 0x1
    v_wmma_f32_16x16x32_bf16 v[98:105], v[128:135] , v[236:243], v[98:105]
    v_add_nc_u32_e32 v1, s36, v255
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[0:3] , v1
    ds_load_tr16_b128 v[4:7] , v1 offset:16640
    s_set_vgpr_msb 0xc003
    s_wait_dscnt 0x2
    v_wmma_f32_16x16x32_bf16 v[106:113], v[136:143] , v[236:243], v[106:113]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[8:11] , v1 offset:16
    ds_load_tr16_b128 v[16:19] , v1 offset:32
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[114:121], v[144:151] , v[236:243], v[114:121]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[24:27] , v1 offset:48
    ds_load_tr16_b128 v[12:15] , v1 offset:16656
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[122:129], v[152:159] , v[236:243], v[122:129]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[20:23] , v1 offset:16672
    ds_load_tr16_b128 v[28:31] , v1 offset:16688
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[34:41], v[160:167] , v[236:243], v[34:41]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[32:35] , v1 offset:64
    ds_load_tr16_b128 v[36:39] , v1 offset:16704
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[42:49], v[168:175] , v[236:243], v[42:49]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[40:43] , v1 offset:80
    ds_load_tr16_b128 v[44:47] , v1 offset:16720
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[50:57], v[176:183] , v[236:243], v[50:57]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[48:51] , v1 offset:96
    ds_load_tr16_b128 v[52:55] , v1 offset:16736
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[58:65], v[184:191] , v[236:243], v[58:65]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[56:59] , v1 offset:112
    ds_load_tr16_b128 v[60:63] , v1 offset:16752
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[2:9], v[192:199] , v[236:243], v[2:9]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[64:67] , v1 offset:256
    ds_load_tr16_b128 v[68:71] , v1 offset:16896
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[10:17], v[200:207] , v[236:243], v[10:17]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[72:75] , v1 offset:272
    ds_load_tr16_b128 v[76:79] , v1 offset:16912
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[18:25], v[208:215] , v[236:243], v[18:25]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[80:83] , v1 offset:288
    ds_load_tr16_b128 v[84:87] , v1 offset:16928
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[26:33], v[216:223] , v[236:243], v[26:33]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[88:91] , v1 offset:304
    ds_load_tr16_b128 v[92:95] , v1 offset:16944
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[66:73], v[224:231] , v[236:243], v[66:73]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[96:99] , v1 offset:320
    ds_load_tr16_b128 v[100:103] , v1 offset:16960
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[74:81], v[232:239] , v[236:243], v[74:81]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[104:107] , v1 offset:336
    ds_load_tr16_b128 v[108:111] , v1 offset:16976
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[82:89], v[240:247] , v[236:243], v[82:89]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[112:115] , v1 offset:352
    ds_load_tr16_b128 v[116:119] , v1 offset:16992
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[90:97], v[248:255] , v[236:243], v[90:97]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[120:123] , v1 offset:368
    ds_load_tr16_b128 v[124:127] , v1 offset:17008
    ds_load_tr16_b128 v[132:135] , v1 offset:17152
    s_set_vgpr_msb 0xc005
    v_cvt_pk_bf16_f32 v233, v197 , v198
    v_cvt_pk_bf16_f32 v232, v190 , v191
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x5c0
    ds_load_tr16_b128 v[252:255] , v1 offset:17520
    s_set_vgpr_msb 0xc005
    v_cvt_pk_bf16_f32 v231, v192 , v193
    v_cvt_pk_bf16_f32 v230, v194 , v195
    s_set_vgpr_msb 0x5c0
    ds_load_tr16_b128 v[244:247] , v1 offset:17504
    ds_load_tr16_b128 v[248:251] , v1 offset:880
    s_set_vgpr_msb 0xc005
    v_cvt_pk_bf16_f32 v229, v65 , v196
    v_cvt_pk_bf16_f32 v228, v63 , v64
    s_set_vgpr_msb 0x5c0
    ds_load_tr16_b128 v[236:239] , v1 offset:17488
    ds_load_tr16_b128 v[240:243] , v1 offset:864
    s_set_vgpr_msb 0xc005
    v_cvt_pk_bf16_f32 v227, v61 , v62
    v_cvt_pk_bf16_f32 v226, v35 , v60
    s_set_vgpr_msb 0x5c0
    ds_load_tr16_b128 v[128:131] , v1 offset:512
    ds_load_tr16_b128 v[136:139] , v1 offset:528
    s_set_vgpr_msb 0xc003
    s_wait_dscnt 0x8
    v_wmma_f32_16x16x32_bf16 v[154:161], v[120:127] , v[226:233], v[154:161]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[144:147] , v1 offset:544
    ds_load_tr16_b128 v[152:155] , v1 offset:560
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[146:153], v[112:119] , v[226:233], v[146:153]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[140:143] , v1 offset:17168
    ds_load_tr16_b128 v[148:151] , v1 offset:17184
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[138:145], v[104:111] , v[226:233], v[138:145]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[156:159] , v1 offset:17200
    ds_load_tr16_b128 v[160:163] , v1 offset:576
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[130:137], v[96:103] , v[226:233], v[130:137]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[164:167] , v1 offset:17216
    ds_load_tr16_b128 v[168:171] , v1 offset:592
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[162:169], v[0:7] , v[226:233], v[162:169]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[172:175] , v1 offset:17232
    ds_load_tr16_b128 v[176:179] , v1 offset:608
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[170:177], v[8:15] , v[226:233], v[170:177]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[180:183] , v1 offset:17248
    ds_load_tr16_b128 v[184:187] , v1 offset:624
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[178:185], v[16:23] , v[226:233], v[178:185]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[188:191] , v1 offset:17264
    ds_load_tr16_b128 v[192:195] , v1 offset:768
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[186:193], v[24:31] , v[226:233], v[186:193]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[196:199] , v1 offset:17408
    ds_load_tr16_b128 v[200:203] , v1 offset:784
    s_set_vgpr_msb 0xc053
    v_wmma_f32_16x16x32_bf16 v[2:9] , v[32:39] , v[226:233], v[2:9]
    s_set_vgpr_msb 0x53c0
    ds_load_tr16_b128 v[204:207] , v1 offset:17424
    ds_load_tr16_b128 v[208:211] , v1 offset:800
    s_set_vgpr_msb 0xc053
    v_wmma_f32_16x16x32_bf16 v[10:17] , v[40:47] , v[226:233], v[10:17]
    s_set_vgpr_msb 0x53c0
    ds_load_tr16_b128 v[212:215] , v1 offset:17440
    ds_load_tr16_b128 v[216:219] , v1 offset:816
    s_set_vgpr_msb 0xc053
    v_wmma_f32_16x16x32_bf16 v[18:25] , v[48:55] , v[226:233], v[18:25]
    s_set_vgpr_msb 0x53c0
    ds_load_tr16_b128 v[220:223] , v1 offset:17456
    ds_load_tr16_b128 v[224:227] , v1 offset:832
    s_set_vgpr_msb 0xc053
    v_wmma_f32_16x16x32_bf16 v[26:33] , v[56:63] , v[226:233], v[26:33]
    s_set_vgpr_msb 0x53c0
    ds_load_tr16_b128 v[228:231] , v1 offset:17472
    ds_load_tr16_b128 v[232:235] , v1 offset:848
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[194:201], v[64:71] , v[226:233], v[194:201]
    v_wmma_f32_16x16x32_bf16 v[202:209], v[72:79] , v[226:233], v[202:209]
    v_wmma_f32_16x16x32_bf16 v[210:217], v[80:87] , v[226:233], v[210:217]
    v_wmma_f32_16x16x32_bf16 v[218:225], v[88:95] , v[226:233], v[218:225]
    s_wait_dscnt 0x19
    v_wmma_f32_16x16x32_bf16 v[98:105], v[128:135] , v[226:233], v[98:105]
    s_wait_dscnt 0x0
    s_wait_tensorcnt 0x2
    s_barrier_signal -1
    s_barrier_wait 0xffff
    v_wmma_f32_16x16x32_bf16 v[106:113], v[136:143] , v[226:233], v[106:113]
    v_wmma_f32_16x16x32_bf16 v[114:121], v[144:151] , v[226:233], v[114:121]
    v_wmma_f32_16x16x32_bf16 v[122:129], v[152:159] , v[226:233], v[122:129]
    v_wmma_f32_16x16x32_bf16 v[34:41], v[160:167] , v[226:233], v[34:41]
    v_wmma_f32_16x16x32_bf16 v[42:49], v[168:175] , v[226:233], v[42:49]
    v_wmma_f32_16x16x32_bf16 v[50:57], v[176:183] , v[226:233], v[50:57]
    v_wmma_f32_16x16x32_bf16 v[58:65], v[184:191] , v[226:233], v[58:65]
    v_wmma_f32_16x16x32_bf16 v[2:9], v[192:199] , v[226:233], v[2:9]
    v_wmma_f32_16x16x32_bf16 v[10:17], v[200:207] , v[226:233], v[10:17]
    v_wmma_f32_16x16x32_bf16 v[18:25], v[208:215] , v[226:233], v[18:25]
    v_wmma_f32_16x16x32_bf16 v[26:33], v[216:223] , v[226:233], v[26:33]
    v_wmma_f32_16x16x32_bf16 v[66:73], v[224:231] , v[226:233], v[66:73]
    v_wmma_f32_16x16x32_bf16 v[74:81], v[232:239] , v[226:233], v[74:81]
    v_wmma_f32_16x16x32_bf16 v[82:89], v[240:247] , v[226:233], v[82:89]
    v_wmma_f32_16x16x32_bf16 v[90:97], v[248:255] , v[226:233], v[90:97]
    s_set_vgpr_msb 0x300
    s_cbranch_vccz 2091
    s_wait_alu depctr_vm_vsrc(0)
    v_mov_b32_e32 v1, v252
    v_dual_cndmask_b32 v0, v0, v252, vcc_lo :: v_dual_mov_b32 v252, v1
    v_mov_b64_e32 v[236:237], s[38:39]
    s_add_co_i32 s0, s31, 0x8200
    s_cmp_lg_u32 s0, 0x20800
    s_set_vgpr_msb 1
    v_fma_f32 v1, v36 , s38, -v0
    v_fma_f32 v226, v37 , s38, -v0
    v_fma_f32 v227, v38 , s38, -v0
    v_fma_f32 v228, v39 , s38, -v0
    v_fma_f32 v229, v40 , s38, -v0
    v_fma_f32 v230, v41 , s38, -v0
    s_set_vgpr_msb 0x100
    v_exp_f32_e32 v254, v1
    s_set_vgpr_msb 1
    v_fma_f32 v231, v47 , s38, -v0
    s_set_vgpr_msb 0x100
    v_exp_f32_e32 v1, v226
    v_nop
    s_set_vgpr_msb 1
    v_fma_f32 v226, v42 , s38, -v0
    s_set_vgpr_msb 0x140
    v_exp_f32_e32 v66 , v227
    v_nop
    s_set_vgpr_msb 0x4001
    v_fma_f32 v227, v43 , s38, -v0
    s_set_vgpr_msb 0x140
    v_exp_f32_e32 v67 , v228
    v_nop
    s_set_vgpr_msb 0x4001
    v_fma_f32 v228, v44 , s38, -v0
    s_set_vgpr_msb 0x140
    v_exp_f32_e32 v68 , v229
    v_nop
    s_set_vgpr_msb 0x4001
    v_fma_f32 v229, v45 , s38, -v0
    s_set_vgpr_msb 0x140
    v_exp_f32_e32 v69 , v230
    v_nop
    s_set_vgpr_msb 0x4001
    v_fma_f32 v230, v46 , s38, -v0
    v_fma_f32 v232, v48 , s38, -v0
    v_fma_f32 v235, v49 , s38, -v0
    v_fma_f32 v238, v50 , s38, -v0
    v_fma_f32 v239, v51 , s38, -v0
    s_set_vgpr_msb 0x100
    v_exp_f32_e32 v226, v226
    s_cselect_b32 s0, s0, 0
    v_exp_f32_e32 v227, v227
    s_set_vgpr_msb 0x41
    v_pk_fma_f32 v[202:203] , v[52:53] , v[236:237], v[0:1] op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x4100
    v_exp_f32_e32 v228, v228
    s_set_vgpr_msb 0x41
    v_pk_fma_f32 v[200:201] , v[54:55] , v[236:237], v[0:1] op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x4100
    v_exp_f32_e32 v229, v229
    s_set_vgpr_msb 0x41
    v_pk_fma_f32 v[198:199] , v[56:57] , v[236:237], v[0:1] op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x4100
    v_exp_f32_e32 v234, v230
    s_set_vgpr_msb 0x41
    v_pk_fma_f32 v[196:197] , v[58:59] , v[236:237], v[0:1] op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x4100
    v_exp_f32_e32 v233, v231
    s_set_vgpr_msb 0x41
    v_pk_fma_f32 v[194:195] , v[182:183] , v[236:237], v[0:1] op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x4100
    v_exp_f32_e32 v232, v232
    s_set_vgpr_msb 0x41
    v_pk_fma_f32 v[192:193] , v[184:185] , v[236:237], v[0:1] op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x4100
    v_exp_f32_e32 v235, v235
    s_set_vgpr_msb 0x41
    v_pk_fma_f32 v[190:191] , v[186:187] , v[236:237], v[0:1] op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x4100
    v_exp_f32_e32 v230, v238
    s_set_vgpr_msb 0x41
    v_pk_fma_f32 v[188:189] , v[188:189] , v[236:237], v[0:1] op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x4100
    v_exp_f32_e32 v231, v239
    s_sub_co_i32 s0, s0, s31
    s_add_co_i32 s75, s75, s0
    s_add_co_i32 s36, s36, s0
    s_set_vgpr_msb 0x41
    v_add_nc_u32_e32 v42 , s75, v255
    v_bfrev_b32_e32 v36 , 1
    v_exp_f32_e32 v51 , v195
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[40:43] , v42 offset:80
    ds_load_tr16_b128 v[44:47] , v42 offset:16720
    ds_load_tr16_b128 v[196:199] , v42 offset:17408
    s_set_vgpr_msb 0xc100
    v_dual_mov_b32 v0, v228 :: v_dual_mov_b32 v238, v229
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[200:203] , v42 offset:784
    ds_load_tr16_b128 v[204:207] , v42 offset:17424
    s_set_vgpr_msb 0xc100
    v_dual_mov_b32 v240, v234 :: v_dual_mov_b32 v242, v233
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[208:211] , v42 offset:800
    ds_load_tr16_b128 v[212:215] , v42 offset:17440
    s_set_vgpr_msb 0xc100
    v_dual_mov_b32 v244, v232 :: v_dual_mov_b32 v246, v235
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[216:219] , v42 offset:816
    ds_load_tr16_b128 v[220:223] , v42 offset:17456
    s_set_vgpr_msb 0xc100
    v_dual_mov_b32 v248, v230 :: v_dual_mov_b32 v250, v231
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[224:227] , v42 offset:832
    ds_load_tr16_b128 v[228:231] , v42 offset:17472
    s_set_vgpr_msb 0xc141
    v_dual_mov_b32 v37 , v69 :: v_dual_mov_b32 v38 , v66
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[232:235] , v42 offset:848
    ds_load_tr16_b128 v[236:239] , v42 offset:17488
    s_set_vgpr_msb 0xc141
    v_dual_mov_b32 v39 , v68 :: v_dual_mov_b32 v40 , v67
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[240:243] , v42 offset:864
    ds_load_tr16_b128 v[244:247] , v42 offset:17504
    s_set_vgpr_msb 0xc140
    v_mov_b32_e32 v41 , v226
    v_add_f32_e32 v35 , v254, v1
    s_set_vgpr_msb 0x40c1
    ds_load_tr16_b128 v[248:251] , v42 offset:880
    ds_load_tr16_b128 v[252:255] , v42 offset:17520
    s_set_vgpr_msb 0xc100
    v_cvt_pk_bf16_f32 v237, v230, v231
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[4:7] , v42 offset:16640
    ds_load_tr16_b128 v[112:115] , v42 offset:352
    s_set_vgpr_msb 0xc100
    v_cvt_pk_bf16_f32 v236, v232, v235
    v_cvt_pk_bf16_f32 v235, v234, v233
    v_cvt_pk_bf16_f32 v234, v228, v229
    v_cvt_pk_bf16_f32 v233, v226, v227
    s_set_vgpr_msb 5
    v_cvt_pk_bf16_f32 v232, v68 , v69
    v_cvt_pk_bf16_f32 v231, v66 , v67
    s_set_vgpr_msb 0x500
    v_cvt_pk_bf16_f32 v230, v254, v1
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[0:3] , v42
    ds_load_tr16_b128 v[8:11] , v42 offset:16
    ds_load_tr16_b128 v[16:19] , v42 offset:32
    ds_load_tr16_b128 v[24:27] , v42 offset:48
    ds_load_tr16_b128 v[120:123] , v42 offset:368
    ds_load_tr16_b128 v[124:127] , v42 offset:17008
    ds_load_tr16_b128 v[12:15] , v42 offset:16656
    ds_load_tr16_b128 v[20:23] , v42 offset:16672
    ds_load_tr16_b128 v[28:31] , v42 offset:16688
    ds_load_tr16_b128 v[32:35] , v42 offset:64
    ds_load_tr16_b128 v[36:39] , v42 offset:16704
    s_set_vgpr_msb 0xc153
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[10:17] , v[40:47] , v[230:237], v[10:17]
    s_set_vgpr_msb 0x53c1
    ds_load_tr16_b128 v[116:119] , v42 offset:16992
    ds_load_tr16_b128 v[136:139] , v42 offset:528
    s_set_vgpr_msb 0xc141
    v_exp_f32_e32 v52 , v192
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[48:51] , v42 offset:96
    ds_load_tr16_b128 v[52:55] , v42 offset:16736
    s_set_vgpr_msb 0xc141
    v_exp_f32_e32 v53 , v193
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[56:59] , v42 offset:112
    s_set_vgpr_msb 0xc153
    s_wait_dscnt 0x5
    v_wmma_f32_16x16x32_bf16 v[2:9] , v[32:39] , v[230:237], v[2:9]
    s_set_vgpr_msb 0x53c1
    ds_load_tr16_b128 v[140:143] , v42 offset:17168
    ds_load_tr16_b128 v[144:147] , v42 offset:544
    s_set_vgpr_msb 0xc141
    v_exp_f32_e32 v54 , v190
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[60:63] , v42 offset:16752
    ds_load_tr16_b128 v[64:67] , v42 offset:256
    s_set_vgpr_msb 0xc141
    v_exp_f32_e32 v55 , v191
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[68:71] , v42 offset:16896
    s_set_vgpr_msb 0xc103
    v_wmma_f32_16x16x32_bf16 v[186:193], v[24:31] , v[230:237], v[186:193]
    s_set_vgpr_msb 0x3c1
    ds_load_tr16_b128 v[148:151] , v42 offset:17184
    ds_load_tr16_b128 v[156:159] , v42 offset:17200
    s_set_vgpr_msb 0xc141
    v_exp_f32_e32 v56 , v188
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[72:75] , v42 offset:272
    ds_load_tr16_b128 v[76:79] , v42 offset:16912
    s_set_vgpr_msb 0xc141
    v_exp_f32_e32 v57 , v189
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[80:83] , v42 offset:288
    s_set_vgpr_msb 0xc103
    v_wmma_f32_16x16x32_bf16 v[178:185], v[16:23] , v[230:237], v[178:185]
    s_set_vgpr_msb 0x3c1
    ds_load_tr16_b128 v[84:87] , v42 offset:16928
    s_set_vgpr_msb 0xc101
    v_exp_f32_e32 v254, v202
    s_set_vgpr_msb 0x1c1
    ds_load_tr16_b128 v[152:155] , v42 offset:560
    ds_load_tr16_b128 v[160:163] , v42 offset:576
    ds_load_tr16_b128 v[88:91] , v42 offset:304
    s_set_vgpr_msb 0xc105
    v_dual_add_f32 v247, v52 , v53 :: v_dual_add_f32 v249, v54 , v55
    s_set_vgpr_msb 0x503
    s_wait_dscnt 0x12
    v_wmma_f32_16x16x32_bf16 v[146:153], v[112:119] , v[230:237], v[146:153]
    s_set_vgpr_msb 0x3c1
    ds_load_tr16_b128 v[92:95] , v42 offset:16944
    s_set_vgpr_msb 0xc141
    v_exp_f32_e32 v43 , v203
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[96:99] , v42 offset:320
    ds_load_tr16_b128 v[100:103] , v42 offset:16960
    ds_load_tr16_b128 v[104:107] , v42 offset:336
    s_set_vgpr_msb 0xc141
    v_exp_f32_e32 v44 , v200
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[164:167] , v42 offset:17216
    ds_load_tr16_b128 v[168:171] , v42 offset:592
    s_set_vgpr_msb 0xc103
    v_wmma_f32_16x16x32_bf16 v[162:169], v[0:7] , v[230:237], v[162:169]
    s_set_vgpr_msb 0x3c1
    ds_load_tr16_b128 v[108:111] , v42 offset:16976
    s_set_vgpr_msb 0xc141
    v_exp_f32_e32 v45 , v201
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[128:131] , v42 offset:512
    ds_load_tr16_b128 v[132:135] , v42 offset:17152
    s_set_vgpr_msb 0xc141
    v_exp_f32_e32 v46 , v198
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[172:175] , v42 offset:17232
    ds_load_tr16_b128 v[176:179] , v42 offset:608
    s_set_vgpr_msb 0xc103
    v_wmma_f32_16x16x32_bf16 v[154:161], v[120:127] , v[230:237], v[154:161]
    s_set_vgpr_msb 0x341
    v_exp_f32_e32 v47 , v199
    v_exp_f32_e32 v48 , v196
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[180:183] , v42 offset:17248
    ds_load_tr16_b128 v[184:187] , v42 offset:624
    s_set_vgpr_msb 0xc103
    v_wmma_f32_16x16x32_bf16 v[170:177], v[8:15] , v[230:237], v[170:177]
    s_set_vgpr_msb 0x341
    v_exp_f32_e32 v49 , v197
    s_set_vgpr_msb 0x4104
    v_add_f32_e32 v1, v254, v43
    s_set_vgpr_msb 0x405
    v_add_f32_e32 v239, v44 , v45
    s_set_vgpr_msb 0x553
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[18:25] , v[48:55] , v[230:237], v[18:25]
    s_set_vgpr_msb 0x5305
    v_dual_add_f32 v241, v46 , v47 :: v_dual_add_f32 v243, v48 , v49
    s_set_vgpr_msb 0x500
    v_pk_add_f32 v[0:1], v[0:1], v[238:239]
    s_set_vgpr_msb 0x41
    v_exp_f32_e32 v50 , v194
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[188:191] , v42 offset:17264
    s_set_vgpr_msb 0xc100
    v_pk_add_f32 v[228:229], v[240:241], v[242:243]
    s_set_vgpr_msb 5
    v_add_f32_e32 v251, v56 , v57
    s_set_vgpr_msb 0x5c1
    ds_load_tr16_b128 v[192:195] , v42 offset:768
    s_set_vgpr_msb 0xc153
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[26:33] , v[56:63] , v[230:237], v[26:33]
    s_set_vgpr_msb 0x5300
    v_pk_add_f32 v[0:1], v[0:1], v[228:229]
    s_set_vgpr_msb 5
    v_pk_add_f32 v[228:229], v[38:39] , v[36:37]
    s_set_vgpr_msb 0x540
    v_mov_b32_e32 v37 , v227
    s_set_vgpr_msb 0x4005
    v_add_f32_e32 v245, v50 , v51
    s_set_vgpr_msb 0x503
    s_wait_dscnt 0x18
    v_wmma_f32_16x16x32_bf16 v[194:201], v[64:71] , v[230:237], v[194:201]
    s_set_vgpr_msb 0x300
    v_pk_add_f32 v[240:241], v[248:249], v[250:251]
    s_set_vgpr_msb 5
    v_pk_add_f32 v[226:227], v[40:41] , v[36:37]
    s_set_vgpr_msb 0x500
    v_pk_add_f32 v[238:239], v[244:245], v[246:247]
    v_pk_add_f32 v[226:227], v[228:229], v[226:227]
    s_set_vgpr_msb 3
    s_wait_dscnt 0x14
    v_wmma_f32_16x16x32_bf16 v[202:209], v[72:79] , v[230:237], v[202:209]
    s_set_vgpr_msb 0x300
    v_pk_add_f32 v[238:239], v[238:239], v[240:241]
    s_set_vgpr_msb 1
    v_add_f32_e32 v226, v35 , v226
    s_set_vgpr_msb 0x100
    v_pk_add_f32 v[0:1], v[0:1], v[238:239]
    s_set_vgpr_msb 3
    s_wait_dscnt 0x12
    v_wmma_f32_16x16x32_bf16 v[210:217], v[80:87] , v[230:237], v[210:217]
    s_set_vgpr_msb 0x300
    v_add_f32_e32 v226, v226, v227
    v_add_f32_e32 v0, v226, v0
    s_set_vgpr_msb 3
    s_wait_dscnt 0xe
    v_wmma_f32_16x16x32_bf16 v[218:225], v[88:95] , v[230:237], v[218:225]
    s_set_vgpr_msb 0x300
    v_add_f32_e32 v0, v0, v1
    v_permlane_xor_b32 v1, v0, 16, 32
    s_set_vgpr_msb 3
    s_wait_dscnt 0xc
    v_wmma_f32_16x16x32_bf16 v[130:137], v[96:103] , v[230:237], v[130:137]
    s_set_vgpr_msb 0x300
    v_add_f32_e32 v0, v0, v1
    s_set_vgpr_msb 1
    v_add_f32_e32 v1, v34 , v0
    s_set_vgpr_msb 0x103
    s_wait_dscnt 0x8
    v_wmma_f32_16x16x32_bf16 v[138:145], v[104:111] , v[230:237], v[138:145]
    s_wait_dscnt 0x6
    v_wmma_f32_16x16x32_bf16 v[98:105], v[128:135] , v[230:237], v[98:105]
    v_add_nc_u32_e32 v0, s36, v255
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[0:3] , v0
    ds_load_tr16_b128 v[4:7] , v0 offset:16640
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[106:113], v[136:143] , v[230:237], v[106:113]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[8:11] , v0 offset:16
    ds_load_tr16_b128 v[16:19] , v0 offset:32
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[114:121], v[144:151] , v[230:237], v[114:121]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[24:27] , v0 offset:48
    ds_load_tr16_b128 v[12:15] , v0 offset:16656
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[122:129], v[152:159] , v[230:237], v[122:129]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[20:23] , v0 offset:16672
    ds_load_tr16_b128 v[28:31] , v0 offset:16688
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[34:41], v[160:167] , v[230:237], v[34:41]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[32:35] , v0 offset:64
    ds_load_tr16_b128 v[36:39] , v0 offset:16704
    s_set_vgpr_msb 0xc003
    s_wait_dscnt 0xf
    v_wmma_f32_16x16x32_bf16 v[42:49], v[168:175] , v[230:237], v[42:49]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[40:43] , v0 offset:80
    ds_load_tr16_b128 v[44:47] , v0 offset:16720
    s_set_vgpr_msb 0xc003
    s_wait_dscnt 0xf
    v_wmma_f32_16x16x32_bf16 v[50:57], v[176:183] , v[230:237], v[50:57]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[48:51] , v0 offset:96
    ds_load_tr16_b128 v[52:55] , v0 offset:16736
    s_set_vgpr_msb 0xc003
    s_wait_dscnt 0xf
    v_wmma_f32_16x16x32_bf16 v[58:65], v[184:191] , v[230:237], v[58:65]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[56:59] , v0 offset:112
    ds_load_tr16_b128 v[60:63] , v0 offset:16752
    s_set_vgpr_msb 0xc003
    s_wait_dscnt 0x10
    v_wmma_f32_16x16x32_bf16 v[2:9], v[192:199] , v[230:237], v[2:9]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[64:67] , v0 offset:256
    ds_load_tr16_b128 v[68:71] , v0 offset:16896
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[10:17], v[200:207] , v[230:237], v[10:17]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[72:75] , v0 offset:272
    ds_load_tr16_b128 v[76:79] , v0 offset:16912
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[18:25], v[208:215] , v[230:237], v[18:25]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[80:83] , v0 offset:288
    ds_load_tr16_b128 v[84:87] , v0 offset:16928
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[26:33], v[216:223] , v[230:237], v[26:33]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[88:91] , v0 offset:304
    ds_load_tr16_b128 v[92:95] , v0 offset:16944
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[66:73], v[224:231] , v[230:237], v[66:73]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[96:99] , v0 offset:320
    ds_load_tr16_b128 v[100:103] , v0 offset:16960
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[74:81], v[232:239] , v[230:237], v[74:81]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[104:107] , v0 offset:336
    ds_load_tr16_b128 v[108:111] , v0 offset:16976
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[82:89], v[240:247] , v[230:237], v[82:89]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[112:115] , v0 offset:352
    ds_load_tr16_b128 v[116:119] , v0 offset:16992
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[90:97], v[248:255] , v[230:237], v[90:97]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[120:123] , v0 offset:368
    ds_load_tr16_b128 v[124:127] , v0 offset:17008
    ds_load_tr16_b128 v[132:135] , v0 offset:17152
    v_nop
    v_nop
    v_nop
    v_nop
    s_set_vgpr_msb 0xc005
    v_cvt_pk_bf16_f32 v233, v56 , v57
    v_cvt_pk_bf16_f32 v232, v54 , v55
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x5c0
    ds_load_tr16_b128 v[252:255] , v0 offset:17520
    s_set_vgpr_msb 0xc005
    v_cvt_pk_bf16_f32 v231, v52 , v53
    v_cvt_pk_bf16_f32 v230, v50 , v51
    s_set_vgpr_msb 0x5c0
    ds_load_tr16_b128 v[244:247] , v0 offset:17504
    ds_load_tr16_b128 v[248:251] , v0 offset:880
    s_set_vgpr_msb 0xc005
    v_cvt_pk_bf16_f32 v229, v48 , v49
    v_cvt_pk_bf16_f32 v228, v46 , v47
    s_set_vgpr_msb 0x5c0
    ds_load_tr16_b128 v[236:239] , v0 offset:17488
    ds_load_tr16_b128 v[240:243] , v0 offset:864
    s_set_vgpr_msb 0xc005
    v_cvt_pk_bf16_f32 v227, v44 , v45
    s_set_vgpr_msb 0x504
    v_cvt_pk_bf16_f32 v226, v254, v43
    s_set_vgpr_msb 0x4c0
    ds_load_tr16_b128 v[128:131] , v0 offset:512
    ds_load_tr16_b128 v[136:139] , v0 offset:528
    s_set_vgpr_msb 0xc003
    s_wait_dscnt 0x8
    v_wmma_f32_16x16x32_bf16 v[154:161], v[120:127] , v[226:233], v[154:161]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[144:147] , v0 offset:544
    ds_load_tr16_b128 v[152:155] , v0 offset:560
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[146:153], v[112:119] , v[226:233], v[146:153]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[140:143] , v0 offset:17168
    ds_load_tr16_b128 v[148:151] , v0 offset:17184
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[138:145], v[104:111] , v[226:233], v[138:145]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[156:159] , v0 offset:17200
    ds_load_tr16_b128 v[160:163] , v0 offset:576
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[130:137], v[96:103] , v[226:233], v[130:137]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[164:167] , v0 offset:17216
    ds_load_tr16_b128 v[168:171] , v0 offset:592
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[162:169], v[0:7] , v[226:233], v[162:169]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[172:175] , v0 offset:17232
    ds_load_tr16_b128 v[176:179] , v0 offset:608
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[170:177], v[8:15] , v[226:233], v[170:177]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[180:183] , v0 offset:17248
    ds_load_tr16_b128 v[184:187] , v0 offset:624
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[178:185], v[16:23] , v[226:233], v[178:185]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[188:191] , v0 offset:17264
    ds_load_tr16_b128 v[192:195] , v0 offset:768
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[186:193], v[24:31] , v[226:233], v[186:193]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[196:199] , v0 offset:17408
    ds_load_tr16_b128 v[200:203] , v0 offset:784
    s_set_vgpr_msb 0xc053
    v_wmma_f32_16x16x32_bf16 v[2:9] , v[32:39] , v[226:233], v[2:9]
    s_set_vgpr_msb 0x53c0
    ds_load_tr16_b128 v[204:207] , v0 offset:17424
    ds_load_tr16_b128 v[208:211] , v0 offset:800
    s_set_vgpr_msb 0xc053
    v_wmma_f32_16x16x32_bf16 v[10:17] , v[40:47] , v[226:233], v[10:17]
    s_set_vgpr_msb 0x53c0
    ds_load_tr16_b128 v[212:215] , v0 offset:17440
    ds_load_tr16_b128 v[216:219] , v0 offset:816
    s_set_vgpr_msb 0xc053
    v_wmma_f32_16x16x32_bf16 v[18:25] , v[48:55] , v[226:233], v[18:25]
    s_set_vgpr_msb 0x53c0
    ds_load_tr16_b128 v[220:223] , v0 offset:17456
    ds_load_tr16_b128 v[224:227] , v0 offset:832
    s_set_vgpr_msb 0xc053
    v_wmma_f32_16x16x32_bf16 v[26:33] , v[56:63] , v[226:233], v[26:33]
    s_set_vgpr_msb 0x53c0
    ds_load_tr16_b128 v[228:231] , v0 offset:17472
    ds_load_tr16_b128 v[232:235] , v0 offset:848
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[194:201], v[64:71] , v[226:233], v[194:201]
    v_wmma_f32_16x16x32_bf16 v[202:209], v[72:79] , v[226:233], v[202:209]
    v_wmma_f32_16x16x32_bf16 v[210:217], v[80:87] , v[226:233], v[210:217]
    v_wmma_f32_16x16x32_bf16 v[218:225], v[88:95] , v[226:233], v[218:225]
    s_wait_dscnt 0x19
    v_wmma_f32_16x16x32_bf16 v[98:105], v[128:135] , v[226:233], v[98:105]
    s_wait_dscnt 0x15
    v_wmma_f32_16x16x32_bf16 v[106:113], v[136:143] , v[226:233], v[106:113]
    s_wait_dscnt 0x14
    v_wmma_f32_16x16x32_bf16 v[114:121], v[144:151] , v[226:233], v[114:121]
    s_wait_dscnt 0x13
    v_wmma_f32_16x16x32_bf16 v[122:129], v[152:159] , v[226:233], v[122:129]
    s_wait_dscnt 0x11
    v_wmma_f32_16x16x32_bf16 v[34:41], v[160:167] , v[226:233], v[34:41]
    s_wait_dscnt 0xf
    v_wmma_f32_16x16x32_bf16 v[42:49], v[168:175] , v[226:233], v[42:49]
    s_wait_dscnt 0xd
    v_wmma_f32_16x16x32_bf16 v[50:57], v[176:183] , v[226:233], v[50:57]
    s_wait_dscnt 0xb
    v_wmma_f32_16x16x32_bf16 v[58:65], v[184:191] , v[226:233], v[58:65]
    s_wait_dscnt 0x9
    v_wmma_f32_16x16x32_bf16 v[2:9], v[192:199] , v[226:233], v[2:9]
    s_wait_dscnt 0x7
    v_wmma_f32_16x16x32_bf16 v[10:17], v[200:207] , v[226:233], v[10:17]
    s_wait_dscnt 0x5
    v_wmma_f32_16x16x32_bf16 v[18:25], v[208:215] , v[226:233], v[18:25]
    s_wait_dscnt 0x3
    v_wmma_f32_16x16x32_bf16 v[26:33], v[216:223] , v[226:233], v[26:33]
    s_wait_dscnt 0x1
    v_wmma_f32_16x16x32_bf16 v[66:73], v[224:231] , v[226:233], v[66:73]
    s_wait_dscnt 0x0
    v_wmma_f32_16x16x32_bf16 v[74:81], v[232:239] , v[226:233], v[74:81]
    v_wmma_f32_16x16x32_bf16 v[82:89], v[240:247] , v[226:233], v[82:89]
    v_wmma_f32_16x16x32_bf16 v[90:97], v[248:255] , v[226:233], v[90:97]
    s_set_vgpr_msb 0x300
    s_cmp_eq_u64 s[42:43], 0
    s_cbranch_scc1 19
    s_wait_alu depctr_vm_vsrc(0)
    s_set_vgpr_msb 4
    v_or_b32_e32 v0, s66, v204
    s_mov_b32 s0, 0
    s_lshl_b32 s1, s33, 27
    s_bfe_u32 s2, s33, 0x190005
    s_mov_b32 s3, s0
    s_set_vgpr_msb 0x400
    v_lshlrev_b32_e32 v0, 2, v0
    s_or_b64 s[0:1], s[42:43], s[0:1]
    s_wait_alu depctr_va_vdst(0)
    buffer_load_b32 v0, v0, s[0:3], null offen
    s_wait_loadcnt 0x0
    v_mul_f32_e32 v0, 0x3fb8aa3b, v0
    s_branch 3
    s_wait_alu depctr_vm_vsrc(0)
    v_mov_b32_e32 v0, 0xff800000
    v_nop
    v_max_num_f32_e32 v226, v0, v0
    v_dual_max_num_f32 v227, v252, v252 :: v_dual_lshlrev_b32 v228, 7, v253
    s_mov_b32 s67, 0
    s_add_nc_u64 s[0:1], s[44:45], s[46:47]
    s_mul_u64 s[2:3], s[66:67], s[34:35]
    v_max_num_f32_e32 v226, v227, v226
    s_set_vgpr_msb 0x50
    v_add3_u32 v1 , s85, v228, v1
    s_lshl_b64 s[2:3], s[2:3], 1
    s_wait_tensorcnt 0x0
    s_add_nc_u64 s[86:87], s[2:3], s[0:1]
    s_set_vgpr_msb 0x5000
    v_sub_f32_e32 v227, v252, v226
    s_wait_alu depctr_vm_vsrc(0)
    v_sub_f32_e32 v0, v0, v226
    s_and_b32 s0, s87, 0x1ffffff
    s_wait_dscnt 0x0
    s_or_b32 s87, s0, 0x80000000
    v_exp_f32_e32 v226, v227
    s_sub_co_u32 s0, s33, s66
    v_exp_f32_e32 v0, v0
    s_max_i32 s3, s0, 0
    s_barrier_signal -1
    s_barrier_wait 0xffff
    s_movk_i32 s4, 0x200
    s_lshr_b32 s1, s3, 16
    s_sub_co_u32 s2, s4, s67
    s_max_i32 s2, s2, 0
    v_nop
    v_fmac_f32_e32 v0, v1, v226
    s_lshr_b64 s[62:63], s[2:3], 16
    s_mov_b32 s84, 1
    s_mov_b32 s64, 16
    s_mov_b32 s60, 0x10000
    v_div_scale_f32 v1, null, v0, v0, v226
    v_div_scale_f32 v227, vcc_lo, v226, v0, v226
    v_cmp_lt_f32_e64 s0, 0, v0
    s_and_b32 s66, s35, 0xffff
    s_mov_b32 s65, s34
    v_rcp_f32_e32 v228, v1
    s_lshl_b32 s61, s2, 16
    s_or_b32 s63, s1, 0x2080000
    v_nop
    v_fma_f32 v229, -v1, v228, 1.0
    v_fmac_f32_e32 v228, v229, v228
    v_mul_f32_e32 v229, v227, v228
    v_fma_f32 v230, -v1, v229, v227
    v_fmac_f32_e32 v229, v230, v228
    v_fma_f32 v1, -v1, v229, v227
    v_div_fmas_f32 v1, v1, v228, v229
    v_div_fixup_f32 v0, v1, v0, v226
    v_cndmask_b32_e64 v0, 0, v0, s0
    v_pk_mul_f32 v[176:177], v[176:177], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[174:175], v[174:175], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[172:173], v[172:173], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[170:171], v[170:171], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[168:169], v[168:169], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[166:167], v[166:167], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[164:165], v[164:165], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[162:163], v[162:163], v[0:1] op_sel_hi:[1,0]
    s_set_vgpr_msb 64
    v_pk_mul_f32 v[38:39] , v[6:7], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[40:41] , v[4:5], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[44:45] , v[16:17], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[46:47] , v[14:15], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[48:49] , v[12:13], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[50:51] , v[10:11], v[0:1] op_sel_hi:[1,0]
    s_set_vgpr_msb 0x4000
    v_cvt_pk_bf16_f32 v7, v176, v177
    v_cvt_pk_bf16_f32 v6, v174, v175
    v_cvt_pk_bf16_f32 v5, v172, v173
    v_cvt_pk_bf16_f32 v4, v170, v171
    v_pk_mul_f32 v[184:185], v[184:185], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[182:183], v[182:183], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[180:181], v[180:181], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[178:179], v[178:179], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[192:193], v[192:193], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[190:191], v[190:191], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[188:189], v[188:189], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[186:187], v[186:187], v[0:1] op_sel_hi:[1,0]
    s_set_vgpr_msb 1
    v_pk_mul_f32 v[226:227], v[8:9] , v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[228:229], v[6:7] , v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[230:231], v[4:5] , v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[232:233], v[2:3] , v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[234:235], v[16:17] , v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[236:237], v[14:15] , v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[238:239], v[12:13] , v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[240:241], v[10:11] , v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[242:243], v[24:25] , v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[244:245], v[22:23] , v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[246:247], v[20:21] , v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[248:249], v[18:19] , v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[250:251], v[32:33] , v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[252:253], v[30:31] , v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[254:255], v[28:29] , v[0:1] op_sel_hi:[1,0]
    s_set_vgpr_msb 0x141
    v_pk_mul_f32 v[2:3] , v[26:27] , v[0:1] op_sel_hi:[1,0]
    s_set_vgpr_msb 0x4100
    v_pk_mul_f32 v[200:201], v[200:201], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[198:199], v[198:199], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[196:197], v[196:197], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[194:195], v[194:195], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[208:209], v[208:209], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[206:207], v[206:207], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[204:205], v[204:205], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[202:203], v[202:203], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[216:217], v[216:217], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[214:215], v[214:215], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[212:213], v[212:213], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[210:211], v[210:211], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[224:225], v[224:225], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[222:223], v[222:223], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[220:221], v[220:221], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[218:219], v[218:219], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[136:137], v[136:137], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[134:135], v[134:135], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[132:133], v[132:133], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[130:131], v[130:131], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[144:145], v[144:145], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[142:143], v[142:143], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[140:141], v[140:141], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[138:139], v[138:139], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[152:153], v[152:153], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[150:151], v[150:151], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[148:149], v[148:149], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[146:147], v[146:147], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[160:161], v[160:161], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[158:159], v[158:159], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[156:157], v[156:157], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[154:155], v[154:155], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[104:105], v[104:105], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[102:103], v[102:103], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[100:101], v[100:101], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[98:99], v[98:99], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[112:113], v[112:113], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[110:111], v[110:111], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[108:109], v[108:109], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[106:107], v[106:107], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[120:121], v[120:121], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[118:119], v[118:119], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[116:117], v[116:117], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[114:115], v[114:115], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[128:129], v[128:129], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[126:127], v[126:127], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[124:125], v[124:125], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[122:123], v[122:123], v[0:1] op_sel_hi:[1,0]
    s_set_vgpr_msb 64
    v_pk_mul_f32 v[4:5] , v[40:41], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[6:7] , v[38:39], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[8:9] , v[36:37], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[10:11] , v[34:35], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[12:13] , v[48:49], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[14:15] , v[46:47], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[16:17] , v[44:45], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[18:19] , v[42:43], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[20:21] , v[56:57], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[22:23] , v[54:55], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[24:25] , v[52:53], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[26:27] , v[50:51], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[28:29] , v[64:65], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[30:31] , v[62:63], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[32:33] , v[60:61], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[34:35] , v[58:59], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[36:37] , v[8:9], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[42:43] , v[2:3], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[52:53] , v[24:25], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[54:55] , v[22:23], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[56:57] , v[20:21], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[58:59] , v[18:19], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[60:61] , v[32:33], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[62:63] , v[30:31], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[64:65] , v[28:29], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[66:67] , v[26:27], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[68:69] , v[72:73], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[70:71] , v[70:71], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[72:73] , v[68:69], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[74:75] , v[66:67], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[76:77] , v[80:81], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[78:79] , v[78:79], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[80:81] , v[76:77], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[82:83] , v[74:75], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[84:85] , v[88:89], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[86:87] , v[86:87], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[88:89] , v[84:85], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[90:91] , v[82:83], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[92:93] , v[96:97], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[94:95] , v[94:95], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[96:97] , v[92:93], v[0:1] op_sel_hi:[1,0]
    v_pk_mul_f32 v[98:99] , v[90:91], v[0:1] op_sel_hi:[1,0]
    s_set_vgpr_msb 0x4000
    v_cvt_pk_bf16_f32 v3, v168, v169
    v_cvt_pk_bf16_f32 v2, v166, v167
    v_cvt_pk_bf16_f32 v1, v164, v165
    v_cvt_pk_bf16_f32 v0, v162, v163
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 1
    ds_store_b128 v1 , v[4:7] offset:16
    s_wait_alu depctr_vm_vsrc(0)
    s_set_vgpr_msb 0x105
    v_cvt_pk_bf16_f32 v7, v44 , v45
    v_cvt_pk_bf16_f32 v6, v46 , v47
    v_cvt_pk_bf16_f32 v5, v48 , v49
    v_cvt_pk_bf16_f32 v4, v50 , v51
    s_set_vgpr_msb 0x500
    v_cvt_pk_bf16_f32 v11, v184, v185
    v_cvt_pk_bf16_f32 v10, v182, v183
    v_cvt_pk_bf16_f32 v9, v180, v181
    v_cvt_pk_bf16_f32 v8, v178, v179
    v_cvt_pk_bf16_f32 v15, v192, v193
    v_cvt_pk_bf16_f32 v14, v190, v191
    v_cvt_pk_bf16_f32 v13, v188, v189
    v_cvt_pk_bf16_f32 v12, v186, v187
    v_cvt_pk_bf16_f32 v23, v234, v235
    v_cvt_pk_bf16_f32 v22, v236, v237
    v_cvt_pk_bf16_f32 v21, v238, v239
    v_cvt_pk_bf16_f32 v20, v240, v241
    s_set_vgpr_msb 1
    ds_store_b128 v1 , v[0:3]
    s_wait_alu depctr_vm_vsrc(0)
    s_set_vgpr_msb 0x105
    v_cvt_pk_bf16_f32 v3, v60 , v61
    v_cvt_pk_bf16_f32 v2, v62 , v63
    v_cvt_pk_bf16_f32 v1, v64 , v65
    v_cvt_pk_bf16_f32 v0, v66 , v67
    s_wait_alu depctr_va_vdst(14)
    s_set_vgpr_msb 0x501
    ds_store_b128 v1 , v[4:7] offset:784
    s_wait_alu depctr_vm_vsrc(0)
    s_set_vgpr_msb 0x105
    v_cvt_pk_bf16_f32 v7, v76 , v77
    v_cvt_pk_bf16_f32 v6, v78 , v79
    v_cvt_pk_bf16_f32 v5, v80 , v81
    v_cvt_pk_bf16_f32 v4, v82 , v83
    s_set_vgpr_msb 0x500
    v_cvt_pk_bf16_f32 v19, v226, v227
    v_cvt_pk_bf16_f32 v18, v228, v229
    v_cvt_pk_bf16_f32 v17, v230, v231
    v_cvt_pk_bf16_f32 v16, v232, v233
    v_cvt_pk_bf16_f32 v27, v242, v243
    v_cvt_pk_bf16_f32 v26, v244, v245
    v_cvt_pk_bf16_f32 v25, v246, v247
    v_cvt_pk_bf16_f32 v24, v248, v249
    v_cvt_pk_bf16_f32 v31, v250, v251
    v_cvt_pk_bf16_f32 v30, v252, v253
    v_cvt_pk_bf16_f32 v29, v254, v255
    s_set_vgpr_msb 5
    v_cvt_pk_bf16_f32 v28, v2 , v3
    s_set_vgpr_msb 0x500
    v_cvt_pk_bf16_f32 v35, v200, v201
    v_cvt_pk_bf16_f32 v34, v198, v199
    v_cvt_pk_bf16_f32 v33, v196, v197
    v_cvt_pk_bf16_f32 v32, v194, v195
    v_cvt_pk_bf16_f32 v39, v208, v209
    v_cvt_pk_bf16_f32 v38, v206, v207
    v_cvt_pk_bf16_f32 v37, v204, v205
    v_cvt_pk_bf16_f32 v36, v202, v203
    v_cvt_pk_bf16_f32 v43, v216, v217
    v_cvt_pk_bf16_f32 v42, v214, v215
    v_cvt_pk_bf16_f32 v41, v212, v213
    v_cvt_pk_bf16_f32 v40, v210, v211
    v_cvt_pk_bf16_f32 v47, v224, v225
    v_cvt_pk_bf16_f32 v46, v222, v223
    v_cvt_pk_bf16_f32 v45, v220, v221
    v_cvt_pk_bf16_f32 v44, v218, v219
    v_cvt_pk_bf16_f32 v51, v136, v137
    v_cvt_pk_bf16_f32 v50, v134, v135
    v_cvt_pk_bf16_f32 v49, v132, v133
    v_cvt_pk_bf16_f32 v48, v130, v131
    v_cvt_pk_bf16_f32 v55, v144, v145
    v_cvt_pk_bf16_f32 v54, v142, v143
    v_cvt_pk_bf16_f32 v53, v140, v141
    v_cvt_pk_bf16_f32 v52, v138, v139
    v_cvt_pk_bf16_f32 v59, v152, v153
    v_cvt_pk_bf16_f32 v58, v150, v151
    v_cvt_pk_bf16_f32 v57, v148, v149
    v_cvt_pk_bf16_f32 v56, v146, v147
    v_cvt_pk_bf16_f32 v63, v160, v161
    v_cvt_pk_bf16_f32 v62, v158, v159
    v_cvt_pk_bf16_f32 v61, v156, v157
    v_cvt_pk_bf16_f32 v60, v154, v155
    v_cvt_pk_bf16_f32 v67, v104, v105
    v_cvt_pk_bf16_f32 v66, v102, v103
    v_cvt_pk_bf16_f32 v65, v100, v101
    v_cvt_pk_bf16_f32 v64, v98, v99
    v_cvt_pk_bf16_f32 v71, v112, v113
    v_cvt_pk_bf16_f32 v70, v110, v111
    v_cvt_pk_bf16_f32 v69, v108, v109
    v_cvt_pk_bf16_f32 v68, v106, v107
    v_cvt_pk_bf16_f32 v75, v120, v121
    v_cvt_pk_bf16_f32 v74, v118, v119
    v_cvt_pk_bf16_f32 v73, v116, v117
    v_cvt_pk_bf16_f32 v72, v114, v115
    v_cvt_pk_bf16_f32 v79, v128, v129
    v_cvt_pk_bf16_f32 v78, v126, v127
    v_cvt_pk_bf16_f32 v77, v124, v125
    v_cvt_pk_bf16_f32 v76, v122, v123
    s_set_vgpr_msb 5
    v_cvt_pk_bf16_f32 v83, v4 , v5
    v_cvt_pk_bf16_f32 v82, v6 , v7
    v_cvt_pk_bf16_f32 v81, v8 , v9
    v_cvt_pk_bf16_f32 v80, v10 , v11
    v_cvt_pk_bf16_f32 v87, v12 , v13
    v_cvt_pk_bf16_f32 v86, v14 , v15
    v_cvt_pk_bf16_f32 v85, v16 , v17
    v_cvt_pk_bf16_f32 v84, v18 , v19
    v_cvt_pk_bf16_f32 v91, v20 , v21
    v_cvt_pk_bf16_f32 v90, v22 , v23
    v_cvt_pk_bf16_f32 v89, v24 , v25
    v_cvt_pk_bf16_f32 v88, v26 , v27
    v_cvt_pk_bf16_f32 v95, v28 , v29
    v_cvt_pk_bf16_f32 v94, v30 , v31
    v_cvt_pk_bf16_f32 v93, v32 , v33
    v_cvt_pk_bf16_f32 v92, v34 , v35
    v_cvt_pk_bf16_f32 v99, v36 , v37
    v_cvt_pk_bf16_f32 v98, v38 , v39
    v_cvt_pk_bf16_f32 v97, v40 , v41
    v_cvt_pk_bf16_f32 v96, v42 , v43
    s_wait_alu depctr_va_vdst(14)
    s_set_vgpr_msb 0x501
    ds_store_b128 v1 , v[8:11] offset:32
    ds_store_b128 v1 , v[20:23] offset:80
    s_wait_alu depctr_vm_vsrc(1)
    s_set_vgpr_msb 0x105
    v_cvt_pk_bf16_f32 v11, v52 , v53
    v_cvt_pk_bf16_f32 v10, v54 , v55
    v_cvt_pk_bf16_f32 v9, v56 , v57
    v_cvt_pk_bf16_f32 v8, v58 , v59
    s_wait_alu depctr_vm_vsrc(0)
    v_cvt_pk_bf16_f32 v23, v68 , v69
    v_cvt_pk_bf16_f32 v22, v70 , v71
    v_cvt_pk_bf16_f32 v21, v72 , v73
    v_cvt_pk_bf16_f32 v20, v74 , v75
    s_set_vgpr_msb 0x501
    ds_store_b128 v1 , v[12:15] offset:48
    s_wait_alu depctr_vm_vsrc(0)
    s_set_vgpr_msb 0x105
    v_cvt_pk_bf16_f32 v15, v84 , v85
    v_cvt_pk_bf16_f32 v14, v86 , v87
    v_cvt_pk_bf16_f32 v13, v88 , v89
    v_cvt_pk_bf16_f32 v12, v90 , v91
    s_set_vgpr_msb 0x501
    ds_store_b128 v1 , v[4:7] offset:848
    s_wait_alu depctr_vm_vsrc(0)
    s_set_vgpr_msb 0x105
    v_cvt_pk_bf16_f32 v5, v92 , v93
    s_set_vgpr_msb 0x501
    ds_store_b128 v1 , v[0:3] offset:816
    s_set_vgpr_msb 0x105
    v_cvt_pk_bf16_f32 v4, v94 , v95
    s_wait_alu depctr_vm_vsrc(0)
    v_cvt_pk_bf16_f32 v3, v96 , v97
    v_cvt_pk_bf16_f32 v2, v98 , v99
    s_set_vgpr_msb 0x501
    ds_store_b128 v1 , v[36:39] offset:272
    ds_store_b128 v1 , v[52:55] offset:336
    ds_store_b128 v1 , v[28:31] offset:112
    ds_store_b128 v1 , v[76:79] offset:560
    ds_store_b128 v1 , v[80:83] offset:576
    ds_store_b128 v1 , v[44:47] offset:304
    ds_store_b128 v1 , v[32:35] offset:256
    ds_store_b128 v1 , v[64:67] offset:512
    s_wait_alu depctr_va_vdst(14)
    ds_store_b128 v1 , v[88:91] offset:608
    ds_store_b128 v1 , v[48:51] offset:320
    ds_store_b128 v1 , v[92:95] offset:624
    ds_store_b128 v1 , v[72:75] offset:544
    ds_store_b128 v1 , v[96:99] offset:768
    ds_store_b128 v1 , v[56:59] offset:352
    ds_store_b128 v1 , v[84:87] offset:592
    ds_store_b128 v1 , v[16:19] offset:64
    ds_store_b128 v1 , v[24:27] offset:96
    ds_store_b128 v1 , v[40:43] offset:288
    ds_store_b128 v1 , v[60:63] offset:368
    s_wait_alu depctr_va_vdst(8)
    ds_store_b128 v1 , v[20:23] offset:832
    ds_store_b128 v1 , v[68:71] offset:528
    ds_store_b128 v1 , v[8:11] offset:800
    s_wait_alu depctr_va_vdst(4)
    ds_store_b128 v1 , v[12:15] offset:864
    s_wait_alu depctr_va_vdst(0)
    ds_store_b128 v1 , v[2:5] offset:880
    s_wait_dscnt 0x0
    tensor_store_from_lds s[84:87], s[60:67] scope:SCOPE_DEV
    s_wait_tensorcnt 0x0
    s_endpgm
    s_set_vgpr_msb 1
    v_readlane_b32 s38, v0 , 0
    s_cmp_gt_i32 s36, 0
    s_cselect_b32 s16, s16, s38
    s_cmp_gt_i32 s36, 1
    s_cselect_b32 s17, s17, s38
    s_cmp_gt_i32 s36, 2
    s_cselect_b32 s18, s18, s38
    s_cmp_gt_i32 s36, 3
    s_cselect_b32 s19, s19, s38
    s_cmp_gt_i32 s36, 4
    s_cselect_b32 s20, s20, s38
    s_cmp_gt_i32 s36, 5
    s_cselect_b32 s21, s21, s38
    s_cmp_gt_i32 s36, 6
    s_cselect_b32 s22, s22, s38
    s_cmp_gt_i32 s36, 7
    s_cselect_b32 s23, s23, s38
    s_cmp_gt_i32 s36, 8
    s_cselect_b32 s24, s24, s38
    s_cmp_gt_i32 s36, 9
    s_cselect_b32 s25, s25, s38
    s_cmp_gt_i32 s36, 10
    s_cselect_b32 s26, s26, s38
    s_cmp_gt_i32 s36, 11
    s_cselect_b32 s27, s27, s38
    s_cmp_gt_i32 s36, 12
    s_cselect_b32 s28, s28, s38
    s_cmp_gt_i32 s36, 13
    s_cselect_b32 s29, s29, s38
    s_cmp_gt_i32 s36, 14
    s_cselect_b32 s30, s30, s38
    s_cmp_gt_i32 s36, 15
    s_cselect_b32 s31, s31, s38
    s_set_vgpr_msb 0x100
    s_branch -8489
    s_cmp_lt_i32 s84, 1
    s_mov_b64 s[72:73], s[94:95]
    s_cselect_b32 s18, -1, 0
    s_xor_b32 s20, s16, -1
    s_mov_b64 s[16:17], s[90:91]
    s_or_b32 s18, s20, s18
    s_and_b32 vcc_lo, exec_lo, s18
    s_cbranch_vccnz 19
    s_mov_b32 s20, s89
    s_mov_b32 s18, 0
    s_set_vgpr_msb 64
    v_writelane_b32 v0 , s20, 0
    s_sub_co_u32 s18, s89, s18
    s_mov_b32 s94, s92
    s_and_b32 s16, s41, 0x1ffffff
    s_max_i32 s97, s18, 0
    s_lshr_b32 s18, s97, 16
    s_mov_b32 s90, s40
    s_or_b32 s39, s16, 0x80000000
    s_mov_b64 s[16:17], s[40:41]
    s_mov_b64 s[72:73], s[94:95]
    s_or_b32 s71, s18, 0x2000000
    s_set_vgpr_msb 0x4000
    s_set_vgpr_msb 1
    v_readlane_b32 s20, v0 , 0
    s_cmp_gt_i32 s19, 0
    s_mov_b32 s18, s90
    s_mov_b64 s[90:91], s[16:17]
    s_cselect_b32 s0, s0, s20
    s_cmp_gt_i32 s19, 1
    s_cselect_b32 s1, s1, s20
    s_cmp_gt_i32 s19, 2
    s_cselect_b32 s2, s2, s20
    s_cmp_gt_i32 s19, 3
    s_cselect_b32 s3, s3, s20
    s_cmp_gt_i32 s19, 4
    s_cselect_b32 s4, s4, s20
    s_cmp_gt_i32 s19, 5
    s_cselect_b32 s5, s5, s20
    s_cmp_gt_i32 s19, 6
    s_cselect_b32 s6, s6, s20
    s_cmp_gt_i32 s19, 7
    s_cselect_b32 s7, s7, s20
    s_cmp_gt_i32 s19, 8
    s_cselect_b32 s8, s8, s20
    s_cmp_gt_i32 s19, 9
    s_cselect_b32 s9, s9, s20
    s_cmp_gt_i32 s19, 10
    s_cselect_b32 s10, s10, s20
    s_cmp_gt_i32 s19, 11
    s_cselect_b32 s11, s11, s20
    s_cmp_gt_i32 s19, 12
    s_cselect_b32 s12, s12, s20
    s_cmp_gt_i32 s19, 13
    s_cselect_b32 s13, s13, s20
    s_cmp_gt_i32 s19, 14
    s_cselect_b32 s14, s14, s20
    s_cmp_gt_i32 s19, 15
    s_cselect_b32 s15, s15, s20
    s_set_vgpr_msb 0x100
    s_branch -8502
    s_cmp_lt_i32 s84, 1
    s_mov_b64 s[16:17], s[72:73]
    s_cselect_b32 s22, -1, 0
    s_xor_b32 s21, s21, -1
    s_or_b32 s21, s21, s22
    s_and_b32 vcc_lo, exec_lo, s21
    s_cbranch_vccnz 22
    s_and_b32 s17, s41, 0x1ffffff
    s_mov_b32 s16, 0
    s_or_b32 s39, s17, 0x80000000
    s_mov_b32 s17, s89
    s_sub_co_u32 s21, s89, s16
    s_set_vgpr_msb 64
    v_writelane_b32 v0 , s17, 0
    s_mov_b32 s94, s92
    s_max_i32 s97, s21, 0
    s_lshr_b32 s21, s97, 16
    s_mov_b32 s72, s92
    s_and_b32 s30, s95, 0xffff
    s_mov_b32 s18, s40
    s_mov_b64 s[90:91], s[40:41]
    s_mov_b64 s[16:17], s[94:95]
    s_or_b32 s71, s21, 0x2000000
    s_set_vgpr_msb 0x4000
    s_set_vgpr_msb 1
    v_readlane_b32 s21, v0 , 0
    s_cmp_gt_i32 s19, 0
    s_mov_b32 s29, s72
    s_mov_b64 s[72:73], s[16:17]
    s_cselect_b32 s0, s0, s21
    s_cmp_gt_i32 s19, 1
    s_cselect_b32 s1, s1, s21
    s_cmp_gt_i32 s19, 2
    s_cselect_b32 s2, s2, s21
    s_cmp_gt_i32 s19, 3
    s_cselect_b32 s3, s3, s21
    s_cmp_gt_i32 s19, 4
    s_cselect_b32 s4, s4, s21
    s_cmp_gt_i32 s19, 5
    s_cselect_b32 s5, s5, s21
    s_cmp_gt_i32 s19, 6
    s_cselect_b32 s6, s6, s21
    s_cmp_gt_i32 s19, 7
    s_cselect_b32 s7, s7, s21
    s_cmp_gt_i32 s19, 8
    s_cselect_b32 s8, s8, s21
    s_cmp_gt_i32 s19, 9
    s_cselect_b32 s9, s9, s21
    s_cmp_gt_i32 s19, 10
    s_cselect_b32 s10, s10, s21
    s_cmp_gt_i32 s19, 11
    s_cselect_b32 s11, s11, s21
    s_cmp_gt_i32 s19, 12
    s_cselect_b32 s12, s12, s21
    s_cmp_gt_i32 s19, 13
    s_cselect_b32 s13, s13, s21
    s_cmp_gt_i32 s19, 14
    s_cselect_b32 s14, s14, s21
    s_cmp_gt_i32 s19, 15
    s_cselect_b32 s15, s15, s21
    s_set_vgpr_msb 0x100
    s_branch -8434
    s_wait_alu depctr_vm_vsrc(0)
    v_lshrrev_b32_e32 v2, 1, v0
    s_add_co_i32 s3, s78, 48
    s_or_b32 s1, s78, 16
    s_xor_b32 s2, s78, 32
    s_and_b32 s3, s3, 48
    v_and_b32_e32 v2, 8, v2
    v_sub_nc_u32_e32 v2, s76, v2
    v_xad_u32 v2, s0, -1, v2
    v_subrev_nc_u32_e32 v3, s78, v2
    v_subrev_nc_u32_e32 v4, s1, v2
    v_subrev_nc_u32_e32 v5, s2, v2
    v_subrev_nc_u32_e32 v2, s3, v2
    v_cmp_lt_i32_e32 vcc_lo, -1, v3
    v_cmp_lt_i32_e64 s0, 0, v3
    v_cmp_lt_i32_e64 s1, 1, v3
    v_cmp_lt_i32_e64 s2, 2, v3
    v_cmp_lt_i32_e64 s3, 3, v3
    v_cmp_lt_i32_e64 s4, 4, v3
    v_cmp_lt_i32_e64 s5, 5, v3
    v_cmp_lt_i32_e64 s6, 6, v3
    v_cmp_lt_i32_e64 s7, -1, v4
    v_cmp_lt_i32_e64 s8, 0, v4
    v_cmp_lt_i32_e64 s9, 1, v4
    v_cmp_lt_i32_e64 s10, 2, v4
    v_cmp_lt_i32_e64 s11, 3, v4
    v_cmp_lt_i32_e64 s12, 4, v4
    v_cmp_lt_i32_e64 s13, 5, v4
    v_cmp_lt_i32_e64 s14, 6, v4
    v_cmp_lt_i32_e64 s15, -1, v5
    v_cmp_lt_i32_e64 s16, 0, v5
    v_cmp_lt_i32_e64 s17, 1, v5
    v_cmp_lt_i32_e64 s18, 2, v5
    v_cmp_lt_i32_e64 s19, 3, v5
    v_cmp_lt_i32_e64 s20, 4, v5
    v_cmp_lt_i32_e64 s21, 5, v5
    v_cmp_lt_i32_e64 s22, 6, v5
    v_cmp_lt_i32_e64 s23, -1, v2
    v_cmp_lt_i32_e64 s24, 0, v2
    v_cmp_lt_i32_e64 s25, 1, v2
    v_cmp_lt_i32_e64 s26, 2, v2
    v_cmp_lt_i32_e64 s27, 3, v2
    v_cmp_lt_i32_e64 s28, 4, v2
    v_cmp_lt_i32_e64 s29, 5, v2
    v_cmp_lt_i32_e64 s30, 6, v2
    v_cndmask_b32_e32 v18, 0xff800000, v18, vcc_lo
    v_cndmask_b32_e64 v19, 0xff800000, v19, s0
    v_cndmask_b32_e64 v20, 0xff800000, v20, s1
    v_cndmask_b32_e64 v21, 0xff800000, v21, s2
    v_cndmask_b32_e64 v22, 0xff800000, v22, s3
    v_cndmask_b32_e64 v23, 0xff800000, v23, s4
    v_cndmask_b32_e64 v24, 0xff800000, v24, s5
    v_cndmask_b32_e64 v25, 0xff800000, v25, s6
    v_cndmask_b32_e64 v26, 0xff800000, v26, s7
    v_cndmask_b32_e64 v27, 0xff800000, v27, s8
    v_cndmask_b32_e64 v28, 0xff800000, v28, s9
    v_cndmask_b32_e64 v29, 0xff800000, v29, s10
    v_cndmask_b32_e64 v30, 0xff800000, v30, s11
    v_cndmask_b32_e64 v31, 0xff800000, v31, s12
    v_cndmask_b32_e64 v32, 0xff800000, v32, s13
    v_cndmask_b32_e64 v33, 0xff800000, v33, s14
    v_cndmask_b32_e64 v34, 0xff800000, v34, s15
    v_cndmask_b32_e64 v35, 0xff800000, v35, s16
    v_cndmask_b32_e64 v36, 0xff800000, v36, s17
    v_cndmask_b32_e64 v37, 0xff800000, v37, s18
    v_cndmask_b32_e64 v38, 0xff800000, v38, s19
    v_cndmask_b32_e64 v39, 0xff800000, v39, s20
    v_cndmask_b32_e64 v40, 0xff800000, v40, s21
    v_cndmask_b32_e64 v41, 0xff800000, v41, s22
    v_cndmask_b32_e64 v42, 0xff800000, v42, s23
    v_cndmask_b32_e64 v43, 0xff800000, v43, s24
    v_cndmask_b32_e64 v44, 0xff800000, v44, s25
    v_cndmask_b32_e64 v45, 0xff800000, v45, s26
    v_cndmask_b32_e64 v46, 0xff800000, v46, s27
    v_cndmask_b32_e64 v47, 0xff800000, v47, s28
    v_cndmask_b32_e64 v48, 0xff800000, v48, s29
    v_cndmask_b32_e64 v49, 0xff800000, v49, s30
    s_branch -8074
    s_cmp_lt_i32 s84, 1
    s_cselect_b32 s3, -1, 0
    s_xor_b32 s2, s2, -1
    s_or_b32 s2, s3, s2
    s_and_b32 vcc_lo, exec_lo, s2
    s_cbranch_vccnz 11
    s_mov_b32 s2, s89
    s_mov_b32 s93, s95
    s_set_vgpr_msb 64
    v_writelane_b32 v0 , s2, 0
    s_mov_b64 s[90:91], s[40:41]
    s_mov_b64 s[72:73], s[92:93]
    s_mov_b32 s2, 0
    s_sub_co_u32 s2, s89, s2
    s_max_i32 s97, s2, 0
    s_set_vgpr_msb 0x4000
    s_set_vgpr_msb 1
    v_readlane_b32 s2, v0 , 0
    s_cmp_gt_i32 s1, 0
    s_cselect_b32 s48, s48, s2
    s_cmp_gt_i32 s1, 1
    s_cselect_b32 s49, s49, s2
    s_cmp_gt_i32 s1, 2
    s_cselect_b32 s50, s50, s2
    s_cmp_gt_i32 s1, 3
    s_cselect_b32 s51, s51, s2
    s_cmp_gt_i32 s1, 4
    s_cselect_b32 s52, s52, s2
    s_cmp_gt_i32 s1, 5
    s_cselect_b32 s53, s53, s2
    s_cmp_gt_i32 s1, 6
    s_cselect_b32 s54, s54, s2
    s_cmp_gt_i32 s1, 7
    s_cselect_b32 s55, s55, s2
    s_cmp_gt_i32 s1, 8
    s_cselect_b32 s56, s56, s2
    s_cmp_gt_i32 s1, 9
    s_cselect_b32 s57, s57, s2
    s_cmp_gt_i32 s1, 10
    s_cselect_b32 s58, s58, s2
    s_cmp_gt_i32 s1, 11
    s_cselect_b32 s59, s59, s2
    s_cmp_gt_i32 s1, 12
    s_cselect_b32 s60, s60, s2
    s_cmp_gt_i32 s1, 13
    s_cselect_b32 s61, s61, s2
    s_cmp_gt_i32 s1, 14
    s_cselect_b32 s62, s62, s2
    s_cmp_gt_i32 s1, 15
    s_cselect_b32 s63, s63, s2
    s_set_vgpr_msb 0x100
    s_branch -3204
    v_lshrrev_b32_e32 v0, 1, v0
    s_add_co_i32 s4, s78, 48
    s_or_b32 s2, s78, 16
    s_xor_b32 s3, s78, 32
    s_and_b32 s4, s4, 48
    v_and_b32_e32 v0, 8, v0
    v_sub_nc_u32_e32 v0, s0, v0
    v_xad_u32 v0, s1, -1, v0
    v_subrev_nc_u32_e32 v236, s78, v0
    v_subrev_nc_u32_e32 v237, s2, v0
    v_subrev_nc_u32_e32 v238, s3, v0
    v_subrev_nc_u32_e32 v0, s4, v0
    v_cmp_lt_i32_e32 vcc_lo, -1, v236
    v_cmp_lt_i32_e64 s0, 0, v236
    v_cmp_lt_i32_e64 s1, 1, v236
    v_cmp_lt_i32_e64 s2, 2, v236
    v_cmp_lt_i32_e64 s3, 3, v236
    v_cmp_lt_i32_e64 s4, 4, v236
    v_cmp_lt_i32_e64 s5, 5, v236
    v_cmp_lt_i32_e64 s6, 6, v236
    v_cmp_lt_i32_e64 s7, -1, v237
    v_cmp_lt_i32_e64 s8, 0, v237
    v_cmp_lt_i32_e64 s9, 1, v237
    v_cmp_lt_i32_e64 s10, 2, v237
    v_cmp_lt_i32_e64 s11, 3, v237
    v_cmp_lt_i32_e64 s12, 4, v237
    v_cmp_lt_i32_e64 s13, 5, v237
    v_cmp_lt_i32_e64 s14, 6, v237
    v_cmp_lt_i32_e64 s15, -1, v238
    v_cmp_lt_i32_e64 s16, 0, v238
    v_cmp_lt_i32_e64 s17, 1, v238
    v_cmp_lt_i32_e64 s18, 2, v238
    v_cmp_lt_i32_e64 s19, 3, v238
    v_cmp_lt_i32_e64 s20, 4, v238
    v_cmp_lt_i32_e64 s21, 5, v238
    v_cmp_lt_i32_e64 s22, 6, v238
    v_cmp_lt_i32_e64 s23, -1, v0
    v_cmp_lt_i32_e64 s24, 0, v0
    v_cmp_lt_i32_e64 s25, 1, v0
    v_cmp_lt_i32_e64 s26, 2, v0
    v_cmp_lt_i32_e64 s27, 3, v0
    v_cmp_lt_i32_e64 s28, 4, v0
    v_cmp_lt_i32_e64 s29, 5, v0
    v_cmp_lt_i32_e64 s30, 6, v0
    s_set_vgpr_msb 0x44
    v_cndmask_b32_e32 v36 , 0xff800000, v36 , vcc_lo
    v_cndmask_b32_e64 v37 , 0xff800000, v37 , s0
    v_cndmask_b32_e64 v38 , 0xff800000, v38 , s1
    v_cndmask_b32_e64 v39 , 0xff800000, v39 , s2
    v_cndmask_b32_e64 v40 , 0xff800000, v40 , s3
    v_cndmask_b32_e64 v41 , 0xff800000, v41 , s4
    v_cndmask_b32_e64 v42 , 0xff800000, v42 , s5
    v_cndmask_b32_e64 v43 , 0xff800000, v43 , s6
    v_cndmask_b32_e64 v44 , 0xff800000, v44 , s7
    v_cndmask_b32_e64 v45 , 0xff800000, v45 , s8
    v_cndmask_b32_e64 v46 , 0xff800000, v46 , s9
    v_cndmask_b32_e64 v47 , 0xff800000, v47 , s10
    v_cndmask_b32_e64 v48 , 0xff800000, v48 , s11
    v_cndmask_b32_e64 v49 , 0xff800000, v49 , s12
    v_cndmask_b32_e64 v50 , 0xff800000, v50 , s13
    v_cndmask_b32_e64 v51 , 0xff800000, v51 , s14
    v_cndmask_b32_e64 v52 , 0xff800000, v52 , s15
    v_cndmask_b32_e64 v53 , 0xff800000, v53 , s16
    v_cndmask_b32_e64 v54 , 0xff800000, v54 , s17
    v_cndmask_b32_e64 v55 , 0xff800000, v55 , s18
    v_cndmask_b32_e64 v56 , 0xff800000, v56 , s19
    v_cndmask_b32_e64 v57 , 0xff800000, v57 , s20
    v_cndmask_b32_e64 v58 , 0xff800000, v58 , s21
    v_cndmask_b32_e64 v59 , 0xff800000, v59 , s22
    v_cndmask_b32_e64 v182 , 0xff800000, v182 , s23
    v_cndmask_b32_e64 v183 , 0xff800000, v183 , s24
    v_cndmask_b32_e64 v184 , 0xff800000, v184 , s25
    v_cndmask_b32_e64 v185 , 0xff800000, v185 , s26
    v_cndmask_b32_e64 v186 , 0xff800000, v186 , s27
    v_cndmask_b32_e64 v187 , 0xff800000, v187 , s28
    v_cndmask_b32_e64 v188 , 0xff800000, v188 , s29
    v_cndmask_b32_e64 v189 , 0xff800000, v189 , s30
    s_set_vgpr_msb 0x4400
    s_branch -2639
    v_nop
    v_nop
    v_nop
    v_nop
    v_sub_f32_e32 v226, v252, v0
    s_wait_alu depctr_vm_vsrc(0)
    v_mov_b32_e32 v1, v0
    v_exp_f32_e32 v226, v226
    v_nop
    s_set_vgpr_msb 0x41
    v_mul_f32_e32 v34 , v34 , v226
    s_set_vgpr_msb 0x4100
    v_pk_mul_f32 v[96:97], v[226:227], v[96:97] op_sel_hi:[0,1]
    v_pk_mul_f32 v[94:95], v[226:227], v[94:95] op_sel_hi:[0,1]
    v_pk_mul_f32 v[92:93], v[226:227], v[92:93] op_sel_hi:[0,1]
    v_pk_mul_f32 v[88:89], v[226:227], v[88:89] op_sel_hi:[0,1]
    v_pk_mul_f32 v[86:87], v[226:227], v[86:87] op_sel_hi:[0,1]
    v_pk_mul_f32 v[84:85], v[226:227], v[84:85] op_sel_hi:[0,1]
    v_pk_mul_f32 v[80:81], v[226:227], v[80:81] op_sel_hi:[0,1]
    v_pk_mul_f32 v[78:79], v[226:227], v[78:79] op_sel_hi:[0,1]
    v_pk_mul_f32 v[76:77], v[226:227], v[76:77] op_sel_hi:[0,1]
    v_pk_mul_f32 v[72:73], v[226:227], v[72:73] op_sel_hi:[0,1]
    v_pk_mul_f32 v[70:71], v[226:227], v[70:71] op_sel_hi:[0,1]
    v_pk_mul_f32 v[68:69], v[226:227], v[68:69] op_sel_hi:[0,1]
    v_pk_mul_f32 v[90:91], v[226:227], v[90:91] op_sel_hi:[0,1]
    v_pk_mul_f32 v[82:83], v[226:227], v[82:83] op_sel_hi:[0,1]
    v_pk_mul_f32 v[74:75], v[226:227], v[74:75] op_sel_hi:[0,1]
    v_pk_mul_f32 v[66:67], v[226:227], v[66:67] op_sel_hi:[0,1]
    v_pk_mul_f32 v[32:33], v[226:227], v[32:33] op_sel_hi:[0,1]
    v_pk_mul_f32 v[30:31], v[226:227], v[30:31] op_sel_hi:[0,1]
    v_pk_mul_f32 v[28:29], v[226:227], v[28:29] op_sel_hi:[0,1]
    v_pk_mul_f32 v[24:25], v[226:227], v[24:25] op_sel_hi:[0,1]
    v_pk_mul_f32 v[22:23], v[226:227], v[22:23] op_sel_hi:[0,1]
    v_pk_mul_f32 v[20:21], v[226:227], v[20:21] op_sel_hi:[0,1]
    v_pk_mul_f32 v[16:17], v[226:227], v[16:17] op_sel_hi:[0,1]
    v_pk_mul_f32 v[14:15], v[226:227], v[14:15] op_sel_hi:[0,1]
    v_pk_mul_f32 v[12:13], v[226:227], v[12:13] op_sel_hi:[0,1]
    v_pk_mul_f32 v[8:9], v[226:227], v[8:9] op_sel_hi:[0,1]
    v_pk_mul_f32 v[6:7], v[226:227], v[6:7] op_sel_hi:[0,1]
    v_pk_mul_f32 v[4:5], v[226:227], v[4:5] op_sel_hi:[0,1]
    v_pk_mul_f32 v[26:27], v[226:227], v[26:27] op_sel_hi:[0,1]
    v_pk_mul_f32 v[18:19], v[226:227], v[18:19] op_sel_hi:[0,1]
    v_pk_mul_f32 v[10:11], v[226:227], v[10:11] op_sel_hi:[0,1]
    v_pk_mul_f32 v[2:3], v[226:227], v[2:3] op_sel_hi:[0,1]
    v_pk_mul_f32 v[64:65], v[226:227], v[64:65] op_sel_hi:[0,1]
    v_pk_mul_f32 v[62:63], v[226:227], v[62:63] op_sel_hi:[0,1]
    v_pk_mul_f32 v[60:61], v[226:227], v[60:61] op_sel_hi:[0,1]
    v_pk_mul_f32 v[56:57], v[226:227], v[56:57] op_sel_hi:[0,1]
    v_pk_mul_f32 v[54:55], v[226:227], v[54:55] op_sel_hi:[0,1]
    v_pk_mul_f32 v[52:53], v[226:227], v[52:53] op_sel_hi:[0,1]
    v_pk_mul_f32 v[48:49], v[226:227], v[48:49] op_sel_hi:[0,1]
    v_pk_mul_f32 v[46:47], v[226:227], v[46:47] op_sel_hi:[0,1]
    v_pk_mul_f32 v[44:45], v[226:227], v[44:45] op_sel_hi:[0,1]
    v_pk_mul_f32 v[40:41], v[226:227], v[40:41] op_sel_hi:[0,1]
    v_pk_mul_f32 v[38:39], v[226:227], v[38:39] op_sel_hi:[0,1]
    v_pk_mul_f32 v[36:37], v[226:227], v[36:37] op_sel_hi:[0,1]
    v_pk_mul_f32 v[58:59], v[226:227], v[58:59] op_sel_hi:[0,1]
    v_pk_mul_f32 v[50:51], v[226:227], v[50:51] op_sel_hi:[0,1]
    v_pk_mul_f32 v[42:43], v[226:227], v[42:43] op_sel_hi:[0,1]
    v_pk_mul_f32 v[34:35], v[226:227], v[34:35] op_sel_hi:[0,1]
    v_pk_mul_f32 v[128:129], v[226:227], v[128:129] op_sel_hi:[0,1]
    v_pk_mul_f32 v[126:127], v[226:227], v[126:127] op_sel_hi:[0,1]
    v_pk_mul_f32 v[124:125], v[226:227], v[124:125] op_sel_hi:[0,1]
    v_pk_mul_f32 v[120:121], v[226:227], v[120:121] op_sel_hi:[0,1]
    v_pk_mul_f32 v[118:119], v[226:227], v[118:119] op_sel_hi:[0,1]
    v_pk_mul_f32 v[116:117], v[226:227], v[116:117] op_sel_hi:[0,1]
    v_pk_mul_f32 v[112:113], v[226:227], v[112:113] op_sel_hi:[0,1]
    v_pk_mul_f32 v[110:111], v[226:227], v[110:111] op_sel_hi:[0,1]
    v_pk_mul_f32 v[108:109], v[226:227], v[108:109] op_sel_hi:[0,1]
    v_pk_mul_f32 v[104:105], v[226:227], v[104:105] op_sel_hi:[0,1]
    v_pk_mul_f32 v[102:103], v[226:227], v[102:103] op_sel_hi:[0,1]
    v_pk_mul_f32 v[100:101], v[226:227], v[100:101] op_sel_hi:[0,1]
    v_pk_mul_f32 v[122:123], v[226:227], v[122:123] op_sel_hi:[0,1]
    v_pk_mul_f32 v[114:115], v[226:227], v[114:115] op_sel_hi:[0,1]
    v_pk_mul_f32 v[106:107], v[226:227], v[106:107] op_sel_hi:[0,1]
    v_pk_mul_f32 v[98:99], v[226:227], v[98:99] op_sel_hi:[0,1]
    v_pk_mul_f32 v[160:161], v[226:227], v[160:161] op_sel_hi:[0,1]
    v_pk_mul_f32 v[158:159], v[226:227], v[158:159] op_sel_hi:[0,1]
    v_pk_mul_f32 v[156:157], v[226:227], v[156:157] op_sel_hi:[0,1]
    v_pk_mul_f32 v[152:153], v[226:227], v[152:153] op_sel_hi:[0,1]
    v_pk_mul_f32 v[150:151], v[226:227], v[150:151] op_sel_hi:[0,1]
    v_pk_mul_f32 v[148:149], v[226:227], v[148:149] op_sel_hi:[0,1]
    v_pk_mul_f32 v[144:145], v[226:227], v[144:145] op_sel_hi:[0,1]
    v_pk_mul_f32 v[142:143], v[226:227], v[142:143] op_sel_hi:[0,1]
    v_pk_mul_f32 v[140:141], v[226:227], v[140:141] op_sel_hi:[0,1]
    v_pk_mul_f32 v[136:137], v[226:227], v[136:137] op_sel_hi:[0,1]
    v_pk_mul_f32 v[134:135], v[226:227], v[134:135] op_sel_hi:[0,1]
    v_pk_mul_f32 v[132:133], v[226:227], v[132:133] op_sel_hi:[0,1]
    v_pk_mul_f32 v[154:155], v[226:227], v[154:155] op_sel_hi:[0,1]
    v_pk_mul_f32 v[146:147], v[226:227], v[146:147] op_sel_hi:[0,1]
    v_pk_mul_f32 v[138:139], v[226:227], v[138:139] op_sel_hi:[0,1]
    v_pk_mul_f32 v[130:131], v[226:227], v[130:131] op_sel_hi:[0,1]
    v_pk_mul_f32 v[224:225], v[226:227], v[224:225] op_sel_hi:[0,1]
    v_pk_mul_f32 v[222:223], v[226:227], v[222:223] op_sel_hi:[0,1]
    v_pk_mul_f32 v[220:221], v[226:227], v[220:221] op_sel_hi:[0,1]
    v_pk_mul_f32 v[216:217], v[226:227], v[216:217] op_sel_hi:[0,1]
    v_pk_mul_f32 v[214:215], v[226:227], v[214:215] op_sel_hi:[0,1]
    v_pk_mul_f32 v[212:213], v[226:227], v[212:213] op_sel_hi:[0,1]
    v_pk_mul_f32 v[208:209], v[226:227], v[208:209] op_sel_hi:[0,1]
    v_pk_mul_f32 v[206:207], v[226:227], v[206:207] op_sel_hi:[0,1]
    v_pk_mul_f32 v[204:205], v[226:227], v[204:205] op_sel_hi:[0,1]
    v_pk_mul_f32 v[200:201], v[226:227], v[200:201] op_sel_hi:[0,1]
    v_pk_mul_f32 v[198:199], v[226:227], v[198:199] op_sel_hi:[0,1]
    v_pk_mul_f32 v[196:197], v[226:227], v[196:197] op_sel_hi:[0,1]
    v_pk_mul_f32 v[218:219], v[226:227], v[218:219] op_sel_hi:[0,1]
    v_pk_mul_f32 v[210:211], v[226:227], v[210:211] op_sel_hi:[0,1]
    v_pk_mul_f32 v[202:203], v[226:227], v[202:203] op_sel_hi:[0,1]
    v_pk_mul_f32 v[194:195], v[226:227], v[194:195] op_sel_hi:[0,1]
    s_set_vgpr_msb 0x44
    v_pk_mul_f32 v[32:33] , v[226:227], v[32:33] op_sel_hi:[0,1]
    v_pk_mul_f32 v[30:31] , v[226:227], v[30:31] op_sel_hi:[0,1]
    v_pk_mul_f32 v[28:29] , v[226:227], v[28:29] op_sel_hi:[0,1]
    v_pk_mul_f32 v[24:25] , v[226:227], v[24:25] op_sel_hi:[0,1]
    v_pk_mul_f32 v[22:23] , v[226:227], v[22:23] op_sel_hi:[0,1]
    v_pk_mul_f32 v[20:21] , v[226:227], v[20:21] op_sel_hi:[0,1]
    v_pk_mul_f32 v[16:17] , v[226:227], v[16:17] op_sel_hi:[0,1]
    v_pk_mul_f32 v[14:15] , v[226:227], v[14:15] op_sel_hi:[0,1]
    v_pk_mul_f32 v[12:13] , v[226:227], v[12:13] op_sel_hi:[0,1]
    v_pk_mul_f32 v[8:9] , v[226:227], v[8:9] op_sel_hi:[0,1]
    v_pk_mul_f32 v[6:7] , v[226:227], v[6:7] op_sel_hi:[0,1]
    v_pk_mul_f32 v[4:5] , v[226:227], v[4:5] op_sel_hi:[0,1]
    v_pk_mul_f32 v[26:27] , v[226:227], v[26:27] op_sel_hi:[0,1]
    v_pk_mul_f32 v[18:19] , v[226:227], v[18:19] op_sel_hi:[0,1]
    v_pk_mul_f32 v[10:11] , v[226:227], v[10:11] op_sel_hi:[0,1]
    v_pk_mul_f32 v[2:3] , v[226:227], v[2:3] op_sel_hi:[0,1]
    s_set_vgpr_msb 0x4400
    v_pk_mul_f32 v[192:193], v[226:227], v[192:193] op_sel_hi:[0,1]
    v_pk_mul_f32 v[190:191], v[226:227], v[190:191] op_sel_hi:[0,1]
    v_pk_mul_f32 v[188:189], v[226:227], v[188:189] op_sel_hi:[0,1]
    v_pk_mul_f32 v[184:185], v[226:227], v[184:185] op_sel_hi:[0,1]
    v_pk_mul_f32 v[182:183], v[226:227], v[182:183] op_sel_hi:[0,1]
    v_pk_mul_f32 v[180:181], v[226:227], v[180:181] op_sel_hi:[0,1]
    v_pk_mul_f32 v[176:177], v[226:227], v[176:177] op_sel_hi:[0,1]
    v_pk_mul_f32 v[174:175], v[226:227], v[174:175] op_sel_hi:[0,1]
    v_pk_mul_f32 v[172:173], v[226:227], v[172:173] op_sel_hi:[0,1]
    v_pk_mul_f32 v[168:169], v[226:227], v[168:169] op_sel_hi:[0,1]
    v_pk_mul_f32 v[166:167], v[226:227], v[166:167] op_sel_hi:[0,1]
    v_pk_mul_f32 v[164:165], v[226:227], v[164:165] op_sel_hi:[0,1]
    v_pk_mul_f32 v[186:187], v[226:227], v[186:187] op_sel_hi:[0,1]
    v_pk_mul_f32 v[178:179], v[226:227], v[178:179] op_sel_hi:[0,1]
    v_pk_mul_f32 v[170:171], v[226:227], v[170:171] op_sel_hi:[0,1]
    v_pk_mul_f32 v[162:163], v[226:227], v[162:163] op_sel_hi:[0,1]
    s_branch -2360
"""

ASM_BODY = reorder_native_metadata(RAW_ASM_BODY)
