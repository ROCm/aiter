# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Complete original main primary instruction body; no CO is loaded here."""

ASM_BODY = r"""    s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 25, 1), 1
    s_mov_b64 s[64:65], 0
    v_nop
    global_prefetch_b8 v0, s[64:65] scope:SCOPE_SE
    s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2
    s_bfe_u32 s5, ttmp6, 0x40010
    s_bfe_u32 s8, ttmp6, 0x4000c
    s_and_b32 s4, ttmp7, 0xffff
    s_add_co_i32 s5, s5, 1
    s_add_co_i32 s8, s8, 1
    s_bfe_u32 s6, ttmp6, 0x40004
    s_and_b32 s7, ttmp6, 15
    s_mul_i32 s5, s4, s5
    s_mul_i32 s8, ttmp9, s8
    s_getreg_b32 s9, hwreg(HW_REG_IB_STS2, 6, 4)
    s_add_co_i32 s6, s6, s5
    s_add_co_i32 s7, s7, s8
    s_cmp_eq_u32 s9, 0
    s_clause 0x1
    s_load_b32 s94, s[0:1], 0x4c nv
    s_load_b128 s[84:87], s[0:1], 0x54 nv
    s_cselect_b32 s72, ttmp9, s7
    s_cselect_b32 s4, s4, s6
    s_bfe_u32 s6, ttmp6, 0x40014
    s_lshr_b32 s5, ttmp7, 16
    s_add_co_i32 s6, s6, 1
    s_bfe_u32 s7, ttmp6, 0x40008
    s_mul_i32 s6, s5, s6
    s_load_b128 s[20:23], s[0:1], 0x0 nv
    s_add_co_i32 s7, s7, s6
    s_cmp_eq_u32 s9, 0
    s_movk_i32 s3, 0x200
    s_cselect_b32 s74, s5, s7
    s_lshl_b32 s92, s4, 6
    v_readfirstlane_b32 s4, v0
    s_ashr_i32 s73, s72, 31
    s_mov_b32 s2, 0
    s_lshl_b64 s[14:15], s[72:73], 2
    s_sub_co_u32 s3, s3, s2
    s_lshr_b32 s82, s4, 5
    s_load_b256 s[4:11], s[0:1], 0x28 nv
    s_lshl_b32 s65, s82, 4
    s_wait_kmcnt 0x0
    s_ashr_i32 s29, s86, 31
    s_mov_b32 s28, s86
    s_add_co_i32 s34, s65, s92
    s_max_i32 s26, s3, 0
    s_sub_co_u32 s3, s94, s34
    s_max_i32 s27, s3, 0
    s_mov_b32 s35, s2
    s_lshl_b32 s13, s26, 16
    s_ashr_i32 s31, s87, 31
    s_lshr_b32 s3, s27, 16
    s_mov_b32 s30, s87
    s_mov_b32 s24, 1
    s_mov_b32 s19, s2
    s_mov_b32 s16, 16
    s_mov_b32 s12, 0x7d10000
    s_lshl_b32 s25, s82, 16
    s_and_b32 s18, s31, 0xffff
    s_mov_b32 s17, s87
    s_add_nc_u64 s[4:5], s[4:5], s[14:15]
    s_add_nc_u64 s[8:9], s[8:9], s[14:15]
    s_lshr_b64 s[14:15], s[26:27], 16
    s_mul_u64 s[26:27], s[28:29], s[72:73]
    s_mul_u64 s[28:29], s[34:35], s[30:31]
    s_lshl_b64 s[26:27], s[26:27], 1
    s_lshl_b64 s[28:29], s[28:29], 1
    s_add_nc_u64 s[20:21], s[20:21], s[26:27]
    s_or_b32 s15, s3, 0x2000000
    s_add_nc_u64 s[26:27], s[28:29], s[20:21]
    s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1
    s_and_b32 s20, s27, 0x1ffffff
    v_dual_mov_b32 v65, 0 :: v_dual_mov_b32 v226, 0xff317217
    s_or_b32 s27, s20, 0x80000000
    s_set_vgpr_msb 64
    v_and_b32_e32 v204 /*v460*/, 16, v0
    tensor_load_to_lds s[24:27], s[12:19] scope:SCOPE_DEV
    s_set_vgpr_msb 0x4004
    v_mov_b32_e32 v166, v65
    s_clause 0x1
    s_load_b96 s[76:78], s[0:1], 0x80 nv
    s_load_b128 s[40:43], s[0:1], 0x70 nv
    v_dual_mov_b32 v163, v65 :: v_dual_bitop2_b32 v227, s25, v204 /*v460*/ bitop3:0x54
    s_set_vgpr_msb 0x400
    v_dual_mov_b32 v62, v65 :: v_dual_bitop2_b32 v253, 15, v0 bitop3:0x40
    v_dual_mov_b32 v61, v65 :: v_dual_mov_b32 v64, v65
    v_mov_b32_e32 v63, v65
    v_mad_u32_u24 v227, 0x410, v253, v227
    v_dual_mov_b32 v60, v65 :: v_dual_mov_b32 v59, v65
    v_dual_mov_b32 v58, v65 :: v_dual_mov_b32 v57, v65
    v_dual_mov_b32 v56, v65 :: v_dual_mov_b32 v55, v65
    v_dual_mov_b32 v54, v65 :: v_dual_mov_b32 v53, v65
    v_dual_mov_b32 v52, v65 :: v_dual_mov_b32 v51, v65
    s_wait_kmcnt 0x0
    s_abs_i32 s33, s78
    v_dual_mov_b32 v50, v65 :: v_dual_mov_b32 v49, v65
    s_cvt_f32_u32 s3, s33
    s_sub_co_i32 s36, 0, s33
    v_dual_mov_b32 v48, v65 :: v_dual_mov_b32 v47, v65
    v_s_rcp_f32 s3, s3
    v_dual_mov_b32 v46, v65 :: v_dual_mov_b32 v45, v65
    v_dual_mov_b32 v44, v65 :: v_dual_mov_b32 v43, v65
    v_dual_mov_b32 v42, v65 :: v_dual_mov_b32 v41, v65
    v_dual_mov_b32 v40, v65 :: v_dual_mov_b32 v39, v65
    s_mul_f32 s3, s3, 0x4f7ffffe
    v_dual_mov_b32 v38, v65 :: v_dual_mov_b32 v37, v65
    v_dual_mov_b32 v36, v65 :: v_dual_mov_b32 v35, v65
    s_cvt_u32_f32 s3, s3
    v_dual_mov_b32 v34, v65 :: v_dual_mov_b32 v33, v65
    v_dual_mov_b32 v32, v65 :: v_dual_mov_b32 v31, v65
    s_mul_i32 s36, s36, s3
    v_dual_mov_b32 v30, v65 :: v_dual_mov_b32 v29, v65
    s_mul_hi_u32 s12, s3, s36
    v_dual_mov_b32 v28, v65 :: v_dual_mov_b32 v27, v65
    s_add_co_i32 s3, s3, s12
    v_dual_mov_b32 v26, v65 :: v_dual_mov_b32 v25, v65
    v_dual_mov_b32 v24, v65 :: v_dual_mov_b32 v23, v65
    v_dual_mov_b32 v22, v65 :: v_dual_mov_b32 v21, v65
    v_dual_mov_b32 v20, v65 :: v_dual_mov_b32 v19, v65
    v_dual_mov_b32 v18, v65 :: v_dual_mov_b32 v17, v65
    v_dual_mov_b32 v16, v65 :: v_dual_mov_b32 v15, v65
    v_dual_mov_b32 v14, v65 :: v_dual_mov_b32 v13, v65
    v_dual_mov_b32 v12, v65 :: v_dual_mov_b32 v11, v65
    v_dual_mov_b32 v10, v65 :: v_dual_mov_b32 v9, v65
    v_dual_mov_b32 v8, v65 :: v_dual_mov_b32 v7, v65
    v_dual_mov_b32 v6, v65 :: v_dual_mov_b32 v5, v65
    v_dual_mov_b32 v4, v65 :: v_dual_mov_b32 v3, v65
    v_dual_mov_b32 v2, v65 :: v_dual_mov_b32 v97, v65
    v_dual_mov_b32 v96, v65 :: v_dual_mov_b32 v95, v65
    v_dual_mov_b32 v94, v65 :: v_dual_mov_b32 v93, v65
    v_dual_mov_b32 v92, v65 :: v_dual_mov_b32 v91, v65
    v_dual_mov_b32 v90, v65 :: v_dual_mov_b32 v89, v65
    v_dual_mov_b32 v88, v65 :: v_dual_mov_b32 v87, v65
    v_dual_mov_b32 v86, v65 :: v_dual_mov_b32 v85, v65
    v_dual_mov_b32 v84, v65 :: v_dual_mov_b32 v83, v65
    v_dual_mov_b32 v82, v65 :: v_dual_mov_b32 v81, v65
    v_dual_mov_b32 v80, v65 :: v_dual_mov_b32 v79, v65
    v_dual_mov_b32 v78, v65 :: v_dual_mov_b32 v77, v65
    v_dual_mov_b32 v76, v65 :: v_dual_mov_b32 v75, v65
    v_dual_mov_b32 v74, v65 :: v_dual_mov_b32 v73, v65
    v_dual_mov_b32 v72, v65 :: v_dual_mov_b32 v71, v65
    v_dual_mov_b32 v70, v65 :: v_dual_mov_b32 v69, v65
    v_dual_mov_b32 v68, v65 :: v_dual_mov_b32 v67, v65
    v_dual_mov_b32 v66, v65 :: v_dual_mov_b32 v129, v65
    v_dual_mov_b32 v128, v65 :: v_dual_mov_b32 v127, v65
    v_dual_mov_b32 v126, v65 :: v_dual_mov_b32 v125, v65
    v_dual_mov_b32 v124, v65 :: v_dual_mov_b32 v123, v65
    v_dual_mov_b32 v122, v65 :: v_dual_mov_b32 v121, v65
    v_dual_mov_b32 v120, v65 :: v_dual_mov_b32 v119, v65
    v_dual_mov_b32 v118, v65 :: v_dual_mov_b32 v117, v65
    v_dual_mov_b32 v116, v65 :: v_dual_mov_b32 v115, v65
    v_dual_mov_b32 v114, v65 :: v_dual_mov_b32 v113, v65
    v_dual_mov_b32 v112, v65 :: v_dual_mov_b32 v111, v65
    v_dual_mov_b32 v110, v65 :: v_dual_mov_b32 v109, v65
    v_dual_mov_b32 v108, v65 :: v_dual_mov_b32 v107, v65
    v_dual_mov_b32 v106, v65 :: v_dual_mov_b32 v105, v65
    v_dual_mov_b32 v104, v65 :: v_dual_mov_b32 v103, v65
    v_dual_mov_b32 v102, v65 :: v_dual_mov_b32 v101, v65
    v_dual_mov_b32 v100, v65 :: v_dual_mov_b32 v99, v65
    v_dual_mov_b32 v98, v65 :: v_dual_mov_b32 v161, v65
    v_dual_mov_b32 v160, v65 :: v_dual_mov_b32 v159, v65
    v_dual_mov_b32 v158, v65 :: v_dual_mov_b32 v157, v65
    v_dual_mov_b32 v156, v65 :: v_dual_mov_b32 v155, v65
    v_dual_mov_b32 v154, v65 :: v_dual_mov_b32 v153, v65
    v_dual_mov_b32 v152, v65 :: v_dual_mov_b32 v151, v65
    v_dual_mov_b32 v150, v65 :: v_dual_mov_b32 v149, v65
    v_dual_mov_b32 v148, v65 :: v_dual_mov_b32 v147, v65
    v_dual_mov_b32 v146, v65 :: v_dual_mov_b32 v145, v65
    v_dual_mov_b32 v144, v65 :: v_dual_mov_b32 v143, v65
    v_dual_mov_b32 v142, v65 :: v_dual_mov_b32 v141, v65
    v_dual_mov_b32 v140, v65 :: v_dual_mov_b32 v139, v65
    v_dual_mov_b32 v138, v65 :: v_dual_mov_b32 v137, v65
    v_dual_mov_b32 v136, v65 :: v_dual_mov_b32 v135, v65
    v_dual_mov_b32 v134, v65 :: v_dual_mov_b32 v133, v65
    v_dual_mov_b32 v132, v65 :: v_dual_mov_b32 v131, v65
    v_dual_mov_b32 v130, v65 :: v_dual_mov_b32 v225, v65
    v_dual_mov_b32 v224, v65 :: v_dual_mov_b32 v223, v65
    v_dual_mov_b32 v222, v65 :: v_dual_mov_b32 v221, v65
    v_dual_mov_b32 v220, v65 :: v_dual_mov_b32 v219, v65
    v_dual_mov_b32 v218, v65 :: v_dual_mov_b32 v217, v65
    v_dual_mov_b32 v216, v65 :: v_dual_mov_b32 v215, v65
    v_dual_mov_b32 v214, v65 :: v_dual_mov_b32 v213, v65
    v_dual_mov_b32 v212, v65 :: v_dual_mov_b32 v211, v65
    v_dual_mov_b32 v210, v65 :: v_dual_mov_b32 v209, v65
    v_dual_mov_b32 v208, v65 :: v_dual_mov_b32 v207, v65
    v_dual_mov_b32 v206, v65 :: v_dual_mov_b32 v205, v65
    v_dual_mov_b32 v204, v65 :: v_dual_mov_b32 v203, v65
    v_dual_mov_b32 v202, v65 :: v_dual_mov_b32 v201, v65
    v_dual_mov_b32 v200, v65 :: v_dual_mov_b32 v199, v65
    v_dual_mov_b32 v198, v65 :: v_dual_mov_b32 v197, v65
    v_dual_mov_b32 v196, v65 :: v_dual_mov_b32 v195, v65
    v_dual_mov_b32 v194, v65 :: v_dual_mov_b32 v193, v65
    s_set_vgpr_msb 64
    v_dual_mov_b32 v33 /*v289*/, v65 :: v_dual_mov_b32 v32 /*v288*/, v65
    v_dual_mov_b32 v31 /*v287*/, v65 :: v_dual_mov_b32 v30 /*v286*/, v65
    v_dual_mov_b32 v29 /*v285*/, v65 :: v_dual_mov_b32 v28 /*v284*/, v65
    v_dual_mov_b32 v27 /*v283*/, v65 :: v_dual_mov_b32 v26 /*v282*/, v65
    v_dual_mov_b32 v25 /*v281*/, v65 :: v_dual_mov_b32 v24 /*v280*/, v65
    v_dual_mov_b32 v23 /*v279*/, v65 :: v_dual_mov_b32 v22 /*v278*/, v65
    v_dual_mov_b32 v21 /*v277*/, v65 :: v_dual_mov_b32 v20 /*v276*/, v65
    v_dual_mov_b32 v19 /*v275*/, v65 :: v_dual_mov_b32 v18 /*v274*/, v65
    v_dual_mov_b32 v17 /*v273*/, v65 :: v_dual_mov_b32 v16 /*v272*/, v65
    v_dual_mov_b32 v15 /*v271*/, v65 :: v_dual_mov_b32 v14 /*v270*/, v65
    v_dual_mov_b32 v13 /*v269*/, v65 :: v_dual_mov_b32 v12 /*v268*/, v65
    v_dual_mov_b32 v11 /*v267*/, v65 :: v_dual_mov_b32 v10 /*v266*/, v65
    v_dual_mov_b32 v9 /*v265*/, v65 :: v_dual_mov_b32 v8 /*v264*/, v65
    v_dual_mov_b32 v7 /*v263*/, v65 :: v_dual_mov_b32 v6 /*v262*/, v65
    v_dual_mov_b32 v5 /*v261*/, v65 :: v_dual_mov_b32 v4 /*v260*/, v65
    v_dual_mov_b32 v3 /*v259*/, v65 :: v_dual_mov_b32 v2 /*v258*/, v65
    s_set_vgpr_msb 0x4000
    v_dual_mov_b32 v192, v65 :: v_dual_mov_b32 v191, v65
    v_dual_mov_b32 v190, v65 :: v_dual_mov_b32 v189, v65
    v_dual_mov_b32 v188, v65 :: v_dual_mov_b32 v187, v65
    v_dual_mov_b32 v186, v65 :: v_dual_mov_b32 v185, v65
    v_dual_mov_b32 v184, v65 :: v_dual_mov_b32 v183, v65
    v_dual_mov_b32 v182, v65 :: v_dual_mov_b32 v181, v65
    v_dual_mov_b32 v180, v65 :: v_dual_mov_b32 v179, v65
    v_dual_mov_b32 v178, v65 :: v_dual_mov_b32 v177, v65
    v_dual_mov_b32 v176, v65 :: v_dual_mov_b32 v175, v65
    v_dual_mov_b32 v174, v65 :: v_dual_mov_b32 v173, v65
    v_dual_mov_b32 v172, v65 :: v_dual_mov_b32 v171, v65
    v_dual_mov_b32 v170, v65 :: v_dual_mov_b32 v169, v65
    v_dual_mov_b32 v168, v65 :: v_dual_mov_b32 v167, v65
    s_set_vgpr_msb 64
    v_bfe_u32 v1 /*v257*/, v0, 4, 1
    s_set_vgpr_msb 0x4000
    v_dual_mov_b32 v165, v65 :: v_dual_mov_b32 v164, v65
    v_dual_mov_b32 v162, v65 :: v_dual_mov_b32 v1, v65
    s_wait_tensorcnt 0x0
    s_wait_alu depctr_va_vdst(0)
    ds_load_b128 v[240:243], v227 offset:992
    s_set_vgpr_msb 64
    ds_load_b128 v[174:177] /*v[430:433]*/, v227
    ds_load_b128 v[178:181] /*v[434:437]*/, v227 offset:32
    ds_load_b128 v[166:169] /*v[422:425]*/, v227 offset:64
    ds_load_b128 v[170:173] /*v[426:429]*/, v227 offset:96
    ds_load_b128 v[158:161] /*v[414:417]*/, v227 offset:128
    ds_load_b128 v[162:165] /*v[418:421]*/, v227 offset:160
    ds_load_b128 v[150:153] /*v[406:409]*/, v227 offset:192
    ds_load_b128 v[154:157] /*v[410:413]*/, v227 offset:224
    ds_load_b128 v[142:145] /*v[398:401]*/, v227 offset:256
    ds_load_b128 v[146:149] /*v[402:405]*/, v227 offset:288
    ds_load_b128 v[134:137] /*v[390:393]*/, v227 offset:320
    ds_load_b128 v[138:141] /*v[394:397]*/, v227 offset:352
    ds_load_b128 v[126:129] /*v[382:385]*/, v227 offset:384
    ds_load_b128 v[130:133] /*v[386:389]*/, v227 offset:416
    ds_load_b128 v[118:121] /*v[374:377]*/, v227 offset:448
    ds_load_b128 v[122:125] /*v[378:381]*/, v227 offset:480
    ds_load_b128 v[110:113] /*v[366:369]*/, v227 offset:512
    ds_load_b128 v[114:117] /*v[370:373]*/, v227 offset:544
    ds_load_b128 v[102:105] /*v[358:361]*/, v227 offset:576
    ds_load_b128 v[106:109] /*v[362:365]*/, v227 offset:608
    ds_load_b128 v[94:97] /*v[350:353]*/, v227 offset:640
    ds_load_b128 v[98:101] /*v[354:357]*/, v227 offset:672
    ds_load_b128 v[86:89] /*v[342:345]*/, v227 offset:704
    ds_load_b128 v[90:93] /*v[346:349]*/, v227 offset:736
    ds_load_b128 v[78:81] /*v[334:337]*/, v227 offset:768
    ds_load_b128 v[82:85] /*v[338:341]*/, v227 offset:800
    ds_load_b128 v[70:73] /*v[326:329]*/, v227 offset:832
    ds_load_b128 v[74:77] /*v[330:333]*/, v227 offset:864
    s_set_vgpr_msb 0x4000
    ds_load_b128 v[244:247], v227 offset:896
    ds_load_b128 v[248:251], v227 offset:928
    ds_load_b128 v[236:239], v227 offset:960
    s_wait_dscnt 0x0
    s_barrier_signal -1
    s_barrier_wait 0xffff
    s_clause 0x1
    global_load_b64 v[228:229], v65, s[4:5]
    global_load_b64 v[230:231], v65, s[8:9]
    s_wait_loadcnt 0x1
    v_readfirstlane_b32 s4, v228
    v_readfirstlane_b32 s5, v229
    s_wait_loadcnt 0x0
    v_readfirstlane_b32 s8, v230
    v_readfirstlane_b32 s9, v231
    s_sub_co_i32 s5, s5, s4
    s_sub_co_i32 s9, s9, s8
    s_add_co_i32 s12, s78, s5
    s_add_co_i32 s12, s12, s9
    s_add_co_i32 s12, s12, -1
    s_xor_b32 s13, s12, s78
    s_abs_i32 s12, s12
    s_ashr_i32 s13, s13, 31
    s_mul_hi_u32 s3, s12, s3
    s_mul_i32 s14, s3, s33
    s_add_co_i32 s15, s3, 1
    s_sub_co_i32 s12, s12, s14
    s_sub_co_i32 s14, s12, s33
    s_cmp_ge_u32 s12, s33
    s_cselect_b32 s3, s15, s3
    s_cselect_b32 s12, s14, s12
    s_add_co_i32 s14, s3, 1
    s_cmp_ge_u32 s12, s33
    s_cselect_b32 s3, s14, s3
    s_xor_b32 s3, s3, s13
    s_sub_co_i32 s3, s3, s13
    s_add_co_i32 s3, s3, 63
    s_ashr_i32 s12, s3, 31
    s_lshr_b32 s12, s12, 26
    s_add_co_i32 s3, s3, s12
    s_and_not1_b32 s3, s3, 63
    s_mul_i32 s13, s3, s74
    s_add_co_i32 s3, s13, s3
    s_min_i32 s12, s13, s5
    s_cmp_gt_i32 s13, -1
    s_cselect_b32 s12, s12, 0
    s_sub_co_i32 s13, s13, s5
    s_min_i32 s14, s13, s9
    s_cmp_gt_i32 s13, -1
    s_cselect_b32 s14, s14, 0
    s_min_i32 s13, s3, s5
    s_cmp_gt_i32 s3, -1
    s_cselect_b32 s13, s13, 0
    s_sub_co_i32 s3, s3, s5
    s_sub_co_i32 s35, s13, s12
    s_min_i32 s5, s3, s9
    s_cmp_gt_i32 s3, -1
    s_cselect_b32 s3, s5, 0
    s_add_co_i32 s5, s35, 63
    s_sub_co_i32 s75, s3, s14
    s_ashr_i32 s3, s5, 31
    s_add_co_i32 s9, s75, 63
    s_lshr_b32 s3, s3, 26
    s_ashr_i32 s13, s9, 31
    s_add_co_i32 s5, s5, s3
    s_lshr_b32 s3, s13, 26
    s_ashr_i32 s79, s5, 6
    s_add_co_i32 s9, s9, s3
    s_ashr_i32 s93, s9, 6
    s_add_co_i32 s93, s93, s79
    s_cmp_lt_i32 s93, 1
    s_cbranch_scc1 .Lprimary_33756
    s_ashr_i32 s5, s4, 31
    s_set_vgpr_msb 64
    v_writelane_b32 v0 /*v256*/, s40, 0
    s_ashr_i32 s9, s8, 31
    s_ashr_i32 s13, s12, 31
    s_lshl_b64 s[4:5], s[4:5], 2
    s_ashr_i32 s15, s14, 31
    s_lshl_b64 s[8:9], s[8:9], 2
    v_writelane_b32 v0 /*v256*/, s41, 1
    s_lshl_b64 s[12:13], s[12:13], 2
    s_add_nc_u64 s[4:5], s[6:7], s[4:5]
    s_lshl_b64 s[14:15], s[14:15], 2
    s_add_nc_u64 s[8:9], s[10:11], s[8:9]
    s_lshl_b32 s3, s35, 27
    s_add_nc_u64 s[4:5], s[4:5], s[12:13]
    s_add_nc_u64 s[6:7], s[8:9], s[14:15]
    s_clause 0x1
    s_load_b64 s[8:9], s[0:1], 0x10 nv
    s_load_b64 s[66:67], s[0:1], 0x64 nv
    s_or_b64 s[96:97], s[4:5], s[2:3]
    v_readfirstlane_b32 s4, v0
    v_writelane_b32 v0 /*v256*/, s42, 2
    s_lshl_b32 s3, s75, 27
    s_bfe_u32 s95, s35, 0x190005
    s_or_b64 s[98:99], s[6:7], s[2:3]
    s_and_b32 s3, 32, s4
    v_writelane_b32 v0 /*v256*/, s43, 3
    s_bfe_u32 s104, s75, 0x190005
    s_wait_xcnt 0x0
    s_lshr_b32 s0, s4, 5
    s_lshr_b32 s1, s4, 6
    s_cmp_lg_u32 s3, 0
    v_writelane_b32 v0 /*v256*/, s3, 4
    s_cselect_b32 s33, -1, 0
    s_mul_i32 s1, s1, 0x28000
    s_and_b32 s3, s33, exec_lo
    s_cselect_b32 s3, 0x4100, 0
    s_mov_b32 s60, 8
    s_or_b32 s89, s1, s3
    s_cmp_gt_i32 s35, 0
    s_wait_kmcnt 0x0
    s_mov_b32 s102, s66
    s_cselect_b32 s41, 0, s79
    s_cselect_b32 s86, s22, s8
    v_writelane_b32 v0 /*v256*/, s8, 5
    s_cselect_b32 s87, s23, s9
    s_cselect_b32 s3, s84, s85
    s_cselect_b32 s7, 0, 0
    s_cselect_b32 s6, s95, s104
    s_cselect_b32 s5, s97, s99
    s_cselect_b32 s4, s96, s98
    s_cselect_b32 s64, s35, s75
    s_lshl_b32 vcc_hi, s0, 6
    s_lshl_b32 s1, s41, 8
    s_sub_co_u32 s2, s3, s2
    s_sub_co_i32 s1, vcc_hi, s1
    s_max_i32 s101, s2, 0
    s_cmp_gt_i32 s35, 64
    s_buffer_load_b512 s[16:31], s[4:7], s1 offset:0x0 nv
    s_cselect_b32 s39, -1, 0
    v_writelane_b32 v0 /*v256*/, s9, 6
    s_and_b32 s1, s39, exec_lo
    s_cselect_b32 s42, 0, s79
    s_cselect_b32 s47, 0, 0
    s_cselect_b32 s46, s95, s104
    s_cselect_b32 s45, s97, s99
    s_cselect_b32 s44, s96, s98
    s_lshl_b32 s83, s0, 4
    s_lshl_b32 s1, s41, 6
    s_sub_co_i32 s36, s64, s83
    s_add_co_i32 s40, vcc_hi, 0x100
    s_lshl_b32 s0, s42, 8
    s_add_co_i32 s36, s36, s1
    s_sub_co_i32 s37, s40, s0
    s_cmp_gt_i32 s36, 15
    v_writelane_b32 v0 /*v256*/, s3, 7
    s_wait_kmcnt 0x0
    s_buffer_load_b512 s[0:15], s[44:47], s37 offset:0x0 nv
    s_cselect_b32 s37, -1, 0
    s_add_co_i32 s38, s35, 0x7e
    s_cmp_gt_u32 s38, 0x7e
    s_cselect_b32 s38, -1, 0
    s_and_b32 s37, s38, s37
    s_and_b32 vcc_lo, exec_lo, s37
    s_set_vgpr_msb 0x4000
    s_cbranch_vccz .Lprimary_36016
.Lprimary_2544:
    s_ashr_i32 s103, s66, 31
    s_and_b32 s36, s87, 0x1ffffff
    s_movk_i32 s43, 0x200
    s_lshr_b32 s44, s101, 16
    s_mov_b32 s63, 0
    s_sub_co_u32 s43, s43, s63
    s_max_i32 s100, s43, 0
    s_lshr_b64 s[58:59], s[100:101], 16
    s_add_co_i32 s37, s89, 0x2080
    s_or_b32 s91, s36, 0x80000000
    s_and_b32 s62, s103, 0xffff
    s_lshl_b32 s57, s100, 16
    s_or_b32 s59, s44, 0x2000000
    s_and_b32 s39, s39, exec_lo
    s_cselect_b32 s39, s35, s75
    s_mov_b32 s88, 0xc0000001
    s_lshl_b32 s42, s42, 6
    s_sub_co_i32 s39, s39, s83
    s_mov_b32 s56, 0x7d10000
    s_mov_b32 s90, s86
    s_mov_b32 s61, s102
    s_mov_b32 s38, s86
    s_mov_b32 s36, s88
    s_add_co_i32 s42, s42, s39
    s_mov_b32 s39, s91
    tensor_load_to_lds s[88:91], s[56:63], s[16:19], s[20:23]
    s_wait_tensorcnt 0xa
    tensor_load_to_lds s[36:39], s[56:63], s[24:27], s[28:31]
    s_sub_co_i32 s19, s42, 64
    s_wait_kmcnt 0x0
    s_cmp_gt_i32 s19, 15
    s_cselect_b32 s17, -1, 0
    s_add_co_i32 s18, s35, -1
    s_cmp_lt_u32 s18, 64
    s_cselect_b32 s16, -1, 0
    s_cmp_gt_u32 s18, 63
    s_cselect_b32 s18, -1, 0
    s_and_b32 s17, s18, s17
    s_and_b32 vcc_lo, exec_lo, s17
    s_cbranch_vccz .Lprimary_36164
    s_mov_b64 s[60:61], s[102:103]
    s_mov_b32 s18, s86
.Lprimary_2756:
    s_sub_co_i32 s20, 0, s41
    s_and_b32 s16, s33, exec_lo
    s_movk_i32 s17, 0x200
    s_mov_b32 s55, 0
    s_cselect_b32 s88, 0x28000, 0
    s_sub_co_u32 s17, s17, s55
    s_max_i32 s100, s17, 0
    s_lshr_b64 s[50:51], s[100:101], 16
    s_mov_b32 s19, s91
    s_mov_b32 s53, s60
    s_mov_b32 s16, 0xc0000001
    s_mov_b32 s52, 8
    s_mov_b32 s48, 0x7d10000
    s_add_co_i32 s17, s89, 0x8200
    s_and_b32 s54, s61, 0xffff
    s_lshl_b32 s49, s100, 16
    s_mov_b32 s51, s59
    s_set_vgpr_msb 64
    v_mul_u32_u24_e32 v205 /*v461*/, 0x410, v253
    s_wait_tensorcnt 0xa
    tensor_load_to_lds s[16:19], s[48:55], s[0:3], s[4:7]
    s_add_co_i32 s17, s89, 0xa280
    s_cmp_gt_i32 s35, 0x80
    s_wait_tensorcnt 0xa
    tensor_load_to_lds s[16:19], s[48:55], s[8:11], s[12:15]
    s_cselect_b32 s0, 0, s79
    s_cselect_b32 s27, 0, 0
    s_cselect_b32 s26, s95, s104
    s_cselect_b32 s25, s97, s99
    s_cselect_b32 s24, s96, s98
    s_cselect_b32 s1, s35, s75
    s_lshl_b32 s2, s0, 8
    s_lshl_b32 s0, s0, 6
    s_sub_co_i32 s1, s1, s83
    s_sub_co_i32 s2, s40, s2
    s_add_co_i32 s19, s0, s1
    s_add_co_i32 s16, s2, 0x100
    s_buffer_load_b512 s[0:15], s[24:27], s16 offset:0x0 nv
    s_wait_tensorcnt 0x2
    s_set_vgpr_msb 0x4004
    s_barrier_signal -1
    v_or_b32_e32 v1, s88, v204 /*v460*/
    s_addk_co_i32 s19, 0xff80
    s_cmp_gt_i32 s19, 15
    v_add_nc_u32_e32 v1, v1, v205 /*v461*/
    s_cselect_b32 s16, -1, 0
    s_add_co_i32 s17, s35, 0xffffffbf
    s_cmp_lt_u32 s17, 64
    s_cselect_b32 s21, -1, 0
    s_cmp_gt_u32 s17, 63
    s_cselect_b32 s17, -1, 0
    s_barrier_wait 0xffff
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x480
    ds_load_b128 v[0:3] /*v[512:515]*/, v1
    ds_load_b128 v[4:7] /*v[516:519]*/, v1 offset:32
    ds_load_b128 v[8:11] /*v[520:523]*/, v1 offset:64
    ds_load_b128 v[12:15] /*v[524:527]*/, v1 offset:96
    ds_load_b128 v[16:19] /*v[528:531]*/, v1 offset:128
    ds_load_b128 v[20:23] /*v[532:535]*/, v1 offset:160
    ds_load_b128 v[24:27] /*v[536:539]*/, v1 offset:192
    ds_load_b128 v[28:31] /*v[540:543]*/, v1 offset:224
    ds_load_b128 v[32:35] /*v[544:547]*/, v1 offset:256
    ds_load_b128 v[36:39] /*v[548:551]*/, v1 offset:288
    ds_load_b128 v[40:43] /*v[552:555]*/, v1 offset:320
    ds_load_b128 v[44:47] /*v[556:559]*/, v1 offset:352
    ds_load_b128 v[48:51] /*v[560:563]*/, v1 offset:384
    ds_load_b128 v[52:55] /*v[564:567]*/, v1 offset:416
    ds_load_b128 v[56:59] /*v[568:571]*/, v1 offset:448
    ds_load_b128 v[60:63] /*v[572:575]*/, v1 offset:480
    ds_load_b128 v[64:67] /*v[576:579]*/, v1 offset:512
    ds_load_b128 v[68:71] /*v[580:583]*/, v1 offset:544
    ds_load_b128 v[72:75] /*v[584:587]*/, v1 offset:576
    ds_load_b128 v[76:79] /*v[588:591]*/, v1 offset:608
    ds_load_b128 v[80:83] /*v[592:595]*/, v1 offset:640
    ds_load_b128 v[84:87] /*v[596:599]*/, v1 offset:672
    ds_load_b128 v[88:91] /*v[600:603]*/, v1 offset:704
    ds_load_b128 v[92:95] /*v[604:607]*/, v1 offset:736
    ds_load_b128 v[96:99] /*v[608:611]*/, v1 offset:768
    ds_load_b128 v[100:103] /*v[612:615]*/, v1 offset:800
    ds_load_b128 v[104:107] /*v[616:619]*/, v1 offset:832
    ds_load_b128 v[108:111] /*v[620:623]*/, v1 offset:864
    ds_load_b128 v[112:115] /*v[624:627]*/, v1 offset:896
    ds_load_b128 v[116:119] /*v[628:631]*/, v1 offset:928
    ds_load_b128 v[120:123] /*v[632:635]*/, v1 offset:960
    ds_load_b128 v[124:127] /*v[636:639]*/, v1 offset:992
    s_and_b32 s16, s17, s16
    s_wait_kmcnt 0x0
    s_and_b32 vcc_lo, exec_lo, s16
    s_set_vgpr_msb 0x8000
    s_cbranch_vccz .Lprimary_36444
    s_mov_b32 s53, s60
.Lprimary_3312:
    s_movk_i32 s21, 0x200
    s_sub_co_u32 s21, s21, s55
    s_max_i32 s100, s21, 0
    s_lshr_b64 s[50:51], s[100:101], 16
    s_mov_b32 s19, s91
    s_add_co_i32 s17, s89, 0x10400
    s_mov_b32 s16, 0xc0000001
    s_mov_b32 s51, s59
    s_lshl_b32 s49, s100, 16
    s_lshl_b32 s21, s79, 8
    tensor_load_to_lds s[16:19], s[48:55], s[0:3], s[4:7]
    s_add_co_i32 s17, s89, 0x12480
    s_set_vgpr_msb 6
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[0:7] /*v[512:519]*/, v[174:181] /*v[430:437]*/, 0
    s_sub_co_i32 s63, 0x28000, s88
    s_wait_tensorcnt 0xa
    tensor_load_to_lds s[16:19], s[48:55], s[8:11], s[12:15]
    s_sub_co_i32 s21, 0x300, s21
    s_cmp_gt_i32 s35, 0xc0
    s_cselect_b32 s4, 0x300, s21
    s_cselect_b32 s3, 0, 0
    s_cselect_b32 s2, s95, s104
    s_cselect_b32 s1, s97, s99
    s_cselect_b32 s0, s96, s98
    s_add_co_i32 s4, vcc_hi, s4
    s_buffer_load_b512 s[36:51], s[0:3], s4 offset:0x0 nv
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[18:25], v[8:15] /*v[520:527]*/, v[166:173] /*v[422:429]*/, v[18:25]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[128:131] /*v[640:643]*/, v1 offset:16640
    ds_load_b128 v[132:135] /*v[644:647]*/, v1 offset:16672
    ds_load_b128 v[244:247] /*v[756:759]*/, v1 offset:17568
    ds_load_b128 v[240:243] /*v[752:755]*/, v1 offset:17536
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[16:23] /*v[528:535]*/, v[158:165] /*v[414:421]*/, v[18:25]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[136:139] /*v[648:651]*/, v1 offset:16704
    ds_load_b128 v[140:143] /*v[652:655]*/, v1 offset:16736
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[24:31] /*v[536:543]*/, v[150:157] /*v[406:413]*/, v[18:25]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[144:147] /*v[656:659]*/, v1 offset:16768
    ds_load_b128 v[148:151] /*v[660:663]*/, v1 offset:16800
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[32:39] /*v[544:551]*/, v[142:149] /*v[398:405]*/, v[18:25]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[152:155] /*v[664:667]*/, v1 offset:16832
    ds_load_b128 v[156:159] /*v[668:671]*/, v1 offset:16864
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[40:47] /*v[552:559]*/, v[134:141] /*v[390:397]*/, v[18:25]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[160:163] /*v[672:675]*/, v1 offset:16896
    ds_load_b128 v[164:167] /*v[676:679]*/, v1 offset:16928
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[48:55] /*v[560:567]*/, v[126:133] /*v[382:389]*/, v[18:25]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[168:171] /*v[680:683]*/, v1 offset:16960
    ds_load_b128 v[172:175] /*v[684:687]*/, v1 offset:16992
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[56:63] /*v[568:575]*/, v[118:125] /*v[374:381]*/, v[18:25]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[176:179] /*v[688:691]*/, v1 offset:17024
    ds_load_b128 v[180:183] /*v[692:695]*/, v1 offset:17056
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[64:71] /*v[576:583]*/, v[110:117] /*v[366:373]*/, v[18:25]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[184:187] /*v[696:699]*/, v1 offset:17088
    ds_load_b128 v[188:191] /*v[700:703]*/, v1 offset:17120
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[72:79] /*v[584:591]*/, v[102:109] /*v[358:365]*/, v[18:25]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[192:195] /*v[704:707]*/, v1 offset:17152
    ds_load_b128 v[196:199] /*v[708:711]*/, v1 offset:17184
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[80:87] /*v[592:599]*/, v[94:101] /*v[350:357]*/, v[18:25]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[200:203] /*v[712:715]*/, v1 offset:17216
    ds_load_b128 v[204:207] /*v[716:719]*/, v1 offset:17248
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[88:95] /*v[600:607]*/, v[86:93] /*v[342:349]*/, v[18:25]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[208:211] /*v[720:723]*/, v1 offset:17280
    ds_load_b128 v[212:215] /*v[724:727]*/, v1 offset:17312
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[96:103] /*v[608:615]*/, v[78:85] /*v[334:341]*/, v[18:25]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[216:219] /*v[728:731]*/, v1 offset:17344
    ds_load_b128 v[220:223] /*v[732:735]*/, v1 offset:17376
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[104:111] /*v[616:623]*/, v[70:77] /*v[326:333]*/, v[18:25]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[224:227] /*v[736:739]*/, v1 offset:17408
    ds_load_b128 v[228:231] /*v[740:743]*/, v1 offset:17440
    s_set_vgpr_msb 0x8002
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[112:119] /*v[624:631]*/, v[244:251], v[18:25]
    s_set_vgpr_msb 0x280
    ds_load_b128 v[232:235] /*v[744:747]*/, v1 offset:17472
    ds_load_b128 v[236:239] /*v[748:751]*/, v1 offset:17504
    s_set_vgpr_msb 0x8002
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[18:25], v[120:127] /*v[632:639]*/, v[236:243], v[18:25]
    s_set_vgpr_msb 0x280
    ds_load_b128 v[252:255] /*v[764:767]*/, v1 offset:17632
    ds_load_b128 v[248:251] /*v[760:763]*/, v1 offset:17600
    s_set_vgpr_msb 0x8016
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[26:33], v[128:135] /*v[640:647]*/, v[174:181] /*v[430:437]*/, 0
    v_add3_u32 v2, s63, v204 /*v460*/, v205 /*v461*/
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x1680
    ds_load_b128 v[4:7] /*v[516:519]*/, v2 offset:32
    ds_load_b128 v[0:3] /*v[512:515]*/, v2
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[26:33], v[136:143] /*v[648:655]*/, v[166:173] /*v[422:429]*/, v[26:33]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[8:11] /*v[520:523]*/, v2 offset:64
    ds_load_b128 v[12:15] /*v[524:527]*/, v2 offset:96
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[26:33], v[144:151] /*v[656:663]*/, v[158:165] /*v[414:421]*/, v[26:33]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[16:19] /*v[528:531]*/, v2 offset:128
    ds_load_b128 v[20:23] /*v[532:535]*/, v2 offset:160
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[26:33], v[152:159] /*v[664:671]*/, v[150:157] /*v[406:413]*/, v[26:33]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[24:27] /*v[536:539]*/, v2 offset:192
    ds_load_b128 v[28:31] /*v[540:543]*/, v2 offset:224
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[26:33], v[160:167] /*v[672:679]*/, v[142:149] /*v[398:405]*/, v[26:33]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[32:35] /*v[544:547]*/, v2 offset:256
    ds_load_b128 v[36:39] /*v[548:551]*/, v2 offset:288
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[26:33], v[168:175] /*v[680:687]*/, v[134:141] /*v[390:397]*/, v[26:33]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[40:43] /*v[552:555]*/, v2 offset:320
    ds_load_b128 v[44:47] /*v[556:559]*/, v2 offset:352
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[26:33], v[176:183] /*v[688:695]*/, v[126:133] /*v[382:389]*/, v[26:33]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[48:51] /*v[560:563]*/, v2 offset:384
    ds_load_b128 v[52:55] /*v[564:567]*/, v2 offset:416
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[26:33], v[184:191] /*v[696:703]*/, v[118:125] /*v[374:381]*/, v[26:33]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[56:59] /*v[568:571]*/, v2 offset:448
    ds_load_b128 v[60:63] /*v[572:575]*/, v2 offset:480
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[26:33], v[192:199] /*v[704:711]*/, v[110:117] /*v[366:373]*/, v[26:33]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[64:67] /*v[576:579]*/, v2 offset:512
    ds_load_b128 v[68:71] /*v[580:583]*/, v2 offset:544
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[26:33], v[200:207] /*v[712:719]*/, v[102:109] /*v[358:365]*/, v[26:33]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[72:75] /*v[584:587]*/, v2 offset:576
    ds_load_b128 v[76:79] /*v[588:591]*/, v2 offset:608
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[26:33], v[208:215] /*v[720:727]*/, v[94:101] /*v[350:357]*/, v[26:33]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[80:83] /*v[592:595]*/, v2 offset:640
    ds_load_b128 v[84:87] /*v[596:599]*/, v2 offset:672
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[26:33], v[216:223] /*v[728:735]*/, v[86:93] /*v[342:349]*/, v[26:33]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[88:91] /*v[600:603]*/, v2 offset:704
    ds_load_b128 v[92:95] /*v[604:607]*/, v2 offset:736
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[26:33], v[224:231] /*v[736:743]*/, v[78:85] /*v[334:341]*/, v[26:33]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[96:99] /*v[608:611]*/, v2 offset:768
    ds_load_b128 v[100:103] /*v[612:615]*/, v2 offset:800
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[26:33], v[232:239] /*v[744:751]*/, v[70:77] /*v[326:333]*/, v[26:33]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[104:107] /*v[616:619]*/, v2 offset:832
    ds_load_b128 v[108:111] /*v[620:623]*/, v2 offset:864
    s_set_vgpr_msb 0x8002
    v_wmma_f32_16x16x32_bf16 v[26:33], v[240:247] /*v[752:759]*/, v[244:251], v[26:33]
    s_set_vgpr_msb 0x280
    ds_load_b128 v[112:115] /*v[624:627]*/, v2 offset:896
    ds_load_b128 v[116:119] /*v[628:631]*/, v2 offset:928
    s_set_vgpr_msb 0x8002
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[26:33], v[248:255] /*v[760:767]*/, v[236:243], v[26:33]
    s_set_vgpr_msb 0x280
    ds_load_b128 v[120:123] /*v[632:635]*/, v2 offset:960
    ds_load_b128 v[124:127] /*v[636:639]*/, v2 offset:992
    ds_load_b128 v[128:131] /*v[640:643]*/, v2 offset:16640
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[0:7] /*v[512:519]*/, v[174:181] /*v[430:437]*/, 0
    s_set_vgpr_msb 0x680
    ds_load_b128 v[132:135] /*v[644:647]*/, v2 offset:16672
    s_wait_alu depctr_va_vdst(14)
    ds_load_b128 v[136:139] /*v[648:651]*/, v2 offset:16704
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[8:15] /*v[520:527]*/, v[166:173] /*v[422:429]*/, v[34:41]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[140:143] /*v[652:655]*/, v2 offset:16736
    ds_load_b128 v[144:147] /*v[656:659]*/, v2 offset:16768
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[16:23] /*v[528:535]*/, v[158:165] /*v[414:421]*/, v[34:41]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[148:151] /*v[660:663]*/, v2 offset:16800
    s_wait_alu depctr_va_vdst(14)
    ds_load_b128 v[152:155] /*v[664:667]*/, v2 offset:16832
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[24:31] /*v[536:543]*/, v[150:157] /*v[406:413]*/, v[34:41]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[156:159] /*v[668:671]*/, v2 offset:16864
    ds_load_b128 v[160:163] /*v[672:675]*/, v2 offset:16896
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[32:39] /*v[544:551]*/, v[142:149] /*v[398:405]*/, v[34:41]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[164:167] /*v[676:679]*/, v2 offset:16928
    s_wait_alu depctr_va_vdst(14)
    ds_load_b128 v[168:171] /*v[680:683]*/, v2 offset:16960
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[40:47] /*v[552:559]*/, v[134:141] /*v[390:397]*/, v[34:41]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[172:175] /*v[684:687]*/, v2 offset:16992
    ds_load_b128 v[176:179] /*v[688:691]*/, v2 offset:17024
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[48:55] /*v[560:567]*/, v[126:133] /*v[382:389]*/, v[34:41]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[180:183] /*v[692:695]*/, v2 offset:17056
    s_wait_alu depctr_va_vdst(14)
    ds_load_b128 v[184:187] /*v[696:699]*/, v2 offset:17088
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[56:63] /*v[568:575]*/, v[118:125] /*v[374:381]*/, v[34:41]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[188:191] /*v[700:703]*/, v2 offset:17120
    ds_load_b128 v[192:195] /*v[704:707]*/, v2 offset:17152
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[64:71] /*v[576:583]*/, v[110:117] /*v[366:373]*/, v[34:41]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[196:199] /*v[708:711]*/, v2 offset:17184
    s_wait_alu depctr_va_vdst(14)
    ds_load_b128 v[200:203] /*v[712:715]*/, v2 offset:17216
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[72:79] /*v[584:591]*/, v[102:109] /*v[358:365]*/, v[34:41]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[204:207] /*v[716:719]*/, v2 offset:17248
    ds_load_b128 v[208:211] /*v[720:723]*/, v2 offset:17280
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[80:87] /*v[592:599]*/, v[94:101] /*v[350:357]*/, v[34:41]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[212:215] /*v[724:727]*/, v2 offset:17312
    s_wait_alu depctr_va_vdst(14)
    ds_load_b128 v[216:219] /*v[728:731]*/, v2 offset:17344
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[88:95] /*v[600:607]*/, v[86:93] /*v[342:349]*/, v[34:41]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[220:223] /*v[732:735]*/, v2 offset:17376
    ds_load_b128 v[224:227] /*v[736:739]*/, v2 offset:17408
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[96:103] /*v[608:615]*/, v[78:85] /*v[334:341]*/, v[34:41]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[228:231] /*v[740:743]*/, v2 offset:17440
    s_wait_alu depctr_va_vdst(14)
    ds_load_b128 v[232:235] /*v[744:747]*/, v2 offset:17472
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[104:111] /*v[616:623]*/, v[70:77] /*v[326:333]*/, v[34:41]
    s_set_vgpr_msb 0x680
    ds_load_b128 v[236:239] /*v[748:751]*/, v2 offset:17504
    ds_load_b128 v[240:243] /*v[752:755]*/, v2 offset:17536
    s_set_vgpr_msb 0x8002
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[112:119] /*v[624:631]*/, v[244:251], v[34:41]
    s_set_vgpr_msb 0x280
    ds_load_b128 v[244:247] /*v[756:759]*/, v2 offset:17568
    s_wait_alu depctr_va_vdst(14)
    ds_load_b128 v[248:251] /*v[760:763]*/, v2 offset:17600
    s_set_vgpr_msb 0x8002
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[34:41], v[120:127] /*v[632:639]*/, v[236:243], v[34:41]
    s_set_vgpr_msb 0x280
    ds_load_b128 v[252:255] /*v[764:767]*/, v2 offset:17632
    s_set_vgpr_msb 0x8006
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[42:49], v[128:135] /*v[640:647]*/, v[174:181] /*v[430:437]*/, 0
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[42:49], v[136:143] /*v[648:655]*/, v[166:173] /*v[422:429]*/, v[42:49]
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[42:49], v[144:151] /*v[656:663]*/, v[158:165] /*v[414:421]*/, v[42:49]
    s_wait_dscnt 0x18
    v_wmma_f32_16x16x32_bf16 v[42:49], v[152:159] /*v[664:671]*/, v[150:157] /*v[406:413]*/, v[42:49]
    s_wait_dscnt 0x16
    v_wmma_f32_16x16x32_bf16 v[42:49], v[160:167] /*v[672:679]*/, v[142:149] /*v[398:405]*/, v[42:49]
    s_wait_dscnt 0x14
    v_wmma_f32_16x16x32_bf16 v[42:49], v[168:175] /*v[680:687]*/, v[134:141] /*v[390:397]*/, v[42:49]
    s_wait_dscnt 0x12
    v_wmma_f32_16x16x32_bf16 v[42:49], v[176:183] /*v[688:695]*/, v[126:133] /*v[382:389]*/, v[42:49]
    s_wait_dscnt 0x10
    v_wmma_f32_16x16x32_bf16 v[42:49], v[184:191] /*v[696:703]*/, v[118:125] /*v[374:381]*/, v[42:49]
    s_wait_dscnt 0xe
    v_wmma_f32_16x16x32_bf16 v[42:49], v[192:199] /*v[704:711]*/, v[110:117] /*v[366:373]*/, v[42:49]
    s_wait_dscnt 0xc
    v_wmma_f32_16x16x32_bf16 v[42:49], v[200:207] /*v[712:719]*/, v[102:109] /*v[358:365]*/, v[42:49]
    s_wait_dscnt 0xa
    v_wmma_f32_16x16x32_bf16 v[42:49], v[208:215] /*v[720:727]*/, v[94:101] /*v[350:357]*/, v[42:49]
    s_wait_dscnt 0x8
    v_wmma_f32_16x16x32_bf16 v[42:49], v[216:223] /*v[728:735]*/, v[86:93] /*v[342:349]*/, v[42:49]
    s_wait_dscnt 0x6
    v_wmma_f32_16x16x32_bf16 v[42:49], v[224:231] /*v[736:743]*/, v[78:85] /*v[334:341]*/, v[42:49]
    s_wait_dscnt 0x4
    v_wmma_f32_16x16x32_bf16 v[42:49], v[232:239] /*v[744:751]*/, v[70:77] /*v[326:333]*/, v[42:49]
    s_set_vgpr_msb 0x602
    s_wait_dscnt 0x2
    v_wmma_f32_16x16x32_bf16 v[42:49], v[240:247] /*v[752:759]*/, v[244:251], v[42:49]
    s_wait_dscnt 0x0
    v_wmma_f32_16x16x32_bf16 v[42:49], v[248:255] /*v[760:767]*/, v[236:243], v[42:49]
    s_set_vgpr_msb 0x240
    v_writelane_b32 v0 /*v256*/, s66, 8
    s_lshl_b32 s0, s20, 6
    s_add_co_i32 s1, s0, 64
    s_cmp_le_i32 s1, s64
    v_writelane_b32 v0 /*v256*/, s67, 9
    s_set_vgpr_msb 0x4000
    s_cbranch_scc0 .Lprimary_36732
.Lprimary_5456:
    s_set_vgpr_msb 0x41
    v_readlane_b32 s0, v0 /*v256*/, 8
    v_readlane_b32 s1, v0 /*v256*/, 9
    v_and_b32_e32 v206 /*v462*/, 7, v0
    s_mov_b32 s2, 0x8200
    s_add_co_i32 s8, s88, 0x8200
    s_add_co_i32 s80, s63, 0x8200
    s_mul_f32 s52, s1, 0x3fb8aa3b
    s_wait_alu depctr_vm_vsrc(0)
    s_set_vgpr_msb 0x4100
    v_bfe_u32 v2, v0, 3, 1
    s_wait_tensorcnt 0x2
    s_set_vgpr_msb 0x80
    s_barrier_signal -1
    s_barrier_wait 0xffff
    ds_load_b128 v[0:3] /*v[512:515]*/, v1 offset:33280
    ds_load_b128 v[4:7] /*v[516:519]*/, v1 offset:33312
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
    v_lshlrev_b32_e32 v207 /*v463*/, 6, v2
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
    ds_load_b128 v[12:15] /*v[524:527]*/, v1 offset:33376
    ds_load_b128 v[8:11] /*v[520:523]*/, v1 offset:33344
    s_set_vgpr_msb 0x8000
    v_max3_num_f32 v13, v4, v41, v5
    s_set_vgpr_msb 0x80
    ds_load_b128 v[20:23] /*v[532:535]*/, v1 offset:33440
    ds_load_b128 v[16:19] /*v[528:531]*/, v1 offset:33408
    s_set_vgpr_msb 0x8002
    s_wait_dscnt 0x4
    v_mov_b64_e32 v[4:5], v[2:3] /*v[514:515]*/
    s_set_vgpr_msb 0x200
    v_max_num_f32_e32 v50, v11, v10
    s_set_vgpr_msb 2
    v_mov_b64_e32 v[2:3], v[0:1] /*v[512:513]*/
    s_set_vgpr_msb 0x200
    v_max_num_f32_e32 v51, v13, v12
    s_set_vgpr_msb 2
    v_mov_b64_e32 v[6:7], v[4:5] /*v[516:517]*/
    v_mov_b64_e32 v[8:9], v[6:7] /*v[518:519]*/
    s_set_vgpr_msb 0x280
    v_mov_b16_e64 v2.l /*v514.l*/, v4.l
    s_set_vgpr_msb 0x8000
    v_lshrrev_b32_e32 v4, 16, v4
    v_max3_num_f32 v50, v50, v51, 0xff7fffff
    s_set_vgpr_msb 0x80
    v_mov_b16_e64 v0.l /*v512.l*/, v2.l
    s_set_vgpr_msb 0x8000
    v_lshrrev_b32_e32 v2, 16, v2
    s_set_vgpr_msb 0x80
    v_mov_b16_e64 v1.l /*v513.l*/, v3.l
    v_mov_b16_e64 v2.h /*v514.h*/, v4.l op_sel:[0,1]
    s_set_vgpr_msb 0x8000
    v_permlane_xor_b32 v51, v50, 16, 32
    v_lshrrev_b32_e32 v3, 16, v3
    s_set_vgpr_msb 0x80
    v_mov_b16_e64 v0.h /*v512.h*/, v2.l op_sel:[0,1]
    ds_load_b128 v[28:31] /*v[540:543]*/, v1 offset:33504
    ds_load_b128 v[24:27] /*v[536:539]*/, v1 offset:33472
    ds_load_b128 v[32:35] /*v[544:547]*/, v1 offset:33536
    ds_load_b128 v[36:39] /*v[548:551]*/, v1 offset:33568
    s_set_vgpr_msb 0x8000
    v_max_num_f32_e32 v4, v51, v51
    s_set_vgpr_msb 0x80
    v_mov_b16_e64 v1.h /*v513.h*/, v3.l op_sel:[0,1]
    ds_load_b128 v[40:43] /*v[552:555]*/, v1 offset:33600
    ds_load_b128 v[44:47] /*v[556:559]*/, v1 offset:33632
    ds_load_b128 v[48:51] /*v[560:563]*/, v1 offset:33664
    ds_load_b128 v[52:55] /*v[564:567]*/, v1 offset:33696
    ds_load_b128 v[56:59] /*v[568:571]*/, v1 offset:33728
    ds_load_b128 v[60:63] /*v[572:575]*/, v1 offset:33760
    ds_load_b128 v[64:67] /*v[576:579]*/, v1 offset:33792
    ds_load_b128 v[68:71] /*v[580:583]*/, v1 offset:33824
    ds_load_b128 v[72:75] /*v[584:587]*/, v1 offset:33856
    ds_load_b128 v[76:79] /*v[588:591]*/, v1 offset:33888
    ds_load_b128 v[80:83] /*v[592:595]*/, v1 offset:33920
    ds_load_b128 v[84:87] /*v[596:599]*/, v1 offset:33952
    ds_load_b128 v[88:91] /*v[600:603]*/, v1 offset:33984
    ds_load_b128 v[92:95] /*v[604:607]*/, v1 offset:34016
    ds_load_b128 v[96:99] /*v[608:611]*/, v1 offset:34048
    ds_load_b128 v[100:103] /*v[612:615]*/, v1 offset:34080
    ds_load_b128 v[104:107] /*v[616:619]*/, v1 offset:34112
    ds_load_b128 v[108:111] /*v[620:623]*/, v1 offset:34144
    ds_load_b128 v[112:115] /*v[624:627]*/, v1 offset:34176
    ds_load_b128 v[116:119] /*v[628:631]*/, v1 offset:34208
    ds_load_b128 v[120:123] /*v[632:635]*/, v1 offset:34240
    ds_load_b128 v[124:127] /*v[636:639]*/, v1 offset:34272
    s_set_vgpr_msb 0x8000
    v_max_num_f32_e32 v2, v50, v4
    s_set_vgpr_msb 0x80
    v_mov_b16_e64 v4.l /*v516.l*/, v6.l
    v_mov_b16_e64 v3.l /*v515.l*/, v5.l
    s_set_vgpr_msb 0x8002
    v_dual_lshrrev_b32 v6, 16, v6 :: v_dual_lshrrev_b32 v5, 16, v5
    v_dual_mul_f32 v3, s52, v2 :: v_dual_fmaak_f32 v2, s52, v2, 0x7f7fffff
    s_wait_dscnt 0x1c
    v_mov_b64_e32 v[10:11], v[8:9] /*v[520:521]*/
    s_set_vgpr_msb 0x280
    v_mov_b16_e64 v4.h /*v516.h*/, v6.l op_sel:[0,1]
    v_mov_b16_e64 v3.h /*v515.h*/, v5.l op_sel:[0,1]
    s_set_vgpr_msb 0x8002
    v_mov_b64_e32 v[12:13], v[10:11] /*v[522:523]*/
    v_cmp_ge_f32_e32 vcc_lo, 0x41000000, v2
    v_max_num_f32_e32 v2, 0xff7fffff, v3
    v_mov_b64_e32 v[14:15], v[12:13] /*v[524:525]*/
    v_mov_b64_e32 v[16:17], v[14:15] /*v[526:527]*/
    s_set_vgpr_msb 0x280
    v_mov_b16_e64 v7.l /*v519.l*/, v9.l
    s_cmp_eq_u32 vcc_lo, exec_lo
    v_mov_b16_e64 v6.l /*v518.l*/, v8.l
    s_cselect_b32 s0, -1, 0
    v_mov_b16_e64 v5.l /*v517.l*/, v7.l
    s_set_vgpr_msb 0x8000
    v_cndmask_b32_e64 v252, v2, 0xff7fffff, s0
    s_set_vgpr_msb 0x80
    v_mov_b16_e64 v15.l /*v527.l*/, v17.l
    v_mov_b16_e64 v14.l /*v526.l*/, v16.l
    v_mov_b16_e64 v13.l /*v525.l*/, v15.l
    v_mov_b16_e64 v12.l /*v524.l*/, v14.l
    s_wait_alu depctr_vm_vsrc(0)
    s_set_vgpr_msb 0x8000
    v_fma_f32 v1, v18, s52, -v252
    v_fma_f32 v2, v19, s52, -v252
    v_fma_f32 v3, v20, s52, -v252
    v_fma_f32 v4, v21, s52, -v252
    v_fma_f32 v5, v22, s52, -v252
    v_exp_f32_e32 v254, v1
    v_fma_f32 v6, v23, s52, -v252
    v_exp_f32_e32 v1, v2
    v_nop
    v_fma_f32 v2, v24, s52, -v252
    s_set_vgpr_msb 64
    v_exp_f32_e32 v66 /*v322*/, v3
    v_nop
    s_set_vgpr_msb 0x4000
    v_fma_f32 v3, v25, s52, -v252
    s_set_vgpr_msb 64
    v_exp_f32_e32 v67 /*v323*/, v4
    v_nop
    s_set_vgpr_msb 0x4000
    v_fma_f32 v4, v26, s52, -v252
    v_exp_f32_e32 v226, v2
    v_nop
    v_fma_f32 v2, v29, s52, -v252
    s_set_vgpr_msb 64
    v_exp_f32_e32 v68 /*v324*/, v5
    v_nop
    s_set_vgpr_msb 0x4000
    v_fma_f32 v5, v27, s52, -v252
    s_set_vgpr_msb 64
    v_exp_f32_e32 v69 /*v325*/, v6
    v_nop
    s_set_vgpr_msb 0x4000
    v_fma_f32 v6, v28, s52, -v252
    v_exp_f32_e32 v233, v2
    v_nop
    v_sub_f32_e32 v2, 0xff7fffff, v252
    v_exp_f32_e32 v227, v3
    v_nop
    v_fma_f32 v3, v30, s52, -v252
    v_exp_f32_e32 v228, v4
    v_nop
    v_fma_f32 v4, v31, s52, -v252
    v_exp_f32_e32 v2, v2
    s_set_vgpr_msb 0x80
    v_mov_b16_e64 v11.l /*v523.l*/, v13.l
    s_set_vgpr_msb 0x8000
    v_exp_f32_e32 v229, v5
    v_nop
    v_fma_f32 v5, v32, s52, -v252
    v_exp_f32_e32 v234, v6
    v_nop
    v_fma_f32 v6, v33, s52, -v252
    s_set_vgpr_msb 0x80
    v_mov_b16_e64 v10.l /*v522.l*/, v12.l
    v_mov_b16_e64 v9.l /*v521.l*/, v11.l
    s_set_vgpr_msb 0x8000
    v_mul_f32_e32 v2, 0, v2
    s_set_vgpr_msb 0x80
    v_mov_b16_e64 v8.l /*v520.l*/, v10.l
    s_set_vgpr_msb 0x8000
    v_dual_lshrrev_b32 v17, 16, v17 :: v_dual_lshrrev_b32 v16, 16, v16
    v_lshrrev_b32_e32 v15, 16, v15
    s_set_vgpr_msb 64
    v_cndmask_b32_e64 v34 /*v290*/, v2, 0, s0
    s_set_vgpr_msb 0x4000
    v_dual_lshrrev_b32 v14, 16, v14 :: v_dual_lshrrev_b32 v13, 16, v13
    v_dual_lshrrev_b32 v12, 16, v12 :: v_dual_lshrrev_b32 v11, 16, v11
    s_set_vgpr_msb 0x41
    v_dual_mov_b32 v35 /*v291*/, v34 /*v290*/ :: v_dual_mov_b32 v36 /*v292*/, v34 /*v290*/
    v_dual_mov_b32 v37 /*v293*/, v34 /*v290*/ :: v_dual_mov_b32 v38 /*v294*/, v34 /*v290*/
    v_dual_mov_b32 v39 /*v295*/, v34 /*v290*/ :: v_dual_mov_b32 v40 /*v296*/, v34 /*v290*/
    v_dual_mov_b32 v41 /*v297*/, v34 /*v290*/ :: v_dual_mov_b32 v42 /*v298*/, v34 /*v290*/
    v_dual_mov_b32 v43 /*v299*/, v34 /*v290*/ :: v_dual_mov_b32 v44 /*v300*/, v34 /*v290*/
    v_dual_mov_b32 v45 /*v301*/, v34 /*v290*/ :: v_dual_mov_b32 v46 /*v302*/, v34 /*v290*/
    v_dual_mov_b32 v47 /*v303*/, v34 /*v290*/ :: v_dual_mov_b32 v48 /*v304*/, v34 /*v290*/
    v_dual_mov_b32 v49 /*v305*/, v34 /*v290*/ :: v_dual_mov_b32 v50 /*v306*/, v34 /*v290*/
    v_dual_mov_b32 v51 /*v307*/, v34 /*v290*/ :: v_dual_mov_b32 v52 /*v308*/, v34 /*v290*/
    v_dual_mov_b32 v53 /*v309*/, v34 /*v290*/ :: v_dual_mov_b32 v54 /*v310*/, v34 /*v290*/
    v_dual_mov_b32 v55 /*v311*/, v34 /*v290*/ :: v_dual_mov_b32 v56 /*v312*/, v34 /*v290*/
    v_dual_mov_b32 v57 /*v313*/, v34 /*v290*/ :: v_dual_mov_b32 v58 /*v314*/, v34 /*v290*/
    v_dual_mov_b32 v59 /*v315*/, v34 /*v290*/ :: v_dual_mov_b32 v60 /*v316*/, v34 /*v290*/
    v_dual_mov_b32 v61 /*v317*/, v34 /*v290*/ :: v_dual_mov_b32 v62 /*v318*/, v34 /*v290*/
    v_dual_mov_b32 v63 /*v319*/, v34 /*v290*/ :: v_dual_mov_b32 v64 /*v320*/, v34 /*v290*/
    v_mov_b32_e32 v65 /*v321*/, v34 /*v290*/
    s_set_vgpr_msb 0x4100
    v_dual_lshrrev_b32 v10, 16, v10 :: v_dual_lshrrev_b32 v9, 16, v9
    v_dual_lshrrev_b32 v8, 16, v8 :: v_dual_lshrrev_b32 v7, 16, v7
    v_exp_f32_e32 v232, v3
    s_set_vgpr_msb 1
    v_mov_b64_e32 v[162:163], v[34:35] /*v[290:291]*/
    s_set_vgpr_msb 0x100
    v_exp_f32_e32 v235, v4
    s_set_vgpr_msb 1
    v_mov_b64_e32 v[164:165], v[36:37] /*v[292:293]*/
    s_set_vgpr_msb 0x100
    v_exp_f32_e32 v230, v5
    s_set_vgpr_msb 1
    v_mov_b64_e32 v[166:167], v[38:39] /*v[294:295]*/
    s_set_vgpr_msb 0x100
    v_exp_f32_e32 v231, v6
    s_set_vgpr_msb 1
    v_mov_b64_e32 v[168:169], v[40:41] /*v[296:297]*/
    v_mov_b64_e32 v[170:171], v[42:43] /*v[298:299]*/
    v_mov_b64_e32 v[172:173], v[44:45] /*v[300:301]*/
    v_mov_b64_e32 v[174:175], v[46:47] /*v[302:303]*/
    v_mov_b64_e32 v[176:177], v[48:49] /*v[304:305]*/
    v_mov_b64_e32 v[178:179], v[50:51] /*v[306:307]*/
    v_mov_b64_e32 v[180:181], v[52:53] /*v[308:309]*/
    v_mov_b64_e32 v[182:183], v[54:55] /*v[310:311]*/
    v_mov_b64_e32 v[184:185], v[56:57] /*v[312:313]*/
    v_mov_b64_e32 v[186:187], v[58:59] /*v[314:315]*/
    v_mov_b64_e32 v[188:189], v[60:61] /*v[316:317]*/
    v_mov_b64_e32 v[190:191], v[62:63] /*v[318:319]*/
    v_mov_b64_e32 v[192:193], v[64:65] /*v[320:321]*/
    s_mov_b32 s53, s52
    s_set_vgpr_msb 0x144
    v_mul_u32_u24_e32 v208 /*v464*/, 0x1040, v1 /*v257*/
    s_set_vgpr_msb 0x4480
    v_mov_b16_e64 v15.h /*v527.h*/, v17.l op_sel:[0,1]
    v_mov_b16_e64 v14.h /*v526.h*/, v16.l op_sel:[0,1]
    v_mov_b16_e64 v13.h /*v525.h*/, v15.l op_sel:[0,1]
    v_mov_b16_e64 v12.h /*v524.h*/, v14.l op_sel:[0,1]
    v_mov_b16_e64 v11.h /*v523.h*/, v13.l op_sel:[0,1]
    v_mov_b16_e64 v10.h /*v522.h*/, v12.l op_sel:[0,1]
    v_mov_b16_e64 v9.h /*v521.h*/, v11.l op_sel:[0,1]
    v_mov_b16_e64 v8.h /*v520.h*/, v10.l op_sel:[0,1]
    v_mov_b16_e64 v7.h /*v519.h*/, v9.l op_sel:[0,1]
    v_mov_b16_e64 v6.h /*v518.h*/, v8.l op_sel:[0,1]
    v_mov_b16_e64 v5.h /*v517.h*/, v7.l op_sel:[0,1]
    s_set_vgpr_msb 0x8040
    v_pk_fma_f32 v[202:203] /*v[458:459]*/, v[34:35], s[52:53], v[252:253] op_sel_hi:[1,0,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    v_pk_fma_f32 v[200:201] /*v[456:457]*/, v[36:37], s[52:53], v[252:253] op_sel_hi:[1,0,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    v_pk_fma_f32 v[198:199] /*v[454:455]*/, v[38:39], s[52:53], v[252:253] op_sel_hi:[1,0,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    v_pk_fma_f32 v[196:197] /*v[452:453]*/, v[40:41], s[52:53], v[252:253] op_sel_hi:[1,0,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    v_pk_fma_f32 v[194:195] /*v[450:451]*/, v[42:43], s[52:53], v[252:253] op_sel_hi:[1,0,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    v_pk_fma_f32 v[192:193] /*v[448:449]*/, v[44:45], s[52:53], v[252:253] op_sel_hi:[1,0,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    v_pk_fma_f32 v[190:191] /*v[446:447]*/, v[46:47], s[52:53], v[252:253] op_sel_hi:[1,0,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    v_pk_fma_f32 v[188:189] /*v[444:445]*/, v[48:49], s[52:53], v[252:253] op_sel_hi:[1,0,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_cmp_lt_u32 s93, 3
    s_set_vgpr_msb 0x4000
    s_cbranch_scc1 .Lprimary_24588
    s_set_vgpr_msb 64
    v_writelane_b32 v0 /*v256*/, s65, 10
    s_cmp_gt_i32 s75, 0
    v_lshrrev_b32_e32 v35 /*v291*/, 1, v0
    s_cselect_b32 s10, -1, 0
    v_mov_b32_e32 v182 /*v438*/, v1
    s_set_vgpr_msb 0x4015
    v_readlane_b32 s0, v0 /*v256*/, 4
    v_mad_u32_u24 v1, 0x208, v206 /*v462*/, v207 /*v463*/
    s_set_vgpr_msb 0x1540
    v_mov_b32_e32 v187 /*v443*/, v232
    s_set_vgpr_msb 0x4004
    v_and_b32_e32 v232, 8, v35 /*v291*/
    s_set_vgpr_msb 0x440
    v_mov_b64_e32 v[32:33] /*v[288:289]*/, v[192:193]
    s_xor_b32 s0, s0, 32
    s_and_b32 s1, s33, exec_lo
    s_cselect_b32 s1, 1, 0
    s_sub_co_i32 s0, 0, s0
    v_mov_b64_e32 v[30:31] /*v[286:287]*/, v[190:191]
    v_writelane_b32 v0 /*v256*/, s0, 11
    s_lshl_b32 s0, s1, 1
    v_mov_b64_e32 v[28:29] /*v[284:285]*/, v[188:189]
    s_and_not1_b32 s0, 2, s0
    v_mov_b64_e32 v[26:27] /*v[282:283]*/, v[186:187]
    s_lshl_b32 s0, s0, 4
    v_mov_b64_e32 v[24:25] /*v[280:281]*/, v[184:185]
    s_sub_co_i32 s0, 0, s0
    v_mov_b64_e32 v[22:23] /*v[278:279]*/, v[182:183]
    v_writelane_b32 v0 /*v256*/, s0, 12
    s_and_b32 s0, s33, exec_lo
    s_cselect_b32 s0, 1, 0
    v_mov_b64_e32 v[20:21] /*v[276:277]*/, v[180:181]
    s_lshl_b32 s0, s0, 5
    v_mov_b64_e32 v[18:19] /*v[274:275]*/, v[178:179]
    s_sub_co_i32 s0, 0, s0
    v_mov_b64_e32 v[16:17] /*v[272:273]*/, v[176:177]
    v_mov_b64_e32 v[14:15] /*v[270:271]*/, v[174:175]
    v_mov_b64_e32 v[12:13] /*v[268:269]*/, v[172:173]
    v_mov_b64_e32 v[10:11] /*v[266:267]*/, v[170:171]
    v_mov_b64_e32 v[8:9] /*v[264:265]*/, v[168:169]
    v_mov_b64_e32 v[6:7] /*v[262:263]*/, v[166:167]
    v_mov_b64_e32 v[4:5] /*v[260:261]*/, v[164:165]
    v_mov_b64_e32 v[2:3] /*v[258:259]*/, v[162:163]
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
    s_set_vgpr_msb 0x41
    v_mov_b32_e32 v183 /*v439*/, v66 /*v322*/
    s_set_vgpr_msb 0x4101
    v_mov_b32_e32 v255, v67 /*v323*/
    s_set_vgpr_msb 0x141
    v_mov_b32_e32 v185 /*v441*/, v68 /*v324*/
    s_set_vgpr_msb 0x4140
    v_mov_b32_e32 v186 /*v442*/, v233
    s_set_vgpr_msb 0x4004
    v_add_lshl_u32 v1, v1, v208 /*v464*/, 1
    s_set_vgpr_msb 0x440
    v_writelane_b32 v0 /*v256*/, s0, 13
    v_sub_nc_u32_e32 v35 /*v291*/, 0, v232
    s_mov_b32 s71, 0
    s_mov_b32 s81, 2
    s_mov_b32 s68, 8
    s_movk_i32 s90, 0xc0
    s_mov_b32 s91, -4
    s_mov_b32 s56, 0xc0000001
    s_movk_i32 s102, 0x200
    s_mov_b32 s64, 0x7d10000
    s_mov_b32 s54, 2
    s_sub_co_i32 s7, 0, s79
    s_add_co_i32 s33, vcc_hi, 0x400
    s_mov_b32 s55, s71
    s_set_vgpr_msb 0x4000
.Lprimary_7876:
    s_add_co_i32 s0, s81, 1
    s_add_co_i32 s84, s7, s81
    s_cmp_lt_i32 s0, s79
    s_wait_kmcnt 0x0
    s_cselect_b32 s1, 0, s79
    s_cselect_b32 s0, s35, s75
    s_add_co_i32 s1, s1, s91
    s_sub_co_i32 s0, s0, s83
    s_lshl_b32 s1, s1, 6
    s_add_co_i32 s0, s1, s0
    s_add_co_i32 s0, s0, 64
    s_cmp_lt_i32 s0, 16
    s_cselect_b32 s3, -1, 0
    s_cmp_eq_u32 s84, -1
    s_cselect_b32 s1, -1, 0
    s_or_b32 s3, s3, s1
    s_and_b32 s3, s3, exec_lo
    s_cselect_b32 s3, 1, 0
    s_cmp_lg_u32 s3, 1
    s_cbranch_scc0 .Lprimary_20352
.Lprimary_7956:
    s_add_co_i32 s1, s54, 1
    s_and_b32 s3, s87, 0x1ffffff
    s_and_b32 s1, s1, 3
    s_lshr_b32 s5, s101, 16
    s_mul_i32 s1, s1, 0x8200
    s_sub_co_u32 s0, s102, s71
    s_max_i32 s100, s0, 0
    s_lshr_b64 s[66:67], s[100:101], 16
    s_mov_b32 s58, s86
    s_mov_b32 s69, s60
    s_and_b32 s70, s61, 0xffff
    s_or_b32 s59, s3, 0x80000000
    s_lshl_b32 s65, s100, 16
    s_or_b32 s67, s5, 0x2000000
    s_add_co_i32 s57, s89, s1
    s_add_co_i32 s4, s81, 2
    tensor_load_to_lds s[56:59], s[64:71], s[36:39], s[40:43]
    s_addk_co_i32 s57, 0x2080
    s_set_vgpr_msb 0x46
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[0:7] /*v[512:519]*/, v[174:181] /*v[430:437]*/, 0
    s_add_co_i32 s0, s81, -1
    s_set_vgpr_msb 0x4601
    v_exp_f32_e32 v232, v202 /*v458*/
    s_cmp_lt_i32 s4, s79
    s_cselect_b32 s39, -1, 0
    s_set_vgpr_msb 0x156
    v_add3_u32 v44 /*v300*/, s8, v204 /*v460*/, v205 /*v461*/
    s_wait_tensorcnt 0xa
    tensor_load_to_lds s[56:59], s[64:71], s[44:47], s[48:51]
    s_and_b32 s1, s39, exec_lo
    s_cselect_b32 s40, 0, s79
    s_cselect_b32 s15, 0, 0
    s_cselect_b32 s14, s95, s104
    s_cselect_b32 s13, s97, s99
    s_cselect_b32 s12, s96, s98
    s_lshl_b32 s1, s40, 8
    s_sub_co_i32 s1, s33, s1
    s_buffer_load_b512 s[16:31], s[12:15], s1 offset:0x0 nv
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[8:15] /*v[520:527]*/, v[166:173] /*v[422:429]*/, v[36:43] /*v[292:299]*/
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[240:243] /*v[752:755]*/, v44 /*v300*/ offset:17536
    s_set_vgpr_msb 0x8101
    v_exp_f32_e32 v233, v203 /*v459*/
    s_set_vgpr_msb 0x181
    ds_load_b128 v[244:247] /*v[756:759]*/, v44 /*v300*/ offset:17568
    s_set_vgpr_msb 0x8141
    v_exp_f32_e32 v200 /*v456*/, v200 /*v456*/
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[248:251] /*v[760:763]*/, v44 /*v300*/ offset:17600
    ds_load_b128 v[252:255] /*v[764:767]*/, v44 /*v300*/ offset:17632
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[16:23] /*v[528:535]*/, v[158:165] /*v[414:421]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v201 /*v457*/, v201 /*v457*/
    v_exp_f32_e32 v198 /*v454*/, v198 /*v454*/
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[128:131] /*v[640:643]*/, v44 /*v300*/ offset:16640
    ds_load_b128 v[132:135] /*v[644:647]*/, v44 /*v300*/ offset:16672
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[24:31] /*v[536:543]*/, v[150:157] /*v[406:413]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v199 /*v455*/, v199 /*v455*/
    v_exp_f32_e32 v196 /*v452*/, v196 /*v452*/
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[136:139] /*v[648:651]*/, v44 /*v300*/ offset:16704
    ds_load_b128 v[140:143] /*v[652:655]*/, v44 /*v300*/ offset:16736
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[32:39] /*v[544:551]*/, v[142:149] /*v[398:405]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v197 /*v453*/, v197 /*v453*/
    v_exp_f32_e32 v194 /*v450*/, v194 /*v450*/
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[144:147] /*v[656:659]*/, v44 /*v300*/ offset:16768
    ds_load_b128 v[148:151] /*v[660:663]*/, v44 /*v300*/ offset:16800
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[40:47] /*v[552:559]*/, v[134:141] /*v[390:397]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v195 /*v451*/, v195 /*v451*/
    v_exp_f32_e32 v192 /*v448*/, v192 /*v448*/
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[152:155] /*v[664:667]*/, v44 /*v300*/ offset:16832
    ds_load_b128 v[156:159] /*v[668:671]*/, v44 /*v300*/ offset:16864
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[48:55] /*v[560:567]*/, v[126:133] /*v[382:389]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v193 /*v449*/, v193 /*v449*/
    v_exp_f32_e32 v190 /*v446*/, v190 /*v446*/
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[160:163] /*v[672:675]*/, v44 /*v300*/ offset:16896
    ds_load_b128 v[164:167] /*v[676:679]*/, v44 /*v300*/ offset:16928
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[56:63] /*v[568:575]*/, v[118:125] /*v[374:381]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v191 /*v447*/, v191 /*v447*/
    v_exp_f32_e32 v188 /*v444*/, v188 /*v444*/
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[168:171] /*v[680:683]*/, v44 /*v300*/ offset:16960
    ds_load_b128 v[172:175] /*v[684:687]*/, v44 /*v300*/ offset:16992
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[64:71] /*v[576:583]*/, v[110:117] /*v[366:373]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v189 /*v445*/, v189 /*v445*/
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[176:179] /*v[688:691]*/, v44 /*v300*/ offset:17024
    ds_load_b128 v[180:183] /*v[692:695]*/, v44 /*v300*/ offset:17056
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[72:79] /*v[584:591]*/, v[102:109] /*v[358:365]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[184:187] /*v[696:699]*/, v44 /*v300*/ offset:17088
    ds_load_b128 v[188:191] /*v[700:703]*/, v44 /*v300*/ offset:17120
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[80:87] /*v[592:599]*/, v[94:101] /*v[350:357]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[192:195] /*v[704:707]*/, v44 /*v300*/ offset:17152
    ds_load_b128 v[196:199] /*v[708:711]*/, v44 /*v300*/ offset:17184
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[88:95] /*v[600:607]*/, v[86:93] /*v[342:349]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[200:203] /*v[712:715]*/, v44 /*v300*/ offset:17216
    ds_load_b128 v[204:207] /*v[716:719]*/, v44 /*v300*/ offset:17248
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[96:103] /*v[608:615]*/, v[78:85] /*v[334:341]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[208:211] /*v[720:723]*/, v44 /*v300*/ offset:17280
    ds_load_b128 v[212:215] /*v[724:727]*/, v44 /*v300*/ offset:17312
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[104:111] /*v[616:623]*/, v[70:77] /*v[326:333]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[216:219] /*v[728:731]*/, v44 /*v300*/ offset:17344
    ds_load_b128 v[220:223] /*v[732:735]*/, v44 /*v300*/ offset:17376
    s_set_vgpr_msb 0x8152
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[112:119] /*v[624:631]*/, v[244:251], v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5281
    ds_load_b128 v[224:227] /*v[736:739]*/, v44 /*v300*/ offset:17408
    ds_load_b128 v[228:231] /*v[740:743]*/, v44 /*v300*/ offset:17440
    s_set_vgpr_msb 0x8152
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[120:127] /*v[632:639]*/, v[236:243], v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5281
    ds_load_b128 v[232:235] /*v[744:747]*/, v44 /*v300*/ offset:17472
    ds_load_b128 v[236:239] /*v[748:751]*/, v44 /*v300*/ offset:17504
    s_wait_dscnt 0x1a
    s_wait_alu depctr_vm_vsrc(0)
    s_set_vgpr_msb 0x8156
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[128:135] /*v[640:647]*/, v[174:181] /*v[430:437]*/, 0
    v_add3_u32 v60 /*v316*/, s80, v204 /*v460*/, v205 /*v461*/
    s_set_vgpr_msb 0x5641
    v_pk_add_f32 v[52:53] /*v[308:309]*/, v[182:183] /*v[438:439]*/, v[254:255]
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[4:7] /*v[516:519]*/, v60 /*v316*/ offset:32
    ds_load_b128 v[0:3] /*v[512:515]*/, v60 /*v316*/
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[136:143] /*v[648:655]*/, v[166:173] /*v[422:429]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5641
    v_dual_mov_b32 v184 /*v440*/, v52 /*v308*/ :: v_dual_mov_b32 v68 /*v324*/, v53 /*v309*/
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[8:11] /*v[520:523]*/, v60 /*v316*/ offset:64
    ds_load_b128 v[12:15] /*v[524:527]*/, v60 /*v316*/ offset:96
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[144:151] /*v[656:663]*/, v[158:165] /*v[414:421]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5640
    v_add_f32_e32 v54 /*v310*/, v226, v227
    s_set_vgpr_msb 0x4045
    v_pk_add_f32 v[52:53] /*v[308:309]*/, v[184:185] /*v[440:441]*/, v[68:69] /*v[324:325]*/
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[16:19] /*v[528:531]*/, v60 /*v316*/ offset:128
    ds_load_b128 v[20:23] /*v[532:535]*/, v60 /*v316*/ offset:160
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[152:159] /*v[664:671]*/, v[150:157] /*v[406:413]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v53 /*v309*/, v53 /*v309*/, v54 /*v310*/
    v_add_f32_e32 v54 /*v310*/, v52 /*v308*/, v53 /*v309*/
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[24:27] /*v[536:539]*/, v60 /*v316*/ offset:192
    ds_load_b128 v[28:31] /*v[540:543]*/, v60 /*v316*/ offset:224
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[160:167] /*v[672:679]*/, v[142:149] /*v[398:405]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5640
    v_add_f32_e32 v55 /*v311*/, v228, v229
    s_set_vgpr_msb 0x4041
    v_pk_add_f32 v[52:53] /*v[308:309]*/, v[186:187] /*v[442:443]*/, v[234:235]
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[32:35] /*v[544:547]*/, v60 /*v316*/ offset:256
    ds_load_b128 v[36:39] /*v[548:551]*/, v60 /*v316*/ offset:288
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[168:175] /*v[680:687]*/, v[134:141] /*v[390:397]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v52 /*v308*/, v55 /*v311*/, v52 /*v308*/
    s_set_vgpr_msb 0x4540
    v_add_f32_e32 v55 /*v311*/, v230, v231
    s_set_vgpr_msb 0x4081
    ds_load_b128 v[40:43] /*v[552:555]*/, v60 /*v316*/ offset:320
    ds_load_b128 v[44:47] /*v[556:559]*/, v60 /*v316*/ offset:352
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[176:183] /*v[688:695]*/, v[126:133] /*v[382:389]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v53 /*v309*/, v53 /*v309*/, v55 /*v311*/
    v_add_f32_e32 v52 /*v308*/, v52 /*v308*/, v53 /*v309*/
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[48:51] /*v[560:563]*/, v60 /*v316*/ offset:384
    ds_load_b128 v[52:55] /*v[564:567]*/, v60 /*v316*/ offset:416
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[184:191] /*v[696:703]*/, v[118:125] /*v[374:381]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5640
    v_add_f32_e32 v53 /*v309*/, v232, v233
    s_set_vgpr_msb 0x4045
    v_add_f32_e32 v52 /*v308*/, v54 /*v310*/, v52 /*v308*/
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[56:59] /*v[568:571]*/, v60 /*v316*/ offset:448
    ds_load_b128 v[60:63] /*v[572:575]*/, v60 /*v316*/ offset:480
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[192:199] /*v[704:711]*/, v[110:117] /*v[366:373]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v54 /*v310*/, v200 /*v456*/, v201 /*v457*/
    v_add_f32_e32 v53 /*v309*/, v53 /*v309*/, v54 /*v310*/
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[64:67] /*v[576:579]*/, v60 /*v316*/ offset:512
    ds_load_b128 v[68:71] /*v[580:583]*/, v60 /*v316*/ offset:544
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[200:207] /*v[712:719]*/, v[102:109] /*v[358:365]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5645
    v_dual_add_f32 v54 /*v310*/, v198 /*v454*/, v199 /*v455*/ :: v_dual_add_f32 v55 /*v311*/, v196 /*v452*/, v197 /*v453*/
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[72:75] /*v[584:587]*/, v60 /*v316*/ offset:576
    ds_load_b128 v[76:79] /*v[588:591]*/, v60 /*v316*/ offset:608
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[208:215] /*v[720:727]*/, v[94:101] /*v[350:357]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v54 /*v310*/, v54 /*v310*/, v55 /*v311*/
    v_add_f32_e32 v53 /*v309*/, v53 /*v309*/, v54 /*v310*/
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[80:83] /*v[592:595]*/, v60 /*v316*/ offset:640
    ds_load_b128 v[84:87] /*v[596:599]*/, v60 /*v316*/ offset:672
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[216:223] /*v[728:735]*/, v[86:93] /*v[342:349]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5645
    v_dual_add_f32 v54 /*v310*/, v194 /*v450*/, v195 /*v451*/ :: v_dual_add_f32 v55 /*v311*/, v192 /*v448*/, v193 /*v449*/
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[88:91] /*v[600:603]*/, v60 /*v316*/ offset:704
    ds_load_b128 v[92:95] /*v[604:607]*/, v60 /*v316*/ offset:736
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[224:231] /*v[736:743]*/, v[78:85] /*v[334:341]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v54 /*v310*/, v54 /*v310*/, v55 /*v311*/
    v_add_f32_e32 v55 /*v311*/, v190 /*v446*/, v191 /*v447*/
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[96:99] /*v[608:611]*/, v60 /*v316*/ offset:768
    ds_load_b128 v[100:103] /*v[612:615]*/, v60 /*v316*/ offset:800
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[232:239] /*v[744:751]*/, v[70:77] /*v[326:333]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v56 /*v312*/, v188 /*v444*/, v189 /*v445*/
    v_add_f32_e32 v55 /*v311*/, v55 /*v311*/, v56 /*v312*/
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[104:107] /*v[616:619]*/, v60 /*v316*/ offset:832
    ds_load_b128 v[108:111] /*v[620:623]*/, v60 /*v316*/ offset:864
    s_set_vgpr_msb 0x8152
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[240:247] /*v[752:759]*/, v[244:251], v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5245
    v_add_f32_e32 v54 /*v310*/, v54 /*v310*/, v55 /*v311*/
    v_add_f32_e32 v53 /*v309*/, v53 /*v309*/, v54 /*v310*/
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[112:115] /*v[624:627]*/, v60 /*v316*/ offset:896
    ds_load_b128 v[116:119] /*v[628:631]*/, v60 /*v316*/ offset:928
    s_set_vgpr_msb 0x8152
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[248:255] /*v[760:767]*/, v[236:243], v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5245
    v_add_f32_e32 v68 /*v324*/, v52 /*v308*/, v53 /*v309*/
    v_permlane_xor_b32 v184 /*v440*/, v68 /*v324*/, 16, 32
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[120:123] /*v[632:635]*/, v60 /*v316*/ offset:960
    ds_load_b128 v[124:127] /*v[636:639]*/, v60 /*v316*/ offset:992
    ds_load_b128 v[128:131] /*v[640:643]*/, v60 /*v316*/ offset:16640
    s_set_vgpr_msb 0x8146
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[0:7] /*v[512:519]*/, v[174:181] /*v[430:437]*/, 0
    s_set_vgpr_msb 0x4681
    ds_load_b128 v[132:135] /*v[644:647]*/, v60 /*v316*/ offset:16672
    s_wait_alu depctr_va_vdst(0)
    ds_load_b128 v[136:139] /*v[648:651]*/, v60 /*v316*/ offset:16704
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[8:15] /*v[520:527]*/, v[166:173] /*v[422:429]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[140:143] /*v[652:655]*/, v60 /*v316*/ offset:16736
    ds_load_b128 v[144:147] /*v[656:659]*/, v60 /*v316*/ offset:16768
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[16:23] /*v[528:535]*/, v[158:165] /*v[414:421]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[148:151] /*v[660:663]*/, v60 /*v316*/ offset:16800
    ds_load_b128 v[152:155] /*v[664:667]*/, v60 /*v316*/ offset:16832
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[24:31] /*v[536:543]*/, v[150:157] /*v[406:413]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[156:159] /*v[668:671]*/, v60 /*v316*/ offset:16864
    ds_load_b128 v[160:163] /*v[672:675]*/, v60 /*v316*/ offset:16896
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[32:39] /*v[544:551]*/, v[142:149] /*v[398:405]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[164:167] /*v[676:679]*/, v60 /*v316*/ offset:16928
    ds_load_b128 v[168:171] /*v[680:683]*/, v60 /*v316*/ offset:16960
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[40:47] /*v[552:559]*/, v[134:141] /*v[390:397]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[172:175] /*v[684:687]*/, v60 /*v316*/ offset:16992
    ds_load_b128 v[176:179] /*v[688:691]*/, v60 /*v316*/ offset:17024
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[48:55] /*v[560:567]*/, v[126:133] /*v[382:389]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[180:183] /*v[692:695]*/, v60 /*v316*/ offset:17056
    ds_load_b128 v[184:187] /*v[696:699]*/, v60 /*v316*/ offset:17088
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[56:63] /*v[568:575]*/, v[118:125] /*v[374:381]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[188:191] /*v[700:703]*/, v60 /*v316*/ offset:17120
    ds_load_b128 v[192:195] /*v[704:707]*/, v60 /*v316*/ offset:17152
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[64:71] /*v[576:583]*/, v[110:117] /*v[366:373]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[196:199] /*v[708:711]*/, v60 /*v316*/ offset:17184
    ds_load_b128 v[200:203] /*v[712:715]*/, v60 /*v316*/ offset:17216
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[72:79] /*v[584:591]*/, v[102:109] /*v[358:365]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[204:207] /*v[716:719]*/, v60 /*v316*/ offset:17248
    ds_load_b128 v[208:211] /*v[720:723]*/, v60 /*v316*/ offset:17280
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[80:87] /*v[592:599]*/, v[94:101] /*v[350:357]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[212:215] /*v[724:727]*/, v60 /*v316*/ offset:17312
    ds_load_b128 v[216:219] /*v[728:731]*/, v60 /*v316*/ offset:17344
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[88:95] /*v[600:607]*/, v[86:93] /*v[342:349]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[220:223] /*v[732:735]*/, v60 /*v316*/ offset:17376
    ds_load_b128 v[224:227] /*v[736:739]*/, v60 /*v316*/ offset:17408
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[96:103] /*v[608:615]*/, v[78:85] /*v[334:341]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[228:231] /*v[740:743]*/, v60 /*v316*/ offset:17440
    ds_load_b128 v[232:235] /*v[744:747]*/, v60 /*v316*/ offset:17472
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[104:111] /*v[616:623]*/, v[70:77] /*v[326:333]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[236:239] /*v[748:751]*/, v60 /*v316*/ offset:17504
    ds_load_b128 v[240:243] /*v[752:755]*/, v60 /*v316*/ offset:17536
    s_set_vgpr_msb 0x8152
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[112:119] /*v[624:631]*/, v[244:251], v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5281
    ds_load_b128 v[244:247] /*v[756:759]*/, v60 /*v316*/ offset:17568
    ds_load_b128 v[248:251] /*v[760:763]*/, v60 /*v316*/ offset:17600
    s_set_vgpr_msb 0x8152
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[120:127] /*v[632:639]*/, v[236:243], v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5281
    ds_load_b128 v[252:255] /*v[764:767]*/, v60 /*v316*/ offset:17632
    s_wait_dscnt 0x1e
    s_wait_alu depctr_vm_vsrc(0)
    s_set_vgpr_msb 0x8146
    v_wmma_f32_16x16x32_bf16 v[60:67] /*v[316:323]*/, v[128:135] /*v[640:647]*/, v[174:181] /*v[430:437]*/, 0
    s_set_vgpr_msb 0x4640
    v_add_nc_u32_e32 v202 /*v458*/, s88, v1
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x40c1
    ds_load_tr16_b128 v[0:3] /*v[768:771]*/, v202 /*v458*/
    ds_load_tr16_b128 v[4:7] /*v[772:775]*/, v202 /*v458*/ offset:16640
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] /*v[316:323]*/, v[136:143] /*v[648:655]*/, v[166:173] /*v[422:429]*/, v[60:67] /*v[316:323]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[8:11] /*v[776:779]*/, v202 /*v458*/ offset:16
    ds_load_tr16_b128 v[16:19] /*v[784:787]*/, v202 /*v458*/ offset:32
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] /*v[316:323]*/, v[144:151] /*v[656:663]*/, v[158:165] /*v[414:421]*/, v[60:67] /*v[316:323]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[24:27] /*v[792:795]*/, v202 /*v458*/ offset:48
    ds_load_tr16_b128 v[12:15] /*v[780:783]*/, v202 /*v458*/ offset:16656
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] /*v[316:323]*/, v[152:159] /*v[664:671]*/, v[150:157] /*v[406:413]*/, v[60:67] /*v[316:323]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[20:23] /*v[788:791]*/, v202 /*v458*/ offset:16672
    ds_load_tr16_b128 v[28:31] /*v[796:799]*/, v202 /*v458*/ offset:16688
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] /*v[316:323]*/, v[160:167] /*v[672:679]*/, v[142:149] /*v[398:405]*/, v[60:67] /*v[316:323]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[32:35] /*v[800:803]*/, v202 /*v458*/ offset:64
    ds_load_tr16_b128 v[36:39] /*v[804:807]*/, v202 /*v458*/ offset:16704
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] /*v[316:323]*/, v[168:175] /*v[680:687]*/, v[134:141] /*v[390:397]*/, v[60:67] /*v[316:323]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[40:43] /*v[808:811]*/, v202 /*v458*/ offset:80
    ds_load_tr16_b128 v[44:47] /*v[812:815]*/, v202 /*v458*/ offset:16720
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] /*v[316:323]*/, v[176:183] /*v[688:695]*/, v[126:133] /*v[382:389]*/, v[60:67] /*v[316:323]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[48:51] /*v[816:819]*/, v202 /*v458*/ offset:96
    ds_load_tr16_b128 v[52:55] /*v[820:823]*/, v202 /*v458*/ offset:16736
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] /*v[316:323]*/, v[184:191] /*v[696:703]*/, v[118:125] /*v[374:381]*/, v[60:67] /*v[316:323]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[56:59] /*v[824:827]*/, v202 /*v458*/ offset:112
    ds_load_tr16_b128 v[60:63] /*v[828:831]*/, v202 /*v458*/ offset:16752
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] /*v[316:323]*/, v[192:199] /*v[704:711]*/, v[110:117] /*v[366:373]*/, v[60:67] /*v[316:323]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[64:67] /*v[832:835]*/, v202 /*v458*/ offset:256
    ds_load_tr16_b128 v[68:71] /*v[836:839]*/, v202 /*v458*/ offset:16896
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] /*v[316:323]*/, v[200:207] /*v[712:719]*/, v[102:109] /*v[358:365]*/, v[60:67] /*v[316:323]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[72:75] /*v[840:843]*/, v202 /*v458*/ offset:272
    ds_load_tr16_b128 v[76:79] /*v[844:847]*/, v202 /*v458*/ offset:16912
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] /*v[316:323]*/, v[208:215] /*v[720:727]*/, v[94:101] /*v[350:357]*/, v[60:67] /*v[316:323]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[80:83] /*v[848:851]*/, v202 /*v458*/ offset:288
    ds_load_tr16_b128 v[84:87] /*v[852:855]*/, v202 /*v458*/ offset:16928
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] /*v[316:323]*/, v[216:223] /*v[728:735]*/, v[86:93] /*v[342:349]*/, v[60:67] /*v[316:323]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[88:91] /*v[856:859]*/, v202 /*v458*/ offset:304
    ds_load_tr16_b128 v[92:95] /*v[860:863]*/, v202 /*v458*/ offset:16944
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] /*v[316:323]*/, v[224:231] /*v[736:743]*/, v[78:85] /*v[334:341]*/, v[60:67] /*v[316:323]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[96:99] /*v[864:867]*/, v202 /*v458*/ offset:320
    ds_load_tr16_b128 v[100:103] /*v[868:871]*/, v202 /*v458*/ offset:16960
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] /*v[316:323]*/, v[232:239] /*v[744:751]*/, v[70:77] /*v[326:333]*/, v[60:67] /*v[316:323]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[104:107] /*v[872:875]*/, v202 /*v458*/ offset:336
    ds_load_tr16_b128 v[108:111] /*v[876:879]*/, v202 /*v458*/ offset:16976
    s_set_vgpr_msb 0xc152
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] /*v[316:323]*/, v[240:247] /*v[752:759]*/, v[244:251], v[60:67] /*v[316:323]*/
    s_set_vgpr_msb 0x52c1
    ds_load_tr16_b128 v[112:115] /*v[880:883]*/, v202 /*v458*/ offset:352
    ds_load_tr16_b128 v[116:119] /*v[884:887]*/, v202 /*v458*/ offset:16992
    s_set_vgpr_msb 0xc152
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[60:67] /*v[316:323]*/, v[248:255] /*v[760:767]*/, v[236:243], v[60:67] /*v[316:323]*/
    s_set_vgpr_msb 0x52c1
    ds_load_tr16_b128 v[120:123] /*v[888:891]*/, v202 /*v458*/ offset:368
    ds_load_tr16_b128 v[124:127] /*v[892:895]*/, v202 /*v458*/ offset:17008
    s_cmp_lt_i32 s0, s79
    s_cselect_b32 s1, 0, s79
    s_cselect_b32 s0, s35, s75
    s_lshl_b32 s1, s1, 6
    s_sub_co_i32 s3, s90, s1
    s_sub_co_i32 s3, s3, 64
    s_cmp_le_i32 s3, s0
    s_set_vgpr_msb 0xc100
    s_cbranch_scc0 .Lprimary_20940
.Lprimary_10828:
    s_add_co_i32 s0, s2, 0x8200
    s_set_vgpr_msb 0x45
    v_add_f32_e32 v68 /*v324*/, v68 /*v324*/, v184 /*v440*/
    s_cmp_lg_u32 s0, 0x20800
    s_cselect_b32 s5, s0, 0
    v_add_f32_e32 v34 /*v290*/, v34 /*v290*/, v68 /*v324*/
    s_sub_co_i32 s9, s5, s2
    s_add_co_i32 s6, s8, s9
    s_set_vgpr_msb 0x45c1
    ds_load_tr16_b128 v[132:135] /*v[900:903]*/, v202 /*v458*/ offset:17152
    s_set_vgpr_msb 0xc145
    v_cvt_pk_bf16_f32 v212 /*v468*/, v185 /*v441*/, v69 /*v325*/
    s_set_vgpr_msb 0x4541
    v_cvt_pk_bf16_f32 v211 /*v467*/, v183 /*v439*/, v255
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[156:159] /*v[924:927]*/, v202 /*v458*/ offset:17200
    ds_load_tr16_b128 v[160:163] /*v[928:931]*/, v202 /*v458*/ offset:576
    s_set_vgpr_msb 0xc144
    v_cvt_pk_bf16_f32 v210 /*v466*/, v254, v182 /*v438*/
    s_set_vgpr_msb 0x4440
    v_cvt_pk_bf16_f32 v217 /*v473*/, v230, v231
    s_set_vgpr_msb 0x40c1
    ds_load_tr16_b128 v[164:167] /*v[932:935]*/, v202 /*v458*/ offset:17216
    ds_load_tr16_b128 v[168:171] /*v[936:939]*/, v202 /*v458*/ offset:592
    s_set_vgpr_msb 0xc141
    v_cvt_pk_bf16_f32 v216 /*v472*/, v187 /*v443*/, v235
    s_set_vgpr_msb 0x4144
    v_cvt_pk_bf16_f32 v215 /*v471*/, v234, v186 /*v442*/
    s_set_vgpr_msb 0x44c1
    ds_load_tr16_b128 v[172:175] /*v[940:943]*/, v202 /*v458*/ offset:17232
    ds_load_tr16_b128 v[176:179] /*v[944:947]*/, v202 /*v458*/ offset:608
    s_set_vgpr_msb 0xc140
    v_cvt_pk_bf16_f32 v214 /*v470*/, v228, v229
    v_cvt_pk_bf16_f32 v213 /*v469*/, v226, v227
    s_set_vgpr_msb 0x40c1
    ds_load_tr16_b128 v[180:183] /*v[948:951]*/, v202 /*v458*/ offset:17248
    ds_load_tr16_b128 v[184:187] /*v[952:955]*/, v202 /*v458*/ offset:624
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x22
    v_wmma_f32_16x16x32_bf16 v[178:185], v[16:23] /*v[784:791]*/, v[210:217] /*v[466:473]*/, v[178:185]
    s_set_vgpr_msb 0x715
    v_max3_num_f32 v226, v36 /*v292*/, v37 /*v293*/, v38 /*v294*/
    v_max3_num_f32 v227, v40 /*v296*/, v41 /*v297*/, v42 /*v298*/
    s_set_vgpr_msb 0x15c1
    ds_load_tr16_b128 v[188:191] /*v[956:959]*/, v202 /*v458*/ offset:17264
    ds_load_tr16_b128 v[192:195] /*v[960:963]*/, v202 /*v458*/ offset:768
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[186:193], v[24:31] /*v[792:799]*/, v[210:217] /*v[466:473]*/, v[186:193]
    s_set_vgpr_msb 0x715
    v_max3_num_f32 v228, v44 /*v300*/, v45 /*v301*/, v46 /*v302*/
    s_set_vgpr_msb 0x1504
    v_max3_num_f32 v226, v226, v39 /*v295*/, v227
    s_set_vgpr_msb 0x4c1
    ds_load_tr16_b128 v[196:199] /*v[964:967]*/, v202 /*v458*/ offset:17408
    ds_load_tr16_b128 v[200:203] /*v[968:971]*/, v202 /*v458*/ offset:784
    s_set_vgpr_msb 0xc157
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[2:9] /*v[258:265]*/, v[32:39] /*v[800:807]*/, v[210:217] /*v[466:473]*/, v[2:9] /*v[258:265]*/
    s_set_vgpr_msb 0x5715
    v_max3_num_f32 v227, v48 /*v304*/, v49 /*v305*/, v50 /*v306*/
    s_set_vgpr_msb 0x1504
    v_max3_num_f32 v227, v228, v47 /*v303*/, v227
    s_set_vgpr_msb 0x4c1
    ds_load_tr16_b128 v[204:207] /*v[972:975]*/, v202 /*v458*/ offset:17424
    ds_load_tr16_b128 v[208:211] /*v[976:979]*/, v202 /*v458*/ offset:800
    s_set_vgpr_msb 0xc157
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[10:17] /*v[266:273]*/, v[40:47] /*v[808:815]*/, v[210:217] /*v[466:473]*/, v[10:17] /*v[266:273]*/
    s_set_vgpr_msb 0x5705
    v_max_num_f32_e32 v228, v51 /*v307*/, v51 /*v307*/
    s_set_vgpr_msb 0x504
    v_max3_num_f32 v226, v226, v43 /*v299*/, v227
    s_set_vgpr_msb 0x4c1
    ds_load_tr16_b128 v[212:215] /*v[980:983]*/, v202 /*v458*/ offset:17440
    ds_load_tr16_b128 v[216:219] /*v[984:987]*/, v202 /*v458*/ offset:816
    s_set_vgpr_msb 0xc157
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[18:25] /*v[274:281]*/, v[48:55] /*v[816:823]*/, v[210:217] /*v[466:473]*/, v[18:25] /*v[274:281]*/
    s_set_vgpr_msb 0x5715
    v_max3_num_f32 v227, v52 /*v308*/, v53 /*v309*/, v54 /*v310*/
    s_set_vgpr_msb 0x1500
    v_max_num_f32_e32 v226, v226, v228
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[220:223] /*v[988:991]*/, v202 /*v458*/ offset:17456
    ds_load_tr16_b128 v[224:227] /*v[992:995]*/, v202 /*v458*/ offset:832
    s_set_vgpr_msb 0xc157
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[26:33] /*v[282:289]*/, v[56:63] /*v[824:831]*/, v[210:217] /*v[466:473]*/, v[26:33] /*v[282:289]*/
    s_set_vgpr_msb 0x5715
    v_max3_num_f32 v228, v56 /*v312*/, v57 /*v313*/, v58 /*v314*/
    s_set_vgpr_msb 0x1504
    v_max3_num_f32 v227, v227, v55 /*v311*/, v228
    s_set_vgpr_msb 0x4c1
    ds_load_tr16_b128 v[228:231] /*v[996:999]*/, v202 /*v458*/ offset:17472
    ds_load_tr16_b128 v[232:235] /*v[1000:1003]*/, v202 /*v458*/ offset:848
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[194:201], v[64:71] /*v[832:839]*/, v[210:217] /*v[466:473]*/, v[194:201]
    s_set_vgpr_msb 0x715
    v_max3_num_f32 v228, v60 /*v316*/, v61 /*v317*/, v62 /*v318*/
    v_max3_num_f32 v229, v64 /*v320*/, v65 /*v321*/, v66 /*v322*/
    s_set_vgpr_msb 0x15c1
    ds_load_tr16_b128 v[236:239] /*v[1004:1007]*/, v202 /*v458*/ offset:17488
    ds_load_tr16_b128 v[240:243] /*v[1008:1011]*/, v202 /*v458*/ offset:864
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[202:209], v[72:79] /*v[840:847]*/, v[210:217] /*v[466:473]*/, v[202:209]
    s_set_vgpr_msb 0x704
    v_max3_num_f32 v228, v228, v63 /*v319*/, v229
    v_max3_num_f32 v227, v227, v59 /*v315*/, v228
    s_set_vgpr_msb 0x4c1
    ds_load_tr16_b128 v[244:247] /*v[1012:1015]*/, v202 /*v458*/ offset:17504
    ds_load_tr16_b128 v[248:251] /*v[1016:1019]*/, v202 /*v458*/ offset:880
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[210:217], v[80:87] /*v[848:855]*/, v[210:217] /*v[466:473]*/, v[210:217]
    s_set_vgpr_msb 0x705
    v_max_num_f32_e32 v228, v67 /*v323*/, v67 /*v323*/
    s_set_vgpr_msb 0x500
    v_max_num_f32_e32 v227, v227, v228
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[252:255] /*v[1020:1023]*/, v202 /*v458*/ offset:17520
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x22
    v_wmma_f32_16x16x32_bf16 v[218:225], v[88:95] /*v[856:863]*/, v[210:217] /*v[466:473]*/, v[218:225]
    s_set_vgpr_msb 0x700
    v_max_num_f32_e32 v228, v252, v252
    v_max3_num_f32 v226, v226, v227, 0xff7fffff
    v_permlane_xor_b32 v227, v226, 16, 32
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[140:143] /*v[908:911]*/, v202 /*v458*/ offset:17168
    ds_load_tr16_b128 v[148:151] /*v[916:919]*/, v202 /*v458*/ offset:17184
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x22
    v_wmma_f32_16x16x32_bf16 v[130:137], v[96:103] /*v[864:871]*/, v[210:217] /*v[466:473]*/, v[130:137]
    s_set_vgpr_msb 0x700
    v_max_num_f32_e32 v227, v227, v227
    v_max_num_f32_e32 v226, v226, v227
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[144:147] /*v[912:915]*/, v202 /*v458*/ offset:544
    ds_load_tr16_b128 v[152:155] /*v[920:923]*/, v202 /*v458*/ offset:560
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x22
    v_wmma_f32_16x16x32_bf16 v[138:145], v[104:111] /*v[872:879]*/, v[210:217] /*v[466:473]*/, v[138:145]
    s_set_vgpr_msb 0x700
    v_dual_mul_f32 v227, s52, v226 :: v_dual_fma_f32 v226, s52, v226, -v252
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[128:131] /*v[896:899]*/, v202 /*v458*/ offset:512
    ds_load_tr16_b128 v[136:139] /*v[904:907]*/, v202 /*v458*/ offset:528
    s_set_vgpr_msb 0xc100
    v_max_num_f32_e32 v235, v228, v227
    s_set_vgpr_msb 7
    s_wait_dscnt 0x22
    v_wmma_f32_16x16x32_bf16 v[146:153], v[112:119] /*v[880:887]*/, v[210:217] /*v[466:473]*/, v[146:153]
    s_set_vgpr_msb 0x700
    v_cmp_ge_f32_e32 vcc_lo, 0x41000000, v226
    s_cmp_eq_u32 vcc_lo, exec_lo
    s_set_vgpr_msb 7
    s_wait_dscnt 0x20
    v_wmma_f32_16x16x32_bf16 v[154:161], v[120:127] /*v[888:895]*/, v[210:217] /*v[466:473]*/, v[154:161]
    s_cselect_b32 vcc_lo, -1, 0
    v_wmma_f32_16x16x32_bf16 v[170:177], v[8:15] /*v[776:783]*/, v[210:217] /*v[466:473]*/, v[170:177]
    v_wmma_f32_16x16x32_bf16 v[162:169], v[0:7] /*v[768:775]*/, v[210:217] /*v[466:473]*/, v[162:169]
    s_wait_dscnt 0x1
    v_wmma_f32_16x16x32_bf16 v[98:105], v[128:135] /*v[896:903]*/, v[210:217] /*v[466:473]*/, v[98:105]
    s_set_vgpr_msb 0x700
    v_add_nc_u32_e32 v226, s63, v1
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0xc0
    ds_load_tr16_b128 v[0:3] /*v[768:771]*/, v226
    ds_load_tr16_b128 v[4:7] /*v[772:775]*/, v226 offset:16640
    s_set_vgpr_msb 0xc007
    s_wait_dscnt 0x2
    v_wmma_f32_16x16x32_bf16 v[106:113], v[136:143] /*v[904:911]*/, v[210:217] /*v[466:473]*/, v[106:113]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[8:11] /*v[776:779]*/, v226 offset:16
    ds_load_tr16_b128 v[16:19] /*v[784:787]*/, v226 offset:32
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[114:121], v[144:151] /*v[912:919]*/, v[210:217] /*v[466:473]*/, v[114:121]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[24:27] /*v[792:795]*/, v226 offset:48
    ds_load_tr16_b128 v[12:15] /*v[780:783]*/, v226 offset:16656
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[122:129], v[152:159] /*v[920:927]*/, v[210:217] /*v[466:473]*/, v[122:129]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[20:23] /*v[788:791]*/, v226 offset:16672
    ds_load_tr16_b128 v[28:31] /*v[796:799]*/, v226 offset:16688
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[66:73], v[160:167] /*v[928:935]*/, v[210:217] /*v[466:473]*/, v[66:73]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[32:35] /*v[800:803]*/, v226 offset:64
    ds_load_tr16_b128 v[36:39] /*v[804:807]*/, v226 offset:16704
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[74:81], v[168:175] /*v[936:943]*/, v[210:217] /*v[466:473]*/, v[74:81]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[40:43] /*v[808:811]*/, v226 offset:80
    ds_load_tr16_b128 v[44:47] /*v[812:815]*/, v226 offset:16720
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[82:89], v[176:183] /*v[944:951]*/, v[210:217] /*v[466:473]*/, v[82:89]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[48:51] /*v[816:819]*/, v226 offset:96
    ds_load_tr16_b128 v[52:55] /*v[820:823]*/, v226 offset:16736
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[90:97], v[184:191] /*v[952:959]*/, v[210:217] /*v[466:473]*/, v[90:97]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[56:59] /*v[824:827]*/, v226 offset:112
    ds_load_tr16_b128 v[60:63] /*v[828:831]*/, v226 offset:16752
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[2:9], v[192:199] /*v[960:967]*/, v[210:217] /*v[466:473]*/, v[2:9]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[64:67] /*v[832:835]*/, v226 offset:256
    ds_load_tr16_b128 v[68:71] /*v[836:839]*/, v226 offset:16896
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[10:17], v[200:207] /*v[968:975]*/, v[210:217] /*v[466:473]*/, v[10:17]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[72:75] /*v[840:843]*/, v226 offset:272
    ds_load_tr16_b128 v[76:79] /*v[844:847]*/, v226 offset:16912
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[18:25], v[208:215] /*v[976:983]*/, v[210:217] /*v[466:473]*/, v[18:25]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[80:83] /*v[848:851]*/, v226 offset:288
    ds_load_tr16_b128 v[84:87] /*v[852:855]*/, v226 offset:16928
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[26:33], v[216:223] /*v[984:991]*/, v[210:217] /*v[466:473]*/, v[26:33]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[88:91] /*v[856:859]*/, v226 offset:304
    ds_load_tr16_b128 v[92:95] /*v[860:863]*/, v226 offset:16944
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[34:41], v[224:231] /*v[992:999]*/, v[210:217] /*v[466:473]*/, v[34:41]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[96:99] /*v[864:867]*/, v226 offset:320
    ds_load_tr16_b128 v[100:103] /*v[868:871]*/, v226 offset:16960
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[42:49], v[232:239] /*v[1000:1007]*/, v[210:217] /*v[466:473]*/, v[42:49]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[104:107] /*v[872:875]*/, v226 offset:336
    ds_load_tr16_b128 v[108:111] /*v[876:879]*/, v226 offset:16976
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[50:57], v[240:247] /*v[1008:1015]*/, v[210:217] /*v[466:473]*/, v[50:57]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[112:115] /*v[880:883]*/, v226 offset:352
    ds_load_tr16_b128 v[116:119] /*v[884:887]*/, v226 offset:16992
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[58:65], v[248:255] /*v[1016:1023]*/, v[210:217] /*v[466:473]*/, v[58:65]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[120:123] /*v[888:891]*/, v226 offset:368
    ds_load_tr16_b128 v[124:127] /*v[892:895]*/, v226 offset:17008
    ds_load_tr16_b128 v[132:135] /*v[900:903]*/, v226 offset:17152
    v_nop
    v_nop
    v_nop
    v_nop
    s_set_vgpr_msb 0xc045
    v_cvt_pk_bf16_f32 v217 /*v473*/, v188 /*v444*/, v189 /*v445*/
    v_cvt_pk_bf16_f32 v216 /*v472*/, v190 /*v446*/, v191 /*v447*/
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x45c0
    ds_load_tr16_b128 v[252:255] /*v[1020:1023]*/, v226 offset:17520
    s_set_vgpr_msb 0xc045
    v_cvt_pk_bf16_f32 v215 /*v471*/, v192 /*v448*/, v193 /*v449*/
    v_cvt_pk_bf16_f32 v214 /*v470*/, v194 /*v450*/, v195 /*v451*/
    s_set_vgpr_msb 0x45c0
    ds_load_tr16_b128 v[244:247] /*v[1012:1015]*/, v226 offset:17504
    ds_load_tr16_b128 v[248:251] /*v[1016:1019]*/, v226 offset:880
    s_set_vgpr_msb 0xc045
    v_cvt_pk_bf16_f32 v213 /*v469*/, v196 /*v452*/, v197 /*v453*/
    v_cvt_pk_bf16_f32 v212 /*v468*/, v198 /*v454*/, v199 /*v455*/
    s_set_vgpr_msb 0x45c0
    ds_load_tr16_b128 v[236:239] /*v[1004:1007]*/, v226 offset:17488
    ds_load_tr16_b128 v[240:243] /*v[1008:1011]*/, v226 offset:864
    s_set_vgpr_msb 0xc045
    v_cvt_pk_bf16_f32 v211 /*v467*/, v200 /*v456*/, v201 /*v457*/
    s_set_vgpr_msb 0x4540
    v_cvt_pk_bf16_f32 v210 /*v466*/, v232, v233
    s_set_vgpr_msb 0x40c0
    ds_load_tr16_b128 v[128:131] /*v[896:899]*/, v226 offset:512
    ds_load_tr16_b128 v[136:139] /*v[904:907]*/, v226 offset:528
    s_set_vgpr_msb 0xc007
    s_wait_dscnt 0x8
    v_wmma_f32_16x16x32_bf16 v[154:161], v[120:127] /*v[888:895]*/, v[210:217] /*v[466:473]*/, v[154:161]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[144:147] /*v[912:915]*/, v226 offset:544
    ds_load_tr16_b128 v[152:155] /*v[920:923]*/, v226 offset:560
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[146:153], v[112:119] /*v[880:887]*/, v[210:217] /*v[466:473]*/, v[146:153]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[140:143] /*v[908:911]*/, v226 offset:17168
    ds_load_tr16_b128 v[148:151] /*v[916:919]*/, v226 offset:17184
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[138:145], v[104:111] /*v[872:879]*/, v[210:217] /*v[466:473]*/, v[138:145]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[156:159] /*v[924:927]*/, v226 offset:17200
    ds_load_tr16_b128 v[160:163] /*v[928:931]*/, v226 offset:576
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[130:137], v[96:103] /*v[864:871]*/, v[210:217] /*v[466:473]*/, v[130:137]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[164:167] /*v[932:935]*/, v226 offset:17216
    ds_load_tr16_b128 v[168:171] /*v[936:939]*/, v226 offset:592
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[162:169], v[0:7] /*v[768:775]*/, v[210:217] /*v[466:473]*/, v[162:169]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[172:175] /*v[940:943]*/, v226 offset:17232
    ds_load_tr16_b128 v[176:179] /*v[944:947]*/, v226 offset:608
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[170:177], v[8:15] /*v[776:783]*/, v[210:217] /*v[466:473]*/, v[170:177]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[180:183] /*v[948:951]*/, v226 offset:17248
    ds_load_tr16_b128 v[184:187] /*v[952:955]*/, v226 offset:624
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[178:185], v[16:23] /*v[784:791]*/, v[210:217] /*v[466:473]*/, v[178:185]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[188:191] /*v[956:959]*/, v226 offset:17264
    ds_load_tr16_b128 v[192:195] /*v[960:963]*/, v226 offset:768
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[186:193], v[24:31] /*v[792:799]*/, v[210:217] /*v[466:473]*/, v[186:193]
    s_set_vgpr_msb 0x7c0
    ds_load_tr16_b128 v[196:199] /*v[964:967]*/, v226 offset:17408
    ds_load_tr16_b128 v[200:203] /*v[968:971]*/, v226 offset:784
    s_set_vgpr_msb 0xc057
    v_wmma_f32_16x16x32_bf16 v[2:9] /*v[258:265]*/, v[32:39] /*v[800:807]*/, v[210:217] /*v[466:473]*/, v[2:9] /*v[258:265]*/
    s_set_vgpr_msb 0x57c0
    ds_load_tr16_b128 v[204:207] /*v[972:975]*/, v226 offset:17424
    ds_load_tr16_b128 v[208:211] /*v[976:979]*/, v226 offset:800
    s_set_vgpr_msb 0xc057
    v_wmma_f32_16x16x32_bf16 v[10:17] /*v[266:273]*/, v[40:47] /*v[808:815]*/, v[210:217] /*v[466:473]*/, v[10:17] /*v[266:273]*/
    s_set_vgpr_msb 0x57c0
    ds_load_tr16_b128 v[212:215] /*v[980:983]*/, v226 offset:17440
    ds_load_tr16_b128 v[216:219] /*v[984:987]*/, v226 offset:816
    s_set_vgpr_msb 0xc057
    v_wmma_f32_16x16x32_bf16 v[18:25] /*v[274:281]*/, v[48:55] /*v[816:823]*/, v[210:217] /*v[466:473]*/, v[18:25] /*v[274:281]*/
    s_set_vgpr_msb 0x57c0
    ds_load_tr16_b128 v[220:223] /*v[988:991]*/, v226 offset:17456
    ds_load_tr16_b128 v[224:227] /*v[992:995]*/, v226 offset:832
    s_set_vgpr_msb 0xc057
    v_wmma_f32_16x16x32_bf16 v[26:33] /*v[282:289]*/, v[56:63] /*v[824:831]*/, v[210:217] /*v[466:473]*/, v[26:33] /*v[282:289]*/
    s_set_vgpr_msb 0x57c0
    ds_load_tr16_b128 v[228:231] /*v[996:999]*/, v226 offset:17472
    ds_load_tr16_b128 v[232:235] /*v[1000:1003]*/, v226 offset:848
    s_set_vgpr_msb 0xc007
    v_wmma_f32_16x16x32_bf16 v[194:201], v[64:71] /*v[832:839]*/, v[210:217] /*v[466:473]*/, v[194:201]
    v_wmma_f32_16x16x32_bf16 v[202:209], v[72:79] /*v[840:847]*/, v[210:217] /*v[466:473]*/, v[202:209]
    v_wmma_f32_16x16x32_bf16 v[210:217], v[80:87] /*v[848:855]*/, v[210:217] /*v[466:473]*/, v[210:217]
    v_wmma_f32_16x16x32_bf16 v[218:225], v[88:95] /*v[856:863]*/, v[210:217] /*v[466:473]*/, v[218:225]
    s_wait_dscnt 0x19
    v_wmma_f32_16x16x32_bf16 v[98:105], v[128:135] /*v[896:903]*/, v[210:217] /*v[466:473]*/, v[98:105]
    s_set_vgpr_msb 0x754
    s_wait_dscnt 0x0
    v_add3_u32 v184 /*v440*/, s6, v204 /*v460*/, v205 /*v461*/
    s_wait_tensorcnt 0x2
    s_barrier_signal -1
    s_barrier_wait 0xffff
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x5481
    ds_load_b128 v[4:7] /*v[516:519]*/, v184 /*v440*/ offset:32
    ds_load_b128 v[0:3] /*v[512:515]*/, v184 /*v440*/
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[106:113], v[136:143] /*v[904:911]*/, v[210:217] /*v[466:473]*/, v[106:113]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[8:11] /*v[520:523]*/, v184 /*v440*/ offset:64
    ds_load_b128 v[12:15] /*v[524:527]*/, v184 /*v440*/ offset:96
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[114:121], v[144:151] /*v[912:919]*/, v[210:217] /*v[466:473]*/, v[114:121]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[16:19] /*v[528:531]*/, v184 /*v440*/ offset:128
    ds_load_b128 v[20:23] /*v[532:535]*/, v184 /*v440*/ offset:160
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[122:129], v[152:159] /*v[920:927]*/, v[210:217] /*v[466:473]*/, v[122:129]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[24:27] /*v[536:539]*/, v184 /*v440*/ offset:192
    ds_load_b128 v[28:31] /*v[540:543]*/, v184 /*v440*/ offset:224
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[66:73], v[160:167] /*v[928:935]*/, v[210:217] /*v[466:473]*/, v[66:73]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[32:35] /*v[544:547]*/, v184 /*v440*/ offset:256
    ds_load_b128 v[36:39] /*v[548:551]*/, v184 /*v440*/ offset:288
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[74:81], v[168:175] /*v[936:943]*/, v[210:217] /*v[466:473]*/, v[74:81]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[40:43] /*v[552:555]*/, v184 /*v440*/ offset:320
    ds_load_b128 v[44:47] /*v[556:559]*/, v184 /*v440*/ offset:352
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[82:89], v[176:183] /*v[944:951]*/, v[210:217] /*v[466:473]*/, v[82:89]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[48:51] /*v[560:563]*/, v184 /*v440*/ offset:384
    ds_load_b128 v[52:55] /*v[564:567]*/, v184 /*v440*/ offset:416
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[90:97], v[184:191] /*v[952:959]*/, v[210:217] /*v[466:473]*/, v[90:97]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[56:59] /*v[568:571]*/, v184 /*v440*/ offset:448
    ds_load_b128 v[60:63] /*v[572:575]*/, v184 /*v440*/ offset:480
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[2:9], v[192:199] /*v[960:967]*/, v[210:217] /*v[466:473]*/, v[2:9]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[64:67] /*v[576:579]*/, v184 /*v440*/ offset:512
    ds_load_b128 v[68:71] /*v[580:583]*/, v184 /*v440*/ offset:544
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[10:17], v[200:207] /*v[968:975]*/, v[210:217] /*v[466:473]*/, v[10:17]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[72:75] /*v[584:587]*/, v184 /*v440*/ offset:576
    ds_load_b128 v[76:79] /*v[588:591]*/, v184 /*v440*/ offset:608
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[18:25], v[208:215] /*v[976:983]*/, v[210:217] /*v[466:473]*/, v[18:25]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[80:83] /*v[592:595]*/, v184 /*v440*/ offset:640
    ds_load_b128 v[84:87] /*v[596:599]*/, v184 /*v440*/ offset:672
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[26:33], v[216:223] /*v[984:991]*/, v[210:217] /*v[466:473]*/, v[26:33]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[88:91] /*v[600:603]*/, v184 /*v440*/ offset:704
    ds_load_b128 v[92:95] /*v[604:607]*/, v184 /*v440*/ offset:736
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[34:41], v[224:231] /*v[992:999]*/, v[210:217] /*v[466:473]*/, v[34:41]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[96:99] /*v[608:611]*/, v184 /*v440*/ offset:768
    ds_load_b128 v[100:103] /*v[612:615]*/, v184 /*v440*/ offset:800
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[42:49], v[232:239] /*v[1000:1007]*/, v[210:217] /*v[466:473]*/, v[42:49]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[104:107] /*v[616:619]*/, v184 /*v440*/ offset:832
    ds_load_b128 v[108:111] /*v[620:623]*/, v184 /*v440*/ offset:864
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[50:57], v[240:247] /*v[1008:1015]*/, v[210:217] /*v[466:473]*/, v[50:57]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[112:115] /*v[624:627]*/, v184 /*v440*/ offset:896
    ds_load_b128 v[116:119] /*v[628:631]*/, v184 /*v440*/ offset:928
    s_set_vgpr_msb 0x8107
    v_wmma_f32_16x16x32_bf16 v[58:65], v[248:255] /*v[1016:1023]*/, v[210:217] /*v[466:473]*/, v[58:65]
    s_set_vgpr_msb 0x781
    ds_load_b128 v[120:123] /*v[632:635]*/, v184 /*v440*/ offset:960
    ds_load_b128 v[124:127] /*v[636:639]*/, v184 /*v440*/ offset:992
    s_set_vgpr_msb 0x8100
    s_cbranch_vccz .Lprimary_21628
    v_mov_b32_e32 v234, v252
.Lprimary_13488:
    s_and_b32 s0, s39, exec_lo
    s_cselect_b32 s0, s35, s75
    s_add_co_i32 s40, s40, s91
    s_sub_co_i32 s0, s0, s83
    s_lshl_b32 s1, s40, 6
    s_wait_kmcnt 0x0
    s_add_co_i32 s8, s1, s0
    s_cmp_lt_i32 s8, 16
    s_cselect_b32 s1, -1, 0
    s_cmp_eq_u32 s84, -2
    s_cselect_b32 s0, -1, 0
    s_or_b32 s1, s1, s0
    s_and_b32 s1, s1, exec_lo
    s_cselect_b32 s1, 1, 0
    s_cmp_lg_u32 s1, 1
    s_cbranch_scc0 .Lprimary_20608
    s_mov_b32 s58, s86
    s_mov_b32 s69, s60
.Lprimary_13560:
    s_add_co_i32 s0, s55, 0x8200
    s_cmp_lg_u32 s0, 0x20800
    s_cselect_b32 s84, s0, 0
    s_xor_b32 s54, s54, 2
    s_sub_co_u32 s0, s102, s71
    s_max_i32 s100, s0, 0
    s_mul_i32 s3, s54, 0x8200
    s_lshr_b64 s[0:1], s[100:101], 16
    s_lshl_b32 s65, s100, 16
    s_mov_b32 s66, s0
    s_add_co_i32 s57, s89, s3
    s_sub_co_i32 s55, s84, s55
    tensor_load_to_lds s[56:59], s[64:71], s[16:19], s[20:23]
    s_wait_dscnt 0x1e
    s_wait_alu depctr_vm_vsrc(6)
    s_set_vgpr_msb 6
    v_wmma_f32_16x16x32_bf16 v[226:233], v[0:7] /*v[512:519]*/, v[174:181] /*v[430:437]*/, 0
    s_addk_co_i32 s57, 0x2080
    s_set_vgpr_msb 0x640
    v_cndmask_b32_e32 v201 /*v457*/, v235, v252, vcc_lo
    s_add_co_i32 s2, s81, 3
    s_add_co_i32 s80, s80, s9
    s_add_co_i32 s88, s88, s55
    s_cmp_lt_i32 s2, s79
    s_set_vgpr_msb 0x4011
    v_fma_f32 v235, v36 /*v292*/, s52, -v201 /*v457*/
    s_cselect_b32 s8, 0, s79
    s_wait_tensorcnt 0xa
    tensor_load_to_lds s[56:59], s[64:71], s[24:27], s[28:31]
    s_cselect_b32 s3, 0, 0
    s_cselect_b32 s2, s95, s104
    s_cselect_b32 s1, s97, s99
    s_cselect_b32 s0, s96, s98
    s_lshl_b32 s8, s8, 8
    s_set_vgpr_msb 0x1151
    v_fma_f32 v36 /*v292*/, v55 /*v311*/, s52, -v201 /*v457*/
    s_sub_co_i32 s8, s33, s8
    s_set_vgpr_msb 0x5111
    v_fma_f32 v255, v54 /*v310*/, s52, -v201 /*v457*/
    s_addk_co_i32 s8, 0x100
    s_buffer_load_b512 s[36:51], s[0:3], s8 offset:0x0 nv
    s_set_vgpr_msb 0x1106
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[226:233], v[8:15] /*v[520:527]*/, v[166:173] /*v[422:429]*/, v[226:233]
    s_set_vgpr_msb 0x681
    ds_load_b128 v[240:243] /*v[752:755]*/, v184 /*v440*/ offset:17536
    s_set_vgpr_msb 0x8111
    v_fma_f32 v252, v67 /*v323*/, s52, -v201 /*v457*/
    s_set_vgpr_msb 0x1140
    v_exp_f32_e32 v185 /*v441*/, v235
    s_set_vgpr_msb 0x4081
    ds_load_b128 v[248:251] /*v[760:763]*/, v184 /*v440*/ offset:17600
    ds_load_b128 v[252:255] /*v[764:767]*/, v184 /*v440*/ offset:17632
    s_set_vgpr_msb 0x8141
    v_exp_f32_e32 v67 /*v323*/, v36 /*v292*/
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[244:247] /*v[756:759]*/, v184 /*v440*/ offset:17568
    s_set_vgpr_msb 0x8106
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[16:23] /*v[528:535]*/, v[158:165] /*v[414:421]*/, v[226:233]
    s_set_vgpr_msb 0x600
    v_exp_f32_e32 v235, v252
    v_nop
    s_set_vgpr_msb 17
    v_fma_f32 v252, v37 /*v293*/, s52, -v201 /*v457*/
    s_set_vgpr_msb 0x1181
    ds_load_b128 v[128:131] /*v[640:643]*/, v184 /*v440*/ offset:16640
    ds_load_b128 v[132:135] /*v[644:647]*/, v184 /*v440*/ offset:16672
    s_set_vgpr_msb 0x8106
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[24:31] /*v[536:543]*/, v[150:157] /*v[406:413]*/, v[226:233]
    s_set_vgpr_msb 0x611
    v_fma_f32 v254, v38 /*v294*/, s52, -v201 /*v457*/
    s_set_vgpr_msb 0x1140
    v_exp_f32_e32 v186 /*v442*/, v252
    s_set_vgpr_msb 0x4081
    ds_load_b128 v[136:139] /*v[648:651]*/, v184 /*v440*/ offset:16704
    ds_load_b128 v[140:143] /*v[652:655]*/, v184 /*v440*/ offset:16736
    s_set_vgpr_msb 0x8151
    v_fma_f32 v37 /*v293*/, v56 /*v312*/, s52, -v201 /*v457*/
    v_fma_f32 v36 /*v292*/, v57 /*v313*/, s52, -v201 /*v457*/
    s_set_vgpr_msb 0x5106
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[32:39] /*v[544:551]*/, v[142:149] /*v[398:405]*/, v[226:233]
    s_set_vgpr_msb 0x640
    v_exp_f32_e32 v187 /*v443*/, v254
    s_set_vgpr_msb 0x4011
    v_fma_f32 v252, v39 /*v295*/, s52, -v201 /*v457*/
    s_set_vgpr_msb 0x1181
    ds_load_b128 v[144:147] /*v[656:659]*/, v184 /*v440*/ offset:16768
    ds_load_b128 v[148:151] /*v[660:663]*/, v184 /*v440*/ offset:16800
    s_set_vgpr_msb 0x8106
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[40:47] /*v[552:559]*/, v[134:141] /*v[390:397]*/, v[226:233]
    s_set_vgpr_msb 0x611
    v_fma_f32 v254, v40 /*v296*/, s52, -v201 /*v457*/
    s_set_vgpr_msb 0x1140
    v_exp_f32_e32 v188 /*v444*/, v252
    s_set_vgpr_msb 0x4081
    ds_load_b128 v[152:155] /*v[664:667]*/, v184 /*v440*/ offset:16832
    ds_load_b128 v[156:159] /*v[668:671]*/, v184 /*v440*/ offset:16864
    s_set_vgpr_msb 0x8141
    v_exp_f32_e32 v68 /*v324*/, v37 /*v293*/
    s_set_vgpr_msb 0x4106
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[48:55] /*v[560:567]*/, v[126:133] /*v[382:389]*/, v[226:233]
    s_set_vgpr_msb 0x640
    v_exp_f32_e32 v189 /*v445*/, v254
    s_set_vgpr_msb 0x4011
    v_fma_f32 v252, v41 /*v297*/, s52, -v201 /*v457*/
    s_set_vgpr_msb 0x1181
    ds_load_b128 v[160:163] /*v[672:675]*/, v184 /*v440*/ offset:16896
    ds_load_b128 v[164:167] /*v[676:679]*/, v184 /*v440*/ offset:16928
    s_set_vgpr_msb 0x8106
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[56:63] /*v[568:575]*/, v[118:125] /*v[374:381]*/, v[226:233]
    s_set_vgpr_msb 0x611
    v_fma_f32 v254, v42 /*v298*/, s52, -v201 /*v457*/
    s_set_vgpr_msb 0x1140
    v_exp_f32_e32 v191 /*v447*/, v252
    s_set_vgpr_msb 0x4081
    ds_load_b128 v[168:171] /*v[680:683]*/, v184 /*v440*/ offset:16960
    ds_load_b128 v[172:175] /*v[684:687]*/, v184 /*v440*/ offset:16992
    s_set_vgpr_msb 0x8151
    v_fma_f32 v37 /*v293*/, v58 /*v314*/, s52, -v201 /*v457*/
    v_exp_f32_e32 v69 /*v325*/, v36 /*v292*/
    s_set_vgpr_msb 0x5106
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[64:71] /*v[576:583]*/, v[110:117] /*v[366:373]*/, v[226:233]
    s_set_vgpr_msb 0x640
    v_exp_f32_e32 v190 /*v446*/, v254
    s_set_vgpr_msb 0x4011
    v_fma_f32 v252, v43 /*v299*/, s52, -v201 /*v457*/
    s_set_vgpr_msb 0x1181
    ds_load_b128 v[176:179] /*v[688:691]*/, v184 /*v440*/ offset:17024
    ds_load_b128 v[180:183] /*v[692:695]*/, v184 /*v440*/ offset:17056
    s_set_vgpr_msb 0x8106
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[72:79] /*v[584:591]*/, v[102:109] /*v[358:365]*/, v[226:233]
    s_set_vgpr_msb 0x611
    v_fma_f32 v254, v44 /*v300*/, s52, -v201 /*v457*/
    s_set_vgpr_msb 0x1140
    v_exp_f32_e32 v192 /*v448*/, v252
    s_set_vgpr_msb 0x4081
    ds_load_b128 v[184:187] /*v[696:699]*/, v184 /*v440*/ offset:17088
    ds_load_b128 v[188:191] /*v[700:703]*/, v184 /*v440*/ offset:17120
    s_set_vgpr_msb 0x8141
    v_exp_f32_e32 v182 /*v438*/, v37 /*v293*/
    s_set_vgpr_msb 0x4106
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[80:87] /*v[592:599]*/, v[94:101] /*v[350:357]*/, v[226:233]
    s_set_vgpr_msb 0x640
    v_exp_f32_e32 v193 /*v449*/, v254
    s_set_vgpr_msb 0x4011
    v_fma_f32 v252, v45 /*v301*/, s52, -v201 /*v457*/
    s_set_vgpr_msb 0x1181
    ds_load_b128 v[192:195] /*v[704:707]*/, v184 /*v440*/ offset:17152
    ds_load_b128 v[196:199] /*v[708:711]*/, v184 /*v440*/ offset:17184
    s_set_vgpr_msb 0x8106
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[88:95] /*v[600:607]*/, v[86:93] /*v[342:349]*/, v[226:233]
    s_set_vgpr_msb 0x611
    v_fma_f32 v254, v46 /*v302*/, s52, -v201 /*v457*/
    s_set_vgpr_msb 0x1140
    v_exp_f32_e32 v194 /*v450*/, v252
    s_set_vgpr_msb 0x4081
    ds_load_b128 v[200:203] /*v[712:715]*/, v184 /*v440*/ offset:17216
    ds_load_b128 v[204:207] /*v[716:719]*/, v184 /*v440*/ offset:17248
    s_set_vgpr_msb 0x8151
    v_fma_f32 v36 /*v292*/, v59 /*v315*/, s52, -v201 /*v457*/
    v_fma_f32 v37 /*v293*/, v60 /*v316*/, s52, -v201 /*v457*/
    s_set_vgpr_msb 0x5106
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[96:103] /*v[608:615]*/, v[78:85] /*v[334:341]*/, v[226:233]
    s_set_vgpr_msb 0x640
    v_exp_f32_e32 v195 /*v451*/, v254
    s_set_vgpr_msb 0x4011
    v_fma_f32 v252, v47 /*v303*/, s52, -v201 /*v457*/
    s_set_vgpr_msb 0x1181
    ds_load_b128 v[208:211] /*v[720:723]*/, v184 /*v440*/ offset:17280
    ds_load_b128 v[212:215] /*v[724:727]*/, v184 /*v440*/ offset:17312
    s_set_vgpr_msb 0x8106
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[104:111] /*v[616:623]*/, v[70:77] /*v[326:333]*/, v[226:233]
    s_set_vgpr_msb 0x611
    v_fma_f32 v254, v48 /*v304*/, s52, -v201 /*v457*/
    s_set_vgpr_msb 0x1140
    v_exp_f32_e32 v196 /*v452*/, v252
    s_set_vgpr_msb 0x4081
    ds_load_b128 v[216:219] /*v[728:731]*/, v184 /*v440*/ offset:17344
    ds_load_b128 v[220:223] /*v[732:735]*/, v184 /*v440*/ offset:17376
    s_set_vgpr_msb 0x8141
    v_exp_f32_e32 v60 /*v316*/, v36 /*v292*/
    s_set_vgpr_msb 0x4102
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[112:119] /*v[624:631]*/, v[244:251], v[226:233]
    s_set_vgpr_msb 0x211
    v_fma_f32 v252, v49 /*v305*/, s52, -v201 /*v457*/
    s_set_vgpr_msb 0x1140
    v_exp_f32_e32 v197 /*v453*/, v254
    s_set_vgpr_msb 0x4081
    ds_load_b128 v[224:227] /*v[736:739]*/, v184 /*v440*/ offset:17408
    ds_load_b128 v[228:231] /*v[740:743]*/, v184 /*v440*/ offset:17440
    s_set_vgpr_msb 0x8141
    v_exp_f32_e32 v183 /*v439*/, v37 /*v293*/
    s_set_vgpr_msb 0x4102
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[226:233], v[120:127] /*v[632:639]*/, v[236:243], v[226:233]
    s_set_vgpr_msb 0x211
    v_fma_f32 v254, v50 /*v306*/, s52, -v201 /*v457*/
    s_set_vgpr_msb 0x1151
    v_fma_f32 v36 /*v292*/, v61 /*v317*/, s52, -v201 /*v457*/
    v_fma_f32 v37 /*v293*/, v62 /*v318*/, s52, -v201 /*v457*/
    s_set_vgpr_msb 0x5140
    v_exp_f32_e32 v198 /*v454*/, v252
    s_set_vgpr_msb 0x4081
    ds_load_b128 v[232:235] /*v[744:747]*/, v184 /*v440*/ offset:17472
    ds_load_b128 v[236:239] /*v[748:751]*/, v184 /*v440*/ offset:17504
    s_set_vgpr_msb 0x8140
    v_exp_f32_e32 v199 /*v455*/, v254
    s_set_vgpr_msb 0x4011
    v_fma_f32 v252, v51 /*v307*/, s52, -v201 /*v457*/
    v_fma_f32 v254, v52 /*v308*/, s52, -v201 /*v457*/
    s_set_vgpr_msb 0x1151
    v_exp_f32_e32 v61 /*v317*/, v36 /*v292*/
    v_nop
    v_fma_f32 v36 /*v292*/, v63 /*v319*/, s52, -v201 /*v457*/
    v_exp_f32_e32 v62 /*v318*/, v37 /*v293*/
    v_nop
    v_fma_f32 v37 /*v293*/, v64 /*v320*/, s52, -v201 /*v457*/
    s_set_vgpr_msb 0x5140
    v_exp_f32_e32 v200 /*v456*/, v252
    s_set_vgpr_msb 0x4000
    v_exp_f32_e32 v252, v254
    v_nop
    s_set_vgpr_msb 17
    v_fma_f32 v254, v53 /*v309*/, s52, -v201 /*v457*/
    s_set_vgpr_msb 0x1151
    v_exp_f32_e32 v63 /*v319*/, v36 /*v292*/
    v_nop
    v_fma_f32 v36 /*v292*/, v65 /*v321*/, s52, -v201 /*v457*/
    v_exp_f32_e32 v64 /*v320*/, v37 /*v293*/
    v_nop
    v_fma_f32 v37 /*v293*/, v66 /*v322*/, s52, -v201 /*v457*/
    s_set_vgpr_msb 0x5100
    v_exp_f32_e32 v254, v254
    v_exp_f32_e32 v255, v255
    s_set_vgpr_msb 0x41
    v_exp_f32_e32 v65 /*v321*/, v36 /*v292*/
    v_exp_f32_e32 v66 /*v322*/, v37 /*v293*/
    s_wait_dscnt 0x1a
    v_nop
    s_set_vgpr_msb 0x4156
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[128:135] /*v[640:647]*/, v[174:181] /*v[430:437]*/, 0
    v_add3_u32 v52 /*v308*/, s80, v204 /*v460*/, v205 /*v461*/
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v44 /*v300*/, v185 /*v441*/, v186 /*v442*/
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[4:7] /*v[516:519]*/, v52 /*v308*/ offset:32
    ds_load_b128 v[0:3] /*v[512:515]*/, v52 /*v308*/
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[136:143] /*v[648:655]*/, v[166:173] /*v[422:429]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v45 /*v301*/, v187 /*v443*/, v188 /*v444*/
    v_add_f32_e32 v44 /*v300*/, v44 /*v300*/, v45 /*v301*/
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[8:11] /*v[520:523]*/, v52 /*v308*/ offset:64
    ds_load_b128 v[12:15] /*v[524:527]*/, v52 /*v308*/ offset:96
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[144:151] /*v[656:663]*/, v[158:165] /*v[414:421]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5645
    v_dual_add_f32 v45 /*v301*/, v189 /*v445*/, v191 /*v447*/ :: v_dual_add_f32 v46 /*v302*/, v190 /*v446*/, v192 /*v448*/
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[16:19] /*v[528:531]*/, v52 /*v308*/ offset:128
    ds_load_b128 v[20:23] /*v[532:535]*/, v52 /*v308*/ offset:160
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[152:159] /*v[664:671]*/, v[150:157] /*v[406:413]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v45 /*v301*/, v45 /*v301*/, v46 /*v302*/
    v_add_f32_e32 v44 /*v300*/, v44 /*v300*/, v45 /*v301*/
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[24:27] /*v[536:539]*/, v52 /*v308*/ offset:192
    ds_load_b128 v[28:31] /*v[540:543]*/, v52 /*v308*/ offset:224
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[160:167] /*v[672:679]*/, v[142:149] /*v[398:405]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5645
    v_dual_add_f32 v45 /*v301*/, v193 /*v449*/, v194 /*v450*/ :: v_dual_add_f32 v46 /*v302*/, v195 /*v451*/, v196 /*v452*/
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[32:35] /*v[544:547]*/, v52 /*v308*/ offset:256
    ds_load_b128 v[36:39] /*v[548:551]*/, v52 /*v308*/ offset:288
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[168:175] /*v[680:687]*/, v[134:141] /*v[390:397]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v45 /*v301*/, v45 /*v301*/, v46 /*v302*/
    v_add_f32_e32 v46 /*v302*/, v197 /*v453*/, v198 /*v454*/
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[40:43] /*v[552:555]*/, v52 /*v308*/ offset:320
    ds_load_b128 v[44:47] /*v[556:559]*/, v52 /*v308*/ offset:352
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[176:183] /*v[688:695]*/, v[126:133] /*v[382:389]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v47 /*v303*/, v199 /*v455*/, v200 /*v456*/
    v_add_f32_e32 v46 /*v302*/, v46 /*v302*/, v47 /*v303*/
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[48:51] /*v[560:563]*/, v52 /*v308*/ offset:384
    ds_load_b128 v[52:55] /*v[564:567]*/, v52 /*v308*/ offset:416
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[184:191] /*v[696:703]*/, v[118:125] /*v[374:381]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v45 /*v301*/, v45 /*v301*/, v46 /*v302*/
    v_add_f32_e32 v44 /*v300*/, v44 /*v300*/, v45 /*v301*/
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[56:59] /*v[568:571]*/, v52 /*v308*/ offset:448
    ds_load_b128 v[60:63] /*v[572:575]*/, v52 /*v308*/ offset:480
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[192:199] /*v[704:711]*/, v[110:117] /*v[366:373]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5640
    v_add_f32_e32 v45 /*v301*/, v252, v254
    s_set_vgpr_msb 0x4044
    v_add_f32_e32 v46 /*v302*/, v255, v67 /*v323*/
    s_set_vgpr_msb 0x4481
    ds_load_b128 v[64:67] /*v[576:579]*/, v52 /*v308*/ offset:512
    ds_load_b128 v[68:71] /*v[580:583]*/, v52 /*v308*/ offset:544
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[200:207] /*v[712:719]*/, v[102:109] /*v[358:365]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5645
    v_dual_add_f32 v45 /*v301*/, v45 /*v301*/, v46 /*v302*/ :: v_dual_add_f32 v46 /*v302*/, v68 /*v324*/, v69 /*v325*/
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[72:75] /*v[584:587]*/, v52 /*v308*/ offset:576
    ds_load_b128 v[76:79] /*v[588:591]*/, v52 /*v308*/ offset:608
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[208:215] /*v[720:727]*/, v[94:101] /*v[350:357]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v47 /*v303*/, v182 /*v438*/, v60 /*v316*/
    v_add_f32_e32 v46 /*v302*/, v46 /*v302*/, v47 /*v303*/
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[80:83] /*v[592:595]*/, v52 /*v308*/ offset:640
    ds_load_b128 v[84:87] /*v[596:599]*/, v52 /*v308*/ offset:672
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[216:223] /*v[728:735]*/, v[86:93] /*v[342:349]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5645
    v_dual_add_f32 v47 /*v303*/, v183 /*v439*/, v61 /*v317*/ :: v_dual_add_f32 v45 /*v301*/, v45 /*v301*/, v46 /*v302*/
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[88:91] /*v[600:603]*/, v52 /*v308*/ offset:704
    ds_load_b128 v[92:95] /*v[604:607]*/, v52 /*v308*/ offset:736
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[224:231] /*v[736:743]*/, v[78:85] /*v[334:341]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v46 /*v302*/, v62 /*v318*/, v63 /*v319*/
    v_add_f32_e32 v46 /*v302*/, v47 /*v303*/, v46 /*v302*/
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[96:99] /*v[608:611]*/, v52 /*v308*/ offset:768
    ds_load_b128 v[100:103] /*v[612:615]*/, v52 /*v308*/ offset:800
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[232:239] /*v[744:751]*/, v[70:77] /*v[326:333]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v47 /*v303*/, v64 /*v320*/, v65 /*v321*/
    s_set_vgpr_msb 0x4541
    v_add_f32_e32 v48 /*v304*/, v66 /*v322*/, v235
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[104:107] /*v[616:619]*/, v52 /*v308*/ offset:832
    ds_load_b128 v[108:111] /*v[620:623]*/, v52 /*v308*/ offset:864
    s_set_vgpr_msb 0x8152
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[240:247] /*v[752:759]*/, v[244:251], v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5245
    v_add_f32_e32 v47 /*v303*/, v47 /*v303*/, v48 /*v304*/
    v_add_f32_e32 v46 /*v302*/, v46 /*v302*/, v47 /*v303*/
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[112:115] /*v[624:627]*/, v52 /*v308*/ offset:896
    ds_load_b128 v[116:119] /*v[628:631]*/, v52 /*v308*/ offset:928
    s_set_vgpr_msb 0x8152
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[248:255] /*v[760:767]*/, v[236:243], v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5245
    v_add_f32_e32 v45 /*v301*/, v45 /*v301*/, v46 /*v302*/
    s_wait_alu depctr_vm_vsrc(6)
    v_add_f32_e32 v184 /*v440*/, v44 /*v300*/, v45 /*v301*/
    s_set_vgpr_msb 0x4581
    ds_load_b128 v[120:123] /*v[632:635]*/, v52 /*v308*/ offset:960
    ds_load_b128 v[124:127] /*v[636:639]*/, v52 /*v308*/ offset:992
    s_set_vgpr_msb 0x8141
    v_permlane_xor_b32 v201 /*v457*/, v184 /*v440*/, 16, 32
    s_set_vgpr_msb 0x4181
    ds_load_b128 v[128:131] /*v[640:643]*/, v52 /*v308*/ offset:16640
    s_set_vgpr_msb 0x8146
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[0:7] /*v[512:519]*/, v[174:181] /*v[430:437]*/, 0
    s_set_vgpr_msb 0x4681
    ds_load_b128 v[132:135] /*v[644:647]*/, v52 /*v308*/ offset:16672
    s_wait_alu depctr_va_vdst(0)
    ds_load_b128 v[136:139] /*v[648:651]*/, v52 /*v308*/ offset:16704
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[8:15] /*v[520:527]*/, v[166:173] /*v[422:429]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[140:143] /*v[652:655]*/, v52 /*v308*/ offset:16736
    ds_load_b128 v[144:147] /*v[656:659]*/, v52 /*v308*/ offset:16768
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[16:23] /*v[528:535]*/, v[158:165] /*v[414:421]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[148:151] /*v[660:663]*/, v52 /*v308*/ offset:16800
    ds_load_b128 v[152:155] /*v[664:667]*/, v52 /*v308*/ offset:16832
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[24:31] /*v[536:543]*/, v[150:157] /*v[406:413]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[156:159] /*v[668:671]*/, v52 /*v308*/ offset:16864
    ds_load_b128 v[160:163] /*v[672:675]*/, v52 /*v308*/ offset:16896
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[32:39] /*v[544:551]*/, v[142:149] /*v[398:405]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[164:167] /*v[676:679]*/, v52 /*v308*/ offset:16928
    ds_load_b128 v[168:171] /*v[680:683]*/, v52 /*v308*/ offset:16960
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[40:47] /*v[552:559]*/, v[134:141] /*v[390:397]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[172:175] /*v[684:687]*/, v52 /*v308*/ offset:16992
    ds_load_b128 v[176:179] /*v[688:691]*/, v52 /*v308*/ offset:17024
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[48:55] /*v[560:567]*/, v[126:133] /*v[382:389]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[180:183] /*v[692:695]*/, v52 /*v308*/ offset:17056
    ds_load_b128 v[184:187] /*v[696:699]*/, v52 /*v308*/ offset:17088
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[56:63] /*v[568:575]*/, v[118:125] /*v[374:381]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[188:191] /*v[700:703]*/, v52 /*v308*/ offset:17120
    ds_load_b128 v[192:195] /*v[704:707]*/, v52 /*v308*/ offset:17152
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[64:71] /*v[576:583]*/, v[110:117] /*v[366:373]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[196:199] /*v[708:711]*/, v52 /*v308*/ offset:17184
    ds_load_b128 v[200:203] /*v[712:715]*/, v52 /*v308*/ offset:17216
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[72:79] /*v[584:591]*/, v[102:109] /*v[358:365]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[204:207] /*v[716:719]*/, v52 /*v308*/ offset:17248
    ds_load_b128 v[208:211] /*v[720:723]*/, v52 /*v308*/ offset:17280
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[80:87] /*v[592:599]*/, v[94:101] /*v[350:357]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[212:215] /*v[724:727]*/, v52 /*v308*/ offset:17312
    ds_load_b128 v[216:219] /*v[728:731]*/, v52 /*v308*/ offset:17344
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[88:95] /*v[600:607]*/, v[86:93] /*v[342:349]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[220:223] /*v[732:735]*/, v52 /*v308*/ offset:17376
    ds_load_b128 v[224:227] /*v[736:739]*/, v52 /*v308*/ offset:17408
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[96:103] /*v[608:615]*/, v[78:85] /*v[334:341]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[228:231] /*v[740:743]*/, v52 /*v308*/ offset:17440
    ds_load_b128 v[232:235] /*v[744:747]*/, v52 /*v308*/ offset:17472
    s_set_vgpr_msb 0x8156
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[104:111] /*v[616:623]*/, v[70:77] /*v[326:333]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5681
    ds_load_b128 v[236:239] /*v[748:751]*/, v52 /*v308*/ offset:17504
    ds_load_b128 v[240:243] /*v[752:755]*/, v52 /*v308*/ offset:17536
    s_set_vgpr_msb 0x8152
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[112:119] /*v[624:631]*/, v[244:251], v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5281
    ds_load_b128 v[244:247] /*v[756:759]*/, v52 /*v308*/ offset:17568
    ds_load_b128 v[248:251] /*v[760:763]*/, v52 /*v308*/ offset:17600
    s_set_vgpr_msb 0x8152
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[120:127] /*v[632:639]*/, v[236:243], v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5281
    ds_load_b128 v[252:255] /*v[764:767]*/, v52 /*v308*/ offset:17632
    s_wait_dscnt 0x1e
    s_wait_alu depctr_vm_vsrc(0)
    s_set_vgpr_msb 0x8146
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[128:135] /*v[640:647]*/, v[174:181] /*v[430:437]*/, 0
    s_set_vgpr_msb 0x4640
    v_add_nc_u32_e32 v202 /*v458*/, s88, v1
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x40c1
    ds_load_tr16_b128 v[0:3] /*v[768:771]*/, v202 /*v458*/
    ds_load_tr16_b128 v[4:7] /*v[772:775]*/, v202 /*v458*/ offset:16640
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[136:143] /*v[648:655]*/, v[166:173] /*v[422:429]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[8:11] /*v[776:779]*/, v202 /*v458*/ offset:16
    ds_load_tr16_b128 v[16:19] /*v[784:787]*/, v202 /*v458*/ offset:32
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[144:151] /*v[656:663]*/, v[158:165] /*v[414:421]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[24:27] /*v[792:795]*/, v202 /*v458*/ offset:48
    ds_load_tr16_b128 v[12:15] /*v[780:783]*/, v202 /*v458*/ offset:16656
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[152:159] /*v[664:671]*/, v[150:157] /*v[406:413]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[20:23] /*v[788:791]*/, v202 /*v458*/ offset:16672
    ds_load_tr16_b128 v[28:31] /*v[796:799]*/, v202 /*v458*/ offset:16688
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[160:167] /*v[672:679]*/, v[142:149] /*v[398:405]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[32:35] /*v[800:803]*/, v202 /*v458*/ offset:64
    ds_load_tr16_b128 v[36:39] /*v[804:807]*/, v202 /*v458*/ offset:16704
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[168:175] /*v[680:687]*/, v[134:141] /*v[390:397]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[40:43] /*v[808:811]*/, v202 /*v458*/ offset:80
    ds_load_tr16_b128 v[44:47] /*v[812:815]*/, v202 /*v458*/ offset:16720
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[176:183] /*v[688:695]*/, v[126:133] /*v[382:389]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[48:51] /*v[816:819]*/, v202 /*v458*/ offset:96
    ds_load_tr16_b128 v[52:55] /*v[820:823]*/, v202 /*v458*/ offset:16736
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[184:191] /*v[696:703]*/, v[118:125] /*v[374:381]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[56:59] /*v[824:827]*/, v202 /*v458*/ offset:112
    ds_load_tr16_b128 v[60:63] /*v[828:831]*/, v202 /*v458*/ offset:16752
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[192:199] /*v[704:711]*/, v[110:117] /*v[366:373]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[64:67] /*v[832:835]*/, v202 /*v458*/ offset:256
    ds_load_tr16_b128 v[68:71] /*v[836:839]*/, v202 /*v458*/ offset:16896
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[200:207] /*v[712:719]*/, v[102:109] /*v[358:365]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[72:75] /*v[840:843]*/, v202 /*v458*/ offset:272
    ds_load_tr16_b128 v[76:79] /*v[844:847]*/, v202 /*v458*/ offset:16912
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[208:215] /*v[720:727]*/, v[94:101] /*v[350:357]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[80:83] /*v[848:851]*/, v202 /*v458*/ offset:288
    ds_load_tr16_b128 v[84:87] /*v[852:855]*/, v202 /*v458*/ offset:16928
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[216:223] /*v[728:735]*/, v[86:93] /*v[342:349]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[88:91] /*v[856:859]*/, v202 /*v458*/ offset:304
    ds_load_tr16_b128 v[92:95] /*v[860:863]*/, v202 /*v458*/ offset:16944
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[224:231] /*v[736:743]*/, v[78:85] /*v[334:341]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[96:99] /*v[864:867]*/, v202 /*v458*/ offset:320
    ds_load_tr16_b128 v[100:103] /*v[868:871]*/, v202 /*v458*/ offset:16960
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[232:239] /*v[744:751]*/, v[70:77] /*v[326:333]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[104:107] /*v[872:875]*/, v202 /*v458*/ offset:336
    ds_load_tr16_b128 v[108:111] /*v[876:879]*/, v202 /*v458*/ offset:16976
    s_set_vgpr_msb 0xc152
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[240:247] /*v[752:759]*/, v[244:251], v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x52c1
    ds_load_tr16_b128 v[112:115] /*v[880:883]*/, v202 /*v458*/ offset:352
    ds_load_tr16_b128 v[116:119] /*v[884:887]*/, v202 /*v458*/ offset:16992
    s_set_vgpr_msb 0xc152
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[248:255] /*v[760:767]*/, v[236:243], v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x52c1
    ds_load_tr16_b128 v[120:123] /*v[888:891]*/, v202 /*v458*/ offset:368
    ds_load_tr16_b128 v[124:127] /*v[892:895]*/, v202 /*v458*/ offset:17008
    s_cmp_lt_i32 s81, s79
    s_cselect_b32 s1, 0, s79
    s_cselect_b32 s0, s35, s75
    s_lshl_b32 s1, s1, 6
    s_sub_co_i32 s2, s90, s1
    s_cmp_le_i32 s2, s0
    s_set_vgpr_msb 0xc100
    s_cbranch_scc0 .Lprimary_22708
.Lprimary_16920:
    s_add_co_i32 s0, s5, 0x8200
    s_set_vgpr_msb 0x45
    v_add_f32_e32 v184 /*v440*/, v184 /*v440*/, v201 /*v457*/
    s_cmp_lg_u32 s0, 0x20800
    s_cselect_b32 s2, s0, 0
    s_add_co_i32 s0, s63, s55
    v_add_f32_e32 v34 /*v290*/, v34 /*v290*/, v184 /*v440*/
    s_sub_co_i32 s1, s2, s5
    s_add_co_i32 s8, s6, s1
    s_set_vgpr_msb 0x45c1
    ds_load_tr16_b128 v[132:135] /*v[900:903]*/, v202 /*v458*/ offset:17152
    s_set_vgpr_msb 0xc145
    v_cvt_pk_bf16_f32 v212 /*v468*/, v189 /*v445*/, v191 /*v447*/
    v_cvt_pk_bf16_f32 v211 /*v467*/, v187 /*v443*/, v188 /*v444*/
    s_set_vgpr_msb 0x45c1
    ds_load_tr16_b128 v[156:159] /*v[924:927]*/, v202 /*v458*/ offset:17200
    ds_load_tr16_b128 v[160:163] /*v[928:931]*/, v202 /*v458*/ offset:576
    s_set_vgpr_msb 0xc145
    v_cvt_pk_bf16_f32 v210 /*v466*/, v185 /*v441*/, v186 /*v442*/
    v_cvt_pk_bf16_f32 v217 /*v473*/, v199 /*v455*/, v200 /*v456*/
    s_set_vgpr_msb 0x45c1
    ds_load_tr16_b128 v[164:167] /*v[932:935]*/, v202 /*v458*/ offset:17216
    ds_load_tr16_b128 v[168:171] /*v[936:939]*/, v202 /*v458*/ offset:592
    s_set_vgpr_msb 0xc145
    v_cvt_pk_bf16_f32 v216 /*v472*/, v197 /*v453*/, v198 /*v454*/
    v_cvt_pk_bf16_f32 v215 /*v471*/, v195 /*v451*/, v196 /*v452*/
    s_set_vgpr_msb 0x45c1
    ds_load_tr16_b128 v[172:175] /*v[940:943]*/, v202 /*v458*/ offset:17232
    ds_load_tr16_b128 v[176:179] /*v[944:947]*/, v202 /*v458*/ offset:608
    s_set_vgpr_msb 0xc145
    v_cvt_pk_bf16_f32 v214 /*v470*/, v193 /*v449*/, v194 /*v450*/
    v_cvt_pk_bf16_f32 v213 /*v469*/, v190 /*v446*/, v192 /*v448*/
    s_set_vgpr_msb 0x45c1
    ds_load_tr16_b128 v[180:183] /*v[948:951]*/, v202 /*v458*/ offset:17248
    ds_load_tr16_b128 v[184:187] /*v[952:955]*/, v202 /*v458*/ offset:624
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x22
    v_wmma_f32_16x16x32_bf16 v[178:185], v[16:23] /*v[784:791]*/, v[210:217] /*v[466:473]*/, v[178:185]
    s_set_vgpr_msb 0x740
    v_max3_num_f32 v184 /*v440*/, v226, v227, v228
    v_max3_num_f32 v185 /*v441*/, v230, v231, v232
    s_set_vgpr_msb 0x40c1
    ds_load_tr16_b128 v[188:191] /*v[956:959]*/, v202 /*v458*/ offset:17264
    ds_load_tr16_b128 v[192:195] /*v[960:963]*/, v202 /*v458*/ offset:768
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[186:193], v[24:31] /*v[792:799]*/, v[210:217] /*v[466:473]*/, v[186:193]
    s_set_vgpr_msb 0x755
    v_max3_num_f32 v186 /*v442*/, v36 /*v292*/, v37 /*v293*/, v38 /*v294*/
    s_set_vgpr_msb 0x5551
    v_max3_num_f32 v184 /*v440*/, v184 /*v440*/, v229, v185 /*v441*/
    s_set_vgpr_msb 0x51c1
    ds_load_tr16_b128 v[196:199] /*v[964:967]*/, v202 /*v458*/ offset:17408
    ds_load_tr16_b128 v[200:203] /*v[968:971]*/, v202 /*v458*/ offset:784
    s_set_vgpr_msb 0xc157
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[2:9] /*v[258:265]*/, v[32:39] /*v[800:807]*/, v[210:217] /*v[466:473]*/, v[2:9] /*v[258:265]*/
    s_set_vgpr_msb 0x5755
    v_max3_num_f32 v185 /*v441*/, v40 /*v296*/, v41 /*v297*/, v42 /*v298*/
    v_max3_num_f32 v185 /*v441*/, v186 /*v442*/, v39 /*v295*/, v185 /*v441*/
    s_set_vgpr_msb 0x55c1
    ds_load_tr16_b128 v[204:207] /*v[972:975]*/, v202 /*v458*/ offset:17424
    ds_load_tr16_b128 v[208:211] /*v[976:979]*/, v202 /*v458*/ offset:800
    s_set_vgpr_msb 0xc157
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[10:17] /*v[266:273]*/, v[40:47] /*v[808:815]*/, v[210:217] /*v[466:473]*/, v[10:17] /*v[266:273]*/
    s_set_vgpr_msb 0x5745
    v_max_num_f32_e32 v186 /*v442*/, v43 /*v299*/, v43 /*v299*/
    s_set_vgpr_msb 0x4551
    v_max3_num_f32 v184 /*v440*/, v184 /*v440*/, v233, v185 /*v441*/
    s_set_vgpr_msb 0x51c1
    ds_load_tr16_b128 v[212:215] /*v[980:983]*/, v202 /*v458*/ offset:17440
    ds_load_tr16_b128 v[216:219] /*v[984:987]*/, v202 /*v458*/ offset:816
    s_set_vgpr_msb 0xc157
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[18:25] /*v[274:281]*/, v[48:55] /*v[816:823]*/, v[210:217] /*v[466:473]*/, v[18:25] /*v[274:281]*/
    s_set_vgpr_msb 0x5755
    v_max3_num_f32 v185 /*v441*/, v44 /*v300*/, v45 /*v301*/, v46 /*v302*/
    v_max_num_f32_e32 v184 /*v440*/, v184 /*v440*/, v186 /*v442*/
    s_set_vgpr_msb 0x55c1
    ds_load_tr16_b128 v[220:223] /*v[988:991]*/, v202 /*v458*/ offset:17456
    ds_load_tr16_b128 v[224:227] /*v[992:995]*/, v202 /*v458*/ offset:832
    s_set_vgpr_msb 0xc157
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[26:33] /*v[282:289]*/, v[56:63] /*v[824:831]*/, v[210:217] /*v[466:473]*/, v[26:33] /*v[282:289]*/
    s_set_vgpr_msb 0x5755
    v_max3_num_f32 v186 /*v442*/, v48 /*v304*/, v49 /*v305*/, v50 /*v306*/
    v_max3_num_f32 v185 /*v441*/, v185 /*v441*/, v47 /*v303*/, v186 /*v442*/
    s_set_vgpr_msb 0x55c1
    ds_load_tr16_b128 v[228:231] /*v[996:999]*/, v202 /*v458*/ offset:17472
    ds_load_tr16_b128 v[232:235] /*v[1000:1003]*/, v202 /*v458*/ offset:848
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[194:201], v[64:71] /*v[832:839]*/, v[210:217] /*v[466:473]*/, v[194:201]
    s_set_vgpr_msb 0x755
    v_max3_num_f32 v186 /*v442*/, v52 /*v308*/, v53 /*v309*/, v54 /*v310*/
    v_max3_num_f32 v187 /*v443*/, v56 /*v312*/, v57 /*v313*/, v58 /*v314*/
    s_set_vgpr_msb 0x55c1
    ds_load_tr16_b128 v[236:239] /*v[1004:1007]*/, v202 /*v458*/ offset:17488
    ds_load_tr16_b128 v[240:243] /*v[1008:1011]*/, v202 /*v458*/ offset:864
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[202:209], v[72:79] /*v[840:847]*/, v[210:217] /*v[466:473]*/, v[202:209]
    s_set_vgpr_msb 0x755
    v_max3_num_f32 v186 /*v442*/, v186 /*v442*/, v55 /*v311*/, v187 /*v443*/
    v_max3_num_f32 v185 /*v441*/, v185 /*v441*/, v51 /*v307*/, v186 /*v442*/
    s_set_vgpr_msb 0x55c1
    ds_load_tr16_b128 v[244:247] /*v[1012:1015]*/, v202 /*v458*/ offset:17504
    ds_load_tr16_b128 v[248:251] /*v[1016:1019]*/, v202 /*v458*/ offset:880
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x23
    v_wmma_f32_16x16x32_bf16 v[210:217], v[80:87] /*v[848:855]*/, v[210:217] /*v[466:473]*/, v[210:217]
    s_set_vgpr_msb 0x745
    v_max_num_f32_e32 v186 /*v442*/, v59 /*v315*/, v59 /*v315*/
    v_max_num_f32_e32 v185 /*v441*/, v185 /*v441*/, v186 /*v442*/
    s_set_vgpr_msb 0x45c1
    ds_load_tr16_b128 v[252:255] /*v[1020:1023]*/, v202 /*v458*/ offset:17520
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x22
    v_wmma_f32_16x16x32_bf16 v[218:225], v[88:95] /*v[856:863]*/, v[210:217] /*v[466:473]*/, v[218:225]
    s_set_vgpr_msb 0x740
    v_max_num_f32_e32 v186 /*v442*/, v234, v234
    s_set_vgpr_msb 0x4045
    v_max3_num_f32 v184 /*v440*/, v184 /*v440*/, v185 /*v441*/, 0xff7fffff
    v_permlane_xor_b32 v185 /*v441*/, v184 /*v440*/, 16, 32
    s_set_vgpr_msb 0x45c1
    ds_load_tr16_b128 v[140:143] /*v[908:911]*/, v202 /*v458*/ offset:17168
    ds_load_tr16_b128 v[148:151] /*v[916:919]*/, v202 /*v458*/ offset:17184
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x22
    v_wmma_f32_16x16x32_bf16 v[130:137], v[96:103] /*v[864:871]*/, v[210:217] /*v[466:473]*/, v[130:137]
    s_set_vgpr_msb 0x745
    v_max_num_f32_e32 v185 /*v441*/, v185 /*v441*/, v185 /*v441*/
    v_max_num_f32_e32 v184 /*v440*/, v184 /*v440*/, v185 /*v441*/
    s_set_vgpr_msb 0x45c1
    ds_load_tr16_b128 v[144:147] /*v[912:915]*/, v202 /*v458*/ offset:544
    ds_load_tr16_b128 v[152:155] /*v[920:923]*/, v202 /*v458*/ offset:560
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x22
    v_wmma_f32_16x16x32_bf16 v[138:145], v[104:111] /*v[872:879]*/, v[210:217] /*v[466:473]*/, v[138:145]
    s_set_vgpr_msb 0x744
    v_dual_mul_f32 v185 /*v441*/, s52, v184 /*v440*/ :: v_dual_fma_f32 v184 /*v440*/, s52, v184 /*v440*/, -v234
    s_set_vgpr_msb 0x44c5
    ds_load_tr16_b128 v[128:131] /*v[896:899]*/, v202 /*v458*/ offset:512
    ds_load_tr16_b128 v[136:139] /*v[904:907]*/, v202 /*v458*/ offset:528
    v_cmp_ge_f32_e32 vcc_lo, 0x41000000, v184 /*v440*/
    s_set_vgpr_msb 0xc507
    s_wait_dscnt 0x22
    v_wmma_f32_16x16x32_bf16 v[146:153], v[112:119] /*v[880:887]*/, v[210:217] /*v[466:473]*/, v[146:153]
    s_cmp_eq_u32 vcc_lo, exec_lo
    s_cselect_b32 vcc_lo, -1, 0
    s_set_vgpr_msb 0x745
    v_max_num_f32_e32 v184 /*v440*/, v186 /*v442*/, v185 /*v441*/
    s_set_vgpr_msb 0x4507
    s_wait_dscnt 0x20
    v_wmma_f32_16x16x32_bf16 v[154:161], v[120:127] /*v[888:895]*/, v[210:217] /*v[466:473]*/, v[154:161]
    v_wmma_f32_16x16x32_bf16 v[170:177], v[8:15] /*v[776:783]*/, v[210:217] /*v[466:473]*/, v[170:177]
    v_wmma_f32_16x16x32_bf16 v[162:169], v[0:7] /*v[768:775]*/, v[210:217] /*v[466:473]*/, v[162:169]
    s_wait_dscnt 0x1
    v_wmma_f32_16x16x32_bf16 v[98:105], v[128:135] /*v[896:903]*/, v[210:217] /*v[466:473]*/, v[98:105]
    s_set_vgpr_msb 0x740
    v_add_nc_u32_e32 v185 /*v441*/, s0, v1
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x40c1
    ds_load_tr16_b128 v[0:3] /*v[768:771]*/, v185 /*v441*/
    ds_load_tr16_b128 v[4:7] /*v[772:775]*/, v185 /*v441*/ offset:16640
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x2
    v_wmma_f32_16x16x32_bf16 v[106:113], v[136:143] /*v[904:911]*/, v[210:217] /*v[466:473]*/, v[106:113]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[8:11] /*v[776:779]*/, v185 /*v441*/ offset:16
    ds_load_tr16_b128 v[16:19] /*v[784:787]*/, v185 /*v441*/ offset:32
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[114:121], v[144:151] /*v[912:919]*/, v[210:217] /*v[466:473]*/, v[114:121]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[24:27] /*v[792:795]*/, v185 /*v441*/ offset:48
    ds_load_tr16_b128 v[12:15] /*v[780:783]*/, v185 /*v441*/ offset:16656
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[122:129], v[152:159] /*v[920:927]*/, v[210:217] /*v[466:473]*/, v[122:129]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[20:23] /*v[788:791]*/, v185 /*v441*/ offset:16672
    ds_load_tr16_b128 v[28:31] /*v[796:799]*/, v185 /*v441*/ offset:16688
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[66:73], v[160:167] /*v[928:935]*/, v[210:217] /*v[466:473]*/, v[66:73]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[32:35] /*v[800:803]*/, v185 /*v441*/ offset:64
    ds_load_tr16_b128 v[36:39] /*v[804:807]*/, v185 /*v441*/ offset:16704
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[74:81], v[168:175] /*v[936:943]*/, v[210:217] /*v[466:473]*/, v[74:81]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[40:43] /*v[808:811]*/, v185 /*v441*/ offset:80
    ds_load_tr16_b128 v[44:47] /*v[812:815]*/, v185 /*v441*/ offset:16720
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[82:89], v[176:183] /*v[944:951]*/, v[210:217] /*v[466:473]*/, v[82:89]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[48:51] /*v[816:819]*/, v185 /*v441*/ offset:96
    ds_load_tr16_b128 v[52:55] /*v[820:823]*/, v185 /*v441*/ offset:16736
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[90:97], v[184:191] /*v[952:959]*/, v[210:217] /*v[466:473]*/, v[90:97]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[56:59] /*v[824:827]*/, v185 /*v441*/ offset:112
    ds_load_tr16_b128 v[60:63] /*v[828:831]*/, v185 /*v441*/ offset:16752
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[2:9], v[192:199] /*v[960:967]*/, v[210:217] /*v[466:473]*/, v[2:9]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[64:67] /*v[832:835]*/, v185 /*v441*/ offset:256
    ds_load_tr16_b128 v[68:71] /*v[836:839]*/, v185 /*v441*/ offset:16896
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[10:17], v[200:207] /*v[968:975]*/, v[210:217] /*v[466:473]*/, v[10:17]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[72:75] /*v[840:843]*/, v185 /*v441*/ offset:272
    ds_load_tr16_b128 v[76:79] /*v[844:847]*/, v185 /*v441*/ offset:16912
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[18:25], v[208:215] /*v[976:983]*/, v[210:217] /*v[466:473]*/, v[18:25]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[80:83] /*v[848:851]*/, v185 /*v441*/ offset:288
    ds_load_tr16_b128 v[84:87] /*v[852:855]*/, v185 /*v441*/ offset:16928
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[26:33], v[216:223] /*v[984:991]*/, v[210:217] /*v[466:473]*/, v[26:33]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[88:91] /*v[856:859]*/, v185 /*v441*/ offset:304
    ds_load_tr16_b128 v[92:95] /*v[860:863]*/, v185 /*v441*/ offset:16944
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[34:41], v[224:231] /*v[992:999]*/, v[210:217] /*v[466:473]*/, v[34:41]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[96:99] /*v[864:867]*/, v185 /*v441*/ offset:320
    ds_load_tr16_b128 v[100:103] /*v[868:871]*/, v185 /*v441*/ offset:16960
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[42:49], v[232:239] /*v[1000:1007]*/, v[210:217] /*v[466:473]*/, v[42:49]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[104:107] /*v[872:875]*/, v185 /*v441*/ offset:336
    ds_load_tr16_b128 v[108:111] /*v[876:879]*/, v185 /*v441*/ offset:16976
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[50:57], v[240:247] /*v[1008:1015]*/, v[210:217] /*v[466:473]*/, v[50:57]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[112:115] /*v[880:883]*/, v185 /*v441*/ offset:352
    ds_load_tr16_b128 v[116:119] /*v[884:887]*/, v185 /*v441*/ offset:16992
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[58:65], v[248:255] /*v[1016:1023]*/, v[210:217] /*v[466:473]*/, v[58:65]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[120:123] /*v[888:891]*/, v185 /*v441*/ offset:368
    ds_load_tr16_b128 v[124:127] /*v[892:895]*/, v185 /*v441*/ offset:17008
    ds_load_tr16_b128 v[132:135] /*v[900:903]*/, v185 /*v441*/ offset:17152
    s_set_vgpr_msb 0xc141
    v_cvt_pk_bf16_f32 v193 /*v449*/, v66 /*v322*/, v235
    s_set_vgpr_msb 0x4145
    v_cvt_pk_bf16_f32 v192 /*v448*/, v64 /*v320*/, v65 /*v321*/
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x45c1
    ds_load_tr16_b128 v[252:255] /*v[1020:1023]*/, v185 /*v441*/ offset:17520
    s_set_vgpr_msb 0xc145
    v_cvt_pk_bf16_f32 v191 /*v447*/, v62 /*v318*/, v63 /*v319*/
    v_cvt_pk_bf16_f32 v190 /*v446*/, v183 /*v439*/, v61 /*v317*/
    s_set_vgpr_msb 0x45c1
    ds_load_tr16_b128 v[244:247] /*v[1012:1015]*/, v185 /*v441*/ offset:17504
    ds_load_tr16_b128 v[248:251] /*v[1016:1019]*/, v185 /*v441*/ offset:880
    s_set_vgpr_msb 0xc145
    v_cvt_pk_bf16_f32 v189 /*v445*/, v182 /*v438*/, v60 /*v316*/
    v_cvt_pk_bf16_f32 v188 /*v444*/, v68 /*v324*/, v69 /*v325*/
    s_set_vgpr_msb 0x45c1
    ds_load_tr16_b128 v[236:239] /*v[1004:1007]*/, v185 /*v441*/ offset:17488
    ds_load_tr16_b128 v[240:243] /*v[1008:1011]*/, v185 /*v441*/ offset:864
    s_set_vgpr_msb 0xc144
    v_cvt_pk_bf16_f32 v187 /*v443*/, v255, v67 /*v323*/
    s_set_vgpr_msb 0x4440
    v_cvt_pk_bf16_f32 v186 /*v442*/, v252, v254
    s_set_vgpr_msb 0x40c1
    ds_load_tr16_b128 v[128:131] /*v[896:899]*/, v185 /*v441*/ offset:512
    ds_load_tr16_b128 v[136:139] /*v[904:907]*/, v185 /*v441*/ offset:528
    s_set_vgpr_msb 0xc107
    s_wait_dscnt 0x8
    v_wmma_f32_16x16x32_bf16 v[154:161], v[120:127] /*v[888:895]*/, v[186:193] /*v[442:449]*/, v[154:161]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[144:147] /*v[912:915]*/, v185 /*v441*/ offset:544
    ds_load_tr16_b128 v[152:155] /*v[920:923]*/, v185 /*v441*/ offset:560
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[146:153], v[112:119] /*v[880:887]*/, v[186:193] /*v[442:449]*/, v[146:153]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[140:143] /*v[908:911]*/, v185 /*v441*/ offset:17168
    ds_load_tr16_b128 v[148:151] /*v[916:919]*/, v185 /*v441*/ offset:17184
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[138:145], v[104:111] /*v[872:879]*/, v[186:193] /*v[442:449]*/, v[138:145]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[156:159] /*v[924:927]*/, v185 /*v441*/ offset:17200
    ds_load_tr16_b128 v[160:163] /*v[928:931]*/, v185 /*v441*/ offset:576
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[130:137], v[96:103] /*v[864:871]*/, v[186:193] /*v[442:449]*/, v[130:137]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[164:167] /*v[932:935]*/, v185 /*v441*/ offset:17216
    ds_load_tr16_b128 v[168:171] /*v[936:939]*/, v185 /*v441*/ offset:592
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[162:169], v[0:7] /*v[768:775]*/, v[186:193] /*v[442:449]*/, v[162:169]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[172:175] /*v[940:943]*/, v185 /*v441*/ offset:17232
    ds_load_tr16_b128 v[176:179] /*v[944:947]*/, v185 /*v441*/ offset:608
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[170:177], v[8:15] /*v[776:783]*/, v[186:193] /*v[442:449]*/, v[170:177]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[180:183] /*v[948:951]*/, v185 /*v441*/ offset:17248
    ds_load_tr16_b128 v[184:187] /*v[952:955]*/, v185 /*v441*/ offset:624
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[178:185], v[16:23] /*v[784:791]*/, v[186:193] /*v[442:449]*/, v[178:185]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[188:191] /*v[956:959]*/, v185 /*v441*/ offset:17264
    ds_load_tr16_b128 v[192:195] /*v[960:963]*/, v185 /*v441*/ offset:768
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[186:193], v[24:31] /*v[792:799]*/, v[186:193] /*v[442:449]*/, v[186:193]
    s_set_vgpr_msb 0x7c1
    ds_load_tr16_b128 v[196:199] /*v[964:967]*/, v185 /*v441*/ offset:17408
    ds_load_tr16_b128 v[200:203] /*v[968:971]*/, v185 /*v441*/ offset:784
    s_set_vgpr_msb 0xc157
    v_wmma_f32_16x16x32_bf16 v[2:9] /*v[258:265]*/, v[32:39] /*v[800:807]*/, v[186:193] /*v[442:449]*/, v[2:9] /*v[258:265]*/
    s_set_vgpr_msb 0x57c1
    ds_load_tr16_b128 v[204:207] /*v[972:975]*/, v185 /*v441*/ offset:17424
    ds_load_tr16_b128 v[208:211] /*v[976:979]*/, v185 /*v441*/ offset:800
    s_set_vgpr_msb 0xc157
    v_wmma_f32_16x16x32_bf16 v[10:17] /*v[266:273]*/, v[40:47] /*v[808:815]*/, v[186:193] /*v[442:449]*/, v[10:17] /*v[266:273]*/
    s_set_vgpr_msb 0x57c1
    ds_load_tr16_b128 v[212:215] /*v[980:983]*/, v185 /*v441*/ offset:17440
    ds_load_tr16_b128 v[216:219] /*v[984:987]*/, v185 /*v441*/ offset:816
    s_set_vgpr_msb 0xc157
    v_wmma_f32_16x16x32_bf16 v[18:25] /*v[274:281]*/, v[48:55] /*v[816:823]*/, v[186:193] /*v[442:449]*/, v[18:25] /*v[274:281]*/
    s_set_vgpr_msb 0x57c1
    ds_load_tr16_b128 v[220:223] /*v[988:991]*/, v185 /*v441*/ offset:17456
    ds_load_tr16_b128 v[224:227] /*v[992:995]*/, v185 /*v441*/ offset:832
    s_set_vgpr_msb 0xc157
    v_wmma_f32_16x16x32_bf16 v[26:33] /*v[282:289]*/, v[56:63] /*v[824:831]*/, v[186:193] /*v[442:449]*/, v[26:33] /*v[282:289]*/
    s_set_vgpr_msb 0x57c1
    ds_load_tr16_b128 v[228:231] /*v[996:999]*/, v185 /*v441*/ offset:17472
    ds_load_tr16_b128 v[232:235] /*v[1000:1003]*/, v185 /*v441*/ offset:848
    s_set_vgpr_msb 0xc107
    v_wmma_f32_16x16x32_bf16 v[194:201], v[64:71] /*v[832:839]*/, v[186:193] /*v[442:449]*/, v[194:201]
    v_wmma_f32_16x16x32_bf16 v[202:209], v[72:79] /*v[840:847]*/, v[186:193] /*v[442:449]*/, v[202:209]
    v_wmma_f32_16x16x32_bf16 v[210:217], v[80:87] /*v[848:855]*/, v[186:193] /*v[442:449]*/, v[210:217]
    v_wmma_f32_16x16x32_bf16 v[218:225], v[88:95] /*v[856:863]*/, v[186:193] /*v[442:449]*/, v[218:225]
    s_wait_dscnt 0x19
    v_wmma_f32_16x16x32_bf16 v[98:105], v[128:135] /*v[896:903]*/, v[186:193] /*v[442:449]*/, v[98:105]
    s_set_vgpr_msb 0x714
    s_wait_dscnt 0x0
    v_add3_u32 v235, s8, v204 /*v460*/, v205 /*v461*/
    s_wait_tensorcnt 0x2
    s_barrier_signal -1
    s_barrier_wait 0xffff
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x1480
    ds_load_b128 v[4:7] /*v[516:519]*/, v235 offset:32
    ds_load_b128 v[0:3] /*v[512:515]*/, v235
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[106:113], v[136:143] /*v[904:911]*/, v[186:193] /*v[442:449]*/, v[106:113]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[8:11] /*v[520:523]*/, v235 offset:64
    ds_load_b128 v[12:15] /*v[524:527]*/, v235 offset:96
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[114:121], v[144:151] /*v[912:919]*/, v[186:193] /*v[442:449]*/, v[114:121]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[16:19] /*v[528:531]*/, v235 offset:128
    ds_load_b128 v[20:23] /*v[532:535]*/, v235 offset:160
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[122:129], v[152:159] /*v[920:927]*/, v[186:193] /*v[442:449]*/, v[122:129]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[24:27] /*v[536:539]*/, v235 offset:192
    ds_load_b128 v[28:31] /*v[540:543]*/, v235 offset:224
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[66:73], v[160:167] /*v[928:935]*/, v[186:193] /*v[442:449]*/, v[66:73]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[32:35] /*v[544:547]*/, v235 offset:256
    ds_load_b128 v[36:39] /*v[548:551]*/, v235 offset:288
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[74:81], v[168:175] /*v[936:943]*/, v[186:193] /*v[442:449]*/, v[74:81]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[40:43] /*v[552:555]*/, v235 offset:320
    ds_load_b128 v[44:47] /*v[556:559]*/, v235 offset:352
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[82:89], v[176:183] /*v[944:951]*/, v[186:193] /*v[442:449]*/, v[82:89]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[48:51] /*v[560:563]*/, v235 offset:384
    ds_load_b128 v[52:55] /*v[564:567]*/, v235 offset:416
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[90:97], v[184:191] /*v[952:959]*/, v[186:193] /*v[442:449]*/, v[90:97]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[56:59] /*v[568:571]*/, v235 offset:448
    ds_load_b128 v[60:63] /*v[572:575]*/, v235 offset:480
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[2:9], v[192:199] /*v[960:967]*/, v[186:193] /*v[442:449]*/, v[2:9]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[64:67] /*v[576:579]*/, v235 offset:512
    ds_load_b128 v[68:71] /*v[580:583]*/, v235 offset:544
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[10:17], v[200:207] /*v[968:975]*/, v[186:193] /*v[442:449]*/, v[10:17]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[72:75] /*v[584:587]*/, v235 offset:576
    ds_load_b128 v[76:79] /*v[588:591]*/, v235 offset:608
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[18:25], v[208:215] /*v[976:983]*/, v[186:193] /*v[442:449]*/, v[18:25]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[80:83] /*v[592:595]*/, v235 offset:640
    ds_load_b128 v[84:87] /*v[596:599]*/, v235 offset:672
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[26:33], v[216:223] /*v[984:991]*/, v[186:193] /*v[442:449]*/, v[26:33]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[88:91] /*v[600:603]*/, v235 offset:704
    ds_load_b128 v[92:95] /*v[604:607]*/, v235 offset:736
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[34:41], v[224:231] /*v[992:999]*/, v[186:193] /*v[442:449]*/, v[34:41]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[96:99] /*v[608:611]*/, v235 offset:768
    ds_load_b128 v[100:103] /*v[612:615]*/, v235 offset:800
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[42:49], v[232:239] /*v[1000:1007]*/, v[186:193] /*v[442:449]*/, v[42:49]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[104:107] /*v[616:619]*/, v235 offset:832
    ds_load_b128 v[108:111] /*v[620:623]*/, v235 offset:864
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[50:57], v[240:247] /*v[1008:1015]*/, v[186:193] /*v[442:449]*/, v[50:57]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[112:115] /*v[624:627]*/, v235 offset:896
    ds_load_b128 v[116:119] /*v[628:631]*/, v235 offset:928
    s_set_vgpr_msb 0x8007
    v_wmma_f32_16x16x32_bf16 v[58:65], v[248:255] /*v[1016:1023]*/, v[186:193] /*v[442:449]*/, v[58:65]
    s_set_vgpr_msb 0x780
    ds_load_b128 v[120:123] /*v[632:635]*/, v235 offset:960
    ds_load_b128 v[124:127] /*v[636:639]*/, v235 offset:992
    s_set_vgpr_msb 0x8000
    s_cbranch_vccz .Lprimary_23508
    v_mov_b32_e32 v252, v234
.Lprimary_19544:
    s_set_vgpr_msb 0x41
    v_cndmask_b32_e32 v60 /*v316*/, v184 /*v440*/, v234, vcc_lo
    s_set_vgpr_msb 0x4108
    s_wait_dscnt 0x1e
    v_lshrrev_b32_e32 v234, 16, v3 /*v515*/
    v_nop
    s_set_vgpr_msb 0x848
    v_dual_lshrrev_b32 v186 /*v442*/, 16, v4 /*v516*/ :: v_dual_lshrrev_b32 v187 /*v443*/, 16, v2 /*v514*/
    s_wait_alu depctr_vm_vsrc(0)
    s_set_vgpr_msb 0x4818
    v_lshrrev_b32_e32 v235, 16, v5 /*v517*/
    v_fma_f32 v226, v226, s52, -v60 /*v316*/
    v_fma_f32 v227, v227, s52, -v60 /*v316*/
    v_fma_f32 v228, v228, s52, -v60 /*v316*/
    v_fma_f32 v229, v229, s52, -v60 /*v316*/
    v_fma_f32 v230, v230, s52, -v60 /*v316*/
    v_exp_f32_e32 v254, v226
    v_nop
    v_fma_f32 v226, v231, s52, -v60 /*v316*/
    s_set_vgpr_msb 0x1840
    v_exp_f32_e32 v182 /*v438*/, v227
    v_nop
    s_set_vgpr_msb 0x4010
    v_fma_f32 v227, v232, s52, -v60 /*v316*/
    s_set_vgpr_msb 0x1040
    v_exp_f32_e32 v183 /*v439*/, v228
    v_nop
    s_set_vgpr_msb 0x4010
    v_fma_f32 v228, v233, s52, -v60 /*v316*/
    v_exp_f32_e32 v255, v229
    v_nop
    s_set_vgpr_msb 0x1011
    v_fma_f32 v229, v36 /*v292*/, s52, -v60 /*v316*/
    s_set_vgpr_msb 0x1140
    v_exp_f32_e32 v185 /*v441*/, v230
    v_nop
    s_set_vgpr_msb 0x4011
    v_fma_f32 v230, v37 /*v293*/, s52, -v60 /*v316*/
    v_fma_f32 v231, v38 /*v294*/, s52, -v60 /*v316*/
    s_set_vgpr_msb 0x1140
    v_exp_f32_e32 v69 /*v325*/, v226
    s_set_vgpr_msb 0x4080
    v_mov_b16_e64 v3.h /*v515.h*/, v234.l op_sel:[0,1]
    s_set_vgpr_msb 0x8000
    v_exp_f32_e32 v226, v227
    s_set_vgpr_msb 0x81
    v_mov_b16_e64 v2.h /*v514.h*/, v187.l /*v443.l*/ op_sel:[0,1]
    s_set_vgpr_msb 0x8100
    v_exp_f32_e32 v227, v228
    s_set_vgpr_msb 0x81
    v_mov_b16_e64 v4.h /*v516.h*/, v186.l /*v442.l*/ op_sel:[0,1]
    s_set_vgpr_msb 0x8100
    v_exp_f32_e32 v228, v229
    s_set_vgpr_msb 17
    v_fma_f32 v232, v43 /*v299*/, s52, -v60 /*v316*/
    s_set_vgpr_msb 0x1100
    v_exp_f32_e32 v229, v230
    v_nop
    s_set_vgpr_msb 17
    v_fma_f32 v230, v39 /*v295*/, s52, -v60 /*v316*/
    s_set_vgpr_msb 0x1100
    v_exp_f32_e32 v234, v231
    v_nop
    s_set_vgpr_msb 17
    v_fma_f32 v231, v40 /*v296*/, s52, -v60 /*v316*/
    s_set_vgpr_msb 0x1140
    v_mov_b64_e32 v[62:63] /*v[318:319]*/, s[52:53]
    s_add_co_i32 s80, s80, s1
    v_exp_f32_e32 v186 /*v442*/, v230
    v_nop
    s_set_vgpr_msb 0x4011
    v_fma_f32 v230, v41 /*v297*/, s52, -v60 /*v316*/
    s_set_vgpr_msb 0x1140
    v_exp_f32_e32 v187 /*v443*/, v231
    v_nop
    s_set_vgpr_msb 0x4011
    v_fma_f32 v231, v42 /*v298*/, s52, -v60 /*v316*/
    s_add_co_i32 s1, s84, 0x8200
    s_set_vgpr_msb 0x1148
    s_wait_dscnt 0x1c
    v_dual_lshrrev_b32 v61 /*v317*/, 16, v15 /*v527*/ :: v_dual_lshrrev_b32 v64 /*v320*/, 16, v14 /*v526*/
    v_dual_lshrrev_b32 v65 /*v321*/, 16, v13 /*v525*/ :: v_dual_lshrrev_b32 v66 /*v322*/, 16, v12 /*v524*/
    v_dual_lshrrev_b32 v67 /*v323*/, 16, v11 /*v523*/ :: v_dual_lshrrev_b32 v68 /*v324*/, 16, v10 /*v522*/
    v_dual_lshrrev_b32 v184 /*v440*/, 16, v9 /*v521*/ :: v_dual_lshrrev_b32 v188 /*v444*/, 16, v8 /*v520*/
    v_dual_lshrrev_b32 v189 /*v445*/, 16, v7 /*v519*/ :: v_dual_lshrrev_b32 v190 /*v446*/, 16, v6 /*v518*/
    v_dual_lshrrev_b32 v191 /*v447*/, 16, v1 /*v513*/ :: v_dual_lshrrev_b32 v192 /*v448*/, 16, v0 /*v512*/
    s_cmp_lg_u32 s1, 0x20800
    s_set_vgpr_msb 0x4880
    v_mov_b16_e64 v5.h /*v517.h*/, v235.l op_sel:[0,1]
    s_set_vgpr_msb 0x8000
    v_exp_f32_e32 v235, v230
    s_cselect_b32 s55, s1, 0
    v_exp_f32_e32 v230, v231
    s_set_vgpr_msb 0x44
    v_add_nc_u32_e32 v35 /*v291*/, 0xffffff80, v35 /*v291*/
    s_set_vgpr_msb 0x4400
    v_exp_f32_e32 v231, v232
    s_set_vgpr_msb 0x81
    v_mov_b16_e64 v0.h /*v512.h*/, v192.l /*v448.l*/ op_sel:[0,1]
    v_mov_b16_e64 v1.h /*v513.h*/, v191.l /*v447.l*/ op_sel:[0,1]
    v_mov_b16_e64 v6.h /*v518.h*/, v190.l /*v446.l*/ op_sel:[0,1]
    v_mov_b16_e64 v7.h /*v519.h*/, v189.l /*v445.l*/ op_sel:[0,1]
    s_set_vgpr_msb 0x8155
    v_pk_fma_f32 v[202:203] /*v[458:459]*/, v[44:45] /*v[300:301]*/, v[62:63] /*v[318:319]*/, v[60:61] /*v[316:317]*/ op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x5581
    v_mov_b16_e64 v8.h /*v520.h*/, v188.l /*v444.l*/ op_sel:[0,1]
    s_set_vgpr_msb 0x8155
    v_pk_fma_f32 v[200:201] /*v[456:457]*/, v[46:47] /*v[302:303]*/, v[62:63] /*v[318:319]*/, v[60:61] /*v[316:317]*/ op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x5581
    v_mov_b16_e64 v9.h /*v521.h*/, v184.l /*v440.l*/ op_sel:[0,1]
    s_set_vgpr_msb 0x8155
    v_pk_fma_f32 v[198:199] /*v[454:455]*/, v[48:49] /*v[304:305]*/, v[62:63] /*v[318:319]*/, v[60:61] /*v[316:317]*/ op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x5581
    v_mov_b16_e64 v10.h /*v522.h*/, v68.l /*v324.l*/ op_sel:[0,1]
    s_set_vgpr_msb 0x8155
    v_pk_fma_f32 v[196:197] /*v[452:453]*/, v[50:51] /*v[306:307]*/, v[62:63] /*v[318:319]*/, v[60:61] /*v[316:317]*/ op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x5581
    v_mov_b16_e64 v11.h /*v523.h*/, v67.l /*v323.l*/ op_sel:[0,1]
    s_set_vgpr_msb 0x8155
    v_pk_fma_f32 v[194:195] /*v[450:451]*/, v[52:53] /*v[308:309]*/, v[62:63] /*v[318:319]*/, v[60:61] /*v[316:317]*/ op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_sub_co_i32 s1, s55, s84
    s_set_vgpr_msb 0x5581
    v_mov_b16_e64 v12.h /*v524.h*/, v66.l /*v322.l*/ op_sel:[0,1]
    s_set_vgpr_msb 0x8155
    v_pk_fma_f32 v[192:193] /*v[448:449]*/, v[54:55] /*v[310:311]*/, v[62:63] /*v[318:319]*/, v[60:61] /*v[316:317]*/ op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x5581
    v_mov_b16_e64 v13.h /*v525.h*/, v65.l /*v321.l*/ op_sel:[0,1]
    s_set_vgpr_msb 0x8155
    v_pk_fma_f32 v[190:191] /*v[446:447]*/, v[56:57] /*v[312:313]*/, v[62:63] /*v[318:319]*/, v[60:61] /*v[316:317]*/ op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x5581
    v_mov_b16_e64 v14.h /*v526.h*/, v64.l /*v320.l*/ op_sel:[0,1]
    s_set_vgpr_msb 0x8155
    v_pk_fma_f32 v[188:189] /*v[444:445]*/, v[58:59] /*v[314:315]*/, v[62:63] /*v[318:319]*/, v[60:61] /*v[316:317]*/ op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x5581
    v_mov_b16_e64 v15.h /*v527.h*/, v61.l /*v317.l*/ op_sel:[0,1]
    s_addk_co_i32 s90, 0x80
    s_add_co_i32 s91, s91, -2
    s_addk_co_i32 s33, 0x200
    s_add_co_i32 s88, s88, s1
    s_add_co_i32 s63, s0, s1
    s_mov_b32 s81, s4
    s_cmp_lt_i32 s4, s93
    s_set_vgpr_msb 0x8100
    s_cbranch_scc1 .Lprimary_7876
    s_branch .Lprimary_25128
.Lprimary_20352:
    s_and_b32 s1, s10, s1
    s_and_b32 s1, s1, exec_lo
    s_cselect_b32 s1, 1, 0
    s_cmp_lg_u32 s1, 1
    s_cbranch_scc1 .Lprimary_20460
    s_set_vgpr_msb 0x41
    v_readlane_b32 s4, v0 /*v256*/, 5
    v_readlane_b32 s60, v0 /*v256*/, 8
    v_readlane_b32 s5, v0 /*v256*/, 6
    s_mov_b32 s3, s85
    v_readlane_b32 s61, v0 /*v256*/, 9
    v_writelane_b32 v0 /*v256*/, s3, 7
    s_mov_b32 s61, s103
    s_mov_b64 s[86:87], s[4:5]
    s_mov_b32 s4, s60
    s_sub_co_u32 s1, s85, s71
    v_writelane_b32 v0 /*v256*/, s4, 8
    s_max_i32 s101, s1, 0
    v_writelane_b32 v0 /*v256*/, s5, 9
    s_set_vgpr_msb 0x4100
.Lprimary_20460:
    s_set_vgpr_msb 1
    v_readlane_b32 s1, v0 /*v256*/, 7
    s_cmp_gt_i32 s0, 0
    s_cselect_b32 s36, s36, s1
    s_cmp_gt_i32 s0, 1
    s_cselect_b32 s37, s37, s1
    s_cmp_gt_i32 s0, 2
    s_cselect_b32 s38, s38, s1
    s_cmp_gt_i32 s0, 3
    s_cselect_b32 s39, s39, s1
    s_cmp_gt_i32 s0, 4
    s_cselect_b32 s40, s40, s1
    s_cmp_gt_i32 s0, 5
    s_cselect_b32 s41, s41, s1
    s_cmp_gt_i32 s0, 6
    s_cselect_b32 s42, s42, s1
    s_cmp_gt_i32 s0, 7
    s_cselect_b32 s43, s43, s1
    s_cmp_gt_i32 s0, 8
    s_cselect_b32 s44, s44, s1
    s_cmp_gt_i32 s0, 9
    s_cselect_b32 s45, s45, s1
    s_cmp_gt_i32 s0, 10
    s_cselect_b32 s46, s46, s1
    s_cmp_gt_i32 s0, 11
    s_cselect_b32 s47, s47, s1
    s_cmp_gt_i32 s0, 12
    s_cselect_b32 s48, s48, s1
    s_cmp_gt_i32 s0, 13
    s_cselect_b32 s49, s49, s1
    s_cmp_gt_i32 s0, 14
    s_cselect_b32 s50, s50, s1
    s_cmp_gt_i32 s0, 15
    s_cselect_b32 s51, s51, s1
    s_set_vgpr_msb 0x100
    s_branch .Lprimary_7956
.Lprimary_20608:
    s_and_b32 s0, s10, s0
    s_mov_b32 s14, s10
    s_and_b32 s0, s0, exec_lo
    s_cselect_b32 s10, 1, 0
    s_mov_b64 s[2:3], s[60:61]
    s_mov_b64 s[0:1], s[86:87]
    s_cmp_lg_u32 s10, 1
    s_cbranch_scc1 .Lprimary_20772
    s_set_vgpr_msb 0x41
    v_readlane_b32 s12, v0 /*v256*/, 8
    s_mov_b32 s3, s85
    v_readlane_b32 s10, v0 /*v256*/, 5
    v_readlane_b32 s13, v0 /*v256*/, 9
    v_readlane_b32 s11, v0 /*v256*/, 6
    v_writelane_b32 v0 /*v256*/, s3, 7
    s_sub_co_u32 s2, s85, s71
    s_max_i32 s101, s2, 0
    s_mov_b32 s2, s12
    s_and_b32 s0, s11, 0x1ffffff
    v_writelane_b32 v0 /*v256*/, s2, 8
    s_mov_b32 s13, s103
    s_mov_b32 s86, s10
    s_or_b32 s59, s0, 0x80000000
    s_mov_b64 s[0:1], s[10:11]
    v_writelane_b32 v0 /*v256*/, s3, 9
    s_lshr_b32 s10, s101, 16
    s_mov_b32 s70, s62
    s_mov_b32 s60, s12
    s_mov_b64 s[2:3], s[12:13]
    s_or_b32 s67, s10, 0x2000000
    s_set_vgpr_msb 0x4100
.Lprimary_20772:
    s_set_vgpr_msb 1
    v_readlane_b32 s10, v0 /*v256*/, 7
    s_cmp_gt_i32 s8, 0
    s_mov_b32 s58, s86
    s_mov_b32 s69, s60
    s_mov_b64 s[86:87], s[0:1]
    s_cselect_b32 s16, s16, s10
    s_cmp_gt_i32 s8, 1
    s_mov_b64 s[60:61], s[2:3]
    s_cselect_b32 s17, s17, s10
    s_cmp_gt_i32 s8, 2
    s_cselect_b32 s18, s18, s10
    s_cmp_gt_i32 s8, 3
    s_cselect_b32 s19, s19, s10
    s_cmp_gt_i32 s8, 4
    s_cselect_b32 s20, s20, s10
    s_cmp_gt_i32 s8, 5
    s_cselect_b32 s21, s21, s10
    s_cmp_gt_i32 s8, 6
    s_cselect_b32 s22, s22, s10
    s_cmp_gt_i32 s8, 7
    s_cselect_b32 s23, s23, s10
    s_cmp_gt_i32 s8, 8
    s_cselect_b32 s24, s24, s10
    s_cmp_gt_i32 s8, 9
    s_cselect_b32 s25, s25, s10
    s_cmp_gt_i32 s8, 10
    s_cselect_b32 s26, s26, s10
    s_cmp_gt_i32 s8, 11
    s_cselect_b32 s27, s27, s10
    s_cmp_gt_i32 s8, 12
    s_cselect_b32 s28, s28, s10
    s_cmp_gt_i32 s8, 13
    s_cselect_b32 s29, s29, s10
    s_cmp_gt_i32 s8, 14
    s_cselect_b32 s30, s30, s10
    s_cmp_gt_i32 s8, 15
    s_cselect_b32 s31, s31, s10
    s_mov_b32 s10, s14
    s_set_vgpr_msb 0x100
    s_branch .Lprimary_13560
.Lprimary_20940:
    s_add_co_i32 s0, s0, s1
    s_set_vgpr_msb 0x55
    v_readlane_b32 s1, v0 /*v256*/, 13
    v_readlane_b32 s3, v0 /*v256*/, 12
    s_mov_b32 s41, s10
    v_add3_u32 v203 /*v459*/, s0, s1, v35 /*v291*/
    v_readlane_b32 s1, v0 /*v256*/, 11
    v_add_nc_u32_e32 v211 /*v467*/, 0xffffffbf, v203 /*v459*/
    s_add_co_i32 s1, s0, s1
    s_add_co_i32 s0, s0, s3
    v_add3_u32 v209 /*v465*/, s1, v35 /*v291*/, 0xffffffbf
    v_add3_u32 v210 /*v466*/, s0, v35 /*v291*/, 0xffffffaf
    v_add_nc_u32_e32 v203 /*v459*/, 0xffffffaf, v203 /*v459*/
    v_cmp_lt_i32_e32 vcc_lo, -1, v209 /*v465*/
    v_cmp_lt_i32_e64 s0, 0, v209 /*v465*/
    v_cmp_lt_i32_e64 s1, 1, v209 /*v465*/
    v_cmp_lt_i32_e64 s37, 2, v209 /*v465*/
    v_cmp_lt_i32_e64 s3, 3, v209 /*v465*/
    v_cndmask_b32_e32 v52 /*v308*/, 0xff800000, v52 /*v308*/, vcc_lo
    v_cmp_lt_i32_e32 vcc_lo, -1, v211 /*v467*/
    v_cndmask_b32_e64 v53 /*v309*/, 0xff800000, v53 /*v309*/, s0
    v_cmp_lt_i32_e64 s0, 0, v211 /*v467*/
    v_cndmask_b32_e64 v54 /*v310*/, 0xff800000, v54 /*v310*/, s1
    v_cmp_lt_i32_e64 s1, 1, v211 /*v467*/
    v_cndmask_b32_e32 v36 /*v292*/, 0xff800000, v36 /*v292*/, vcc_lo
    v_cmp_lt_i32_e32 vcc_lo, 2, v211 /*v467*/
    v_cndmask_b32_e64 v37 /*v293*/, 0xff800000, v37 /*v293*/, s0
    v_cmp_lt_i32_e64 s0, 3, v211 /*v467*/
    v_cndmask_b32_e64 v38 /*v294*/, 0xff800000, v38 /*v294*/, s1
    v_cmp_lt_i32_e64 s1, 4, v211 /*v467*/
    v_cndmask_b32_e32 v39 /*v295*/, 0xff800000, v39 /*v295*/, vcc_lo
    v_cmp_lt_i32_e32 vcc_lo, 5, v211 /*v467*/
    v_cndmask_b32_e64 v40 /*v296*/, 0xff800000, v40 /*v296*/, s0
    v_cmp_lt_i32_e64 s0, 6, v211 /*v467*/
    v_cndmask_b32_e64 v41 /*v297*/, 0xff800000, v41 /*v297*/, s1
    v_cmp_lt_i32_e64 s1, -1, v203 /*v459*/
    v_cndmask_b32_e32 v42 /*v298*/, 0xff800000, v42 /*v298*/, vcc_lo
    v_cmp_lt_i32_e32 vcc_lo, 0, v203 /*v459*/
    v_cndmask_b32_e64 v43 /*v299*/, 0xff800000, v43 /*v299*/, s0
    v_cmp_lt_i32_e64 s0, 1, v203 /*v459*/
    v_cndmask_b32_e64 v44 /*v300*/, 0xff800000, v44 /*v300*/, s1
    v_cmp_lt_i32_e64 s1, 2, v203 /*v459*/
    v_cndmask_b32_e32 v45 /*v301*/, 0xff800000, v45 /*v301*/, vcc_lo
    v_cmp_lt_i32_e32 vcc_lo, 3, v203 /*v459*/
    v_cmp_lt_i32_e64 s15, 4, v209 /*v465*/
    v_cmp_lt_i32_e64 s5, 5, v209 /*v465*/
    v_cmp_lt_i32_e64 s6, 6, v209 /*v465*/
    v_cmp_lt_i32_e64 s38, -1, v210 /*v466*/
    v_cmp_lt_i32_e64 s36, 0, v210 /*v466*/
    v_cmp_lt_i32_e64 s9, 1, v210 /*v466*/
    v_cmp_lt_i32_e64 s10, 2, v210 /*v466*/
    v_cmp_lt_i32_e64 s11, 3, v210 /*v466*/
    v_cmp_lt_i32_e64 s12, 4, v210 /*v466*/
    v_cmp_lt_i32_e64 s13, 5, v210 /*v466*/
    v_cmp_lt_i32_e64 s14, 6, v210 /*v466*/
    v_cndmask_b32_e64 v46 /*v302*/, 0xff800000, v46 /*v302*/, s0
    v_cmp_lt_i32_e64 s0, 4, v203 /*v459*/
    v_cndmask_b32_e64 v47 /*v303*/, 0xff800000, v47 /*v303*/, s1
    v_cmp_lt_i32_e64 s1, 5, v203 /*v459*/
    v_cndmask_b32_e32 v48 /*v304*/, 0xff800000, v48 /*v304*/, vcc_lo
    v_cmp_lt_i32_e32 vcc_lo, 6, v203 /*v459*/
    v_cndmask_b32_e64 v55 /*v311*/, 0xff800000, v55 /*v311*/, s37
    v_cndmask_b32_e64 v56 /*v312*/, 0xff800000, v56 /*v312*/, s3
    v_cndmask_b32_e64 v57 /*v313*/, 0xff800000, v57 /*v313*/, s15
    v_cndmask_b32_e64 v58 /*v314*/, 0xff800000, v58 /*v314*/, s5
    v_cndmask_b32_e64 v59 /*v315*/, 0xff800000, v59 /*v315*/, s6
    v_cndmask_b32_e64 v60 /*v316*/, 0xff800000, v60 /*v316*/, s38
    v_cndmask_b32_e64 v61 /*v317*/, 0xff800000, v61 /*v317*/, s36
    v_cndmask_b32_e64 v62 /*v318*/, 0xff800000, v62 /*v318*/, s9
    v_cndmask_b32_e64 v63 /*v319*/, 0xff800000, v63 /*v319*/, s10
    v_cndmask_b32_e64 v64 /*v320*/, 0xff800000, v64 /*v320*/, s11
    v_cndmask_b32_e64 v65 /*v321*/, 0xff800000, v65 /*v321*/, s12
    v_cndmask_b32_e64 v66 /*v322*/, 0xff800000, v66 /*v322*/, s13
    v_cndmask_b32_e64 v67 /*v323*/, 0xff800000, v67 /*v323*/, s14
    v_cndmask_b32_e64 v49 /*v305*/, 0xff800000, v49 /*v305*/, s0
    v_cndmask_b32_e64 v50 /*v306*/, 0xff800000, v50 /*v306*/, s1
    v_cndmask_b32_e32 v51 /*v307*/, 0xff800000, v51 /*v307*/, vcc_lo
    s_mov_b32 s10, s41
    s_set_vgpr_msb 0x5500
    s_branch .Lprimary_10828
.Lprimary_21628:
    s_wait_alu depctr_vm_vsrc(6)
    v_dual_sub_f32 v226, v252, v235 :: v_dual_mov_b32 v234, v235
    v_exp_f32_e32 v226, v226
    v_nop
    s_set_vgpr_msb 0x41
    v_mul_f32_e32 v34 /*v290*/, v34 /*v290*/, v226
    s_set_vgpr_msb 0x4100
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
    v_pk_mul_f32 v[32:33] /*v[288:289]*/, v[226:227], v[32:33] /*v[288:289]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[30:31] /*v[286:287]*/, v[226:227], v[30:31] /*v[286:287]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[28:29] /*v[284:285]*/, v[226:227], v[28:29] /*v[284:285]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[24:25] /*v[280:281]*/, v[226:227], v[24:25] /*v[280:281]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[22:23] /*v[278:279]*/, v[226:227], v[22:23] /*v[278:279]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[20:21] /*v[276:277]*/, v[226:227], v[20:21] /*v[276:277]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[16:17] /*v[272:273]*/, v[226:227], v[16:17] /*v[272:273]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[14:15] /*v[270:271]*/, v[226:227], v[14:15] /*v[270:271]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[12:13] /*v[268:269]*/, v[226:227], v[12:13] /*v[268:269]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[8:9] /*v[264:265]*/, v[226:227], v[8:9] /*v[264:265]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[6:7] /*v[262:263]*/, v[226:227], v[6:7] /*v[262:263]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[4:5] /*v[260:261]*/, v[226:227], v[4:5] /*v[260:261]*/ op_sel_hi:[0,1]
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
    v_pk_mul_f32 v[58:59], v[226:227], v[58:59] op_sel_hi:[0,1]
    v_pk_mul_f32 v[50:51], v[226:227], v[50:51] op_sel_hi:[0,1]
    v_pk_mul_f32 v[42:43], v[226:227], v[42:43] op_sel_hi:[0,1]
    v_pk_mul_f32 v[34:35], v[226:227], v[34:35] op_sel_hi:[0,1]
    v_pk_mul_f32 v[26:27], v[226:227], v[26:27] op_sel_hi:[0,1]
    v_pk_mul_f32 v[18:19], v[226:227], v[18:19] op_sel_hi:[0,1]
    v_pk_mul_f32 v[10:11], v[226:227], v[10:11] op_sel_hi:[0,1]
    v_pk_mul_f32 v[2:3], v[226:227], v[2:3] op_sel_hi:[0,1]
    v_pk_mul_f32 v[90:91], v[226:227], v[90:91] op_sel_hi:[0,1]
    v_pk_mul_f32 v[82:83], v[226:227], v[82:83] op_sel_hi:[0,1]
    v_pk_mul_f32 v[74:75], v[226:227], v[74:75] op_sel_hi:[0,1]
    v_pk_mul_f32 v[66:67], v[226:227], v[66:67] op_sel_hi:[0,1]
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
    v_pk_mul_f32 v[26:27] /*v[282:283]*/, v[226:227], v[26:27] /*v[282:283]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[18:19] /*v[274:275]*/, v[226:227], v[18:19] /*v[274:275]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[10:11] /*v[266:267]*/, v[226:227], v[10:11] /*v[266:267]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[2:3] /*v[258:259]*/, v[226:227], v[2:3] /*v[258:259]*/ op_sel_hi:[0,1]
    s_set_vgpr_msb 0x4400
    v_pk_mul_f32 v[186:187], v[226:227], v[186:187] op_sel_hi:[0,1]
    v_pk_mul_f32 v[178:179], v[226:227], v[178:179] op_sel_hi:[0,1]
    v_pk_mul_f32 v[170:171], v[226:227], v[170:171] op_sel_hi:[0,1]
    v_pk_mul_f32 v[162:163], v[226:227], v[162:163] op_sel_hi:[0,1]
    s_branch .Lprimary_13488
.Lprimary_22708:
    s_add_co_i32 s0, s0, s1
    s_set_vgpr_msb 0x55
    v_readlane_b32 s1, v0 /*v256*/, 13
    v_readlane_b32 s2, v0 /*v256*/, 12
    s_mov_b32 s25, s10
    v_add3_u32 v203 /*v459*/, s0, s1, v35 /*v291*/
    v_readlane_b32 s1, v0 /*v256*/, 11
    v_add_nc_u32_e32 v211 /*v467*/, 0xffffff7f, v203 /*v459*/
    v_add_nc_u32_e32 v203 /*v459*/, 0xffffff6f, v203 /*v459*/
    s_add_co_i32 s1, s0, s1
    s_add_co_i32 s0, s0, s2
    v_add3_u32 v209 /*v465*/, s1, v35 /*v291*/, 0xffffff7f
    v_cmp_lt_i32_e64 s15, -1, v211 /*v467*/
    v_cmp_lt_i32_e64 s16, 0, v211 /*v467*/
    v_cmp_lt_i32_e64 s17, 1, v211 /*v467*/
    v_cmp_lt_i32_e64 s18, 2, v211 /*v467*/
    v_add3_u32 v210 /*v466*/, s0, v35 /*v291*/, 0xffffff6f
    v_cmp_lt_i32_e64 s19, 3, v211 /*v467*/
    v_cmp_lt_i32_e64 s20, 4, v211 /*v467*/
    s_set_vgpr_msb 0x5500
    v_cndmask_b32_e64 v226, 0xff800000, v226, s15
    s_set_vgpr_msb 4
    v_cmp_lt_i32_e64 s15, 5, v211 /*v467*/
    s_set_vgpr_msb 0x400
    v_cndmask_b32_e64 v227, 0xff800000, v227, s16
    s_set_vgpr_msb 4
    v_cmp_lt_i32_e64 s16, 6, v211 /*v467*/
    s_set_vgpr_msb 0x400
    v_cndmask_b32_e64 v228, 0xff800000, v228, s17
    s_set_vgpr_msb 4
    v_cmp_lt_i32_e64 s17, -1, v203 /*v459*/
    s_set_vgpr_msb 0x400
    v_cndmask_b32_e64 v229, 0xff800000, v229, s18
    s_set_vgpr_msb 4
    v_cmp_lt_i32_e64 s18, 0, v203 /*v459*/
    v_cmp_lt_i32_e32 vcc_lo, -1, v209 /*v465*/
    v_cmp_lt_i32_e64 s0, 0, v209 /*v465*/
    v_cmp_lt_i32_e64 s1, 1, v209 /*v465*/
    v_cmp_lt_i32_e64 s2, 2, v209 /*v465*/
    v_cmp_lt_i32_e64 s3, 3, v209 /*v465*/
    v_cmp_lt_i32_e64 s21, 4, v209 /*v465*/
    v_cmp_lt_i32_e64 s22, 5, v209 /*v465*/
    v_cmp_lt_i32_e64 s23, 6, v209 /*v465*/
    v_cmp_lt_i32_e64 s24, -1, v210 /*v466*/
    v_cmp_lt_i32_e64 s8, 0, v210 /*v466*/
    v_cmp_lt_i32_e64 s9, 1, v210 /*v466*/
    v_cmp_lt_i32_e64 s10, 2, v210 /*v466*/
    v_cmp_lt_i32_e64 s11, 3, v210 /*v466*/
    v_cmp_lt_i32_e64 s12, 4, v210 /*v466*/
    v_cmp_lt_i32_e64 s13, 5, v210 /*v466*/
    v_cmp_lt_i32_e64 s14, 6, v210 /*v466*/
    s_set_vgpr_msb 0x400
    v_cndmask_b32_e64 v230, 0xff800000, v230, s19
    s_set_vgpr_msb 4
    v_cmp_lt_i32_e64 s19, 1, v203 /*v459*/
    s_set_vgpr_msb 0x400
    v_cndmask_b32_e64 v231, 0xff800000, v231, s20
    s_set_vgpr_msb 4
    v_cmp_lt_i32_e64 s20, 2, v203 /*v459*/
    s_set_vgpr_msb 0x400
    v_cndmask_b32_e64 v232, 0xff800000, v232, s15
    s_set_vgpr_msb 4
    v_cmp_lt_i32_e64 s15, 3, v203 /*v459*/
    s_set_vgpr_msb 0x400
    v_cndmask_b32_e64 v233, 0xff800000, v233, s16
    s_set_vgpr_msb 0x44
    v_cmp_lt_i32_e64 s16, 4, v203 /*v459*/
    v_cndmask_b32_e64 v36 /*v292*/, 0xff800000, v36 /*v292*/, s17
    v_cmp_lt_i32_e64 s17, 5, v203 /*v459*/
    v_cndmask_b32_e64 v37 /*v293*/, 0xff800000, v37 /*v293*/, s18
    v_cmp_lt_i32_e64 s18, 6, v203 /*v459*/
    v_cndmask_b32_e32 v44 /*v300*/, 0xff800000, v44 /*v300*/, vcc_lo
    v_cndmask_b32_e64 v45 /*v301*/, 0xff800000, v45 /*v301*/, s0
    v_cndmask_b32_e64 v46 /*v302*/, 0xff800000, v46 /*v302*/, s1
    v_cndmask_b32_e64 v47 /*v303*/, 0xff800000, v47 /*v303*/, s2
    v_cndmask_b32_e64 v48 /*v304*/, 0xff800000, v48 /*v304*/, s3
    v_cndmask_b32_e64 v49 /*v305*/, 0xff800000, v49 /*v305*/, s21
    v_cndmask_b32_e64 v50 /*v306*/, 0xff800000, v50 /*v306*/, s22
    v_cndmask_b32_e64 v51 /*v307*/, 0xff800000, v51 /*v307*/, s23
    v_cndmask_b32_e64 v52 /*v308*/, 0xff800000, v52 /*v308*/, s24
    v_cndmask_b32_e64 v53 /*v309*/, 0xff800000, v53 /*v309*/, s8
    v_cndmask_b32_e64 v54 /*v310*/, 0xff800000, v54 /*v310*/, s9
    v_cndmask_b32_e64 v55 /*v311*/, 0xff800000, v55 /*v311*/, s10
    v_cndmask_b32_e64 v56 /*v312*/, 0xff800000, v56 /*v312*/, s11
    v_cndmask_b32_e64 v57 /*v313*/, 0xff800000, v57 /*v313*/, s12
    v_cndmask_b32_e64 v58 /*v314*/, 0xff800000, v58 /*v314*/, s13
    v_cndmask_b32_e64 v59 /*v315*/, 0xff800000, v59 /*v315*/, s14
    v_cndmask_b32_e64 v38 /*v294*/, 0xff800000, v38 /*v294*/, s19
    v_cndmask_b32_e64 v39 /*v295*/, 0xff800000, v39 /*v295*/, s20
    v_cndmask_b32_e64 v40 /*v296*/, 0xff800000, v40 /*v296*/, s15
    v_cndmask_b32_e64 v41 /*v297*/, 0xff800000, v41 /*v297*/, s16
    v_cndmask_b32_e64 v42 /*v298*/, 0xff800000, v42 /*v298*/, s17
    v_cndmask_b32_e64 v43 /*v299*/, 0xff800000, v43 /*v299*/, s18
    s_mov_b32 s10, s25
    s_set_vgpr_msb 0x4400
    s_branch .Lprimary_16920
.Lprimary_23508:
    s_wait_alu depctr_vm_vsrc(0)
    s_set_vgpr_msb 4
    v_sub_f32_e32 v235, v234, v184 /*v440*/
    s_set_vgpr_msb 0x401
    v_mov_b32_e32 v252, v184 /*v440*/
    s_set_vgpr_msb 0x100
    v_exp_f32_e32 v254, v235
    v_nop
    s_set_vgpr_msb 0x41
    v_mul_f32_e32 v34 /*v290*/, v34 /*v290*/, v254
    s_set_vgpr_msb 0x4100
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
    v_pk_mul_f32 v[32:33] /*v[288:289]*/, v[254:255], v[32:33] /*v[288:289]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[30:31] /*v[286:287]*/, v[254:255], v[30:31] /*v[286:287]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[28:29] /*v[284:285]*/, v[254:255], v[28:29] /*v[284:285]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[24:25] /*v[280:281]*/, v[254:255], v[24:25] /*v[280:281]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[22:23] /*v[278:279]*/, v[254:255], v[22:23] /*v[278:279]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[20:21] /*v[276:277]*/, v[254:255], v[20:21] /*v[276:277]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[16:17] /*v[272:273]*/, v[254:255], v[16:17] /*v[272:273]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[14:15] /*v[270:271]*/, v[254:255], v[14:15] /*v[270:271]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[12:13] /*v[268:269]*/, v[254:255], v[12:13] /*v[268:269]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[8:9] /*v[264:265]*/, v[254:255], v[8:9] /*v[264:265]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[6:7] /*v[262:263]*/, v[254:255], v[6:7] /*v[262:263]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[4:5] /*v[260:261]*/, v[254:255], v[4:5] /*v[260:261]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[26:27] /*v[282:283]*/, v[254:255], v[26:27] /*v[282:283]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[18:19] /*v[274:275]*/, v[254:255], v[18:19] /*v[274:275]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[10:11] /*v[266:267]*/, v[254:255], v[10:11] /*v[266:267]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[2:3] /*v[258:259]*/, v[254:255], v[2:3] /*v[258:259]*/ op_sel_hi:[0,1]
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
    s_branch .Lprimary_19544
.Lprimary_24588:
    s_set_vgpr_msb 64
    v_mov_b64_e32 v[32:33] /*v[288:289]*/, v[192:193]
    v_mov_b64_e32 v[30:31] /*v[286:287]*/, v[190:191]
    v_mov_b64_e32 v[28:29] /*v[284:285]*/, v[188:189]
    v_mov_b64_e32 v[26:27] /*v[282:283]*/, v[186:187]
    v_mov_b64_e32 v[24:25] /*v[280:281]*/, v[184:185]
    v_mov_b64_e32 v[22:23] /*v[278:279]*/, v[182:183]
    v_mov_b64_e32 v[20:21] /*v[276:277]*/, v[180:181]
    v_mov_b64_e32 v[18:19] /*v[274:275]*/, v[178:179]
    v_mov_b64_e32 v[16:17] /*v[272:273]*/, v[176:177]
    v_mov_b64_e32 v[14:15] /*v[270:271]*/, v[174:175]
    v_mov_b64_e32 v[12:13] /*v[268:269]*/, v[172:173]
    v_mov_b64_e32 v[10:11] /*v[266:267]*/, v[170:171]
    v_mov_b64_e32 v[8:9] /*v[264:265]*/, v[168:169]
    v_mov_b64_e32 v[6:7] /*v[262:263]*/, v[166:167]
    v_mov_b64_e32 v[4:5] /*v[260:261]*/, v[164:165]
    v_mov_b64_e32 v[2:3] /*v[258:259]*/, v[162:163]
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
    s_cmp_lt_i32 s16, s93
    s_cbranch_scc0 .Lprimary_25212
.Lprimary_25064:
    s_mov_b32 s1, -1
    s_and_b32 s1, s1, exec_lo
    s_cselect_b32 s1, 1, 0
    s_cmp_lg_u32 s1, 1
    s_cbranch_scc0 .Lprimary_25260
.Lprimary_25084:
    s_set_vgpr_msb 1
    v_readlane_b32 s40, v0 /*v256*/, 0
    v_readlane_b32 s41, v0 /*v256*/, 1
    v_readlane_b32 s42, v0 /*v256*/, 2
    v_readlane_b32 s43, v0 /*v256*/, 3
    s_set_vgpr_msb 0x100
    s_branch .Lprimary_30988
.Lprimary_25128:
    s_add_co_i32 s0, s54, 1
    s_set_vgpr_msb 1
    v_dual_mov_b32 v232, v187 /*v443*/ :: v_dual_mov_b32 v233, v186 /*v442*/
    s_set_vgpr_msb 0x141
    v_mov_b32_e32 v68 /*v324*/, v185 /*v441*/
    s_set_vgpr_msb 0x4140
    v_mov_b32_e32 v67 /*v323*/, v255
    s_set_vgpr_msb 0x4041
    v_mov_b32_e32 v66 /*v322*/, v183 /*v439*/
    s_set_vgpr_msb 0x4101
    v_mov_b32_e32 v1, v182 /*v438*/
    v_readlane_b32 s65, v0 /*v256*/, 10
    s_and_b32 s0, s0, 3
    s_add_co_i32 s16, s4, -1
    s_mul_i32 s0, s0, 0x8200
    s_cmp_lt_i32 s16, s93
    s_set_vgpr_msb 0x100
    s_cbranch_scc1 .Lprimary_25064
.Lprimary_25212:
    s_set_vgpr_msb 20
    v_mad_u32_u24 v255, 0x208, v206 /*v462*/, v207 /*v463*/
    s_mov_b32 s1, 0
    v_add_lshl_u32 v255, v255, v208 /*v464*/, 1
    s_and_b32 s1, s1, exec_lo
    s_cselect_b32 s1, 1, 0
    s_cmp_lg_u32 s1, 1
    s_set_vgpr_msb 0x1400
    s_cbranch_scc1 .Lprimary_25084
.Lprimary_25260:
    s_add_co_i32 s2, s16, 2
    s_wait_kmcnt 0x0
    s_cmp_lt_i32 s2, s79
    s_cselect_b32 s3, 0, s79
    s_cselect_b32 s1, s35, s75
    s_sub_co_i32 s3, s3, s2
    s_sub_co_i32 s1, s1, s83
    s_lshl_b32 s3, s3, 6
    s_add_co_i32 s1, s3, s1
    s_cmp_lt_i32 s1, 16
    s_cselect_b32 s3, -1, 0
    s_cmp_eq_u32 s2, s79
    s_cselect_b32 s2, -1, 0
    s_or_b32 s3, s3, s2
    s_and_b32 s3, s3, exec_lo
    s_cselect_b32 s3, 1, 0
    s_cmp_lg_u32 s3, 1
    s_cbranch_scc0 .Lprimary_37440
.Lprimary_25332:
    s_add_co_i32 s85, s89, s0
    s_and_b32 s1, s87, 0x1ffffff
    s_movk_i32 s0, 0x200
    s_lshr_b32 s9, s101, 16
    s_mov_b32 s7, 0
    s_sub_co_u32 s0, s0, s7
    s_max_i32 s100, s0, 0
    s_lshr_b64 s[2:3], s[100:101], 16
    s_mov_b32 s5, s60
    s_mov_b32 s84, 0xc0000001
    s_and_b32 s6, s61, 0xffff
    s_mov_b32 s4, 8
    s_mov_b32 s0, 0x7d10000
    s_or_b32 s87, s1, 0x80000000
    s_lshl_b32 s1, s100, 16
    s_or_b32 s3, s9, 0x2000000
    s_add_co_i32 s10, s16, 3
    tensor_load_to_lds s[84:87], s[0:7], s[36:39], s[40:43]
    s_addk_co_i32 s85, 0x2080
    s_set_vgpr_msb 0x46
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[0:7] /*v[512:519]*/, v[174:181] /*v[430:437]*/, 0
    s_cmp_lt_i32 s10, s79
    s_set_vgpr_msb 0x4641
    v_exp_f32_e32 v35 /*v291*/, v202 /*v458*/
    s_cselect_b32 s9, 0, s79
    s_cselect_b32 s23, 0, 0
    s_cselect_b32 s22, s95, s104
    s_set_vgpr_msb 0x4114
    v_add3_u32 v255, s8, v204 /*v460*/, v205 /*v461*/
    s_wait_tensorcnt 0xa
    tensor_load_to_lds s[84:87], s[0:7], s[44:47], s[48:51]
    s_cselect_b32 s21, s97, s99
    s_cselect_b32 s20, s96, s98
    s_sub_co_i32 s9, s10, s9
    s_lshl_b32 s0, s9, 8
    s_add_co_i32 s17, s0, vcc_hi
    s_buffer_load_b512 s[0:15], s[20:23], s17 offset:0x0 nv
    s_set_vgpr_msb 0x1456
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[8:15] /*v[520:527]*/, v[166:173] /*v[422:429]*/, v[36:43] /*v[292:299]*/
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[240:243] /*v[752:755]*/, v255 offset:17536
    s_set_vgpr_msb 0x8041
    v_exp_f32_e32 v60 /*v316*/, v203 /*v459*/
    s_set_vgpr_msb 0x4180
    ds_load_b128 v[244:247] /*v[756:759]*/, v255 offset:17568
    s_set_vgpr_msb 0x8041
    v_exp_f32_e32 v61 /*v317*/, v200 /*v456*/
    s_set_vgpr_msb 0x4180
    ds_load_b128 v[248:251] /*v[760:763]*/, v255 offset:17600
    ds_load_b128 v[252:255] /*v[764:767]*/, v255 offset:17632
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[16:23] /*v[528:535]*/, v[158:165] /*v[414:421]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v62 /*v318*/, v201 /*v457*/
    v_exp_f32_e32 v63 /*v319*/, v198 /*v454*/
    s_set_vgpr_msb 0x4180
    ds_load_b128 v[128:131] /*v[640:643]*/, v255 offset:16640
    ds_load_b128 v[132:135] /*v[644:647]*/, v255 offset:16672
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[24:31] /*v[536:543]*/, v[150:157] /*v[406:413]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v64 /*v320*/, v199 /*v455*/
    v_exp_f32_e32 v65 /*v321*/, v196 /*v452*/
    s_set_vgpr_msb 0x4180
    ds_load_b128 v[136:139] /*v[648:651]*/, v255 offset:16704
    ds_load_b128 v[140:143] /*v[652:655]*/, v255 offset:16736
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[32:39] /*v[544:551]*/, v[142:149] /*v[398:405]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v196 /*v452*/, v197 /*v453*/
    v_exp_f32_e32 v194 /*v450*/, v194 /*v450*/
    s_set_vgpr_msb 0x4180
    ds_load_b128 v[144:147] /*v[656:659]*/, v255 offset:16768
    ds_load_b128 v[148:151] /*v[660:663]*/, v255 offset:16800
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[40:47] /*v[552:559]*/, v[134:141] /*v[390:397]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v195 /*v451*/, v195 /*v451*/
    v_exp_f32_e32 v192 /*v448*/, v192 /*v448*/
    s_set_vgpr_msb 0x4180
    ds_load_b128 v[152:155] /*v[664:667]*/, v255 offset:16832
    ds_load_b128 v[156:159] /*v[668:671]*/, v255 offset:16864
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[48:55] /*v[560:567]*/, v[126:133] /*v[382:389]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v193 /*v449*/, v193 /*v449*/
    v_exp_f32_e32 v190 /*v446*/, v190 /*v446*/
    s_set_vgpr_msb 0x4180
    ds_load_b128 v[160:163] /*v[672:675]*/, v255 offset:16896
    ds_load_b128 v[164:167] /*v[676:679]*/, v255 offset:16928
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[56:63] /*v[568:575]*/, v[118:125] /*v[374:381]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v191 /*v447*/, v191 /*v447*/
    v_exp_f32_e32 v197 /*v453*/, v188 /*v444*/
    s_set_vgpr_msb 0x4180
    ds_load_b128 v[168:171] /*v[680:683]*/, v255 offset:16960
    ds_load_b128 v[172:175] /*v[684:687]*/, v255 offset:16992
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[64:71] /*v[576:583]*/, v[110:117] /*v[366:373]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5641
    v_exp_f32_e32 v198 /*v454*/, v189 /*v445*/
    s_set_vgpr_msb 0x4180
    ds_load_b128 v[176:179] /*v[688:691]*/, v255 offset:17024
    ds_load_b128 v[180:183] /*v[692:695]*/, v255 offset:17056
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[72:79] /*v[584:591]*/, v[102:109] /*v[358:365]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[184:187] /*v[696:699]*/, v255 offset:17088
    ds_load_b128 v[188:191] /*v[700:703]*/, v255 offset:17120
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[80:87] /*v[592:599]*/, v[94:101] /*v[350:357]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[192:195] /*v[704:707]*/, v255 offset:17152
    ds_load_b128 v[196:199] /*v[708:711]*/, v255 offset:17184
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[88:95] /*v[600:607]*/, v[86:93] /*v[342:349]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[200:203] /*v[712:715]*/, v255 offset:17216
    ds_load_b128 v[204:207] /*v[716:719]*/, v255 offset:17248
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[96:103] /*v[608:615]*/, v[78:85] /*v[334:341]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[208:211] /*v[720:723]*/, v255 offset:17280
    ds_load_b128 v[212:215] /*v[724:727]*/, v255 offset:17312
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[104:111] /*v[616:623]*/, v[70:77] /*v[326:333]*/, v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[216:219] /*v[728:731]*/, v255 offset:17344
    ds_load_b128 v[220:223] /*v[732:735]*/, v255 offset:17376
    s_set_vgpr_msb 0x8052
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[112:119] /*v[624:631]*/, v[244:251], v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5280
    ds_load_b128 v[224:227] /*v[736:739]*/, v255 offset:17408
    ds_load_b128 v[228:231] /*v[740:743]*/, v255 offset:17440
    s_set_vgpr_msb 0x8052
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[36:43] /*v[292:299]*/, v[120:127] /*v[632:639]*/, v[236:243], v[36:43] /*v[292:299]*/
    s_set_vgpr_msb 0x5280
    ds_load_b128 v[232:235] /*v[744:747]*/, v255 offset:17472
    ds_load_b128 v[236:239] /*v[748:751]*/, v255 offset:17504
    s_set_vgpr_msb 0x8046
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[128:135] /*v[640:647]*/, v[174:181] /*v[430:437]*/, 0
    s_set_vgpr_msb 0x4640
    v_mov_b32_e32 v52 /*v308*/, v1
    s_set_vgpr_msb 0x4041
    v_mov_b32_e32 v53 /*v309*/, v66 /*v322*/
    s_set_vgpr_msb 0x4156
    s_wait_dscnt 0x18
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[136:143] /*v[648:655]*/, v[166:173] /*v[422:429]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5640
    v_mov_b32_e32 v54 /*v310*/, v254
    s_set_vgpr_msb 0x4041
    v_mov_b32_e32 v55 /*v311*/, v67 /*v323*/
    s_set_vgpr_msb 0x4156
    s_wait_dscnt 0x16
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[144:151] /*v[656:663]*/, v[158:165] /*v[414:421]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5641
    v_dual_mov_b32 v57 /*v313*/, v68 /*v324*/ :: v_dual_mov_b32 v59 /*v315*/, v69 /*v325*/
    s_set_vgpr_msb 0x4156
    s_wait_dscnt 0x14
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[152:159] /*v[664:671]*/, v[150:157] /*v[406:413]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5640
    v_dual_mov_b32 v182 /*v438*/, v233 :: v_dual_mov_b32 v183 /*v439*/, v232
    s_set_vgpr_msb 0x4056
    s_wait_dscnt 0x12
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[160:167] /*v[672:679]*/, v[142:149] /*v[398:405]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5640
    v_dual_mov_b32 v184 /*v440*/, v234 :: v_dual_mov_b32 v185 /*v441*/, v235
    s_set_vgpr_msb 0x4056
    s_wait_dscnt 0x10
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[168:175] /*v[680:687]*/, v[134:141] /*v[390:397]*/, v[44:51] /*v[300:307]*/
    s_wait_alu depctr_vm_vsrc(0)
    s_set_vgpr_msb 0x5614
    v_add3_u32 v255, s80, v204 /*v460*/, v205 /*v461*/
    s_set_vgpr_msb 0x1445
    v_pk_add_f32 v[52:53] /*v[308:309]*/, v[52:53] /*v[308:309]*/, v[54:55] /*v[310:311]*/
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x4580
    ds_load_b128 v[4:7] /*v[516:519]*/, v255 offset:32
    ds_load_b128 v[0:3] /*v[512:515]*/, v255
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x10
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[176:183] /*v[688:695]*/, v[126:133] /*v[382:389]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[88:91] /*v[600:603]*/, v255 offset:704
    s_set_vgpr_msb 0x8041
    v_dual_mov_b32 v56 /*v312*/, v52 /*v308*/ :: v_dual_mov_b32 v58 /*v314*/, v53 /*v309*/
    s_set_vgpr_msb 0x4180
    ds_load_b128 v[8:11] /*v[520:523]*/, v255 offset:64
    ds_load_b128 v[12:15] /*v[524:527]*/, v255 offset:96
    ds_load_b128 v[92:95] /*v[604:607]*/, v255 offset:736
    ds_load_b128 v[96:99] /*v[608:611]*/, v255 offset:768
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x13
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[184:191] /*v[696:703]*/, v[118:125] /*v[374:381]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[100:103] /*v[612:615]*/, v255 offset:800
    s_set_vgpr_msb 0x8040
    v_add_f32_e32 v54 /*v310*/, v226, v227
    s_set_vgpr_msb 0x4045
    v_pk_add_f32 v[52:53] /*v[308:309]*/, v[56:57] /*v[312:313]*/, v[58:59] /*v[314:315]*/
    s_set_vgpr_msb 0x4580
    ds_load_b128 v[16:19] /*v[528:531]*/, v255 offset:128
    ds_load_b128 v[20:23] /*v[532:535]*/, v255 offset:160
    s_set_vgpr_msb 0x8045
    v_add_f32_e32 v56 /*v312*/, v197 /*v453*/, v198 /*v454*/
    s_set_vgpr_msb 0x4580
    ds_load_b128 v[104:107] /*v[616:619]*/, v255 offset:832
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x15
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[192:199] /*v[704:711]*/, v[110:117] /*v[366:373]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[108:111] /*v[620:623]*/, v255 offset:864
    s_set_vgpr_msb 0x8045
    v_add_f32_e32 v53 /*v309*/, v53 /*v309*/, v54 /*v310*/
    s_set_vgpr_msb 0x4580
    ds_load_b128 v[112:115] /*v[624:627]*/, v255 offset:896
    ds_load_b128 v[116:119] /*v[628:631]*/, v255 offset:928
    ds_load_b128 v[120:123] /*v[632:635]*/, v255 offset:960
    ds_load_b128 v[124:127] /*v[636:639]*/, v255 offset:992
    s_set_vgpr_msb 0x8045
    v_add_f32_e32 v54 /*v310*/, v52 /*v308*/, v53 /*v309*/
    s_set_vgpr_msb 0x4580
    ds_load_b128 v[24:27] /*v[536:539]*/, v255 offset:192
    ds_load_b128 v[28:31] /*v[540:543]*/, v255 offset:224
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[200:207] /*v[712:719]*/, v[102:109] /*v[358:365]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5640
    v_add_f32_e32 v55 /*v311*/, v228, v229
    s_set_vgpr_msb 0x4045
    v_pk_add_f32 v[52:53] /*v[308:309]*/, v[182:183] /*v[438:439]*/, v[184:185] /*v[440:441]*/
    s_set_vgpr_msb 0x4580
    ds_load_b128 v[32:35] /*v[544:547]*/, v255 offset:256
    ds_load_b128 v[36:39] /*v[548:551]*/, v255 offset:288
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[208:215] /*v[720:727]*/, v[94:101] /*v[350:357]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v52 /*v308*/, v55 /*v311*/, v52 /*v308*/
    s_set_vgpr_msb 0x4540
    v_add_f32_e32 v55 /*v311*/, v230, v231
    s_set_vgpr_msb 0x4080
    ds_load_b128 v[40:43] /*v[552:555]*/, v255 offset:320
    ds_load_b128 v[44:47] /*v[556:559]*/, v255 offset:352
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[216:223] /*v[728:735]*/, v[86:93] /*v[342:349]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v53 /*v309*/, v53 /*v309*/, v55 /*v311*/
    v_add_f32_e32 v52 /*v308*/, v52 /*v308*/, v53 /*v309*/
    s_set_vgpr_msb 0x4580
    ds_load_b128 v[48:51] /*v[560:563]*/, v255 offset:384
    ds_load_b128 v[52:55] /*v[564:567]*/, v255 offset:416
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[224:231] /*v[736:743]*/, v[78:85] /*v[334:341]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v53 /*v309*/, v35 /*v291*/, v60 /*v316*/
    v_add_f32_e32 v52 /*v308*/, v54 /*v310*/, v52 /*v308*/
    s_set_vgpr_msb 0x4580
    ds_load_b128 v[56:59] /*v[568:571]*/, v255 offset:448
    ds_load_b128 v[60:63] /*v[572:575]*/, v255 offset:480
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[232:239] /*v[744:751]*/, v[70:77] /*v[326:333]*/, v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5645
    v_add_f32_e32 v54 /*v310*/, v61 /*v317*/, v62 /*v318*/
    v_add_f32_e32 v53 /*v309*/, v53 /*v309*/, v54 /*v310*/
    s_set_vgpr_msb 0x4580
    ds_load_b128 v[64:67] /*v[576:579]*/, v255 offset:512
    ds_load_b128 v[68:71] /*v[580:583]*/, v255 offset:544
    s_set_vgpr_msb 0x8052
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[240:247] /*v[752:759]*/, v[244:251], v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5245
    v_add_f32_e32 v54 /*v310*/, v63 /*v319*/, v64 /*v320*/
    v_add_f32_e32 v55 /*v311*/, v65 /*v321*/, v196 /*v452*/
    s_set_vgpr_msb 0x4580
    ds_load_b128 v[72:75] /*v[584:587]*/, v255 offset:576
    ds_load_b128 v[76:79] /*v[588:591]*/, v255 offset:608
    s_set_vgpr_msb 0x8052
    v_wmma_f32_16x16x32_bf16 v[44:51] /*v[300:307]*/, v[248:255] /*v[760:767]*/, v[236:243], v[44:51] /*v[300:307]*/
    s_set_vgpr_msb 0x5245
    v_dual_add_f32 v54 /*v310*/, v54 /*v310*/, v55 /*v311*/ :: v_dual_add_f32 v55 /*v311*/, v192 /*v448*/, v193 /*v449*/
    v_add_f32_e32 v53 /*v309*/, v53 /*v309*/, v54 /*v310*/
    s_set_vgpr_msb 0x4580
    ds_load_b128 v[80:83] /*v[592:595]*/, v255 offset:640
    s_set_vgpr_msb 0x8045
    v_add_f32_e32 v54 /*v310*/, v194 /*v450*/, v195 /*v451*/
    s_set_vgpr_msb 0x4580
    ds_load_b128 v[84:87] /*v[596:599]*/, v255 offset:672
    s_set_vgpr_msb 0x8045
    v_add_f32_e32 v54 /*v310*/, v54 /*v310*/, v55 /*v311*/
    v_add_f32_e32 v55 /*v311*/, v190 /*v446*/, v191 /*v447*/
    v_add_f32_e32 v55 /*v311*/, v55 /*v311*/, v56 /*v312*/
    v_add_f32_e32 v54 /*v310*/, v54 /*v310*/, v55 /*v311*/
    v_add_f32_e32 v53 /*v309*/, v53 /*v309*/, v54 /*v310*/
    v_add_f32_e32 v199 /*v455*/, v52 /*v308*/, v53 /*v309*/
    v_permlane_xor_b32 v200 /*v456*/, v199 /*v455*/, 16, 32
    s_set_vgpr_msb 0x4580
    ds_load_b128 v[128:131] /*v[640:643]*/, v255 offset:16640
    s_set_vgpr_msb 0x8046
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[0:7] /*v[512:519]*/, v[174:181] /*v[430:437]*/, 0
    s_set_vgpr_msb 0x4680
    ds_load_b128 v[132:135] /*v[644:647]*/, v255 offset:16672
    ds_load_b128 v[136:139] /*v[648:651]*/, v255 offset:16704
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[8:15] /*v[520:527]*/, v[166:173] /*v[422:429]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[140:143] /*v[652:655]*/, v255 offset:16736
    ds_load_b128 v[144:147] /*v[656:659]*/, v255 offset:16768
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x1b
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[16:23] /*v[528:535]*/, v[158:165] /*v[414:421]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[148:151] /*v[660:663]*/, v255 offset:16800
    ds_load_b128 v[152:155] /*v[664:667]*/, v255 offset:16832
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x15
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[24:31] /*v[536:543]*/, v[150:157] /*v[406:413]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[156:159] /*v[668:671]*/, v255 offset:16864
    ds_load_b128 v[160:163] /*v[672:675]*/, v255 offset:16896
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x15
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[32:39] /*v[544:551]*/, v[142:149] /*v[398:405]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[164:167] /*v[676:679]*/, v255 offset:16928
    ds_load_b128 v[168:171] /*v[680:683]*/, v255 offset:16960
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x15
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[40:47] /*v[552:559]*/, v[134:141] /*v[390:397]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[172:175] /*v[684:687]*/, v255 offset:16992
    s_wait_alu depctr_va_vdst(0)
    ds_load_b128 v[176:179] /*v[688:691]*/, v255 offset:17024
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x15
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[48:55] /*v[560:567]*/, v[126:133] /*v[382:389]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[180:183] /*v[692:695]*/, v255 offset:17056
    ds_load_b128 v[184:187] /*v[696:699]*/, v255 offset:17088
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x15
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[56:63] /*v[568:575]*/, v[118:125] /*v[374:381]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[188:191] /*v[700:703]*/, v255 offset:17120
    ds_load_b128 v[192:195] /*v[704:707]*/, v255 offset:17152
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x15
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[64:71] /*v[576:583]*/, v[110:117] /*v[366:373]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[196:199] /*v[708:711]*/, v255 offset:17184
    ds_load_b128 v[200:203] /*v[712:715]*/, v255 offset:17216
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x15
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[72:79] /*v[584:591]*/, v[102:109] /*v[358:365]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[204:207] /*v[716:719]*/, v255 offset:17248
    ds_load_b128 v[208:211] /*v[720:723]*/, v255 offset:17280
    s_set_vgpr_msb 0x8056
    s_wait_dscnt 0x15
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[80:87] /*v[592:599]*/, v[94:101] /*v[350:357]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[212:215] /*v[724:727]*/, v255 offset:17312
    ds_load_b128 v[216:219] /*v[728:731]*/, v255 offset:17344
    s_set_vgpr_msb 0x8056
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[88:95] /*v[600:607]*/, v[86:93] /*v[342:349]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[220:223] /*v[732:735]*/, v255 offset:17376
    ds_load_b128 v[224:227] /*v[736:739]*/, v255 offset:17408
    s_set_vgpr_msb 0x8056
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[96:103] /*v[608:615]*/, v[78:85] /*v[334:341]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[228:231] /*v[740:743]*/, v255 offset:17440
    ds_load_b128 v[232:235] /*v[744:747]*/, v255 offset:17472
    s_set_vgpr_msb 0x8056
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[104:111] /*v[616:623]*/, v[70:77] /*v[326:333]*/, v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5680
    ds_load_b128 v[236:239] /*v[748:751]*/, v255 offset:17504
    ds_load_b128 v[240:243] /*v[752:755]*/, v255 offset:17536
    s_set_vgpr_msb 0x8052
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[112:119] /*v[624:631]*/, v[244:251], v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5280
    ds_load_b128 v[244:247] /*v[756:759]*/, v255 offset:17568
    ds_load_b128 v[248:251] /*v[760:763]*/, v255 offset:17600
    s_set_vgpr_msb 0x8052
    v_wmma_f32_16x16x32_bf16 v[52:59] /*v[308:315]*/, v[120:127] /*v[632:639]*/, v[236:243], v[52:59] /*v[308:315]*/
    s_set_vgpr_msb 0x5280
    ds_load_b128 v[252:255] /*v[764:767]*/, v255 offset:17632
    s_set_vgpr_msb 0x8046
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] /*v[438:445]*/, v[128:135] /*v[640:647]*/, v[174:181] /*v[430:437]*/, 0
    s_wait_alu depctr_vm_vsrc(0)
    s_set_vgpr_msb 0x4614
    v_mad_u32_u24 v255, 0x208, v206 /*v462*/, v207 /*v463*/
    v_add_lshl_u32 v255, v255, v208 /*v464*/, 1
    s_set_vgpr_msb 0x1456
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[182:189] /*v[438:445]*/, v[136:143] /*v[648:655]*/, v[166:173] /*v[422:429]*/, v[182:189] /*v[438:445]*/
    v_nop
    s_set_vgpr_msb 0x5640
    v_add_nc_u32_e32 v174 /*v430*/, s88, v255
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x40c1
    ds_load_tr16_b128 v[124:127] /*v[892:895]*/, v174 /*v430*/ offset:17008
    ds_load_tr16_b128 v[120:123] /*v[888:891]*/, v174 /*v430*/ offset:368
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[182:189] /*v[438:445]*/, v[144:151] /*v[656:663]*/, v[158:165] /*v[414:421]*/, v[182:189] /*v[438:445]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[4:7] /*v[772:775]*/, v174 /*v430*/ offset:16640
    ds_load_tr16_b128 v[0:3] /*v[768:771]*/, v174 /*v430*/
    ds_load_tr16_b128 v[112:115] /*v[880:883]*/, v174 /*v430*/ offset:352
    ds_load_tr16_b128 v[116:119] /*v[884:887]*/, v174 /*v430*/ offset:16992
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] /*v[438:445]*/, v[152:159] /*v[664:671]*/, v[150:157] /*v[406:413]*/, v[182:189] /*v[438:445]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[8:11] /*v[776:779]*/, v174 /*v430*/ offset:16
    ds_load_tr16_b128 v[16:19] /*v[784:787]*/, v174 /*v430*/ offset:32
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] /*v[438:445]*/, v[160:167] /*v[672:679]*/, v[142:149] /*v[398:405]*/, v[182:189] /*v[438:445]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[24:27] /*v[792:795]*/, v174 /*v430*/ offset:48
    ds_load_tr16_b128 v[12:15] /*v[780:783]*/, v174 /*v430*/ offset:16656
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] /*v[438:445]*/, v[168:175] /*v[680:687]*/, v[134:141] /*v[390:397]*/, v[182:189] /*v[438:445]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[20:23] /*v[788:791]*/, v174 /*v430*/ offset:16672
    ds_load_tr16_b128 v[28:31] /*v[796:799]*/, v174 /*v430*/ offset:16688
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] /*v[438:445]*/, v[176:183] /*v[688:695]*/, v[126:133] /*v[382:389]*/, v[182:189] /*v[438:445]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[32:35] /*v[800:803]*/, v174 /*v430*/ offset:64
    ds_load_tr16_b128 v[36:39] /*v[804:807]*/, v174 /*v430*/ offset:16704
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] /*v[438:445]*/, v[184:191] /*v[696:703]*/, v[118:125] /*v[374:381]*/, v[182:189] /*v[438:445]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[40:43] /*v[808:811]*/, v174 /*v430*/ offset:80
    ds_load_tr16_b128 v[44:47] /*v[812:815]*/, v174 /*v430*/ offset:16720
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] /*v[438:445]*/, v[192:199] /*v[704:711]*/, v[110:117] /*v[366:373]*/, v[182:189] /*v[438:445]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[48:51] /*v[816:819]*/, v174 /*v430*/ offset:96
    ds_load_tr16_b128 v[52:55] /*v[820:823]*/, v174 /*v430*/ offset:16736
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] /*v[438:445]*/, v[200:207] /*v[712:719]*/, v[102:109] /*v[358:365]*/, v[182:189] /*v[438:445]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[56:59] /*v[824:827]*/, v174 /*v430*/ offset:112
    ds_load_tr16_b128 v[60:63] /*v[828:831]*/, v174 /*v430*/ offset:16752
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] /*v[438:445]*/, v[208:215] /*v[720:727]*/, v[94:101] /*v[350:357]*/, v[182:189] /*v[438:445]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[64:67] /*v[832:835]*/, v174 /*v430*/ offset:256
    ds_load_tr16_b128 v[68:71] /*v[836:839]*/, v174 /*v430*/ offset:16896
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] /*v[438:445]*/, v[216:223] /*v[728:735]*/, v[86:93] /*v[342:349]*/, v[182:189] /*v[438:445]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[72:75] /*v[840:843]*/, v174 /*v430*/ offset:272
    ds_load_tr16_b128 v[76:79] /*v[844:847]*/, v174 /*v430*/ offset:16912
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] /*v[438:445]*/, v[224:231] /*v[736:743]*/, v[78:85] /*v[334:341]*/, v[182:189] /*v[438:445]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[80:83] /*v[848:851]*/, v174 /*v430*/ offset:288
    ds_load_tr16_b128 v[84:87] /*v[852:855]*/, v174 /*v430*/ offset:16928
    s_set_vgpr_msb 0xc156
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] /*v[438:445]*/, v[232:239] /*v[744:751]*/, v[70:77] /*v[326:333]*/, v[182:189] /*v[438:445]*/
    s_set_vgpr_msb 0x56c1
    ds_load_tr16_b128 v[88:91] /*v[856:859]*/, v174 /*v430*/ offset:304
    ds_load_tr16_b128 v[92:95] /*v[860:863]*/, v174 /*v430*/ offset:16944
    s_set_vgpr_msb 0xc152
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] /*v[438:445]*/, v[240:247] /*v[752:759]*/, v[244:251], v[182:189] /*v[438:445]*/
    s_set_vgpr_msb 0x52c1
    ds_load_tr16_b128 v[96:99] /*v[864:867]*/, v174 /*v430*/ offset:320
    ds_load_tr16_b128 v[100:103] /*v[868:871]*/, v174 /*v430*/ offset:16960
    s_set_vgpr_msb 0xc152
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[182:189] /*v[438:445]*/, v[248:255] /*v[760:767]*/, v[236:243], v[182:189] /*v[438:445]*/
    s_set_vgpr_msb 0x52c1
    ds_load_tr16_b128 v[104:107] /*v[872:875]*/, v174 /*v430*/ offset:336
    ds_load_tr16_b128 v[108:111] /*v[876:879]*/, v174 /*v430*/ offset:16976
    s_cmp_lt_i32 s16, s79
    s_cselect_b32 s1, 0, s79
    s_cselect_b32 s0, s35, s75
    s_sub_co_i32 s1, s16, s1
    s_lshl_b32 s1, s1, 6
    s_add_co_i32 s2, s1, 64
    s_cmp_le_i32 s2, s0
    s_set_vgpr_msb 0xc100
    s_cbranch_scc0 .Lprimary_37688
.Lprimary_28288:
    v_nop
    v_nop
    v_nop
    v_nop
    s_set_vgpr_msb 5
    v_add_f32_e32 v236, v199 /*v455*/, v200 /*v456*/
    v_readlane_b32 s40, v0 /*v256*/, 0
    v_readlane_b32 s41, v0 /*v256*/, 1
    v_readlane_b32 s42, v0 /*v256*/, 2
    v_readlane_b32 s43, v0 /*v256*/, 3
    s_set_vgpr_msb 0x541
    v_add_f32_e32 v34 /*v290*/, v34 /*v290*/, v236
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[132:135] /*v[900:903]*/, v174 /*v430*/ offset:17152
    s_set_vgpr_msb 0xc105
    v_cvt_pk_bf16_f32 v238, v68 /*v324*/, v69 /*v325*/
    v_cvt_pk_bf16_f32 v237, v66 /*v322*/, v67 /*v323*/
    s_set_vgpr_msb 0x5c1
    ds_load_tr16_b128 v[156:159] /*v[924:927]*/, v174 /*v430*/ offset:17200
    ds_load_tr16_b128 v[160:163] /*v[928:931]*/, v174 /*v430*/ offset:576
    s_set_vgpr_msb 0xc100
    v_cvt_pk_bf16_f32 v236, v254, v1
    v_cvt_pk_bf16_f32 v243, v230, v231
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[164:167] /*v[932:935]*/, v174 /*v430*/ offset:17216
    ds_load_tr16_b128 v[168:171] /*v[936:939]*/, v174 /*v430*/ offset:592
    s_set_vgpr_msb 0xc100
    v_cvt_pk_bf16_f32 v242, v232, v235
    v_cvt_pk_bf16_f32 v241, v234, v233
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[172:175] /*v[940:943]*/, v174 /*v430*/ offset:17232
    ds_load_tr16_b128 v[176:179] /*v[944:947]*/, v174 /*v430*/ offset:608
    s_set_vgpr_msb 0xc100
    v_cvt_pk_bf16_f32 v240, v228, v229
    v_cvt_pk_bf16_f32 v239, v226, v227
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[180:183] /*v[948:951]*/, v174 /*v430*/ offset:17248
    ds_load_tr16_b128 v[184:187] /*v[952:955]*/, v174 /*v430*/ offset:624
    s_set_vgpr_msb 0xc103
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[178:185], v[16:23] /*v[784:791]*/, v[236:243], v[178:185]
    s_set_vgpr_msb 0x315
    v_max3_num_f32 v1, v36 /*v292*/, v37 /*v293*/, v38 /*v294*/
    v_max3_num_f32 v226, v40 /*v296*/, v41 /*v297*/, v42 /*v298*/
    s_set_vgpr_msb 0x15c1
    ds_load_tr16_b128 v[188:191] /*v[956:959]*/, v174 /*v430*/ offset:17264
    ds_load_tr16_b128 v[192:195] /*v[960:963]*/, v174 /*v430*/ offset:768
    s_set_vgpr_msb 0xc103
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[186:193], v[24:31] /*v[792:799]*/, v[236:243], v[186:193]
    s_set_vgpr_msb 0x315
    v_max3_num_f32 v227, v44 /*v300*/, v45 /*v301*/, v46 /*v302*/
    s_set_vgpr_msb 0x1504
    v_max3_num_f32 v1, v1, v39 /*v295*/, v226
    s_set_vgpr_msb 0x4c1
    ds_load_tr16_b128 v[196:199] /*v[964:967]*/, v174 /*v430*/ offset:17408
    ds_load_tr16_b128 v[200:203] /*v[968:971]*/, v174 /*v430*/ offset:784
    s_set_vgpr_msb 0xc153
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[2:9] /*v[258:265]*/, v[32:39] /*v[800:807]*/, v[236:243], v[2:9] /*v[258:265]*/
    s_set_vgpr_msb 0x5315
    v_max3_num_f32 v226, v48 /*v304*/, v49 /*v305*/, v50 /*v306*/
    s_set_vgpr_msb 0x1504
    v_max3_num_f32 v226, v227, v47 /*v303*/, v226
    s_set_vgpr_msb 0x4c1
    ds_load_tr16_b128 v[204:207] /*v[972:975]*/, v174 /*v430*/ offset:17424
    ds_load_tr16_b128 v[208:211] /*v[976:979]*/, v174 /*v430*/ offset:800
    s_set_vgpr_msb 0xc153
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[10:17] /*v[266:273]*/, v[40:47] /*v[808:815]*/, v[236:243], v[10:17] /*v[266:273]*/
    s_set_vgpr_msb 0x5305
    v_max_num_f32_e32 v227, v51 /*v307*/, v51 /*v307*/
    s_set_vgpr_msb 0x504
    v_max3_num_f32 v1, v1, v43 /*v299*/, v226
    s_set_vgpr_msb 0x4c1
    ds_load_tr16_b128 v[212:215] /*v[980:983]*/, v174 /*v430*/ offset:17440
    ds_load_tr16_b128 v[216:219] /*v[984:987]*/, v174 /*v430*/ offset:816
    s_set_vgpr_msb 0xc153
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[18:25] /*v[274:281]*/, v[48:55] /*v[816:823]*/, v[236:243], v[18:25] /*v[274:281]*/
    s_set_vgpr_msb 0x5315
    v_max3_num_f32 v226, v52 /*v308*/, v53 /*v309*/, v54 /*v310*/
    s_set_vgpr_msb 0x1500
    v_max_num_f32_e32 v1, v1, v227
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[220:223] /*v[988:991]*/, v174 /*v430*/ offset:17456
    ds_load_tr16_b128 v[224:227] /*v[992:995]*/, v174 /*v430*/ offset:832
    s_set_vgpr_msb 0xc153
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[26:33] /*v[282:289]*/, v[56:63] /*v[824:831]*/, v[236:243], v[26:33] /*v[282:289]*/
    s_set_vgpr_msb 0x5315
    v_max3_num_f32 v227, v56 /*v312*/, v57 /*v313*/, v58 /*v314*/
    s_set_vgpr_msb 0x1504
    v_max3_num_f32 v226, v226, v55 /*v311*/, v227
    s_set_vgpr_msb 0x4c1
    ds_load_tr16_b128 v[228:231] /*v[996:999]*/, v174 /*v430*/ offset:17472
    ds_load_tr16_b128 v[232:235] /*v[1000:1003]*/, v174 /*v430*/ offset:848
    s_set_vgpr_msb 0xc103
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[194:201], v[64:71] /*v[832:839]*/, v[236:243], v[194:201]
    s_set_vgpr_msb 0x315
    v_max3_num_f32 v227, v182 /*v438*/, v183 /*v439*/, v184 /*v440*/
    v_max3_num_f32 v228, v186 /*v442*/, v187 /*v443*/, v188 /*v444*/
    s_set_vgpr_msb 0x15c1
    ds_load_tr16_b128 v[236:239] /*v[1004:1007]*/, v174 /*v430*/ offset:17488
    ds_load_tr16_b128 v[240:243] /*v[1008:1011]*/, v174 /*v430*/ offset:864
    s_set_vgpr_msb 0xc103
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[202:209], v[72:79] /*v[840:847]*/, v[236:243], v[202:209]
    s_set_vgpr_msb 0x304
    v_max3_num_f32 v227, v227, v185 /*v441*/, v228
    v_max3_num_f32 v226, v226, v59 /*v315*/, v227
    s_set_vgpr_msb 0x4c1
    ds_load_tr16_b128 v[244:247] /*v[1012:1015]*/, v174 /*v430*/ offset:17504
    ds_load_tr16_b128 v[248:251] /*v[1016:1019]*/, v174 /*v430*/ offset:880
    s_set_vgpr_msb 0xc103
    s_wait_dscnt 0x1f
    v_wmma_f32_16x16x32_bf16 v[210:217], v[80:87] /*v[848:855]*/, v[236:243], v[210:217]
    s_set_vgpr_msb 0x305
    v_max_num_f32_e32 v227, v189 /*v445*/, v189 /*v445*/
    s_set_vgpr_msb 0x500
    v_max_num_f32_e32 v226, v226, v227
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[252:255] /*v[1020:1023]*/, v174 /*v430*/ offset:17520
    s_set_vgpr_msb 0xc103
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[218:225], v[88:95] /*v[856:863]*/, v[236:243], v[218:225]
    s_set_vgpr_msb 0x300
    v_max_num_f32_e32 v227, v252, v252
    v_max3_num_f32 v1, v1, v226, 0xff7fffff
    v_permlane_xor_b32 v226, v1, 16, 32
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[140:143] /*v[908:911]*/, v174 /*v430*/ offset:17168
    ds_load_tr16_b128 v[148:151] /*v[916:919]*/, v174 /*v430*/ offset:17184
    s_set_vgpr_msb 0xc103
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[130:137], v[96:103] /*v[864:871]*/, v[236:243], v[130:137]
    s_set_vgpr_msb 0x300
    v_max_num_f32_e32 v226, v226, v226
    v_max_num_f32_e32 v1, v1, v226
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[144:147] /*v[912:915]*/, v174 /*v430*/ offset:544
    ds_load_tr16_b128 v[152:155] /*v[920:923]*/, v174 /*v430*/ offset:560
    s_set_vgpr_msb 0xc103
    s_wait_dscnt 0x1e
    v_wmma_f32_16x16x32_bf16 v[138:145], v[104:111] /*v[872:879]*/, v[236:243], v[138:145]
    v_dual_mul_f32 v226, s52, v1 :: v_dual_fma_f32 v1, s52, v1, -v252
    s_set_vgpr_msb 0x3c1
    ds_load_tr16_b128 v[128:131] /*v[896:899]*/, v174 /*v430*/ offset:512
    ds_load_tr16_b128 v[136:139] /*v[904:907]*/, v174 /*v430*/ offset:528
    v_cmp_ge_f32_e32 vcc_lo, 0x41000000, v1
    s_set_vgpr_msb 0xc103
    v_wmma_f32_16x16x32_bf16 v[146:153], v[112:119] /*v[880:887]*/, v[236:243], v[146:153]
    s_cmp_eq_u32 vcc_lo, exec_lo
    s_cselect_b32 vcc_lo, -1, 0
    s_set_vgpr_msb 0x300
    v_max_num_f32_e32 v1, v227, v226
    s_set_vgpr_msb 3
    v_wmma_f32_16x16x32_bf16 v[154:161], v[120:127] /*v[888:895]*/, v[236:243], v[154:161]
    v_wmma_f32_16x16x32_bf16 v[170:177], v[8:15] /*v[776:783]*/, v[236:243], v[170:177]
    v_wmma_f32_16x16x32_bf16 v[162:169], v[0:7] /*v[768:775]*/, v[236:243], v[162:169]
    s_wait_dscnt 0x1
    v_wmma_f32_16x16x32_bf16 v[98:105], v[128:135] /*v[896:903]*/, v[236:243], v[98:105]
    v_add_nc_u32_e32 v234, s63, v255
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[0:3] /*v[768:771]*/, v234
    ds_load_tr16_b128 v[4:7] /*v[772:775]*/, v234 offset:16640
    s_set_vgpr_msb 0xc003
    s_wait_dscnt 0x2
    v_wmma_f32_16x16x32_bf16 v[106:113], v[136:143] /*v[904:911]*/, v[236:243], v[106:113]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[8:11] /*v[776:779]*/, v234 offset:16
    ds_load_tr16_b128 v[16:19] /*v[784:787]*/, v234 offset:32
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[114:121], v[144:151] /*v[912:919]*/, v[236:243], v[114:121]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[24:27] /*v[792:795]*/, v234 offset:48
    ds_load_tr16_b128 v[12:15] /*v[780:783]*/, v234 offset:16656
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[122:129], v[152:159] /*v[920:927]*/, v[236:243], v[122:129]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[20:23] /*v[788:791]*/, v234 offset:16672
    ds_load_tr16_b128 v[28:31] /*v[796:799]*/, v234 offset:16688
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[66:73], v[160:167] /*v[928:935]*/, v[236:243], v[66:73]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[32:35] /*v[800:803]*/, v234 offset:64
    ds_load_tr16_b128 v[36:39] /*v[804:807]*/, v234 offset:16704
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[74:81], v[168:175] /*v[936:943]*/, v[236:243], v[74:81]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[40:43] /*v[808:811]*/, v234 offset:80
    ds_load_tr16_b128 v[44:47] /*v[812:815]*/, v234 offset:16720
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[82:89], v[176:183] /*v[944:951]*/, v[236:243], v[82:89]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[48:51] /*v[816:819]*/, v234 offset:96
    ds_load_tr16_b128 v[52:55] /*v[820:823]*/, v234 offset:16736
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[90:97], v[184:191] /*v[952:959]*/, v[236:243], v[90:97]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[56:59] /*v[824:827]*/, v234 offset:112
    ds_load_tr16_b128 v[60:63] /*v[828:831]*/, v234 offset:16752
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[2:9], v[192:199] /*v[960:967]*/, v[236:243], v[2:9]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[64:67] /*v[832:835]*/, v234 offset:256
    ds_load_tr16_b128 v[68:71] /*v[836:839]*/, v234 offset:16896
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[10:17], v[200:207] /*v[968:975]*/, v[236:243], v[10:17]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[72:75] /*v[840:843]*/, v234 offset:272
    ds_load_tr16_b128 v[76:79] /*v[844:847]*/, v234 offset:16912
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[18:25], v[208:215] /*v[976:983]*/, v[236:243], v[18:25]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[80:83] /*v[848:851]*/, v234 offset:288
    ds_load_tr16_b128 v[84:87] /*v[852:855]*/, v234 offset:16928
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[26:33], v[216:223] /*v[984:991]*/, v[236:243], v[26:33]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[88:91] /*v[856:859]*/, v234 offset:304
    ds_load_tr16_b128 v[92:95] /*v[860:863]*/, v234 offset:16944
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[34:41], v[224:231] /*v[992:999]*/, v[236:243], v[34:41]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[96:99] /*v[864:867]*/, v234 offset:320
    ds_load_tr16_b128 v[100:103] /*v[868:871]*/, v234 offset:16960
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[42:49], v[232:239] /*v[1000:1007]*/, v[236:243], v[42:49]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[104:107] /*v[872:875]*/, v234 offset:336
    ds_load_tr16_b128 v[108:111] /*v[876:879]*/, v234 offset:16976
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[50:57], v[240:247] /*v[1008:1015]*/, v[236:243], v[50:57]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[112:115] /*v[880:883]*/, v234 offset:352
    ds_load_tr16_b128 v[116:119] /*v[884:887]*/, v234 offset:16992
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[58:65], v[248:255] /*v[1016:1023]*/, v[236:243], v[58:65]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[120:123] /*v[888:891]*/, v234 offset:368
    ds_load_tr16_b128 v[124:127] /*v[892:895]*/, v234 offset:17008
    ds_load_tr16_b128 v[132:135] /*v[900:903]*/, v234 offset:17152
    s_set_vgpr_msb 0xc005
    v_cvt_pk_bf16_f32 v233, v197 /*v453*/, v198 /*v454*/
    v_cvt_pk_bf16_f32 v232, v190 /*v446*/, v191 /*v447*/
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x5c0
    ds_load_tr16_b128 v[252:255] /*v[1020:1023]*/, v234 offset:17520
    s_set_vgpr_msb 0xc005
    v_cvt_pk_bf16_f32 v231, v192 /*v448*/, v193 /*v449*/
    v_cvt_pk_bf16_f32 v230, v194 /*v450*/, v195 /*v451*/
    s_set_vgpr_msb 0x5c0
    ds_load_tr16_b128 v[244:247] /*v[1012:1015]*/, v234 offset:17504
    ds_load_tr16_b128 v[248:251] /*v[1016:1019]*/, v234 offset:880
    s_set_vgpr_msb 0xc005
    v_cvt_pk_bf16_f32 v229, v65 /*v321*/, v196 /*v452*/
    v_cvt_pk_bf16_f32 v228, v63 /*v319*/, v64 /*v320*/
    s_set_vgpr_msb 0x5c0
    ds_load_tr16_b128 v[236:239] /*v[1004:1007]*/, v234 offset:17488
    ds_load_tr16_b128 v[240:243] /*v[1008:1011]*/, v234 offset:864
    s_set_vgpr_msb 0xc005
    v_cvt_pk_bf16_f32 v227, v61 /*v317*/, v62 /*v318*/
    v_cvt_pk_bf16_f32 v226, v35 /*v291*/, v60 /*v316*/
    s_set_vgpr_msb 0x5c0
    ds_load_tr16_b128 v[128:131] /*v[896:899]*/, v234 offset:512
    ds_load_tr16_b128 v[136:139] /*v[904:907]*/, v234 offset:528
    s_set_vgpr_msb 0xc003
    s_wait_dscnt 0x8
    v_wmma_f32_16x16x32_bf16 v[154:161], v[120:127] /*v[888:895]*/, v[226:233], v[154:161]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[144:147] /*v[912:915]*/, v234 offset:544
    ds_load_tr16_b128 v[152:155] /*v[920:923]*/, v234 offset:560
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[146:153], v[112:119] /*v[880:887]*/, v[226:233], v[146:153]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[140:143] /*v[908:911]*/, v234 offset:17168
    ds_load_tr16_b128 v[148:151] /*v[916:919]*/, v234 offset:17184
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[138:145], v[104:111] /*v[872:879]*/, v[226:233], v[138:145]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[156:159] /*v[924:927]*/, v234 offset:17200
    ds_load_tr16_b128 v[160:163] /*v[928:931]*/, v234 offset:576
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[130:137], v[96:103] /*v[864:871]*/, v[226:233], v[130:137]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[164:167] /*v[932:935]*/, v234 offset:17216
    ds_load_tr16_b128 v[168:171] /*v[936:939]*/, v234 offset:592
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[162:169], v[0:7] /*v[768:775]*/, v[226:233], v[162:169]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[172:175] /*v[940:943]*/, v234 offset:17232
    ds_load_tr16_b128 v[176:179] /*v[944:947]*/, v234 offset:608
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[170:177], v[8:15] /*v[776:783]*/, v[226:233], v[170:177]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[180:183] /*v[948:951]*/, v234 offset:17248
    ds_load_tr16_b128 v[184:187] /*v[952:955]*/, v234 offset:624
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[178:185], v[16:23] /*v[784:791]*/, v[226:233], v[178:185]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[188:191] /*v[956:959]*/, v234 offset:17264
    ds_load_tr16_b128 v[192:195] /*v[960:963]*/, v234 offset:768
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[186:193], v[24:31] /*v[792:799]*/, v[226:233], v[186:193]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[196:199] /*v[964:967]*/, v234 offset:17408
    ds_load_tr16_b128 v[200:203] /*v[968:971]*/, v234 offset:784
    s_set_vgpr_msb 0xc053
    v_wmma_f32_16x16x32_bf16 v[2:9] /*v[258:265]*/, v[32:39] /*v[800:807]*/, v[226:233], v[2:9] /*v[258:265]*/
    s_set_vgpr_msb 0x53c0
    ds_load_tr16_b128 v[204:207] /*v[972:975]*/, v234 offset:17424
    ds_load_tr16_b128 v[208:211] /*v[976:979]*/, v234 offset:800
    s_set_vgpr_msb 0xc053
    v_wmma_f32_16x16x32_bf16 v[10:17] /*v[266:273]*/, v[40:47] /*v[808:815]*/, v[226:233], v[10:17] /*v[266:273]*/
    s_set_vgpr_msb 0x53c0
    ds_load_tr16_b128 v[212:215] /*v[980:983]*/, v234 offset:17440
    ds_load_tr16_b128 v[216:219] /*v[984:987]*/, v234 offset:816
    s_set_vgpr_msb 0xc053
    v_wmma_f32_16x16x32_bf16 v[18:25] /*v[274:281]*/, v[48:55] /*v[816:823]*/, v[226:233], v[18:25] /*v[274:281]*/
    s_set_vgpr_msb 0x53c0
    ds_load_tr16_b128 v[220:223] /*v[988:991]*/, v234 offset:17456
    ds_load_tr16_b128 v[224:227] /*v[992:995]*/, v234 offset:832
    s_set_vgpr_msb 0xc053
    v_wmma_f32_16x16x32_bf16 v[26:33] /*v[282:289]*/, v[56:63] /*v[824:831]*/, v[226:233], v[26:33] /*v[282:289]*/
    s_set_vgpr_msb 0x53c0
    ds_load_tr16_b128 v[228:231] /*v[996:999]*/, v234 offset:17472
    ds_load_tr16_b128 v[232:235] /*v[1000:1003]*/, v234 offset:848
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[194:201], v[64:71] /*v[832:839]*/, v[226:233], v[194:201]
    v_wmma_f32_16x16x32_bf16 v[202:209], v[72:79] /*v[840:847]*/, v[226:233], v[202:209]
    v_wmma_f32_16x16x32_bf16 v[210:217], v[80:87] /*v[848:855]*/, v[226:233], v[210:217]
    v_wmma_f32_16x16x32_bf16 v[218:225], v[88:95] /*v[856:863]*/, v[226:233], v[218:225]
    s_wait_dscnt 0x19
    v_wmma_f32_16x16x32_bf16 v[98:105], v[128:135] /*v[896:903]*/, v[226:233], v[98:105]
    s_wait_dscnt 0x0
    s_wait_tensorcnt 0x2
    s_barrier_signal -1
    s_barrier_wait 0xffff
    v_wmma_f32_16x16x32_bf16 v[106:113], v[136:143] /*v[904:911]*/, v[226:233], v[106:113]
    v_wmma_f32_16x16x32_bf16 v[114:121], v[144:151] /*v[912:919]*/, v[226:233], v[114:121]
    v_wmma_f32_16x16x32_bf16 v[122:129], v[152:159] /*v[920:927]*/, v[226:233], v[122:129]
    v_wmma_f32_16x16x32_bf16 v[66:73], v[160:167] /*v[928:935]*/, v[226:233], v[66:73]
    v_wmma_f32_16x16x32_bf16 v[74:81], v[168:175] /*v[936:943]*/, v[226:233], v[74:81]
    v_wmma_f32_16x16x32_bf16 v[82:89], v[176:183] /*v[944:951]*/, v[226:233], v[82:89]
    v_wmma_f32_16x16x32_bf16 v[90:97], v[184:191] /*v[952:959]*/, v[226:233], v[90:97]
    v_wmma_f32_16x16x32_bf16 v[2:9], v[192:199] /*v[960:967]*/, v[226:233], v[2:9]
    v_wmma_f32_16x16x32_bf16 v[10:17], v[200:207] /*v[968:975]*/, v[226:233], v[10:17]
    v_wmma_f32_16x16x32_bf16 v[18:25], v[208:215] /*v[976:983]*/, v[226:233], v[18:25]
    v_wmma_f32_16x16x32_bf16 v[26:33], v[216:223] /*v[984:991]*/, v[226:233], v[26:33]
    v_wmma_f32_16x16x32_bf16 v[34:41], v[224:231] /*v[992:999]*/, v[226:233], v[34:41]
    v_wmma_f32_16x16x32_bf16 v[42:49], v[232:239] /*v[1000:1007]*/, v[226:233], v[42:49]
    v_wmma_f32_16x16x32_bf16 v[50:57], v[240:247] /*v[1008:1015]*/, v[226:233], v[50:57]
    v_wmma_f32_16x16x32_bf16 v[58:65], v[248:255] /*v[1016:1023]*/, v[226:233], v[58:65]
    s_set_vgpr_msb 0x300
    s_cbranch_vccz .Lprimary_38412
    v_nop
    v_nop
    v_nop
    v_nop
    v_mov_b32_e32 v226, v252
.Lprimary_30540:
    v_dual_cndmask_b32 v236, v1, v252, vcc_lo :: v_dual_mov_b32 v252, v226
    v_mov_b64_e32 v[238:239], s[52:53]
    s_add_co_i32 s0, s55, 0x8200
    s_cmp_lg_u32 s0, 0x20800
    s_set_vgpr_msb 1
    v_fma_f32 v1, v36 /*v292*/, s52, -v236
    v_fma_f32 v226, v37 /*v293*/, s52, -v236
    v_fma_f32 v227, v38 /*v294*/, s52, -v236
    v_fma_f32 v228, v39 /*v295*/, s52, -v236
    v_fma_f32 v229, v40 /*v296*/, s52, -v236
    v_fma_f32 v230, v41 /*v297*/, s52, -v236
    s_set_vgpr_msb 0x100
    v_exp_f32_e32 v254, v1
    s_set_vgpr_msb 1
    v_fma_f32 v231, v47 /*v303*/, s52, -v236
    s_set_vgpr_msb 0x100
    v_exp_f32_e32 v1, v226
    v_nop
    s_set_vgpr_msb 1
    v_fma_f32 v226, v42 /*v298*/, s52, -v236
    s_set_vgpr_msb 0x140
    v_exp_f32_e32 v66 /*v322*/, v227
    v_nop
    s_set_vgpr_msb 0x4001
    v_fma_f32 v227, v43 /*v299*/, s52, -v236
    s_set_vgpr_msb 0x140
    v_exp_f32_e32 v67 /*v323*/, v228
    v_nop
    s_set_vgpr_msb 0x4001
    v_fma_f32 v228, v44 /*v300*/, s52, -v236
    s_set_vgpr_msb 0x140
    v_exp_f32_e32 v68 /*v324*/, v229
    v_nop
    s_set_vgpr_msb 0x4001
    v_fma_f32 v229, v45 /*v301*/, s52, -v236
    s_set_vgpr_msb 0x140
    v_exp_f32_e32 v69 /*v325*/, v230
    v_nop
    s_set_vgpr_msb 0x4001
    v_fma_f32 v230, v46 /*v302*/, s52, -v236
    v_fma_f32 v232, v48 /*v304*/, s52, -v236
    v_fma_f32 v235, v49 /*v305*/, s52, -v236
    v_fma_f32 v237, v50 /*v306*/, s52, -v236
    v_fma_f32 v240, v51 /*v307*/, s52, -v236
    s_set_vgpr_msb 0x100
    v_exp_f32_e32 v226, v226
    s_cselect_b32 s0, s0, 0
    v_exp_f32_e32 v227, v227
    s_set_vgpr_msb 0x41
    v_pk_fma_f32 v[202:203] /*v[458:459]*/, v[52:53] /*v[308:309]*/, v[238:239], v[236:237] op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x4100
    v_exp_f32_e32 v228, v228
    s_set_vgpr_msb 0x41
    v_pk_fma_f32 v[200:201] /*v[456:457]*/, v[54:55] /*v[310:311]*/, v[238:239], v[236:237] op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x4100
    v_exp_f32_e32 v229, v229
    s_set_vgpr_msb 0x41
    v_pk_fma_f32 v[198:199] /*v[454:455]*/, v[56:57] /*v[312:313]*/, v[238:239], v[236:237] op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_wait_alu depctr_vm_vsrc(0)
    s_set_vgpr_msb 0x4100
    v_exp_f32_e32 v234, v230
    s_set_vgpr_msb 0x41
    v_pk_fma_f32 v[196:197] /*v[452:453]*/, v[58:59] /*v[314:315]*/, v[238:239], v[236:237] op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x4100
    v_exp_f32_e32 v233, v231
    s_set_vgpr_msb 0x41
    v_pk_fma_f32 v[194:195] /*v[450:451]*/, v[182:183] /*v[438:439]*/, v[238:239], v[236:237] op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x4100
    v_exp_f32_e32 v232, v232
    s_set_vgpr_msb 0x41
    v_pk_fma_f32 v[192:193] /*v[448:449]*/, v[184:185] /*v[440:441]*/, v[238:239], v[236:237] op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x4100
    v_exp_f32_e32 v235, v235
    s_set_vgpr_msb 0x41
    v_pk_fma_f32 v[190:191] /*v[446:447]*/, v[186:187] /*v[442:443]*/, v[238:239], v[236:237] op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x4100
    v_exp_f32_e32 v230, v237
    s_set_vgpr_msb 0x41
    v_pk_fma_f32 v[188:189] /*v[444:445]*/, v[188:189] /*v[444:445]*/, v[238:239], v[236:237] op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]
    s_set_vgpr_msb 0x4100
    v_exp_f32_e32 v231, v240
    s_sub_co_i32 s0, s0, s55
    s_add_co_i32 s88, s88, s0
    s_add_co_i32 s63, s63, s0
.Lprimary_30988:
    s_set_vgpr_msb 0x41
    v_add_nc_u32_e32 v44 /*v300*/, s88, v255
    v_bfrev_b32_e32 v38 /*v294*/, 1
    v_exp_f32_e32 v53 /*v309*/, v195 /*v451*/
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[40:43] /*v[808:811]*/, v44 /*v300*/ offset:80
    ds_load_tr16_b128 v[44:47] /*v[812:815]*/, v44 /*v300*/ offset:16720
    ds_load_tr16_b128 v[196:199] /*v[964:967]*/, v44 /*v300*/ offset:17408
    s_set_vgpr_msb 0xc100
    v_dual_mov_b32 v238, v228 :: v_dual_mov_b32 v240, v229
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[200:203] /*v[968:971]*/, v44 /*v300*/ offset:784
    ds_load_tr16_b128 v[204:207] /*v[972:975]*/, v44 /*v300*/ offset:17424
    s_set_vgpr_msb 0xc100
    v_dual_mov_b32 v242, v234 :: v_dual_mov_b32 v244, v233
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[208:211] /*v[976:979]*/, v44 /*v300*/ offset:800
    ds_load_tr16_b128 v[212:215] /*v[980:983]*/, v44 /*v300*/ offset:17440
    s_set_vgpr_msb 0xc100
    v_dual_mov_b32 v246, v232 :: v_dual_mov_b32 v248, v235
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[216:219] /*v[984:987]*/, v44 /*v300*/ offset:816
    ds_load_tr16_b128 v[220:223] /*v[988:991]*/, v44 /*v300*/ offset:17456
    s_set_vgpr_msb 0xc100
    v_mov_b32_e32 v250, v230
    s_set_vgpr_msb 64
    v_mov_b32_e32 v36 /*v292*/, v231
    s_set_vgpr_msb 0x40c1
    ds_load_tr16_b128 v[224:227] /*v[992:995]*/, v44 /*v300*/ offset:832
    ds_load_tr16_b128 v[228:231] /*v[996:999]*/, v44 /*v300*/ offset:17472
    s_set_vgpr_msb 0xc141
    v_dual_mov_b32 v39 /*v295*/, v69 /*v325*/ :: v_dual_mov_b32 v40 /*v296*/, v66 /*v322*/
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[232:235] /*v[1000:1003]*/, v44 /*v300*/ offset:848
    ds_load_tr16_b128 v[236:239] /*v[1004:1007]*/, v44 /*v300*/ offset:17488
    s_set_vgpr_msb 0xc141
    v_dual_mov_b32 v41 /*v297*/, v68 /*v324*/ :: v_dual_mov_b32 v42 /*v298*/, v67 /*v323*/
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[240:243] /*v[1008:1011]*/, v44 /*v300*/ offset:864
    ds_load_tr16_b128 v[244:247] /*v[1012:1015]*/, v44 /*v300*/ offset:17504
    s_set_vgpr_msb 0xc140
    v_mov_b32_e32 v43 /*v299*/, v226
    v_add_f32_e32 v35 /*v291*/, v254, v1
    s_set_vgpr_msb 0x40c1
    ds_load_tr16_b128 v[248:251] /*v[1016:1019]*/, v44 /*v300*/ offset:880
    ds_load_tr16_b128 v[252:255] /*v[1020:1023]*/, v44 /*v300*/ offset:17520
    s_set_vgpr_msb 0xc100
    v_cvt_pk_bf16_f32 v237, v230, v231
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[4:7] /*v[772:775]*/, v44 /*v300*/ offset:16640
    ds_load_tr16_b128 v[112:115] /*v[880:883]*/, v44 /*v300*/ offset:352
    s_set_vgpr_msb 0xc100
    v_cvt_pk_bf16_f32 v236, v232, v235
    v_cvt_pk_bf16_f32 v235, v234, v233
    v_cvt_pk_bf16_f32 v234, v228, v229
    v_cvt_pk_bf16_f32 v233, v226, v227
    s_set_vgpr_msb 5
    v_cvt_pk_bf16_f32 v232, v68 /*v324*/, v69 /*v325*/
    v_cvt_pk_bf16_f32 v231, v66 /*v322*/, v67 /*v323*/
    s_set_vgpr_msb 0x500
    v_cvt_pk_bf16_f32 v230, v254, v1
    s_set_vgpr_msb 0xc1
    ds_load_tr16_b128 v[0:3] /*v[768:771]*/, v44 /*v300*/
    ds_load_tr16_b128 v[8:11] /*v[776:779]*/, v44 /*v300*/ offset:16
    ds_load_tr16_b128 v[16:19] /*v[784:787]*/, v44 /*v300*/ offset:32
    ds_load_tr16_b128 v[24:27] /*v[792:795]*/, v44 /*v300*/ offset:48
    ds_load_tr16_b128 v[120:123] /*v[888:891]*/, v44 /*v300*/ offset:368
    ds_load_tr16_b128 v[124:127] /*v[892:895]*/, v44 /*v300*/ offset:17008
    ds_load_tr16_b128 v[12:15] /*v[780:783]*/, v44 /*v300*/ offset:16656
    ds_load_tr16_b128 v[20:23] /*v[788:791]*/, v44 /*v300*/ offset:16672
    ds_load_tr16_b128 v[28:31] /*v[796:799]*/, v44 /*v300*/ offset:16688
    ds_load_tr16_b128 v[32:35] /*v[800:803]*/, v44 /*v300*/ offset:64
    ds_load_tr16_b128 v[36:39] /*v[804:807]*/, v44 /*v300*/ offset:16704
    s_set_vgpr_msb 0xc153
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[10:17] /*v[266:273]*/, v[40:47] /*v[808:815]*/, v[230:237], v[10:17] /*v[266:273]*/
    s_set_vgpr_msb 0x53c1
    ds_load_tr16_b128 v[116:119] /*v[884:887]*/, v44 /*v300*/ offset:16992
    ds_load_tr16_b128 v[136:139] /*v[904:907]*/, v44 /*v300*/ offset:528
    s_set_vgpr_msb 0xc141
    v_exp_f32_e32 v54 /*v310*/, v192 /*v448*/
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[48:51] /*v[816:819]*/, v44 /*v300*/ offset:96
    ds_load_tr16_b128 v[52:55] /*v[820:823]*/, v44 /*v300*/ offset:16736
    s_set_vgpr_msb 0xc141
    v_exp_f32_e32 v55 /*v311*/, v193 /*v449*/
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[56:59] /*v[824:827]*/, v44 /*v300*/ offset:112
    s_set_vgpr_msb 0xc153
    s_wait_dscnt 0x5
    v_wmma_f32_16x16x32_bf16 v[2:9] /*v[258:265]*/, v[32:39] /*v[800:807]*/, v[230:237], v[2:9] /*v[258:265]*/
    s_set_vgpr_msb 0x53c1
    ds_load_tr16_b128 v[140:143] /*v[908:911]*/, v44 /*v300*/ offset:17168
    ds_load_tr16_b128 v[144:147] /*v[912:915]*/, v44 /*v300*/ offset:544
    s_set_vgpr_msb 0xc141
    v_exp_f32_e32 v56 /*v312*/, v190 /*v446*/
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[60:63] /*v[828:831]*/, v44 /*v300*/ offset:16752
    ds_load_tr16_b128 v[64:67] /*v[832:835]*/, v44 /*v300*/ offset:256
    s_set_vgpr_msb 0xc141
    v_exp_f32_e32 v57 /*v313*/, v191 /*v447*/
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[68:71] /*v[836:839]*/, v44 /*v300*/ offset:16896
    s_set_vgpr_msb 0xc103
    v_wmma_f32_16x16x32_bf16 v[186:193], v[24:31] /*v[792:799]*/, v[230:237], v[186:193]
    s_set_vgpr_msb 0x3c1
    ds_load_tr16_b128 v[148:151] /*v[916:919]*/, v44 /*v300*/ offset:17184
    ds_load_tr16_b128 v[156:159] /*v[924:927]*/, v44 /*v300*/ offset:17200
    s_set_vgpr_msb 0xc141
    v_exp_f32_e32 v58 /*v314*/, v188 /*v444*/
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[72:75] /*v[840:843]*/, v44 /*v300*/ offset:272
    ds_load_tr16_b128 v[76:79] /*v[844:847]*/, v44 /*v300*/ offset:16912
    s_set_vgpr_msb 0xc141
    v_exp_f32_e32 v59 /*v315*/, v189 /*v445*/
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[80:83] /*v[848:851]*/, v44 /*v300*/ offset:288
    s_set_vgpr_msb 0xc103
    v_wmma_f32_16x16x32_bf16 v[178:185], v[16:23] /*v[784:791]*/, v[230:237], v[178:185]
    s_set_vgpr_msb 0x3c1
    ds_load_tr16_b128 v[84:87] /*v[852:855]*/, v44 /*v300*/ offset:16928
    s_set_vgpr_msb 0xc101
    v_exp_f32_e32 v254, v202 /*v458*/
    s_set_vgpr_msb 0x1c1
    ds_load_tr16_b128 v[152:155] /*v[920:923]*/, v44 /*v300*/ offset:560
    ds_load_tr16_b128 v[160:163] /*v[928:931]*/, v44 /*v300*/ offset:576
    ds_load_tr16_b128 v[88:91] /*v[856:859]*/, v44 /*v300*/ offset:304
    s_set_vgpr_msb 0xc105
    v_dual_add_f32 v249, v54 /*v310*/, v55 /*v311*/ :: v_dual_add_f32 v251, v56 /*v312*/, v57 /*v313*/
    s_set_vgpr_msb 0x503
    s_wait_dscnt 0x12
    v_wmma_f32_16x16x32_bf16 v[146:153], v[112:119] /*v[880:887]*/, v[230:237], v[146:153]
    s_set_vgpr_msb 0x3c1
    ds_load_tr16_b128 v[92:95] /*v[860:863]*/, v44 /*v300*/ offset:16944
    s_set_vgpr_msb 0xc141
    v_exp_f32_e32 v45 /*v301*/, v203 /*v459*/
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[96:99] /*v[864:867]*/, v44 /*v300*/ offset:320
    ds_load_tr16_b128 v[100:103] /*v[868:871]*/, v44 /*v300*/ offset:16960
    ds_load_tr16_b128 v[104:107] /*v[872:875]*/, v44 /*v300*/ offset:336
    s_set_vgpr_msb 0xc141
    v_exp_f32_e32 v46 /*v302*/, v200 /*v456*/
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[164:167] /*v[932:935]*/, v44 /*v300*/ offset:17216
    ds_load_tr16_b128 v[168:171] /*v[936:939]*/, v44 /*v300*/ offset:592
    s_set_vgpr_msb 0xc103
    v_wmma_f32_16x16x32_bf16 v[162:169], v[0:7] /*v[768:775]*/, v[230:237], v[162:169]
    s_set_vgpr_msb 0x3c1
    ds_load_tr16_b128 v[108:111] /*v[876:879]*/, v44 /*v300*/ offset:16976
    s_set_vgpr_msb 0xc141
    v_exp_f32_e32 v47 /*v303*/, v201 /*v457*/
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[128:131] /*v[896:899]*/, v44 /*v300*/ offset:512
    ds_load_tr16_b128 v[132:135] /*v[900:903]*/, v44 /*v300*/ offset:17152
    s_set_vgpr_msb 0xc141
    v_exp_f32_e32 v48 /*v304*/, v198 /*v454*/
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[172:175] /*v[940:943]*/, v44 /*v300*/ offset:17232
    ds_load_tr16_b128 v[176:179] /*v[944:947]*/, v44 /*v300*/ offset:608
    s_set_vgpr_msb 0xc103
    v_wmma_f32_16x16x32_bf16 v[154:161], v[120:127] /*v[888:895]*/, v[230:237], v[154:161]
    s_set_vgpr_msb 0x341
    v_exp_f32_e32 v49 /*v305*/, v199 /*v455*/
    v_exp_f32_e32 v50 /*v306*/, v196 /*v452*/
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[180:183] /*v[948:951]*/, v44 /*v300*/ offset:17248
    ds_load_tr16_b128 v[184:187] /*v[952:955]*/, v44 /*v300*/ offset:624
    s_set_vgpr_msb 0xc103
    v_wmma_f32_16x16x32_bf16 v[170:177], v[8:15] /*v[776:783]*/, v[230:237], v[170:177]
    s_set_vgpr_msb 0x341
    v_exp_f32_e32 v51 /*v307*/, v197 /*v453*/
    s_set_vgpr_msb 0x4104
    v_add_f32_e32 v239, v254, v45 /*v301*/
    s_set_vgpr_msb 0x405
    v_add_f32_e32 v241, v46 /*v302*/, v47 /*v303*/
    s_set_vgpr_msb 0x553
    s_wait_dscnt 0x1c
    v_wmma_f32_16x16x32_bf16 v[18:25] /*v[274:281]*/, v[48:55] /*v[816:823]*/, v[230:237], v[18:25] /*v[274:281]*/
    s_set_vgpr_msb 0x5305
    v_dual_add_f32 v243, v48 /*v304*/, v49 /*v305*/ :: v_dual_add_f32 v245, v50 /*v306*/, v51 /*v307*/
    s_set_vgpr_msb 0x500
    v_pk_add_f32 v[228:229], v[238:239], v[240:241]
    s_set_vgpr_msb 0x41
    v_exp_f32_e32 v52 /*v308*/, v194 /*v450*/
    s_set_vgpr_msb 0x41c1
    ds_load_tr16_b128 v[188:191] /*v[956:959]*/, v44 /*v300*/ offset:17264
    s_set_vgpr_msb 0xc100
    v_pk_add_f32 v[238:239], v[242:243], v[244:245]
    s_set_vgpr_msb 0x45
    v_add_f32_e32 v37 /*v293*/, v58 /*v314*/, v59 /*v315*/
    s_set_vgpr_msb 0x45c1
    ds_load_tr16_b128 v[192:195] /*v[960:963]*/, v44 /*v300*/ offset:768
    s_set_vgpr_msb 0xc153
    s_wait_dscnt 0x1a
    v_wmma_f32_16x16x32_bf16 v[26:33] /*v[282:289]*/, v[56:63] /*v[824:831]*/, v[230:237], v[26:33] /*v[282:289]*/
    s_set_vgpr_msb 0x5300
    v_pk_add_f32 v[228:229], v[228:229], v[238:239]
    s_set_vgpr_msb 5
    v_pk_add_f32 v[238:239], v[40:41] /*v[296:297]*/, v[38:39] /*v[294:295]*/
    s_set_vgpr_msb 0x540
    v_mov_b32_e32 v39 /*v295*/, v227
    s_set_vgpr_msb 0x4005
    v_add_f32_e32 v247, v52 /*v308*/, v53 /*v309*/
    s_set_vgpr_msb 0x503
    s_wait_dscnt 0x18
    v_wmma_f32_16x16x32_bf16 v[194:201], v[64:71] /*v[832:839]*/, v[230:237], v[194:201]
    s_set_vgpr_msb 0x304
    v_pk_add_f32 v[242:243], v[250:251], v[36:37] /*v[292:293]*/
    s_set_vgpr_msb 0x405
    v_pk_add_f32 v[226:227], v[42:43] /*v[298:299]*/, v[38:39] /*v[294:295]*/
    s_set_vgpr_msb 0x500
    v_pk_add_f32 v[240:241], v[246:247], v[248:249]
    v_pk_add_f32 v[226:227], v[238:239], v[226:227]
    s_set_vgpr_msb 3
    s_wait_dscnt 0x14
    v_wmma_f32_16x16x32_bf16 v[202:209], v[72:79] /*v[840:847]*/, v[230:237], v[202:209]
    s_set_vgpr_msb 0x300
    v_pk_add_f32 v[240:241], v[240:241], v[242:243]
    s_set_vgpr_msb 1
    v_add_f32_e32 v1, v35 /*v291*/, v226
    s_set_vgpr_msb 0x100
    v_pk_add_f32 v[228:229], v[228:229], v[240:241]
    s_set_vgpr_msb 3
    s_wait_dscnt 0x12
    v_wmma_f32_16x16x32_bf16 v[210:217], v[80:87] /*v[848:855]*/, v[230:237], v[210:217]
    s_set_vgpr_msb 0x300
    v_add_f32_e32 v1, v1, v227
    v_add_f32_e32 v1, v1, v228
    s_set_vgpr_msb 3
    s_wait_dscnt 0xe
    v_wmma_f32_16x16x32_bf16 v[218:225], v[88:95] /*v[856:863]*/, v[230:237], v[218:225]
    s_set_vgpr_msb 0x300
    v_add_f32_e32 v1, v1, v229
    v_permlane_xor_b32 v226, v1, 16, 32
    s_set_vgpr_msb 3
    s_wait_dscnt 0xc
    v_wmma_f32_16x16x32_bf16 v[130:137], v[96:103] /*v[864:871]*/, v[230:237], v[130:137]
    s_set_vgpr_msb 0x300
    v_add_f32_e32 v1, v1, v226
    s_set_vgpr_msb 1
    v_add_f32_e32 v1, v34 /*v290*/, v1
    s_set_vgpr_msb 0x103
    s_wait_dscnt 0x8
    v_wmma_f32_16x16x32_bf16 v[138:145], v[104:111] /*v[872:879]*/, v[230:237], v[138:145]
    s_wait_dscnt 0x6
    v_wmma_f32_16x16x32_bf16 v[98:105], v[128:135] /*v[896:903]*/, v[230:237], v[98:105]
    v_add_nc_u32_e32 v226, s63, v255
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[0:3] /*v[768:771]*/, v226
    ds_load_tr16_b128 v[4:7] /*v[772:775]*/, v226 offset:16640
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[106:113], v[136:143] /*v[904:911]*/, v[230:237], v[106:113]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[8:11] /*v[776:779]*/, v226 offset:16
    ds_load_tr16_b128 v[16:19] /*v[784:787]*/, v226 offset:32
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[114:121], v[144:151] /*v[912:919]*/, v[230:237], v[114:121]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[24:27] /*v[792:795]*/, v226 offset:48
    ds_load_tr16_b128 v[12:15] /*v[780:783]*/, v226 offset:16656
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[122:129], v[152:159] /*v[920:927]*/, v[230:237], v[122:129]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[20:23] /*v[788:791]*/, v226 offset:16672
    ds_load_tr16_b128 v[28:31] /*v[796:799]*/, v226 offset:16688
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[66:73], v[160:167] /*v[928:935]*/, v[230:237], v[66:73]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[32:35] /*v[800:803]*/, v226 offset:64
    ds_load_tr16_b128 v[36:39] /*v[804:807]*/, v226 offset:16704
    s_set_vgpr_msb 0xc003
    s_wait_dscnt 0xf
    v_wmma_f32_16x16x32_bf16 v[74:81], v[168:175] /*v[936:943]*/, v[230:237], v[74:81]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[40:43] /*v[808:811]*/, v226 offset:80
    ds_load_tr16_b128 v[44:47] /*v[812:815]*/, v226 offset:16720
    s_set_vgpr_msb 0xc003
    s_wait_dscnt 0xf
    v_wmma_f32_16x16x32_bf16 v[82:89], v[176:183] /*v[944:951]*/, v[230:237], v[82:89]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[48:51] /*v[816:819]*/, v226 offset:96
    ds_load_tr16_b128 v[52:55] /*v[820:823]*/, v226 offset:16736
    s_set_vgpr_msb 0xc003
    s_wait_dscnt 0xf
    v_wmma_f32_16x16x32_bf16 v[90:97], v[184:191] /*v[952:959]*/, v[230:237], v[90:97]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[56:59] /*v[824:827]*/, v226 offset:112
    ds_load_tr16_b128 v[60:63] /*v[828:831]*/, v226 offset:16752
    s_set_vgpr_msb 0xc003
    s_wait_dscnt 0x10
    v_wmma_f32_16x16x32_bf16 v[2:9], v[192:199] /*v[960:967]*/, v[230:237], v[2:9]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[64:67] /*v[832:835]*/, v226 offset:256
    ds_load_tr16_b128 v[68:71] /*v[836:839]*/, v226 offset:16896
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[10:17], v[200:207] /*v[968:975]*/, v[230:237], v[10:17]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[72:75] /*v[840:843]*/, v226 offset:272
    ds_load_tr16_b128 v[76:79] /*v[844:847]*/, v226 offset:16912
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[18:25], v[208:215] /*v[976:983]*/, v[230:237], v[18:25]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[80:83] /*v[848:851]*/, v226 offset:288
    ds_load_tr16_b128 v[84:87] /*v[852:855]*/, v226 offset:16928
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[26:33], v[216:223] /*v[984:991]*/, v[230:237], v[26:33]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[88:91] /*v[856:859]*/, v226 offset:304
    ds_load_tr16_b128 v[92:95] /*v[860:863]*/, v226 offset:16944
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[34:41], v[224:231] /*v[992:999]*/, v[230:237], v[34:41]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[96:99] /*v[864:867]*/, v226 offset:320
    ds_load_tr16_b128 v[100:103] /*v[868:871]*/, v226 offset:16960
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[42:49], v[232:239] /*v[1000:1007]*/, v[230:237], v[42:49]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[104:107] /*v[872:875]*/, v226 offset:336
    ds_load_tr16_b128 v[108:111] /*v[876:879]*/, v226 offset:16976
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[50:57], v[240:247] /*v[1008:1015]*/, v[230:237], v[50:57]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[112:115] /*v[880:883]*/, v226 offset:352
    ds_load_tr16_b128 v[116:119] /*v[884:887]*/, v226 offset:16992
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[58:65], v[248:255] /*v[1016:1023]*/, v[230:237], v[58:65]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[120:123] /*v[888:891]*/, v226 offset:368
    ds_load_tr16_b128 v[124:127] /*v[892:895]*/, v226 offset:17008
    ds_load_tr16_b128 v[132:135] /*v[900:903]*/, v226 offset:17152
    v_nop
    v_nop
    v_nop
    v_nop
    s_set_vgpr_msb 0xc005
    v_cvt_pk_bf16_f32 v235, v58 /*v314*/, v59 /*v315*/
    v_cvt_pk_bf16_f32 v234, v56 /*v312*/, v57 /*v313*/
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x5c0
    ds_load_tr16_b128 v[252:255] /*v[1020:1023]*/, v226 offset:17520
    s_set_vgpr_msb 0xc005
    v_cvt_pk_bf16_f32 v233, v54 /*v310*/, v55 /*v311*/
    v_cvt_pk_bf16_f32 v232, v52 /*v308*/, v53 /*v309*/
    s_set_vgpr_msb 0x5c0
    ds_load_tr16_b128 v[244:247] /*v[1012:1015]*/, v226 offset:17504
    ds_load_tr16_b128 v[248:251] /*v[1016:1019]*/, v226 offset:880
    s_set_vgpr_msb 0xc005
    v_cvt_pk_bf16_f32 v231, v50 /*v306*/, v51 /*v307*/
    v_cvt_pk_bf16_f32 v230, v48 /*v304*/, v49 /*v305*/
    s_set_vgpr_msb 0x5c0
    ds_load_tr16_b128 v[236:239] /*v[1004:1007]*/, v226 offset:17488
    ds_load_tr16_b128 v[240:243] /*v[1008:1011]*/, v226 offset:864
    s_set_vgpr_msb 0xc005
    v_cvt_pk_bf16_f32 v229, v46 /*v302*/, v47 /*v303*/
    s_set_vgpr_msb 0x504
    v_cvt_pk_bf16_f32 v228, v254, v45 /*v301*/
    s_set_vgpr_msb 0x4c0
    ds_load_tr16_b128 v[128:131] /*v[896:899]*/, v226 offset:512
    ds_load_tr16_b128 v[136:139] /*v[904:907]*/, v226 offset:528
    s_set_vgpr_msb 0xc003
    s_wait_dscnt 0x8
    v_wmma_f32_16x16x32_bf16 v[154:161], v[120:127] /*v[888:895]*/, v[228:235], v[154:161]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[144:147] /*v[912:915]*/, v226 offset:544
    ds_load_tr16_b128 v[152:155] /*v[920:923]*/, v226 offset:560
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[146:153], v[112:119] /*v[880:887]*/, v[228:235], v[146:153]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[140:143] /*v[908:911]*/, v226 offset:17168
    ds_load_tr16_b128 v[148:151] /*v[916:919]*/, v226 offset:17184
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[138:145], v[104:111] /*v[872:879]*/, v[228:235], v[138:145]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[156:159] /*v[924:927]*/, v226 offset:17200
    ds_load_tr16_b128 v[160:163] /*v[928:931]*/, v226 offset:576
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[130:137], v[96:103] /*v[864:871]*/, v[228:235], v[130:137]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[164:167] /*v[932:935]*/, v226 offset:17216
    ds_load_tr16_b128 v[168:171] /*v[936:939]*/, v226 offset:592
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[162:169], v[0:7] /*v[768:775]*/, v[228:235], v[162:169]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[172:175] /*v[940:943]*/, v226 offset:17232
    ds_load_tr16_b128 v[176:179] /*v[944:947]*/, v226 offset:608
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[170:177], v[8:15] /*v[776:783]*/, v[228:235], v[170:177]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[180:183] /*v[948:951]*/, v226 offset:17248
    ds_load_tr16_b128 v[184:187] /*v[952:955]*/, v226 offset:624
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[178:185], v[16:23] /*v[784:791]*/, v[228:235], v[178:185]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[188:191] /*v[956:959]*/, v226 offset:17264
    ds_load_tr16_b128 v[192:195] /*v[960:963]*/, v226 offset:768
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[186:193], v[24:31] /*v[792:799]*/, v[228:235], v[186:193]
    s_set_vgpr_msb 0x3c0
    ds_load_tr16_b128 v[196:199] /*v[964:967]*/, v226 offset:17408
    ds_load_tr16_b128 v[200:203] /*v[968:971]*/, v226 offset:784
    s_set_vgpr_msb 0xc053
    v_wmma_f32_16x16x32_bf16 v[2:9] /*v[258:265]*/, v[32:39] /*v[800:807]*/, v[228:235], v[2:9] /*v[258:265]*/
    s_set_vgpr_msb 0x53c0
    ds_load_tr16_b128 v[204:207] /*v[972:975]*/, v226 offset:17424
    ds_load_tr16_b128 v[208:211] /*v[976:979]*/, v226 offset:800
    s_set_vgpr_msb 0xc053
    v_wmma_f32_16x16x32_bf16 v[10:17] /*v[266:273]*/, v[40:47] /*v[808:815]*/, v[228:235], v[10:17] /*v[266:273]*/
    s_set_vgpr_msb 0x53c0
    ds_load_tr16_b128 v[212:215] /*v[980:983]*/, v226 offset:17440
    ds_load_tr16_b128 v[216:219] /*v[984:987]*/, v226 offset:816
    s_set_vgpr_msb 0xc053
    v_wmma_f32_16x16x32_bf16 v[18:25] /*v[274:281]*/, v[48:55] /*v[816:823]*/, v[228:235], v[18:25] /*v[274:281]*/
    s_set_vgpr_msb 0x53c0
    ds_load_tr16_b128 v[220:223] /*v[988:991]*/, v226 offset:17456
    ds_load_tr16_b128 v[224:227] /*v[992:995]*/, v226 offset:832
    s_set_vgpr_msb 0xc053
    v_wmma_f32_16x16x32_bf16 v[26:33] /*v[282:289]*/, v[56:63] /*v[824:831]*/, v[228:235], v[26:33] /*v[282:289]*/
    s_set_vgpr_msb 0x53c0
    ds_load_tr16_b128 v[228:231] /*v[996:999]*/, v226 offset:17472
    ds_load_tr16_b128 v[232:235] /*v[1000:1003]*/, v226 offset:848
    s_set_vgpr_msb 0xc003
    v_wmma_f32_16x16x32_bf16 v[194:201], v[64:71] /*v[832:839]*/, v[228:235], v[194:201]
    v_wmma_f32_16x16x32_bf16 v[202:209], v[72:79] /*v[840:847]*/, v[228:235], v[202:209]
    v_wmma_f32_16x16x32_bf16 v[210:217], v[80:87] /*v[848:855]*/, v[228:235], v[210:217]
    v_wmma_f32_16x16x32_bf16 v[218:225], v[88:95] /*v[856:863]*/, v[228:235], v[218:225]
    s_wait_dscnt 0x19
    v_wmma_f32_16x16x32_bf16 v[98:105], v[128:135] /*v[896:903]*/, v[228:235], v[98:105]
    s_wait_alu depctr_vm_vsrc(0)
    v_mul_f32_e32 v226, 0x3f317218, v252
    s_wait_dscnt 0x15
    v_wmma_f32_16x16x32_bf16 v[106:113], v[136:143] /*v[904:911]*/, v[228:235], v[106:113]
    s_wait_dscnt 0x14
    v_wmma_f32_16x16x32_bf16 v[114:121], v[144:151] /*v[912:919]*/, v[228:235], v[114:121]
    s_wait_dscnt 0x13
    v_wmma_f32_16x16x32_bf16 v[122:129], v[152:159] /*v[920:927]*/, v[228:235], v[122:129]
    s_wait_dscnt 0x11
    v_wmma_f32_16x16x32_bf16 v[66:73], v[160:167] /*v[928:935]*/, v[228:235], v[66:73]
    s_wait_dscnt 0xf
    v_wmma_f32_16x16x32_bf16 v[74:81], v[168:175] /*v[936:943]*/, v[228:235], v[74:81]
    s_wait_dscnt 0xd
    v_wmma_f32_16x16x32_bf16 v[82:89], v[176:183] /*v[944:951]*/, v[228:235], v[82:89]
    s_wait_dscnt 0xb
    v_wmma_f32_16x16x32_bf16 v[90:97], v[184:191] /*v[952:959]*/, v[228:235], v[90:97]
    s_wait_dscnt 0x9
    v_wmma_f32_16x16x32_bf16 v[2:9], v[192:199] /*v[960:967]*/, v[228:235], v[2:9]
    s_wait_dscnt 0x7
    v_wmma_f32_16x16x32_bf16 v[10:17], v[200:207] /*v[968:975]*/, v[228:235], v[10:17]
    s_wait_dscnt 0x5
    v_wmma_f32_16x16x32_bf16 v[18:25], v[208:215] /*v[976:983]*/, v[228:235], v[18:25]
    s_wait_dscnt 0x3
    v_wmma_f32_16x16x32_bf16 v[26:33], v[216:223] /*v[984:991]*/, v[228:235], v[26:33]
    s_wait_dscnt 0x1
    v_wmma_f32_16x16x32_bf16 v[34:41], v[224:231] /*v[992:999]*/, v[228:235], v[34:41]
    s_wait_dscnt 0x0
    v_wmma_f32_16x16x32_bf16 v[42:49], v[232:239] /*v[1000:1007]*/, v[228:235], v[42:49]
    v_wmma_f32_16x16x32_bf16 v[50:57], v[240:247] /*v[1008:1015]*/, v[228:235], v[50:57]
    v_wmma_f32_16x16x32_bf16 v[58:65], v[248:255] /*v[1016:1023]*/, v[228:235], v[58:65]
    s_set_vgpr_msb 0x300
.Lprimary_33756:
    s_wait_alu depctr_vm_vsrc(0)
    v_div_scale_f32 v227, null, v1, v1, 1.0
    v_and_b32_e32 v0, 31, v0
    v_nop
    v_nop
    v_div_scale_f32 v228, vcc_lo, 1.0, v1, 1.0
    s_set_vgpr_msb 4
    v_lshlrev_b32_e32 v229, 8, v1 /*v257*/
    s_set_vgpr_msb 0x400
    v_lshlrev_b32_e32 v231, 11, v253
    v_rcp_f32_e32 v230, v227
    v_add_nc_u32_e32 v232, s34, v0
    s_lshl_b32 s6, s82, 15
    v_cmp_lt_f32_e64 s0, 0, v1
    s_set_vgpr_msb 64
    v_or3_b32 v1 /*v257*/, s6, v231, v229
    s_ashr_i32 s79, s78, 31
    v_cmp_gt_i32_e64 s2, s94, v232
    s_mov_b32 s75, 0
    s_set_vgpr_msb 0x4000
    v_fma_f32 v232, -v227, v230, 1.0
    s_mul_u64 s[4:5], s[78:79], s[72:73]
    v_cmp_gt_u32_e64 s1, 16, v0
    s_ashr_i32 s95, s94, 31
    s_sub_co_i32 s3, s94, s92
    v_fmac_f32_e32 v230, v232, v230
    s_add_nc_u64 s[4:5], s[4:5], s[74:75]
    s_lshl_b32 s3, s3, 4
    s_mul_u64 s[4:5], s[4:5], s[94:95]
    s_mov_b32 s93, s75
    v_mul_f32_e32 v229, v228, v230
    s_and_b32 s74, s3, 0x1fffff0
    s_and_b32 s1, s1, s2
    s_add_nc_u64 s[2:3], s[4:5], s[92:93]
    s_lshl_b64 s[4:5], s[2:3], 11
    v_fma_f32 v231, -v227, v229, v228
    s_add_nc_u64 s[72:73], s[40:41], s[4:5]
    v_fmac_f32_e32 v229, v231, v230
    v_fma_f32 v227, -v227, v229, v228
    v_div_fmas_f32 v227, v227, v230, v229
    v_div_fixup_f32 v227, v227, v1, 1.0
    s_set_vgpr_msb 64
    v_cndmask_b32_e64 v34 /*v290*/, 0, v227, s0
    s_set_vgpr_msb 0x4004
    v_pk_mul_f32 v[2:3], v[2:3], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[4:5], v[4:5], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[6:7], v[6:7], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[8:9], v[8:9], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[10:11], v[10:11], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[12:13], v[12:13], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    s_wait_alu depctr_va_vdst(0)
    s_set_vgpr_msb 0x401
    buffer_store_b128 v[2:5], v1 /*v257*/, s[72:75], null offen offset:1536
    s_wait_xcnt 0x0
    s_wait_alu depctr_vm_vsrc(0)
    v_pk_mul_f32 v[2:3], v[34:35] /*v[290:291]*/, v[38:39] op_sel_hi:[0,1]
    v_pk_mul_f32 v[4:5], v[34:35] /*v[290:291]*/, v[40:41] op_sel_hi:[0,1]
    v_pk_mul_f32 v[14:15], v[34:35] /*v[290:291]*/, v[14:15] op_sel_hi:[0,1]
    v_pk_mul_f32 v[16:17], v[34:35] /*v[290:291]*/, v[16:17] op_sel_hi:[0,1]
    buffer_store_b128 v[6:9], v1 /*v257*/, s[72:75], null offen offset:1552
    s_wait_xcnt 0x0
    s_wait_alu depctr_vm_vsrc(0)
    v_pk_mul_f32 v[6:7], v[34:35] /*v[290:291]*/, v[42:43] op_sel_hi:[0,1]
    v_pk_mul_f32 v[8:9], v[34:35] /*v[290:291]*/, v[44:45] op_sel_hi:[0,1]
    s_wait_alu depctr_va_vdst(4)
    buffer_store_b128 v[2:5], v1 /*v257*/, s[72:75], null offen offset:1680
    s_wait_xcnt 0x0
    s_wait_alu depctr_vm_vsrc(0)
    v_pk_mul_f32 v[2:3], v[34:35] /*v[290:291]*/, v[54:55] op_sel_hi:[0,1]
    v_pk_mul_f32 v[4:5], v[34:35] /*v[290:291]*/, v[56:57] op_sel_hi:[0,1]
    v_pk_mul_f32 v[162:163], v[34:35] /*v[290:291]*/, v[162:163] op_sel_hi:[0,1]
    v_pk_mul_f32 v[164:165], v[34:35] /*v[290:291]*/, v[164:165] op_sel_hi:[0,1]
    v_pk_mul_f32 v[166:167], v[34:35] /*v[290:291]*/, v[166:167] op_sel_hi:[0,1]
    v_pk_mul_f32 v[168:169], v[34:35] /*v[290:291]*/, v[168:169] op_sel_hi:[0,1]
    v_pk_mul_f32 v[170:171], v[34:35] /*v[290:291]*/, v[170:171] op_sel_hi:[0,1]
    v_pk_mul_f32 v[172:173], v[34:35] /*v[290:291]*/, v[172:173] op_sel_hi:[0,1]
    v_pk_mul_f32 v[174:175], v[34:35] /*v[290:291]*/, v[174:175] op_sel_hi:[0,1]
    v_pk_mul_f32 v[176:177], v[34:35] /*v[290:291]*/, v[176:177] op_sel_hi:[0,1]
    v_pk_mul_f32 v[178:179], v[34:35] /*v[290:291]*/, v[178:179] op_sel_hi:[0,1]
    v_pk_mul_f32 v[180:181], v[34:35] /*v[290:291]*/, v[180:181] op_sel_hi:[0,1]
    v_pk_mul_f32 v[182:183], v[34:35] /*v[290:291]*/, v[182:183] op_sel_hi:[0,1]
    v_pk_mul_f32 v[184:185], v[34:35] /*v[290:291]*/, v[184:185] op_sel_hi:[0,1]
    v_pk_mul_f32 v[186:187], v[34:35] /*v[290:291]*/, v[186:187] op_sel_hi:[0,1]
    v_pk_mul_f32 v[188:189], v[34:35] /*v[290:291]*/, v[188:189] op_sel_hi:[0,1]
    v_pk_mul_f32 v[190:191], v[34:35] /*v[290:291]*/, v[190:191] op_sel_hi:[0,1]
    v_pk_mul_f32 v[192:193], v[34:35] /*v[290:291]*/, v[192:193] op_sel_hi:[0,1]
    s_set_vgpr_msb 0x105
    v_pk_mul_f32 v[228:229], v[2:3] /*v[258:259]*/, v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[230:231], v[4:5] /*v[260:261]*/, v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[232:233], v[6:7] /*v[262:263]*/, v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[234:235], v[8:9] /*v[264:265]*/, v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[236:237], v[10:11] /*v[266:267]*/, v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[238:239], v[12:13] /*v[268:269]*/, v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[240:241], v[14:15] /*v[270:271]*/, v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[242:243], v[16:17] /*v[272:273]*/, v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[244:245], v[18:19] /*v[274:275]*/, v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[246:247], v[20:21] /*v[276:277]*/, v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[248:249], v[22:23] /*v[278:279]*/, v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[250:251], v[24:25] /*v[280:281]*/, v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[252:253], v[26:27] /*v[282:283]*/, v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[254:255], v[28:29] /*v[284:285]*/, v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    s_set_vgpr_msb 0x545
    v_pk_mul_f32 v[2:3] /*v[258:259]*/, v[30:31] /*v[286:287]*/, v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[4:5] /*v[260:261]*/, v[32:33] /*v[288:289]*/, v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    s_set_vgpr_msb 0x4504
    v_pk_mul_f32 v[194:195], v[194:195], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[196:197], v[196:197], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[198:199], v[198:199], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[200:201], v[200:201], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[202:203], v[202:203], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[204:205], v[204:205], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[206:207], v[206:207], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[208:209], v[208:209], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[210:211], v[210:211], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[212:213], v[212:213], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[214:215], v[214:215], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[216:217], v[216:217], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[218:219], v[218:219], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[220:221], v[220:221], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[222:223], v[222:223], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[224:225], v[224:225], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[130:131], v[130:131], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[132:133], v[132:133], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[134:135], v[134:135], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[136:137], v[136:137], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[138:139], v[138:139], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[140:141], v[140:141], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[142:143], v[142:143], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[144:145], v[144:145], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[146:147], v[146:147], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[148:149], v[148:149], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[150:151], v[150:151], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[152:153], v[152:153], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[154:155], v[154:155], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[156:157], v[156:157], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[158:159], v[158:159], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[160:161], v[160:161], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[98:99], v[98:99], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[100:101], v[100:101], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[102:103], v[102:103], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[104:105], v[104:105], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[106:107], v[106:107], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[108:109], v[108:109], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[110:111], v[110:111], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[112:113], v[112:113], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[114:115], v[114:115], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[116:117], v[116:117], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[118:119], v[118:119], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[120:121], v[120:121], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[122:123], v[122:123], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[124:125], v[124:125], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[126:127], v[126:127], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[128:129], v[128:129], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[66:67], v[66:67], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[68:69], v[68:69], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[70:71], v[70:71], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[72:73], v[72:73], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[74:75], v[74:75], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[76:77], v[76:77], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[78:79], v[78:79], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[80:81], v[80:81], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[82:83], v[82:83], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[84:85], v[84:85], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[86:87], v[86:87], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[88:89], v[88:89], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[90:91], v[90:91], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[92:93], v[92:93], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[94:95], v[94:95], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[96:97], v[96:97], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[18:19], v[18:19], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[20:21], v[20:21], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[22:23], v[22:23], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[24:25], v[24:25], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[26:27], v[26:27], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[28:29], v[28:29], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[30:31], v[30:31], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[32:33], v[32:33], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[34:35], v[34:35], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    v_pk_mul_f32 v[36:37], v[36:37], v[34:35] /*v[290:291]*/ op_sel_hi:[1,0]
    s_set_vgpr_msb 0x401
    buffer_store_b128 v[10:13], v1 /*v257*/, s[72:75], null offen offset:1568
    s_wait_alu depctr_va_vdst(14)
    buffer_store_b128 v[14:17], v1 /*v257*/, s[72:75], null offen offset:1584
    s_wait_xcnt 0x1
    s_wait_alu depctr_vm_vsrc(1)
    v_pk_mul_f32 v[10:11], v[34:35] /*v[290:291]*/, v[46:47] op_sel_hi:[0,1]
    v_pk_mul_f32 v[12:13], v[34:35] /*v[290:291]*/, v[48:49] op_sel_hi:[0,1]
    s_wait_xcnt 0x0
    s_wait_alu depctr_vm_vsrc(0)
    v_pk_mul_f32 v[14:15], v[34:35] /*v[290:291]*/, v[50:51] op_sel_hi:[0,1]
    v_pk_mul_f32 v[16:17], v[34:35] /*v[290:291]*/, v[52:53] op_sel_hi:[0,1]
    buffer_store_b128 v[6:9], v1 /*v257*/, s[72:75], null offen offset:1696
    s_wait_xcnt 0x0
    s_wait_alu depctr_vm_vsrc(0)
    v_pk_mul_f32 v[6:7], v[34:35] /*v[290:291]*/, v[58:59] op_sel_hi:[0,1]
    v_pk_mul_f32 v[8:9], v[34:35] /*v[290:291]*/, v[60:61] op_sel_hi:[0,1]
    buffer_store_b128 v[2:5], v1 /*v257*/, s[72:75], null offen offset:1744
    s_wait_xcnt 0x0
    s_wait_alu depctr_vm_vsrc(0)
    v_pk_mul_f32 v[2:3], v[34:35] /*v[290:291]*/, v[62:63] op_sel_hi:[0,1]
    v_pk_mul_f32 v[4:5], v[34:35] /*v[290:291]*/, v[64:65] op_sel_hi:[0,1]
    s_clause 0x2f
    buffer_store_b128 v[162:165], v1 /*v257*/, s[72:75], null offen
    buffer_store_b128 v[166:169], v1 /*v257*/, s[72:75], null offen offset:16
    buffer_store_b128 v[170:173], v1 /*v257*/, s[72:75], null offen offset:32
    buffer_store_b128 v[174:177], v1 /*v257*/, s[72:75], null offen offset:48
    buffer_store_b128 v[178:181], v1 /*v257*/, s[72:75], null offen offset:64
    buffer_store_b128 v[182:185], v1 /*v257*/, s[72:75], null offen offset:80
    buffer_store_b128 v[186:189], v1 /*v257*/, s[72:75], null offen offset:96
    buffer_store_b128 v[190:193], v1 /*v257*/, s[72:75], null offen offset:112
    buffer_store_b128 v[228:231], v1 /*v257*/, s[72:75], null offen offset:128
    buffer_store_b128 v[232:235], v1 /*v257*/, s[72:75], null offen offset:144
    buffer_store_b128 v[236:239], v1 /*v257*/, s[72:75], null offen offset:160
    buffer_store_b128 v[240:243], v1 /*v257*/, s[72:75], null offen offset:176
    buffer_store_b128 v[244:247], v1 /*v257*/, s[72:75], null offen offset:192
    buffer_store_b128 v[248:251], v1 /*v257*/, s[72:75], null offen offset:208
    buffer_store_b128 v[252:255], v1 /*v257*/, s[72:75], null offen offset:224
    s_set_vgpr_msb 0x141
    buffer_store_b128 v[2:5] /*v[258:261]*/, v1 /*v257*/, s[72:75], null offen offset:240
    s_set_vgpr_msb 0x4101
    buffer_store_b128 v[194:197], v1 /*v257*/, s[72:75], null offen offset:512
    buffer_store_b128 v[198:201], v1 /*v257*/, s[72:75], null offen offset:528
    buffer_store_b128 v[202:205], v1 /*v257*/, s[72:75], null offen offset:544
    buffer_store_b128 v[206:209], v1 /*v257*/, s[72:75], null offen offset:560
    buffer_store_b128 v[210:213], v1 /*v257*/, s[72:75], null offen offset:576
    buffer_store_b128 v[214:217], v1 /*v257*/, s[72:75], null offen offset:592
    buffer_store_b128 v[218:221], v1 /*v257*/, s[72:75], null offen offset:608
    buffer_store_b128 v[222:225], v1 /*v257*/, s[72:75], null offen offset:624
    buffer_store_b128 v[130:133], v1 /*v257*/, s[72:75], null offen offset:640
    buffer_store_b128 v[134:137], v1 /*v257*/, s[72:75], null offen offset:656
    buffer_store_b128 v[138:141], v1 /*v257*/, s[72:75], null offen offset:672
    buffer_store_b128 v[142:145], v1 /*v257*/, s[72:75], null offen offset:688
    buffer_store_b128 v[146:149], v1 /*v257*/, s[72:75], null offen offset:704
    buffer_store_b128 v[150:153], v1 /*v257*/, s[72:75], null offen offset:720
    buffer_store_b128 v[154:157], v1 /*v257*/, s[72:75], null offen offset:736
    buffer_store_b128 v[158:161], v1 /*v257*/, s[72:75], null offen offset:752
    buffer_store_b128 v[98:101], v1 /*v257*/, s[72:75], null offen offset:1024
    buffer_store_b128 v[102:105], v1 /*v257*/, s[72:75], null offen offset:1040
    buffer_store_b128 v[106:109], v1 /*v257*/, s[72:75], null offen offset:1056
    buffer_store_b128 v[110:113], v1 /*v257*/, s[72:75], null offen offset:1072
    buffer_store_b128 v[114:117], v1 /*v257*/, s[72:75], null offen offset:1088
    buffer_store_b128 v[118:121], v1 /*v257*/, s[72:75], null offen offset:1104
    buffer_store_b128 v[122:125], v1 /*v257*/, s[72:75], null offen offset:1120
    buffer_store_b128 v[126:129], v1 /*v257*/, s[72:75], null offen offset:1136
    buffer_store_b128 v[66:69], v1 /*v257*/, s[72:75], null offen offset:1152
    buffer_store_b128 v[70:73], v1 /*v257*/, s[72:75], null offen offset:1168
    buffer_store_b128 v[74:77], v1 /*v257*/, s[72:75], null offen offset:1184
    buffer_store_b128 v[78:81], v1 /*v257*/, s[72:75], null offen offset:1200
    buffer_store_b128 v[82:85], v1 /*v257*/, s[72:75], null offen offset:1216
    buffer_store_b128 v[86:89], v1 /*v257*/, s[72:75], null offen offset:1232
    s_wait_alu depctr_va_vdst(14)
    s_clause 0x3
    buffer_store_b128 v[90:93], v1 /*v257*/, s[72:75], null offen offset:1248
    buffer_store_b128 v[94:97], v1 /*v257*/, s[72:75], null offen offset:1264
    buffer_store_b128 v[18:21], v1 /*v257*/, s[72:75], null offen offset:1600
    buffer_store_b128 v[22:25], v1 /*v257*/, s[72:75], null offen offset:1616
    s_wait_alu depctr_va_vdst(12)
    buffer_store_b128 v[26:29], v1 /*v257*/, s[72:75], null offen offset:1632
    s_wait_alu depctr_va_vdst(10)
    buffer_store_b128 v[30:33], v1 /*v257*/, s[72:75], null offen offset:1648
    s_wait_alu depctr_va_vdst(8)
    buffer_store_b128 v[34:37], v1 /*v257*/, s[72:75], null offen offset:1664
    s_wait_alu depctr_va_vdst(6)
    buffer_store_b128 v[10:13], v1 /*v257*/, s[72:75], null offen offset:1712
    s_wait_alu depctr_va_vdst(4)
    buffer_store_b128 v[14:17], v1 /*v257*/, s[72:75], null offen offset:1728
    s_wait_alu depctr_va_vdst(2)
    buffer_store_b128 v[6:9], v1 /*v257*/, s[72:75], null offen offset:1760
    s_wait_alu depctr_va_vdst(0)
    buffer_store_b128 v[2:5], v1 /*v257*/, s[72:75], null offen offset:1776
    s_wait_xcnt 0x0
    s_and_saveexec_b32 s4, s1
    s_set_vgpr_msb 0x100
    s_cbranch_execz .Lprimary_35996
    s_wait_alu depctr_vm_vsrc(0)
    v_dual_mov_b32 v3, 0 :: v_dual_add_nc_u32 v2, s65, v0
    v_cndmask_b32_e64 v0, 0xff7fffff, v226, s0
    v_add_nc_u64_e32 v[2:3], s[2:3], v[2:3]
    v_lshlrev_b64_e32 v[2:3], 2, v[2:3]
    v_add_nc_u64_e32 v[4:5], s[76:77], v[2:3]
    v_add_nc_u64_e32 v[2:3], s[42:43], v[2:3]
    s_wait_alu depctr_va_vdst(0)
    global_store_b32 v[2:3], v0, off
    global_store_b32 v[4:5], v1, off
.Lprimary_35996:
    s_wait_xcnt 0x0
    s_or_b32 exec_lo, exec_lo, s4
    s_wait_tensorcnt 0x0
    s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
    s_endpgm
.Lprimary_36016:
    s_set_vgpr_msb 1
    v_readlane_b32 s37, v0 /*v256*/, 7
    s_cmp_gt_i32 s36, 0
    s_cselect_b32 s16, s16, s37
    s_cmp_gt_i32 s36, 1
    s_cselect_b32 s17, s17, s37
    s_cmp_gt_i32 s36, 2
    s_cselect_b32 s18, s18, s37
    s_cmp_gt_i32 s36, 3
    s_cselect_b32 s19, s19, s37
    s_cmp_gt_i32 s36, 4
    s_cselect_b32 s20, s20, s37
    s_cmp_gt_i32 s36, 5
    s_cselect_b32 s21, s21, s37
    s_cmp_gt_i32 s36, 6
    s_cselect_b32 s22, s22, s37
    s_cmp_gt_i32 s36, 7
    s_cselect_b32 s23, s23, s37
    s_cmp_gt_i32 s36, 8
    s_cselect_b32 s24, s24, s37
    s_cmp_gt_i32 s36, 9
    s_cselect_b32 s25, s25, s37
    s_cmp_gt_i32 s36, 10
    s_cselect_b32 s26, s26, s37
    s_cmp_gt_i32 s36, 11
    s_cselect_b32 s27, s27, s37
    s_cmp_gt_i32 s36, 12
    s_cselect_b32 s28, s28, s37
    s_cmp_gt_i32 s36, 13
    s_cselect_b32 s29, s29, s37
    s_cmp_gt_i32 s36, 14
    s_cselect_b32 s30, s30, s37
    s_cmp_gt_i32 s36, 15
    s_cselect_b32 s31, s31, s37
    s_set_vgpr_msb 0x100
    s_branch .Lprimary_2544
.Lprimary_36164:
    s_cmp_lt_i32 s75, 1
    s_mov_b64 s[60:61], s[102:103]
    s_cselect_b32 s18, -1, 0
    s_xor_b32 s20, s16, -1
    s_mov_b64 s[16:17], s[86:87]
    s_or_b32 s18, s20, s18
    s_and_b32 vcc_lo, exec_lo, s18
    s_cbranch_vccnz .Lprimary_36288
    s_set_vgpr_msb 0x41
    v_readlane_b32 s20, v0 /*v256*/, 5
    v_readlane_b32 s21, v0 /*v256*/, 6
    s_mov_b32 s18, 0
    s_sub_co_u32 s18, s85, s18
    s_mov_b32 s102, s66
    s_mov_b32 s86, s20
    s_and_b32 s16, s21, 0x1ffffff
    s_max_i32 s101, s18, 0
    s_or_b32 s91, s16, 0x80000000
    s_mov_b64 s[16:17], s[20:21]
    s_mov_b32 s20, s85
    s_lshr_b32 s18, s101, 16
    v_writelane_b32 v0 /*v256*/, s20, 7
    s_mov_b64 s[60:61], s[102:103]
    s_or_b32 s59, s18, 0x2000000
    s_set_vgpr_msb 0x4100
.Lprimary_36288:
    s_set_vgpr_msb 1
    v_readlane_b32 s20, v0 /*v256*/, 7
    s_cmp_gt_i32 s19, 0
    s_mov_b32 s18, s86
    s_mov_b64 s[86:87], s[16:17]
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
    s_branch .Lprimary_2756
.Lprimary_36444:
    s_cmp_lt_i32 s75, 1
    s_mov_b64 s[16:17], s[60:61]
    s_cselect_b32 s22, -1, 0
    s_xor_b32 s21, s21, -1
    s_or_b32 s21, s21, s22
    s_and_b32 vcc_lo, exec_lo, s21
    s_cbranch_vccnz .Lprimary_36576
    s_set_vgpr_msb 0x41
    v_readlane_b32 s22, v0 /*v256*/, 5
    v_readlane_b32 s23, v0 /*v256*/, 6
    s_mov_b32 s16, 0
    s_sub_co_u32 s21, s85, s16
    s_mov_b32 s102, s66
    s_max_i32 s101, s21, 0
    s_and_b32 s17, s23, 0x1ffffff
    s_lshr_b32 s21, s101, 16
    s_or_b32 s91, s17, 0x80000000
    s_mov_b32 s17, s85
    s_mov_b32 s60, s66
    v_writelane_b32 v0 /*v256*/, s17, 7
    s_and_b32 s54, s103, 0xffff
    s_mov_b32 s18, s22
    s_mov_b64 s[86:87], s[22:23]
    s_mov_b64 s[16:17], s[102:103]
    s_or_b32 s59, s21, 0x2000000
    s_set_vgpr_msb 0x4100
.Lprimary_36576:
    s_set_vgpr_msb 1
    v_readlane_b32 s21, v0 /*v256*/, 7
    s_cmp_gt_i32 s19, 0
    s_mov_b32 s53, s60
    s_mov_b64 s[60:61], s[16:17]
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
    s_branch .Lprimary_3312
.Lprimary_36732:
    s_wait_alu depctr_vm_vsrc(0)
    v_lshrrev_b32_e32 v2, 1, v0
    s_set_vgpr_msb 1
    v_readlane_b32 s4, v0 /*v256*/, 4
    v_and_b32_e32 v2, 8, v2
    s_add_co_i32 s3, s4, 48
    s_or_b32 s1, s4, 16
    s_xor_b32 s2, s4, 32
    s_and_b32 s3, s3, 48
    v_sub_nc_u32_e32 v2, s64, v2
    v_xad_u32 v2, s0, -1, v2
    v_subrev_nc_u32_e32 v3, s4, v2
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
    s_set_vgpr_msb 0x100
    s_branch .Lprimary_5456
.Lprimary_37440:
    s_cmp_lt_i32 s75, 1
    s_cselect_b32 s3, -1, 0
    s_xor_b32 s2, s2, -1
    s_or_b32 s2, s3, s2
    s_and_b32 vcc_lo, exec_lo, s2
    s_cbranch_vccnz .Lprimary_37540
    s_set_vgpr_msb 0x41
    v_readlane_b32 s2, v0 /*v256*/, 8
    v_readlane_b32 s3, v0 /*v256*/, 9
    s_mov_b32 s102, s2
    v_readlane_b32 s2, v0 /*v256*/, 5
    v_readlane_b32 s3, v0 /*v256*/, 6
    s_mov_b64 s[60:61], s[102:103]
    s_mov_b64 s[86:87], s[2:3]
    s_mov_b32 s2, s85
    v_writelane_b32 v0 /*v256*/, s2, 7
    s_mov_b32 s2, 0
    s_sub_co_u32 s2, s85, s2
    s_max_i32 s101, s2, 0
    s_set_vgpr_msb 0x4100
.Lprimary_37540:
    s_set_vgpr_msb 1
    v_readlane_b32 s2, v0 /*v256*/, 7
    s_cmp_gt_i32 s1, 0
    s_cselect_b32 s36, s36, s2
    s_cmp_gt_i32 s1, 1
    s_cselect_b32 s37, s37, s2
    s_cmp_gt_i32 s1, 2
    s_cselect_b32 s38, s38, s2
    s_cmp_gt_i32 s1, 3
    s_cselect_b32 s39, s39, s2
    s_cmp_gt_i32 s1, 4
    s_cselect_b32 s40, s40, s2
    s_cmp_gt_i32 s1, 5
    s_cselect_b32 s41, s41, s2
    s_cmp_gt_i32 s1, 6
    s_cselect_b32 s42, s42, s2
    s_cmp_gt_i32 s1, 7
    s_cselect_b32 s43, s43, s2
    s_cmp_gt_i32 s1, 8
    s_cselect_b32 s44, s44, s2
    s_cmp_gt_i32 s1, 9
    s_cselect_b32 s45, s45, s2
    s_cmp_gt_i32 s1, 10
    s_cselect_b32 s46, s46, s2
    s_cmp_gt_i32 s1, 11
    s_cselect_b32 s47, s47, s2
    s_cmp_gt_i32 s1, 12
    s_cselect_b32 s48, s48, s2
    s_cmp_gt_i32 s1, 13
    s_cselect_b32 s49, s49, s2
    s_cmp_gt_i32 s1, 14
    s_cselect_b32 s50, s50, s2
    s_cmp_gt_i32 s1, 15
    s_cselect_b32 s51, s51, s2
    s_set_vgpr_msb 0x100
    s_branch .Lprimary_25332
.Lprimary_37688:
    v_nop
    v_nop
    v_nop
    v_nop
    v_lshrrev_b32_e32 v236, 1, v0
    s_set_vgpr_msb 1
    v_readlane_b32 s5, v0 /*v256*/, 4
    v_and_b32_e32 v236, 8, v236
    s_add_co_i32 s4, s5, 48
    s_or_b32 s2, s5, 16
    s_xor_b32 s3, s5, 32
    s_and_b32 s4, s4, 48
    v_sub_nc_u32_e32 v236, s0, v236
    v_xad_u32 v236, s1, -1, v236
    v_subrev_nc_u32_e32 v237, s5, v236
    v_subrev_nc_u32_e32 v238, s2, v236
    v_subrev_nc_u32_e32 v239, s3, v236
    v_subrev_nc_u32_e32 v236, s4, v236
    v_cmp_lt_i32_e32 vcc_lo, -1, v237
    v_cmp_lt_i32_e64 s0, 0, v237
    v_cmp_lt_i32_e64 s1, 1, v237
    v_cmp_lt_i32_e64 s2, 2, v237
    v_cmp_lt_i32_e64 s3, 3, v237
    v_cmp_lt_i32_e64 s4, 4, v237
    v_cmp_lt_i32_e64 s5, 5, v237
    v_cmp_lt_i32_e64 s6, 6, v237
    v_cmp_lt_i32_e64 s7, -1, v238
    v_cmp_lt_i32_e64 s8, 0, v238
    v_cmp_lt_i32_e64 s9, 1, v238
    v_cmp_lt_i32_e64 s10, 2, v238
    v_cmp_lt_i32_e64 s11, 3, v238
    v_cmp_lt_i32_e64 s12, 4, v238
    v_cmp_lt_i32_e64 s13, 5, v238
    v_cmp_lt_i32_e64 s14, 6, v238
    v_cmp_lt_i32_e64 s15, -1, v239
    v_cmp_lt_i32_e64 s16, 0, v239
    v_cmp_lt_i32_e64 s17, 1, v239
    v_cmp_lt_i32_e64 s18, 2, v239
    v_cmp_lt_i32_e64 s19, 3, v239
    v_cmp_lt_i32_e64 s20, 4, v239
    v_cmp_lt_i32_e64 s21, 5, v239
    v_cmp_lt_i32_e64 s22, 6, v239
    v_cmp_lt_i32_e64 s23, -1, v236
    v_cmp_lt_i32_e64 s24, 0, v236
    v_cmp_lt_i32_e64 s25, 1, v236
    v_cmp_lt_i32_e64 s26, 2, v236
    v_cmp_lt_i32_e64 s27, 3, v236
    v_cmp_lt_i32_e64 s28, 4, v236
    v_cmp_lt_i32_e64 s29, 5, v236
    v_cmp_lt_i32_e64 s30, 6, v236
    s_set_vgpr_msb 0x144
    v_cndmask_b32_e32 v36 /*v292*/, 0xff800000, v36 /*v292*/, vcc_lo
    v_cndmask_b32_e64 v37 /*v293*/, 0xff800000, v37 /*v293*/, s0
    v_cndmask_b32_e64 v38 /*v294*/, 0xff800000, v38 /*v294*/, s1
    v_cndmask_b32_e64 v39 /*v295*/, 0xff800000, v39 /*v295*/, s2
    v_cndmask_b32_e64 v40 /*v296*/, 0xff800000, v40 /*v296*/, s3
    v_cndmask_b32_e64 v41 /*v297*/, 0xff800000, v41 /*v297*/, s4
    v_cndmask_b32_e64 v42 /*v298*/, 0xff800000, v42 /*v298*/, s5
    v_cndmask_b32_e64 v43 /*v299*/, 0xff800000, v43 /*v299*/, s6
    v_cndmask_b32_e64 v44 /*v300*/, 0xff800000, v44 /*v300*/, s7
    v_cndmask_b32_e64 v45 /*v301*/, 0xff800000, v45 /*v301*/, s8
    v_cndmask_b32_e64 v46 /*v302*/, 0xff800000, v46 /*v302*/, s9
    v_cndmask_b32_e64 v47 /*v303*/, 0xff800000, v47 /*v303*/, s10
    v_cndmask_b32_e64 v48 /*v304*/, 0xff800000, v48 /*v304*/, s11
    v_cndmask_b32_e64 v49 /*v305*/, 0xff800000, v49 /*v305*/, s12
    v_cndmask_b32_e64 v50 /*v306*/, 0xff800000, v50 /*v306*/, s13
    v_cndmask_b32_e64 v51 /*v307*/, 0xff800000, v51 /*v307*/, s14
    v_cndmask_b32_e64 v52 /*v308*/, 0xff800000, v52 /*v308*/, s15
    v_cndmask_b32_e64 v53 /*v309*/, 0xff800000, v53 /*v309*/, s16
    v_cndmask_b32_e64 v54 /*v310*/, 0xff800000, v54 /*v310*/, s17
    v_cndmask_b32_e64 v55 /*v311*/, 0xff800000, v55 /*v311*/, s18
    v_cndmask_b32_e64 v56 /*v312*/, 0xff800000, v56 /*v312*/, s19
    v_cndmask_b32_e64 v57 /*v313*/, 0xff800000, v57 /*v313*/, s20
    v_cndmask_b32_e64 v58 /*v314*/, 0xff800000, v58 /*v314*/, s21
    v_cndmask_b32_e64 v59 /*v315*/, 0xff800000, v59 /*v315*/, s22
    v_cndmask_b32_e64 v182 /*v438*/, 0xff800000, v182 /*v438*/, s23
    v_cndmask_b32_e64 v183 /*v439*/, 0xff800000, v183 /*v439*/, s24
    v_cndmask_b32_e64 v184 /*v440*/, 0xff800000, v184 /*v440*/, s25
    v_cndmask_b32_e64 v185 /*v441*/, 0xff800000, v185 /*v441*/, s26
    v_cndmask_b32_e64 v186 /*v442*/, 0xff800000, v186 /*v442*/, s27
    v_cndmask_b32_e64 v187 /*v443*/, 0xff800000, v187 /*v443*/, s28
    v_cndmask_b32_e64 v188 /*v444*/, 0xff800000, v188 /*v444*/, s29
    v_cndmask_b32_e64 v189 /*v445*/, 0xff800000, v189 /*v445*/, s30
    s_set_vgpr_msb 0x4400
    s_branch .Lprimary_28288
.Lprimary_38412:
    v_nop
    v_nop
    v_nop
    v_nop
    v_dual_sub_f32 v227, v252, v1 :: v_dual_mov_b32 v226, v1
    v_exp_f32_e32 v228, v227
    v_nop
    s_set_vgpr_msb 0x41
    v_mul_f32_e32 v34 /*v290*/, v34 /*v290*/, v228
    s_set_vgpr_msb 0x4100
    v_pk_mul_f32 v[64:65], v[228:229], v[64:65] op_sel_hi:[0,1]
    v_pk_mul_f32 v[62:63], v[228:229], v[62:63] op_sel_hi:[0,1]
    v_pk_mul_f32 v[60:61], v[228:229], v[60:61] op_sel_hi:[0,1]
    v_pk_mul_f32 v[56:57], v[228:229], v[56:57] op_sel_hi:[0,1]
    v_pk_mul_f32 v[54:55], v[228:229], v[54:55] op_sel_hi:[0,1]
    v_pk_mul_f32 v[52:53], v[228:229], v[52:53] op_sel_hi:[0,1]
    v_pk_mul_f32 v[48:49], v[228:229], v[48:49] op_sel_hi:[0,1]
    v_pk_mul_f32 v[46:47], v[228:229], v[46:47] op_sel_hi:[0,1]
    v_pk_mul_f32 v[44:45], v[228:229], v[44:45] op_sel_hi:[0,1]
    v_pk_mul_f32 v[40:41], v[228:229], v[40:41] op_sel_hi:[0,1]
    v_pk_mul_f32 v[38:39], v[228:229], v[38:39] op_sel_hi:[0,1]
    v_pk_mul_f32 v[36:37], v[228:229], v[36:37] op_sel_hi:[0,1]
    v_pk_mul_f32 v[58:59], v[228:229], v[58:59] op_sel_hi:[0,1]
    v_pk_mul_f32 v[50:51], v[228:229], v[50:51] op_sel_hi:[0,1]
    v_pk_mul_f32 v[42:43], v[228:229], v[42:43] op_sel_hi:[0,1]
    v_pk_mul_f32 v[34:35], v[228:229], v[34:35] op_sel_hi:[0,1]
    v_pk_mul_f32 v[32:33], v[228:229], v[32:33] op_sel_hi:[0,1]
    v_pk_mul_f32 v[30:31], v[228:229], v[30:31] op_sel_hi:[0,1]
    v_pk_mul_f32 v[28:29], v[228:229], v[28:29] op_sel_hi:[0,1]
    v_pk_mul_f32 v[24:25], v[228:229], v[24:25] op_sel_hi:[0,1]
    v_pk_mul_f32 v[22:23], v[228:229], v[22:23] op_sel_hi:[0,1]
    v_pk_mul_f32 v[20:21], v[228:229], v[20:21] op_sel_hi:[0,1]
    v_pk_mul_f32 v[16:17], v[228:229], v[16:17] op_sel_hi:[0,1]
    v_pk_mul_f32 v[14:15], v[228:229], v[14:15] op_sel_hi:[0,1]
    v_pk_mul_f32 v[12:13], v[228:229], v[12:13] op_sel_hi:[0,1]
    v_pk_mul_f32 v[8:9], v[228:229], v[8:9] op_sel_hi:[0,1]
    v_pk_mul_f32 v[6:7], v[228:229], v[6:7] op_sel_hi:[0,1]
    v_pk_mul_f32 v[4:5], v[228:229], v[4:5] op_sel_hi:[0,1]
    v_pk_mul_f32 v[26:27], v[228:229], v[26:27] op_sel_hi:[0,1]
    v_pk_mul_f32 v[18:19], v[228:229], v[18:19] op_sel_hi:[0,1]
    v_pk_mul_f32 v[10:11], v[228:229], v[10:11] op_sel_hi:[0,1]
    v_pk_mul_f32 v[2:3], v[228:229], v[2:3] op_sel_hi:[0,1]
    v_pk_mul_f32 v[96:97], v[228:229], v[96:97] op_sel_hi:[0,1]
    v_pk_mul_f32 v[94:95], v[228:229], v[94:95] op_sel_hi:[0,1]
    v_pk_mul_f32 v[92:93], v[228:229], v[92:93] op_sel_hi:[0,1]
    v_pk_mul_f32 v[88:89], v[228:229], v[88:89] op_sel_hi:[0,1]
    v_pk_mul_f32 v[86:87], v[228:229], v[86:87] op_sel_hi:[0,1]
    v_pk_mul_f32 v[84:85], v[228:229], v[84:85] op_sel_hi:[0,1]
    v_pk_mul_f32 v[80:81], v[228:229], v[80:81] op_sel_hi:[0,1]
    v_pk_mul_f32 v[78:79], v[228:229], v[78:79] op_sel_hi:[0,1]
    v_pk_mul_f32 v[76:77], v[228:229], v[76:77] op_sel_hi:[0,1]
    v_pk_mul_f32 v[72:73], v[228:229], v[72:73] op_sel_hi:[0,1]
    v_pk_mul_f32 v[70:71], v[228:229], v[70:71] op_sel_hi:[0,1]
    v_pk_mul_f32 v[68:69], v[228:229], v[68:69] op_sel_hi:[0,1]
    v_pk_mul_f32 v[90:91], v[228:229], v[90:91] op_sel_hi:[0,1]
    v_pk_mul_f32 v[82:83], v[228:229], v[82:83] op_sel_hi:[0,1]
    v_pk_mul_f32 v[74:75], v[228:229], v[74:75] op_sel_hi:[0,1]
    v_pk_mul_f32 v[66:67], v[228:229], v[66:67] op_sel_hi:[0,1]
    v_pk_mul_f32 v[128:129], v[228:229], v[128:129] op_sel_hi:[0,1]
    v_pk_mul_f32 v[126:127], v[228:229], v[126:127] op_sel_hi:[0,1]
    v_pk_mul_f32 v[124:125], v[228:229], v[124:125] op_sel_hi:[0,1]
    v_pk_mul_f32 v[120:121], v[228:229], v[120:121] op_sel_hi:[0,1]
    v_pk_mul_f32 v[118:119], v[228:229], v[118:119] op_sel_hi:[0,1]
    v_pk_mul_f32 v[116:117], v[228:229], v[116:117] op_sel_hi:[0,1]
    v_pk_mul_f32 v[112:113], v[228:229], v[112:113] op_sel_hi:[0,1]
    v_pk_mul_f32 v[110:111], v[228:229], v[110:111] op_sel_hi:[0,1]
    v_pk_mul_f32 v[108:109], v[228:229], v[108:109] op_sel_hi:[0,1]
    v_pk_mul_f32 v[104:105], v[228:229], v[104:105] op_sel_hi:[0,1]
    v_pk_mul_f32 v[102:103], v[228:229], v[102:103] op_sel_hi:[0,1]
    v_pk_mul_f32 v[100:101], v[228:229], v[100:101] op_sel_hi:[0,1]
    v_pk_mul_f32 v[122:123], v[228:229], v[122:123] op_sel_hi:[0,1]
    v_pk_mul_f32 v[114:115], v[228:229], v[114:115] op_sel_hi:[0,1]
    v_pk_mul_f32 v[106:107], v[228:229], v[106:107] op_sel_hi:[0,1]
    v_pk_mul_f32 v[98:99], v[228:229], v[98:99] op_sel_hi:[0,1]
    v_pk_mul_f32 v[160:161], v[228:229], v[160:161] op_sel_hi:[0,1]
    v_pk_mul_f32 v[158:159], v[228:229], v[158:159] op_sel_hi:[0,1]
    v_pk_mul_f32 v[156:157], v[228:229], v[156:157] op_sel_hi:[0,1]
    v_pk_mul_f32 v[152:153], v[228:229], v[152:153] op_sel_hi:[0,1]
    v_pk_mul_f32 v[150:151], v[228:229], v[150:151] op_sel_hi:[0,1]
    v_pk_mul_f32 v[148:149], v[228:229], v[148:149] op_sel_hi:[0,1]
    v_pk_mul_f32 v[144:145], v[228:229], v[144:145] op_sel_hi:[0,1]
    v_pk_mul_f32 v[142:143], v[228:229], v[142:143] op_sel_hi:[0,1]
    v_pk_mul_f32 v[140:141], v[228:229], v[140:141] op_sel_hi:[0,1]
    v_pk_mul_f32 v[136:137], v[228:229], v[136:137] op_sel_hi:[0,1]
    v_pk_mul_f32 v[134:135], v[228:229], v[134:135] op_sel_hi:[0,1]
    v_pk_mul_f32 v[132:133], v[228:229], v[132:133] op_sel_hi:[0,1]
    v_pk_mul_f32 v[154:155], v[228:229], v[154:155] op_sel_hi:[0,1]
    v_pk_mul_f32 v[146:147], v[228:229], v[146:147] op_sel_hi:[0,1]
    v_pk_mul_f32 v[138:139], v[228:229], v[138:139] op_sel_hi:[0,1]
    v_pk_mul_f32 v[130:131], v[228:229], v[130:131] op_sel_hi:[0,1]
    v_pk_mul_f32 v[224:225], v[228:229], v[224:225] op_sel_hi:[0,1]
    v_pk_mul_f32 v[222:223], v[228:229], v[222:223] op_sel_hi:[0,1]
    v_pk_mul_f32 v[220:221], v[228:229], v[220:221] op_sel_hi:[0,1]
    v_pk_mul_f32 v[216:217], v[228:229], v[216:217] op_sel_hi:[0,1]
    v_pk_mul_f32 v[214:215], v[228:229], v[214:215] op_sel_hi:[0,1]
    v_pk_mul_f32 v[212:213], v[228:229], v[212:213] op_sel_hi:[0,1]
    v_pk_mul_f32 v[208:209], v[228:229], v[208:209] op_sel_hi:[0,1]
    v_pk_mul_f32 v[206:207], v[228:229], v[206:207] op_sel_hi:[0,1]
    v_pk_mul_f32 v[204:205], v[228:229], v[204:205] op_sel_hi:[0,1]
    v_pk_mul_f32 v[200:201], v[228:229], v[200:201] op_sel_hi:[0,1]
    v_pk_mul_f32 v[198:199], v[228:229], v[198:199] op_sel_hi:[0,1]
    v_pk_mul_f32 v[196:197], v[228:229], v[196:197] op_sel_hi:[0,1]
    v_pk_mul_f32 v[218:219], v[228:229], v[218:219] op_sel_hi:[0,1]
    v_pk_mul_f32 v[210:211], v[228:229], v[210:211] op_sel_hi:[0,1]
    v_pk_mul_f32 v[202:203], v[228:229], v[202:203] op_sel_hi:[0,1]
    v_pk_mul_f32 v[194:195], v[228:229], v[194:195] op_sel_hi:[0,1]
    s_set_vgpr_msb 0x44
    v_pk_mul_f32 v[32:33] /*v[288:289]*/, v[228:229], v[32:33] /*v[288:289]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[30:31] /*v[286:287]*/, v[228:229], v[30:31] /*v[286:287]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[28:29] /*v[284:285]*/, v[228:229], v[28:29] /*v[284:285]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[24:25] /*v[280:281]*/, v[228:229], v[24:25] /*v[280:281]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[22:23] /*v[278:279]*/, v[228:229], v[22:23] /*v[278:279]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[20:21] /*v[276:277]*/, v[228:229], v[20:21] /*v[276:277]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[16:17] /*v[272:273]*/, v[228:229], v[16:17] /*v[272:273]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[14:15] /*v[270:271]*/, v[228:229], v[14:15] /*v[270:271]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[12:13] /*v[268:269]*/, v[228:229], v[12:13] /*v[268:269]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[8:9] /*v[264:265]*/, v[228:229], v[8:9] /*v[264:265]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[6:7] /*v[262:263]*/, v[228:229], v[6:7] /*v[262:263]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[4:5] /*v[260:261]*/, v[228:229], v[4:5] /*v[260:261]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[26:27] /*v[282:283]*/, v[228:229], v[26:27] /*v[282:283]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[18:19] /*v[274:275]*/, v[228:229], v[18:19] /*v[274:275]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[10:11] /*v[266:267]*/, v[228:229], v[10:11] /*v[266:267]*/ op_sel_hi:[0,1]
    v_pk_mul_f32 v[2:3] /*v[258:259]*/, v[228:229], v[2:3] /*v[258:259]*/ op_sel_hi:[0,1]
    s_set_vgpr_msb 0x4400
    v_pk_mul_f32 v[192:193], v[228:229], v[192:193] op_sel_hi:[0,1]
    v_pk_mul_f32 v[190:191], v[228:229], v[190:191] op_sel_hi:[0,1]
    v_pk_mul_f32 v[188:189], v[228:229], v[188:189] op_sel_hi:[0,1]
    v_pk_mul_f32 v[184:185], v[228:229], v[184:185] op_sel_hi:[0,1]
    v_pk_mul_f32 v[182:183], v[228:229], v[182:183] op_sel_hi:[0,1]
    v_pk_mul_f32 v[180:181], v[228:229], v[180:181] op_sel_hi:[0,1]
    v_pk_mul_f32 v[176:177], v[228:229], v[176:177] op_sel_hi:[0,1]
    v_pk_mul_f32 v[174:175], v[228:229], v[174:175] op_sel_hi:[0,1]
    v_pk_mul_f32 v[172:173], v[228:229], v[172:173] op_sel_hi:[0,1]
    v_pk_mul_f32 v[168:169], v[228:229], v[168:169] op_sel_hi:[0,1]
    v_pk_mul_f32 v[166:167], v[228:229], v[166:167] op_sel_hi:[0,1]
    v_pk_mul_f32 v[164:165], v[228:229], v[164:165] op_sel_hi:[0,1]
    v_pk_mul_f32 v[186:187], v[228:229], v[186:187] op_sel_hi:[0,1]
    v_pk_mul_f32 v[178:179], v[228:229], v[178:179] op_sel_hi:[0,1]
    v_pk_mul_f32 v[170:171], v[228:229], v[170:171] op_sel_hi:[0,1]
    v_pk_mul_f32 v[162:163], v[228:229], v[162:163] op_sel_hi:[0,1]
    s_branch .Lprimary_30540
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
    s_nop 0
"""
