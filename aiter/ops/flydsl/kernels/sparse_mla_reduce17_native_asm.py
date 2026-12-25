# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Complete historical raw17 schedules, rebuilt as FlyDSL mnemonic source.

The compiler provides the equal 28-byte entry prefix. The schedules below
contain every remaining native instruction, including the complete CFG.
No original code object is imported, linked, loaded, or called.
"""

ASM_BY_SPLITS = {
    5: """s_mov_b64 s[24:25], s[2:3]
s_bfe_u32 s2, ttmp6, 0x40014
s_mov_b64 s[0:1], s[6:7]
s_lshr_b32 s6, ttmp7, 16
s_add_co_i32 s2, s2, 1
s_bfe_u32 s7, ttmp6, 0x40010
s_mul_i32 s2, s6, s2
s_bfe_u32 s3, ttmp6, 0x40008
s_and_b32 s15, ttmp7, 0xffff
s_add_co_i32 s7, s7, 1
s_bfe_u32 s23, ttmp6, 0x4000c
v_dual_mov_b32 v1, 0 :: v_dual_bitop2_b32 v3, 31, v0 bitop3:0x40
s_add_co_i32 s2, s3, s2
s_mul_i32 s3, s15, s7
s_bfe_u32 s7, ttmp6, 0x40004
s_add_co_i32 s23, s23, 1
s_add_co_i32 s7, s7, s3
s_and_b32 s3, ttmp6, 15
s_mul_i32 s23, ttmp9, s23
s_getreg_b32 s26, hwreg(HW_REG_IB_STS2, 6, 4)
s_add_co_i32 s23, s3, s23
v_cmp_gt_u32_e32 vcc_lo, 5, v3
v_mov_b32_e32 v2, 0xff800000
s_cmp_eq_u32 s26, 0
s_mov_b32 s3, 0
s_cselect_b32 s23, ttmp9, s23
s_cselect_b32 s15, s15, s7
s_cselect_b32 s26, s6, s2
s_and_saveexec_b32 s27, vcc_lo
s_cbranch_execz 23
v_mul_lo_u32 v1, s18, v3
s_mul_i32 s2, s16, s23
s_mul_i32 s17, s17, s15
s_add_co_i32 s2, s2, s26
s_or_b32 s5, s5, 0xfe000000
s_add_co_i32 s6, s2, s17
s_mov_b32 s2, 0x1ffffff
s_mov_b32 s7, s3
v_add_lshl_u32 v3, s6, v1, 2
s_mov_b32 s6, s2
s_or_b64 s[0:1], s[0:1], 0xfe00000000000000
buffer_load_b32 v1, v3, s[4:7], null offen
buffer_load_b32 v2, v3, s[0:3], null offen
s_wait_xcnt 0x0
s_or_b32 exec_lo, exec_lo, s27
s_wait_loadcnt 0x0
ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,4)
v_cmp_lt_f32_e64 s1, 0xff7fffff, v2
s_and_b32 vcc_lo, vcc_lo, s1
s_cmp_lg_u64 s[10:11], 0
s_cselect_b32 s1, -1, 0
s_wait_dscnt 0x0
v_max_num_f32_e32 v3, v2, v3
ds_swizzle_b32 v4, v3 offset:swizzle(SWAP,2)
s_wait_dscnt 0x0
v_max_num_f32_e32 v3, v3, v4
ds_swizzle_b32 v4, v3 offset:swizzle(SWAP,1)
s_wait_dscnt 0x0
v_max_num_f32_e32 v3, v3, v4
s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
v_cmp_lt_f32_e64 s0, 0xff7fffff, v3
v_cndmask_b32_e64 v3, 0, v3, s0
s_and_b32 s1, s1, s0
s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
v_sub_f32_e32 v4, v2, v3
v_mul_f32_e32 v4, 0x3fb8aa3b, v4
s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_exp_f32_e32 v4, v4
v_nop
v_mul_f32_e32 v1, v4, v1
s_delay_alu instid0(VALU_DEP_1)
v_cndmask_b32_e32 v1, 0, v1, vcc_lo
ds_swizzle_b32 v2, v1 offset:swizzle(SWAP,4)
s_wait_dscnt 0x0
v_add_f32_e32 v2, v1, v2
ds_swizzle_b32 v4, v2 offset:swizzle(SWAP,2)
s_wait_dscnt 0x0
v_add_f32_e32 v2, v2, v4
ds_swizzle_b32 v4, v2 offset:swizzle(SWAP,1)
s_wait_dscnt 0x0
v_add_f32_e32 v2, v2, v4
s_and_saveexec_b32 s0, s1
s_cbranch_execz 11
s_load_b32 s1, s[10:11], s15 offset:0x0 scale_offset
s_wait_kmcnt 0x0
v_sub_f32_e32 v3, s1, v3
s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
v_mul_f32_e32 v3, 0x3fb8aa3b, v3
v_exp_f32_e32 v3, v3
v_nop
s_delay_alu instid0(TRANS32_DEP_1)
v_add_f32_e32 v2, v3, v2
s_or_b32 exec_lo, exec_lo, s0
s_mul_i32 s20, s20, s15
s_mul_i32 s0, s22, s26
s_mul_i32 s19, s19, s23
s_add_co_i32 s0, s0, s20
s_mov_b32 s2, 0x1ffffff
v_add3_u32 v3, s0, s19, v0
s_or_b64 s[0:1], s[8:9], 0xfe00000000000000
s_lshl_b32 s4, s21, 3
s_lshl_b32 s5, s21, 1
v_cmp_lt_f32_e32 vcc_lo, 0, v2
v_dual_lshlrev_b32 v4, 2, v3 :: v_dual_add_nc_u32 v3, s21, v3
s_mul_i32 s13, s13, s26
s_mul_i32 s12, s12, s23
s_or_b32 s25, s25, 0xfe000000
buffer_load_b32 v5, v4, s[0:3], null offen
s_wait_xcnt 0x0
v_dual_lshlrev_b32 v6, 2, v3 :: v_dual_add_nc_u32 v4, s4, v4
v_add_lshl_u32 v3, v3, s5, 2
s_clause 0x2
buffer_load_b32 v7, v4, s[0:3], null offen
buffer_load_b32 v8, v3, s[0:3], null offen
buffer_load_b32 v6, v6, s[0:3], null offen
s_wait_xcnt 0x1
v_dual_cndmask_b32 v2, 1.0, v2 :: v_dual_add_nc_u32 v3, s4, v4
s_mov_b32 s26, s2
s_mov_b32 s27, s3
buffer_load_b32 v3, v3, s[0:3], null offen
v_rcp_f32_e32 v2, v2
v_nop
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)
v_mul_f32_e32 v1, v2, v1
s_wait_xcnt 0x0
v_readlane_b32 s0, v1, 0
v_readlane_b32 s1, v1, 1
s_wait_loadcnt 0x4
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_1)
v_mul_f32_e32 v2, s0, v5
s_wait_loadcnt 0x1
v_fmac_f32_e32 v2, s1, v6
v_readlane_b32 s0, v1, 2
v_readlane_b32 s1, v1, 3
v_readlane_b32 s4, v1, 4
s_delay_alu instid0(VALU_DEP_3) | instskip(SKIP_1) | instid1(SALU_CYCLE_1)
v_fmac_f32_e32 v2, s0, v7
s_mul_i32 s0, s14, s15
s_add_co_i32 s0, s0, s13
s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(SALU_CYCLE_1)
v_fmac_f32_e32 v2, s1, v8
s_add_co_i32 s0, s0, s12
v_add_lshl_u32 v0, s0, v0, 1
s_wait_loadcnt 0x0
s_delay_alu instid0(VALU_DEP_2)
v_fma_mixlo_bf16 v1, v3, s4, v2
buffer_store_b16 v1, v0, s[24:27], null offen
s_endpgm
""",
    8: """s_mov_b64 s[24:25], s[2:3]
s_bfe_u32 s2, ttmp6, 0x40014
s_mov_b64 s[0:1], s[6:7]
s_lshr_b32 s6, ttmp7, 16
s_add_co_i32 s2, s2, 1
s_bfe_u32 s7, ttmp6, 0x40010
s_mul_i32 s2, s6, s2
s_bfe_u32 s3, ttmp6, 0x40008
s_and_b32 s15, ttmp7, 0xffff
s_add_co_i32 s7, s7, 1
s_bfe_u32 s23, ttmp6, 0x4000c
v_dual_mov_b32 v1, 0 :: v_dual_bitop2_b32 v3, 31, v0 bitop3:0x40
s_add_co_i32 s2, s3, s2
s_mul_i32 s3, s15, s7
s_bfe_u32 s7, ttmp6, 0x40004
s_add_co_i32 s23, s23, 1
s_add_co_i32 s7, s7, s3
s_and_b32 s3, ttmp6, 15
s_mul_i32 s23, ttmp9, s23
s_getreg_b32 s26, hwreg(HW_REG_IB_STS2, 6, 4)
s_add_co_i32 s23, s3, s23
v_cmp_gt_u32_e32 vcc_lo, 8, v3
v_mov_b32_e32 v2, 0xff800000
s_cmp_eq_u32 s26, 0
s_mov_b32 s3, 0
s_cselect_b32 s23, ttmp9, s23
s_cselect_b32 s15, s15, s7
s_cselect_b32 s26, s6, s2
s_and_saveexec_b32 s27, vcc_lo
s_cbranch_execz 23
v_mul_lo_u32 v1, s18, v3
s_mul_i32 s2, s16, s23
s_mul_i32 s17, s17, s15
s_add_co_i32 s2, s2, s26
s_or_b32 s5, s5, 0xfe000000
s_add_co_i32 s6, s2, s17
s_mov_b32 s2, 0x1ffffff
s_mov_b32 s7, s3
v_add_lshl_u32 v3, s6, v1, 2
s_mov_b32 s6, s2
s_or_b64 s[0:1], s[0:1], 0xfe00000000000000
buffer_load_b32 v1, v3, s[4:7], null offen
buffer_load_b32 v2, v3, s[0:3], null offen
s_wait_xcnt 0x0
s_or_b32 exec_lo, exec_lo, s27
s_wait_loadcnt 0x0
ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,4)
v_cmp_lt_f32_e64 s1, 0xff7fffff, v2
s_and_b32 vcc_lo, vcc_lo, s1
s_cmp_lg_u64 s[10:11], 0
s_cselect_b32 s1, -1, 0
s_wait_dscnt 0x0
v_max_num_f32_e32 v3, v2, v3
ds_swizzle_b32 v4, v3 offset:swizzle(SWAP,2)
s_wait_dscnt 0x0
v_max_num_f32_e32 v3, v3, v4
ds_swizzle_b32 v4, v3 offset:swizzle(SWAP,1)
s_wait_dscnt 0x0
v_max_num_f32_e32 v3, v3, v4
s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
v_cmp_lt_f32_e64 s0, 0xff7fffff, v3
v_cndmask_b32_e64 v3, 0, v3, s0
s_and_b32 s1, s1, s0
s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
v_sub_f32_e32 v4, v2, v3
v_mul_f32_e32 v4, 0x3fb8aa3b, v4
s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_exp_f32_e32 v4, v4
v_nop
v_mul_f32_e32 v1, v4, v1
s_delay_alu instid0(VALU_DEP_1)
v_cndmask_b32_e32 v1, 0, v1, vcc_lo
ds_swizzle_b32 v2, v1 offset:swizzle(SWAP,4)
s_wait_dscnt 0x0
v_add_f32_e32 v2, v1, v2
ds_swizzle_b32 v4, v2 offset:swizzle(SWAP,2)
s_wait_dscnt 0x0
v_add_f32_e32 v2, v2, v4
ds_swizzle_b32 v4, v2 offset:swizzle(SWAP,1)
s_wait_dscnt 0x0
v_add_f32_e32 v2, v2, v4
s_and_saveexec_b32 s0, s1
s_cbranch_execz 11
s_load_b32 s1, s[10:11], s15 offset:0x0 scale_offset
s_wait_kmcnt 0x0
v_sub_f32_e32 v3, s1, v3
s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
v_mul_f32_e32 v3, 0x3fb8aa3b, v3
v_exp_f32_e32 v3, v3
v_nop
s_delay_alu instid0(TRANS32_DEP_1)
v_add_f32_e32 v2, v3, v2
s_or_b32 exec_lo, exec_lo, s0
s_mul_i32 s20, s20, s15
s_mul_i32 s0, s22, s26
s_mul_i32 s19, s19, s23
s_add_co_i32 s0, s0, s20
s_mov_b32 s2, 0x1ffffff
v_add3_u32 v3, s0, s19, v0
s_or_b64 s[0:1], s[8:9], 0xfe00000000000000
s_lshl_b32 s4, s21, 3
s_lshl_b32 s5, s21, 1
v_cmp_lt_f32_e32 vcc_lo, 0, v2
v_dual_lshlrev_b32 v4, 2, v3 :: v_dual_add_nc_u32 v3, s21, v3
s_mul_i32 s13, s13, s26
s_mul_i32 s12, s12, s23
s_or_b32 s25, s25, 0xfe000000
buffer_load_b32 v5, v4, s[0:3], null offen
s_wait_xcnt 0x0
v_dual_lshlrev_b32 v6, 2, v3 :: v_dual_add_nc_u32 v4, s4, v4
v_add_nc_u32_e32 v3, s5, v3
s_clause 0x1
buffer_load_b32 v7, v6, s[0:3], null offen
buffer_load_b32 v8, v4, s[0:3], null offen
s_wait_xcnt 0x0
v_dual_add_nc_u32 v4, s4, v4 :: v_dual_lshlrev_b32 v6, 2, v3
v_add_nc_u32_e32 v3, s5, v3
s_clause 0x1
buffer_load_b32 v9, v6, s[0:3], null offen
buffer_load_b32 v10, v4, s[0:3], null offen
s_wait_xcnt 0x0
v_dual_add_nc_u32 v4, s21, v3 :: v_dual_lshlrev_b32 v3, 2, v3
v_cndmask_b32_e32 v2, 1.0, v2, vcc_lo
s_mov_b32 s26, s2
s_mov_b32 s27, s3
s_delay_alu instid0(VALU_DEP_2)
v_lshlrev_b32_e32 v6, 2, v4
s_clause 0x1
buffer_load_b32 v11, v3, s[0:3], null offen
buffer_load_b32 v12, v6, s[0:3], null offen
s_wait_xcnt 0x1
v_add_lshl_u32 v3, v4, s21, 2
v_rcp_f32_e32 v2, v2
buffer_load_b32 v3, v3, s[0:3], null offen
v_nop
v_mul_f32_e32 v1, v2, v1
s_wait_xcnt 0x0
s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_2) | instid1(VALU_DEP_2)
v_readlane_b32 s0, v1, 0
v_readlane_b32 s1, v1, 1
s_wait_loadcnt 0x7
v_mul_f32_e32 v2, s0, v5
s_wait_loadcnt 0x6
s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_4) | instid1(VALU_DEP_3)
v_fmac_f32_e32 v2, s1, v7
v_readlane_b32 s0, v1, 2
v_readlane_b32 s1, v1, 3
v_readlane_b32 s4, v1, 7
s_wait_loadcnt 0x5
v_fmac_f32_e32 v2, s0, v8
v_readlane_b32 s0, v1, 4
s_wait_loadcnt 0x4
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_2) | instid1(VALU_DEP_2)
v_fmac_f32_e32 v2, s1, v9
v_readlane_b32 s1, v1, 5
s_wait_loadcnt 0x3
v_fmac_f32_e32 v2, s0, v10
v_readlane_b32 s0, v1, 6
s_wait_loadcnt 0x2
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_2) | instid1(VALU_DEP_1)
v_fmac_f32_e32 v2, s1, v11
s_mul_i32 s1, s14, s15
s_wait_loadcnt 0x1
v_fmac_f32_e32 v2, s0, v12
s_add_co_i32 s0, s1, s13
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_add_co_i32 s0, s0, s12
v_add_lshl_u32 v0, s0, v0, 1
s_wait_loadcnt 0x0
v_fma_mixlo_bf16 v1, v3, s4, v2
buffer_store_b16 v1, v0, s[24:27], null offen
s_endpgm
""",
    10: """s_mov_b64 s[24:25], s[2:3]
s_bfe_u32 s2, ttmp6, 0x40014
s_mov_b64 s[0:1], s[6:7]
s_lshr_b32 s6, ttmp7, 16
s_add_co_i32 s2, s2, 1
s_bfe_u32 s7, ttmp6, 0x40010
s_mul_i32 s2, s6, s2
s_bfe_u32 s3, ttmp6, 0x40008
s_and_b32 s15, ttmp7, 0xffff
s_add_co_i32 s7, s7, 1
s_bfe_u32 s23, ttmp6, 0x4000c
v_dual_mov_b32 v1, 0 :: v_dual_bitop2_b32 v3, 31, v0 bitop3:0x40
s_add_co_i32 s2, s3, s2
s_mul_i32 s3, s15, s7
s_bfe_u32 s7, ttmp6, 0x40004
s_add_co_i32 s23, s23, 1
s_add_co_i32 s7, s7, s3
s_and_b32 s3, ttmp6, 15
s_mul_i32 s23, ttmp9, s23
s_getreg_b32 s26, hwreg(HW_REG_IB_STS2, 6, 4)
s_add_co_i32 s23, s3, s23
v_cmp_gt_u32_e32 vcc_lo, 10, v3
v_mov_b32_e32 v2, 0xff800000
s_cmp_eq_u32 s26, 0
s_mov_b32 s3, 0
s_cselect_b32 s23, ttmp9, s23
s_cselect_b32 s15, s15, s7
s_cselect_b32 s26, s6, s2
s_and_saveexec_b32 s27, vcc_lo
s_cbranch_execz 23
v_mul_lo_u32 v1, s18, v3
s_mul_i32 s2, s16, s23
s_mul_i32 s17, s17, s15
s_add_co_i32 s2, s2, s26
s_or_b32 s5, s5, 0xfe000000
s_add_co_i32 s6, s2, s17
s_mov_b32 s2, 0x1ffffff
s_mov_b32 s7, s3
v_add_lshl_u32 v3, s6, v1, 2
s_mov_b32 s6, s2
s_or_b64 s[0:1], s[0:1], 0xfe00000000000000
buffer_load_b32 v1, v3, s[4:7], null offen
buffer_load_b32 v2, v3, s[0:3], null offen
s_wait_xcnt 0x0
s_or_b32 exec_lo, exec_lo, s27
s_wait_loadcnt 0x0
ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,8)
v_cmp_lt_f32_e64 s1, 0xff7fffff, v2
s_and_b32 vcc_lo, vcc_lo, s1
s_cmp_lg_u64 s[10:11], 0
s_cselect_b32 s1, -1, 0
s_wait_dscnt 0x0
v_max_num_f32_e32 v3, v2, v3
ds_swizzle_b32 v4, v3 offset:swizzle(SWAP,4)
s_wait_dscnt 0x0
v_max_num_f32_e32 v3, v3, v4
ds_swizzle_b32 v4, v3 offset:swizzle(SWAP,2)
s_wait_dscnt 0x0
v_max_num_f32_e32 v3, v3, v4
ds_swizzle_b32 v4, v3 offset:swizzle(SWAP,1)
s_wait_dscnt 0x0
v_max_num_f32_e32 v3, v3, v4
s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
v_cmp_lt_f32_e64 s0, 0xff7fffff, v3
v_cndmask_b32_e64 v3, 0, v3, s0
s_and_b32 s1, s1, s0
s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
v_sub_f32_e32 v4, v2, v3
v_mul_f32_e32 v4, 0x3fb8aa3b, v4
s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_exp_f32_e32 v4, v4
v_nop
v_mul_f32_e32 v1, v4, v1
s_delay_alu instid0(VALU_DEP_1)
v_cndmask_b32_e32 v1, 0, v1, vcc_lo
ds_swizzle_b32 v2, v1 offset:swizzle(SWAP,8)
s_wait_dscnt 0x0
v_add_f32_e32 v2, v1, v2
ds_swizzle_b32 v4, v2 offset:swizzle(SWAP,4)
s_wait_dscnt 0x0
v_add_f32_e32 v2, v2, v4
ds_swizzle_b32 v4, v2 offset:swizzle(SWAP,2)
s_wait_dscnt 0x0
v_add_f32_e32 v2, v2, v4
ds_swizzle_b32 v4, v2 offset:swizzle(SWAP,1)
s_wait_dscnt 0x0
v_add_f32_e32 v2, v2, v4
s_and_saveexec_b32 s0, s1
s_cbranch_execz 11
s_load_b32 s1, s[10:11], s15 offset:0x0 scale_offset
s_wait_kmcnt 0x0
v_sub_f32_e32 v3, s1, v3
s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
v_mul_f32_e32 v3, 0x3fb8aa3b, v3
v_exp_f32_e32 v3, v3
v_nop
s_delay_alu instid0(TRANS32_DEP_1)
v_add_f32_e32 v2, v3, v2
s_or_b32 exec_lo, exec_lo, s0
s_mul_i32 s20, s20, s15
s_mul_i32 s0, s22, s26
s_mul_i32 s19, s19, s23
s_add_co_i32 s0, s0, s20
s_mov_b32 s2, 0x1ffffff
v_add3_u32 v3, s0, s19, v0
s_or_b64 s[0:1], s[8:9], 0xfe00000000000000
s_lshl_b32 s4, s21, 3
s_lshl_b32 s5, s21, 1
v_cmp_lt_f32_e32 vcc_lo, 0, v2
v_dual_lshlrev_b32 v4, 2, v3 :: v_dual_add_nc_u32 v3, s21, v3
s_mul_i32 s13, s13, s26
s_mul_i32 s12, s12, s23
s_or_b32 s25, s25, 0xfe000000
buffer_load_b32 v5, v4, s[0:3], null offen
s_wait_xcnt 0x0
v_dual_lshlrev_b32 v6, 2, v3 :: v_dual_add_nc_u32 v4, s4, v4
v_add_nc_u32_e32 v3, s5, v3
s_clause 0x1
buffer_load_b32 v7, v6, s[0:3], null offen
buffer_load_b32 v8, v4, s[0:3], null offen
s_wait_xcnt 0x0
v_dual_add_nc_u32 v4, s4, v4 :: v_dual_lshlrev_b32 v6, 2, v3
v_add_nc_u32_e32 v3, s5, v3
s_mov_b32 s26, s2
s_mov_b32 s27, s3
s_clause 0x1
buffer_load_b32 v10, v4, s[0:3], null offen
buffer_load_b32 v6, v6, s[0:3], null offen
v_dual_add_nc_u32 v9, s21, v3 :: v_dual_lshlrev_b32 v3, 2, v3
s_wait_xcnt 0x1
v_lshl_add_u32 v4, s21, 4, v4
s_delay_alu instid0(VALU_DEP_2)
v_dual_cndmask_b32 v2, 1.0, v2 :: v_dual_lshlrev_b32 v11, 2, v9
v_add_nc_u32_e32 v9, s21, v9
s_clause 0x1
buffer_load_b32 v12, v3, s[0:3], null offen
buffer_load_b32 v13, v11, s[0:3], null offen
v_rcp_f32_e32 v2, v2
s_wait_xcnt 0x1
v_lshlrev_b32_e32 v3, 2, v9
s_clause 0x1
buffer_load_b32 v11, v3, s[0:3], null offen
buffer_load_b32 v14, v4, s[0:3], null offen
s_wait_xcnt 0x1
v_add_lshl_u32 v3, v9, s5, 2
v_mul_f32_e32 v1, v2, v1
buffer_load_b32 v3, v3, s[0:3], null offen
s_wait_xcnt 0x0
v_readlane_b32 s0, v1, 0
v_readlane_b32 s1, v1, 1
s_wait_loadcnt 0x9
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_1)
v_mul_f32_e32 v2, s0, v5
s_wait_loadcnt 0x8
v_fmac_f32_e32 v2, s1, v7
v_readlane_b32 s0, v1, 2
v_readlane_b32 s1, v1, 3
v_readlane_b32 s4, v1, 9
s_wait_loadcnt 0x7
s_delay_alu instid0(VALU_DEP_3) | instskip(SKIP_2) | instid1(VALU_DEP_2)
v_fmac_f32_e32 v2, s0, v8
v_readlane_b32 s0, v1, 4
s_wait_loadcnt 0x5
v_fmac_f32_e32 v2, s1, v6
v_readlane_b32 s1, v1, 5
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_2) | instid1(VALU_DEP_2)
v_fmac_f32_e32 v2, s0, v10
v_readlane_b32 s0, v1, 6
s_wait_loadcnt 0x4
v_fmac_f32_e32 v2, s1, v12
v_readlane_b32 s1, v1, 7
s_wait_loadcnt 0x3
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_2) | instid1(VALU_DEP_2)
v_fmac_f32_e32 v2, s0, v13
v_readlane_b32 s0, v1, 8
s_wait_loadcnt 0x2
v_fmac_f32_e32 v2, s1, v11
s_mul_i32 s1, s14, s15
s_wait_loadcnt 0x1
s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(SALU_CYCLE_1)
v_fmac_f32_e32 v2, s0, v14
s_add_co_i32 s0, s1, s13
s_add_co_i32 s0, s0, s12
s_delay_alu instid0(SALU_CYCLE_1)
v_add_lshl_u32 v0, s0, v0, 1
s_wait_loadcnt 0x0
v_fma_mixlo_bf16 v1, v3, s4, v2
buffer_store_b16 v1, v0, s[24:27], null offen
s_endpgm
""",
    16: """s_mov_b64 s[24:25], s[2:3]
s_bfe_u32 s2, ttmp6, 0x40014
s_mov_b64 s[0:1], s[6:7]
s_lshr_b32 s6, ttmp7, 16
s_add_co_i32 s2, s2, 1
s_bfe_u32 s7, ttmp6, 0x40010
s_mul_i32 s2, s6, s2
s_bfe_u32 s3, ttmp6, 0x40008
s_and_b32 s15, ttmp7, 0xffff
s_add_co_i32 s7, s7, 1
s_bfe_u32 s23, ttmp6, 0x4000c
v_dual_mov_b32 v1, 0 :: v_dual_bitop2_b32 v3, 31, v0 bitop3:0x40
s_add_co_i32 s2, s3, s2
s_mul_i32 s3, s15, s7
s_bfe_u32 s7, ttmp6, 0x40004
s_add_co_i32 s23, s23, 1
s_add_co_i32 s7, s7, s3
s_and_b32 s3, ttmp6, 15
s_mul_i32 s23, ttmp9, s23
s_getreg_b32 s26, hwreg(HW_REG_IB_STS2, 6, 4)
s_add_co_i32 s23, s3, s23
v_cmp_gt_u32_e32 vcc_lo, 16, v3
v_mov_b32_e32 v2, 0xff800000
s_cmp_eq_u32 s26, 0
s_mov_b32 s3, 0
s_cselect_b32 s23, ttmp9, s23
s_cselect_b32 s15, s15, s7
s_cselect_b32 s26, s6, s2
s_and_saveexec_b32 s27, vcc_lo
s_cbranch_execz 23
v_mul_lo_u32 v1, s18, v3
s_mul_i32 s2, s16, s23
s_mul_i32 s17, s17, s15
s_add_co_i32 s2, s2, s26
s_or_b32 s5, s5, 0xfe000000
s_add_co_i32 s6, s2, s17
s_mov_b32 s2, 0x1ffffff
s_mov_b32 s7, s3
v_add_lshl_u32 v3, s6, v1, 2
s_mov_b32 s6, s2
s_or_b64 s[0:1], s[0:1], 0xfe00000000000000
buffer_load_b32 v1, v3, s[4:7], null offen
buffer_load_b32 v2, v3, s[0:3], null offen
s_wait_xcnt 0x0
s_or_b32 exec_lo, exec_lo, s27
s_wait_loadcnt 0x0
ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,8)
v_cmp_lt_f32_e64 s1, 0xff7fffff, v2
s_and_b32 vcc_lo, vcc_lo, s1
s_cmp_lg_u64 s[10:11], 0
s_cselect_b32 s1, -1, 0
s_wait_dscnt 0x0
v_max_num_f32_e32 v3, v2, v3
ds_swizzle_b32 v4, v3 offset:swizzle(SWAP,4)
s_wait_dscnt 0x0
v_max_num_f32_e32 v3, v3, v4
ds_swizzle_b32 v4, v3 offset:swizzle(SWAP,2)
s_wait_dscnt 0x0
v_max_num_f32_e32 v3, v3, v4
ds_swizzle_b32 v4, v3 offset:swizzle(SWAP,1)
s_wait_dscnt 0x0
v_max_num_f32_e32 v3, v3, v4
s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
v_cmp_lt_f32_e64 s0, 0xff7fffff, v3
v_cndmask_b32_e64 v3, 0, v3, s0
s_and_b32 s1, s1, s0
s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
v_sub_f32_e32 v4, v2, v3
v_mul_f32_e32 v4, 0x3fb8aa3b, v4
s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_1)
v_exp_f32_e32 v4, v4
v_nop
v_mul_f32_e32 v1, v4, v1
s_delay_alu instid0(VALU_DEP_1)
v_cndmask_b32_e32 v1, 0, v1, vcc_lo
ds_swizzle_b32 v2, v1 offset:swizzle(SWAP,8)
s_wait_dscnt 0x0
v_add_f32_e32 v2, v1, v2
ds_swizzle_b32 v4, v2 offset:swizzle(SWAP,4)
s_wait_dscnt 0x0
v_add_f32_e32 v2, v2, v4
ds_swizzle_b32 v4, v2 offset:swizzle(SWAP,2)
s_wait_dscnt 0x0
v_add_f32_e32 v2, v2, v4
ds_swizzle_b32 v4, v2 offset:swizzle(SWAP,1)
s_wait_dscnt 0x0
v_add_f32_e32 v2, v2, v4
s_and_saveexec_b32 s0, s1
s_cbranch_execz 11
s_load_b32 s1, s[10:11], s15 offset:0x0 scale_offset
s_wait_kmcnt 0x0
v_sub_f32_e32 v3, s1, v3
s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
v_mul_f32_e32 v3, 0x3fb8aa3b, v3
v_exp_f32_e32 v3, v3
v_nop
s_delay_alu instid0(TRANS32_DEP_1)
v_add_f32_e32 v2, v3, v2
s_or_b32 exec_lo, exec_lo, s0
s_mul_i32 s20, s20, s15
s_mul_i32 s0, s22, s26
s_mul_i32 s19, s19, s23
s_add_co_i32 s0, s0, s20
s_mov_b32 s2, 0x1ffffff
v_add3_u32 v3, s0, s19, v0
s_or_b64 s[0:1], s[8:9], 0xfe00000000000000
s_lshl_b32 s4, s21, 3
s_lshl_b32 s5, s21, 1
v_cmp_lt_f32_e32 vcc_lo, 0, v2
v_dual_lshlrev_b32 v4, 2, v3 :: v_dual_add_nc_u32 v3, s21, v3
s_mul_i32 s13, s13, s26
s_mul_i32 s12, s12, s23
v_cndmask_b32_e32 v2, 1.0, v2, vcc_lo
buffer_load_b32 v5, v4, s[0:3], null offen
s_wait_xcnt 0x0
v_dual_lshlrev_b32 v6, 2, v3 :: v_dual_add_nc_u32 v4, s4, v4
v_add_nc_u32_e32 v3, s5, v3
s_clause 0x1
buffer_load_b32 v7, v6, s[0:3], null offen
buffer_load_b32 v8, v4, s[0:3], null offen
s_wait_xcnt 0x0
v_dual_add_nc_u32 v4, s4, v4 :: v_dual_lshlrev_b32 v6, 2, v3
v_add_nc_u32_e32 v3, s5, v3
v_rcp_f32_e32 v2, v2
s_or_b32 s25, s25, 0xfe000000
s_mov_b32 s26, s2
buffer_load_b32 v6, v6, s[0:3], null offen
v_dual_add_nc_u32 v9, s21, v3 :: v_dual_lshlrev_b32 v3, 2, v3
s_mov_b32 s27, s3
v_mul_f32_e32 v1, v2, v1
s_delay_alu instid0(VALU_DEP_2)
v_dual_lshlrev_b32 v11, 2, v9 :: v_dual_add_nc_u32 v9, s21, v9
s_clause 0x1
buffer_load_b32 v12, v3, s[0:3], null offen
buffer_load_b32 v13, v11, s[0:3], null offen
v_readlane_b32 s4, v1, 15
s_wait_xcnt 0x1
v_dual_lshlrev_b32 v3, 2, v9 :: v_dual_add_nc_u32 v9, s5, v9
buffer_load_b32 v3, v3, s[0:3], null offen
s_wait_xcnt 0x1
v_dual_add_nc_u32 v11, s21, v9 :: v_dual_lshlrev_b32 v9, 2, v9
s_delay_alu instid0(VALU_DEP_1)
v_dual_add_nc_u32 v14, s21, v11 :: v_dual_lshlrev_b32 v11, 2, v11
buffer_load_b32 v9, v9, s[0:3], null offen
v_dual_add_nc_u32 v15, s21, v14 :: v_dual_lshlrev_b32 v14, 2, v14
s_clause 0x1
buffer_load_b32 v11, v11, s[0:3], null offen
buffer_load_b32 v10, v4, s[0:3], null offen
s_wait_xcnt 0x0
v_lshl_add_u32 v4, s21, 4, v4
v_dual_lshlrev_b32 v16, 2, v15 :: v_dual_add_nc_u32 v15, s21, v15
s_clause 0x2
buffer_load_b32 v17, v14, s[0:3], null offen
buffer_load_b32 v18, v16, s[0:3], null offen
buffer_load_b32 v4, v4, s[0:3], null offen
s_wait_xcnt 0x2
v_dual_add_nc_u32 v14, s21, v15 :: v_dual_lshlrev_b32 v15, 2, v15
s_wait_xcnt 0x1
s_delay_alu instid0(VALU_DEP_1)
v_lshlrev_b32_e32 v16, 2, v14
s_clause 0x1
buffer_load_b32 v19, v15, s[0:3], null offen
buffer_load_b32 v20, v16, s[0:3], null offen
v_add_lshl_u32 v14, v14, s21, 2
buffer_load_b32 v14, v14, s[0:3], null offen
s_wait_xcnt 0x0
v_readlane_b32 s0, v1, 0
v_readlane_b32 s1, v1, 1
s_wait_loadcnt 0xf
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_2) | instid1(VALU_DEP_2)
v_mul_f32_e32 v2, s0, v5
v_readlane_b32 s0, v1, 2
s_wait_loadcnt 0xe
v_fmac_f32_e32 v2, s1, v7
v_readlane_b32 s1, v1, 3
s_wait_loadcnt 0xd
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_2) | instid1(VALU_DEP_2)
v_fmac_f32_e32 v2, s0, v8
v_readlane_b32 s0, v1, 4
s_wait_loadcnt 0xc
v_fmac_f32_e32 v2, s1, v6
v_readlane_b32 s1, v1, 5
s_wait_loadcnt 0x6
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_2)
v_fmac_f32_e32 v2, s0, v10
v_readlane_b32 s0, v1, 6
v_fmac_f32_e32 v2, s1, v12
v_readlane_b32 s1, v1, 7
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_2)
v_fmac_f32_e32 v2, s0, v13
v_readlane_b32 s0, v1, 8
v_fmac_f32_e32 v2, s1, v3
v_readlane_b32 s1, v1, 9
s_wait_loadcnt 0x3
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_2)
v_fmac_f32_e32 v2, s0, v4
v_readlane_b32 s0, v1, 10
v_fmac_f32_e32 v2, s1, v9
v_readlane_b32 s1, v1, 11
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_2)
v_fmac_f32_e32 v2, s0, v11
v_readlane_b32 s0, v1, 12
v_fmac_f32_e32 v2, s1, v17
v_readlane_b32 s1, v1, 13
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_2) | instid1(VALU_DEP_2)
v_fmac_f32_e32 v2, s0, v18
v_readlane_b32 s0, v1, 14
s_wait_loadcnt 0x2
v_fmac_f32_e32 v2, s1, v19
s_mul_i32 s1, s14, s15
s_wait_loadcnt 0x1
s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(SALU_CYCLE_1)
v_fmac_f32_e32 v2, s0, v20
s_add_co_i32 s0, s1, s13
s_add_co_i32 s0, s0, s12
s_delay_alu instid0(SALU_CYCLE_1)
v_add_lshl_u32 v0, s0, v0, 1
s_wait_loadcnt 0x0
v_fma_mixlo_bf16 v1, v14, s4, v2
buffer_store_b16 v1, v0, s[24:27], null offen
s_endpgm
""",
    32: """s_bfe_u32 s0, ttmp6, 0x40014
s_mov_b64 s[24:25], s[2:3]
s_lshr_b32 s1, ttmp7, 16
s_add_co_i32 s0, s0, 1
s_bfe_u32 s3, ttmp6, 0x40010
s_mov_b64 s[28:29], s[6:7]
s_mul_i32 s0, s1, s0
s_bfe_u32 s2, ttmp6, 0x40008
s_and_b32 s6, ttmp7, 0xffff
s_add_co_i32 s3, s3, 1
s_add_co_i32 s2, s2, s0
s_mul_i32 s0, s6, s3
s_bfe_u32 s3, ttmp6, 0x4000c
s_and_b32 s15, ttmp6, 15
s_add_co_i32 s3, s3, 1
s_bfe_u32 s7, ttmp6, 0x40004
s_mul_i32 s3, ttmp9, s3
v_and_b32_e32 v1, 31, v0
s_add_co_i32 s15, s15, s3
s_getreg_b32 s3, hwreg(HW_REG_IB_STS2, 6, 4)
s_add_co_i32 s0, s7, s0
s_cmp_eq_u32 s3, 0
v_mul_lo_u32 v1, s18, v1
s_cselect_b32 s7, ttmp9, s15
s_cselect_b32 s6, s6, s0
s_cselect_b32 s15, s1, s2
s_mul_i32 s0, s16, s7
s_mul_i32 s17, s17, s6
s_add_co_i32 s0, s0, s15
s_mov_b32 s3, 0
s_add_co_i32 s0, s0, s17
s_mov_b32 s2, 0x1ffffff
v_add_lshl_u32 v1, s0, v1, 2
s_or_b32 s29, s29, 0xfe000000
s_mov_b32 s30, s2
s_mov_b32 s31, s3
s_or_b64 s[0:1], s[4:5], 0xfe00000000000000
buffer_load_b32 v2, v1, s[28:31], null offen
buffer_load_b32 v1, v1, s[0:3], null offen
s_cmp_lg_u64 s[10:11], 0
s_wait_loadcnt 0x1
ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,16)
s_wait_xcnt 0x0
v_cmp_lt_f32_e64 s0, 0xff7fffff, v2
s_wait_dscnt 0x0
v_max_num_f32_e32 v3, v2, v3
ds_swizzle_b32 v4, v3 offset:swizzle(SWAP,8)
s_wait_dscnt 0x0
v_max_num_f32_e32 v3, v3, v4
ds_swizzle_b32 v4, v3 offset:swizzle(SWAP,4)
s_wait_dscnt 0x0
v_max_num_f32_e32 v3, v3, v4
ds_swizzle_b32 v4, v3 offset:swizzle(SWAP,2)
s_wait_dscnt 0x0
v_max_num_f32_e32 v3, v3, v4
ds_swizzle_b32 v4, v3 offset:swizzle(SWAP,1)
s_wait_dscnt 0x0
v_max_num_f32_e32 v3, v3, v4
s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)
v_cmp_lt_f32_e32 vcc_lo, 0xff7fffff, v3
v_cndmask_b32_e32 v3, 0, v3, vcc_lo
v_sub_f32_e32 v4, v2, v3
s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
v_mul_f32_e32 v4, 0x3fb8aa3b, v4
v_exp_f32_e32 v4, v4
s_wait_loadcnt 0x0
v_nop
s_delay_alu instid0(TRANS32_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
v_mul_f32_e32 v1, v4, v1
v_cndmask_b32_e64 v1, 0, v1, s0
s_cselect_b32 s0, -1, 0
s_delay_alu instid0(SALU_CYCLE_1)
s_and_b32 s1, s0, vcc_lo
ds_swizzle_b32 v2, v1 offset:swizzle(SWAP,16)
s_wait_dscnt 0x0
v_add_f32_e32 v2, v1, v2
ds_swizzle_b32 v4, v2 offset:swizzle(SWAP,8)
s_wait_dscnt 0x0
v_add_f32_e32 v2, v2, v4
ds_swizzle_b32 v4, v2 offset:swizzle(SWAP,4)
s_wait_dscnt 0x0
v_add_f32_e32 v2, v2, v4
ds_swizzle_b32 v4, v2 offset:swizzle(SWAP,2)
s_wait_dscnt 0x0
v_add_f32_e32 v2, v2, v4
ds_swizzle_b32 v4, v2 offset:swizzle(SWAP,1)
s_wait_dscnt 0x0
v_add_f32_e32 v2, v2, v4
s_and_saveexec_b32 s0, s1
s_cbranch_execz 11
s_load_b32 s1, s[10:11], s6 offset:0x0 scale_offset
s_wait_kmcnt 0x0
v_sub_f32_e32 v3, s1, v3
s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
v_mul_f32_e32 v3, 0x3fb8aa3b, v3
v_exp_f32_e32 v3, v3
v_nop
s_delay_alu instid0(TRANS32_DEP_1)
v_add_f32_e32 v2, v3, v2
s_or_b32 exec_lo, exec_lo, s0
s_mul_i32 s20, s20, s6
s_mul_i32 s0, s22, s15
s_mul_i32 s19, s19, s7
s_add_co_i32 s0, s0, s20
s_lshl_b32 s4, s21, 3
v_add3_u32 v3, s0, s19, v0
s_or_b64 s[0:1], s[8:9], 0xfe00000000000000
s_lshl_b32 s5, s21, 1
v_cmp_lt_f32_e32 vcc_lo, 0, v2
s_mul_i32 s13, s13, s15
v_dual_lshlrev_b32 v4, 2, v3 :: v_dual_add_nc_u32 v3, s21, v3
s_mul_i32 s12, s12, s7
v_cndmask_b32_e32 v2, 1.0, v2, vcc_lo
s_or_b32 s25, s25, 0xfe000000
buffer_load_b32 v5, v4, s[0:3], null offen
s_wait_xcnt 0x0
v_dual_lshlrev_b32 v6, 2, v3 :: v_dual_add_nc_u32 v4, s4, v4
v_add_nc_u32_e32 v3, s5, v3
s_clause 0x1
buffer_load_b32 v7, v6, s[0:3], null offen
buffer_load_b32 v8, v4, s[0:3], null offen
s_wait_xcnt 0x0
v_dual_add_nc_u32 v4, s4, v4 :: v_dual_lshlrev_b32 v6, 2, v3
v_add_nc_u32_e32 v3, s5, v3
v_rcp_f32_e32 v2, v2
s_mov_b32 s26, s2
s_mov_b32 s27, s3
buffer_load_b32 v6, v6, s[0:3], null offen
v_dual_add_nc_u32 v9, s21, v3 :: v_dual_lshlrev_b32 v3, 2, v3
v_mul_f32_e32 v1, v2, v1
s_delay_alu instid0(VALU_DEP_2)
v_dual_lshlrev_b32 v11, 2, v9 :: v_dual_add_nc_u32 v9, s21, v9
s_clause 0x1
buffer_load_b32 v12, v3, s[0:3], null offen
buffer_load_b32 v13, v11, s[0:3], null offen
v_readlane_b32 s4, v1, 31
s_wait_xcnt 0x1
v_dual_lshlrev_b32 v3, 2, v9 :: v_dual_add_nc_u32 v9, s5, v9
buffer_load_b32 v3, v3, s[0:3], null offen
s_wait_xcnt 0x1
v_dual_add_nc_u32 v11, s21, v9 :: v_dual_lshlrev_b32 v9, 2, v9
s_delay_alu instid0(VALU_DEP_1)
v_dual_add_nc_u32 v15, s21, v11 :: v_dual_lshlrev_b32 v11, 2, v11
buffer_load_b32 v9, v9, s[0:3], null offen
v_dual_add_nc_u32 v16, s21, v15 :: v_dual_lshlrev_b32 v15, 2, v15
buffer_load_b32 v11, v11, s[0:3], null offen
v_dual_add_nc_u32 v17, s21, v16 :: v_dual_lshlrev_b32 v16, 2, v16
buffer_load_b32 v15, v15, s[0:3], null offen
v_dual_add_nc_u32 v18, s21, v17 :: v_dual_lshlrev_b32 v17, 2, v17
buffer_load_b32 v16, v16, s[0:3], null offen
v_dual_lshlrev_b32 v19, 2, v18 :: v_dual_add_nc_u32 v18, s21, v18
s_clause 0x1
buffer_load_b32 v20, v17, s[0:3], null offen
buffer_load_b32 v21, v19, s[0:3], null offen
s_wait_xcnt 0x1
v_dual_lshlrev_b32 v17, 2, v18 :: v_dual_add_nc_u32 v18, s5, v18
buffer_load_b32 v17, v17, s[0:3], null offen
s_wait_xcnt 0x1
v_dual_add_nc_u32 v19, s21, v18 :: v_dual_lshlrev_b32 v18, 2, v18
s_delay_alu instid0(VALU_DEP_1)
v_dual_add_nc_u32 v22, s21, v19 :: v_dual_lshlrev_b32 v19, 2, v19
buffer_load_b32 v18, v18, s[0:3], null offen
v_dual_add_nc_u32 v23, s21, v22 :: v_dual_lshlrev_b32 v22, 2, v22
buffer_load_b32 v19, v19, s[0:3], null offen
v_dual_add_nc_u32 v24, s21, v23 :: v_dual_lshlrev_b32 v23, 2, v23
buffer_load_b32 v22, v22, s[0:3], null offen
v_dual_add_nc_u32 v25, s21, v24 :: v_dual_lshlrev_b32 v24, 2, v24
buffer_load_b32 v23, v23, s[0:3], null offen
v_dual_add_nc_u32 v26, s21, v25 :: v_dual_lshlrev_b32 v25, 2, v25
buffer_load_b32 v24, v24, s[0:3], null offen
v_dual_add_nc_u32 v27, s21, v26 :: v_dual_lshlrev_b32 v26, 2, v26
buffer_load_b32 v25, v25, s[0:3], null offen
v_dual_add_nc_u32 v28, s21, v27 :: v_dual_lshlrev_b32 v27, 2, v27
buffer_load_b32 v26, v26, s[0:3], null offen
v_dual_add_nc_u32 v29, s21, v28 :: v_dual_lshlrev_b32 v28, 2, v28
buffer_load_b32 v27, v27, s[0:3], null offen
v_dual_add_nc_u32 v30, s21, v29 :: v_dual_lshlrev_b32 v29, 2, v29
buffer_load_b32 v28, v28, s[0:3], null offen
v_dual_add_nc_u32 v31, s21, v30 :: v_dual_lshlrev_b32 v30, 2, v30
s_clause 0x1
buffer_load_b32 v29, v29, s[0:3], null offen
buffer_load_b32 v10, v4, s[0:3], null offen
s_wait_xcnt 0x0
v_lshl_add_u32 v4, s21, 4, v4
v_dual_lshlrev_b32 v32, 2, v31 :: v_dual_add_nc_u32 v31, s21, v31
s_clause 0x2
buffer_load_b32 v33, v30, s[0:3], null offen
buffer_load_b32 v34, v32, s[0:3], null offen
buffer_load_b32 v14, v4, s[0:3], null offen
s_wait_xcnt 0x2
v_dual_add_nc_u32 v30, s21, v31 :: v_dual_lshlrev_b32 v31, 2, v31
s_wait_xcnt 0x1
s_delay_alu instid0(VALU_DEP_1)
v_lshlrev_b32_e32 v32, 2, v30
v_add_lshl_u32 v30, v30, s21, 2
s_clause 0x2
buffer_load_b32 v35, v31, s[0:3], null offen
buffer_load_b32 v36, v32, s[0:3], null offen
buffer_load_b32 v30, v30, s[0:3], null offen
s_wait_xcnt 0x3
v_lshl_add_u32 v4, s21, 5, v4
buffer_load_b32 v4, v4, s[0:3], null offen
s_wait_xcnt 0x0
v_readlane_b32 s0, v1, 0
v_readlane_b32 s1, v1, 1
s_wait_loadcnt 0x1f
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_2) | instid1(VALU_DEP_2)
v_mul_f32_e32 v2, s0, v5
v_readlane_b32 s0, v1, 2
s_wait_loadcnt 0x1e
v_fmac_f32_e32 v2, s1, v7
v_readlane_b32 s1, v1, 3
s_wait_loadcnt 0x1d
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_2) | instid1(VALU_DEP_2)
v_fmac_f32_e32 v2, s0, v8
v_readlane_b32 s0, v1, 4
s_wait_loadcnt 0x1c
v_fmac_f32_e32 v2, s1, v6
v_readlane_b32 s1, v1, 5
s_wait_loadcnt 0x7
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_2)
v_fmac_f32_e32 v2, s0, v10
v_readlane_b32 s0, v1, 6
v_fmac_f32_e32 v2, s1, v12
v_readlane_b32 s1, v1, 7
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_2)
v_fmac_f32_e32 v2, s0, v13
v_readlane_b32 s0, v1, 8
v_fmac_f32_e32 v2, s1, v3
v_readlane_b32 s1, v1, 9
s_wait_loadcnt 0x4
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_2)
v_fmac_f32_e32 v2, s0, v14
v_readlane_b32 s0, v1, 10
v_fmac_f32_e32 v2, s1, v9
v_readlane_b32 s1, v1, 11
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_2)
v_fmac_f32_e32 v2, s0, v11
v_readlane_b32 s0, v1, 12
v_fmac_f32_e32 v2, s1, v15
v_readlane_b32 s1, v1, 13
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_2)
v_fmac_f32_e32 v2, s0, v16
v_readlane_b32 s0, v1, 14
v_fmac_f32_e32 v2, s1, v20
v_readlane_b32 s1, v1, 15
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_2)
v_fmac_f32_e32 v2, s0, v21
v_readlane_b32 s0, v1, 16
v_fmac_f32_e32 v2, s1, v17
v_readlane_b32 s1, v1, 17
s_wait_loadcnt 0x0
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_2)
v_fmac_f32_e32 v2, s0, v4
v_readlane_b32 s0, v1, 18
v_fmac_f32_e32 v2, s1, v18
v_readlane_b32 s1, v1, 19
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_2)
v_fmac_f32_e32 v2, s0, v19
v_readlane_b32 s0, v1, 20
v_fmac_f32_e32 v2, s1, v22
v_readlane_b32 s1, v1, 21
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_2)
v_fmac_f32_e32 v2, s0, v23
v_readlane_b32 s0, v1, 22
v_fmac_f32_e32 v2, s1, v24
v_readlane_b32 s1, v1, 23
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_2)
v_fmac_f32_e32 v2, s0, v25
v_readlane_b32 s0, v1, 24
v_fmac_f32_e32 v2, s1, v26
v_readlane_b32 s1, v1, 25
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_2)
v_fmac_f32_e32 v2, s0, v27
v_readlane_b32 s0, v1, 26
v_fmac_f32_e32 v2, s1, v28
v_readlane_b32 s1, v1, 27
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_2)
v_fmac_f32_e32 v2, s0, v29
v_readlane_b32 s0, v1, 28
v_fmac_f32_e32 v2, s1, v33
v_readlane_b32 s1, v1, 29
s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_2)
v_fmac_f32_e32 v2, s0, v34
v_readlane_b32 s0, v1, 30
v_fmac_f32_e32 v2, s1, v35
s_mul_i32 s1, s14, s6
s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(SALU_CYCLE_1)
v_fmac_f32_e32 v2, s0, v36
s_add_co_i32 s0, s1, s13
s_add_co_i32 s0, s0, s12
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(VALU_DEP_2)
v_add_lshl_u32 v0, s0, v0, 1
v_fma_mixlo_bf16 v1, v30, s4, v2
buffer_store_b16 v1, v0, s[24:27], null offen
s_endpgm
""",
}
