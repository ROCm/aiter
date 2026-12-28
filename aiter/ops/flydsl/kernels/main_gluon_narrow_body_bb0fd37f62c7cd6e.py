# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Complete frozen main assembler, independently compiled by FlyDSL."""

NATIVE_BODY = r"""
s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 25, 1), 1
s_mov_b64 s[64:65], 0
v_nop
global_prefetch_b8 v0, s[64:65] scope:SCOPE_SE
s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2
s_add_co_i32 s0, s8, 0x7f
s_mov_b32 s37, s8
s_ashr_i32 s1, s0, 31
s_mov_b32 s36, s9
s_lshr_b32 s1, s1, 25
s_mov_b32 s17, s11
s_add_co_i32 s0, s0, s1
s_abs_i32 s11, ttmp9
s_ashr_i32 s1, s0, 7
s_mov_b32 s34, s13
s_abs_i32 s8, s1
s_mov_b32 s25, s12
s_cvt_f32_u32 s0, s8
s_sub_co_i32 s9, 0, s8
s_xor_b32 s12, ttmp9, s1
s_bfe_u32 s30, ttmp8, 0x50019
v_s_rcp_f32 s0, s0
s_ashr_i32 s12, s12, 31
s_mov_b32 s39, 0
s_mov_b32 s16, 16
s_mov_b32 s19, s39
s_mov_b32 s24, s16
s_mov_b32 s27, s39
v_and_b32_e32 v160, 15, v0
s_mul_f32 s0, s0, 0x4f7ffffe
v_lshl_or_b32 v1, s30, 11, v0
v_and_b32_e32 v161, 16, v0
s_delay_alu instid0(VALU_DEP_3) | instskip(SKIP_1) | instid1(VALU_DEP_1)
v_lshlrev_b32_e32 v2, 7, v160
s_cvt_u32_f32 s0, s0
v_and_or_b32 v1, 0x810, v1, v2
s_delay_alu instid0(SALU_CYCLE_2) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_mul_i32 s9, s9, s0
s_mul_hi_u32 s9, s0, s9
s_delay_alu instid0(SALU_CYCLE_1)
s_add_co_i32 s9, s0, s9
s_mov_b32 s0, 1
s_mul_hi_u32 s9, s11, s9
s_mov_b32 s52, s0
s_mul_i32 s13, s9, s8
v_lshrrev_b32_e32 v3, 3, v1
s_sub_co_i32 s11, s11, s13
s_add_co_i32 s13, s9, 1
s_sub_co_i32 s14, s11, s8
s_cmp_ge_u32 s11, s8
v_and_b32_e32 v0, 0x1f0, v3
s_cselect_b32 s9, s13, s9
s_cselect_b32 s11, s14, s11
s_add_co_i32 s13, s9, 1
s_cmp_ge_u32 s11, s8
s_mov_b32 s8, s17
s_cselect_b32 s9, s13, s9
s_ashr_i32 s11, s17, 31
s_xor_b32 s9, s9, s12
s_and_b32 s18, s11, 0xffff
s_sub_co_i32 s11, s9, s12
s_ashr_i32 s13, s25, 31
s_mul_i32 s1, s11, s1
s_lshl_b32 s40, s11, 7
s_sub_co_i32 s51, ttmp9, s1
s_mul_i32 s12, s40, s25
s_lshl_b32 s42, s51, 7
s_and_b32 s26, s13, 0xffff
s_ashr_i32 s13, s12, 31
s_sub_co_i32 s1, s37, s42
s_max_i32 s44, s10, 0
s_mul_i32 s14, s42, s17
s_lshl_b64 s[12:13], s[12:13], 1
s_max_i32 s45, s1, 0
s_ashr_i32 s15, s14, 31
s_add_nc_u64 s[28:29], s[4:5], s[12:13]
s_lshr_b64 s[12:13], s[44:45], 16
s_and_b32 s33, s30, 7
s_lshl_b64 s[4:5], s[14:15], 1
s_and_b32 s35, s45, 0x7fff0000
s_lshr_b32 s1, s12, 16
s_add_nc_u64 s[46:47], s[2:3], s[4:5]
s_or_b32 s2, s1, s35
s_lshl_b32 s50, s33, 4
s_mov_b32 s9, s18
s_lshl_b32 s38, s33, 5
s_sub_co_i32 s2, s2, s50
s_mul_u64 s[4:5], s[8:9], s[38:39]
s_max_i32 s8, s2, 0
s_mul_i32 s41, s33, 0x480
s_and_b32 s14, s12, 0x7fff
s_bitset1_b32 s47, 31
s_lshl_b32 s9, s8, 16
s_lshr_b32 s8, s8, 16
s_sub_co_i32 s11, s36, s40
s_lshl1_add_u32 s1, s41, 0
s_add_nc_u64 s[2:3], s[46:47], s[4:5]
s_lshl_b32 s13, s44, 16
s_or_b32 s14, s9, s14
s_or_b32 s15, s8, 0x400000
s_mov_b32 s12, 0x7110000
s_mov_b32 s8, s25
tensor_load_to_lds s[0:3], s[12:19]
s_max_i32 s3, s11, 0
s_mov_b32 s2, s44
s_mov_b32 s9, s26
s_lshr_b64 s[20:21], s[2:3], 16
s_and_b32 s3, s3, 0x7fff0000
s_lshr_b32 s2, s20, 16
s_bitset1_b32 s29, 31
s_or_b32 s2, s2, s3
s_and_b32 s20, s20, 0x7fff
s_sub_co_i32 s21, s2, s50
s_mul_u64 s[2:3], s[8:9], s[38:39]
s_max_i32 s8, s21, 0
s_add_co_i32 s53, s1, 0x167f0
s_lshl_b32 s9, s8, 16
s_lshr_b32 s8, s8, 16
s_add_nc_u64 s[54:55], s[28:29], s[2:3]
s_or_b32 s22, s9, s20
s_or_b32 s23, s8, 0x400000
s_mov_b32 s20, s12
s_mov_b32 s21, s13
s_add_nc_u64 s[8:9], s[46:47], 0x80
s_wait_tensorcnt 0xa
tensor_load_to_lds s[52:55], s[20:27]
s_add_nc_u64 s[28:29], s[28:29], 0x80
s_add_co_i32 s53, s1, 0x4800
s_add_nc_u64 s[54:55], s[8:9], s[4:5]
s_add_nc_u64 s[8:9], s[8:9], 0x80
s_wait_tensorcnt 0xa
tensor_load_to_lds s[52:55], s[12:19]
s_add_co_i32 s53, s1, 0x1aff0
s_add_nc_u64 s[54:55], s[28:29], s[2:3]
s_add_nc_u64 s[28:29], s[28:29], 0x80
s_wait_tensorcnt 0xa
tensor_load_to_lds s[52:55], s[20:27]
s_add_co_i32 s53, s1, 0x9000
s_add_nc_u64 s[54:55], s[8:9], s[4:5]
s_add_nc_u64 s[8:9], s[8:9], 0x80
s_wait_tensorcnt 0xa
tensor_load_to_lds s[52:55], s[12:19]
s_add_co_i32 s53, s1, 0x1f7f0
s_add_nc_u64 s[54:55], s[28:29], s[2:3]
s_add_nc_u64 s[28:29], s[28:29], 0x80
s_wait_tensorcnt 0xa
tensor_load_to_lds s[52:55], s[20:27]
s_add_co_i32 s53, s1, 0xd800
s_add_nc_u64 s[54:55], s[8:9], s[4:5]
s_lshl_b32 s43, s30, 5
s_wait_tensorcnt 0xa
tensor_load_to_lds s[52:55], s[12:19]
s_add_co_i32 s53, s1, 0x23ff0
s_add_nc_u64 s[54:55], s[28:29], s[2:3]
v_add_nc_u32_e32 v162, v0, v1
s_wait_tensorcnt 0xa
tensor_load_to_lds s[52:55], s[20:27]
s_wait_tensorcnt 0x6
s_barrier_signal -1
s_and_b32 s52, s43, 0xc0
v_add_nc_u32_e32 v88, 0, v162
v_lshl_or_b32 v2, s52, 5, v2
s_add_nc_u64 s[30:31], s[8:9], 0x80
s_add_nc_u64 s[28:29], s[28:29], 0x80
s_mov_b32 s56, s0
v_add_nc_u32_e32 v89, 0x167f0, v88
v_dual_lshrrev_b32 v1, 3, v2 :: v_dual_bitop2_b32 v0, v2, v161 bitop3:0x54
s_add_co_i32 s57, s1, 0x12000
s_add_nc_u64 s[58:59], s[30:31], s[4:5]
s_mov_b32 s60, s0
s_add_co_i32 s61, s1, 0x287f0
v_add_nc_u32_e32 v163, v0, v1
s_add_nc_u64 s[62:63], s[28:29], s[2:3]
s_and_b32 s53, s11, 0xffff0000
s_mov_b32 s9, 5
s_add_nc_u64 s[48:49], s[30:31], 0x80
v_add_nc_u32_e32 v90, 0, v163
s_add_nc_u64 s[46:47], s[28:29], 0x80
s_barrier_wait -1
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[24:27], v89 offset:4608
ds_load_b128 v[28:31], v89 offset:4640
ds_load_b128 v[8:11], v90
ds_load_b128 v[12:15], v90 offset:32
ds_load_b128 v[32:35], v89
ds_load_b128 v[36:39], v89 offset:32
ds_load_b128 v[64:67], v89 offset:9216
ds_load_b128 v[68:71], v89 offset:9248
ds_load_b128 v[72:75], v89 offset:13824
ds_load_b128 v[76:79], v89 offset:13856
ds_load_b128 v[80:83], v90 offset:9216
ds_load_b128 v[84:87], v90 offset:9248
s_wait_dscnt 0x8
v_wmma_f32_16x16x32_bf16 v[0:7], v[24:31], v[8:15], 0
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[164:167], v89 offset:9280
ds_load_b128 v[168:171], v89 offset:9312
ds_load_b128 v[172:175], v89 offset:13888
ds_load_b128 v[176:179], v89 offset:13920
ds_load_b128 v[180:183], v90 offset:9280
ds_load_b128 v[184:187], v90 offset:9312
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[40:47], v[32:39], v[8:15], 0
s_wait_dscnt 0xa
v_wmma_f32_16x16x32_bf16 v[48:55], v[64:71], v[8:15], 0
s_wait_dscnt 0x8
v_wmma_f32_16x16x32_bf16 v[16:23], v[72:79], v[8:15], 0
s_wait_dscnt 0x6
v_wmma_f32_16x16x32_bf16 v[56:63], v[32:39], v[80:87], 0
v_wmma_f32_16x16x32_bf16 v[8:15], v[24:31], v[80:87], 0
v_wmma_f32_16x16x32_bf16 v[32:39], v[64:71], v[80:87], 0
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[64:67], v89 offset:4672
ds_load_b128 v[68:71], v89 offset:4704
v_wmma_f32_16x16x32_bf16 v[24:31], v[72:79], v[80:87], 0
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[72:75], v90 offset:64
ds_load_b128 v[76:79], v90 offset:96
ds_load_b128 v[80:83], v89 offset:64
ds_load_b128 v[84:87], v89 offset:96
tensor_load_to_lds s[56:59], s[12:19]
s_wait_tensorcnt 0xa
tensor_load_to_lds s[60:63], s[20:27]
s_wait_tensorcnt 0x6
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[0:7], v[64:71], v[72:79], v[0:7]
s_add_co_i32 s20, s10, 63
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_ashr_i32 s8, s20, 31
s_lshr_b32 s8, s8, 26
s_delay_alu instid0(SALU_CYCLE_1)
s_add_co_i32 s8, s20, s8
v_wmma_f32_16x16x32_bf16 v[40:47], v[80:87], v[72:79], v[40:47]
s_ashr_i32 s8, s8, 6
s_cmp_lt_i32 s20, 0x1c0
s_barrier_wait -1
v_wmma_f32_16x16x32_bf16 v[48:55], v[164:171], v[72:79], v[48:55]
v_wmma_f32_16x16x32_bf16 v[16:23], v[172:179], v[72:79], v[16:23]
v_nop
v_nop
v_nop
v_nop
v_add_nc_u32_e32 v76, 0x1aff0, v88
v_wmma_f32_16x16x32_bf16 v[56:63], v[80:87], v[180:187], v[56:63]
v_wmma_f32_16x16x32_bf16 v[8:15], v[64:71], v[180:187], v[8:15]
ds_load_b128 v[152:155], v90 offset:18432
ds_load_b128 v[156:159], v90 offset:18464
ds_load_b128 v[128:131], v90 offset:18496
ds_load_b128 v[132:135], v90 offset:18528
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[80:83], v90 offset:27648
ds_load_b128 v[84:87], v90 offset:27680
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[64:67], v90 offset:27712
ds_load_b128 v[68:71], v90 offset:27744
ds_load_b128 v[144:147], v76
ds_load_b128 v[148:151], v76 offset:32
ds_load_b128 v[120:123], v76 offset:64
ds_load_b128 v[124:127], v76 offset:96
ds_load_b128 v[136:139], v76 offset:4608
ds_load_b128 v[140:143], v76 offset:4640
ds_load_b128 v[104:107], v76 offset:4672
ds_load_b128 v[108:111], v76 offset:4704
ds_load_b128 v[112:115], v76 offset:9216
ds_load_b128 v[116:119], v76 offset:9248
s_wait_alu depctr_vm_vsrc(6)
ds_load_b128 v[88:91], v76 offset:9280
ds_load_b128 v[92:95], v76 offset:9312
ds_load_b128 v[96:99], v76 offset:13824
ds_load_b128 v[100:103], v76 offset:13856
ds_load_b128 v[72:75], v76 offset:13888
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[76:79], v76 offset:13920
v_wmma_f32_16x16x32_bf16 v[32:39], v[164:171], v[180:187], v[32:39]
v_wmma_f32_16x16x32_bf16 v[24:31], v[172:179], v[180:187], v[24:31]
s_cbranch_scc1 .Lp0103_gluon_band_bb0_4
s_lshr_b64 s[20:21], s[10:11], 16
s_mov_b32 s27, 0
s_lshr_b32 s0, s20, 16
s_lshl_b32 s22, s20, 16
s_or_b32 s0, s0, s53
s_lshl_b32 s21, s10, 16
s_max_i32 s23, s0, 0
s_mov_b32 s20, s12
s_lshr_b64 s[28:29], s[22:23], 16
s_and_b32 s0, s23, 0x7fff0000
s_lshr_b32 s22, s28, 16
s_max_i32 s29, s8, 7
s_or_b32 s22, s22, s0
s_mov_b32 s24, s16
s_sub_co_i32 s0, s22, s50
s_and_b32 s22, s28, 0x7fff
s_max_i32 s0, s0, 0
s_mov_b32 s28, 1
s_lshl_b32 s23, s0, 16
s_lshr_b32 s0, s0, 16
s_or_b32 s22, s23, s22
s_or_b32 s23, s0, 0x400000
s_add_co_i32 s0, s29, -5
s_mov_b32 s44, 1
s_wait_dscnt 0x0
.Lp0103_gluon_band_bb0_2:
s_wait_dscnt 0x0
s_barrier_signal -1
s_mul_hi_u32 s29, s9, 0xcccccccd
s_add_nc_u64 s[30:31], s[48:49], s[4:5]
s_lshr_b32 s29, s29, 2
s_add_co_i32 s44, s44, 1
s_mul_i32 s29, s29, 5
s_mul_hi_u32 s54, s44, 0xcccccccd
s_sub_co_i32 s29, s9, s29
s_lshr_b32 s54, s54, 2
s_mulk_i32 s29, 0x4800
v_wmma_f32_16x16x32_bf16 v[56:63], v[144:151], v[80:87], v[56:63]
s_add_co_i32 s29, s1, s29
s_mul_i32 s54, s54, 5
s_add_co_i32 s9, s9, 1
s_sub_co_i32 s54, s44, s54
s_add_nc_u64 s[48:49], s[48:49], 0x80
s_mulk_i32 s54, 0x4800
s_barrier_wait -1
tensor_load_to_lds s[28:31], s[12:19]
s_add_co_i32 s29, s29, 0x167f0
s_add_nc_u64 s[30:31], s[46:47], s[2:3]
v_wmma_f32_16x16x32_bf16 v[8:15], v[136:143], v[80:87], v[8:15]
s_cmp_lg_u32 s44, s0
s_wait_tensorcnt 0xa
tensor_load_to_lds s[28:31], s[20:27]
s_wait_tensorcnt 0x6
s_barrier_signal -1
s_add_nc_u64 s[46:47], s[46:47], 0x80
v_wmma_f32_16x16x32_bf16 v[32:39], v[112:119], v[80:87], v[32:39]
s_barrier_wait -1
v_wmma_f32_16x16x32_bf16 v[24:31], v[96:103], v[80:87], v[24:31]
v_wmma_f32_16x16x32_bf16 v[16:23], v[96:103], v[152:159], v[16:23]
v_wmma_f32_16x16x32_bf16 v[40:47], v[144:151], v[152:159], v[40:47]
v_wmma_f32_16x16x32_bf16 v[0:7], v[136:143], v[152:159], v[0:7]
v_wmma_f32_16x16x32_bf16 v[48:55], v[112:119], v[152:159], v[48:55]
v_wmma_f32_16x16x32_bf16 v[56:63], v[120:127], v[64:71], v[56:63]
v_wmma_f32_16x16x32_bf16 v[8:15], v[104:111], v[64:71], v[8:15]
v_wmma_f32_16x16x32_bf16 v[32:39], v[88:95], v[64:71], v[32:39]
v_wmma_f32_16x16x32_bf16 v[24:31], v[72:79], v[64:71], v[24:31]
v_nop
v_nop
v_nop
v_nop
v_add_nc_u32_e32 v68, s54, v163
v_wmma_f32_16x16x32_bf16 v[16:23], v[72:79], v[128:135], v[16:23]
s_wait_alu depctr_vm_vsrc(0)
v_nop
v_nop
v_nop
v_nop
v_add3_u32 v76, s54, v162, 0x167f0
v_wmma_f32_16x16x32_bf16 v[40:47], v[120:127], v[128:135], v[40:47]
v_wmma_f32_16x16x32_bf16 v[0:7], v[104:111], v[128:135], v[0:7]
v_wmma_f32_16x16x32_bf16 v[48:55], v[88:95], v[128:135], v[48:55]
s_wait_alu depctr_va_vdst(4)
ds_load_b128 v[152:155], v68
ds_load_b128 v[156:159], v68 offset:32
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[128:131], v68 offset:64
ds_load_b128 v[132:135], v68 offset:96
ds_load_b128 v[80:83], v68 offset:9216
ds_load_b128 v[84:87], v68 offset:9248
ds_load_b128 v[64:67], v68 offset:9280
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[68:71], v68 offset:9312
ds_load_b128 v[144:147], v76
ds_load_b128 v[148:151], v76 offset:32
ds_load_b128 v[120:123], v76 offset:64
ds_load_b128 v[124:127], v76 offset:96
ds_load_b128 v[136:139], v76 offset:4608
ds_load_b128 v[140:143], v76 offset:4640
ds_load_b128 v[104:107], v76 offset:4672
ds_load_b128 v[108:111], v76 offset:4704
ds_load_b128 v[112:115], v76 offset:9216
ds_load_b128 v[116:119], v76 offset:9248
ds_load_b128 v[88:91], v76 offset:9280
ds_load_b128 v[92:95], v76 offset:9312
ds_load_b128 v[96:99], v76 offset:13824
ds_load_b128 v[100:103], v76 offset:13856
ds_load_b128 v[72:75], v76 offset:13888
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[76:79], v76 offset:13920
s_cbranch_scc1 .Lp0103_gluon_band_bb0_2
s_mul_hi_u32 s1, s9, 0xcccccccd
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_lshr_b32 s1, s1, 2
s_mul_i32 s1, s1, 5
s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
s_sub_co_i32 s1, s9, s1
s_lshl_b32 s1, s1, 13
s_branch .Lp0103_gluon_band_bb0_5
.Lp0103_gluon_band_bb0_4:
s_mov_b32 s1, s39
.Lp0103_gluon_band_bb0_5:
s_wait_dscnt 0x0
s_barrier_signal -1
s_lshl_b32 s8, s8, 6
s_lshr_b32 s9, s1, 3
s_sub_co_i32 s8, s10, s8
s_add_co_i32 s9, s9, s1
s_add_co_i32 s10, s8, 64
s_lshl1_add_u32 s1, s9, 0
s_max_i32 s44, s10, 0
s_lshr_b64 s[12:13], s[10:11], 16
s_lshr_b64 s[14:15], s[44:45], 16
s_and_b32 s15, s10, 0xffff
s_lshr_b32 s8, s14, 16
s_add_nc_u64 s[10:11], s[48:49], s[4:5]
s_or_b32 s4, s8, s35
s_lshl1_add_u32 s9, s41, s1
s_lshr_b32 s1, s12, 16
s_lshl_b32 s5, s12, 16
s_sub_co_i32 s4, s4, s50
s_and_b32 s22, s14, 0x7fff
s_or_b32 s1, s1, s53
s_max_i32 s14, s4, 0
s_or_b32 s4, s5, s15
s_max_i32 s5, s1, 0
s_max_i32 s4, s4, 0
s_and_b32 s1, s5, 0x7fff0000
s_lshr_b64 s[20:21], s[4:5], 16
s_lshr_b32 s5, s14, 16
s_lshr_b32 s21, s20, 16
s_or_b32 s15, s5, 0x400000
s_or_b32 s21, s21, s1
s_lshl_b32 s23, s14, 16
s_sub_co_i32 s5, s21, s50
s_mov_b32 s16, 16
s_max_i32 s5, s5, 0
s_mov_b32 s19, 0
s_mov_b32 s8, 1
s_lshl_b32 s13, s44, 16
s_mov_b32 s12, 0x7110000
s_or_b32 s14, s23, s22
s_and_b32 s1, s20, 0x7fff
s_lshl_b32 s20, s5, 16
s_lshr_b32 s5, s5, 16
s_barrier_wait -1
tensor_load_to_lds s[8:11], s[12:19]
s_add_co_i32 s9, s9, 0x167f0
s_add_nc_u64 s[10:11], s[46:47], s[2:3]
s_lshl_b32 s13, s4, 16
s_or_b32 s14, s20, s1
s_or_b32 s15, s5, 0x400000
s_mov_b32 s17, s25
s_mov_b32 s18, s26
s_add_co_i32 s1, s0, 1
s_wait_tensorcnt 0xa
tensor_load_to_lds s[8:11], s[12:19]
s_wait_tensorcnt 0x6
s_barrier_signal -1
s_mul_hi_u32 s2, s1, 0xcccccccd
s_add_co_i32 s3, s0, 2
s_lshr_b32 s2, s2, 2
s_mul_hi_u32 s4, s3, 0xcccccccd
s_mul_i32 s2, s2, 5
v_wmma_f32_16x16x32_bf16 v[40:47], v[144:151], v[152:159], v[40:47]
s_sub_co_i32 s1, s1, s2
s_lshr_b32 s4, s4, 2
s_mulk_i32 s1, 0x4800
s_mul_i32 s4, s4, 5
s_add_co_i32 s2, s0, 3
v_add3_u32 v188, s1, v162, 0x167f0
s_add_co_i32 s0, s0, 4
v_wmma_f32_16x16x32_bf16 v[0:7], v[136:143], v[152:159], v[0:7]
s_ashr_i32 s41, s40, 31
v_lshlrev_b32_e32 v160, 8, v160
s_bitset1_b32 s7, 31
s_mul_i32 s9, s33, 0x1100
s_mov_b32 s12, 0x7510000
s_mov_b32 s17, s34
v_lshl_or_b32 v160, s52, 6, v160
v_wmma_f32_16x16x32_bf16 v[48:55], v[112:119], v[152:159], v[48:55]
s_barrier_wait -1
v_wmma_f32_16x16x32_bf16 v[16:23], v[96:103], v[152:159], v[16:23]
v_wmma_f32_16x16x32_bf16 v[56:63], v[144:151], v[80:87], v[56:63]
v_nop
v_nop
v_nop
v_nop
v_add_nc_u32_e32 v144, s1, v163
s_sub_co_i32 s1, s3, s4
v_wmma_f32_16x16x32_bf16 v[8:15], v[136:143], v[80:87], v[8:15]
s_mulk_i32 s1, 0x4800
s_mul_hi_u32 s3, s2, 0xcccccccd
v_add_nc_u32_e32 v189, s1, v163
v_add3_u32 v190, s1, v162, 0x167f0
s_lshr_b32 s1, s3, 2
v_wmma_f32_16x16x32_bf16 v[32:39], v[112:119], v[80:87], v[32:39]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[112:115], v188 offset:9216
ds_load_b128 v[116:119], v188 offset:9248
s_mul_i32 s1, s1, 5
s_mul_hi_u32 s3, s0, 0xcccccccd
s_sub_co_i32 s1, s2, s1
s_lshr_b32 s2, s3, 2
s_mulk_i32 s1, 0x4800
s_mul_i32 s2, s2, 5
v_wmma_f32_16x16x32_bf16 v[40:47], v[120:127], v[128:135], v[40:47]
s_sub_co_i32 s0, s0, s2
v_add_nc_u32_e32 v191, s1, v163
s_mulk_i32 s0, 0x4800
v_add3_u32 v192, s1, v162, 0x167f0
v_add_nc_u32_e32 v193, s0, v163
v_wmma_f32_16x16x32_bf16 v[0:7], v[104:111], v[128:135], v[0:7]
v_add3_u32 v194, s0, v162, 0x167f0
v_lshrrev_b32_e32 v162, 4, v160
s_and_b32 s0, s43, 32
s_ashr_i32 s43, s42, 31
v_wmma_f32_16x16x32_bf16 v[48:55], v[88:95], v[128:135], v[48:55]
v_wmma_f32_16x16x32_bf16 v[16:23], v[72:79], v[128:135], v[16:23]
v_wmma_f32_16x16x32_bf16 v[56:63], v[120:127], v[64:71], v[56:63]
v_wmma_f32_16x16x32_bf16 v[8:15], v[104:111], v[64:71], v[8:15]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[104:107], v144
ds_load_b128 v[108:111], v144 offset:32
ds_load_b128 v[120:123], v144 offset:64
ds_load_b128 v[124:127], v144 offset:96
ds_load_b128 v[128:131], v144 offset:9216
ds_load_b128 v[132:135], v144 offset:9248
ds_load_b128 v[136:139], v144 offset:9280
ds_load_b128 v[140:143], v144 offset:9312
s_wait_alu depctr_vm_vsrc(0)
ds_load_b128 v[144:147], v188
ds_load_b128 v[148:151], v188 offset:32
ds_load_b128 v[152:155], v188 offset:64
ds_load_b128 v[156:159], v188 offset:96
ds_load_b128 v[164:167], v188 offset:4608
ds_load_b128 v[168:171], v188 offset:4640
ds_load_b128 v[172:175], v188 offset:4672
ds_load_b128 v[176:179], v188 offset:4704
v_wmma_f32_16x16x32_bf16 v[24:31], v[96:103], v[80:87], v[24:31]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[96:99], v188 offset:9280
ds_load_b128 v[100:103], v188 offset:9312
ds_load_b128 v[180:183], v188 offset:13824
ds_load_b128 v[184:187], v188 offset:13856
v_nop
v_nop
v_nop
v_nop
v_add3_u32 v80, 0, v160, v161
s_delay_alu instid0(VALU_DEP_1)
v_add3_u32 v80, v80, s0, v162
v_wmma_f32_16x16x32_bf16 v[32:39], v[88:95], v[64:71], v[32:39]
ds_load_b128 v[82:85], v188 offset:13888
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[86:89], v188 offset:13920
s_wait_tensorcnt 0x4
s_wait_dscnt 0x0
s_barrier_signal -1
s_ashr_i32 s0, s34, 31
s_delay_alu instid0(SALU_CYCLE_1)
s_and_b32 s35, s0, 0xffff
v_wmma_f32_16x16x32_bf16 v[24:31], v[72:79], v[64:71], v[24:31]
s_lshr_b64 s[0:1], s[36:37], 16
s_and_b32 s1, s37, 0xffff0000
s_lshr_b32 s4, s0, 16
s_mul_u64 s[2:3], s[34:35], s[42:43]
s_or_b32 s4, s4, s1
s_add_nc_u64 s[2:3], s[2:3], s[40:41]
s_sub_co_i32 s1, s4, s42
v_wmma_f32_16x16x32_bf16 v[24:31], v[180:187], v[128:135], v[24:31]
s_lshl_b64 s[2:3], s[2:3], 1
s_max_i32 s1, s1, 0
s_cmp_gt_i32 s51, -1
s_add_nc_u64 s[2:3], s[2:3], s[6:7]
s_cselect_b32 s1, s1, 0
s_and_b32 s4, s36, 0xffff
s_lshl_b32 s0, s0, 16
v_wmma_f32_16x16x32_bf16 v[32:39], v[112:119], v[128:135], v[32:39]
s_or_b32 s0, s0, s4
s_mov_b32 s18, s35
s_sub_co_i32 s0, s0, s40
s_delay_alu instid0(SALU_CYCLE_1)
s_max_i32 s0, s0, 0
s_cmp_gt_i32 s40, -1
s_cselect_b32 s0, s0, 0
v_wmma_f32_16x16x32_bf16 v[40:47], v[144:151], v[104:111], v[40:47]
s_lshr_b64 s[4:5], s[0:1], 16
s_and_b32 s1, s1, 0x7fff0000
s_lshr_b32 s5, s4, 16
s_and_b32 s0, s0, 0xffff
s_lshl_b32 s4, s4, 16
s_barrier_wait -1
v_wmma_f32_16x16x32_bf16 v[56:63], v[144:151], v[128:135], v[56:63]
s_wait_alu depctr_va_vdst(4)
ds_load_b128 v[64:67], v189
ds_load_b128 v[68:71], v189 offset:32
ds_load_b128 v[72:75], v189 offset:64
ds_load_b128 v[76:79], v189 offset:96
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[144:147], v189 offset:9216
ds_load_b128 v[148:151], v189 offset:9248
s_or_b32 s5, s5, s1
s_or_b32 s4, s4, s0
s_sub_co_i32 s0, s5, s50
s_min_u32 s4, s4, 0x80
s_max_i32 s5, s0, 0
v_wmma_f32_16x16x32_bf16 v[0:7], v[164:171], v[104:111], v[0:7]
s_mul_u64 s[0:1], s[34:35], s[38:39]
s_lshl_b32 s13, s4, 16
s_add_nc_u64 s[10:11], s[2:3], s[0:1]
s_lshr_b32 s0, s5, 16
s_lshl_b32 s14, s5, 16
s_or_b32 s15, s0, 0x880000
v_wmma_f32_16x16x32_bf16 v[8:15], v[164:171], v[128:135], v[8:15]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[128:131], v190
ds_load_b128 v[132:135], v190 offset:32
ds_load_b128 v[160:163], v190 offset:64
ds_load_b128 v[164:167], v190 offset:96
v_wmma_f32_16x16x32_bf16 v[48:55], v[112:119], v[104:111], v[48:55]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[112:115], v190 offset:9216
ds_load_b128 v[116:119], v190 offset:9248
v_wmma_f32_16x16x32_bf16 v[24:31], v[82:89], v[136:143], v[24:31]
v_wmma_f32_16x16x32_bf16 v[32:39], v[96:103], v[136:143], v[32:39]
v_wmma_f32_16x16x32_bf16 v[40:47], v[152:159], v[120:127], v[40:47]
v_wmma_f32_16x16x32_bf16 v[56:63], v[152:159], v[136:143], v[56:63]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[152:155], v189 offset:9280
ds_load_b128 v[156:159], v189 offset:9312
v_wmma_f32_16x16x32_bf16 v[0:7], v[172:179], v[120:127], v[0:7]
v_wmma_f32_16x16x32_bf16 v[8:15], v[172:179], v[136:143], v[8:15]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[136:139], v190 offset:4608
ds_load_b128 v[140:143], v190 offset:4640
ds_load_b128 v[168:171], v190 offset:4672
ds_load_b128 v[172:175], v190 offset:4704
v_wmma_f32_16x16x32_bf16 v[48:55], v[96:103], v[120:127], v[48:55]
ds_load_b128 v[90:93], v190 offset:9280
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[94:97], v190 offset:9312
v_wmma_f32_16x16x32_bf16 v[16:23], v[180:187], v[104:111], v[16:23]
ds_load_b128 v[98:101], v190 offset:13824
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[102:105], v190 offset:13856
ds_load_b128 v[176:179], v190 offset:13888
ds_load_b128 v[180:183], v190 offset:13920
s_wait_tensorcnt 0x2
s_wait_dscnt 0x0
s_barrier_signal -1
s_barrier_wait -1
v_wmma_f32_16x16x32_bf16 v[16:23], v[82:89], v[120:127], v[16:23]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[82:85], v191
ds_load_b128 v[86:89], v191 offset:32
ds_load_b128 v[120:123], v191 offset:64
ds_load_b128 v[124:127], v191 offset:96
v_wmma_f32_16x16x32_bf16 v[48:55], v[112:119], v[64:71], v[48:55]
v_wmma_f32_16x16x32_bf16 v[0:7], v[136:143], v[64:71], v[0:7]
v_wmma_f32_16x16x32_bf16 v[56:63], v[128:135], v[144:151], v[56:63]
v_wmma_f32_16x16x32_bf16 v[16:23], v[98:105], v[64:71], v[16:23]
v_wmma_f32_16x16x32_bf16 v[24:31], v[98:105], v[144:151], v[24:31]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[98:101], v191 offset:9216
ds_load_b128 v[102:105], v191 offset:9248
v_wmma_f32_16x16x32_bf16 v[32:39], v[112:119], v[144:151], v[32:39]
ds_load_b128 v[106:109], v192 offset:64
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[110:113], v192 offset:96
v_wmma_f32_16x16x32_bf16 v[8:15], v[136:143], v[144:151], v[8:15]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[136:139], v192 offset:4672
ds_load_b128 v[140:143], v192 offset:4704
ds_load_b128 v[144:147], v192 offset:9216
ds_load_b128 v[148:151], v192 offset:9248
v_wmma_f32_16x16x32_bf16 v[48:55], v[90:97], v[72:79], v[48:55]
v_wmma_f32_16x16x32_bf16 v[0:7], v[168:175], v[72:79], v[0:7]
v_wmma_f32_16x16x32_bf16 v[56:63], v[160:167], v[152:159], v[56:63]
v_wmma_f32_16x16x32_bf16 v[16:23], v[176:183], v[72:79], v[16:23]
v_wmma_f32_16x16x32_bf16 v[24:31], v[176:183], v[152:159], v[24:31]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[176:179], v191 offset:9280
ds_load_b128 v[180:183], v191 offset:9312
ds_load_b128 v[184:187], v192
s_wait_alu depctr_vm_vsrc(1)
ds_load_b128 v[188:191], v192 offset:32
v_wmma_f32_16x16x32_bf16 v[32:39], v[90:97], v[152:159], v[32:39]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[90:93], v192 offset:4608
ds_load_b128 v[94:97], v192 offset:4640
v_wmma_f32_16x16x32_bf16 v[8:15], v[168:175], v[152:159], v[8:15]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[152:155], v192 offset:9280
ds_load_b128 v[156:159], v192 offset:9312
ds_load_b128 v[168:171], v192 offset:13824
ds_load_b128 v[172:175], v192 offset:13856
v_wmma_f32_16x16x32_bf16 v[40:47], v[128:135], v[64:71], v[40:47]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[64:67], v192 offset:13888
ds_load_b128 v[68:71], v192 offset:13920
s_wait_tensorcnt 0x0
s_wait_dscnt 0x0
s_barrier_signal -1
s_barrier_wait -1
v_wmma_f32_16x16x32_bf16 v[40:47], v[160:167], v[72:79], v[40:47]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[72:75], v193
ds_load_b128 v[76:79], v193 offset:32
ds_load_b128 v[128:131], v193 offset:64
ds_load_b128 v[132:135], v193 offset:96
ds_load_b128 v[160:163], v193 offset:9216
ds_load_b128 v[164:167], v193 offset:9248
v_wmma_f32_16x16x32_bf16 v[40:47], v[184:191], v[82:89], v[40:47]
v_wmma_f32_16x16x32_bf16 v[56:63], v[184:191], v[98:105], v[56:63]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[184:187], v194 offset:4672
ds_load_b128 v[188:191], v194 offset:4704
v_wmma_f32_16x16x32_bf16 v[40:47], v[106:113], v[120:127], v[40:47]
v_wmma_f32_16x16x32_bf16 v[56:63], v[106:113], v[176:183], v[56:63]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[106:109], v194 offset:9216
ds_load_b128 v[110:113], v194 offset:9248
v_wmma_f32_16x16x32_bf16 v[32:39], v[144:151], v[98:105], v[32:39]
v_wmma_f32_16x16x32_bf16 v[48:55], v[144:151], v[82:89], v[48:55]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[144:147], v194 offset:64
ds_load_b128 v[148:151], v194 offset:96
v_wmma_f32_16x16x32_bf16 v[8:15], v[90:97], v[98:105], v[8:15]
v_wmma_f32_16x16x32_bf16 v[32:39], v[152:159], v[176:183], v[32:39]
v_wmma_f32_16x16x32_bf16 v[0:7], v[90:97], v[82:89], v[0:7]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[90:93], v193 offset:9280
ds_load_b128 v[94:97], v193 offset:9312
v_wmma_f32_16x16x32_bf16 v[48:55], v[152:159], v[120:127], v[48:55]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[152:155], v194 offset:4608
ds_load_b128 v[156:159], v194 offset:4640
v_wmma_f32_16x16x32_bf16 v[16:23], v[168:175], v[82:89], v[16:23]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[82:85], v194 offset:9280
ds_load_b128 v[86:89], v194 offset:9312
v_wmma_f32_16x16x32_bf16 v[8:15], v[136:143], v[176:183], v[8:15]
v_wmma_f32_16x16x32_bf16 v[0:7], v[136:143], v[120:127], v[0:7]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[136:139], v194
ds_load_b128 v[140:143], v194 offset:32
v_wmma_f32_16x16x32_bf16 v[16:23], v[64:71], v[120:127], v[16:23]
ds_load_b128 v[114:117], v194 offset:13824
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[118:121], v194 offset:13856
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[48:55], v[106:113], v[72:79], v[48:55]
v_wmma_f32_16x16x32_bf16 v[32:39], v[106:113], v[160:167], v[32:39]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[106:109], v194 offset:13888
ds_load_b128 v[110:113], v194 offset:13920
s_wait_dscnt 0x0
s_barrier_signal -1
v_wmma_f32_16x16x32_bf16 v[24:31], v[168:175], v[98:105], v[24:31]
s_barrier_wait -1
s_delay_alu instid0(TRANS32_DEP_1)
v_wmma_f32_16x16x32_bf16 v[24:31], v[64:71], v[176:183], v[24:31]
v_wmma_f32_16x16x32_bf16 v[40:47], v[136:143], v[72:79], v[40:47]
v_wmma_f32_16x16x32_bf16 v[0:7], v[152:159], v[72:79], v[0:7]
v_wmma_f32_16x16x32_bf16 v[16:23], v[114:121], v[72:79], v[16:23]
v_wmma_f32_16x16x32_bf16 v[56:63], v[136:143], v[160:167], v[56:63]
v_wmma_f32_16x16x32_bf16 v[8:15], v[152:159], v[160:167], v[8:15]
v_wmma_f32_16x16x32_bf16 v[24:31], v[114:121], v[160:167], v[24:31]
v_wmma_f32_16x16x32_bf16 v[40:47], v[144:151], v[128:135], v[40:47]
v_nop
v_nop
v_nop
v_nop
s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v40, v40, v41
v_wmma_f32_16x16x32_bf16 v[0:7], v[184:191], v[128:135], v[0:7]
v_cvt_pk_bf16_f32 v41, v42, v43
v_cvt_pk_bf16_f32 v42, v44, v45
v_cvt_pk_bf16_f32 v43, v46, v47
v_wmma_f32_16x16x32_bf16 v[48:55], v[82:89], v[128:135], v[48:55]
s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v0, v0, v1
v_cvt_pk_bf16_f32 v1, v2, v3
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_2) | instid1(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v2, v4, v5
v_cvt_pk_bf16_f32 v3, v6, v7
v_wmma_f32_16x16x32_bf16 v[16:23], v[106:113], v[128:135], v[16:23]
v_cvt_pk_bf16_f32 v48, v48, v49
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_3) | instid1(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v49, v50, v51
v_cvt_pk_bf16_f32 v50, v52, v53
v_cvt_pk_bf16_f32 v51, v54, v55
v_wmma_f32_16x16x32_bf16 v[56:63], v[144:151], v[90:97], v[56:63]
v_cvt_pk_bf16_f32 v4, v16, v17
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_3) | instid1(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v5, v18, v19
v_cvt_pk_bf16_f32 v6, v20, v21
v_cvt_pk_bf16_f32 v7, v22, v23
v_wmma_f32_16x16x32_bf16 v[8:15], v[184:191], v[90:97], v[8:15]
v_cvt_pk_bf16_f32 v52, v56, v57
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_3) | instid1(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v53, v58, v59
v_cvt_pk_bf16_f32 v54, v60, v61
v_cvt_pk_bf16_f32 v55, v62, v63
v_wmma_f32_16x16x32_bf16 v[32:39], v[82:89], v[90:97], v[32:39]
v_cvt_pk_bf16_f32 v8, v8, v9
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_3) | instid1(TRANS32_DEP_2)
v_cvt_pk_bf16_f32 v9, v10, v11
v_cvt_pk_bf16_f32 v10, v12, v13
v_cvt_pk_bf16_f32 v11, v14, v15
v_wmma_f32_16x16x32_bf16 v[24:31], v[106:113], v[90:97], v[24:31]
v_cvt_pk_bf16_f32 v12, v32, v33
s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_2) | instid1(TRANS32_DEP_1)
v_cvt_pk_bf16_f32 v13, v34, v35
v_cvt_pk_bf16_f32 v14, v36, v37
v_cvt_pk_bf16_f32 v15, v38, v39
v_cvt_pk_bf16_f32 v16, v24, v25
s_delay_alu instid0(TRANS32_DEP_1) | instskip(NEXT) | instid1(TRANS32_DEP_1)
v_cvt_pk_bf16_f32 v17, v26, v27
v_cvt_pk_bf16_f32 v18, v28, v29
v_cvt_pk_bf16_f32 v19, v30, v31
s_wait_alu depctr_va_vdst(14)
ds_store_b128 v80, v[40:43]
ds_store_b128 v80, v[0:3] offset:64
ds_store_b128 v80, v[48:51] offset:128
ds_store_b128 v80, v[4:7] offset:192
s_wait_alu depctr_va_vdst(13)
ds_store_b128 v80, v[52:55] offset:17408
s_wait_alu depctr_va_vdst(8)
ds_store_b128 v80, v[8:11] offset:17472
s_wait_alu depctr_va_vdst(4)
ds_store_b128 v80, v[12:15] offset:17536
s_wait_alu depctr_va_vdst(0)
ds_store_b128 v80, v[16:19] offset:17600
s_wait_dscnt 0x0
s_barrier_signal -1
s_barrier_wait -1
tensor_store_from_lds s[8:11], s[12:19]
s_wait_tensorcnt 0x0
s_barrier_signal -1
s_barrier_wait -1
s_endpgm
"""
