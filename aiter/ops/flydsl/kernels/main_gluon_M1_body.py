# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Complete frozen main assembler, independently compiled by FlyDSL."""

NATIVE_BODY = r"""
s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 25, 1), 1
s_mov_b64 s[64:65], 0
v_nop
global_prefetch_b8 v0, s[64:65] scope:SCOPE_SE
s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2
s_mov_b32 s29, s11
s_mov_b32 s21, s10
s_mov_b32 s14, s9
s_lshl_b32 s10, ttmp9, 4
s_mov_b32 s0, -1
s_mul_i32 s16, s11, s10
s_ashr_i32 s1, s21, 31
s_sub_co_i32 s15, s8, s10
s_ashr_i32 s9, s11, 31
s_add_co_i32 s11, s14, 0x1ff
s_ashr_i32 s17, s16, 31
s_ashr_i32 s13, s11, 31
s_lshl_b64 s[16:17], s[16:17], 1
s_lshr_b32 s13, s13, 23
s_add_nc_u64 s[38:39], s[4:5], s[16:17]
s_add_co_i32 s4, s11, s13
v_and_b32_e32 v1, 16, v0
s_ashr_i32 s5, s4, 9
s_cmp_gt_i32 s11, 0x3ff
s_cbranch_scc1 .Lp0103_gluon_M1_bb0_2
v_and_b32_e32 v10, 16, v0
s_mov_b32 s0, 0
.Lp0103_gluon_M1_bb0_2:
s_and_b32 s22, s1, 0xffff
s_bitset1_b32 s3, 31
s_and_b32 s30, s9, 0xffff
s_bitset1_b32 s39, 31
s_and_b32 s4, s15, 0xffff0000
s_add_co_i32 s5, s5, -1
s_and_b32 s0, s0, exec_lo
s_cselect_b32 s0, 1, 0
v_mov_b32_e32 v9, 0
s_cmp_lg_u32 s0, 1
s_cbranch_scc1 .Lp0103_gluon_M1_bb0_5
s_mov_b32 s20, 16
s_lshr_b64 s[24:25], s[14:15], 16
v_lshlrev_b32_e32 v3, 10, v0
s_lshl_b32 s17, s14, 16
v_mov_b32_e32 v2, 0
s_lshr_b32 s11, s14, 16
s_mov_b32 s1, 0
s_brev_b32 s19, 64
s_mov_b32 s16, 0x7d10000
s_mov_b32 s0, 1
s_max_i32 s9, s5, 1
s_movk_i32 s37, 0x40f0
s_or_b32 s18, s11, 0x10000
s_mov_b32 s23, s1
s_lshr_b32 s11, s24, 16
s_lshl_b32 s34, s24, 16
s_mov_b32 s24, s16
s_mov_b32 s25, s17
s_mov_b32 s28, s20
s_mov_b32 s31, s1
s_or_b32 s11, s11, s4
v_and_b32_e32 v10, 0x3c00, v3
s_max_i32 s35, s11, 0
v_dual_mov_b32 v3, v2 :: v_dual_mov_b32 v4, v2
v_dual_mov_b32 v5, v2 :: v_dual_mov_b32 v6, v2
v_dual_mov_b32 v7, v2 :: v_dual_mov_b32 v8, v2
v_mov_b32_e32 v9, v2
v_or_b32_e32 v11, v10, v1
s_lshr_b64 s[26:27], s[34:35], 16
v_lshrrev_b32_e32 v10, 6, v10
s_lshr_b32 s11, s35, 16
s_or_b32 s27, s11, 0x2000000
v_add3_u32 v10, v11, v10, 0
.Lp0103_gluon_M1_bb0_4:
tensor_load_to_lds s[0:3], s[16:23]
s_mov_b32 s36, s0
s_add_nc_u64 s[2:3], s[2:3], 0x400
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[24:31]
s_add_co_i32 s9, s9, -1
s_add_nc_u64 s[38:39], s[38:39], 0x400
s_cmp_lg_u32 s9, 0
s_wait_tensorcnt 0x0
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[12:15], v10
ds_load_b128 v[16:19], v10 offset:32
ds_load_b128 v[20:23], v10 offset:16624
ds_load_b128 v[24:27], v10 offset:16656
ds_load_b128 v[28:31], v10 offset:64
ds_load_b128 v[32:35], v10 offset:96
ds_load_b128 v[36:39], v10 offset:16688
ds_load_b128 v[40:43], v10 offset:16720
ds_load_b128 v[44:47], v10 offset:128
ds_load_b128 v[48:51], v10 offset:160
ds_load_b128 v[52:55], v10 offset:192
ds_load_b128 v[56:59], v10 offset:224
ds_load_b128 v[60:63], v10 offset:256
ds_load_b128 v[64:67], v10 offset:288
ds_load_b128 v[68:71], v10 offset:320
ds_load_b128 v[72:75], v10 offset:352
ds_load_b128 v[76:79], v10 offset:384
ds_load_b128 v[80:83], v10 offset:416
ds_load_b128 v[84:87], v10 offset:448
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[20:27], v[12:19], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[12:15], v10 offset:16752
ds_load_b128 v[16:19], v10 offset:16784
ds_load_b128 v[88:91], v10 offset:480
ds_load_b128 v[20:23], v10 offset:512
ds_load_b128 v[24:27], v10 offset:544
ds_load_b128 v[92:95], v10 offset:576
ds_load_b128 v[96:99], v10 offset:608
s_wait_dscnt 0x12
v_wmma_f32_16x16x32_bf16 v[2:9], v[36:43], v[28:35], v[2:9]
ds_load_b128 v[100:103], v10 offset:16816
ds_load_b128 v[104:107], v10 offset:16848
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[28:31], v10 offset:640
ds_load_b128 v[32:35], v10 offset:672
ds_load_b128 v[36:39], v10 offset:704
ds_load_b128 v[40:43], v10 offset:736
ds_load_b128 v[108:111], v10 offset:768
ds_load_b128 v[112:115], v10 offset:800
ds_load_b128 v[116:119], v10 offset:832
ds_load_b128 v[120:123], v10 offset:864
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[12:19], v[44:51], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[12:15], v10 offset:16880
ds_load_b128 v[16:19], v10 offset:16912
ds_load_b128 v[44:47], v10 offset:896
ds_load_b128 v[48:51], v10 offset:928
ds_load_b128 v[124:127], v10 offset:960
ds_load_b128 v[128:131], v10 offset:992
ds_load_b128 v[132:135], v10 offset:16944
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[100:107], v[52:59], v[2:9]
ds_load_b128 v[136:139], v10 offset:16976
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[52:55], v10 offset:17008
ds_load_b128 v[56:59], v10 offset:17040
ds_load_b128 v[100:103], v10 offset:17072
ds_load_b128 v[104:107], v10 offset:17104
ds_load_b128 v[140:143], v10 offset:17136
ds_load_b128 v[144:147], v10 offset:17168
ds_load_b128 v[148:151], v10 offset:17200
ds_load_b128 v[152:155], v10 offset:17232
ds_load_b128 v[156:159], v10 offset:17264
s_wait_dscnt 0xf
v_wmma_f32_16x16x32_bf16 v[2:9], v[12:19], v[60:67], v[2:9]
ds_load_b128 v[160:163], v10 offset:17296
ds_load_b128 v[164:167], v10 offset:17328
ds_load_b128 v[168:171], v10 offset:17360
ds_load_b128 v[172:175], v10 offset:17392
ds_load_b128 v[176:179], v10 offset:17424
ds_load_b128 v[180:183], v10 offset:17456
ds_load_b128 v[184:187], v10 offset:17488
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[132:139], v[68:75], v[2:9]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[12:15], v10 offset:17520
ds_load_b128 v[16:19], v10 offset:17552
ds_load_b128 v[60:63], v10 offset:17584
ds_load_b128 v[64:67], v10 offset:17616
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
s_cbranch_scc1 .Lp0103_gluon_M1_bb0_4
s_branch .Lp0103_gluon_M1_bb0_6
.Lp0103_gluon_M1_bb0_5:
v_dual_mov_b32 v8, v9 :: v_dual_mov_b32 v7, v9
v_dual_mov_b32 v6, v9 :: v_dual_mov_b32 v5, v9
v_dual_mov_b32 v4, v9 :: v_dual_mov_b32 v3, v9
v_dual_mov_b32 v2, v9 :: v_dual_mov_b32 v1, v10
.Lp0103_gluon_M1_bb0_6:
s_lshl_b32 s5, s5, 9
s_mov_b32 s20, 16
s_mov_b32 s1, 0
s_mov_b32 s0, 1
s_brev_b32 s19, 64
s_mov_b32 s16, 0x7d10000
s_sub_co_i32 s14, s14, s5
s_mov_b32 s23, s1
s_max_i32 s5, s14, 0
s_movk_i32 s37, 0x40f0
s_lshl_b32 s17, s5, 16
s_lshr_b32 s5, s5, 16
s_lshr_b64 s[24:25], s[14:15], 16
s_or_b32 s18, s5, 0x10000
s_lshr_b32 s5, s24, 16
tensor_load_to_lds s[0:3], s[16:23]
s_wait_alu depctr_vm_vsrc(0)
v_dual_lshrrev_b32 v10, 1, v1 :: v_dual_bitop2_b32 v0, 15, v0 bitop3:0x40
v_mul_lo_u32 v11, s12, v0
v_lshl_or_b32 v1, v0, 10, v1
v_dual_lshlrev_b32 v12, 4, v0 :: v_dual_bitop2_b32 v13, s10, v10 bitop3:0x54
v_cmp_eq_u32_e32 vcc_lo, 0, v0
v_add_lshl_u32 v0, v11, v10, 1
v_add3_u32 v1, v1, v12, 0
v_cmp_gt_i32_e64 s2, s8, v13
s_and_b32 vcc_lo, vcc_lo, s2
s_or_b32 s5, s5, s4
s_and_b32 s2, s14, 0xffff
s_max_i32 s3, s5, 0
s_lshl_b32 s4, s24, 16
s_mov_b32 s36, s0
s_or_b32 s4, s4, s2
s_lshr_b32 s0, s3, 16
s_max_i32 s2, s4, 0
s_mov_b32 s21, s29
s_lshr_b64 s[18:19], s[2:3], 16
v_cndmask_b32_e32 v178, 0x80000000, v0, vcc_lo
s_lshl_b32 s17, s2, 16
s_or_b32 s19, s0, 0x2000000
s_mov_b32 s22, s30
s_ashr_i32 s11, s10, 31
s_wait_tensorcnt 0xa
tensor_load_to_lds s[36:39], s[16:23]
s_mov_b32 s2, 0xffffff
s_lshl_b64 s[4:5], s[10:11], 1
s_mov_b32 s3, s1
s_add_nc_u64 s[0:1], s[6:7], s[4:5]
s_or_b64 s[0:1], s[0:1], 0xfc00000000000000
s_wait_tensorcnt 0x0
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[10:13], v1
ds_load_b128 v[14:17], v1 offset:32
ds_load_b128 v[18:21], v1 offset:16624
ds_load_b128 v[22:25], v1 offset:16656
ds_load_b128 v[26:29], v1 offset:64
ds_load_b128 v[30:33], v1 offset:96
ds_load_b128 v[34:37], v1 offset:16688
ds_load_b128 v[38:41], v1 offset:16720
ds_load_b128 v[42:45], v1 offset:128
ds_load_b128 v[46:49], v1 offset:160
ds_load_b128 v[50:53], v1 offset:192
ds_load_b128 v[54:57], v1 offset:224
ds_load_b128 v[58:61], v1 offset:256
ds_load_b128 v[62:65], v1 offset:288
ds_load_b128 v[66:69], v1 offset:320
ds_load_b128 v[70:73], v1 offset:352
ds_load_b128 v[74:77], v1 offset:384
ds_load_b128 v[78:81], v1 offset:416
ds_load_b128 v[82:85], v1 offset:448
ds_load_b128 v[86:89], v1 offset:480
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[10:17], v[2:9]
s_wait_dscnt 0xc
v_wmma_f32_16x16x32_bf16 v[2:9], v[34:41], v[26:33], v[2:9]
s_wait_alu depctr_va_vdst(1)
ds_load_b128 v[10:13], v1 offset:16752
ds_load_b128 v[14:17], v1 offset:16784
ds_load_b128 v[18:21], v1 offset:16816
ds_load_b128 v[22:25], v1 offset:16848
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[26:29], v1 offset:512
ds_load_b128 v[30:33], v1 offset:544
ds_load_b128 v[34:37], v1 offset:576
ds_load_b128 v[38:41], v1 offset:608
ds_load_b128 v[90:93], v1 offset:640
ds_load_b128 v[94:97], v1 offset:672
ds_load_b128 v[98:101], v1 offset:704
ds_load_b128 v[102:105], v1 offset:736
ds_load_b128 v[106:109], v1 offset:768
ds_load_b128 v[110:113], v1 offset:800
ds_load_b128 v[114:117], v1 offset:832
ds_load_b128 v[118:121], v1 offset:864
ds_load_b128 v[122:125], v1 offset:896
ds_load_b128 v[126:129], v1 offset:928
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[42:49], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v1 offset:16880
ds_load_b128 v[14:17], v1 offset:16912
ds_load_b128 v[42:45], v1 offset:960
ds_load_b128 v[46:49], v1 offset:992
ds_load_b128 v[130:133], v1 offset:16944
ds_load_b128 v[134:137], v1 offset:16976
ds_load_b128 v[138:141], v1 offset:17008
s_wait_dscnt 0x15
v_wmma_f32_16x16x32_bf16 v[2:9], v[18:25], v[50:57], v[2:9]
ds_load_b128 v[142:145], v1 offset:17040
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[18:21], v1 offset:17072
ds_load_b128 v[22:25], v1 offset:17104
ds_load_b128 v[50:53], v1 offset:17136
ds_load_b128 v[54:57], v1 offset:17168
ds_load_b128 v[146:149], v1 offset:17200
ds_load_b128 v[150:153], v1 offset:17232
ds_load_b128 v[154:157], v1 offset:17264
ds_load_b128 v[158:161], v1 offset:17296
ds_load_b128 v[162:165], v1 offset:17328
ds_load_b128 v[166:169], v1 offset:17360
s_wait_dscnt 0x10
v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[58:65], v[2:9]
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[10:13], v1 offset:17392
ds_load_b128 v[14:17], v1 offset:17424
ds_load_b128 v[58:61], v1 offset:17456
ds_load_b128 v[62:65], v1 offset:17488
ds_load_b128 v[170:173], v1 offset:17520
s_wait_dscnt 0x11
v_wmma_f32_16x16x32_bf16 v[2:9], v[130:137], v[66:73], v[2:9]
ds_load_b128 v[174:177], v1 offset:17552
s_wait_alu depctr_va_vdst(0)
ds_load_b128 v[66:69], v1 offset:17584
ds_load_b128 v[70:73], v1 offset:17616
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
buffer_store_b128 v[0:3], v178, s[0:3], null offen
s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
s_endpgm
"""
