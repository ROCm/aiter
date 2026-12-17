// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

// Two groups of four waves share Q (32 heads x 512) and take even/odd
// 64-key tiles. After setup, the odd group waits one barrier so QK/PV
// overlaps peer softmax. Each phase barrier publishes P and the rescale
// flag and swaps roles. A rescale adds two barriers: maxima ready, then
// corrected P ready and flag clear. The final merge reuses retired KV space.
//
// LDS byte offsets: 0x00000 four 32 KiB KV slots (two per group),
// 0x20000 two four-tile index rings, 0x20800 two FP8 P tiles,
// 0x21800 wave maxima, 0x21c00 flags, 0x21c10 merge statistics,
// 0x21e00 temporary Q tile (narrow entries only).
//
// The +5.0 log2 bias (0x40a00000) gives FP8 P a 32x gain. The rescale
// threshold 8.4 (0x41066666) leaves headroom below E4M3 max (2^8.4 < 448).
// The wide bodies differ in KV cache hints. At index_count <= 0x480000
// (2048 x 2304, a small-batch tuning cutoff), all chunks use nt.
// Above it only the first 128 bytes per row use nt.

.text
.globl mla_hd512_fp8_pp
.p2align 8
.type mla_hd512_fp8_pp,@function
  mla_hd512_fp8_pp:
  s_load_dwordx8 s[64:71], s[0:1], 0x0
  s_load_dwordx8 s[48:55], s[0:1], 0x20
  s_load_dwordx4 s[56:59], s[0:1], 0x40
  v_and_b32 v1, 0x3f, v0
  v_lshrrev_b32 v232, 0x6, v0
  v_and_b32 v2, 0x1f, v1
  v_and_b32 v3, 0xf, v1
  v_readfirstlane_b32 s25, v232
  s_lshr_b32 s24, s25, 0x2
  s_and_b32 s25, s25, 0x3
  s_lshl_b32 s26, s24, 0x6
  s_mov_b32 s29, 0x0
  v_lshrrev_b32 v25, 0x3, v1
  s_lshl_b32 s37, s24, 0x2
  s_or_b32 s37, s37, s25
  s_lshr_b32 s38, s37, 0x1
  s_lshl_b32 s39, s38, 0xc
  s_and_b32 s38, s38, 0x1
  s_lshl_b32 s38, s38, 0x6
  s_and_b32 s37, s37, 0x1
  s_lshl_b32 s40, s37, 0xb
  s_add_u32 s40, s40, s39
  s_add_u32 s40, s40, 0x21e00
  s_lshl_b32 s37, s37, 0x8
  s_add_u32 s39, s39, s37
  v_and_b32 v232, 0x7, v1
  v_bfe_u32 v233, v1, 0x4, 0x2
  v_xor_b32 v232, v233, v232
  v_lshlrev_b32 v232, 0x4, v232
  v_xor_b32 v232, s38, v232
  v_lshl_add_u32 v232, v25, 0x9, v232
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s60, s2, 0x2
  s_load_dwordx2 s[60:61], s[70:71], s60
  s_mov_b64 s[4:5], s[64:65]
  s_lshl_b32 s62, s2, 0xe
  s_add_u32 s4, s4, s62
  s_addc_u32 s5, s5, 0x0
  s_and_b32 s5, s5, 0xffff
  s_mov_b32 s6, 0x4000
  s_mov_b32 s7, 0x20000
  s_mov_b32 m0, s40
  v_add_u32 v232, s39, v232
  buffer_load_dwordx4 v232, s[4:7], 0x0 offen lds
  s_add_u32 m0, s40, 0x400
  v_add_u32 v232, 0x80, v232
  buffer_load_dwordx4 v232, s[4:7], 0x0 offen lds
  s_mov_b64 s[16:17], s[66:67]
  s_mov_b64 s[12:13], s[68:69]
  s_and_b32 s17, s17, 0xffff
  s_mov_b32 s18, s56
  s_mov_b32 s19, 0x20000
  s_lshl_b32 s62, s58, 0x10
  s_or_b32 s17, s17, s62
  s_waitcnt lgkmcnt(0)
  s_max_i32 s60, s60, 0x0
  s_max_i32 s61, s61, 0x0
  s_min_u32 s60, s60, s59
  s_min_u32 s61, s61, s59
  s_sub_u32 s27, s61, s60
  s_max_i32 s27, s27, 0x0
  s_mov_b32 s61, 0x0
  s_lshl_b64 s[60:61], s[60:61], 0x2
  s_add_u32 s12, s12, s60
  s_addc_u32 s13, s13, s61
  s_lshl_b32 s62, s27, 0x2
  s_and_b32 s13, s13, 0xffff
  s_mov_b32 s14, s62
  s_mov_b32 s15, 0x20000
  s_add_u32 s28, s27, 0x7f
  s_and_b32 s28, s28, -0x80
  s_add_u32 s28, s28, s26
  s_load_dword s32, s[52:53], 0x0
  s_load_dword s33, s[54:55], 0x0
  s_lshl_b32 s37, s25, 0x7
  s_add_u32 s37, s26, s37
  s_cmp_lt_u32 s37, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_seed_spread_done
  s_lshl_b32 s37, s37, 0x2
  s_lshl_b32 s38, s24, 0xa
  s_lshl_b32 s39, s25, 0x8
  s_add_u32 s38, s38, s39
  s_add_u32 m0, s38, 0x20000
  v_lshl_add_u32 v232, v1, 0x2, s37
  buffer_load_dword v232, s[12:15], 0x0 offen lds
  .Lmla_hd512_fp8_pp_seed_spread_done:
  s_lshl_b32 s31, s25, 0x7
  s_lshl_b32 s37, s24, 0x10
  s_lshl_b32 s38, s25, 0xa
  s_add_u32 s30, s37, s38
  v_lshrrev_b32 v4, 0x4, v1
  v_lshlrev_b32 v4, 0x2, v4
  v_lshrrev_b32 v26, 0x5, v1
  v_and_b32 v232, 0x7, v3
  v_lshrrev_b32 v233, 0x1, v232
  v_lshlrev_b32 v234, 0x7, v232
  v_and_b32 v235, 0x8, v3
  v_lshlrev_b32 v236, 0x9, v235
  v_lshrrev_b32 v235, 0x1, v235
  v_or_b32 v233, v235, v233
  v_add_u32 v234, v236, v234
  s_lshl_b32 s38, s25, 0xd
  s_add_u32 s38, s38, s37
  v_add_u32 v234, s38, v234
  v_lshrrev_b32 v235, 0x1, v4
  v_or_b32 v8, 0x0, v235
  v_xor_b32 v8, v233, v8
  v_lshl_add_u32 v8, v8, 0x4, v234
  v_or_b32 v9, 0x1, v235
  v_xor_b32 v9, v233, v9
  v_lshl_add_u32 v9, v9, 0x4, v234
  v_and_b32 v232, 0xe, v3
  v_lshlrev_b32 v232, 0x6, v232
  v_and_b32 v233, 0x1, v1
  v_lshl_add_u32 v232, v233, 0x3, v232
  v_lshl_add_u32 v232, v26, 0xe, v232
  v_add_u32 v232, s30, v232
  v_bfe_u32 v233, v3, 0x2, 0x2
  v_bfe_u32 v234, v1, 0x4, 0x1
  v_xor_b32 v233, v234, v233
  v_xor_b32 v10, 0x0, v233
  v_lshl_add_u32 v10, v10, 0x4, v232
  v_xor_b32 v11, 0x2, v233
  v_lshl_add_u32 v11, v11, 0x4, v232
  s_mov_b32 s30, s38
  v_lshrrev_b32 v25, 0x3, v1
  v_and_b32 v232, 0x7, v1
  v_bfe_u32 v233, v1, 0x4, 0x2
  v_xor_b32 v232, v233, v232
  v_lshlrev_b32 v29, 0x4, v232
  v_xor_b32 v31, 0x40, v29
  s_lshl_b32 s37, s24, 0xa
  s_add_u32 s37, s37, 0x20000
  s_lshl_b32 s38, s25, 0x6
  s_add_u32 s38, s38, s37
  v_lshl_add_u32 v6, v4, 0x2, s38
  v_lshl_add_u32 v5, v25, 0x2, s38
  s_lshl_b32 s37, s24, 0xb
  s_add_u32 s37, s37, 0x20800
  s_lshl_b32 s38, s25, 0x8
  s_add_u32 s38, s37, s38
  v_lshl_add_u32 v12, v3, 0x4, s38
  v_add_u32 v12, v4, v12
  v_lshl_add_u32 v13, v26, 0x5, v3
  v_and_b32 v232, 0x10, v2
  v_lshl_add_u32 v13, v232, 0x2, v13
  v_lshl_add_u32 v13, v13, 0x4, s37
  v_add_u32 v14, 0x100, v13
  s_lshl_b32 s37, s24, 0x9
  s_add_u32 s37, s37, 0x21800
  v_lshl_add_u32 v16, v3, 0x4, s37
  s_lshl_b32 s37, s25, 0x2
  v_add_u32 v15, s37, v16
  s_mov_b32 s37, 0x21c00
  v_mov_b32 v17, s24
  v_lshl_add_u32 v17, v17, 0x2, s37
  v_xor_b32 v18, 0x4, v17
  s_mov_b64 s[8:9], s[48:49]
  s_mov_b64 s[20:21], s[50:51]
  s_lshl_b32 s62, s2, 0xf
  s_add_u32 s8, s8, s62
  s_addc_u32 s9, s9, 0x0
  s_and_b32 s9, s9, 0xffff
  s_mov_b32 s10, 0x8000
  s_mov_b32 s11, 0x20000
  s_or_b32 s62, s20, s21
  s_cmp_eq_u32 s62, 0x0
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_no_lse_descriptor
  s_lshl_b32 s62, s2, 0x7
  s_add_u32 s20, s20, s62
  s_addc_u32 s21, s21, 0x0
  .Lmla_hd512_fp8_pp_no_lse_descriptor:
  s_and_b32 s21, s21, 0xffff
  s_mov_b32 s22, 0x80
  s_mov_b32 s23, 0x20000
  .Lmla_hd512_fp8_pp_shared_body:
  v_mov_b64 v[96:97], 0x0
  v_mov_b64 v[98:99], 0x0
  v_mov_b64 v[100:101], 0x0
  v_mov_b64 v[102:103], 0x0
  v_mov_b64 v[104:105], 0x0
  v_mov_b64 v[106:107], 0x0
  v_mov_b64 v[108:109], 0x0
  v_mov_b64 v[110:111], 0x0
  v_mov_b64 v[112:113], 0x0
  v_mov_b64 v[114:115], 0x0
  v_mov_b64 v[116:117], 0x0
  v_mov_b64 v[118:119], 0x0
  v_mov_b64 v[120:121], 0x0
  v_mov_b64 v[122:123], 0x0
  v_mov_b64 v[124:125], 0x0
  v_mov_b64 v[126:127], 0x0
  v_mov_b64 v[128:129], 0x0
  v_mov_b64 v[130:131], 0x0
  v_mov_b64 v[132:133], 0x0
  v_mov_b64 v[134:135], 0x0
  v_mov_b64 v[136:137], 0x0
  v_mov_b64 v[138:139], 0x0
  v_mov_b64 v[140:141], 0x0
  v_mov_b64 v[142:143], 0x0
  v_mov_b64 v[144:145], 0x0
  v_mov_b64 v[146:147], 0x0
  v_mov_b64 v[148:149], 0x0
  v_mov_b64 v[150:151], 0x0
  v_mov_b64 v[152:153], 0x0
  v_mov_b64 v[154:155], 0x0
  v_mov_b64 v[156:157], 0x0
  v_mov_b64 v[158:159], 0x0
  v_mov_b64 v[208:209], 0x0
  v_mov_b32 v21, 0xff800000
  v_mov_b32 v23, 0x0
  v_mov_b32 v22, 0xff800000
  v_mov_b32 v24, 0x0
  v_mov_b32 v27, 0xff800000
  s_mov_b32 s34, 0xff800000
  v_mov_b32 v7, 0x80000000
  s_mov_b32 s46, 0x0
  s_cmp_eq_u32 s25, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_seed_flags_done
  s_and_saveexec_b64 s[42:43], 0x1
  v_mov_b32 v232, 0x0
  ds_write_b32 v17, v232
  s_mov_b64 exec, s[42:43]
  .Lmla_hd512_fp8_pp_seed_flags_done:
  s_waitcnt vmcnt(0) & lgkmcnt(0)
  v_mov_b32 v232, s57
  v_mul_f32 v232, s32, v232
  v_mul_f32 v232, s33, v232
  s_nop 0
  v_readfirstlane_b32 s32, v232
  s_barrier
  s_cmp_lt_u32 s26, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_seed_kv_done
  s_add_u32 s37, s29, 0x0
  s_and_b32 s37, s37, 0x3ff
  v_add_u32 v238, s37, v5
  s_add_u32 s36, s26, 0x0
  s_sub_u32 s36, s27, s36
  s_xor_b32 s35, s30, 0x0
  ds_read2_b32 v[220:221], v238 offset0:0 offset1:8
  s_waitcnt lgkmcnt(0)
  s_cmp_ge_u32 s36, 0x40
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_seed_gather_full
  s_lshl_b32 s37, s25, 0x4
  v_add_u32 v232, 0x0, v25
  v_add_u32 v232, s37, v232
  v_cmp_gt_u32 vcc, s36, v232
  v_cndmask_b32 v220, -0x1, v220, vcc
  v_add_u32 v232, 0x8, v25
  v_add_u32 v232, s37, v232
  v_cmp_gt_u32 vcc, s36, v232
  v_cndmask_b32 v221, -0x1, v221, vcc
  .Lmla_hd512_fp8_pp_seed_gather_full:
  s_lshl_b32 s56, s24, 0x10
  s_lshl_b32 s57, s25, 0xd
  s_add_u32 s56, s56, s57
  s_sub_u32 s56, 0x21e00, s56
  v_add_u32 v240, s56, v8
  v_add_u32 v241, s56, v9
  s_mov_b32 s60, 0x80
  s_mov_b32 s61, 0x100
  s_mov_b32 s62, 0x180
  s_add_u32 m0, s35, 0x0
  v_mov_b32 v28, v220
  buffer_load_dwordx4 v[28:29], s[16:19], 0x0 idxen offen lds
  ds_read_b128 v[32:35], v240 offset:0
  ds_read_b128 v[36:39], v241 offset:0
  s_add_u32 m0, s35, 0x1000
  v_mov_b32 v30, v221
  buffer_load_dwordx4 v[30:31], s[16:19], 0x0 idxen offen lds
  ds_read_b128 v[40:43], v240 offset:1024
  ds_read_b128 v[44:47], v241 offset:1024
  s_add_u32 m0, s35, 0x400
  s_nop 0
  buffer_load_dwordx4 v[28:29], s[16:19], s60 idxen offen lds
  ds_read_b128 v[48:51], v240 offset:2048
  ds_read_b128 v[52:55], v241 offset:2048
  s_add_u32 m0, s35, 0x1400
  s_nop 0
  buffer_load_dwordx4 v[30:31], s[16:19], s60 idxen offen lds
  ds_read_b128 v[56:59], v240 offset:3072
  ds_read_b128 v[60:63], v241 offset:3072
  s_add_u32 m0, s35, 0x800
  s_nop 0
  buffer_load_dwordx4 v[28:29], s[16:19], s61 idxen offen lds
  ds_read_b128 v[64:67], v240 offset:8192
  ds_read_b128 v[68:71], v241 offset:8192
  s_add_u32 m0, s35, 0x1800
  s_nop 0
  buffer_load_dwordx4 v[30:31], s[16:19], s61 idxen offen lds
  ds_read_b128 v[72:75], v240 offset:9216
  ds_read_b128 v[76:79], v241 offset:9216
  s_add_u32 m0, s35, 0xc00
  s_nop 0
  buffer_load_dwordx4 v[28:29], s[16:19], s62 idxen offen lds
  ds_read_b128 v[80:83], v240 offset:10240
  ds_read_b128 v[84:87], v241 offset:10240
  s_add_u32 m0, s35, 0x1c00
  s_nop 0
  buffer_load_dwordx4 v[30:31], s[16:19], s62 idxen offen lds
  ds_read_b128 v[88:91], v240 offset:11264
  ds_read_b128 v[92:95], v241 offset:11264
  .Lmla_hd512_fp8_pp_seed_kv_done:
  s_cmp_eq_u32 s24, 0x0
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_seed_qk
  s_barrier
  .Lmla_hd512_fp8_pp_seed_qk:
  s_setprio 1
  s_cmp_lt_u32 s26, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_seed_qk_done
  s_add_u32 s37, s26, 0x80
  s_cmp_lt_u32 s37, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_seed_qk_last
  s_add_u32 s37, s29, 0x100
  s_and_b32 s37, s37, 0x3ff
  v_add_u32 v238, s37, v5
  s_add_u32 s36, s26, 0x80
  s_sub_u32 s36, s27, s36
  s_xor_b32 s35, s30, 0x8000
  ds_read2_b32 v[220:221], v238 offset0:0 offset1:8
  v_add_u32 v232, s29, v6
  ds_read_b128 v[228:231], v232
  s_waitcnt vmcnt(6)
  ds_read_b128 v[176:179], v8 offset:0
  ds_read_b128 v[180:183], v9 offset:0
  s_waitcnt lgkmcnt(0)
  s_cmp_ge_u32 s36, 0x40
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_stripe_seed_refill_full
  s_lshl_b32 s37, s25, 0x4
  v_add_u32 v232, 0x0, v25
  v_add_u32 v232, s37, v232
  v_cmp_gt_u32 vcc, s36, v232
  v_cndmask_b32 v220, -0x1, v220, vcc
  v_add_u32 v232, 0x8, v25
  v_add_u32 v232, s37, v232
  v_cmp_gt_u32 vcc, s36, v232
  v_cndmask_b32 v221, -0x1, v221, vcc
  .Lmla_hd512_fp8_pp_stripe_seed_refill_full:
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[176:183], v[32:39], 0x0
  s_add_u32 m0, s35, 0x0
  v_mov_b32 v28, v220
  buffer_load_dwordx4 v[28:29], s[16:19], 0x0 idxen offen lds
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[176:183], v[64:71], 0x0
  s_add_u32 m0, s35, 0x400
  s_nop 0
  buffer_load_dwordx4 v[28:29], s[16:19], s60 idxen offen lds
  s_waitcnt vmcnt(6)
  ds_read_b128 v[184:187], v8 offset:1024
  ds_read_b128 v[188:191], v9 offset:1024
  s_waitcnt lgkmcnt(0)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[184:191], v[40:47], v[200:203]
  s_add_u32 m0, s35, 0x800
  s_nop 0
  buffer_load_dwordx4 v[28:29], s[16:19], s61 idxen offen lds
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[184:191], v[72:79], v[204:207]
  s_add_u32 m0, s35, 0xc00
  s_nop 0
  buffer_load_dwordx4 v[28:29], s[16:19], s62 idxen offen lds
  s_waitcnt vmcnt(6)
  ds_read_b128 v[192:195], v8 offset:2048
  ds_read_b128 v[196:199], v9 offset:2048
  s_waitcnt lgkmcnt(0)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[192:199], v[48:55], v[200:203]
  s_add_u32 m0, s35, 0x1000
  v_mov_b32 v30, v221
  buffer_load_dwordx4 v[30:31], s[16:19], 0x0 idxen offen lds
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[192:199], v[80:87], v[204:207]
  s_add_u32 m0, s35, 0x1400
  s_nop 0
  buffer_load_dwordx4 v[30:31], s[16:19], s60 idxen offen lds
  s_waitcnt vmcnt(6)
  ds_read_b128 v[176:179], v8 offset:3072
  ds_read_b128 v[180:183], v9 offset:3072
  s_waitcnt lgkmcnt(0)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[176:183], v[56:63], v[200:203]
  s_add_u32 m0, s35, 0x1800
  s_nop 0
  buffer_load_dwordx4 v[30:31], s[16:19], s61 idxen offen lds
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[176:183], v[88:95], v[204:207]
  s_add_u32 m0, s35, 0x1c00
  s_nop 0
  buffer_load_dwordx4 v[30:31], s[16:19], s62 idxen offen lds
  s_sub_u32 s37, s27, s26
  s_cmp_ge_u32 s37, 0x40
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_stripe_seed_mask_fill
  s_lshl_b32 s38, s25, 0x4
  v_add_u32 v232, s38, v4
  v_add_u32 v233, 0x0, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v228, -0x1, v228, vcc
  v_add_u32 v233, 0x1, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v229, -0x1, v229, vcc
  v_add_u32 v233, 0x2, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v230, -0x1, v230, vcc
  v_add_u32 v233, 0x3, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v231, -0x1, v231, vcc
  .Lmla_hd512_fp8_pp_stripe_seed_mask_fill:
  v_max3_u32 v232, v228, v229, v230
  v_max_u32 v232, v231, v232
  v_cmp_le_u32 vcc, s18, v232
  s_nop 0
  s_cbranch_vccz .Lmla_hd512_fp8_pp_stripe_seed_mask_fill_valid
  v_cmp_gt_u32 vcc, s18, v228
  v_cndmask_b32 v200, v27, v200, vcc
  v_cndmask_b32 v204, v27, v204, vcc
  v_cmp_gt_u32 vcc, s18, v229
  v_cndmask_b32 v201, v27, v201, vcc
  v_cndmask_b32 v205, v27, v205, vcc
  v_cmp_gt_u32 vcc, s18, v230
  v_cndmask_b32 v202, v27, v202, vcc
  v_cndmask_b32 v206, v27, v206, vcc
  v_cmp_gt_u32 vcc, s18, v231
  v_cndmask_b32 v203, v27, v203, vcc
  v_cndmask_b32 v207, v27, v207, vcc
  .Lmla_hd512_fp8_pp_stripe_seed_mask_fill_valid:
  s_branch .Lmla_hd512_fp8_pp_seed_max
  .Lmla_hd512_fp8_pp_seed_qk_last:
  v_add_u32 v232, s29, v6
  ds_read_b128 v[228:231], v232
  s_waitcnt vmcnt(6)
  ds_read_b128 v[176:179], v8 offset:0
  ds_read_b128 v[180:183], v9 offset:0
  s_waitcnt lgkmcnt(0)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[176:183], v[32:39], 0x0
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[176:183], v[64:71], 0x0
  s_waitcnt vmcnt(4)
  ds_read_b128 v[184:187], v8 offset:1024
  ds_read_b128 v[188:191], v9 offset:1024
  s_waitcnt lgkmcnt(0)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[184:191], v[40:47], v[200:203]
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[184:191], v[72:79], v[204:207]
  s_waitcnt vmcnt(2)
  ds_read_b128 v[192:195], v8 offset:2048
  ds_read_b128 v[196:199], v9 offset:2048
  s_waitcnt lgkmcnt(0)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[192:199], v[48:55], v[200:203]
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[192:199], v[80:87], v[204:207]
  s_waitcnt vmcnt(0)
  ds_read_b128 v[176:179], v8 offset:3072
  ds_read_b128 v[180:183], v9 offset:3072
  s_waitcnt lgkmcnt(0)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[176:183], v[56:63], v[200:203]
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[176:183], v[88:95], v[204:207]
  s_sub_u32 s37, s27, s26
  s_cmp_ge_u32 s37, 0x40
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_stripe_seed_mask_last
  s_lshl_b32 s38, s25, 0x4
  v_add_u32 v232, s38, v4
  v_add_u32 v233, 0x0, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v228, -0x1, v228, vcc
  v_add_u32 v233, 0x1, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v229, -0x1, v229, vcc
  v_add_u32 v233, 0x2, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v230, -0x1, v230, vcc
  v_add_u32 v233, 0x3, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v231, -0x1, v231, vcc
  .Lmla_hd512_fp8_pp_stripe_seed_mask_last:
  v_max3_u32 v232, v228, v229, v230
  v_max_u32 v232, v231, v232
  v_cmp_le_u32 vcc, s18, v232
  s_nop 0
  s_cbranch_vccz .Lmla_hd512_fp8_pp_stripe_seed_mask_last_valid
  v_cmp_gt_u32 vcc, s18, v228
  v_cndmask_b32 v200, v27, v200, vcc
  v_cndmask_b32 v204, v27, v204, vcc
  v_cmp_gt_u32 vcc, s18, v229
  v_cndmask_b32 v201, v27, v201, vcc
  v_cndmask_b32 v205, v27, v205, vcc
  v_cmp_gt_u32 vcc, s18, v230
  v_cndmask_b32 v202, v27, v202, vcc
  v_cndmask_b32 v206, v27, v206, vcc
  v_cmp_gt_u32 vcc, s18, v231
  v_cndmask_b32 v203, v27, v203, vcc
  v_cndmask_b32 v207, v27, v207, vcc
  .Lmla_hd512_fp8_pp_stripe_seed_mask_last_valid:
  .Lmla_hd512_fp8_pp_seed_max:
  v_max3_f32 v232, v200, v201, v202
  v_max_f32 v232, v203, v232
  v_mov_b32 v233, v232
  v_max3_f32 v234, v204, v205, v206
  v_max_f32 v234, v207, v234
  v_mov_b32 v235, v234
  s_nop 2
  v_permlane16_swap_b32 v233, v232
  v_max_f32 v232, v233, v232
  v_mov_b32 v233, v232
  v_permlane16_swap_b32 v235, v234
  v_max_f32 v234, v235, v234
  v_mov_b32 v235, v234
  s_nop 2
  v_permlane32_swap_b32 v233, v232
  v_max_f32 v232, v233, v232
  v_permlane32_swap_b32 v235, v234
  v_max_f32 v234, v235, v234
  s_and_saveexec_b64 s[42:43], 0xffff
  ds_write_b32 v15, v232 offset:0
  ds_write_b32 v15, v234 offset:256
  s_mov_b64 exec, s[42:43]
  s_waitcnt lgkmcnt(0)
  .Lmla_hd512_fp8_pp_seed_qk_done:
  s_setprio 0
  s_barrier
  s_cmp_lt_u32 s26, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_softmax_no_v
  ds_read_b64_tr_b8 v[160:161], v10 offset:0
  ds_read_b64_tr_b8 v[162:163], v10 offset:4160
  ds_read_b64_tr_b8 v[164:165], v10 offset:8192
  ds_read_b64_tr_b8 v[166:167], v10 offset:12352
  s_add_u32 s37, s26, 0x80
  s_cmp_lt_u32 s37, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_seed_next_mask_ready
  v_xor_b32 v8, 0x8000, v8
  v_xor_b32 v9, 0x8000, v9
  s_add_u32 s37, s29, 0x100
  s_and_b32 s37, s37, 0x3ff
  v_add_u32 v232, s37, v6
  ds_read_b128 v[228:231], v232
  .Lmla_hd512_fp8_pp_seed_next_mask_ready:
  ds_read_b64_tr_b8 v[168:169], v11 offset:0
  ds_read_b64_tr_b8 v[170:171], v11 offset:4160
  ds_read_b64_tr_b8 v[172:173], v11 offset:8192
  ds_read_b64_tr_b8 v[174:175], v11 offset:12352
  ds_read_b128 v[232:235], v16 offset:0
  ds_read_b128 v[236:239], v16 offset:256
  s_waitcnt lgkmcnt(0)
  v_max3_f32 v232, v232, v233, v234
  v_max_f32 v232, v235, v232
  v_mul_f32 v232, s32, v232
  v_max_f32 v232, v21, v232
  v_cmp_ne_u32 vcc, 0xff800000, v232
  v_sub_f32 v23, 0x40a00000, v232
  v_cndmask_b32 v23, 0x0, v23, vcc
  v_mov_b32 v21, v232
  v_max3_f32 v236, v236, v237, v238
  v_max_f32 v236, v239, v236
  v_mul_f32 v236, s32, v236
  v_max_f32 v236, v22, v236
  v_cmp_ne_u32 vcc, 0xff800000, v236
  v_sub_f32 v24, 0x40a00000, v236
  v_cndmask_b32 v24, 0x0, v24, vcc
  v_mov_b32 v22, v236
  s_mov_b32 s34, 0x41066666
  v_readfirstlane_b32 s37, v21
  s_cmp_eq_u32 s37, 0xff800000
  s_cselect_b32 s34, 0xff800000, s34
  v_fma_f32 v176, v200, s32, v23
  ds_read_b64_tr_b8 v[212:213], v10 offset:64
  v_fma_f32 v177, v201, s32, v23
  ds_read_b64_tr_b8 v[214:215], v10 offset:4096
  v_fma_f32 v178, v202, s32, v23
  ds_read_b64_tr_b8 v[216:217], v10 offset:8256
  v_fma_f32 v179, v203, s32, v23
  ds_read_b64_tr_b8 v[218:219], v10 offset:12288
  v_fma_f32 v180, v204, s32, v24
  ds_read_b64_tr_b8 v[248:249], v11 offset:64
  v_fma_f32 v181, v205, s32, v24
  ds_read_b64_tr_b8 v[250:251], v11 offset:4096
  v_fma_f32 v182, v206, s32, v24
  ds_read_b64_tr_b8 v[252:253], v11 offset:8256
  v_fma_f32 v183, v207, s32, v24
  ds_read_b64_tr_b8 v[254:255], v11 offset:12288
  v_exp_f32 v176, v176
  v_exp_f32 v177, v177
  v_exp_f32 v178, v178
  v_exp_f32 v179, v179
  v_exp_f32 v180, v180
  v_exp_f32 v181, v181
  v_exp_f32 v182, v182
  v_exp_f32 v183, v183
  v_cvt_pk_fp8_f32 v232, v176, v177
  v_cvt_pk_fp8_f32 v232, v178, v179 op_sel:[0, 0, 1]
  ds_write_b32 v12, v232 offset:0
  v_add_f32 v234, v176, v177
  v_add_f32 v235, v178, v179
  v_add_f32 v234, v235, v234
  v_add_f32 v208, v234, v208
  v_cvt_pk_fp8_f32 v233, v180, v181
  v_cvt_pk_fp8_f32 v233, v182, v183 op_sel:[0, 0, 1]
  ds_write_b32 v12, v233 offset:1024
  v_add_f32 v234, v180, v181
  v_add_f32 v235, v182, v183
  v_add_f32 v234, v235, v234
  v_add_f32 v209, v234, v209
  s_branch .Lmla_hd512_fp8_pp_softmax_done
  .Lmla_hd512_fp8_pp_softmax_active:
  ds_read_b64_tr_b8 v[160:161], v10 offset:0
  ds_read_b64_tr_b8 v[162:163], v10 offset:4160
  ds_read_b64_tr_b8 v[164:165], v10 offset:8192
  ds_read_b64_tr_b8 v[166:167], v10 offset:12352
  s_sub_u32 s37, s27, s26
  s_cmp_ge_u32 s37, 0x40
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_softmax_mask_full
  s_lshl_b32 s38, s25, 0x4
  v_add_u32 v232, s38, v4
  v_add_u32 v233, 0x0, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v228, -0x1, v228, vcc
  v_add_u32 v233, 0x1, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v229, -0x1, v229, vcc
  v_add_u32 v233, 0x2, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v230, -0x1, v230, vcc
  v_add_u32 v233, 0x3, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v231, -0x1, v231, vcc
  .Lmla_hd512_fp8_pp_softmax_mask_full:
  v_max3_u32 v232, v228, v229, v230
  v_max_u32 v232, v231, v232
  v_cmp_le_u32 vcc, s18, v232
  s_nop 0
  s_cbranch_vccz .Lmla_hd512_fp8_pp_softmax_mask_full_valid
  v_cmp_gt_u32 vcc, s18, v228
  v_cndmask_b32 v200, v27, v200, vcc
  v_cndmask_b32 v204, v27, v204, vcc
  v_cmp_gt_u32 vcc, s18, v229
  v_cndmask_b32 v201, v27, v201, vcc
  v_cndmask_b32 v205, v27, v205, vcc
  v_cmp_gt_u32 vcc, s18, v230
  v_cndmask_b32 v202, v27, v202, vcc
  v_cndmask_b32 v206, v27, v206, vcc
  v_cmp_gt_u32 vcc, s18, v231
  v_cndmask_b32 v203, v27, v203, vcc
  v_cndmask_b32 v207, v27, v207, vcc
  .Lmla_hd512_fp8_pp_softmax_mask_full_valid:
  s_add_u32 s37, s26, 0x80
  s_cmp_lt_u32 s37, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_next_mask_ready
  v_xor_b32 v8, 0x8000, v8
  v_xor_b32 v9, 0x8000, v9
  s_add_u32 s37, s29, 0x100
  s_and_b32 s37, s37, 0x3ff
  v_add_u32 v232, s37, v6
  ds_read_b128 v[228:231], v232
  .Lmla_hd512_fp8_pp_next_mask_ready:
  v_mov_b64 v[210:211], v[208:209]
  v_fma_f32 v176, v200, s32, v23
  ds_read_b64_tr_b8 v[168:169], v11 offset:0
  v_fma_f32 v177, v201, s32, v23
  ds_read_b64_tr_b8 v[170:171], v11 offset:4160
  v_fma_f32 v178, v202, s32, v23
  ds_read_b64_tr_b8 v[172:173], v11 offset:8192
  v_fma_f32 v179, v203, s32, v23
  ds_read_b64_tr_b8 v[174:175], v11 offset:12352
  v_fma_f32 v180, v204, s32, v24
  ds_read_b64_tr_b8 v[212:213], v10 offset:64
  v_fma_f32 v181, v205, s32, v24
  ds_read_b64_tr_b8 v[214:215], v10 offset:4096
  v_fma_f32 v182, v206, s32, v24
  ds_read_b64_tr_b8 v[216:217], v10 offset:8256
  v_fma_f32 v183, v207, s32, v24
  ds_read_b64_tr_b8 v[218:219], v10 offset:12288
  v_max3_f32 v232, v176, v177, v178
  v_max3_f32 v232, v232, v179, v180
  v_max3_f32 v232, v232, v181, v182
  v_max_f32 v232, v183, v232
  v_cmp_lt_f32 vcc, s34, v232
  s_nop 0
  s_cbranch_vccnz .Lmla_hd512_fp8_pp_flag_overflow
  v_exp_f32 v176, v176
  ds_read_b64_tr_b8 v[248:249], v11 offset:64
  v_exp_f32 v177, v177
  v_exp_f32 v178, v178
  ds_read_b64_tr_b8 v[250:251], v11 offset:4096
  v_exp_f32 v179, v179
  v_exp_f32 v180, v180
  ds_read_b64_tr_b8 v[252:253], v11 offset:8256
  v_exp_f32 v181, v181
  v_exp_f32 v182, v182
  ds_read_b64_tr_b8 v[254:255], v11 offset:12288
  v_exp_f32 v183, v183
  v_cvt_pk_fp8_f32 v232, v176, v177
  v_cvt_pk_fp8_f32 v232, v178, v179 op_sel:[0, 0, 1]
  v_cvt_pk_fp8_f32 v233, v180, v181
  v_cvt_pk_fp8_f32 v233, v182, v183 op_sel:[0, 0, 1]
  ds_write2st64_b32 v12, v232, v233 offset0:0 offset1:4
  v_add_f32 v234, v176, v177
  v_add_f32 v235, v178, v179
  v_add_f32 v234, v235, v234
  v_add_f32 v208, v234, v208
  v_add_f32 v234, v180, v181
  v_add_f32 v235, v182, v183
  v_add_f32 v234, v235, v234
  v_add_f32 v209, v234, v209
  s_branch .Lmla_hd512_fp8_pp_softmax_done
  .Lmla_hd512_fp8_pp_flag_overflow:
  ds_read_b64_tr_b8 v[248:249], v11 offset:64
  ds_read_b64_tr_b8 v[250:251], v11 offset:4096
  ds_read_b64_tr_b8 v[252:253], v11 offset:8256
  ds_read_b64_tr_b8 v[254:255], v11 offset:12288
  s_and_saveexec_b64 s[42:43], 0x1
  ds_write_b32 v12, v7
  s_mov_b64 exec, s[42:43]
  .Lmla_hd512_fp8_pp_softmax_done:
  v_xor_b32 v10, 0x8000, v10
  v_xor_b32 v11, 0x8000, v11
  s_waitcnt lgkmcnt(0)
  s_branch .Lmla_hd512_fp8_pp_softmax_wait_done
  .Lmla_hd512_fp8_pp_softmax_no_v:
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(0)
  .Lmla_hd512_fp8_pp_softmax_wait_done:
  s_setprio 1
  s_barrier
  s_cmp_lt_u32 s26, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_advance_empty
  ds_read_b128 v[192:195], v13
  ds_read_b128 v[196:199], v14
  s_add_u32 s37, s29, 0x200
  s_and_b32 s37, s37, 0x3ff
  v_add_u32 v238, s37, v5
  s_add_u32 s36, s26, 0x100
  s_sub_u32 s36, s27, s36
  s_xor_b32 s35, s30, 0x0
  s_waitcnt lgkmcnt(0)
  v_min_i32 v232, v192, v196
  v_cmp_eq_u32 vcc, v7, v232
  s_cmp_gt_i32 s36, 0x0
  s_cbranch_vccnz .Lmla_hd512_fp8_pp_rollback
  .Lmla_hd512_fp8_pp_matrix_phase:
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_matrix_drain
  v_mfma_f32_32x32x64_f8f6f4 v[96:111], v[160:167], v[192:199], v[96:111]
  ds_read2_b32 v[220:221], v238 offset0:0 offset1:8
  v_mfma_f32_32x32x64_f8f6f4 v[112:127], v[168:175], v[192:199], v[112:127]
  s_waitcnt vmcnt(0)
  ds_read_b128 v[176:179], v8 offset:0
  ds_read_b128 v[180:183], v9 offset:0
  ds_read_b128 v[184:187], v8 offset:1024
  ds_read_b128 v[188:191], v9 offset:1024
  v_mfma_f32_32x32x64_f8f6f4 v[128:143], v[212:219], v[192:199], v[128:143]
  s_cmp_eq_u32 s25, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_refill_indices_done
  s_add_u32 s37, s26, 0x200
  s_cmp_lt_u32 s37, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_refill_indices_done
  s_lshl_b32 s37, s37, 0x2
  s_add_u32 s38, s29, 0x400
  s_and_b32 s38, s38, 0x3ff
  s_lshl_b32 s39, s24, 0xa
  s_add_u32 s39, s39, 0x20000
  s_add_u32 m0, s39, s38
  v_lshl_add_u32 v232, v1, 0x2, s37
  buffer_load_dword v232, s[12:15], 0x0 offen lds
  .Lmla_hd512_fp8_pp_refill_indices_done:
  v_mfma_f32_32x32x64_f8f6f4 v[144:159], v[248:255], v[192:199], v[144:159]
  s_add_u32 s26, s26, 0x80
  s_add_u32 s29, s29, 0x100
  s_and_b32 s29, s29, 0x3ff
  s_xor_b32 s30, s30, 0x8000
  s_waitcnt lgkmcnt(2)
  s_cmp_ge_u32 s36, 0x40
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_matrix_refill_full
  s_lshl_b32 s37, s25, 0x4
  v_add_u32 v232, 0x0, v25
  v_add_u32 v232, s37, v232
  v_cmp_gt_u32 vcc, s36, v232
  v_cndmask_b32 v220, -0x1, v220, vcc
  v_add_u32 v232, 0x8, v25
  v_add_u32 v232, s37, v232
  v_cmp_gt_u32 vcc, s36, v232
  v_cndmask_b32 v221, -0x1, v221, vcc
  .Lmla_hd512_fp8_pp_matrix_refill_full:
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[176:183], v[32:39], 0x0
  ds_read_b128 v[192:195], v8 offset:2048
  s_add_u32 m0, s35, 0x0
  v_mov_b32 v28, v220
  buffer_load_dwordx4 v[28:29], s[16:19], 0x0 idxen offen lds
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[176:183], v[64:71], 0x0
  ds_read_b128 v[196:199], v9 offset:2048
  s_add_u32 m0, s35, 0x400
  s_nop 0
  buffer_load_dwordx4 v[28:29], s[16:19], s60 idxen offen lds
  s_waitcnt lgkmcnt(2)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[184:191], v[40:47], v[200:203]
  ds_read_b128 v[212:215], v8 offset:3072
  s_add_u32 m0, s35, 0x800
  s_nop 0
  buffer_load_dwordx4 v[28:29], s[16:19], s61 idxen offen lds
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[184:191], v[72:79], v[204:207]
  ds_read_b128 v[216:219], v9 offset:3072
  s_add_u32 m0, s35, 0xc00
  s_nop 0
  buffer_load_dwordx4 v[28:29], s[16:19], s62 idxen offen lds
  s_waitcnt lgkmcnt(2)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[192:199], v[48:55], v[200:203]
  s_waitcnt lgkmcnt(0)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[212:219], v[56:63], v[200:203]
  s_add_u32 m0, s35, 0x1000
  v_mov_b32 v30, v221
  buffer_load_dwordx4 v[30:31], s[16:19], 0x0 idxen offen lds
  s_add_u32 m0, s35, 0x1400
  s_nop 0
  buffer_load_dwordx4 v[30:31], s[16:19], s60 idxen offen lds
  v_max3_u32 v232, v228, v229, v230
  v_max_u32 v232, v231, v232
  v_cmp_le_u32 vcc, s18, v232
  v_mov_b64 v[210:211], v[208:209]
  s_nop 3
  v_fma_f32 v176, v200, s32, v23
  v_fma_f32 v177, v201, s32, v23
  s_setprio 0
  s_barrier
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[192:199], v[80:87], v[204:207]
  v_fma_f32 v178, v202, s32, v23
  s_add_u32 m0, s35, 0x1800
  s_nop 0
  buffer_load_dwordx4 v[30:31], s[16:19], s61 idxen offen lds
  ds_read_b64_tr_b8 v[160:161], v10 offset:0
  s_cbranch_vccnz .Lmla_hd512_fp8_pp_seam_invalid
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[212:219], v[88:95], v[204:207]
  v_fma_f32 v179, v203, s32, v23
  s_add_u32 m0, s35, 0x1c00
  s_nop 0
  buffer_load_dwordx4 v[30:31], s[16:19], s62 idxen offen lds
  ds_read_b64_tr_b8 v[162:163], v10 offset:4160
  .Lmla_hd512_fp8_pp_seam_checked:
  ds_read_b64_tr_b8 v[164:165], v10 offset:8192
  ds_read_b64_tr_b8 v[166:167], v10 offset:12352
  s_add_u32 s37, s26, 0x80
  s_cmp_lt_u32 s37, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_seam_next_mask_ready
  v_xor_b32 v8, 0x8000, v8
  v_xor_b32 v9, 0x8000, v9
  s_add_u32 s37, s29, 0x100
  s_and_b32 s37, s37, 0x3ff
  v_add_u32 v232, s37, v6
  ds_read_b128 v[228:231], v232
  .Lmla_hd512_fp8_pp_seam_next_mask_ready:
  ds_read_b64_tr_b8 v[168:169], v11 offset:0
  v_fma_f32 v180, v204, s32, v24
  ds_read_b64_tr_b8 v[212:213], v10 offset:64
  ds_read_b64_tr_b8 v[170:171], v11 offset:4160
  v_fma_f32 v181, v205, s32, v24
  ds_read_b64_tr_b8 v[214:215], v10 offset:4096
  ds_read_b64_tr_b8 v[172:173], v11 offset:8192
  v_fma_f32 v182, v206, s32, v24
  ds_read_b64_tr_b8 v[216:217], v10 offset:8256
  ds_read_b64_tr_b8 v[174:175], v11 offset:12352
  v_fma_f32 v183, v207, s32, v24
  ds_read_b64_tr_b8 v[218:219], v10 offset:12288
  v_max3_f32 v232, v176, v177, v178
  v_max3_f32 v232, v232, v179, v180
  v_max3_f32 v232, v232, v181, v182
  v_max_f32 v232, v183, v232
  v_cmp_lt_f32 vcc, s34, v232
  s_nop 0
  s_cbranch_vccnz .Lmla_hd512_fp8_pp_flag_overflow
  v_exp_f32 v176, v176
  ds_read_b64_tr_b8 v[248:249], v11 offset:64
  v_exp_f32 v177, v177
  v_exp_f32 v178, v178
  ds_read_b64_tr_b8 v[250:251], v11 offset:4096
  v_exp_f32 v179, v179
  v_exp_f32 v180, v180
  ds_read_b64_tr_b8 v[252:253], v11 offset:8256
  v_exp_f32 v181, v181
  v_exp_f32 v182, v182
  ds_read_b64_tr_b8 v[254:255], v11 offset:12288
  v_exp_f32 v183, v183
  v_cvt_pk_fp8_f32 v232, v176, v177
  v_cvt_pk_fp8_f32 v232, v178, v179 op_sel:[0, 0, 1]
  v_cvt_pk_fp8_f32 v233, v180, v181
  v_cvt_pk_fp8_f32 v233, v182, v183 op_sel:[0, 0, 1]
  ds_write2st64_b32 v12, v232, v233 offset0:0 offset1:4
  v_add_f32 v234, v176, v177
  v_add_f32 v235, v178, v179
  v_add_f32 v234, v235, v234
  v_add_f32 v208, v234, v208
  v_add_f32 v234, v180, v181
  v_add_f32 v235, v182, v183
  v_add_f32 v234, v235, v234
  v_add_f32 v209, v234, v209
  s_branch .Lmla_hd512_fp8_pp_softmax_done
  .Lmla_hd512_fp8_pp_seam_invalid:
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[212:219], v[88:95], v[204:207]
  v_cmp_gt_u32 vcc, s18, v228
  v_cndmask_b32 v200, v27, v200, vcc
  v_fma_f32 v176, v200, s32, v23
  ds_read_b64_tr_b8 v[162:163], v10 offset:4160
  v_cmp_gt_u32 vcc, s18, v229
  v_cndmask_b32 v201, v27, v201, vcc
  v_fma_f32 v177, v201, s32, v23
  v_cmp_gt_u32 vcc, s18, v230
  v_cndmask_b32 v202, v27, v202, vcc
  v_fma_f32 v178, v202, s32, v23
  v_cmp_gt_u32 vcc, s18, v231
  v_cndmask_b32 v203, v27, v203, vcc
  v_fma_f32 v179, v203, s32, v23
  s_add_u32 m0, s35, 0x1c00
  s_nop 0
  buffer_load_dwordx4 v[30:31], s[16:19], s62 idxen offen lds
  v_cmp_gt_u32 vcc, s18, v228
  v_cndmask_b32 v204, v27, v204, vcc
  v_cmp_gt_u32 vcc, s18, v229
  v_cndmask_b32 v205, v27, v205, vcc
  v_cmp_gt_u32 vcc, s18, v230
  v_cndmask_b32 v206, v27, v206, vcc
  v_cmp_gt_u32 vcc, s18, v231
  v_cndmask_b32 v207, v27, v207, vcc
  s_branch .Lmla_hd512_fp8_pp_masked_schedule
  .Lmla_hd512_fp8_pp_matrix_drain:
  v_mfma_f32_32x32x64_f8f6f4 v[96:111], v[160:167], v[192:199], v[96:111]
  v_mfma_f32_32x32x64_f8f6f4 v[112:127], v[168:175], v[192:199], v[112:127]
  v_mfma_f32_32x32x64_f8f6f4 v[128:143], v[212:219], v[192:199], v[128:143]
  v_mfma_f32_32x32x64_f8f6f4 v[144:159], v[248:255], v[192:199], v[144:159]
  s_add_u32 s26, s26, 0x80
  s_add_u32 s29, s29, 0x100
  s_and_b32 s29, s29, 0x3ff
  s_xor_b32 s30, s30, 0x8000
  s_cmp_lt_u32 s26, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_matrix_done
  s_waitcnt vmcnt(0)
  ds_read_b128 v[176:179], v8 offset:0
  ds_read_b128 v[180:183], v9 offset:0
  ds_read_b128 v[184:187], v8 offset:1024
  ds_read_b128 v[188:191], v9 offset:1024
  s_waitcnt lgkmcnt(2)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[176:183], v[32:39], 0x0
  ds_read_b128 v[192:195], v8 offset:2048
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[176:183], v[64:71], 0x0
  ds_read_b128 v[196:199], v9 offset:2048
  s_waitcnt lgkmcnt(2)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[184:191], v[40:47], v[200:203]
  ds_read_b128 v[176:179], v8 offset:3072
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[184:191], v[72:79], v[204:207]
  ds_read_b128 v[180:183], v9 offset:3072
  s_waitcnt lgkmcnt(2)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[192:199], v[48:55], v[200:203]
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[192:199], v[80:87], v[204:207]
  s_waitcnt lgkmcnt(0)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[176:183], v[56:63], v[200:203]
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[176:183], v[88:95], v[204:207]
  s_branch .Lmla_hd512_fp8_pp_matrix_done
  .Lmla_hd512_fp8_pp_advance_empty:
  s_add_u32 s26, s26, 0x80
  .Lmla_hd512_fp8_pp_matrix_done:
  s_setprio 0
  s_cmp_lt_u32 s26, s28
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_handoff
  s_cmp_eq_u32 s24, 0x1
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_finish
  .Lmla_hd512_fp8_pp_handoff:
  s_barrier
  s_cmp_lt_u32 s26, s27
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_softmax_active
  s_cmp_lt_u32 s26, s28
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_softmax_no_v
  .Lmla_hd512_fp8_pp_finish:
  v_mov_b32 v232, v208
  v_mov_b32 v233, v232
  v_mov_b32 v234, v209
  v_mov_b32 v235, v234
  s_nop 2
  v_permlane16_swap_b32 v233, v232
  v_add_f32 v232, v233, v232
  v_mov_b32 v233, v232
  v_permlane16_swap_b32 v235, v234
  v_add_f32 v234, v235, v234
  v_mov_b32 v235, v234
  s_nop 2
  v_permlane32_swap_b32 v233, v232
  v_add_f32 v232, v233, v232
  v_permlane32_swap_b32 v235, v234
  v_add_f32 v234, v235, v234
  s_and_saveexec_b64 s[42:43], 0xffff
  ds_write_b32 v15, v232 offset:0
  ds_write_b32 v15, v234 offset:256
  s_mov_b64 exec, s[42:43]
  v_cmp_gt_u32 vcc, 0x10, v2
  v_cndmask_b32 v21, v22, v21, vcc
  s_lshl_b32 s37, s25, 0xe
  v_lshl_add_u32 v244, v1, 0x4, s37
  s_mov_b32 s37, 0x21c10
  v_lshl_add_u32 v245, v2, 0x3, s37
  s_cmp_eq_u32 s24, 0x0
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_merge
  ds_write_b128 v244, v[96:99] offset:0
  ds_write_b128 v244, v[100:103] offset:1024
  ds_write_b128 v244, v[104:107] offset:2048
  ds_write_b128 v244, v[108:111] offset:3072
  ds_write_b128 v244, v[112:115] offset:4096
  ds_write_b128 v244, v[116:119] offset:5120
  ds_write_b128 v244, v[120:123] offset:6144
  ds_write_b128 v244, v[124:127] offset:7168
  ds_write_b128 v244, v[128:131] offset:8192
  ds_write_b128 v244, v[132:135] offset:9216
  ds_write_b128 v244, v[136:139] offset:10240
  ds_write_b128 v244, v[140:143] offset:11264
  ds_write_b128 v244, v[144:147] offset:12288
  ds_write_b128 v244, v[148:151] offset:13312
  ds_write_b128 v244, v[152:155] offset:14336
  ds_write_b128 v244, v[156:159] offset:15360
  s_cmp_eq_u32 s25, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_merge_publish
  v_cmp_gt_u32 vcc, 0x20, v1
  s_nop 0
  s_and_saveexec_b64 s[42:43], vcc
  ds_write_b32 v245, v21
  s_mov_b64 exec, s[42:43]
  .Lmla_hd512_fp8_pp_merge_publish:
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_endpgm
  .Lmla_hd512_fp8_pp_merge:
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b32 v232, v245
  s_mov_b32 s37, 0x21800
  v_lshl_add_u32 v242, v2, 0x4, s37
  ds_read_b128 v[176:179], v242 offset:0
  ds_read_b128 v[180:183], v242 offset:512
  s_waitcnt lgkmcnt(0)
  v_add_f32 v208, v176, v177
  v_add_f32 v176, v178, v179
  v_add_f32 v208, v176, v208
  v_add_f32 v233, v180, v181
  v_add_f32 v180, v182, v183
  v_add_f32 v233, v180, v233
  v_max_f32 v234, v21, v232
  v_cmp_eq_u32 vcc, 0xff800000, v234
  v_cndmask_b32_e64 v234, v234, 0x0, vcc
  v_sub_f32 v236, v21, v234
  v_sub_f32 v238, v232, v234
  v_exp_f32 v236, v236
  v_exp_f32 v238, v238
  v_lshl_add_u32 v240, v26, 0x4, s31
  v_add_u32 v240, s31, v240
  v_lshl_add_u32 v240, v2, 0xa, v240
  s_or_b32 s37, s20, s21
  v_mul_f32 v235, v238, v233
  v_fma_f32 v235, v236, v208, v235
  v_rcp_f32 v241, v235
  v_cmp_eq_u32 vcc, 0x0, v235
  s_cmp_eq_u32 s37, 0x0
  s_nop 1
  v_cndmask_b32_e64 v241, v241, 0x0, vcc
  v_mul_f32 v241, s33, v241
  v_mul_f32 v236, v241, v236
  v_mul_f32 v238, v241, v238
  v_mov_b32 v237, v236
  v_mov_b32 v239, v238
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_output
  s_cmp_eq_u32 s25, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_output
  v_log_f32 v235, v235
  v_lshlrev_b32 v242, 0x2, v2
  v_cmp_gt_u32 vcc, 0x20, v1
  s_nop 1
  s_and_saveexec_b64 s[42:43], vcc
  v_add_f32 v235, v234, v235
  v_subrev_f32 v235, 0x40a00000, v235
  v_mul_f32 v235, 0x3f317218, v235
  buffer_store_dword v235, v242, s[20:23], 0x0 offen
  s_mov_b64 exec, s[42:43]
  .Lmla_hd512_fp8_pp_output:
  ds_read_b128 v[176:179], v244 offset:0
  ds_read_b128 v[180:183], v244 offset:1024
  ds_read_b128 v[184:187], v244 offset:2048
  ds_read_b128 v[188:191], v244 offset:3072
  s_waitcnt lgkmcnt(0)
  v_pk_mul_f32 v[96:97], v[96:97], v[236:237]
  v_fma_f32 v96, v176, v238, v96
  v_fma_f32 v97, v177, v238, v97
  v_cvt_pk_bf16_f32 v192, v96, v97
  v_pk_mul_f32 v[98:99], v[98:99], v[236:237]
  v_fma_f32 v98, v178, v238, v98
  v_fma_f32 v99, v179, v238, v99
  v_cvt_pk_bf16_f32 v193, v98, v99
  v_pk_mul_f32 v[100:101], v[100:101], v[236:237]
  v_fma_f32 v100, v180, v238, v100
  v_fma_f32 v101, v181, v238, v101
  v_cvt_pk_bf16_f32 v194, v100, v101
  v_pk_mul_f32 v[102:103], v[102:103], v[236:237]
  v_fma_f32 v102, v182, v238, v102
  v_fma_f32 v103, v183, v238, v103
  v_cvt_pk_bf16_f32 v195, v102, v103
  v_pk_mul_f32 v[104:105], v[104:105], v[236:237]
  v_fma_f32 v104, v184, v238, v104
  v_fma_f32 v105, v185, v238, v105
  v_cvt_pk_bf16_f32 v196, v104, v105
  v_pk_mul_f32 v[106:107], v[106:107], v[236:237]
  v_fma_f32 v106, v186, v238, v106
  v_fma_f32 v107, v187, v238, v107
  v_cvt_pk_bf16_f32 v197, v106, v107
  v_pk_mul_f32 v[108:109], v[108:109], v[236:237]
  v_fma_f32 v108, v188, v238, v108
  v_fma_f32 v109, v189, v238, v109
  v_cvt_pk_bf16_f32 v198, v108, v109
  v_pk_mul_f32 v[110:111], v[110:111], v[236:237]
  v_fma_f32 v110, v190, v238, v110
  v_fma_f32 v111, v191, v238, v111
  v_cvt_pk_bf16_f32 v199, v110, v111
  s_nop 2
  v_permlane32_swap_b32 v192, v194
  v_permlane32_swap_b32 v193, v195
  v_permlane32_swap_b32 v196, v198
  v_permlane32_swap_b32 v197, v199
  buffer_store_dwordx4 v[192:195], v240, s[8:11], 0x0 offen offset:0
  buffer_store_dwordx4 v[196:199], v240, s[8:11], 0x0 offen offset:32
  ds_read_b128 v[176:179], v244 offset:4096
  ds_read_b128 v[180:183], v244 offset:5120
  ds_read_b128 v[184:187], v244 offset:6144
  ds_read_b128 v[188:191], v244 offset:7168
  s_waitcnt lgkmcnt(0)
  v_pk_mul_f32 v[112:113], v[112:113], v[236:237]
  v_fma_f32 v112, v176, v238, v112
  v_fma_f32 v113, v177, v238, v113
  v_cvt_pk_bf16_f32 v192, v112, v113
  v_pk_mul_f32 v[114:115], v[114:115], v[236:237]
  v_fma_f32 v114, v178, v238, v114
  v_fma_f32 v115, v179, v238, v115
  v_cvt_pk_bf16_f32 v193, v114, v115
  v_pk_mul_f32 v[116:117], v[116:117], v[236:237]
  v_fma_f32 v116, v180, v238, v116
  v_fma_f32 v117, v181, v238, v117
  v_cvt_pk_bf16_f32 v194, v116, v117
  v_pk_mul_f32 v[118:119], v[118:119], v[236:237]
  v_fma_f32 v118, v182, v238, v118
  v_fma_f32 v119, v183, v238, v119
  v_cvt_pk_bf16_f32 v195, v118, v119
  v_pk_mul_f32 v[120:121], v[120:121], v[236:237]
  v_fma_f32 v120, v184, v238, v120
  v_fma_f32 v121, v185, v238, v121
  v_cvt_pk_bf16_f32 v196, v120, v121
  v_pk_mul_f32 v[122:123], v[122:123], v[236:237]
  v_fma_f32 v122, v186, v238, v122
  v_fma_f32 v123, v187, v238, v123
  v_cvt_pk_bf16_f32 v197, v122, v123
  v_pk_mul_f32 v[124:125], v[124:125], v[236:237]
  v_fma_f32 v124, v188, v238, v124
  v_fma_f32 v125, v189, v238, v125
  v_cvt_pk_bf16_f32 v198, v124, v125
  v_pk_mul_f32 v[126:127], v[126:127], v[236:237]
  v_fma_f32 v126, v190, v238, v126
  v_fma_f32 v127, v191, v238, v127
  v_cvt_pk_bf16_f32 v199, v126, v127
  s_nop 2
  v_permlane32_swap_b32 v192, v194
  v_permlane32_swap_b32 v193, v195
  v_permlane32_swap_b32 v196, v198
  v_permlane32_swap_b32 v197, v199
  buffer_store_dwordx4 v[192:195], v240, s[8:11], 0x0 offen offset:64
  buffer_store_dwordx4 v[196:199], v240, s[8:11], 0x0 offen offset:96
  ds_read_b128 v[176:179], v244 offset:8192
  ds_read_b128 v[180:183], v244 offset:9216
  ds_read_b128 v[184:187], v244 offset:10240
  ds_read_b128 v[188:191], v244 offset:11264
  s_waitcnt lgkmcnt(0)
  v_pk_mul_f32 v[128:129], v[128:129], v[236:237]
  v_fma_f32 v128, v176, v238, v128
  v_fma_f32 v129, v177, v238, v129
  v_cvt_pk_bf16_f32 v192, v128, v129
  v_pk_mul_f32 v[130:131], v[130:131], v[236:237]
  v_fma_f32 v130, v178, v238, v130
  v_fma_f32 v131, v179, v238, v131
  v_cvt_pk_bf16_f32 v193, v130, v131
  v_pk_mul_f32 v[132:133], v[132:133], v[236:237]
  v_fma_f32 v132, v180, v238, v132
  v_fma_f32 v133, v181, v238, v133
  v_cvt_pk_bf16_f32 v194, v132, v133
  v_pk_mul_f32 v[134:135], v[134:135], v[236:237]
  v_fma_f32 v134, v182, v238, v134
  v_fma_f32 v135, v183, v238, v135
  v_cvt_pk_bf16_f32 v195, v134, v135
  v_pk_mul_f32 v[136:137], v[136:137], v[236:237]
  v_fma_f32 v136, v184, v238, v136
  v_fma_f32 v137, v185, v238, v137
  v_cvt_pk_bf16_f32 v196, v136, v137
  v_pk_mul_f32 v[138:139], v[138:139], v[236:237]
  v_fma_f32 v138, v186, v238, v138
  v_fma_f32 v139, v187, v238, v139
  v_cvt_pk_bf16_f32 v197, v138, v139
  v_pk_mul_f32 v[140:141], v[140:141], v[236:237]
  v_fma_f32 v140, v188, v238, v140
  v_fma_f32 v141, v189, v238, v141
  v_cvt_pk_bf16_f32 v198, v140, v141
  v_pk_mul_f32 v[142:143], v[142:143], v[236:237]
  v_fma_f32 v142, v190, v238, v142
  v_fma_f32 v143, v191, v238, v143
  v_cvt_pk_bf16_f32 v199, v142, v143
  s_nop 2
  v_permlane32_swap_b32 v192, v194
  v_permlane32_swap_b32 v193, v195
  v_permlane32_swap_b32 v196, v198
  v_permlane32_swap_b32 v197, v199
  buffer_store_dwordx4 v[192:195], v240, s[8:11], 0x0 offen offset:128
  buffer_store_dwordx4 v[196:199], v240, s[8:11], 0x0 offen offset:160
  ds_read_b128 v[176:179], v244 offset:12288
  ds_read_b128 v[180:183], v244 offset:13312
  ds_read_b128 v[184:187], v244 offset:14336
  ds_read_b128 v[188:191], v244 offset:15360
  s_waitcnt lgkmcnt(0)
  v_pk_mul_f32 v[144:145], v[144:145], v[236:237]
  v_fma_f32 v144, v176, v238, v144
  v_fma_f32 v145, v177, v238, v145
  v_cvt_pk_bf16_f32 v192, v144, v145
  v_pk_mul_f32 v[146:147], v[146:147], v[236:237]
  v_fma_f32 v146, v178, v238, v146
  v_fma_f32 v147, v179, v238, v147
  v_cvt_pk_bf16_f32 v193, v146, v147
  v_pk_mul_f32 v[148:149], v[148:149], v[236:237]
  v_fma_f32 v148, v180, v238, v148
  v_fma_f32 v149, v181, v238, v149
  v_cvt_pk_bf16_f32 v194, v148, v149
  v_pk_mul_f32 v[150:151], v[150:151], v[236:237]
  v_fma_f32 v150, v182, v238, v150
  v_fma_f32 v151, v183, v238, v151
  v_cvt_pk_bf16_f32 v195, v150, v151
  v_pk_mul_f32 v[152:153], v[152:153], v[236:237]
  v_fma_f32 v152, v184, v238, v152
  v_fma_f32 v153, v185, v238, v153
  v_cvt_pk_bf16_f32 v196, v152, v153
  v_pk_mul_f32 v[154:155], v[154:155], v[236:237]
  v_fma_f32 v154, v186, v238, v154
  v_fma_f32 v155, v187, v238, v155
  v_cvt_pk_bf16_f32 v197, v154, v155
  v_pk_mul_f32 v[156:157], v[156:157], v[236:237]
  v_fma_f32 v156, v188, v238, v156
  v_fma_f32 v157, v189, v238, v157
  v_cvt_pk_bf16_f32 v198, v156, v157
  v_pk_mul_f32 v[158:159], v[158:159], v[236:237]
  v_fma_f32 v158, v190, v238, v158
  v_fma_f32 v159, v191, v238, v159
  v_cvt_pk_bf16_f32 v199, v158, v159
  s_nop 2
  v_permlane32_swap_b32 v192, v194
  v_permlane32_swap_b32 v193, v195
  v_permlane32_swap_b32 v196, v198
  v_permlane32_swap_b32 v197, v199
  buffer_store_dwordx4 v[192:195], v240, s[8:11], 0x0 offen offset:192
  buffer_store_dwordx4 v[196:199], v240, s[8:11], 0x0 offen offset:224
  s_waitcnt vmcnt(0)
  s_endpgm
  .Lmla_hd512_fp8_pp_rollback:
  v_max3_f32 v232, v200, v201, v202
  v_max_f32 v232, v203, v232
  v_mov_b32 v233, v232
  v_max3_f32 v234, v204, v205, v206
  v_max_f32 v234, v207, v234
  v_mov_b32 v235, v234
  s_nop 2
  v_permlane16_swap_b32 v233, v232
  v_max_f32 v232, v233, v232
  v_mov_b32 v233, v232
  v_permlane16_swap_b32 v235, v234
  v_max_f32 v234, v235, v234
  v_mov_b32 v235, v234
  s_nop 2
  v_permlane32_swap_b32 v233, v232
  v_max_f32 v232, v233, v232
  v_permlane32_swap_b32 v235, v234
  v_max_f32 v234, v235, v234
  s_and_saveexec_b64 s[42:43], 0xffff
  ds_write_b32 v15, v232 offset:0
  ds_write_b32 v15, v234 offset:256
  s_mov_b64 exec, s[42:43]
  s_waitcnt lgkmcnt(0)
  s_add_u32 s46, s46, 0x4
  s_and_saveexec_b64 s[42:43], 0x1
  v_mov_b32 v232, 0x1
  ds_add_u32 v17, v232
  s_mov_b64 exec, s[42:43]
  .Lmla_hd512_fp8_pp_local_max:
  ds_read_b32 v233, v17
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_u32 vcc, s46, v233
  s_nop 0
  s_cbranch_vccnz .Lmla_hd512_fp8_pp_local_max
  v_mov_b64 v[208:209], v[210:211]
  ds_read_b128 v[232:235], v16 offset:0
  ds_read_b128 v[236:239], v16 offset:256
  s_waitcnt lgkmcnt(0)
  v_max3_f32 v232, v232, v233, v234
  v_max_f32 v232, v235, v232
  v_mul_f32 v232, s32, v232
  v_max_f32 v232, v21, v232
  v_cmp_ne_u32 vcc, 0xff800000, v232
  v_sub_f32 v240, v21, v232
  v_sub_f32 v23, 0x40a00000, v232
  v_cndmask_b32 v23, 0x0, v23, vcc
  v_cndmask_b32 v240, v27, v240, vcc
  v_mov_b32 v21, v232
  v_max3_f32 v236, v236, v237, v238
  v_max_f32 v236, v239, v236
  v_mul_f32 v236, s32, v236
  v_max_f32 v236, v22, v236
  v_cmp_ne_u32 vcc, 0xff800000, v236
  v_sub_f32 v241, v22, v236
  v_sub_f32 v24, 0x40a00000, v236
  v_cndmask_b32 v24, 0x0, v24, vcc
  v_cndmask_b32 v241, v27, v241, vcc
  v_mov_b32 v22, v236
  s_mov_b32 s34, 0x41066666
  v_readfirstlane_b32 s37, v21
  s_cmp_eq_u32 s37, 0xff800000
  s_cselect_b32 s34, 0xff800000, s34
  v_exp_f32 v240, v240
  v_exp_f32 v241, v241
  v_fma_f32 v176, v200, s32, v23
  v_fma_f32 v177, v201, s32, v23
  v_fma_f32 v178, v202, s32, v23
  v_fma_f32 v179, v203, s32, v23
  v_fma_f32 v180, v204, s32, v24
  v_fma_f32 v181, v205, s32, v24
  v_fma_f32 v182, v206, s32, v24
  v_fma_f32 v183, v207, s32, v24
  v_cmp_gt_u32 vcc, 0x10, v2
  v_cndmask_b32 v242, v241, v240, vcc
  v_mul_f32 v208, v240, v208
  v_mul_f32 v209, v241, v209
  v_mov_b32 v243, v242
  v_pk_mul_f32 v[96:97], v[96:97], v[242:243]
  v_pk_mul_f32 v[98:99], v[98:99], v[242:243]
  v_pk_mul_f32 v[100:101], v[100:101], v[242:243]
  v_pk_mul_f32 v[102:103], v[102:103], v[242:243]
  v_pk_mul_f32 v[104:105], v[104:105], v[242:243]
  v_pk_mul_f32 v[106:107], v[106:107], v[242:243]
  v_pk_mul_f32 v[108:109], v[108:109], v[242:243]
  v_pk_mul_f32 v[110:111], v[110:111], v[242:243]
  v_pk_mul_f32 v[112:113], v[112:113], v[242:243]
  v_pk_mul_f32 v[114:115], v[114:115], v[242:243]
  v_pk_mul_f32 v[116:117], v[116:117], v[242:243]
  v_pk_mul_f32 v[118:119], v[118:119], v[242:243]
  v_pk_mul_f32 v[120:121], v[120:121], v[242:243]
  v_pk_mul_f32 v[122:123], v[122:123], v[242:243]
  v_pk_mul_f32 v[124:125], v[124:125], v[242:243]
  v_pk_mul_f32 v[126:127], v[126:127], v[242:243]
  v_pk_mul_f32 v[128:129], v[128:129], v[242:243]
  v_pk_mul_f32 v[130:131], v[130:131], v[242:243]
  v_pk_mul_f32 v[132:133], v[132:133], v[242:243]
  v_pk_mul_f32 v[134:135], v[134:135], v[242:243]
  v_pk_mul_f32 v[136:137], v[136:137], v[242:243]
  v_pk_mul_f32 v[138:139], v[138:139], v[242:243]
  v_pk_mul_f32 v[140:141], v[140:141], v[242:243]
  v_pk_mul_f32 v[142:143], v[142:143], v[242:243]
  v_pk_mul_f32 v[144:145], v[144:145], v[242:243]
  v_pk_mul_f32 v[146:147], v[146:147], v[242:243]
  v_pk_mul_f32 v[148:149], v[148:149], v[242:243]
  v_pk_mul_f32 v[150:151], v[150:151], v[242:243]
  v_pk_mul_f32 v[152:153], v[152:153], v[242:243]
  v_pk_mul_f32 v[154:155], v[154:155], v[242:243]
  v_pk_mul_f32 v[156:157], v[156:157], v[242:243]
  v_pk_mul_f32 v[158:159], v[158:159], v[242:243]
  v_exp_f32 v176, v176
  v_exp_f32 v177, v177
  v_exp_f32 v178, v178
  v_exp_f32 v179, v179
  v_exp_f32 v180, v180
  v_exp_f32 v181, v181
  v_exp_f32 v182, v182
  v_exp_f32 v183, v183
  v_cvt_pk_fp8_f32 v232, v176, v177
  v_cvt_pk_fp8_f32 v232, v178, v179 op_sel:[0, 0, 1]
  ds_write_b32 v12, v232 offset:0
  v_add_f32 v234, v176, v177
  v_add_f32 v235, v178, v179
  v_add_f32 v234, v235, v234
  v_add_f32 v208, v234, v208
  v_cvt_pk_fp8_f32 v233, v180, v181
  v_cvt_pk_fp8_f32 v233, v182, v183 op_sel:[0, 0, 1]
  ds_write_b32 v12, v233 offset:1024
  v_add_f32 v234, v180, v181
  v_add_f32 v235, v182, v183
  v_add_f32 v234, v235, v234
  v_add_f32 v209, v234, v209
  s_waitcnt lgkmcnt(0)
  s_add_u32 s46, s46, 0x4
  s_and_saveexec_b64 s[42:43], 0x1
  v_mov_b32 v232, 0x1
  ds_add_u32 v17, v232
  s_mov_b64 exec, s[42:43]
  .Lmla_hd512_fp8_pp_local_p:
  ds_read_b32 v233, v17
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_u32 vcc, s46, v233
  s_nop 0
  s_cbranch_vccnz .Lmla_hd512_fp8_pp_local_p
  ds_read_b128 v[192:195], v13
  ds_read_b128 v[196:199], v14
  s_add_u32 s37, s29, 0x200
  s_and_b32 s37, s37, 0x3ff
  v_add_u32 v238, s37, v5
  s_add_u32 s36, s26, 0x100
  s_sub_u32 s36, s27, s36
  s_xor_b32 s35, s30, 0x0
  s_waitcnt lgkmcnt(0)
  s_cmp_gt_i32 s36, 0x0
  s_branch .Lmla_hd512_fp8_pp_matrix_phase
  .Lmla_hd512_fp8_pp_masked_schedule:
  ds_read_b64_tr_b8 v[164:165], v10 offset:8192
  ds_read_b64_tr_b8 v[166:167], v10 offset:12352
  s_add_u32 s37, s26, 0x80
  s_cmp_lt_u32 s37, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_masked_next_mask_ready
  v_xor_b32 v8, 0x8000, v8
  v_xor_b32 v9, 0x8000, v9
  s_add_u32 s37, s29, 0x100
  s_and_b32 s37, s37, 0x3ff
  v_add_u32 v232, s37, v6
  ds_read_b128 v[228:231], v232
  .Lmla_hd512_fp8_pp_masked_next_mask_ready:
  ds_read_b64_tr_b8 v[168:169], v11 offset:0
  v_fma_f32 v180, v204, s32, v24
  ds_read_b64_tr_b8 v[212:213], v10 offset:64
  ds_read_b64_tr_b8 v[170:171], v11 offset:4160
  v_fma_f32 v181, v205, s32, v24
  ds_read_b64_tr_b8 v[214:215], v10 offset:4096
  ds_read_b64_tr_b8 v[172:173], v11 offset:8192
  v_fma_f32 v182, v206, s32, v24
  ds_read_b64_tr_b8 v[174:175], v11 offset:12352
  v_fma_f32 v183, v207, s32, v24
  v_max3_f32 v232, v176, v177, v178
  v_max3_f32 v232, v232, v179, v180
  v_max3_f32 v232, v232, v181, v182
  v_max_f32 v232, v183, v232
  v_cmp_lt_f32 vcc, s34, v232
  s_nop 0
  s_cbranch_vccnz .Lmla_hd512_fp8_pp_masked_v2_overflow
  v_exp_f32 v176, v176
  ds_read_b64_tr_b8 v[248:249], v11 offset:64
  v_exp_f32 v177, v177
  ds_read_b64_tr_b8 v[216:217], v10 offset:8256
  v_exp_f32 v178, v178
  ds_read_b64_tr_b8 v[250:251], v11 offset:4096
  v_exp_f32 v179, v179
  v_exp_f32 v180, v180
  ds_read_b64_tr_b8 v[252:253], v11 offset:8256
  v_exp_f32 v181, v181
  ds_read_b64_tr_b8 v[218:219], v10 offset:12288
  v_exp_f32 v182, v182
  ds_read_b64_tr_b8 v[254:255], v11 offset:12288
  v_exp_f32 v183, v183
  v_cvt_pk_fp8_f32 v232, v176, v177
  v_cvt_pk_fp8_f32 v232, v178, v179 op_sel:[0, 0, 1]
  v_cvt_pk_fp8_f32 v233, v180, v181
  v_cvt_pk_fp8_f32 v233, v182, v183 op_sel:[0, 0, 1]
  ds_write2st64_b32 v12, v232, v233 offset0:0 offset1:4
  v_add_f32 v234, v176, v177
  v_add_f32 v235, v178, v179
  v_add_f32 v234, v235, v234
  v_add_f32 v208, v234, v208
  v_add_f32 v234, v180, v181
  v_add_f32 v235, v182, v183
  v_add_f32 v234, v235, v234
  v_add_f32 v209, v234, v209
  s_branch .Lmla_hd512_fp8_pp_softmax_done
  .Lmla_hd512_fp8_pp_masked_v2_overflow:
  ds_read_b64_tr_b8 v[216:217], v10 offset:8256
  ds_read_b64_tr_b8 v[218:219], v10 offset:12288
  s_branch .Lmla_hd512_fp8_pp_flag_overflow
  s_endpgm
.globl mla_hd512_fp8_pp_wide
.p2align 8
.type mla_hd512_fp8_pp_wide,@function
  mla_hd512_fp8_pp_wide:
  s_load_dwordx8 s[64:71], s[0:1], 0x0
  s_load_dwordx8 s[48:55], s[0:1], 0x20
  s_load_dwordx4 s[56:59], s[0:1], 0x40
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s60, s2, 0x2
  s_load_dwordx2 s[60:61], s[70:71], s60
  s_load_dword s32, s[52:53], 0x0
  s_load_dword s33, s[54:55], 0x0
  s_mov_b64 s[4:5], s[64:65]
  s_mov_b64 s[8:9], s[48:49]
  s_mov_b64 s[20:21], s[50:51]
  s_mov_b64 s[16:17], s[66:67]
  s_mov_b64 s[12:13], s[68:69]
  s_lshl_b32 s62, s2, 0xe
  s_add_u32 s4, s4, s62
  s_addc_u32 s5, s5, 0x0
  s_and_b32 s5, s5, 0xffff
  s_mov_b32 s6, 0x4000
  s_mov_b32 s7, 0x20000
  s_lshl_b32 s62, s2, 0xf
  s_add_u32 s8, s8, s62
  s_addc_u32 s9, s9, 0x0
  s_and_b32 s9, s9, 0xffff
  s_mov_b32 s10, 0x8000
  s_mov_b32 s11, 0x20000
  s_or_b32 s62, s20, s21
  s_cmp_eq_u32 s62, 0x0
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_no_lse_descriptor
  s_lshl_b32 s62, s2, 0x7
  s_add_u32 s20, s20, s62
  s_addc_u32 s21, s21, 0x0
  .Lmla_hd512_fp8_pp_wide_no_lse_descriptor:
  s_and_b32 s21, s21, 0xffff
  s_mov_b32 s22, 0x80
  s_mov_b32 s23, 0x20000
  s_mov_b32 s18, s56
  s_mov_b32 s19, s58
  s_waitcnt lgkmcnt(0)
  s_max_i32 s60, s60, 0x0
  s_max_i32 s61, s61, 0x0
  s_min_u32 s60, s60, s59
  s_min_u32 s61, s61, s59
  s_sub_u32 s27, s61, s60
  s_max_i32 s27, s27, 0x0
  s_mov_b32 s61, 0x0
  s_lshl_b64 s[60:61], s[60:61], 0x2
  s_add_u32 s12, s12, s60
  s_addc_u32 s13, s13, s61
  s_lshl_b32 s62, s27, 0x2
  s_and_b32 s13, s13, 0xffff
  s_mov_b32 s14, s62
  s_mov_b32 s15, 0x20000
  v_mov_b32 v232, s57
  v_mul_f32 v232, s32, v232
  v_mul_f32 v232, s33, v232
  s_nop 0
  v_readfirstlane_b32 s32, v232
  .Lmla_hd512_fp8_pp_wide_shared_body:
  s_cmp_le_u32 s59, 0x480000
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_all_nt
  v_and_b32 v1, 0x3f, v0
  v_lshrrev_b32 v232, 0x6, v0
  v_and_b32 v2, 0x1f, v1
  v_and_b32 v3, 0xf, v1
  v_readfirstlane_b32 s25, v232
  s_lshr_b32 s24, s25, 0x2
  s_and_b32 s25, s25, 0x3
  s_lshl_b32 s26, s24, 0x6
  s_add_u32 s28, s27, 0x7f
  s_and_b32 s28, s28, -0x80
  s_add_u32 s28, s28, s26
  s_mov_b32 s29, 0x0
  s_lshl_b32 s31, s25, 0x7
  s_lshl_b32 s37, s24, 0x10
  s_lshl_b32 s38, s25, 0xa
  s_add_u32 s30, s37, s38
  v_lshrrev_b32 v4, 0x4, v1
  v_lshlrev_b32 v4, 0x2, v4
  v_lshrrev_b32 v26, 0x5, v1
  v_and_b32 v232, 0x7, v3
  v_lshrrev_b32 v233, 0x1, v232
  v_lshlrev_b32 v234, 0x7, v232
  v_and_b32 v235, 0x8, v3
  v_lshlrev_b32 v236, 0x9, v235
  v_lshrrev_b32 v235, 0x1, v235
  v_or_b32 v233, v235, v233
  v_add_u32 v234, v236, v234
  s_lshl_b32 s38, s25, 0xd
  s_add_u32 s38, s38, s37
  v_add_u32 v234, s38, v234
  v_lshrrev_b32 v235, 0x1, v4
  v_or_b32 v8, 0x0, v235
  v_xor_b32 v8, v233, v8
  v_lshl_add_u32 v8, v8, 0x4, v234
  v_or_b32 v9, 0x1, v235
  v_xor_b32 v9, v233, v9
  v_lshl_add_u32 v9, v9, 0x4, v234
  v_and_b32 v232, 0xe, v3
  v_lshlrev_b32 v232, 0x6, v232
  v_and_b32 v233, 0x1, v1
  v_lshl_add_u32 v232, v233, 0x3, v232
  v_lshl_add_u32 v232, v26, 0xe, v232
  v_add_u32 v232, s30, v232
  v_bfe_u32 v233, v3, 0x2, 0x2
  v_bfe_u32 v234, v1, 0x4, 0x1
  v_xor_b32 v233, v234, v233
  v_xor_b32 v10, 0x0, v233
  v_lshl_add_u32 v10, v10, 0x4, v232
  v_xor_b32 v11, 0x2, v233
  v_lshl_add_u32 v11, v11, 0x4, v232
  s_mov_b32 s30, s38
  v_lshrrev_b32 v25, 0x3, v1
  v_and_b32 v232, 0x7, v1
  v_bfe_u32 v233, v1, 0x4, 0x2
  v_xor_b32 v232, v233, v232
  v_lshlrev_b32 v29, 0x4, v232
  v_xor_b32 v31, 0x40, v29
  v_mov_b32 v232, v29
  v_mov_b32 v29, s17
  v_add_co_u32 v28, vcc, s16, v232
  v_addc_co_u32 v29, vcc, 0x0, v29, vcc
  v_mov_b32 v232, v31
  v_mov_b32 v31, s17
  v_add_co_u32 v30, vcc, s16, v232
  v_addc_co_u32 v31, vcc, 0x0, v31, vcc
  s_getpc_b64 s[44:45]
  .Lmla_hd512_fp8_pp_wide_zero_pc:
  s_add_u32 s44, s44, .Lpp_zero - .Lmla_hd512_fp8_pp_wide_zero_pc
  s_addc_u32 s45, s45, 0x0
  v_mov_b32 v19, s44
  v_mov_b32 v20, s45
  s_lshl_b32 s37, s24, 0xa
  s_add_u32 s37, s37, 0x20000
  s_lshl_b32 s38, s25, 0x6
  s_add_u32 s38, s38, s37
  v_lshl_add_u32 v6, v4, 0x2, s38
  v_lshl_add_u32 v5, v25, 0x2, s38
  s_lshl_b32 s37, s24, 0xb
  s_add_u32 s37, s37, 0x20800
  v_mov_b32 v234, s25
  v_bfe_u32 v232, v3, 0x2, 0x1
  v_xor_b32 v232, v3, v232
  v_and_b32 v233, 0x3, v3
  v_bfe_u32 v235, v3, 0x3, 0x1
  v_xor_b32 v233, v235, v233
  v_xor_b32 v233, v234, v233
  v_lshl_add_u32 v12, v232, 0x2, v233
  v_lshlrev_b32 v12, 0x4, v12
  v_add_u32 v12, s37, v12
  v_add_u32 v12, v4, v12
  v_lshl_add_u32 v234, v26, 0x1, 0x0
  v_bfe_u32 v232, v2, 0x2, 0x1
  v_xor_b32 v232, v2, v232
  v_and_b32 v233, 0x3, v2
  v_bfe_u32 v235, v2, 0x3, 0x1
  v_xor_b32 v233, v235, v233
  v_xor_b32 v233, v234, v233
  v_lshl_add_u32 v13, v232, 0x2, v233
  v_lshlrev_b32 v13, 0x4, v13
  v_add_u32 v13, s37, v13
  v_lshl_add_u32 v234, v26, 0x1, 0x1
  v_bfe_u32 v232, v2, 0x2, 0x1
  v_xor_b32 v232, v2, v232
  v_and_b32 v233, 0x3, v2
  v_bfe_u32 v235, v2, 0x3, 0x1
  v_xor_b32 v233, v235, v233
  v_xor_b32 v233, v234, v233
  v_lshl_add_u32 v14, v232, 0x2, v233
  v_lshlrev_b32 v14, 0x4, v14
  v_add_u32 v14, s37, v14
  s_lshl_b32 s37, s24, 0x9
  s_add_u32 s37, s37, 0x21800
  v_lshl_add_u32 v16, v3, 0x4, s37
  s_lshl_b32 s37, s25, 0x2
  v_add_u32 v15, s37, v16
  s_mov_b32 s37, 0x21c00
  v_mov_b32 v17, s24
  v_lshl_add_u32 v17, v17, 0x2, s37
  v_xor_b32 v18, 0x4, v17
  s_cmp_lt_u32 s27, 0xc0
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_tail_prefetch_done
  s_sub_u32 s41, s27, 0x1
  s_and_b32 s41, s41, -0x40
  s_lshl_b32 s37, s41, 0x2
  v_lshl_add_u32 v246, v1, 0x2, s37
  v_subrev_u32 v247, 0x100, v246
  buffer_load_dword v246, v246, s[12:15], 0x0 offen
  buffer_load_dword v247, v247, s[12:15], 0x0 offen
  .Lmla_hd512_fp8_pp_wide_tail_prefetch_done:
  s_cmp_eq_u32 s25, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_seed_ids_0_done
  s_add_u32 s37, s26, 0x0
  s_cmp_lt_u32 s37, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_seed_ids_0_done
  s_lshl_b32 s37, s37, 0x2
  s_add_u32 s38, s29, 0x0
  s_and_b32 s38, s38, 0x3ff
  s_lshl_b32 s39, s24, 0xa
  s_add_u32 s39, s39, 0x20000
  s_add_u32 m0, s39, s38
  v_lshl_add_u32 v232, v1, 0x2, s37
  buffer_load_dword v232, s[12:15], 0x0 offen lds
  .Lmla_hd512_fp8_pp_wide_seed_ids_0_done:
  s_cmp_eq_u32 s25, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_seed_ids_1_done
  s_add_u32 s37, s26, 0x80
  s_cmp_lt_u32 s37, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_seed_ids_1_done
  s_lshl_b32 s37, s37, 0x2
  s_add_u32 s38, s29, 0x100
  s_and_b32 s38, s38, 0x3ff
  s_lshl_b32 s39, s24, 0xa
  s_add_u32 s39, s39, 0x20000
  s_add_u32 m0, s39, s38
  v_lshl_add_u32 v232, v1, 0x2, s37
  buffer_load_dword v232, s[12:15], 0x0 offen lds
  .Lmla_hd512_fp8_pp_wide_seed_ids_1_done:
  s_cmp_eq_u32 s25, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_seed_ids_2_done
  s_add_u32 s37, s26, 0x100
  s_cmp_lt_u32 s37, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_seed_ids_2_done
  s_lshl_b32 s37, s37, 0x2
  s_add_u32 s38, s29, 0x200
  s_and_b32 s38, s38, 0x3ff
  s_lshl_b32 s39, s24, 0xa
  s_add_u32 s39, s39, 0x20000
  s_add_u32 m0, s39, s38
  v_lshl_add_u32 v232, v1, 0x2, s37
  buffer_load_dword v232, s[12:15], 0x0 offen lds
  .Lmla_hd512_fp8_pp_wide_seed_ids_2_done:
  s_cmp_eq_u32 s25, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_seed_ids_3_done
  s_add_u32 s37, s26, 0x180
  s_cmp_lt_u32 s37, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_seed_ids_3_done
  s_lshl_b32 s37, s37, 0x2
  s_add_u32 s38, s29, 0x300
  s_and_b32 s38, s38, 0x3ff
  s_lshl_b32 s39, s24, 0xa
  s_add_u32 s39, s39, 0x20000
  s_add_u32 m0, s39, s38
  v_lshl_add_u32 v232, v1, 0x2, s37
  buffer_load_dword v232, s[12:15], 0x0 offen lds
  .Lmla_hd512_fp8_pp_wide_seed_ids_3_done:
  s_lshl_b32 s56, s24, 0x2
  s_or_b32 s56, s56, s25
  s_lshr_b32 s57, s56, 0x1
  s_lshl_b32 s58, s57, 0xc
  s_and_b32 s57, s57, 0x1
  s_lshl_b32 s57, s57, 0x6
  s_and_b32 s56, s56, 0x1
  s_lshl_b32 s59, s56, 0xb
  s_add_u32 s59, s59, s58
  s_add_u32 s59, s59, 0x8000
  s_lshl_b32 s56, s56, 0x8
  s_add_u32 s58, s58, s56
  v_and_b32 v232, 0x7, v1
  v_bfe_u32 v233, v1, 0x4, 0x2
  v_xor_b32 v232, v233, v232
  v_lshlrev_b32 v232, 0x4, v232
  v_xor_b32 v232, s57, v232
  v_lshl_add_u32 v232, v25, 0x9, v232
  s_mov_b32 m0, s59
  v_add_u32 v232, s58, v232
  buffer_load_dwordx4 v232, s[4:7], 0x0 offen lds
  s_add_u32 m0, s59, 0x400
  v_add_u32 v232, 0x80, v232
  buffer_load_dwordx4 v232, s[4:7], 0x0 offen lds
  v_mov_b64 v[96:97], 0x0
  v_mov_b64 v[98:99], 0x0
  v_mov_b64 v[100:101], 0x0
  v_mov_b64 v[102:103], 0x0
  v_mov_b64 v[104:105], 0x0
  v_mov_b64 v[106:107], 0x0
  v_mov_b64 v[108:109], 0x0
  v_mov_b64 v[110:111], 0x0
  v_mov_b64 v[112:113], 0x0
  v_mov_b64 v[114:115], 0x0
  v_mov_b64 v[116:117], 0x0
  v_mov_b64 v[118:119], 0x0
  v_mov_b64 v[120:121], 0x0
  v_mov_b64 v[122:123], 0x0
  v_mov_b64 v[124:125], 0x0
  v_mov_b64 v[126:127], 0x0
  v_mov_b64 v[128:129], 0x0
  v_mov_b64 v[130:131], 0x0
  v_mov_b64 v[132:133], 0x0
  v_mov_b64 v[134:135], 0x0
  v_mov_b64 v[136:137], 0x0
  v_mov_b64 v[138:139], 0x0
  v_mov_b64 v[140:141], 0x0
  v_mov_b64 v[142:143], 0x0
  v_mov_b64 v[144:145], 0x0
  v_mov_b64 v[146:147], 0x0
  v_mov_b64 v[148:149], 0x0
  v_mov_b64 v[150:151], 0x0
  v_mov_b64 v[152:153], 0x0
  v_mov_b64 v[154:155], 0x0
  v_mov_b64 v[156:157], 0x0
  v_mov_b64 v[158:159], 0x0
  v_mov_b64 v[208:209], 0x0
  v_mov_b32 v21, 0xff800000
  v_mov_b32 v23, 0x0
  v_mov_b32 v22, 0xff800000
  v_mov_b32 v24, 0x0
  v_mov_b32 v27, 0xff800000
  s_mov_b32 s34, 0xff800000
  s_cmp_eq_u32 s25, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_seed_flags_done
  s_and_saveexec_b64 s[42:43], 0x1
  v_mov_b32 v232, 0x0
  ds_write_b32 v17, v232
  s_mov_b64 exec, s[42:43]
  .Lmla_hd512_fp8_pp_wide_seed_flags_done:
  s_waitcnt vmcnt(0) & lgkmcnt(0)
  s_cmp_lt_u32 s27, 0xc0
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_tail_trim_done
  s_sub_u32 s37, s27, s41
  v_cmp_gt_u32 vcc, s37, v1
  v_cndmask_b32 v246, -0x1, v246, vcc
  v_cmp_gt_u32 vcc, s18, v246
  s_nop 0
  s_cbranch_vccnz .Lmla_hd512_fp8_pp_wide_tail_trim_done
  v_cmp_gt_u32 vcc, s18, v247
  s_sub_u32 s37, s41, 0x40
  s_cbranch_vccnz .Lmla_hd512_fp8_pp_wide_tail_keep_previous
  s_mov_b32 s27, s37
  s_branch .Lmla_hd512_fp8_pp_wide_tail_update_end
  .Lmla_hd512_fp8_pp_wide_tail_keep_previous:
  s_mov_b32 s27, s41
  .Lmla_hd512_fp8_pp_wide_tail_update_end:
  s_add_u32 s28, s27, 0x7f
  s_and_b32 s28, s28, -0x80
  s_add_u32 s28, s28, s26
  .Lmla_hd512_fp8_pp_wide_tail_trim_done:
  s_barrier
  s_cmp_lt_u32 s26, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_seed_kv_done
  s_add_u32 s37, s29, 0x0
  s_and_b32 s37, s37, 0x3ff
  v_add_u32 v238, s37, v5
  s_add_u32 s36, s26, 0x0
  s_sub_u32 s36, s27, s36
  s_xor_b32 s35, s30, 0x0
  ds_read2_b32 v[220:221], v238 offset0:0 offset1:8
  s_waitcnt lgkmcnt(0)
  s_cmp_ge_u32 s36, 0x40
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_seed_gather_full
  s_lshl_b32 s37, s25, 0x4
  v_add_u32 v232, 0x0, v25
  v_add_u32 v232, s37, v232
  v_cmp_gt_u32 vcc, s36, v232
  v_cndmask_b32 v220, -0x1, v220, vcc
  v_add_u32 v232, 0x8, v25
  v_add_u32 v232, s37, v232
  v_cmp_gt_u32 vcc, s36, v232
  v_cndmask_b32 v221, -0x1, v221, vcc
  .Lmla_hd512_fp8_pp_wide_seed_gather_full:
  s_lshl_b32 s56, s24, 0x10
  s_lshl_b32 s57, s25, 0xd
  s_add_u32 s56, s56, s57
  s_sub_u32 s56, 0x8000, s56
  v_add_u32 v240, s56, v8
  v_add_u32 v241, s56, v9
  s_add_u32 m0, s35, 0x0
  v_mad_u64_u32 v[232:233], vcc, v220, s19, v[28:29]
  v_cmp_gt_u32 vcc, s18, v220
  v_cndmask_b32 v232, v19, v232, vcc
  v_cndmask_b32 v233, v20, v233, vcc
  global_load_lds_dwordx4 v[232:233], off nt
  ds_read_b128 v[32:35], v240 offset:0
  ds_read_b128 v[36:39], v241 offset:0
  s_add_u32 m0, s35, 0x380
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:128
  ds_read_b128 v[40:43], v240 offset:1024
  ds_read_b128 v[44:47], v241 offset:1024
  s_add_u32 m0, s35, 0x700
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:256
  ds_read_b128 v[48:51], v240 offset:2048
  ds_read_b128 v[52:55], v241 offset:2048
  s_add_u32 m0, s35, 0xa80
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:384
  ds_read_b128 v[56:59], v240 offset:3072
  ds_read_b128 v[60:63], v241 offset:3072
  s_add_u32 m0, s35, 0x1000
  v_mad_u64_u32 v[232:233], vcc, v221, s19, v[30:31]
  v_cmp_gt_u32 vcc, s18, v221
  v_cndmask_b32 v232, v19, v232, vcc
  v_cndmask_b32 v233, v20, v233, vcc
  global_load_lds_dwordx4 v[232:233], off nt
  ds_read_b128 v[64:67], v240 offset:8192
  ds_read_b128 v[68:71], v241 offset:8192
  s_add_u32 m0, s35, 0x1380
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:128
  ds_read_b128 v[72:75], v240 offset:9216
  ds_read_b128 v[76:79], v241 offset:9216
  s_add_u32 m0, s35, 0x1700
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:256
  ds_read_b128 v[80:83], v240 offset:10240
  ds_read_b128 v[84:87], v241 offset:10240
  s_add_u32 m0, s35, 0x1a80
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:384
  ds_read_b128 v[88:91], v240 offset:11264
  ds_read_b128 v[92:95], v241 offset:11264
  .Lmla_hd512_fp8_pp_wide_seed_kv_done:
  s_waitcnt vmcnt(0) & lgkmcnt(0)
  s_barrier
  s_cmp_eq_u32 s24, 0x0
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_seed_qk
  s_barrier
  .Lmla_hd512_fp8_pp_wide_seed_qk:
  s_setprio 1
  s_cmp_lt_u32 s26, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_seed_qk_done
  s_add_u32 s37, s26, 0x80
  s_cmp_lt_u32 s37, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_seed_qk_last
  s_add_u32 s37, s29, 0x100
  s_and_b32 s37, s37, 0x3ff
  v_add_u32 v238, s37, v5
  s_add_u32 s36, s26, 0x80
  s_sub_u32 s36, s27, s36
  s_xor_b32 s35, s30, 0x8000
  ds_read2_b32 v[220:221], v238 offset0:0 offset1:8
  v_add_u32 v232, s29, v6
  ds_read_b128 v[228:231], v232
  ds_read_b128 v[176:179], v8 offset:0
  ds_read_b128 v[180:183], v9 offset:0
  ds_read_b128 v[184:187], v8 offset:1024
  ds_read_b128 v[188:191], v9 offset:1024
  s_waitcnt lgkmcnt(2)
  s_cmp_ge_u32 s36, 0x40
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_seed_fill_refill_full
  s_lshl_b32 s37, s25, 0x4
  v_add_u32 v232, 0x0, v25
  v_add_u32 v232, s37, v232
  v_cmp_gt_u32 vcc, s36, v232
  v_cndmask_b32 v220, -0x1, v220, vcc
  v_add_u32 v232, 0x8, v25
  v_add_u32 v232, s37, v232
  v_cmp_gt_u32 vcc, s36, v232
  v_cndmask_b32 v221, -0x1, v221, vcc
  .Lmla_hd512_fp8_pp_wide_seed_fill_refill_full:
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[176:183], v[32:39], 0x0
  ds_read_b128 v[192:195], v8 offset:2048
  s_add_u32 m0, s35, 0x0
  v_mad_u64_u32 v[232:233], vcc, v220, s19, v[28:29]
  v_cmp_gt_u32 vcc, s18, v220
  v_cndmask_b32 v232, v19, v232, vcc
  v_cndmask_b32 v233, v20, v233, vcc
  global_load_lds_dwordx4 v[232:233], off nt
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[176:183], v[64:71], 0x0
  ds_read_b128 v[196:199], v9 offset:2048
  s_add_u32 m0, s35, 0x380
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:128
  s_waitcnt lgkmcnt(2)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[184:191], v[40:47], v[200:203]
  ds_read_b128 v[176:179], v8 offset:3072
  s_add_u32 m0, s35, 0x700
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:256
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[184:191], v[72:79], v[204:207]
  ds_read_b128 v[180:183], v9 offset:3072
  s_add_u32 m0, s35, 0xa80
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:384
  s_waitcnt lgkmcnt(2)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[192:199], v[48:55], v[200:203]
  s_add_u32 m0, s35, 0x1000
  v_mad_u64_u32 v[232:233], vcc, v221, s19, v[30:31]
  v_cmp_gt_u32 vcc, s18, v221
  v_cndmask_b32 v232, v19, v232, vcc
  v_cndmask_b32 v233, v20, v233, vcc
  global_load_lds_dwordx4 v[232:233], off nt
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[192:199], v[80:87], v[204:207]
  s_add_u32 m0, s35, 0x1380
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:128
  s_waitcnt lgkmcnt(0)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[176:183], v[56:63], v[200:203]
  s_add_u32 m0, s35, 0x1700
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:256
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[176:183], v[88:95], v[204:207]
  s_add_u32 m0, s35, 0x1a80
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:384
  s_sub_u32 s37, s27, s26
  s_cmp_ge_u32 s37, 0x40
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_seed_fill_full
  s_lshl_b32 s38, s25, 0x4
  v_add_u32 v232, s38, v4
  v_add_u32 v233, 0x0, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v228, -0x1, v228, vcc
  v_add_u32 v233, 0x1, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v229, -0x1, v229, vcc
  v_add_u32 v233, 0x2, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v230, -0x1, v230, vcc
  v_add_u32 v233, 0x3, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v231, -0x1, v231, vcc
  .Lmla_hd512_fp8_pp_wide_seed_fill_full:
  v_cmp_gt_u32 vcc, s18, v228
  v_cndmask_b32 v200, v27, v200, vcc
  v_cndmask_b32 v204, v27, v204, vcc
  v_cmp_gt_u32 vcc, s18, v229
  v_cndmask_b32 v201, v27, v201, vcc
  v_cndmask_b32 v205, v27, v205, vcc
  v_cmp_gt_u32 vcc, s18, v230
  v_cndmask_b32 v202, v27, v202, vcc
  v_cndmask_b32 v206, v27, v206, vcc
  v_cmp_gt_u32 vcc, s18, v231
  v_cndmask_b32 v203, v27, v203, vcc
  v_cndmask_b32 v207, v27, v207, vcc
  s_branch .Lmla_hd512_fp8_pp_wide_seed_max
  .Lmla_hd512_fp8_pp_wide_seed_qk_last:
  v_add_u32 v232, s29, v6
  ds_read_b128 v[228:231], v232
  ds_read_b128 v[176:179], v8 offset:0
  ds_read_b128 v[180:183], v9 offset:0
  ds_read_b128 v[184:187], v8 offset:1024
  ds_read_b128 v[188:191], v9 offset:1024
  s_waitcnt lgkmcnt(2)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[176:183], v[32:39], 0x0
  ds_read_b128 v[192:195], v8 offset:2048
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[176:183], v[64:71], 0x0
  ds_read_b128 v[196:199], v9 offset:2048
  s_waitcnt lgkmcnt(2)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[184:191], v[40:47], v[200:203]
  ds_read_b128 v[176:179], v8 offset:3072
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[184:191], v[72:79], v[204:207]
  ds_read_b128 v[180:183], v9 offset:3072
  s_waitcnt lgkmcnt(2)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[192:199], v[48:55], v[200:203]
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[192:199], v[80:87], v[204:207]
  s_waitcnt lgkmcnt(0)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[176:183], v[56:63], v[200:203]
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[176:183], v[88:95], v[204:207]
  s_sub_u32 s37, s27, s26
  s_cmp_ge_u32 s37, 0x40
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_seed_full
  s_lshl_b32 s38, s25, 0x4
  v_add_u32 v232, s38, v4
  v_add_u32 v233, 0x0, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v228, -0x1, v228, vcc
  v_add_u32 v233, 0x1, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v229, -0x1, v229, vcc
  v_add_u32 v233, 0x2, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v230, -0x1, v230, vcc
  v_add_u32 v233, 0x3, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v231, -0x1, v231, vcc
  .Lmla_hd512_fp8_pp_wide_seed_full:
  v_cmp_gt_u32 vcc, s18, v228
  v_cndmask_b32 v200, v27, v200, vcc
  v_cndmask_b32 v204, v27, v204, vcc
  v_cmp_gt_u32 vcc, s18, v229
  v_cndmask_b32 v201, v27, v201, vcc
  v_cndmask_b32 v205, v27, v205, vcc
  v_cmp_gt_u32 vcc, s18, v230
  v_cndmask_b32 v202, v27, v202, vcc
  v_cndmask_b32 v206, v27, v206, vcc
  v_cmp_gt_u32 vcc, s18, v231
  v_cndmask_b32 v203, v27, v203, vcc
  v_cndmask_b32 v207, v27, v207, vcc
  .Lmla_hd512_fp8_pp_wide_seed_max:
  v_max3_f32 v232, v200, v201, v202
  v_max_f32 v232, v203, v232
  v_mov_b32 v233, v232
  v_max3_f32 v234, v204, v205, v206
  v_max_f32 v234, v207, v234
  v_mov_b32 v235, v234
  s_nop 2
  v_permlane16_swap_b32 v233, v232
  v_max_f32 v232, v233, v232
  v_mov_b32 v233, v232
  v_permlane16_swap_b32 v235, v234
  v_max_f32 v234, v235, v234
  v_mov_b32 v235, v234
  s_nop 2
  v_permlane32_swap_b32 v233, v232
  v_max_f32 v232, v233, v232
  v_permlane32_swap_b32 v235, v234
  v_max_f32 v234, v235, v234
  s_and_saveexec_b64 s[42:43], 0xffff
  ds_write_b32 v15, v232 offset:0
  ds_write_b32 v15, v234 offset:256
  s_mov_b64 exec, s[42:43]
  s_waitcnt lgkmcnt(0)
  .Lmla_hd512_fp8_pp_wide_seed_qk_done:
  s_setprio 0
  s_barrier
  .Lmla_hd512_fp8_pp_wide_softmax_phase:
  s_cmp_lt_u32 s26, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_softmax_done
  ds_read_b64_tr_b8 v[160:161], v10 offset:0
  ds_read_b64_tr_b8 v[162:163], v10 offset:4160
  ds_read_b64_tr_b8 v[164:165], v10 offset:8192
  ds_read_b64_tr_b8 v[166:167], v10 offset:12352
  s_sub_u32 s37, s27, s26
  s_cmp_ge_u32 s37, 0x40
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_softmax_mask_full
  s_lshl_b32 s38, s25, 0x4
  v_add_u32 v232, s38, v4
  v_add_u32 v233, 0x0, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v228, -0x1, v228, vcc
  v_add_u32 v233, 0x1, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v229, -0x1, v229, vcc
  v_add_u32 v233, 0x2, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v230, -0x1, v230, vcc
  v_add_u32 v233, 0x3, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v231, -0x1, v231, vcc
  .Lmla_hd512_fp8_pp_wide_softmax_mask_full:
  v_cmp_gt_u32 vcc, s18, v228
  v_cndmask_b32 v200, v27, v200, vcc
  v_cndmask_b32 v204, v27, v204, vcc
  v_cmp_gt_u32 vcc, s18, v229
  v_cndmask_b32 v201, v27, v201, vcc
  v_cndmask_b32 v205, v27, v205, vcc
  v_cmp_gt_u32 vcc, s18, v230
  v_cndmask_b32 v202, v27, v202, vcc
  v_cndmask_b32 v206, v27, v206, vcc
  v_cmp_gt_u32 vcc, s18, v231
  v_cndmask_b32 v203, v27, v203, vcc
  v_cndmask_b32 v207, v27, v207, vcc
  s_add_u32 s37, s26, 0x80
  s_cmp_lt_u32 s37, s27
  s_cselect_b32 s40, 0x1, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_next_mask_ready
  v_xor_b32 v8, 0x8000, v8
  v_xor_b32 v9, 0x8000, v9
  s_add_u32 s37, s29, 0x100
  s_and_b32 s37, s37, 0x3ff
  v_add_u32 v232, s37, v6
  ds_read_b128 v[228:231], v232
  .Lmla_hd512_fp8_pp_wide_next_mask_ready:
  ds_read_b64_tr_b8 v[168:169], v11 offset:0
  ds_read_b64_tr_b8 v[170:171], v11 offset:4160
  ds_read_b64_tr_b8 v[172:173], v11 offset:8192
  ds_read_b64_tr_b8 v[174:175], v11 offset:12352
  ds_read_b64_tr_b8 v[212:213], v10 offset:64
  ds_read_b64_tr_b8 v[214:215], v10 offset:4096
  ds_read_b64_tr_b8 v[216:217], v10 offset:8256
  ds_read_b64_tr_b8 v[218:219], v10 offset:12288
  s_cmp_lt_u32 s26, 0x80
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_frozen_softmax
  ds_read_b128 v[232:235], v16 offset:0
  ds_read_b128 v[236:239], v16 offset:256
  s_waitcnt lgkmcnt(0)
  v_max3_f32 v232, v232, v233, v234
  v_max_f32 v232, v235, v232
  v_mul_f32 v232, s32, v232
  v_max_f32 v232, v21, v232
  v_cmp_ne_u32 vcc, 0xff800000, v232
  v_sub_f32 v23, 0x40a00000, v232
  v_cndmask_b32 v23, 0x0, v23, vcc
  v_mov_b32 v21, v232
  v_max3_f32 v236, v236, v237, v238
  v_max_f32 v236, v239, v236
  v_mul_f32 v236, s32, v236
  v_max_f32 v236, v22, v236
  v_cmp_ne_u32 vcc, 0xff800000, v236
  v_sub_f32 v24, 0x40a00000, v236
  v_cndmask_b32 v24, 0x0, v24, vcc
  v_mov_b32 v22, v236
  s_mov_b32 s34, 0x41066666
  v_readfirstlane_b32 s37, v21
  s_cmp_eq_u32 s37, 0xff800000
  s_cselect_b32 s34, 0xff800000, s34
  v_fma_f32 v176, v200, s32, v23
  v_fma_f32 v177, v201, s32, v23
  v_fma_f32 v178, v202, s32, v23
  v_fma_f32 v179, v203, s32, v23
  v_fma_f32 v180, v204, s32, v24
  v_fma_f32 v181, v205, s32, v24
  v_fma_f32 v182, v206, s32, v24
  v_fma_f32 v183, v207, s32, v24
  v_exp_f32 v176, v176
  v_exp_f32 v177, v177
  v_exp_f32 v178, v178
  v_exp_f32 v179, v179
  v_exp_f32 v180, v180
  v_exp_f32 v181, v181
  v_exp_f32 v182, v182
  v_exp_f32 v183, v183
  v_cvt_pk_fp8_f32 v232, v176, v177
  v_cvt_pk_fp8_f32 v232, v178, v179 op_sel:[0, 0, 1]
  ds_write_b32 v12, v232 offset:0
  v_add_f32 v234, v176, v177
  v_add_f32 v235, v178, v179
  v_add_f32 v234, v235, v234
  v_add_f32 v208, v234, v208
  v_cvt_pk_fp8_f32 v233, v180, v181
  v_cvt_pk_fp8_f32 v233, v182, v183 op_sel:[0, 0, 1]
  ds_write_b32 v12, v233 offset:1024
  v_add_f32 v234, v180, v181
  v_add_f32 v235, v182, v183
  v_add_f32 v234, v235, v234
  v_add_f32 v209, v234, v209
  s_branch .Lmla_hd512_fp8_pp_wide_softmax_done
  .Lmla_hd512_fp8_pp_wide_frozen_softmax:
  v_mov_b64 v[210:211], v[208:209]
  v_fma_f32 v176, v200, s32, v23
  v_fma_f32 v177, v201, s32, v23
  v_fma_f32 v178, v202, s32, v23
  v_fma_f32 v179, v203, s32, v23
  v_fma_f32 v180, v204, s32, v24
  v_fma_f32 v181, v205, s32, v24
  v_fma_f32 v182, v206, s32, v24
  v_fma_f32 v183, v207, s32, v24
  v_max3_f32 v232, v176, v177, v178
  v_max3_f32 v232, v232, v179, v180
  v_max3_f32 v232, v232, v181, v182
  v_max_f32 v232, v183, v232
  v_cmp_lt_f32 vcc, s34, v232
  s_nop 0
  s_cbranch_vccnz .Lmla_hd512_fp8_pp_wide_flag_overflow
  v_exp_f32 v176, v176
  v_exp_f32 v177, v177
  v_exp_f32 v178, v178
  v_exp_f32 v179, v179
  v_exp_f32 v180, v180
  v_exp_f32 v181, v181
  v_exp_f32 v182, v182
  v_exp_f32 v183, v183
  v_cvt_pk_fp8_f32 v232, v176, v177
  v_cvt_pk_fp8_f32 v232, v178, v179 op_sel:[0, 0, 1]
  ds_write_b32 v12, v232 offset:0
  v_add_f32 v234, v176, v177
  v_add_f32 v235, v178, v179
  v_add_f32 v234, v235, v234
  v_add_f32 v208, v234, v208
  v_cvt_pk_fp8_f32 v233, v180, v181
  v_cvt_pk_fp8_f32 v233, v182, v183 op_sel:[0, 0, 1]
  ds_write_b32 v12, v233 offset:1024
  v_add_f32 v234, v180, v181
  v_add_f32 v235, v182, v183
  v_add_f32 v234, v235, v234
  v_add_f32 v209, v234, v209
  s_branch .Lmla_hd512_fp8_pp_wide_softmax_done
  .Lmla_hd512_fp8_pp_wide_flag_overflow:
  s_and_saveexec_b64 s[42:43], 0x1
  v_mov_b32 v232, 0x1
  ds_or_b32 v17, v232
  s_mov_b64 exec, s[42:43]
  .Lmla_hd512_fp8_pp_wide_softmax_done:
  s_cmp_lt_u32 s26, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_softmax_no_v
  ds_read_b64_tr_b8 v[248:249], v11 offset:64
  ds_read_b64_tr_b8 v[250:251], v11 offset:4096
  ds_read_b64_tr_b8 v[252:253], v11 offset:8256
  ds_read_b64_tr_b8 v[254:255], v11 offset:12288
  v_xor_b32 v10, 0x8000, v10
  v_xor_b32 v11, 0x8000, v11
  s_waitcnt lgkmcnt(0)
  s_branch .Lmla_hd512_fp8_pp_wide_softmax_wait_done
  .Lmla_hd512_fp8_pp_wide_softmax_no_v:
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(0)
  .Lmla_hd512_fp8_pp_wide_softmax_wait_done:
  s_setprio 1
  s_barrier
  s_cmp_lt_u32 s26, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_advance_empty
  ds_read_b128 v[192:195], v13
  ds_read_b128 v[196:199], v14
  ds_read_b32 v232, v17
  s_add_u32 s37, s29, 0x200
  s_and_b32 s37, s37, 0x3ff
  v_add_u32 v238, s37, v5
  s_add_u32 s36, s26, 0x100
  s_sub_u32 s36, s27, s36
  s_xor_b32 s35, s30, 0x0
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s37, v232
  s_cmp_eq_u32 s37, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_rollback
  .Lmla_hd512_fp8_pp_wide_matrix_phase:
  s_cmp_gt_i32 s36, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_matrix_drain
  v_mfma_f32_32x32x64_f8f6f4 v[96:111], v[160:167], v[192:199], v[96:111]
  ds_read2_b32 v[220:221], v238 offset0:0 offset1:8
  v_mfma_f32_32x32x64_f8f6f4 v[112:127], v[168:175], v[192:199], v[112:127]
  s_waitcnt vmcnt(0)
  ds_read_b128 v[176:179], v8 offset:0
  ds_read_b128 v[180:183], v9 offset:0
  ds_read_b128 v[184:187], v8 offset:1024
  ds_read_b128 v[188:191], v9 offset:1024
  v_mfma_f32_32x32x64_f8f6f4 v[128:143], v[212:219], v[192:199], v[128:143]
  s_cmp_eq_u32 s25, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_refill_indices_done
  s_add_u32 s37, s26, 0x200
  s_cmp_lt_u32 s37, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_refill_indices_done
  s_lshl_b32 s37, s37, 0x2
  s_add_u32 s38, s29, 0x400
  s_and_b32 s38, s38, 0x3ff
  s_lshl_b32 s39, s24, 0xa
  s_add_u32 s39, s39, 0x20000
  s_add_u32 m0, s39, s38
  v_lshl_add_u32 v232, v1, 0x2, s37
  buffer_load_dword v232, s[12:15], 0x0 offen lds
  .Lmla_hd512_fp8_pp_wide_refill_indices_done:
  v_mfma_f32_32x32x64_f8f6f4 v[144:159], v[248:255], v[192:199], v[144:159]
  s_add_u32 s26, s26, 0x80
  s_add_u32 s29, s29, 0x100
  s_and_b32 s29, s29, 0x3ff
  s_xor_b32 s30, s30, 0x8000
  s_waitcnt lgkmcnt(2)
  s_cmp_ge_u32 s36, 0x40
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_matrix_refill_full
  s_lshl_b32 s37, s25, 0x4
  v_add_u32 v232, 0x0, v25
  v_add_u32 v232, s37, v232
  v_cmp_gt_u32 vcc, s36, v232
  v_cndmask_b32 v220, -0x1, v220, vcc
  v_add_u32 v232, 0x8, v25
  v_add_u32 v232, s37, v232
  v_cmp_gt_u32 vcc, s36, v232
  v_cndmask_b32 v221, -0x1, v221, vcc
  .Lmla_hd512_fp8_pp_wide_matrix_refill_full:
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[176:183], v[32:39], 0x0
  ds_read_b128 v[192:195], v8 offset:2048
  s_add_u32 m0, s35, 0x0
  v_mad_u64_u32 v[232:233], vcc, v220, s19, v[28:29]
  v_cmp_gt_u32 vcc, s18, v220
  v_cndmask_b32 v232, v19, v232, vcc
  v_cndmask_b32 v233, v20, v233, vcc
  global_load_lds_dwordx4 v[232:233], off nt
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[176:183], v[64:71], 0x0
  ds_read_b128 v[196:199], v9 offset:2048
  s_add_u32 m0, s35, 0x380
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:128
  s_waitcnt lgkmcnt(2)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[184:191], v[40:47], v[200:203]
  ds_read_b128 v[176:179], v8 offset:3072
  s_add_u32 m0, s35, 0x700
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:256
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[184:191], v[72:79], v[204:207]
  ds_read_b128 v[180:183], v9 offset:3072
  s_add_u32 m0, s35, 0xa80
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:384
  s_waitcnt lgkmcnt(2)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[192:199], v[48:55], v[200:203]
  s_add_u32 m0, s35, 0x1000
  v_mad_u64_u32 v[232:233], vcc, v221, s19, v[30:31]
  v_cmp_gt_u32 vcc, s18, v221
  v_cndmask_b32 v232, v19, v232, vcc
  v_cndmask_b32 v233, v20, v233, vcc
  global_load_lds_dwordx4 v[232:233], off nt
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[192:199], v[80:87], v[204:207]
  s_add_u32 m0, s35, 0x1380
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:128
  s_waitcnt lgkmcnt(0)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[176:183], v[56:63], v[200:203]
  s_add_u32 m0, s35, 0x1700
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:256
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[176:183], v[88:95], v[204:207]
  s_add_u32 m0, s35, 0x1a80
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:384
  s_branch .Lmla_hd512_fp8_pp_wide_matrix_done
  .Lmla_hd512_fp8_pp_wide_matrix_drain:
  v_mfma_f32_32x32x64_f8f6f4 v[96:111], v[160:167], v[192:199], v[96:111]
  v_mfma_f32_32x32x64_f8f6f4 v[112:127], v[168:175], v[192:199], v[112:127]
  v_mfma_f32_32x32x64_f8f6f4 v[128:143], v[212:219], v[192:199], v[128:143]
  v_mfma_f32_32x32x64_f8f6f4 v[144:159], v[248:255], v[192:199], v[144:159]
  s_add_u32 s26, s26, 0x80
  s_add_u32 s29, s29, 0x100
  s_and_b32 s29, s29, 0x3ff
  s_xor_b32 s30, s30, 0x8000
  s_cmp_lt_u32 s26, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_matrix_done
  s_waitcnt vmcnt(0)
  ds_read_b128 v[176:179], v8 offset:0
  ds_read_b128 v[180:183], v9 offset:0
  ds_read_b128 v[184:187], v8 offset:1024
  ds_read_b128 v[188:191], v9 offset:1024
  s_waitcnt lgkmcnt(2)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[176:183], v[32:39], 0x0
  ds_read_b128 v[192:195], v8 offset:2048
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[176:183], v[64:71], 0x0
  ds_read_b128 v[196:199], v9 offset:2048
  s_waitcnt lgkmcnt(2)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[184:191], v[40:47], v[200:203]
  ds_read_b128 v[176:179], v8 offset:3072
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[184:191], v[72:79], v[204:207]
  ds_read_b128 v[180:183], v9 offset:3072
  s_waitcnt lgkmcnt(2)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[192:199], v[48:55], v[200:203]
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[192:199], v[80:87], v[204:207]
  s_waitcnt lgkmcnt(0)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[176:183], v[56:63], v[200:203]
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[176:183], v[88:95], v[204:207]
  s_branch .Lmla_hd512_fp8_pp_wide_matrix_done
  .Lmla_hd512_fp8_pp_wide_advance_empty:
  s_add_u32 s26, s26, 0x80
  .Lmla_hd512_fp8_pp_wide_matrix_done:
  s_setprio 0
  s_cmp_lt_u32 s26, s28
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_handoff
  s_cmp_eq_u32 s24, 0x1
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_finish
  .Lmla_hd512_fp8_pp_wide_handoff:
  s_barrier
  ds_read_b32 v232, v18
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s37, v232
  s_cmp_eq_u32 s37, 0x0
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_peer_ready
  s_barrier
  s_barrier
  .Lmla_hd512_fp8_pp_wide_peer_ready:
  s_cmp_lt_u32 s26, s28
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_softmax_phase
  .Lmla_hd512_fp8_pp_wide_finish:
  v_mov_b32 v232, v208
  v_mov_b32 v233, v232
  v_mov_b32 v234, v209
  v_mov_b32 v235, v234
  s_nop 2
  v_permlane16_swap_b32 v233, v232
  v_add_f32 v232, v233, v232
  v_mov_b32 v233, v232
  v_permlane16_swap_b32 v235, v234
  v_add_f32 v234, v235, v234
  v_mov_b32 v235, v234
  s_nop 2
  v_permlane32_swap_b32 v233, v232
  v_add_f32 v232, v233, v232
  v_permlane32_swap_b32 v235, v234
  v_add_f32 v234, v235, v234
  s_and_saveexec_b64 s[42:43], 0xffff
  ds_write_b32 v15, v232 offset:0
  ds_write_b32 v15, v234 offset:256
  s_mov_b64 exec, s[42:43]
  v_cmp_gt_u32 vcc, 0x10, v2
  v_cndmask_b32 v21, v22, v21, vcc
  s_lshl_b32 s37, s25, 0xe
  v_lshl_add_u32 v244, v1, 0x4, s37
  s_mov_b32 s37, 0x21c10
  v_lshl_add_u32 v245, v2, 0x3, s37
  s_cmp_eq_u32 s24, 0x0
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_merge
  ds_write_b128 v244, v[96:99] offset:0
  ds_write_b128 v244, v[100:103] offset:1024
  ds_write_b128 v244, v[104:107] offset:2048
  ds_write_b128 v244, v[108:111] offset:3072
  ds_write_b128 v244, v[112:115] offset:4096
  ds_write_b128 v244, v[116:119] offset:5120
  ds_write_b128 v244, v[120:123] offset:6144
  ds_write_b128 v244, v[124:127] offset:7168
  ds_write_b128 v244, v[128:131] offset:8192
  ds_write_b128 v244, v[132:135] offset:9216
  ds_write_b128 v244, v[136:139] offset:10240
  ds_write_b128 v244, v[140:143] offset:11264
  ds_write_b128 v244, v[144:147] offset:12288
  ds_write_b128 v244, v[148:151] offset:13312
  ds_write_b128 v244, v[152:155] offset:14336
  ds_write_b128 v244, v[156:159] offset:15360
  s_cmp_eq_u32 s25, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_merge_publish
  v_cmp_gt_u32 vcc, 0x20, v1
  s_nop 0
  s_and_saveexec_b64 s[42:43], vcc
  ds_write_b32 v245, v21
  s_mov_b64 exec, s[42:43]
  .Lmla_hd512_fp8_pp_wide_merge_publish:
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_endpgm
  .Lmla_hd512_fp8_pp_wide_merge:
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b32 v232, v245
  s_mov_b32 s37, 0x21800
  v_lshl_add_u32 v242, v2, 0x4, s37
  ds_read_b128 v[176:179], v242 offset:0
  ds_read_b128 v[180:183], v242 offset:512
  s_waitcnt lgkmcnt(0)
  v_add_f32 v208, v176, v177
  v_add_f32 v176, v178, v179
  v_add_f32 v208, v176, v208
  v_add_f32 v233, v180, v181
  v_add_f32 v180, v182, v183
  v_add_f32 v233, v180, v233
  v_max_f32 v234, v21, v232
  v_cmp_eq_u32 vcc, 0xff800000, v234
  v_cndmask_b32_e64 v234, v234, 0x0, vcc
  v_sub_f32 v236, v21, v234
  v_sub_f32 v238, v232, v234
  v_exp_f32 v236, v236
  v_exp_f32 v238, v238
  v_lshl_add_u32 v240, v26, 0x4, s31
  v_add_u32 v240, s31, v240
  v_lshl_add_u32 v240, v2, 0xa, v240
  s_or_b32 s37, s20, s21
  v_mul_f32 v235, v238, v233
  v_fma_f32 v235, v236, v208, v235
  v_rcp_f32 v241, v235
  v_cmp_eq_u32 vcc, 0x0, v235
  s_cmp_eq_u32 s37, 0x0
  s_nop 1
  v_cndmask_b32_e64 v241, v241, 0x0, vcc
  v_mul_f32 v241, s33, v241
  v_mul_f32 v236, v241, v236
  v_mul_f32 v238, v241, v238
  v_mov_b32 v237, v236
  v_mov_b32 v239, v238
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_output
  s_cmp_eq_u32 s25, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_output
  v_log_f32 v235, v235
  v_lshlrev_b32 v242, 0x2, v2
  v_cmp_gt_u32 vcc, 0x20, v1
  s_nop 1
  s_and_saveexec_b64 s[42:43], vcc
  v_add_f32 v235, v234, v235
  v_subrev_f32 v235, 0x40a00000, v235
  v_mul_f32 v235, 0x3f317218, v235
  buffer_store_dword v235, v242, s[20:23], 0x0 offen
  s_mov_b64 exec, s[42:43]
  .Lmla_hd512_fp8_pp_wide_output:
  ds_read_b128 v[176:179], v244 offset:0
  ds_read_b128 v[180:183], v244 offset:1024
  ds_read_b128 v[184:187], v244 offset:2048
  ds_read_b128 v[188:191], v244 offset:3072
  s_waitcnt lgkmcnt(0)
  v_pk_mul_f32 v[96:97], v[96:97], v[236:237]
  v_fma_f32 v96, v176, v238, v96
  v_fma_f32 v97, v177, v238, v97
  v_cvt_pk_bf16_f32 v192, v96, v97
  v_pk_mul_f32 v[98:99], v[98:99], v[236:237]
  v_fma_f32 v98, v178, v238, v98
  v_fma_f32 v99, v179, v238, v99
  v_cvt_pk_bf16_f32 v193, v98, v99
  v_pk_mul_f32 v[100:101], v[100:101], v[236:237]
  v_fma_f32 v100, v180, v238, v100
  v_fma_f32 v101, v181, v238, v101
  v_cvt_pk_bf16_f32 v194, v100, v101
  v_pk_mul_f32 v[102:103], v[102:103], v[236:237]
  v_fma_f32 v102, v182, v238, v102
  v_fma_f32 v103, v183, v238, v103
  v_cvt_pk_bf16_f32 v195, v102, v103
  v_pk_mul_f32 v[104:105], v[104:105], v[236:237]
  v_fma_f32 v104, v184, v238, v104
  v_fma_f32 v105, v185, v238, v105
  v_cvt_pk_bf16_f32 v196, v104, v105
  v_pk_mul_f32 v[106:107], v[106:107], v[236:237]
  v_fma_f32 v106, v186, v238, v106
  v_fma_f32 v107, v187, v238, v107
  v_cvt_pk_bf16_f32 v197, v106, v107
  v_pk_mul_f32 v[108:109], v[108:109], v[236:237]
  v_fma_f32 v108, v188, v238, v108
  v_fma_f32 v109, v189, v238, v109
  v_cvt_pk_bf16_f32 v198, v108, v109
  v_pk_mul_f32 v[110:111], v[110:111], v[236:237]
  v_fma_f32 v110, v190, v238, v110
  v_fma_f32 v111, v191, v238, v111
  v_cvt_pk_bf16_f32 v199, v110, v111
  s_nop 2
  v_permlane32_swap_b32 v192, v194
  v_permlane32_swap_b32 v193, v195
  v_permlane32_swap_b32 v196, v198
  v_permlane32_swap_b32 v197, v199
  buffer_store_dwordx4 v[192:195], v240, s[8:11], 0x0 offen offset:0
  buffer_store_dwordx4 v[196:199], v240, s[8:11], 0x0 offen offset:32
  ds_read_b128 v[176:179], v244 offset:4096
  ds_read_b128 v[180:183], v244 offset:5120
  ds_read_b128 v[184:187], v244 offset:6144
  ds_read_b128 v[188:191], v244 offset:7168
  s_waitcnt lgkmcnt(0)
  v_pk_mul_f32 v[112:113], v[112:113], v[236:237]
  v_fma_f32 v112, v176, v238, v112
  v_fma_f32 v113, v177, v238, v113
  v_cvt_pk_bf16_f32 v192, v112, v113
  v_pk_mul_f32 v[114:115], v[114:115], v[236:237]
  v_fma_f32 v114, v178, v238, v114
  v_fma_f32 v115, v179, v238, v115
  v_cvt_pk_bf16_f32 v193, v114, v115
  v_pk_mul_f32 v[116:117], v[116:117], v[236:237]
  v_fma_f32 v116, v180, v238, v116
  v_fma_f32 v117, v181, v238, v117
  v_cvt_pk_bf16_f32 v194, v116, v117
  v_pk_mul_f32 v[118:119], v[118:119], v[236:237]
  v_fma_f32 v118, v182, v238, v118
  v_fma_f32 v119, v183, v238, v119
  v_cvt_pk_bf16_f32 v195, v118, v119
  v_pk_mul_f32 v[120:121], v[120:121], v[236:237]
  v_fma_f32 v120, v184, v238, v120
  v_fma_f32 v121, v185, v238, v121
  v_cvt_pk_bf16_f32 v196, v120, v121
  v_pk_mul_f32 v[122:123], v[122:123], v[236:237]
  v_fma_f32 v122, v186, v238, v122
  v_fma_f32 v123, v187, v238, v123
  v_cvt_pk_bf16_f32 v197, v122, v123
  v_pk_mul_f32 v[124:125], v[124:125], v[236:237]
  v_fma_f32 v124, v188, v238, v124
  v_fma_f32 v125, v189, v238, v125
  v_cvt_pk_bf16_f32 v198, v124, v125
  v_pk_mul_f32 v[126:127], v[126:127], v[236:237]
  v_fma_f32 v126, v190, v238, v126
  v_fma_f32 v127, v191, v238, v127
  v_cvt_pk_bf16_f32 v199, v126, v127
  s_nop 2
  v_permlane32_swap_b32 v192, v194
  v_permlane32_swap_b32 v193, v195
  v_permlane32_swap_b32 v196, v198
  v_permlane32_swap_b32 v197, v199
  buffer_store_dwordx4 v[192:195], v240, s[8:11], 0x0 offen offset:64
  buffer_store_dwordx4 v[196:199], v240, s[8:11], 0x0 offen offset:96
  ds_read_b128 v[176:179], v244 offset:8192
  ds_read_b128 v[180:183], v244 offset:9216
  ds_read_b128 v[184:187], v244 offset:10240
  ds_read_b128 v[188:191], v244 offset:11264
  s_waitcnt lgkmcnt(0)
  v_pk_mul_f32 v[128:129], v[128:129], v[236:237]
  v_fma_f32 v128, v176, v238, v128
  v_fma_f32 v129, v177, v238, v129
  v_cvt_pk_bf16_f32 v192, v128, v129
  v_pk_mul_f32 v[130:131], v[130:131], v[236:237]
  v_fma_f32 v130, v178, v238, v130
  v_fma_f32 v131, v179, v238, v131
  v_cvt_pk_bf16_f32 v193, v130, v131
  v_pk_mul_f32 v[132:133], v[132:133], v[236:237]
  v_fma_f32 v132, v180, v238, v132
  v_fma_f32 v133, v181, v238, v133
  v_cvt_pk_bf16_f32 v194, v132, v133
  v_pk_mul_f32 v[134:135], v[134:135], v[236:237]
  v_fma_f32 v134, v182, v238, v134
  v_fma_f32 v135, v183, v238, v135
  v_cvt_pk_bf16_f32 v195, v134, v135
  v_pk_mul_f32 v[136:137], v[136:137], v[236:237]
  v_fma_f32 v136, v184, v238, v136
  v_fma_f32 v137, v185, v238, v137
  v_cvt_pk_bf16_f32 v196, v136, v137
  v_pk_mul_f32 v[138:139], v[138:139], v[236:237]
  v_fma_f32 v138, v186, v238, v138
  v_fma_f32 v139, v187, v238, v139
  v_cvt_pk_bf16_f32 v197, v138, v139
  v_pk_mul_f32 v[140:141], v[140:141], v[236:237]
  v_fma_f32 v140, v188, v238, v140
  v_fma_f32 v141, v189, v238, v141
  v_cvt_pk_bf16_f32 v198, v140, v141
  v_pk_mul_f32 v[142:143], v[142:143], v[236:237]
  v_fma_f32 v142, v190, v238, v142
  v_fma_f32 v143, v191, v238, v143
  v_cvt_pk_bf16_f32 v199, v142, v143
  s_nop 2
  v_permlane32_swap_b32 v192, v194
  v_permlane32_swap_b32 v193, v195
  v_permlane32_swap_b32 v196, v198
  v_permlane32_swap_b32 v197, v199
  buffer_store_dwordx4 v[192:195], v240, s[8:11], 0x0 offen offset:128
  buffer_store_dwordx4 v[196:199], v240, s[8:11], 0x0 offen offset:160
  ds_read_b128 v[176:179], v244 offset:12288
  ds_read_b128 v[180:183], v244 offset:13312
  ds_read_b128 v[184:187], v244 offset:14336
  ds_read_b128 v[188:191], v244 offset:15360
  s_waitcnt lgkmcnt(0)
  v_pk_mul_f32 v[144:145], v[144:145], v[236:237]
  v_fma_f32 v144, v176, v238, v144
  v_fma_f32 v145, v177, v238, v145
  v_cvt_pk_bf16_f32 v192, v144, v145
  v_pk_mul_f32 v[146:147], v[146:147], v[236:237]
  v_fma_f32 v146, v178, v238, v146
  v_fma_f32 v147, v179, v238, v147
  v_cvt_pk_bf16_f32 v193, v146, v147
  v_pk_mul_f32 v[148:149], v[148:149], v[236:237]
  v_fma_f32 v148, v180, v238, v148
  v_fma_f32 v149, v181, v238, v149
  v_cvt_pk_bf16_f32 v194, v148, v149
  v_pk_mul_f32 v[150:151], v[150:151], v[236:237]
  v_fma_f32 v150, v182, v238, v150
  v_fma_f32 v151, v183, v238, v151
  v_cvt_pk_bf16_f32 v195, v150, v151
  v_pk_mul_f32 v[152:153], v[152:153], v[236:237]
  v_fma_f32 v152, v184, v238, v152
  v_fma_f32 v153, v185, v238, v153
  v_cvt_pk_bf16_f32 v196, v152, v153
  v_pk_mul_f32 v[154:155], v[154:155], v[236:237]
  v_fma_f32 v154, v186, v238, v154
  v_fma_f32 v155, v187, v238, v155
  v_cvt_pk_bf16_f32 v197, v154, v155
  v_pk_mul_f32 v[156:157], v[156:157], v[236:237]
  v_fma_f32 v156, v188, v238, v156
  v_fma_f32 v157, v189, v238, v157
  v_cvt_pk_bf16_f32 v198, v156, v157
  v_pk_mul_f32 v[158:159], v[158:159], v[236:237]
  v_fma_f32 v158, v190, v238, v158
  v_fma_f32 v159, v191, v238, v159
  v_cvt_pk_bf16_f32 v199, v158, v159
  s_nop 2
  v_permlane32_swap_b32 v192, v194
  v_permlane32_swap_b32 v193, v195
  v_permlane32_swap_b32 v196, v198
  v_permlane32_swap_b32 v197, v199
  buffer_store_dwordx4 v[192:195], v240, s[8:11], 0x0 offen offset:192
  buffer_store_dwordx4 v[196:199], v240, s[8:11], 0x0 offen offset:224
  s_waitcnt vmcnt(0)
  s_endpgm
  .Lmla_hd512_fp8_pp_wide_rollback:
  v_max3_f32 v232, v200, v201, v202
  v_max_f32 v232, v203, v232
  v_mov_b32 v233, v232
  v_max3_f32 v234, v204, v205, v206
  v_max_f32 v234, v207, v234
  v_mov_b32 v235, v234
  s_nop 2
  v_permlane16_swap_b32 v233, v232
  v_max_f32 v232, v233, v232
  v_mov_b32 v233, v232
  v_permlane16_swap_b32 v235, v234
  v_max_f32 v234, v235, v234
  v_mov_b32 v235, v234
  s_nop 2
  v_permlane32_swap_b32 v233, v232
  v_max_f32 v232, v233, v232
  v_permlane32_swap_b32 v235, v234
  v_max_f32 v234, v235, v234
  s_and_saveexec_b64 s[42:43], 0xffff
  ds_write_b32 v15, v232 offset:0
  ds_write_b32 v15, v234 offset:256
  s_mov_b64 exec, s[42:43]
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_mov_b64 v[208:209], v[210:211]
  ds_read_b128 v[232:235], v16 offset:0
  ds_read_b128 v[236:239], v16 offset:256
  s_waitcnt lgkmcnt(0)
  v_max3_f32 v232, v232, v233, v234
  v_max_f32 v232, v235, v232
  v_mul_f32 v232, s32, v232
  v_max_f32 v232, v21, v232
  v_cmp_ne_u32 vcc, 0xff800000, v232
  v_sub_f32 v240, v21, v232
  v_sub_f32 v23, 0x40a00000, v232
  v_cndmask_b32 v23, 0x0, v23, vcc
  v_cndmask_b32 v240, v27, v240, vcc
  v_mov_b32 v21, v232
  v_max3_f32 v236, v236, v237, v238
  v_max_f32 v236, v239, v236
  v_mul_f32 v236, s32, v236
  v_max_f32 v236, v22, v236
  v_cmp_ne_u32 vcc, 0xff800000, v236
  v_sub_f32 v241, v22, v236
  v_sub_f32 v24, 0x40a00000, v236
  v_cndmask_b32 v24, 0x0, v24, vcc
  v_cndmask_b32 v241, v27, v241, vcc
  v_mov_b32 v22, v236
  s_mov_b32 s34, 0x41066666
  v_readfirstlane_b32 s37, v21
  s_cmp_eq_u32 s37, 0xff800000
  s_cselect_b32 s34, 0xff800000, s34
  v_exp_f32 v240, v240
  v_exp_f32 v241, v241
  v_fma_f32 v176, v200, s32, v23
  v_fma_f32 v177, v201, s32, v23
  v_fma_f32 v178, v202, s32, v23
  v_fma_f32 v179, v203, s32, v23
  v_fma_f32 v180, v204, s32, v24
  v_fma_f32 v181, v205, s32, v24
  v_fma_f32 v182, v206, s32, v24
  v_fma_f32 v183, v207, s32, v24
  v_cmp_gt_u32 vcc, 0x10, v2
  v_cndmask_b32 v242, v241, v240, vcc
  v_mul_f32 v208, v240, v208
  v_mul_f32 v209, v241, v209
  v_mov_b32 v243, v242
  v_pk_mul_f32 v[96:97], v[96:97], v[242:243]
  v_pk_mul_f32 v[98:99], v[98:99], v[242:243]
  v_pk_mul_f32 v[100:101], v[100:101], v[242:243]
  v_pk_mul_f32 v[102:103], v[102:103], v[242:243]
  v_pk_mul_f32 v[104:105], v[104:105], v[242:243]
  v_pk_mul_f32 v[106:107], v[106:107], v[242:243]
  v_pk_mul_f32 v[108:109], v[108:109], v[242:243]
  v_pk_mul_f32 v[110:111], v[110:111], v[242:243]
  v_pk_mul_f32 v[112:113], v[112:113], v[242:243]
  v_pk_mul_f32 v[114:115], v[114:115], v[242:243]
  v_pk_mul_f32 v[116:117], v[116:117], v[242:243]
  v_pk_mul_f32 v[118:119], v[118:119], v[242:243]
  v_pk_mul_f32 v[120:121], v[120:121], v[242:243]
  v_pk_mul_f32 v[122:123], v[122:123], v[242:243]
  v_pk_mul_f32 v[124:125], v[124:125], v[242:243]
  v_pk_mul_f32 v[126:127], v[126:127], v[242:243]
  v_pk_mul_f32 v[128:129], v[128:129], v[242:243]
  v_pk_mul_f32 v[130:131], v[130:131], v[242:243]
  v_pk_mul_f32 v[132:133], v[132:133], v[242:243]
  v_pk_mul_f32 v[134:135], v[134:135], v[242:243]
  v_pk_mul_f32 v[136:137], v[136:137], v[242:243]
  v_pk_mul_f32 v[138:139], v[138:139], v[242:243]
  v_pk_mul_f32 v[140:141], v[140:141], v[242:243]
  v_pk_mul_f32 v[142:143], v[142:143], v[242:243]
  v_pk_mul_f32 v[144:145], v[144:145], v[242:243]
  v_pk_mul_f32 v[146:147], v[146:147], v[242:243]
  v_pk_mul_f32 v[148:149], v[148:149], v[242:243]
  v_pk_mul_f32 v[150:151], v[150:151], v[242:243]
  v_pk_mul_f32 v[152:153], v[152:153], v[242:243]
  v_pk_mul_f32 v[154:155], v[154:155], v[242:243]
  v_pk_mul_f32 v[156:157], v[156:157], v[242:243]
  v_pk_mul_f32 v[158:159], v[158:159], v[242:243]
  v_exp_f32 v176, v176
  v_exp_f32 v177, v177
  v_exp_f32 v178, v178
  v_exp_f32 v179, v179
  v_exp_f32 v180, v180
  v_exp_f32 v181, v181
  v_exp_f32 v182, v182
  v_exp_f32 v183, v183
  v_cvt_pk_fp8_f32 v232, v176, v177
  v_cvt_pk_fp8_f32 v232, v178, v179 op_sel:[0, 0, 1]
  ds_write_b32 v12, v232 offset:0
  v_add_f32 v234, v176, v177
  v_add_f32 v235, v178, v179
  v_add_f32 v234, v235, v234
  v_add_f32 v208, v234, v208
  v_cvt_pk_fp8_f32 v233, v180, v181
  v_cvt_pk_fp8_f32 v233, v182, v183 op_sel:[0, 0, 1]
  ds_write_b32 v12, v233 offset:1024
  v_add_f32 v234, v180, v181
  v_add_f32 v235, v182, v183
  v_add_f32 v234, v235, v234
  v_add_f32 v209, v234, v209
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s25, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_rollback_flag_cleared
  s_and_saveexec_b64 s[42:43], 0x1
  v_mov_b32 v232, 0x0
  ds_write_b32 v17, v232
  s_mov_b64 exec, s[42:43]
  .Lmla_hd512_fp8_pp_wide_rollback_flag_cleared:
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b128 v[192:195], v13
  ds_read_b128 v[196:199], v14
  s_add_u32 s37, s29, 0x200
  s_and_b32 s37, s37, 0x3ff
  v_add_u32 v238, s37, v5
  s_add_u32 s36, s26, 0x100
  s_sub_u32 s36, s27, s36
  s_xor_b32 s35, s30, 0x0
  s_waitcnt lgkmcnt(0)
  s_branch .Lmla_hd512_fp8_pp_wide_matrix_phase
  .Lmla_hd512_fp8_pp_wide_all_nt:
  v_and_b32 v1, 0x3f, v0
  v_lshrrev_b32 v232, 0x6, v0
  v_and_b32 v2, 0x1f, v1
  v_and_b32 v3, 0xf, v1
  v_readfirstlane_b32 s25, v232
  s_lshr_b32 s24, s25, 0x2
  s_and_b32 s25, s25, 0x3
  s_lshl_b32 s26, s24, 0x6
  s_add_u32 s28, s27, 0x7f
  s_and_b32 s28, s28, -0x80
  s_add_u32 s28, s28, s26
  s_mov_b32 s29, 0x0
  s_lshl_b32 s31, s25, 0x7
  s_lshl_b32 s37, s24, 0x10
  s_lshl_b32 s38, s25, 0xa
  s_add_u32 s30, s37, s38
  v_lshrrev_b32 v4, 0x4, v1
  v_lshlrev_b32 v4, 0x2, v4
  v_lshrrev_b32 v26, 0x5, v1
  v_and_b32 v232, 0x7, v3
  v_lshrrev_b32 v233, 0x1, v232
  v_lshlrev_b32 v234, 0x7, v232
  v_and_b32 v235, 0x8, v3
  v_lshlrev_b32 v236, 0x9, v235
  v_lshrrev_b32 v235, 0x1, v235
  v_or_b32 v233, v235, v233
  v_add_u32 v234, v236, v234
  s_lshl_b32 s38, s25, 0xd
  s_add_u32 s38, s38, s37
  v_add_u32 v234, s38, v234
  v_lshrrev_b32 v235, 0x1, v4
  v_or_b32 v8, 0x0, v235
  v_xor_b32 v8, v233, v8
  v_lshl_add_u32 v8, v8, 0x4, v234
  v_or_b32 v9, 0x1, v235
  v_xor_b32 v9, v233, v9
  v_lshl_add_u32 v9, v9, 0x4, v234
  v_and_b32 v232, 0xe, v3
  v_lshlrev_b32 v232, 0x6, v232
  v_and_b32 v233, 0x1, v1
  v_lshl_add_u32 v232, v233, 0x3, v232
  v_lshl_add_u32 v232, v26, 0xe, v232
  v_add_u32 v232, s30, v232
  v_bfe_u32 v233, v3, 0x2, 0x2
  v_bfe_u32 v234, v1, 0x4, 0x1
  v_xor_b32 v233, v234, v233
  v_xor_b32 v10, 0x0, v233
  v_lshl_add_u32 v10, v10, 0x4, v232
  v_xor_b32 v11, 0x2, v233
  v_lshl_add_u32 v11, v11, 0x4, v232
  s_mov_b32 s30, s38
  v_lshrrev_b32 v25, 0x3, v1
  v_and_b32 v232, 0x7, v1
  v_bfe_u32 v233, v1, 0x4, 0x2
  v_xor_b32 v232, v233, v232
  v_lshlrev_b32 v29, 0x4, v232
  v_xor_b32 v31, 0x40, v29
  v_mov_b32 v232, v29
  v_mov_b32 v29, s17
  v_add_co_u32 v28, vcc, s16, v232
  v_addc_co_u32 v29, vcc, 0x0, v29, vcc
  v_mov_b32 v232, v31
  v_mov_b32 v31, s17
  v_add_co_u32 v30, vcc, s16, v232
  v_addc_co_u32 v31, vcc, 0x0, v31, vcc
  s_getpc_b64 s[44:45]
  .Lmla_hd512_fp8_pp_wide_stream_zero_pc:
  s_add_u32 s44, s44, .Lpp_zero - .Lmla_hd512_fp8_pp_wide_stream_zero_pc
  s_addc_u32 s45, s45, 0x0
  v_mov_b32 v19, s44
  v_mov_b32 v20, s45
  s_lshl_b32 s37, s24, 0xa
  s_add_u32 s37, s37, 0x20000
  s_lshl_b32 s38, s25, 0x6
  s_add_u32 s38, s38, s37
  v_lshl_add_u32 v6, v4, 0x2, s38
  v_lshl_add_u32 v5, v25, 0x2, s38
  s_lshl_b32 s37, s24, 0xb
  s_add_u32 s37, s37, 0x20800
  v_mov_b32 v234, s25
  v_bfe_u32 v232, v3, 0x2, 0x1
  v_xor_b32 v232, v3, v232
  v_and_b32 v233, 0x3, v3
  v_bfe_u32 v235, v3, 0x3, 0x1
  v_xor_b32 v233, v235, v233
  v_xor_b32 v233, v234, v233
  v_lshl_add_u32 v12, v232, 0x2, v233
  v_lshlrev_b32 v12, 0x4, v12
  v_add_u32 v12, s37, v12
  v_add_u32 v12, v4, v12
  v_lshl_add_u32 v234, v26, 0x1, 0x0
  v_bfe_u32 v232, v2, 0x2, 0x1
  v_xor_b32 v232, v2, v232
  v_and_b32 v233, 0x3, v2
  v_bfe_u32 v235, v2, 0x3, 0x1
  v_xor_b32 v233, v235, v233
  v_xor_b32 v233, v234, v233
  v_lshl_add_u32 v13, v232, 0x2, v233
  v_lshlrev_b32 v13, 0x4, v13
  v_add_u32 v13, s37, v13
  v_lshl_add_u32 v234, v26, 0x1, 0x1
  v_bfe_u32 v232, v2, 0x2, 0x1
  v_xor_b32 v232, v2, v232
  v_and_b32 v233, 0x3, v2
  v_bfe_u32 v235, v2, 0x3, 0x1
  v_xor_b32 v233, v235, v233
  v_xor_b32 v233, v234, v233
  v_lshl_add_u32 v14, v232, 0x2, v233
  v_lshlrev_b32 v14, 0x4, v14
  v_add_u32 v14, s37, v14
  s_lshl_b32 s37, s24, 0x9
  s_add_u32 s37, s37, 0x21800
  v_lshl_add_u32 v16, v3, 0x4, s37
  s_lshl_b32 s37, s25, 0x2
  v_add_u32 v15, s37, v16
  s_mov_b32 s37, 0x21c00
  v_mov_b32 v17, s24
  v_lshl_add_u32 v17, v17, 0x2, s37
  v_xor_b32 v18, 0x4, v17
  s_cmp_lt_u32 s27, 0xc0
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_stream_tail_prefetch_done
  s_sub_u32 s41, s27, 0x1
  s_and_b32 s41, s41, -0x40
  s_lshl_b32 s37, s41, 0x2
  v_lshl_add_u32 v246, v1, 0x2, s37
  v_subrev_u32 v247, 0x100, v246
  buffer_load_dword v246, v246, s[12:15], 0x0 offen
  buffer_load_dword v247, v247, s[12:15], 0x0 offen
  .Lmla_hd512_fp8_pp_wide_stream_tail_prefetch_done:
  s_cmp_eq_u32 s25, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_stream_seed_ids_0_done
  s_add_u32 s37, s26, 0x0
  s_cmp_lt_u32 s37, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_stream_seed_ids_0_done
  s_lshl_b32 s37, s37, 0x2
  s_add_u32 s38, s29, 0x0
  s_and_b32 s38, s38, 0x3ff
  s_lshl_b32 s39, s24, 0xa
  s_add_u32 s39, s39, 0x20000
  s_add_u32 m0, s39, s38
  v_lshl_add_u32 v232, v1, 0x2, s37
  buffer_load_dword v232, s[12:15], 0x0 offen lds
  .Lmla_hd512_fp8_pp_wide_stream_seed_ids_0_done:
  s_cmp_eq_u32 s25, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_stream_seed_ids_1_done
  s_add_u32 s37, s26, 0x80
  s_cmp_lt_u32 s37, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_stream_seed_ids_1_done
  s_lshl_b32 s37, s37, 0x2
  s_add_u32 s38, s29, 0x100
  s_and_b32 s38, s38, 0x3ff
  s_lshl_b32 s39, s24, 0xa
  s_add_u32 s39, s39, 0x20000
  s_add_u32 m0, s39, s38
  v_lshl_add_u32 v232, v1, 0x2, s37
  buffer_load_dword v232, s[12:15], 0x0 offen lds
  .Lmla_hd512_fp8_pp_wide_stream_seed_ids_1_done:
  s_cmp_eq_u32 s25, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_stream_seed_ids_2_done
  s_add_u32 s37, s26, 0x100
  s_cmp_lt_u32 s37, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_stream_seed_ids_2_done
  s_lshl_b32 s37, s37, 0x2
  s_add_u32 s38, s29, 0x200
  s_and_b32 s38, s38, 0x3ff
  s_lshl_b32 s39, s24, 0xa
  s_add_u32 s39, s39, 0x20000
  s_add_u32 m0, s39, s38
  v_lshl_add_u32 v232, v1, 0x2, s37
  buffer_load_dword v232, s[12:15], 0x0 offen lds
  .Lmla_hd512_fp8_pp_wide_stream_seed_ids_2_done:
  s_cmp_eq_u32 s25, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_stream_seed_ids_3_done
  s_add_u32 s37, s26, 0x180
  s_cmp_lt_u32 s37, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_stream_seed_ids_3_done
  s_lshl_b32 s37, s37, 0x2
  s_add_u32 s38, s29, 0x300
  s_and_b32 s38, s38, 0x3ff
  s_lshl_b32 s39, s24, 0xa
  s_add_u32 s39, s39, 0x20000
  s_add_u32 m0, s39, s38
  v_lshl_add_u32 v232, v1, 0x2, s37
  buffer_load_dword v232, s[12:15], 0x0 offen lds
  .Lmla_hd512_fp8_pp_wide_stream_seed_ids_3_done:
  s_lshl_b32 s56, s24, 0x2
  s_or_b32 s56, s56, s25
  s_lshr_b32 s57, s56, 0x1
  s_lshl_b32 s58, s57, 0xc
  s_and_b32 s57, s57, 0x1
  s_lshl_b32 s57, s57, 0x6
  s_and_b32 s56, s56, 0x1
  s_lshl_b32 s59, s56, 0xb
  s_add_u32 s59, s59, s58
  s_add_u32 s59, s59, 0x8000
  s_lshl_b32 s56, s56, 0x8
  s_add_u32 s58, s58, s56
  v_and_b32 v232, 0x7, v1
  v_bfe_u32 v233, v1, 0x4, 0x2
  v_xor_b32 v232, v233, v232
  v_lshlrev_b32 v232, 0x4, v232
  v_xor_b32 v232, s57, v232
  v_lshl_add_u32 v232, v25, 0x9, v232
  s_mov_b32 m0, s59
  v_add_u32 v232, s58, v232
  buffer_load_dwordx4 v232, s[4:7], 0x0 offen lds
  s_add_u32 m0, s59, 0x400
  v_add_u32 v232, 0x80, v232
  buffer_load_dwordx4 v232, s[4:7], 0x0 offen lds
  v_mov_b64 v[96:97], 0x0
  v_mov_b64 v[98:99], 0x0
  v_mov_b64 v[100:101], 0x0
  v_mov_b64 v[102:103], 0x0
  v_mov_b64 v[104:105], 0x0
  v_mov_b64 v[106:107], 0x0
  v_mov_b64 v[108:109], 0x0
  v_mov_b64 v[110:111], 0x0
  v_mov_b64 v[112:113], 0x0
  v_mov_b64 v[114:115], 0x0
  v_mov_b64 v[116:117], 0x0
  v_mov_b64 v[118:119], 0x0
  v_mov_b64 v[120:121], 0x0
  v_mov_b64 v[122:123], 0x0
  v_mov_b64 v[124:125], 0x0
  v_mov_b64 v[126:127], 0x0
  v_mov_b64 v[128:129], 0x0
  v_mov_b64 v[130:131], 0x0
  v_mov_b64 v[132:133], 0x0
  v_mov_b64 v[134:135], 0x0
  v_mov_b64 v[136:137], 0x0
  v_mov_b64 v[138:139], 0x0
  v_mov_b64 v[140:141], 0x0
  v_mov_b64 v[142:143], 0x0
  v_mov_b64 v[144:145], 0x0
  v_mov_b64 v[146:147], 0x0
  v_mov_b64 v[148:149], 0x0
  v_mov_b64 v[150:151], 0x0
  v_mov_b64 v[152:153], 0x0
  v_mov_b64 v[154:155], 0x0
  v_mov_b64 v[156:157], 0x0
  v_mov_b64 v[158:159], 0x0
  v_mov_b64 v[208:209], 0x0
  v_mov_b32 v21, 0xff800000
  v_mov_b32 v23, 0x0
  v_mov_b32 v22, 0xff800000
  v_mov_b32 v24, 0x0
  v_mov_b32 v27, 0xff800000
  s_mov_b32 s34, 0xff800000
  s_cmp_eq_u32 s25, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_stream_seed_flags_done
  s_and_saveexec_b64 s[42:43], 0x1
  v_mov_b32 v232, 0x0
  ds_write_b32 v17, v232
  s_mov_b64 exec, s[42:43]
  .Lmla_hd512_fp8_pp_wide_stream_seed_flags_done:
  s_waitcnt vmcnt(0) & lgkmcnt(0)
  s_cmp_lt_u32 s27, 0xc0
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_stream_tail_trim_done
  s_sub_u32 s37, s27, s41
  v_cmp_gt_u32 vcc, s37, v1
  v_cndmask_b32 v246, -0x1, v246, vcc
  v_cmp_gt_u32 vcc, s18, v246
  s_nop 0
  s_cbranch_vccnz .Lmla_hd512_fp8_pp_wide_stream_tail_trim_done
  v_cmp_gt_u32 vcc, s18, v247
  s_sub_u32 s37, s41, 0x40
  s_cbranch_vccnz .Lmla_hd512_fp8_pp_wide_stream_tail_keep_previous
  s_mov_b32 s27, s37
  s_branch .Lmla_hd512_fp8_pp_wide_stream_tail_update_end
  .Lmla_hd512_fp8_pp_wide_stream_tail_keep_previous:
  s_mov_b32 s27, s41
  .Lmla_hd512_fp8_pp_wide_stream_tail_update_end:
  s_add_u32 s28, s27, 0x7f
  s_and_b32 s28, s28, -0x80
  s_add_u32 s28, s28, s26
  .Lmla_hd512_fp8_pp_wide_stream_tail_trim_done:
  s_barrier
  s_cmp_lt_u32 s26, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_stream_seed_kv_done
  s_add_u32 s37, s29, 0x0
  s_and_b32 s37, s37, 0x3ff
  v_add_u32 v238, s37, v5
  s_add_u32 s36, s26, 0x0
  s_sub_u32 s36, s27, s36
  s_xor_b32 s35, s30, 0x0
  ds_read2_b32 v[220:221], v238 offset0:0 offset1:8
  s_waitcnt lgkmcnt(0)
  s_cmp_ge_u32 s36, 0x40
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_stream_seed_gather_full
  s_lshl_b32 s37, s25, 0x4
  v_add_u32 v232, 0x0, v25
  v_add_u32 v232, s37, v232
  v_cmp_gt_u32 vcc, s36, v232
  v_cndmask_b32 v220, -0x1, v220, vcc
  v_add_u32 v232, 0x8, v25
  v_add_u32 v232, s37, v232
  v_cmp_gt_u32 vcc, s36, v232
  v_cndmask_b32 v221, -0x1, v221, vcc
  .Lmla_hd512_fp8_pp_wide_stream_seed_gather_full:
  s_lshl_b32 s56, s24, 0x10
  s_lshl_b32 s57, s25, 0xd
  s_add_u32 s56, s56, s57
  s_sub_u32 s56, 0x8000, s56
  v_add_u32 v240, s56, v8
  v_add_u32 v241, s56, v9
  s_add_u32 m0, s35, 0x0
  v_mad_u64_u32 v[232:233], vcc, v220, s19, v[28:29]
  v_cmp_gt_u32 vcc, s18, v220
  v_cndmask_b32 v232, v19, v232, vcc
  v_cndmask_b32 v233, v20, v233, vcc
  global_load_lds_dwordx4 v[232:233], off nt
  ds_read_b128 v[32:35], v240 offset:0
  ds_read_b128 v[36:39], v241 offset:0
  s_add_u32 m0, s35, 0x380
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:128 nt
  ds_read_b128 v[40:43], v240 offset:1024
  ds_read_b128 v[44:47], v241 offset:1024
  s_add_u32 m0, s35, 0x700
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:256 nt
  ds_read_b128 v[48:51], v240 offset:2048
  ds_read_b128 v[52:55], v241 offset:2048
  s_add_u32 m0, s35, 0xa80
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:384 nt
  ds_read_b128 v[56:59], v240 offset:3072
  ds_read_b128 v[60:63], v241 offset:3072
  s_add_u32 m0, s35, 0x1000
  v_mad_u64_u32 v[232:233], vcc, v221, s19, v[30:31]
  v_cmp_gt_u32 vcc, s18, v221
  v_cndmask_b32 v232, v19, v232, vcc
  v_cndmask_b32 v233, v20, v233, vcc
  global_load_lds_dwordx4 v[232:233], off nt
  ds_read_b128 v[64:67], v240 offset:8192
  ds_read_b128 v[68:71], v241 offset:8192
  s_add_u32 m0, s35, 0x1380
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:128 nt
  ds_read_b128 v[72:75], v240 offset:9216
  ds_read_b128 v[76:79], v241 offset:9216
  s_add_u32 m0, s35, 0x1700
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:256 nt
  ds_read_b128 v[80:83], v240 offset:10240
  ds_read_b128 v[84:87], v241 offset:10240
  s_add_u32 m0, s35, 0x1a80
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:384 nt
  ds_read_b128 v[88:91], v240 offset:11264
  ds_read_b128 v[92:95], v241 offset:11264
  .Lmla_hd512_fp8_pp_wide_stream_seed_kv_done:
  s_waitcnt vmcnt(0) & lgkmcnt(0)
  s_barrier
  s_cmp_eq_u32 s24, 0x0
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_stream_seed_qk
  s_barrier
  .Lmla_hd512_fp8_pp_wide_stream_seed_qk:
  s_setprio 1
  s_cmp_lt_u32 s26, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_stream_seed_qk_done
  s_add_u32 s37, s26, 0x80
  s_cmp_lt_u32 s37, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_stream_seed_qk_last
  s_add_u32 s37, s29, 0x100
  s_and_b32 s37, s37, 0x3ff
  v_add_u32 v238, s37, v5
  s_add_u32 s36, s26, 0x80
  s_sub_u32 s36, s27, s36
  s_xor_b32 s35, s30, 0x8000
  ds_read2_b32 v[220:221], v238 offset0:0 offset1:8
  v_add_u32 v232, s29, v6
  ds_read_b128 v[228:231], v232
  ds_read_b128 v[176:179], v8 offset:0
  ds_read_b128 v[180:183], v9 offset:0
  ds_read_b128 v[184:187], v8 offset:1024
  ds_read_b128 v[188:191], v9 offset:1024
  s_waitcnt lgkmcnt(2)
  s_cmp_ge_u32 s36, 0x40
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_stream_seed_fill_refill_full
  s_lshl_b32 s37, s25, 0x4
  v_add_u32 v232, 0x0, v25
  v_add_u32 v232, s37, v232
  v_cmp_gt_u32 vcc, s36, v232
  v_cndmask_b32 v220, -0x1, v220, vcc
  v_add_u32 v232, 0x8, v25
  v_add_u32 v232, s37, v232
  v_cmp_gt_u32 vcc, s36, v232
  v_cndmask_b32 v221, -0x1, v221, vcc
  .Lmla_hd512_fp8_pp_wide_stream_seed_fill_refill_full:
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[176:183], v[32:39], 0x0
  ds_read_b128 v[192:195], v8 offset:2048
  s_add_u32 m0, s35, 0x0
  v_mad_u64_u32 v[232:233], vcc, v220, s19, v[28:29]
  v_cmp_gt_u32 vcc, s18, v220
  v_cndmask_b32 v232, v19, v232, vcc
  v_cndmask_b32 v233, v20, v233, vcc
  global_load_lds_dwordx4 v[232:233], off nt
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[176:183], v[64:71], 0x0
  ds_read_b128 v[196:199], v9 offset:2048
  s_add_u32 m0, s35, 0x380
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:128 nt
  s_waitcnt lgkmcnt(2)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[184:191], v[40:47], v[200:203]
  ds_read_b128 v[176:179], v8 offset:3072
  s_add_u32 m0, s35, 0x700
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:256 nt
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[184:191], v[72:79], v[204:207]
  ds_read_b128 v[180:183], v9 offset:3072
  s_add_u32 m0, s35, 0xa80
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:384 nt
  s_waitcnt lgkmcnt(2)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[192:199], v[48:55], v[200:203]
  s_add_u32 m0, s35, 0x1000
  v_mad_u64_u32 v[232:233], vcc, v221, s19, v[30:31]
  v_cmp_gt_u32 vcc, s18, v221
  v_cndmask_b32 v232, v19, v232, vcc
  v_cndmask_b32 v233, v20, v233, vcc
  global_load_lds_dwordx4 v[232:233], off nt
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[192:199], v[80:87], v[204:207]
  s_add_u32 m0, s35, 0x1380
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:128 nt
  s_waitcnt lgkmcnt(0)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[176:183], v[56:63], v[200:203]
  s_add_u32 m0, s35, 0x1700
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:256 nt
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[176:183], v[88:95], v[204:207]
  s_add_u32 m0, s35, 0x1a80
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:384 nt
  s_sub_u32 s37, s27, s26
  s_cmp_ge_u32 s37, 0x40
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_stream_seed_fill_full
  s_lshl_b32 s38, s25, 0x4
  v_add_u32 v232, s38, v4
  v_add_u32 v233, 0x0, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v228, -0x1, v228, vcc
  v_add_u32 v233, 0x1, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v229, -0x1, v229, vcc
  v_add_u32 v233, 0x2, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v230, -0x1, v230, vcc
  v_add_u32 v233, 0x3, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v231, -0x1, v231, vcc
  .Lmla_hd512_fp8_pp_wide_stream_seed_fill_full:
  v_cmp_gt_u32 vcc, s18, v228
  v_cndmask_b32 v200, v27, v200, vcc
  v_cndmask_b32 v204, v27, v204, vcc
  v_cmp_gt_u32 vcc, s18, v229
  v_cndmask_b32 v201, v27, v201, vcc
  v_cndmask_b32 v205, v27, v205, vcc
  v_cmp_gt_u32 vcc, s18, v230
  v_cndmask_b32 v202, v27, v202, vcc
  v_cndmask_b32 v206, v27, v206, vcc
  v_cmp_gt_u32 vcc, s18, v231
  v_cndmask_b32 v203, v27, v203, vcc
  v_cndmask_b32 v207, v27, v207, vcc
  s_branch .Lmla_hd512_fp8_pp_wide_stream_seed_max
  .Lmla_hd512_fp8_pp_wide_stream_seed_qk_last:
  v_add_u32 v232, s29, v6
  ds_read_b128 v[228:231], v232
  ds_read_b128 v[176:179], v8 offset:0
  ds_read_b128 v[180:183], v9 offset:0
  ds_read_b128 v[184:187], v8 offset:1024
  ds_read_b128 v[188:191], v9 offset:1024
  s_waitcnt lgkmcnt(2)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[176:183], v[32:39], 0x0
  ds_read_b128 v[192:195], v8 offset:2048
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[176:183], v[64:71], 0x0
  ds_read_b128 v[196:199], v9 offset:2048
  s_waitcnt lgkmcnt(2)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[184:191], v[40:47], v[200:203]
  ds_read_b128 v[176:179], v8 offset:3072
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[184:191], v[72:79], v[204:207]
  ds_read_b128 v[180:183], v9 offset:3072
  s_waitcnt lgkmcnt(2)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[192:199], v[48:55], v[200:203]
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[192:199], v[80:87], v[204:207]
  s_waitcnt lgkmcnt(0)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[176:183], v[56:63], v[200:203]
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[176:183], v[88:95], v[204:207]
  s_sub_u32 s37, s27, s26
  s_cmp_ge_u32 s37, 0x40
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_stream_seed_full
  s_lshl_b32 s38, s25, 0x4
  v_add_u32 v232, s38, v4
  v_add_u32 v233, 0x0, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v228, -0x1, v228, vcc
  v_add_u32 v233, 0x1, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v229, -0x1, v229, vcc
  v_add_u32 v233, 0x2, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v230, -0x1, v230, vcc
  v_add_u32 v233, 0x3, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v231, -0x1, v231, vcc
  .Lmla_hd512_fp8_pp_wide_stream_seed_full:
  v_cmp_gt_u32 vcc, s18, v228
  v_cndmask_b32 v200, v27, v200, vcc
  v_cndmask_b32 v204, v27, v204, vcc
  v_cmp_gt_u32 vcc, s18, v229
  v_cndmask_b32 v201, v27, v201, vcc
  v_cndmask_b32 v205, v27, v205, vcc
  v_cmp_gt_u32 vcc, s18, v230
  v_cndmask_b32 v202, v27, v202, vcc
  v_cndmask_b32 v206, v27, v206, vcc
  v_cmp_gt_u32 vcc, s18, v231
  v_cndmask_b32 v203, v27, v203, vcc
  v_cndmask_b32 v207, v27, v207, vcc
  .Lmla_hd512_fp8_pp_wide_stream_seed_max:
  v_max3_f32 v232, v200, v201, v202
  v_max_f32 v232, v203, v232
  v_mov_b32 v233, v232
  v_max3_f32 v234, v204, v205, v206
  v_max_f32 v234, v207, v234
  v_mov_b32 v235, v234
  s_nop 2
  v_permlane16_swap_b32 v233, v232
  v_max_f32 v232, v233, v232
  v_mov_b32 v233, v232
  v_permlane16_swap_b32 v235, v234
  v_max_f32 v234, v235, v234
  v_mov_b32 v235, v234
  s_nop 2
  v_permlane32_swap_b32 v233, v232
  v_max_f32 v232, v233, v232
  v_permlane32_swap_b32 v235, v234
  v_max_f32 v234, v235, v234
  s_and_saveexec_b64 s[42:43], 0xffff
  ds_write_b32 v15, v232 offset:0
  ds_write_b32 v15, v234 offset:256
  s_mov_b64 exec, s[42:43]
  s_waitcnt lgkmcnt(0)
  .Lmla_hd512_fp8_pp_wide_stream_seed_qk_done:
  s_setprio 0
  s_barrier
  .Lmla_hd512_fp8_pp_wide_stream_softmax_phase:
  s_cmp_lt_u32 s26, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_stream_softmax_done
  ds_read_b64_tr_b8 v[160:161], v10 offset:0
  ds_read_b64_tr_b8 v[162:163], v10 offset:4160
  ds_read_b64_tr_b8 v[164:165], v10 offset:8192
  ds_read_b64_tr_b8 v[166:167], v10 offset:12352
  s_sub_u32 s37, s27, s26
  s_cmp_ge_u32 s37, 0x40
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_stream_softmax_mask_full
  s_lshl_b32 s38, s25, 0x4
  v_add_u32 v232, s38, v4
  v_add_u32 v233, 0x0, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v228, -0x1, v228, vcc
  v_add_u32 v233, 0x1, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v229, -0x1, v229, vcc
  v_add_u32 v233, 0x2, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v230, -0x1, v230, vcc
  v_add_u32 v233, 0x3, v232
  v_cmp_gt_u32 vcc, s37, v233
  v_cndmask_b32 v231, -0x1, v231, vcc
  .Lmla_hd512_fp8_pp_wide_stream_softmax_mask_full:
  v_cmp_gt_u32 vcc, s18, v228
  v_cndmask_b32 v200, v27, v200, vcc
  v_cndmask_b32 v204, v27, v204, vcc
  v_cmp_gt_u32 vcc, s18, v229
  v_cndmask_b32 v201, v27, v201, vcc
  v_cndmask_b32 v205, v27, v205, vcc
  v_cmp_gt_u32 vcc, s18, v230
  v_cndmask_b32 v202, v27, v202, vcc
  v_cndmask_b32 v206, v27, v206, vcc
  v_cmp_gt_u32 vcc, s18, v231
  v_cndmask_b32 v203, v27, v203, vcc
  v_cndmask_b32 v207, v27, v207, vcc
  s_add_u32 s37, s26, 0x80
  s_cmp_lt_u32 s37, s27
  s_cselect_b32 s40, 0x1, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_stream_next_mask_ready
  v_xor_b32 v8, 0x8000, v8
  v_xor_b32 v9, 0x8000, v9
  s_add_u32 s37, s29, 0x100
  s_and_b32 s37, s37, 0x3ff
  v_add_u32 v232, s37, v6
  ds_read_b128 v[228:231], v232
  .Lmla_hd512_fp8_pp_wide_stream_next_mask_ready:
  ds_read_b64_tr_b8 v[168:169], v11 offset:0
  ds_read_b64_tr_b8 v[170:171], v11 offset:4160
  ds_read_b64_tr_b8 v[172:173], v11 offset:8192
  ds_read_b64_tr_b8 v[174:175], v11 offset:12352
  ds_read_b64_tr_b8 v[212:213], v10 offset:64
  ds_read_b64_tr_b8 v[214:215], v10 offset:4096
  ds_read_b64_tr_b8 v[216:217], v10 offset:8256
  ds_read_b64_tr_b8 v[218:219], v10 offset:12288
  s_cmp_lt_u32 s26, 0x80
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_stream_frozen_softmax
  ds_read_b128 v[232:235], v16 offset:0
  ds_read_b128 v[236:239], v16 offset:256
  s_waitcnt lgkmcnt(0)
  v_max3_f32 v232, v232, v233, v234
  v_max_f32 v232, v235, v232
  v_mul_f32 v232, s32, v232
  v_max_f32 v232, v21, v232
  v_cmp_ne_u32 vcc, 0xff800000, v232
  v_sub_f32 v23, 0x40a00000, v232
  v_cndmask_b32 v23, 0x0, v23, vcc
  v_mov_b32 v21, v232
  v_max3_f32 v236, v236, v237, v238
  v_max_f32 v236, v239, v236
  v_mul_f32 v236, s32, v236
  v_max_f32 v236, v22, v236
  v_cmp_ne_u32 vcc, 0xff800000, v236
  v_sub_f32 v24, 0x40a00000, v236
  v_cndmask_b32 v24, 0x0, v24, vcc
  v_mov_b32 v22, v236
  s_mov_b32 s34, 0x41066666
  v_readfirstlane_b32 s37, v21
  s_cmp_eq_u32 s37, 0xff800000
  s_cselect_b32 s34, 0xff800000, s34
  v_fma_f32 v176, v200, s32, v23
  v_fma_f32 v177, v201, s32, v23
  v_fma_f32 v178, v202, s32, v23
  v_fma_f32 v179, v203, s32, v23
  v_fma_f32 v180, v204, s32, v24
  v_fma_f32 v181, v205, s32, v24
  v_fma_f32 v182, v206, s32, v24
  v_fma_f32 v183, v207, s32, v24
  v_exp_f32 v176, v176
  v_exp_f32 v177, v177
  v_exp_f32 v178, v178
  v_exp_f32 v179, v179
  v_exp_f32 v180, v180
  v_exp_f32 v181, v181
  v_exp_f32 v182, v182
  v_exp_f32 v183, v183
  v_cvt_pk_fp8_f32 v232, v176, v177
  v_cvt_pk_fp8_f32 v232, v178, v179 op_sel:[0, 0, 1]
  ds_write_b32 v12, v232 offset:0
  v_add_f32 v234, v176, v177
  v_add_f32 v235, v178, v179
  v_add_f32 v234, v235, v234
  v_add_f32 v208, v234, v208
  v_cvt_pk_fp8_f32 v233, v180, v181
  v_cvt_pk_fp8_f32 v233, v182, v183 op_sel:[0, 0, 1]
  ds_write_b32 v12, v233 offset:1024
  v_add_f32 v234, v180, v181
  v_add_f32 v235, v182, v183
  v_add_f32 v234, v235, v234
  v_add_f32 v209, v234, v209
  s_branch .Lmla_hd512_fp8_pp_wide_stream_softmax_done
  .Lmla_hd512_fp8_pp_wide_stream_frozen_softmax:
  v_mov_b64 v[210:211], v[208:209]
  v_fma_f32 v176, v200, s32, v23
  v_fma_f32 v177, v201, s32, v23
  v_fma_f32 v178, v202, s32, v23
  v_fma_f32 v179, v203, s32, v23
  v_fma_f32 v180, v204, s32, v24
  v_fma_f32 v181, v205, s32, v24
  v_fma_f32 v182, v206, s32, v24
  v_fma_f32 v183, v207, s32, v24
  v_max3_f32 v232, v176, v177, v178
  v_max3_f32 v232, v232, v179, v180
  v_max3_f32 v232, v232, v181, v182
  v_max_f32 v232, v183, v232
  v_cmp_lt_f32 vcc, s34, v232
  s_nop 0
  s_cbranch_vccnz .Lmla_hd512_fp8_pp_wide_stream_flag_overflow
  v_exp_f32 v176, v176
  v_exp_f32 v177, v177
  v_exp_f32 v178, v178
  v_exp_f32 v179, v179
  v_exp_f32 v180, v180
  v_exp_f32 v181, v181
  v_exp_f32 v182, v182
  v_exp_f32 v183, v183
  v_cvt_pk_fp8_f32 v232, v176, v177
  v_cvt_pk_fp8_f32 v232, v178, v179 op_sel:[0, 0, 1]
  ds_write_b32 v12, v232 offset:0
  v_add_f32 v234, v176, v177
  v_add_f32 v235, v178, v179
  v_add_f32 v234, v235, v234
  v_add_f32 v208, v234, v208
  v_cvt_pk_fp8_f32 v233, v180, v181
  v_cvt_pk_fp8_f32 v233, v182, v183 op_sel:[0, 0, 1]
  ds_write_b32 v12, v233 offset:1024
  v_add_f32 v234, v180, v181
  v_add_f32 v235, v182, v183
  v_add_f32 v234, v235, v234
  v_add_f32 v209, v234, v209
  s_branch .Lmla_hd512_fp8_pp_wide_stream_softmax_done
  .Lmla_hd512_fp8_pp_wide_stream_flag_overflow:
  s_and_saveexec_b64 s[42:43], 0x1
  v_mov_b32 v232, 0x1
  ds_or_b32 v17, v232
  s_mov_b64 exec, s[42:43]
  .Lmla_hd512_fp8_pp_wide_stream_softmax_done:
  s_cmp_lt_u32 s26, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_stream_softmax_no_v
  ds_read_b64_tr_b8 v[248:249], v11 offset:64
  ds_read_b64_tr_b8 v[250:251], v11 offset:4096
  ds_read_b64_tr_b8 v[252:253], v11 offset:8256
  ds_read_b64_tr_b8 v[254:255], v11 offset:12288
  v_xor_b32 v10, 0x8000, v10
  v_xor_b32 v11, 0x8000, v11
  s_waitcnt lgkmcnt(0)
  s_branch .Lmla_hd512_fp8_pp_wide_stream_softmax_wait_done
  .Lmla_hd512_fp8_pp_wide_stream_softmax_no_v:
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(0)
  .Lmla_hd512_fp8_pp_wide_stream_softmax_wait_done:
  s_setprio 1
  s_barrier
  s_cmp_lt_u32 s26, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_stream_advance_empty
  ds_read_b128 v[192:195], v13
  ds_read_b128 v[196:199], v14
  ds_read_b32 v232, v17
  s_add_u32 s37, s29, 0x200
  s_and_b32 s37, s37, 0x3ff
  v_add_u32 v238, s37, v5
  s_add_u32 s36, s26, 0x100
  s_sub_u32 s36, s27, s36
  s_xor_b32 s35, s30, 0x0
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s37, v232
  s_cmp_eq_u32 s37, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_stream_rollback
  .Lmla_hd512_fp8_pp_wide_stream_matrix_phase:
  s_cmp_gt_i32 s36, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_stream_matrix_drain
  v_mfma_f32_32x32x64_f8f6f4 v[96:111], v[160:167], v[192:199], v[96:111]
  ds_read2_b32 v[220:221], v238 offset0:0 offset1:8
  v_mfma_f32_32x32x64_f8f6f4 v[112:127], v[168:175], v[192:199], v[112:127]
  s_waitcnt vmcnt(0)
  ds_read_b128 v[176:179], v8 offset:0
  ds_read_b128 v[180:183], v9 offset:0
  ds_read_b128 v[184:187], v8 offset:1024
  ds_read_b128 v[188:191], v9 offset:1024
  v_mfma_f32_32x32x64_f8f6f4 v[128:143], v[212:219], v[192:199], v[128:143]
  s_cmp_eq_u32 s25, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_stream_refill_indices_done
  s_add_u32 s37, s26, 0x200
  s_cmp_lt_u32 s37, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_stream_refill_indices_done
  s_lshl_b32 s37, s37, 0x2
  s_add_u32 s38, s29, 0x400
  s_and_b32 s38, s38, 0x3ff
  s_lshl_b32 s39, s24, 0xa
  s_add_u32 s39, s39, 0x20000
  s_add_u32 m0, s39, s38
  v_lshl_add_u32 v232, v1, 0x2, s37
  buffer_load_dword v232, s[12:15], 0x0 offen lds
  .Lmla_hd512_fp8_pp_wide_stream_refill_indices_done:
  v_mfma_f32_32x32x64_f8f6f4 v[144:159], v[248:255], v[192:199], v[144:159]
  s_add_u32 s26, s26, 0x80
  s_add_u32 s29, s29, 0x100
  s_and_b32 s29, s29, 0x3ff
  s_xor_b32 s30, s30, 0x8000
  s_waitcnt lgkmcnt(2)
  s_cmp_ge_u32 s36, 0x40
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_stream_matrix_refill_full
  s_lshl_b32 s37, s25, 0x4
  v_add_u32 v232, 0x0, v25
  v_add_u32 v232, s37, v232
  v_cmp_gt_u32 vcc, s36, v232
  v_cndmask_b32 v220, -0x1, v220, vcc
  v_add_u32 v232, 0x8, v25
  v_add_u32 v232, s37, v232
  v_cmp_gt_u32 vcc, s36, v232
  v_cndmask_b32 v221, -0x1, v221, vcc
  .Lmla_hd512_fp8_pp_wide_stream_matrix_refill_full:
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[176:183], v[32:39], 0x0
  ds_read_b128 v[192:195], v8 offset:2048
  s_add_u32 m0, s35, 0x0
  v_mad_u64_u32 v[232:233], vcc, v220, s19, v[28:29]
  v_cmp_gt_u32 vcc, s18, v220
  v_cndmask_b32 v232, v19, v232, vcc
  v_cndmask_b32 v233, v20, v233, vcc
  global_load_lds_dwordx4 v[232:233], off nt
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[176:183], v[64:71], 0x0
  ds_read_b128 v[196:199], v9 offset:2048
  s_add_u32 m0, s35, 0x380
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:128 nt
  s_waitcnt lgkmcnt(2)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[184:191], v[40:47], v[200:203]
  ds_read_b128 v[176:179], v8 offset:3072
  s_add_u32 m0, s35, 0x700
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:256 nt
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[184:191], v[72:79], v[204:207]
  ds_read_b128 v[180:183], v9 offset:3072
  s_add_u32 m0, s35, 0xa80
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:384 nt
  s_waitcnt lgkmcnt(2)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[192:199], v[48:55], v[200:203]
  s_add_u32 m0, s35, 0x1000
  v_mad_u64_u32 v[232:233], vcc, v221, s19, v[30:31]
  v_cmp_gt_u32 vcc, s18, v221
  v_cndmask_b32 v232, v19, v232, vcc
  v_cndmask_b32 v233, v20, v233, vcc
  global_load_lds_dwordx4 v[232:233], off nt
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[192:199], v[80:87], v[204:207]
  s_add_u32 m0, s35, 0x1380
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:128 nt
  s_waitcnt lgkmcnt(0)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[176:183], v[56:63], v[200:203]
  s_add_u32 m0, s35, 0x1700
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:256 nt
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[176:183], v[88:95], v[204:207]
  s_add_u32 m0, s35, 0x1a80
  s_nop 0
  global_load_lds_dwordx4 v[232:233], off offset:384 nt
  s_branch .Lmla_hd512_fp8_pp_wide_stream_matrix_done
  .Lmla_hd512_fp8_pp_wide_stream_matrix_drain:
  v_mfma_f32_32x32x64_f8f6f4 v[96:111], v[160:167], v[192:199], v[96:111]
  v_mfma_f32_32x32x64_f8f6f4 v[112:127], v[168:175], v[192:199], v[112:127]
  v_mfma_f32_32x32x64_f8f6f4 v[128:143], v[212:219], v[192:199], v[128:143]
  v_mfma_f32_32x32x64_f8f6f4 v[144:159], v[248:255], v[192:199], v[144:159]
  s_add_u32 s26, s26, 0x80
  s_add_u32 s29, s29, 0x100
  s_and_b32 s29, s29, 0x3ff
  s_xor_b32 s30, s30, 0x8000
  s_cmp_lt_u32 s26, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_stream_matrix_done
  s_waitcnt vmcnt(0)
  ds_read_b128 v[176:179], v8 offset:0
  ds_read_b128 v[180:183], v9 offset:0
  ds_read_b128 v[184:187], v8 offset:1024
  ds_read_b128 v[188:191], v9 offset:1024
  s_waitcnt lgkmcnt(2)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[176:183], v[32:39], 0x0
  ds_read_b128 v[192:195], v8 offset:2048
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[176:183], v[64:71], 0x0
  ds_read_b128 v[196:199], v9 offset:2048
  s_waitcnt lgkmcnt(2)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[184:191], v[40:47], v[200:203]
  ds_read_b128 v[176:179], v8 offset:3072
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[184:191], v[72:79], v[204:207]
  ds_read_b128 v[180:183], v9 offset:3072
  s_waitcnt lgkmcnt(2)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[192:199], v[48:55], v[200:203]
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[192:199], v[80:87], v[204:207]
  s_waitcnt lgkmcnt(0)
  v_mfma_f32_16x16x128_f8f6f4 v[200:203], v[176:183], v[56:63], v[200:203]
  v_mfma_f32_16x16x128_f8f6f4 v[204:207], v[176:183], v[88:95], v[204:207]
  s_branch .Lmla_hd512_fp8_pp_wide_stream_matrix_done
  .Lmla_hd512_fp8_pp_wide_stream_advance_empty:
  s_add_u32 s26, s26, 0x80
  .Lmla_hd512_fp8_pp_wide_stream_matrix_done:
  s_setprio 0
  s_cmp_lt_u32 s26, s28
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_stream_handoff
  s_cmp_eq_u32 s24, 0x1
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_stream_finish
  .Lmla_hd512_fp8_pp_wide_stream_handoff:
  s_barrier
  ds_read_b32 v232, v18
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s37, v232
  s_cmp_eq_u32 s37, 0x0
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_stream_peer_ready
  s_barrier
  s_barrier
  .Lmla_hd512_fp8_pp_wide_stream_peer_ready:
  s_cmp_lt_u32 s26, s28
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_stream_softmax_phase
  .Lmla_hd512_fp8_pp_wide_stream_finish:
  v_mov_b32 v232, v208
  v_mov_b32 v233, v232
  v_mov_b32 v234, v209
  v_mov_b32 v235, v234
  s_nop 2
  v_permlane16_swap_b32 v233, v232
  v_add_f32 v232, v233, v232
  v_mov_b32 v233, v232
  v_permlane16_swap_b32 v235, v234
  v_add_f32 v234, v235, v234
  v_mov_b32 v235, v234
  s_nop 2
  v_permlane32_swap_b32 v233, v232
  v_add_f32 v232, v233, v232
  v_permlane32_swap_b32 v235, v234
  v_add_f32 v234, v235, v234
  s_and_saveexec_b64 s[42:43], 0xffff
  ds_write_b32 v15, v232 offset:0
  ds_write_b32 v15, v234 offset:256
  s_mov_b64 exec, s[42:43]
  v_cmp_gt_u32 vcc, 0x10, v2
  v_cndmask_b32 v21, v22, v21, vcc
  s_lshl_b32 s37, s25, 0xe
  v_lshl_add_u32 v244, v1, 0x4, s37
  s_mov_b32 s37, 0x21c10
  v_lshl_add_u32 v245, v2, 0x3, s37
  s_cmp_eq_u32 s24, 0x0
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_stream_merge
  ds_write_b128 v244, v[96:99] offset:0
  ds_write_b128 v244, v[100:103] offset:1024
  ds_write_b128 v244, v[104:107] offset:2048
  ds_write_b128 v244, v[108:111] offset:3072
  ds_write_b128 v244, v[112:115] offset:4096
  ds_write_b128 v244, v[116:119] offset:5120
  ds_write_b128 v244, v[120:123] offset:6144
  ds_write_b128 v244, v[124:127] offset:7168
  ds_write_b128 v244, v[128:131] offset:8192
  ds_write_b128 v244, v[132:135] offset:9216
  ds_write_b128 v244, v[136:139] offset:10240
  ds_write_b128 v244, v[140:143] offset:11264
  ds_write_b128 v244, v[144:147] offset:12288
  ds_write_b128 v244, v[148:151] offset:13312
  ds_write_b128 v244, v[152:155] offset:14336
  ds_write_b128 v244, v[156:159] offset:15360
  s_cmp_eq_u32 s25, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_stream_merge_publish
  v_cmp_gt_u32 vcc, 0x20, v1
  s_nop 0
  s_and_saveexec_b64 s[42:43], vcc
  ds_write_b32 v245, v21
  s_mov_b64 exec, s[42:43]
  .Lmla_hd512_fp8_pp_wide_stream_merge_publish:
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_endpgm
  .Lmla_hd512_fp8_pp_wide_stream_merge:
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b32 v232, v245
  s_mov_b32 s37, 0x21800
  v_lshl_add_u32 v242, v2, 0x4, s37
  ds_read_b128 v[176:179], v242 offset:0
  ds_read_b128 v[180:183], v242 offset:512
  s_waitcnt lgkmcnt(0)
  v_add_f32 v208, v176, v177
  v_add_f32 v176, v178, v179
  v_add_f32 v208, v176, v208
  v_add_f32 v233, v180, v181
  v_add_f32 v180, v182, v183
  v_add_f32 v233, v180, v233
  v_max_f32 v234, v21, v232
  v_cmp_eq_u32 vcc, 0xff800000, v234
  v_cndmask_b32_e64 v234, v234, 0x0, vcc
  v_sub_f32 v236, v21, v234
  v_sub_f32 v238, v232, v234
  v_exp_f32 v236, v236
  v_exp_f32 v238, v238
  v_lshl_add_u32 v240, v26, 0x4, s31
  v_add_u32 v240, s31, v240
  v_lshl_add_u32 v240, v2, 0xa, v240
  s_or_b32 s37, s20, s21
  v_mul_f32 v235, v238, v233
  v_fma_f32 v235, v236, v208, v235
  v_rcp_f32 v241, v235
  v_cmp_eq_u32 vcc, 0x0, v235
  s_cmp_eq_u32 s37, 0x0
  s_nop 1
  v_cndmask_b32_e64 v241, v241, 0x0, vcc
  v_mul_f32 v241, s33, v241
  v_mul_f32 v236, v241, v236
  v_mul_f32 v238, v241, v238
  v_mov_b32 v237, v236
  v_mov_b32 v239, v238
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_stream_output
  s_cmp_eq_u32 s25, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_stream_output
  v_log_f32 v235, v235
  v_lshlrev_b32 v242, 0x2, v2
  v_cmp_gt_u32 vcc, 0x20, v1
  s_nop 1
  s_and_saveexec_b64 s[42:43], vcc
  v_add_f32 v235, v234, v235
  v_subrev_f32 v235, 0x40a00000, v235
  v_mul_f32 v235, 0x3f317218, v235
  buffer_store_dword v235, v242, s[20:23], 0x0 offen
  s_mov_b64 exec, s[42:43]
  .Lmla_hd512_fp8_pp_wide_stream_output:
  ds_read_b128 v[176:179], v244 offset:0
  ds_read_b128 v[180:183], v244 offset:1024
  ds_read_b128 v[184:187], v244 offset:2048
  ds_read_b128 v[188:191], v244 offset:3072
  s_waitcnt lgkmcnt(0)
  v_pk_mul_f32 v[96:97], v[96:97], v[236:237]
  v_fma_f32 v96, v176, v238, v96
  v_fma_f32 v97, v177, v238, v97
  v_cvt_pk_bf16_f32 v192, v96, v97
  v_pk_mul_f32 v[98:99], v[98:99], v[236:237]
  v_fma_f32 v98, v178, v238, v98
  v_fma_f32 v99, v179, v238, v99
  v_cvt_pk_bf16_f32 v193, v98, v99
  v_pk_mul_f32 v[100:101], v[100:101], v[236:237]
  v_fma_f32 v100, v180, v238, v100
  v_fma_f32 v101, v181, v238, v101
  v_cvt_pk_bf16_f32 v194, v100, v101
  v_pk_mul_f32 v[102:103], v[102:103], v[236:237]
  v_fma_f32 v102, v182, v238, v102
  v_fma_f32 v103, v183, v238, v103
  v_cvt_pk_bf16_f32 v195, v102, v103
  v_pk_mul_f32 v[104:105], v[104:105], v[236:237]
  v_fma_f32 v104, v184, v238, v104
  v_fma_f32 v105, v185, v238, v105
  v_cvt_pk_bf16_f32 v196, v104, v105
  v_pk_mul_f32 v[106:107], v[106:107], v[236:237]
  v_fma_f32 v106, v186, v238, v106
  v_fma_f32 v107, v187, v238, v107
  v_cvt_pk_bf16_f32 v197, v106, v107
  v_pk_mul_f32 v[108:109], v[108:109], v[236:237]
  v_fma_f32 v108, v188, v238, v108
  v_fma_f32 v109, v189, v238, v109
  v_cvt_pk_bf16_f32 v198, v108, v109
  v_pk_mul_f32 v[110:111], v[110:111], v[236:237]
  v_fma_f32 v110, v190, v238, v110
  v_fma_f32 v111, v191, v238, v111
  v_cvt_pk_bf16_f32 v199, v110, v111
  s_nop 2
  v_permlane32_swap_b32 v192, v194
  v_permlane32_swap_b32 v193, v195
  v_permlane32_swap_b32 v196, v198
  v_permlane32_swap_b32 v197, v199
  buffer_store_dwordx4 v[192:195], v240, s[8:11], 0x0 offen offset:0
  buffer_store_dwordx4 v[196:199], v240, s[8:11], 0x0 offen offset:32
  ds_read_b128 v[176:179], v244 offset:4096
  ds_read_b128 v[180:183], v244 offset:5120
  ds_read_b128 v[184:187], v244 offset:6144
  ds_read_b128 v[188:191], v244 offset:7168
  s_waitcnt lgkmcnt(0)
  v_pk_mul_f32 v[112:113], v[112:113], v[236:237]
  v_fma_f32 v112, v176, v238, v112
  v_fma_f32 v113, v177, v238, v113
  v_cvt_pk_bf16_f32 v192, v112, v113
  v_pk_mul_f32 v[114:115], v[114:115], v[236:237]
  v_fma_f32 v114, v178, v238, v114
  v_fma_f32 v115, v179, v238, v115
  v_cvt_pk_bf16_f32 v193, v114, v115
  v_pk_mul_f32 v[116:117], v[116:117], v[236:237]
  v_fma_f32 v116, v180, v238, v116
  v_fma_f32 v117, v181, v238, v117
  v_cvt_pk_bf16_f32 v194, v116, v117
  v_pk_mul_f32 v[118:119], v[118:119], v[236:237]
  v_fma_f32 v118, v182, v238, v118
  v_fma_f32 v119, v183, v238, v119
  v_cvt_pk_bf16_f32 v195, v118, v119
  v_pk_mul_f32 v[120:121], v[120:121], v[236:237]
  v_fma_f32 v120, v184, v238, v120
  v_fma_f32 v121, v185, v238, v121
  v_cvt_pk_bf16_f32 v196, v120, v121
  v_pk_mul_f32 v[122:123], v[122:123], v[236:237]
  v_fma_f32 v122, v186, v238, v122
  v_fma_f32 v123, v187, v238, v123
  v_cvt_pk_bf16_f32 v197, v122, v123
  v_pk_mul_f32 v[124:125], v[124:125], v[236:237]
  v_fma_f32 v124, v188, v238, v124
  v_fma_f32 v125, v189, v238, v125
  v_cvt_pk_bf16_f32 v198, v124, v125
  v_pk_mul_f32 v[126:127], v[126:127], v[236:237]
  v_fma_f32 v126, v190, v238, v126
  v_fma_f32 v127, v191, v238, v127
  v_cvt_pk_bf16_f32 v199, v126, v127
  s_nop 2
  v_permlane32_swap_b32 v192, v194
  v_permlane32_swap_b32 v193, v195
  v_permlane32_swap_b32 v196, v198
  v_permlane32_swap_b32 v197, v199
  buffer_store_dwordx4 v[192:195], v240, s[8:11], 0x0 offen offset:64
  buffer_store_dwordx4 v[196:199], v240, s[8:11], 0x0 offen offset:96
  ds_read_b128 v[176:179], v244 offset:8192
  ds_read_b128 v[180:183], v244 offset:9216
  ds_read_b128 v[184:187], v244 offset:10240
  ds_read_b128 v[188:191], v244 offset:11264
  s_waitcnt lgkmcnt(0)
  v_pk_mul_f32 v[128:129], v[128:129], v[236:237]
  v_fma_f32 v128, v176, v238, v128
  v_fma_f32 v129, v177, v238, v129
  v_cvt_pk_bf16_f32 v192, v128, v129
  v_pk_mul_f32 v[130:131], v[130:131], v[236:237]
  v_fma_f32 v130, v178, v238, v130
  v_fma_f32 v131, v179, v238, v131
  v_cvt_pk_bf16_f32 v193, v130, v131
  v_pk_mul_f32 v[132:133], v[132:133], v[236:237]
  v_fma_f32 v132, v180, v238, v132
  v_fma_f32 v133, v181, v238, v133
  v_cvt_pk_bf16_f32 v194, v132, v133
  v_pk_mul_f32 v[134:135], v[134:135], v[236:237]
  v_fma_f32 v134, v182, v238, v134
  v_fma_f32 v135, v183, v238, v135
  v_cvt_pk_bf16_f32 v195, v134, v135
  v_pk_mul_f32 v[136:137], v[136:137], v[236:237]
  v_fma_f32 v136, v184, v238, v136
  v_fma_f32 v137, v185, v238, v137
  v_cvt_pk_bf16_f32 v196, v136, v137
  v_pk_mul_f32 v[138:139], v[138:139], v[236:237]
  v_fma_f32 v138, v186, v238, v138
  v_fma_f32 v139, v187, v238, v139
  v_cvt_pk_bf16_f32 v197, v138, v139
  v_pk_mul_f32 v[140:141], v[140:141], v[236:237]
  v_fma_f32 v140, v188, v238, v140
  v_fma_f32 v141, v189, v238, v141
  v_cvt_pk_bf16_f32 v198, v140, v141
  v_pk_mul_f32 v[142:143], v[142:143], v[236:237]
  v_fma_f32 v142, v190, v238, v142
  v_fma_f32 v143, v191, v238, v143
  v_cvt_pk_bf16_f32 v199, v142, v143
  s_nop 2
  v_permlane32_swap_b32 v192, v194
  v_permlane32_swap_b32 v193, v195
  v_permlane32_swap_b32 v196, v198
  v_permlane32_swap_b32 v197, v199
  buffer_store_dwordx4 v[192:195], v240, s[8:11], 0x0 offen offset:128
  buffer_store_dwordx4 v[196:199], v240, s[8:11], 0x0 offen offset:160
  ds_read_b128 v[176:179], v244 offset:12288
  ds_read_b128 v[180:183], v244 offset:13312
  ds_read_b128 v[184:187], v244 offset:14336
  ds_read_b128 v[188:191], v244 offset:15360
  s_waitcnt lgkmcnt(0)
  v_pk_mul_f32 v[144:145], v[144:145], v[236:237]
  v_fma_f32 v144, v176, v238, v144
  v_fma_f32 v145, v177, v238, v145
  v_cvt_pk_bf16_f32 v192, v144, v145
  v_pk_mul_f32 v[146:147], v[146:147], v[236:237]
  v_fma_f32 v146, v178, v238, v146
  v_fma_f32 v147, v179, v238, v147
  v_cvt_pk_bf16_f32 v193, v146, v147
  v_pk_mul_f32 v[148:149], v[148:149], v[236:237]
  v_fma_f32 v148, v180, v238, v148
  v_fma_f32 v149, v181, v238, v149
  v_cvt_pk_bf16_f32 v194, v148, v149
  v_pk_mul_f32 v[150:151], v[150:151], v[236:237]
  v_fma_f32 v150, v182, v238, v150
  v_fma_f32 v151, v183, v238, v151
  v_cvt_pk_bf16_f32 v195, v150, v151
  v_pk_mul_f32 v[152:153], v[152:153], v[236:237]
  v_fma_f32 v152, v184, v238, v152
  v_fma_f32 v153, v185, v238, v153
  v_cvt_pk_bf16_f32 v196, v152, v153
  v_pk_mul_f32 v[154:155], v[154:155], v[236:237]
  v_fma_f32 v154, v186, v238, v154
  v_fma_f32 v155, v187, v238, v155
  v_cvt_pk_bf16_f32 v197, v154, v155
  v_pk_mul_f32 v[156:157], v[156:157], v[236:237]
  v_fma_f32 v156, v188, v238, v156
  v_fma_f32 v157, v189, v238, v157
  v_cvt_pk_bf16_f32 v198, v156, v157
  v_pk_mul_f32 v[158:159], v[158:159], v[236:237]
  v_fma_f32 v158, v190, v238, v158
  v_fma_f32 v159, v191, v238, v159
  v_cvt_pk_bf16_f32 v199, v158, v159
  s_nop 2
  v_permlane32_swap_b32 v192, v194
  v_permlane32_swap_b32 v193, v195
  v_permlane32_swap_b32 v196, v198
  v_permlane32_swap_b32 v197, v199
  buffer_store_dwordx4 v[192:195], v240, s[8:11], 0x0 offen offset:192
  buffer_store_dwordx4 v[196:199], v240, s[8:11], 0x0 offen offset:224
  s_waitcnt vmcnt(0)
  s_endpgm
  .Lmla_hd512_fp8_pp_wide_stream_rollback:
  v_max3_f32 v232, v200, v201, v202
  v_max_f32 v232, v203, v232
  v_mov_b32 v233, v232
  v_max3_f32 v234, v204, v205, v206
  v_max_f32 v234, v207, v234
  v_mov_b32 v235, v234
  s_nop 2
  v_permlane16_swap_b32 v233, v232
  v_max_f32 v232, v233, v232
  v_mov_b32 v233, v232
  v_permlane16_swap_b32 v235, v234
  v_max_f32 v234, v235, v234
  v_mov_b32 v235, v234
  s_nop 2
  v_permlane32_swap_b32 v233, v232
  v_max_f32 v232, v233, v232
  v_permlane32_swap_b32 v235, v234
  v_max_f32 v234, v235, v234
  s_and_saveexec_b64 s[42:43], 0xffff
  ds_write_b32 v15, v232 offset:0
  ds_write_b32 v15, v234 offset:256
  s_mov_b64 exec, s[42:43]
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_mov_b64 v[208:209], v[210:211]
  ds_read_b128 v[232:235], v16 offset:0
  ds_read_b128 v[236:239], v16 offset:256
  s_waitcnt lgkmcnt(0)
  v_max3_f32 v232, v232, v233, v234
  v_max_f32 v232, v235, v232
  v_mul_f32 v232, s32, v232
  v_max_f32 v232, v21, v232
  v_cmp_ne_u32 vcc, 0xff800000, v232
  v_sub_f32 v240, v21, v232
  v_sub_f32 v23, 0x40a00000, v232
  v_cndmask_b32 v23, 0x0, v23, vcc
  v_cndmask_b32 v240, v27, v240, vcc
  v_mov_b32 v21, v232
  v_max3_f32 v236, v236, v237, v238
  v_max_f32 v236, v239, v236
  v_mul_f32 v236, s32, v236
  v_max_f32 v236, v22, v236
  v_cmp_ne_u32 vcc, 0xff800000, v236
  v_sub_f32 v241, v22, v236
  v_sub_f32 v24, 0x40a00000, v236
  v_cndmask_b32 v24, 0x0, v24, vcc
  v_cndmask_b32 v241, v27, v241, vcc
  v_mov_b32 v22, v236
  s_mov_b32 s34, 0x41066666
  v_readfirstlane_b32 s37, v21
  s_cmp_eq_u32 s37, 0xff800000
  s_cselect_b32 s34, 0xff800000, s34
  v_exp_f32 v240, v240
  v_exp_f32 v241, v241
  v_fma_f32 v176, v200, s32, v23
  v_fma_f32 v177, v201, s32, v23
  v_fma_f32 v178, v202, s32, v23
  v_fma_f32 v179, v203, s32, v23
  v_fma_f32 v180, v204, s32, v24
  v_fma_f32 v181, v205, s32, v24
  v_fma_f32 v182, v206, s32, v24
  v_fma_f32 v183, v207, s32, v24
  v_cmp_gt_u32 vcc, 0x10, v2
  v_cndmask_b32 v242, v241, v240, vcc
  v_mul_f32 v208, v240, v208
  v_mul_f32 v209, v241, v209
  v_mov_b32 v243, v242
  v_pk_mul_f32 v[96:97], v[96:97], v[242:243]
  v_pk_mul_f32 v[98:99], v[98:99], v[242:243]
  v_pk_mul_f32 v[100:101], v[100:101], v[242:243]
  v_pk_mul_f32 v[102:103], v[102:103], v[242:243]
  v_pk_mul_f32 v[104:105], v[104:105], v[242:243]
  v_pk_mul_f32 v[106:107], v[106:107], v[242:243]
  v_pk_mul_f32 v[108:109], v[108:109], v[242:243]
  v_pk_mul_f32 v[110:111], v[110:111], v[242:243]
  v_pk_mul_f32 v[112:113], v[112:113], v[242:243]
  v_pk_mul_f32 v[114:115], v[114:115], v[242:243]
  v_pk_mul_f32 v[116:117], v[116:117], v[242:243]
  v_pk_mul_f32 v[118:119], v[118:119], v[242:243]
  v_pk_mul_f32 v[120:121], v[120:121], v[242:243]
  v_pk_mul_f32 v[122:123], v[122:123], v[242:243]
  v_pk_mul_f32 v[124:125], v[124:125], v[242:243]
  v_pk_mul_f32 v[126:127], v[126:127], v[242:243]
  v_pk_mul_f32 v[128:129], v[128:129], v[242:243]
  v_pk_mul_f32 v[130:131], v[130:131], v[242:243]
  v_pk_mul_f32 v[132:133], v[132:133], v[242:243]
  v_pk_mul_f32 v[134:135], v[134:135], v[242:243]
  v_pk_mul_f32 v[136:137], v[136:137], v[242:243]
  v_pk_mul_f32 v[138:139], v[138:139], v[242:243]
  v_pk_mul_f32 v[140:141], v[140:141], v[242:243]
  v_pk_mul_f32 v[142:143], v[142:143], v[242:243]
  v_pk_mul_f32 v[144:145], v[144:145], v[242:243]
  v_pk_mul_f32 v[146:147], v[146:147], v[242:243]
  v_pk_mul_f32 v[148:149], v[148:149], v[242:243]
  v_pk_mul_f32 v[150:151], v[150:151], v[242:243]
  v_pk_mul_f32 v[152:153], v[152:153], v[242:243]
  v_pk_mul_f32 v[154:155], v[154:155], v[242:243]
  v_pk_mul_f32 v[156:157], v[156:157], v[242:243]
  v_pk_mul_f32 v[158:159], v[158:159], v[242:243]
  v_exp_f32 v176, v176
  v_exp_f32 v177, v177
  v_exp_f32 v178, v178
  v_exp_f32 v179, v179
  v_exp_f32 v180, v180
  v_exp_f32 v181, v181
  v_exp_f32 v182, v182
  v_exp_f32 v183, v183
  v_cvt_pk_fp8_f32 v232, v176, v177
  v_cvt_pk_fp8_f32 v232, v178, v179 op_sel:[0, 0, 1]
  ds_write_b32 v12, v232 offset:0
  v_add_f32 v234, v176, v177
  v_add_f32 v235, v178, v179
  v_add_f32 v234, v235, v234
  v_add_f32 v208, v234, v208
  v_cvt_pk_fp8_f32 v233, v180, v181
  v_cvt_pk_fp8_f32 v233, v182, v183 op_sel:[0, 0, 1]
  ds_write_b32 v12, v233 offset:1024
  v_add_f32 v234, v180, v181
  v_add_f32 v235, v182, v183
  v_add_f32 v234, v235, v234
  v_add_f32 v209, v234, v209
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s25, 0x0
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_wide_stream_rollback_flag_cleared
  s_and_saveexec_b64 s[42:43], 0x1
  v_mov_b32 v232, 0x0
  ds_write_b32 v17, v232
  s_mov_b64 exec, s[42:43]
  .Lmla_hd512_fp8_pp_wide_stream_rollback_flag_cleared:
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b128 v[192:195], v13
  ds_read_b128 v[196:199], v14
  s_add_u32 s37, s29, 0x200
  s_and_b32 s37, s37, 0x3ff
  v_add_u32 v238, s37, v5
  s_add_u32 s36, s26, 0x100
  s_sub_u32 s36, s27, s36
  s_xor_b32 s35, s30, 0x0
  s_waitcnt lgkmcnt(0)
  s_branch .Lmla_hd512_fp8_pp_wide_stream_matrix_phase
  s_endpgm

.text
.p2align 4
.Lpp_zero:
.zero 512
.globl mla_hd512_fp8_pp_split
.p2align 8
.type mla_hd512_fp8_pp_split,@function
  mla_hd512_fp8_pp_split:
  s_load_dwordx8 s[64:71], s[0:1], 0x0
  s_load_dwordx8 s[48:55], s[0:1], 0x20
  s_load_dwordx4 s[56:59], s[0:1], 0x40
  s_load_dword s3, s[0:1], 0x50
  v_and_b32 v1, 0x3f, v0
  v_lshrrev_b32 v232, 0x6, v0
  v_and_b32 v2, 0x1f, v1
  v_and_b32 v3, 0xf, v1
  v_readfirstlane_b32 s25, v232
  s_lshr_b32 s24, s25, 0x2
  s_and_b32 s25, s25, 0x3
  s_lshl_b32 s26, s24, 0x6
  s_mov_b32 s29, 0x0
  v_lshrrev_b32 v25, 0x3, v1
  s_lshl_b32 s37, s24, 0x2
  s_or_b32 s37, s37, s25
  s_lshr_b32 s38, s37, 0x1
  s_lshl_b32 s39, s38, 0xc
  s_and_b32 s38, s38, 0x1
  s_lshl_b32 s38, s38, 0x6
  s_and_b32 s37, s37, 0x1
  s_lshl_b32 s40, s37, 0xb
  s_add_u32 s40, s40, s39
  s_add_u32 s40, s40, 0x21e00
  s_lshl_b32 s37, s37, 0x8
  s_add_u32 s39, s39, s37
  v_and_b32 v232, 0x7, v1
  v_bfe_u32 v233, v1, 0x4, 0x2
  v_xor_b32 v232, v233, v232
  v_lshlrev_b32 v232, 0x4, v232
  v_xor_b32 v232, s38, v232
  v_lshl_add_u32 v232, v25, 0x9, v232
  s_waitcnt lgkmcnt(0)
  s_lshr_b32 s63, s2, s3
  s_lshl_b32 s60, s63, 0x2
  s_load_dwordx2 s[60:61], s[70:71], s60
  s_mov_b64 s[4:5], s[64:65]
  s_lshl_b32 s62, s63, 0xe
  s_add_u32 s4, s4, s62
  s_addc_u32 s5, s5, 0x0
  s_and_b32 s5, s5, 0xffff
  s_mov_b32 s6, 0x4000
  s_mov_b32 s7, 0x20000
  s_mov_b32 m0, s40
  v_add_u32 v232, s39, v232
  buffer_load_dwordx4 v232, s[4:7], 0x0 offen lds
  s_add_u32 m0, s40, 0x400
  v_add_u32 v232, 0x80, v232
  buffer_load_dwordx4 v232, s[4:7], 0x0 offen lds
  s_mov_b64 s[16:17], s[66:67]
  s_mov_b64 s[12:13], s[68:69]
  s_and_b32 s17, s17, 0xffff
  s_mov_b32 s18, s56
  s_mov_b32 s19, 0x20000
  s_lshl_b32 s62, s58, 0x10
  s_or_b32 s17, s17, s62
  s_waitcnt lgkmcnt(0)
  s_max_i32 s60, s60, 0x0
  s_max_i32 s61, s61, 0x0
  s_min_u32 s60, s60, s59
  s_min_u32 s61, s61, s59
  s_sub_u32 s27, s61, s60
  s_max_i32 s27, s27, 0x0
  s_add_u32 s37, s27, 0x3f
  s_lshr_b32 s37, s37, 0x6
  s_lshl_b32 s38, s63, s3
  s_sub_u32 s38, s2, s38
  s_mul_i32 s39, s38, s37
  s_add_u32 s38, s39, s37
  s_lshr_b32 s39, s39, s3
  s_lshl_b32 s39, s39, 0x6
  s_min_u32 s39, s39, s27
  s_lshr_b32 s38, s38, s3
  s_lshl_b32 s38, s38, 0x6
  s_min_u32 s38, s38, s27
  s_add_u32 s60, s60, s39
  s_sub_u32 s27, s38, s39
  s_mov_b32 s61, 0x0
  s_lshl_b64 s[60:61], s[60:61], 0x2
  s_add_u32 s12, s12, s60
  s_addc_u32 s13, s13, s61
  s_lshl_b32 s62, s27, 0x2
  s_and_b32 s13, s13, 0xffff
  s_mov_b32 s14, s62
  s_mov_b32 s15, 0x20000
  s_add_u32 s28, s27, 0x7f
  s_and_b32 s28, s28, -0x80
  s_add_u32 s28, s28, s26
  s_load_dword s32, s[52:53], 0x0
  s_load_dword s33, s[54:55], 0x0
  s_lshl_b32 s37, s25, 0x7
  s_add_u32 s37, s26, s37
  s_cmp_lt_u32 s37, s27
  s_cbranch_scc0 .Lmla_hd512_fp8_pp_split_seed_spread_done
  s_lshl_b32 s37, s37, 0x2
  s_lshl_b32 s38, s24, 0xa
  s_lshl_b32 s39, s25, 0x8
  s_add_u32 s38, s38, s39
  s_add_u32 m0, s38, 0x20000
  v_lshl_add_u32 v232, v1, 0x2, s37
  buffer_load_dword v232, s[12:15], 0x0 offen lds
  .Lmla_hd512_fp8_pp_split_seed_spread_done:
  s_lshl_b32 s31, s25, 0x7
  s_lshl_b32 s37, s24, 0x10
  s_lshl_b32 s38, s25, 0xa
  s_add_u32 s30, s37, s38
  v_lshrrev_b32 v4, 0x4, v1
  v_lshlrev_b32 v4, 0x2, v4
  v_lshrrev_b32 v26, 0x5, v1
  v_and_b32 v232, 0x7, v3
  v_lshrrev_b32 v233, 0x1, v232
  v_lshlrev_b32 v234, 0x7, v232
  v_and_b32 v235, 0x8, v3
  v_lshlrev_b32 v236, 0x9, v235
  v_lshrrev_b32 v235, 0x1, v235
  v_or_b32 v233, v235, v233
  v_add_u32 v234, v236, v234
  s_lshl_b32 s38, s25, 0xd
  s_add_u32 s38, s38, s37
  v_add_u32 v234, s38, v234
  v_lshrrev_b32 v235, 0x1, v4
  v_or_b32 v8, 0x0, v235
  v_xor_b32 v8, v233, v8
  v_lshl_add_u32 v8, v8, 0x4, v234
  v_or_b32 v9, 0x1, v235
  v_xor_b32 v9, v233, v9
  v_lshl_add_u32 v9, v9, 0x4, v234
  v_and_b32 v232, 0xe, v3
  v_lshlrev_b32 v232, 0x6, v232
  v_and_b32 v233, 0x1, v1
  v_lshl_add_u32 v232, v233, 0x3, v232
  v_lshl_add_u32 v232, v26, 0xe, v232
  v_add_u32 v232, s30, v232
  v_bfe_u32 v233, v3, 0x2, 0x2
  v_bfe_u32 v234, v1, 0x4, 0x1
  v_xor_b32 v233, v234, v233
  v_xor_b32 v10, 0x0, v233
  v_lshl_add_u32 v10, v10, 0x4, v232
  v_xor_b32 v11, 0x2, v233
  v_lshl_add_u32 v11, v11, 0x4, v232
  s_mov_b32 s30, s38
  v_lshrrev_b32 v25, 0x3, v1
  v_and_b32 v232, 0x7, v1
  v_bfe_u32 v233, v1, 0x4, 0x2
  v_xor_b32 v232, v233, v232
  v_lshlrev_b32 v29, 0x4, v232
  v_xor_b32 v31, 0x40, v29
  s_lshl_b32 s37, s24, 0xa
  s_add_u32 s37, s37, 0x20000
  s_lshl_b32 s38, s25, 0x6
  s_add_u32 s38, s38, s37
  v_lshl_add_u32 v6, v4, 0x2, s38
  v_lshl_add_u32 v5, v25, 0x2, s38
  s_lshl_b32 s37, s24, 0xb
  s_add_u32 s37, s37, 0x20800
  s_lshl_b32 s38, s25, 0x8
  s_add_u32 s38, s37, s38
  v_lshl_add_u32 v12, v3, 0x4, s38
  v_add_u32 v12, v4, v12
  v_lshl_add_u32 v13, v26, 0x5, v3
  v_and_b32 v232, 0x10, v2
  v_lshl_add_u32 v13, v232, 0x2, v13
  v_lshl_add_u32 v13, v13, 0x4, s37
  v_add_u32 v14, 0x100, v13
  s_lshl_b32 s37, s24, 0x9
  s_add_u32 s37, s37, 0x21800
  v_lshl_add_u32 v16, v3, 0x4, s37
  s_lshl_b32 s37, s25, 0x2
  v_add_u32 v15, s37, v16
  s_mov_b32 s37, 0x21c00
  v_mov_b32 v17, s24
  v_lshl_add_u32 v17, v17, 0x2, s37
  v_xor_b32 v18, 0x4, v17
  s_mov_b64 s[8:9], s[48:49]
  s_mov_b64 s[20:21], s[50:51]
  s_lshl_b32 s62, s2, 0xf
  s_add_u32 s8, s8, s62
  s_addc_u32 s9, s9, 0x0
  s_and_b32 s9, s9, 0xffff
  s_mov_b32 s10, 0x8000
  s_mov_b32 s11, 0x20000
  s_or_b32 s62, s20, s21
  s_cmp_eq_u32 s62, 0x0
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_split_no_lse_descriptor
  s_lshl_b32 s62, s2, 0x7
  s_add_u32 s20, s20, s62
  s_addc_u32 s21, s21, 0x0
  .Lmla_hd512_fp8_pp_split_no_lse_descriptor:
  s_and_b32 s21, s21, 0xffff
  s_mov_b32 s22, 0x80
  s_mov_b32 s23, 0x20000
  s_branch .Lmla_hd512_fp8_pp_shared_body
  s_endpgm
.globl mla_hd512_fp8_pp_wide_split
.p2align 8
.type mla_hd512_fp8_pp_wide_split,@function
  mla_hd512_fp8_pp_wide_split:
  s_load_dwordx8 s[64:71], s[0:1], 0x0
  s_load_dwordx8 s[48:55], s[0:1], 0x20
  s_load_dwordx4 s[56:59], s[0:1], 0x40
  s_load_dword s3, s[0:1], 0x50
  s_waitcnt lgkmcnt(0)
  s_lshr_b32 s63, s2, s3
  s_lshl_b32 s60, s63, 0x2
  s_load_dwordx2 s[60:61], s[70:71], s60
  s_load_dword s32, s[52:53], 0x0
  s_load_dword s33, s[54:55], 0x0
  s_mov_b64 s[4:5], s[64:65]
  s_mov_b64 s[8:9], s[48:49]
  s_mov_b64 s[20:21], s[50:51]
  s_mov_b64 s[16:17], s[66:67]
  s_mov_b64 s[12:13], s[68:69]
  s_lshl_b32 s62, s63, 0xe
  s_add_u32 s4, s4, s62
  s_addc_u32 s5, s5, 0x0
  s_and_b32 s5, s5, 0xffff
  s_mov_b32 s6, 0x4000
  s_mov_b32 s7, 0x20000
  s_lshl_b32 s62, s2, 0xf
  s_add_u32 s8, s8, s62
  s_addc_u32 s9, s9, 0x0
  s_and_b32 s9, s9, 0xffff
  s_mov_b32 s10, 0x8000
  s_mov_b32 s11, 0x20000
  s_or_b32 s62, s20, s21
  s_cmp_eq_u32 s62, 0x0
  s_cbranch_scc1 .Lmla_hd512_fp8_pp_wide_split_no_lse_descriptor
  s_lshl_b32 s62, s2, 0x7
  s_add_u32 s20, s20, s62
  s_addc_u32 s21, s21, 0x0
  .Lmla_hd512_fp8_pp_wide_split_no_lse_descriptor:
  s_and_b32 s21, s21, 0xffff
  s_mov_b32 s22, 0x80
  s_mov_b32 s23, 0x20000
  s_mov_b32 s18, s56
  s_mov_b32 s19, s58
  s_waitcnt lgkmcnt(0)
  s_max_i32 s60, s60, 0x0
  s_max_i32 s61, s61, 0x0
  s_min_u32 s60, s60, s59
  s_min_u32 s61, s61, s59
  s_sub_u32 s27, s61, s60
  s_max_i32 s27, s27, 0x0
  s_add_u32 s37, s27, 0x3f
  s_lshr_b32 s37, s37, 0x6
  s_lshl_b32 s38, s63, s3
  s_sub_u32 s38, s2, s38
  s_mul_i32 s39, s38, s37
  s_add_u32 s38, s39, s37
  s_lshr_b32 s39, s39, s3
  s_lshl_b32 s39, s39, 0x6
  s_min_u32 s39, s39, s27
  s_lshr_b32 s38, s38, s3
  s_lshl_b32 s38, s38, 0x6
  s_min_u32 s38, s38, s27
  s_add_u32 s60, s60, s39
  s_sub_u32 s27, s38, s39
  s_mov_b32 s61, 0x0
  s_lshl_b64 s[60:61], s[60:61], 0x2
  s_add_u32 s12, s12, s60
  s_addc_u32 s13, s13, s61
  s_lshl_b32 s62, s27, 0x2
  s_and_b32 s13, s13, 0xffff
  s_mov_b32 s14, s62
  s_mov_b32 s15, 0x20000
  v_mov_b32 v232, s57
  v_mul_f32 v232, s32, v232
  v_mul_f32 v232, s33, v232
  s_nop 0
  v_readfirstlane_b32 s32, v232
  s_branch .Lmla_hd512_fp8_pp_wide_shared_body
  s_endpgm
.rodata
.p2align 6
.amdhsa_kernel mla_hd512_fp8_pp
  .amdhsa_next_free_sgpr 72
  .amdhsa_next_free_vgpr 256
  .amdhsa_accum_offset 256
  .amdhsa_group_segment_fixed_size 155136
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_system_sgpr_workgroup_id_x 1
  .amdhsa_system_sgpr_workgroup_id_y 0
  .amdhsa_system_sgpr_workgroup_id_z 0
  .amdhsa_system_vgpr_workitem_id 0
.end_amdhsa_kernel
.rodata
.p2align 6
.amdhsa_kernel mla_hd512_fp8_pp_wide
  .amdhsa_next_free_sgpr 72
  .amdhsa_next_free_vgpr 256
  .amdhsa_accum_offset 256
  .amdhsa_group_segment_fixed_size 138512
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_system_sgpr_workgroup_id_x 1
  .amdhsa_system_sgpr_workgroup_id_y 0
  .amdhsa_system_sgpr_workgroup_id_z 0
  .amdhsa_system_vgpr_workitem_id 0
.end_amdhsa_kernel
.rodata
.p2align 6
.amdhsa_kernel mla_hd512_fp8_pp_split
  .amdhsa_next_free_sgpr 72
  .amdhsa_next_free_vgpr 256
  .amdhsa_accum_offset 256
  .amdhsa_group_segment_fixed_size 155136
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_system_sgpr_workgroup_id_x 1
  .amdhsa_system_sgpr_workgroup_id_y 0
  .amdhsa_system_sgpr_workgroup_id_z 0
  .amdhsa_system_vgpr_workitem_id 0
.end_amdhsa_kernel
.rodata
.p2align 6
.amdhsa_kernel mla_hd512_fp8_pp_wide_split
  .amdhsa_next_free_sgpr 72
  .amdhsa_next_free_vgpr 256
  .amdhsa_accum_offset 256
  .amdhsa_group_segment_fixed_size 138512
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_system_sgpr_workgroup_id_x 1
  .amdhsa_system_sgpr_workgroup_id_y 0
  .amdhsa_system_sgpr_workgroup_id_z 0
  .amdhsa_system_vgpr_workitem_id 0
.end_amdhsa_kernel
// One wave per (query, head). Lane i merges columns 8*i..8*i+7.
// The four pointers are partial BF16, partial LSE, final BF16 and optional LSE.
// Specialize the register footprint and load count for each split count.
.macro pp_merge splits, regs
.text
.globl mla_pp_merge_\splits
.p2align 8
.type mla_pp_merge_\splits,@function
mla_pp_merge_\splits:
  s_load_dwordx8 s[4:11], s[0:1], 0
  s_and_b32 s12, s2, 31
  s_lshr_b32 s13, s2, 5
  s_mul_i32 s13, s13, (32 * \splits)
  s_add_u32 s13, s13, s12
  s_lshl_b32 s14, s13, 2
  v_mov_b32 v1, s14
  s_lshl_b32 s14, s13, 10
  v_lshlrev_b32 v2, 4, v0
  v_add_u32 v3, s14, v2
  s_lshl_b32 s14, s2, 10
  v_add_u32 v2, s14, v2
  s_mov_b32 s15, 0x8000
  s_mov_b32 s16, 0xff800000
  s_mov_b32 s17, 0x3fb8aa3b // log2(e)
  s_mov_b32 s18, 0x3f317218 // ln(2)
  s_waitcnt lgkmcnt(0)
  .set i, 0
  .rept \splits
    global_load_dword v[20+i], v1, s[6:7] offset:(128*i)
    .set i, i+1
  .endr
  .set i, 0
  .rept \splits
    global_load_dwordx4 v[20+\splits+4*i:23+\splits+4*i], v3, s[4:5]
    v_add_u32 v3, s15, v3
    .set i, i+1
  .endr
  v_mov_b32 v4, s16
  v_mov_b32 v5, 0
  .irp reg,8,9,10,11,12,13,14,15
    v_mov_b32 v\reg, 0
  .endr
  s_waitcnt vmcnt(0)
  .set i, 0
  .rept \splits
    v_max_f32 v4, v4, v[20+i]
    .set i, i+1
  .endr
  // All-empty rows need a finite shift, zero output and LSE = -inf.
  v_cmp_eq_f32 vcc, s16, v4
  v_cndmask_b32 v4, v4, 0, vcc
  .set i, 0
  .rept \splits
    v_sub_f32 v[20+i], v[20+i], v4
    v_mul_f32 v[20+i], s17, v[20+i]
    v_exp_f32 v[20+i], v[20+i]
    .set i, i+1
  .endr
  .set i, 0
  .rept \splits
    v_add_f32 v5, v[20+i], v5
    .set j, 0
    .rept 4
      v_lshlrev_b32 v6, 16, v[20+\splits+4*i+j]
      v_and_b32 v7, 0xffff0000, v[20+\splits+4*i+j]
      v_fma_f32 v[8+2*j], v6, v[20+i], v[8+2*j]
      v_fma_f32 v[9+2*j], v7, v[20+i], v[9+2*j]
      .set j, j+1
    .endr
    .set i, i+1
  .endr
  v_rcp_f32 v6, v5
  v_cmp_eq_f32 vcc, 0, v5
  v_cndmask_b32 v6, v6, 0, vcc
  v_log_f32 v7, v5
  .irp reg,8,9,10,11,12,13,14,15
    v_mul_f32 v\reg, v6, v\reg
  .endr
  .irp pair,0,1,2,3
    v_cvt_pk_bf16_f32 v[16+\pair], v[8+2*\pair], v[9+2*\pair]
  .endr
  global_store_dwordx4 v2, v[16:19], s[8:9]
  s_cmp_eq_u64 s[10:11], 0
  s_cbranch_scc1 .Lmerge_done_\splits
  v_fma_f32 v4, s18, v7, v4
  s_mov_b64 exec, 1
  s_lshl_b32 s14, s2, 2
  v_mov_b32 v1, s14
  global_store_dword v1, v4, s[10:11]
.Lmerge_done_\splits:
  s_endpgm
.size mla_pp_merge_\splits, .-mla_pp_merge_\splits
.rodata
.p2align 6
.amdhsa_kernel mla_pp_merge_\splits
  .amdhsa_next_free_sgpr 19
  .amdhsa_next_free_vgpr \regs
  .amdhsa_accum_offset \regs
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_system_sgpr_workgroup_id_x 1
  .amdhsa_system_vgpr_workitem_id 0
.end_amdhsa_kernel
.endm

// Round the 20 + 5 * splits VGPRs up to a multiple of four.
pp_merge 2, 32
pp_merge 4, 40
pp_merge 8, 60
pp_merge 16, 100
pp_merge 32, 180

.rodata
.p2align 6
.amdgpu_metadata
amdhsa.version:
- 1
- 0
amdhsa.kernels:
- .name: mla_pp_merge_2
  .symbol: mla_pp_merge_2.kd
  .kernarg_segment_size: 32
  .group_segment_fixed_size: 0
  .private_segment_fixed_size: 0
  .kernarg_segment_align: 8
  .wavefront_size: 64
  .sgpr_count: 19
  .vgpr_count: 32
  .max_flat_workgroup_size: 64
  .args:
  - { .name: _kernarg_raw, .size: 32, .value_kind: by_value, .offset: 0 }
- .name: mla_pp_merge_4
  .symbol: mla_pp_merge_4.kd
  .kernarg_segment_size: 32
  .group_segment_fixed_size: 0
  .private_segment_fixed_size: 0
  .kernarg_segment_align: 8
  .wavefront_size: 64
  .sgpr_count: 19
  .vgpr_count: 40
  .max_flat_workgroup_size: 64
  .args:
  - { .name: _kernarg_raw, .size: 32, .value_kind: by_value, .offset: 0 }
- .name: mla_pp_merge_8
  .symbol: mla_pp_merge_8.kd
  .kernarg_segment_size: 32
  .group_segment_fixed_size: 0
  .private_segment_fixed_size: 0
  .kernarg_segment_align: 8
  .wavefront_size: 64
  .sgpr_count: 19
  .vgpr_count: 60
  .max_flat_workgroup_size: 64
  .args:
  - { .name: _kernarg_raw, .size: 32, .value_kind: by_value, .offset: 0 }
- .name: mla_pp_merge_16
  .symbol: mla_pp_merge_16.kd
  .kernarg_segment_size: 32
  .group_segment_fixed_size: 0
  .private_segment_fixed_size: 0
  .kernarg_segment_align: 8
  .wavefront_size: 64
  .sgpr_count: 19
  .vgpr_count: 100
  .max_flat_workgroup_size: 64
  .args:
  - { .name: _kernarg_raw, .size: 32, .value_kind: by_value, .offset: 0 }
- .name: mla_pp_merge_32
  .symbol: mla_pp_merge_32.kd
  .kernarg_segment_size: 32
  .group_segment_fixed_size: 0
  .private_segment_fixed_size: 0
  .kernarg_segment_align: 8
  .wavefront_size: 64
  .sgpr_count: 19
  .vgpr_count: 180
  .max_flat_workgroup_size: 64
  .args:
  - { .name: _kernarg_raw, .size: 32, .value_kind: by_value, .offset: 0 }
- .name: 'mla_hd512_fp8_pp'
  .symbol: mla_hd512_fp8_pp.kd
  .kernarg_segment_size: 80
  .group_segment_fixed_size: 155136
  .private_segment_fixed_size: 0
  .kernarg_segment_align: 4
  .wavefront_size: 64
  .sgpr_count: 72
  .vgpr_count: 256
  .agpr_count: 0
  .max_flat_workgroup_size: 512
  .args:
  - .name: '_kernarg_raw'
    .size: 80
    .value_kind: by_value
    .offset: 0
- .name: 'mla_hd512_fp8_pp_wide'
  .symbol: mla_hd512_fp8_pp_wide.kd
  .kernarg_segment_size: 80
  .group_segment_fixed_size: 138512
  .private_segment_fixed_size: 0
  .kernarg_segment_align: 4
  .wavefront_size: 64
  .sgpr_count: 72
  .vgpr_count: 256
  .agpr_count: 0
  .max_flat_workgroup_size: 512
  .args:
  - .name: '_kernarg_raw'
    .size: 80
    .value_kind: by_value
    .offset: 0
- .name: 'mla_hd512_fp8_pp_split'
  .symbol: mla_hd512_fp8_pp_split.kd
  .kernarg_segment_size: 88
  .group_segment_fixed_size: 155136
  .private_segment_fixed_size: 0
  .kernarg_segment_align: 4
  .wavefront_size: 64
  .sgpr_count: 72
  .vgpr_count: 256
  .agpr_count: 0
  .max_flat_workgroup_size: 512
  .args:
  - .name: '_kernarg_raw'
    .size: 80
    .value_kind: by_value
    .offset: 0
  - .name: 'split_log2'
    .size: 4
    .value_kind: by_value
    .offset: 80
  - .name: '_split_log2_pad'
    .size: 4
    .value_kind: by_value
    .offset: 84
- .name: 'mla_hd512_fp8_pp_wide_split'
  .symbol: mla_hd512_fp8_pp_wide_split.kd
  .kernarg_segment_size: 88
  .group_segment_fixed_size: 138512
  .private_segment_fixed_size: 0
  .kernarg_segment_align: 4
  .wavefront_size: 64
  .sgpr_count: 72
  .vgpr_count: 256
  .agpr_count: 0
  .max_flat_workgroup_size: 512
  .args:
  - .name: '_kernarg_raw'
    .size: 80
    .value_kind: by_value
    .offset: 0
  - .name: 'split_log2'
    .size: 4
    .value_kind: by_value
    .offset: 80
  - .name: '_split_log2_pad'
    .size: 4
    .value_kind: by_value
    .offset: 84
.end_amdgpu_metadata
