// SPDX-License-Identifier: MIT
.Lentry:
    .incbin "body.bin", 0, 0x50
    // Each lane counts its contiguous run of experts for the group search.
    // The mixed-height tiling uses exactly ceil(rows / 256) tiles.
    v_mul_lo_u32 v1, s49, v8
    s_sub_u32 s4, s33, 1
    s_mov_b32 s3, s49
.Lcount:
    v_min_u32_e32 v2, s4, v1
    v_lshlrev_b32_e32 v2, 2, v2
    global_load_dword v3, v2, s[42:43]
    v_cmp_lt_u32_e32 vcc, s4, v1
    s_waitcnt vmcnt(0)
    v_add_u32_e32 v3, 0xff, v3
    v_lshrrev_b32_e32 v3, 8, v3
    v_cndmask_b32_e64 v3, v3, 0, vcc
    v_add_u32_e32 v9, v9, v3
    v_add_u32_e32 v1, 1, v1
    s_sub_u32 s3, s3, 1
    s_cmp_lg_u32 s3, 0
    s_cbranch_scc1 .Lcount
    s_branch .Lprefix
    // A weight tile has one row-tile consumer if this expert fits in 256 rows.
.Lweight_policy:
    s_lshl_b32 s0, s53, 2
    s_load_dword s1, s[42:43], s0
    s_waitcnt lgkmcnt(0)
    s_cmp_gt_u32 s1, 256
    s_cbranch_scc0 .Lsingle_consumer
    s_ashr_i32 s1, s22, 31
    s_branch .Lshared_weight
    .org .Lentry+0xe1c
.Lprefix:
    // Group eight row tiles per band before moving to the next output column.
    .incbin "body.bin", 0xe1c, 0xf6c-0xe1c
    s_lshl_b32 s16, s16, 3
    .incbin "body.bin", 0xf70, 0xfe0-0xf70
    s_lshl_b32 s18, s17, 3
    s_sub_i32 s3, s3, s18
    s_min_i32 s3, s3, 8
    .incbin "body.bin", 0xfec, 0x14fc-0xfec
    s_add_i32 s46, s15, s16
    .incbin "body.bin", 0x1500, 0x17ec-0x1500
    s_branch .Lweight_policy
.Lshared_weight:
    .incbin "body.bin", 0x17f0, 50272-0x17f0
.Lsingle_consumer:
    .incbin "weight_nt.bin", 0x17ec, 50272-0x17ec
