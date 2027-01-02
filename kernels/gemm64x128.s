# Duna GCN 1.2, 64x128 4-wavefront (256 threads) SGEMM NN row-major, BK=16.
# Host enforces M multiple of 64, N multiple of 128, K multiple of 16.
# 76 VGPRs (<=84 => 3 waves/SIMD = 12 waves/CU = 3 WGs/CU!), 12544 B LDS, 4x8 outer product/thread.
.amdcl2
.gpu Ellesmere
.64bit
.arch_minor 0
.arch_stepping 4
.driver_version 203603
.kernel gemm
.config
    .dims xy,x
    .localsize 12544*(1+DB)
    .floatmode 0xc0
    .dx10clamp
    .ieeemode
    .useargs
    .usesetup
    .setupargs
    .arg a,float*,global
    .arg b,float*,global
    .arg c,float*,global
    .arg m,uint
    .arg n,uint
    .arg k,uint
.text
    s_load_dwordx8 s[12:19], s[6:7], 0x30
    s_load_dword s20, s[6:7], 0x50
    s_mov_b32 m0, 12544*(1+DB)
    s_lshl_b32 s0, s9, 6           # row0 = wg_y * 64
    s_lshl_b32 s1, s8, 9           # col0_bytes = wg_x * 128 * 4
    v_lshrrev_b32 v1, 2, v0        # a_row (0..63)
    v_add_u32 v1, vcc, s0, v1
    v_and_b32 v3, 3, v0            # a_col4 (0..3)
    v_lshrrev_b32 v2, 5, v0        # b_row (0..7)
    v_lshlrev_b32 v4, 4, v0        # b_lds byte offset (0..4080)
    v_lshrrev_b32 v5, 4, v0        # ty (0..15)
    v_lshlrev_b32 v5, 4, v5        # ty*16 (bytes into sa, 0..240)
    v_and_b32 v6, 15, v0           # tx (0..15)
    v_lshlrev_b32 v6, 4, v6        # tx*16 (bytes into sb, 0..240)
    s_waitcnt lgkmcnt(0)
    # Buffer descriptors
    s_mov_b64 s[24:25], s[12:13]
    s_mov_b64 s[28:29], s[14:15]
    s_mov_b64 s[32:33], s[16:17]
    s_lshl_b32 s2, s20, 2          # stride_A = k * 4
    s_lshl_b32 s3, s19, 2          # stride_B = stride_C = n * 4
    s_mul_i32 s26, s18, s2
    s_mul_i32 s30, s20, s3
    s_mul_i32 s34, s18, s3
    s_mov_b32 s27, 0x27000
    s_mov_b32 s31, s27
    s_mov_b32 s35, s27
    s_lshl_b32 s37, s3, 3          # 8 * stride_B (second half of B)
    # Global byte offsets: 1 float4 of A + 2 float4s of B per thread
    v_mul_lo_u32 v1, s2, v1
    v_mul_lo_u32 v2, s3, v2
    v_lshlrev_b32 v8, 4, v3        # a_col4 * 16
    v_and_b32 v9, 511, v4          # (v0 & 31) * 16
    v_add_u32 v1, vcc, v8, v1
    v_add_u32 v2, vcc, s1, v2
    v_add_u32 v2, vcc, v9, v2
    buffer_load_dwordx4 v[8:11], v1, s[24:27], 0 offen
    buffer_load_dwordx4 v[12:15], v2, s[28:31], 0 offen
    buffer_load_dwordx4 v[16:19], v2, s[28:31], s37 offen
    # Stride & C store address
    s_lshl_b32 s4, s3, 4           # 16 * stride_B
    s_mul_i32 s5, s0, s3
    s_add_u32 s5, s5, s1
    v_mul_lo_u32 v7, s19, v5       # (ty*4) * stride_C
    v_add_u32 v7, vcc, s5, v7
    v_add_u32 v7, vcc, v7, v6      # + tx*16
    # SA write address: a_col4 * 1088 + a_row * 4 (stride 272 B/slice)
    v_mul_u32_u24 v3, 1088, v3
    v_lshrrev_b32 v20, 2, v0
    v_lshlrev_b32 v20, 2, v20
    v_add_u32 v3, vcc, v20, v3
    .if DB
        s_mov_b32 s21, 0
    .endif
    # Zero 32 accumulators (v20..v51)
    .set acc,20
    .rept 32
        v_mov_b32 v[acc], 0
        .set acc,acc+1
    .endr
.if DB==0
loop:
    s_waitcnt vmcnt(0)
    s_barrier
.else
    s_waitcnt vmcnt(0)
.endif
    ds_write2_b32 v3, v8, v10 offset0:0 offset1:136
    ds_write2_b32 v3, v9, v11 offset0:68 offset1:204
    ds_write_b128 v4, v[12:15] offset:4352
    ds_write_b128 v4, v[16:19] offset:8448
.if DB
loop:
.endif
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_sub_u32 s20, s20, 16
    s_cmp_eq_u32 s20, 0
    s_cbranch_scc1 compute
    .if DB
        s_xor_b32 s21, s21, 1
        s_cmp_eq_u32 s21, 1
        s_cbranch_scc0 wsub
        v_add_u32 v3, vcc, 12544, v3
        v_add_u32 v4, vcc, 12544, v4
        s_branch wdone
wsub:
        v_subrev_u32 v3, vcc, 12544, v3
        v_subrev_u32 v4, vcc, 12544, v4
wdone:
    .endif
    v_add_u32 v1, vcc, 64, v1
    v_add_u32 v2, vcc, s4, v2
    buffer_load_dwordx4 v[8:11], v1, s[24:27], 0 offen
    buffer_load_dwordx4 v[12:15], v2, s[28:31], 0 offen
    buffer_load_dwordx4 v[16:19], v2, s[28:31], s37 offen
compute:
    # Ping-pong LDS reads in v52..v63 and v64..v75 (TOTAL 76 VGPRs <= 84 => 3 WGs/CU!)
    ds_read_b128 v[52:55], v5
    ds_read_b128 v[56:59], v6 offset:4352
    ds_read_b128 v[60:63], v6 offset:4608
    .set q,0
    .rept 16
        .set cur,52+(q%2)*12
        .set nxt,52+((q+1)%2)*12
        .if q<15
            ds_read_b128 v[nxt:nxt+3], v5 offset:(q+1)*272
            ds_read_b128 v[nxt+4:nxt+7], v6 offset:4352+(q+1)*512
            ds_read_b128 v[nxt+8:nxt+11], v6 offset:4608+(q+1)*512
            s_waitcnt lgkmcnt(3)
        .else
            s_waitcnt lgkmcnt(0)
        .endif
        .set r,0
        .rept 4
            .if (DB==1) && (q==15) && (r==2)
                s_cmp_eq_u32 s20, 0
                s_cbranch_scc1 skipw
                s_waitcnt vmcnt(0)
                ds_write2_b32 v3, v8, v10 offset0:0 offset1:136
                ds_write2_b32 v3, v9, v11 offset0:68 offset1:204
                ds_write_b128 v4, v[12:15] offset:4352
                ds_write_b128 v4, v[16:19] offset:8448
                s_cmp_eq_u32 s21, 1
                s_cbranch_scc0 rsub
                v_add_u32 v5, vcc, 12544, v5
                v_add_u32 v6, vcc, 12544, v6
                s_branch skipw
rsub:
                v_subrev_u32 v5, vcc, 12544, v5
                v_subrev_u32 v6, vcc, 12544, v6
skipw:
            .endif
            .set col,0
            .rept 8
                v_mac_f32 v[20+8*r+col], v[cur+r], v[cur+4+col]
                .set col,col+1
            .endr
            .set r,r+1
        .endr
        .set q,q+1
    .endr
    s_cmp_lg_u32 s20, 0
    s_cbranch_scc1 loop
    # Store 4 contiguous rows, 2 float4s per row (+0 and +256 bytes)
    .set r,0
    .rept 4
        buffer_store_dwordx4 v[20+r*8:23+r*8], v7, s[32:35], 0 offen
        buffer_store_dwordx4 v[24+r*8:27+r*8], v7, s[32:35], 0 offen offset:256
        .if r<3
            v_add_u32 v7, vcc, s3, v7
        .endif
        .set r,r+1
    .endr
    s_endpgm
