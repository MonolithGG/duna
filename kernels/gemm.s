# Duna GCN 1.2, SGEMM NN row-major. Host enforces M,N multiples of 128 and K of BK (8 or 16).
# 4 waves, 256 threads. Each computes an 8x8 outer product per step.
.amdcl2
.gpu Ellesmere
.64bit
.arch_minor 0
.arch_stepping 4
.driver_version 203603
.kernel gemm
.config
    .dims xy,x
    .localsize 1024*BK*(1+DB)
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
    s_mov_b32 m0, 1024*BK*(1+DB)
    s_lshl_b32 s0, s9, 7
    s_lshl_b32 s1, s8, 9
    v_lshrrev_b32 v1, BK/8, v0
    v_add_u32 v1, vcc, s0, v1
    v_lshrrev_b32 v2, 5, v0
    v_and_b32 v3, BK/4-1, v0
    v_lshlrev_b32 v4, 4, v0
    v_lshrrev_b32 v5, 4, v0
    v_lshlrev_b32 v5, 4, v5
    v_and_b32 v6, 15, v0
    v_lshlrev_b32 v6, 4, v6
    s_waitcnt lgkmcnt(0)
    # Raw buffer descriptors with bounds in bytes.
    s_mov_b64 s[24:25], s[12:13]
    s_mov_b64 s[28:29], s[14:15]
    s_mov_b64 s[32:33], s[16:17]
    s_lshl_b32 s2, s20, 2
    s_lshl_b32 s3, s19, 2
    s_mul_i32 s26, s18, s2
    s_mul_i32 s30, s20, s3
    s_mul_i32 s34, s18, s3
    s_mov_b32 s27, 0x27000
    s_mov_b32 s31, s27
    s_mov_b32 s35, s27
    s_lshl_b32 s36, s2, 6
    s_lshl_b32 s37, s3, 3
    # A[M, K] and B[K, N] each supply BK/8 float4s per thread per tile.
    v_mul_lo_u32 v1, s2, v1
    v_mul_lo_u32 v2, s3, v2
    v_lshlrev_b32 v8, 4, v3
    v_and_b32 v9, 511, v4
    v_add_u32 v1, vcc, v8, v1
    v_add_u32 v2, vcc, s1, v2
    v_add_u32 v2, vcc, v9, v2
    buffer_load_dwordx4 v[8:11], v1, s[24:27], 0 offen
    buffer_load_dwordx4 v[12:15], v2, s[28:31], 0 offen
    .if BK==16
        buffer_load_dwordx4 v[16:19], v1, s[24:27], s36 offen
        buffer_load_dwordx4 v[20:23], v2, s[28:31], s37 offen
    .endif
    s_mul_i32 s4, s3, BK
    s_mul_i32 s5, s0, s3
    s_add_u32 s5, s5, s1
    v_mul_lo_u32 v7, s19, v5
    v_add_u32 v7, vcc, s5, v7
    v_add_u32 v7, vcc, v7, v6
    v_lshlrev_b32 v3, 11, v3
    v_lshrrev_b32 v24, BK/8, v0
    v_lshlrev_b32 v24, 2, v24
    v_add_u32 v3, vcc, v24, v3
    .set acc,32
    .rept 64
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
    ds_write2st64_b32 v3, v8, v9 offset1:2
    ds_write2st64_b32 v3, v10, v11 offset0:4 offset1:6
    ds_write_b128 v4, v[12:15] offset:BK*512
    .if BK==16
        ds_write2st64_b32 v3, v16, v17 offset0:1 offset1:3
        ds_write2st64_b32 v3, v18, v19 offset0:5 offset1:7
        ds_write_b128 v4, v[20:23] offset:BK*512+4096
    .endif
.if DB
loop:
.endif
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_sub_u32 s20, s20, BK
    s_cmp_eq_u32 s20, 0
    s_cbranch_scc1 compute
    .if DB
        v_xor_b32 v3, 1024*BK, v3
        v_xor_b32 v4, 1024*BK, v4
    .endif
    # Fetch next K tile concurrently with arithmetic on this one.
    v_add_u32 v1, vcc, BK*4, v1
    v_add_u32 v2, vcc, s4, v2
    buffer_load_dwordx4 v[8:11], v1, s[24:27], 0 offen
    buffer_load_dwordx4 v[12:15], v2, s[28:31], 0 offen
    .if BK==16
        buffer_load_dwordx4 v[16:19], v1, s[24:27], s36 offen
        buffer_load_dwordx4 v[20:23], v2, s[28:31], s37 offen
    .endif
compute:
    # Ping-pong LDS reads between v96..111 and v112..127.
    ds_read_b128 v[96:99], v5
    ds_read_b128 v[100:103], v5 offset:256
    ds_read_b128 v[104:107], v6 offset:BK*512
    ds_read_b128 v[108:111], v6 offset:BK*512+256
    .set q,0
    .rept BK
        .set cur,96+(q%2)*16
        .set nxt,96+((q+1)%2)*16
        .if q<BK-1
            ds_read_b128 v[nxt:nxt+3], v5 offset:(q+1)*512
            ds_read_b128 v[nxt+4:nxt+7], v5 offset:(q+1)*512+256
            ds_read_b128 v[nxt+8:nxt+11], v6 offset:(q+1)*512+BK*512
            ds_read_b128 v[nxt+12:nxt+15], v6 offset:(q+1)*512+BK*512+256
            s_waitcnt lgkmcnt(4)
        .else
            s_waitcnt lgkmcnt(0)
            .if DB
                s_cmp_eq_u32 s20, 0
                s_cbranch_scc1 finish
                s_waitcnt vmcnt(0)
                ds_write2st64_b32 v3, v8, v9 offset1:2
                ds_write2st64_b32 v3, v10, v11 offset0:4 offset1:6
                ds_write_b128 v4, v[12:15] offset:BK*512
                .if BK==16
                    ds_write2st64_b32 v3, v16, v17 offset0:1 offset1:3
                    ds_write2st64_b32 v3, v18, v19 offset0:5 offset1:7
                    ds_write_b128 v4, v[20:23] offset:BK*512+4096
                .endif
                v_xor_b32 v5, 1024*BK, v5
                v_xor_b32 v6, 1024*BK, v6
finish:
            .endif
        .endif
        .set r,0
        .rept 8
            .set col,0
            .rept 8
                v_mac_f32 v[32+8*r+col], v[cur+r], v[cur+8+col]
                .set col,col+1
            .endr
            .set r,r+1
        .endr
        .set q,q+1
    .endr
    s_cmp_lg_u32 s20, 0
    s_cbranch_scc1 loop
    # Four contiguous rows, then four rows at +64. Columns follow the same pattern.
    s_mul_i32 s4, 61, s3
    .set r,0
    .rept 8
        buffer_store_dwordx4 v[32+r*8:35+r*8], v7, s[32:35], 0 offen
        buffer_store_dwordx4 v[36+r*8:39+r*8], v7, s[32:35], 0 offen offset:256
        .if r==3
            v_add_u32 v7, vcc, s4, v7
        .else
            v_add_u32 v7, vcc, s3, v7
        .endif
        .set r,r+1
    .endr
    s_endpgm
