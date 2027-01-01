# Duna: z = alpha*x + y. AMD OpenCL 2 binary ABI, Polaris GCN 1.2.
# Host rounds all allocations to 16 bytes. The final float4 may use this padding.
.amdcl2
.gpu Ellesmere
.64bit
.arch_minor 0
.arch_stepping 4
.driver_version 203603
.kernel axpy
.config
    .dims x
    .floatmode 0xc0
    .dx10clamp
    .ieeemode
    .useargs
    .usesetup
    .setupargs
    .arg x,float*,global
    .arg y,float*,global
    .arg z,float*,global
    .arg alpha,float
    .arg count,uint
.text
    # s[6:7] kernarg pointer, s8 workgroup ID, v0 local ID.
    s_load_dwordx8 s[12:19], s[6:7], 0x30
    s_lshl_b32 s0, s8, WG_LOG
    v_add_u32 v0, vcc, s0, v0
    .if LANES==1
        s_waitcnt lgkmcnt(0)
        v_cmpx_gt_u32 vcc, s19, v0
        s_cbranch_execz done
        v_lshlrev_b32 v0, 2, v0
        s_lshl_b32 s1, s19, 2
        s_mov_b64 s[20:21], s[12:13]
        s_mov_b64 s[24:25], s[14:15]
        s_mov_b64 s[28:29], s[16:17]
        s_mov_b32 s22, s1
        s_mov_b32 s26, s1
        s_mov_b32 s30, s1
        s_mov_b32 s23, 0x27000
        s_mov_b32 s27, s23
        s_mov_b32 s31, s23
        buffer_load_dword v1, v0, s[20:23], 0 offen
        buffer_load_dword v2, v0, s[24:27], 0 offen
        s_waitcnt vmcnt(0)
        v_mac_f32 v2, s18, v1
        buffer_store_dword v2, v0, s[28:31], 0 offen
    .else
    v_lshlrev_b32 v1, 2, v0
    s_waitcnt lgkmcnt(0)
    v_cmpx_gt_u32 vcc, s19, v1
    s_cbranch_execz done
    v_lshlrev_b32 v0, 2, v1
    v_mov_b32 v3, s13
    v_mov_b32 v5, s15
    v_mov_b32 v7, s17
    v_add_u32 v2, vcc, s12, v0
    v_addc_u32 v3, vcc, 0, v3, vcc
    v_add_u32 v4, vcc, s14, v0
    v_addc_u32 v5, vcc, 0, v5, vcc
    flat_load_dwordx4 v[8:11], v[2:3]
    flat_load_dwordx4 v[12:15], v[4:5]
    v_add_u32 v6, vcc, s16, v0
    v_addc_u32 v7, vcc, 0, v7, vcc
    s_waitcnt vmcnt(0) & lgkmcnt(0)
    v_mac_f32 v12, s18, v8
    v_mac_f32 v13, s18, v9
    v_mac_f32 v14, s18, v10
    v_mac_f32 v15, s18, v11
    flat_store_dwordx4 v[6:7], v[12:15]
    .endif
done:
    s_endpgm

