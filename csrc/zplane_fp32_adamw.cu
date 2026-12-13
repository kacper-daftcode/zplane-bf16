// zplane_fp32_adamw.cu — Production-Grade Zero-Plane 24+8 / 28+4 FP32 FusedAdamW Optimizer Step
//
// Works on BOTH SM120 (RTX PRO 6000 GDDR7) AND B300 (sm_103a HBM3e) because FusedAdamW is purely
// register-direct elementwise (zero SMEM staging, zero fence.proxy.async overhead!).
//
// Two bit-exact, zero-VRAM-overhead FP32 Zero-Plane formats (proven bijective across all 2^32 bit patterns):
//   1. Zero-Plane 24+8 (ideal for non-negative AdamW second moment `v`):
//        u_sh = u + (bias_v << 23)        (bias_v in {0, 1}, modular 32-bit add)
//        lo16 = u_sh & 0xFFFF             (uncompressed, 2 B/elem)
//        mid8 = (u_sh >> 16) & 0xFF       (uncompressed, 1 B/elem)
//        hi8  = (u_sh >> 24) ^ mode_v     (COMP_GENERIC=1, 1 B/elem -> 25% of FP32 hits Tier-0 Zero-Clear!)
//
//   2. Zero-Plane 28+4 (ideal for signed FP32 `param p` and first moment `m`):
//        sign   = u >> 31
//        mag_sh = ((u & 0x7FFFFFFF) + (bias << 23)) & 0x7FFFFFFF   (bias in 0..15)
//        lo16   = mag_sh & 0xFFFF                                   (uncompressed, 2 B/elem)
//        mid8   = (mag_sh >> 16) & 0xFF                             (uncompressed, 1 B/elem)
//        smid4  = (sign << 3) | ((mag_sh >> 24) & 0x7)              (uncompressed, 0.5 B/elem)
//        hi4    = ((mag_sh >> 27) & 0xF) ^ mode                     (COMP_GENERIC=1, 0.5 B/elem -> 16-exp band = 65,536x range!)
//
// Every coalesced store to COMP_GENERIC=1 writes >= 256-512 B/warp directly via GPU SM L2-ROP,
// maintaining hardware compression dynamically across every optimizer step with 0 bit diffs vs FP32 AdamW!
//
// Cache-policy note (Notes #014/#021): all 128-bit (.v4) and 64-bit (.v2) loads use
// ld.global.ca.L2::256B rather than ld.global.L1::evict_first.L2::256B because ptxas 13.2/13.3
// silently drops .ENL2 on .v4/.v2 with L1::evict_first (emitting LDG.E.EF.{128,64}, which
// confines L2 fills to a 1/16-way .EF partition and defeats L2 retention / read-modify-write reuse).
//
// RD7 #027 Dual B300 NV-HBI & UDP Addressing Notes:
//   - All streaming/optimizer kernels hoist CTA-uniform base pointers & strides onto UDP
//     (UIMAD/UIADD3/UR) while keeping vector lane offsets minimal (<= 255).
//   - On B300 (sm_103a, 76+72 dual-die), cross-die STG writes pay +39.78 pJ/B dyn (+99.01 W,
//     1.72x BW drop). Opt into fused_adamw_zplane_{v,pmv}_die_local_kernel (or set
//     ZPLANE_B300_DIE_LOCAL_WRITES=1) with ATOMG.ADD-calibrated DieWritePartition from
//     zplane_vmm.cuh to keep dirty STG writes home-die local.
//
// License: MIT (see LICENSE)

#include "zplane_vmm.cuh"
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace zplane {

// ============================================================================
// Calibration helpers for FP32 Zero-Plane 24+8 (v) and 28+4 (p, m)
// ============================================================================
struct Fp32Calib24_8 {
    uint32_t bias = 0;   // in {0, 1} -> shift = bias << 23
    uint32_t mode = 0;   // dominant byte 3 in [0..255]
    double elem_zero_pct = 0.0;
    double line128_zero_pct = 0.0;

    uint32_t bias_sh() const { return bias << 23; }
    uint32_t mode32() const { return mode | (mode << 8) | (mode << 16) | (mode << 24); }
};

struct Fp32Calib28_4 {
    uint32_t bias = 0;   // in [0..15] -> shift = bias << 23
    uint32_t mode = 7;   // dominant top 4-bit nibble of mag_sh[30:27]
    double elem_zero_pct = 0.0;
    double line128_zero_pct = 0.0;

    uint32_t bias_sh() const { return bias << 23; }
    uint32_t mode32() const {
        uint32_t b = mode | (mode << 4);
        return b | (b << 8) | (b << 16) | (b << 24);
    }
};

inline Fp32Calib24_8 calibrate_fp32_24_8(const uint32_t* data, size_t n_elem) {
    size_t sample_n = std::min(n_elem, static_cast<size_t>(4194304));
    sample_n = (sample_n / 128) * 128;
    if (sample_n == 0) return {};

    Fp32Calib24_8 best = {0, 0, 0.0, -1.0};
    for (uint32_t b = 0; b < 2; ++b) {
        uint32_t bsh = b << 23;
        uint32_t hist[256] = {};
        for (size_t i = 0; i < sample_n; i += 4) hist[(data[i] + bsh) >> 24]++;
        uint32_t best_m = 0;
        for (uint32_t m = 1; m < 256; ++m) if (hist[m] > hist[best_m]) best_m = m;
        // 128B line of hi8 = 128 FP32 elements
        size_t lines = sample_n / 128, zlines = 0, zelems = 0;
        for (size_t l = 0; l < lines; ++l) {
            bool ok = true;
            for (size_t j = 0; j < 128; ++j) {
                if (((data[l * 128 + j] + bsh) >> 24) == best_m) zelems++;
                else ok = false;
            }
            if (ok) zlines++;
        }
        double lp = 100.0 * static_cast<double>(zlines) / static_cast<double>(lines);
        if (lp > best.line128_zero_pct) {
            best = {b, best_m, 100.0 * static_cast<double>(zelems) / static_cast<double>(lines * 128), lp};
        }
    }
    return best;
}

inline Fp32Calib28_4 calibrate_fp32_28_4(const uint32_t* data, size_t n_elem) {
    size_t sample_n = std::min(n_elem, static_cast<size_t>(4194304));
    sample_n = (sample_n / 256) * 256;
    if (sample_n == 0) return {};

    Fp32Calib28_4 best = {0, 7, 0.0, -1.0};
    for (uint32_t b = 0; b < 16; ++b) {
        uint32_t bsh = b << 23;
        uint32_t hist[16] = {};
        for (size_t i = 0; i < sample_n; i += 4) {
            uint32_t ms = ((data[i] & 0x7FFFFFFFu) + bsh) & 0x7FFFFFFFu;
            hist[(ms >> 27) & 15u]++;
        }
        uint32_t best_m = 0;
        for (uint32_t m = 1; m < 16; ++m) if (hist[m] > hist[best_m]) best_m = m;
        // 128B line of hi4 = 256 FP32 elements
        size_t lines = sample_n / 256, zlines = 0, zelems = 0;
        for (size_t l = 0; l < lines; ++l) {
            bool ok = true;
            for (size_t j = 0; j < 256; ++j) {
                uint32_t ms = ((data[l * 256 + j] & 0x7FFFFFFFu) + bsh) & 0x7FFFFFFFu;
                if (((ms >> 27) & 15u) == best_m) zelems++;
                else ok = false;
            }
            if (ok) zlines++;
        }
        double lp = 100.0 * static_cast<double>(zlines) / static_cast<double>(lines);
        if (lp > best.line128_zero_pct) {
            best = {b, best_m, 100.0 * static_cast<double>(zelems) / static_cast<double>(lines * 256), lp};
        }
    }
    return best;
}

// ============================================================================
// GPU Pack / Unpack kernels (coalesced L2-ROP writers)
// ============================================================================
__device__ __forceinline__ void pack4_fp32_24_8(const uint32_t u[4], uint32_t bias_sh, uint32_t mode32,
                                                uint32_t& lo0, uint32_t& lo1, uint32_t& mid, uint32_t& hi) {
    uint32_t s0 = u[0] + bias_sh, s1 = u[1] + bias_sh, s2 = u[2] + bias_sh, s3 = u[3] + bias_sh;
    lo0 = (s0 & 0xFFFFu) | ((s1 & 0xFFFFu) << 16);
    lo1 = (s2 & 0xFFFFu) | ((s3 & 0xFFFFu) << 16);
    mid = ((s0 >> 16) & 0xFFu) | (((s1 >> 16) & 0xFFu) << 8) |
          (((s2 >> 16) & 0xFFu) << 16) | (((s3 >> 16) & 0xFFu) << 24);
    uint32_t h = (s0 >> 24) | ((s1 >> 24) << 8) | ((s2 >> 24) << 16) | ((s3 >> 24) << 24);
    hi = h ^ mode32;
}

__device__ __forceinline__ void unpack4_fp32_24_8(uint32_t lo0, uint32_t lo1, uint32_t mid, uint32_t hi,
                                                  uint32_t bias_sh, uint32_t mode32, uint32_t u[4]) {
    uint32_t h = hi ^ mode32;
    u[0] = ((lo0 & 0xFFFFu) | ((mid & 0xFFu) << 16) | ((h & 0xFFu) << 24)) - bias_sh;
    u[1] = ((lo0 >> 16)     | (((mid >> 8) & 0xFFu) << 16) | (((h >> 8) & 0xFFu) << 24)) - bias_sh;
    u[2] = ((lo1 & 0xFFFFu) | (((mid >> 16) & 0xFFu) << 16) | (((h >> 16) & 0xFFu) << 24)) - bias_sh;
    u[3] = ((lo1 >> 16)     | ((mid >> 24) << 16) | ((h >> 24) << 24)) - bias_sh;
}

__device__ __forceinline__ void pack8_fp32_28_4(const uint32_t u[8], uint32_t bias_sh, uint32_t mode32,
                                                uint32_t lo[4], uint32_t mid[2], uint32_t& smid4, uint32_t& hi4) {
    uint32_t sm = 0, hi = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t sign = u[i] >> 31;
        uint32_t ms = ((u[i] & 0x7FFFFFFFu) + bias_sh) & 0x7FFFFFFFu;
        if ((i & 1) == 0) lo[i >> 1] = (ms & 0xFFFFu);
        else              lo[i >> 1] |= ((ms & 0xFFFFu) << 16);
        uint32_t m8 = (ms >> 16) & 0xFFu;
        if (i < 4) { if (i == 0) mid[0] = m8; else mid[0] |= (m8 << (i * 8)); }
        else       { if (i == 4) mid[1] = m8; else mid[1] |= (m8 << ((i - 4) * 8)); }
        uint32_t nib_s = (sign << 3) | ((ms >> 24) & 7u);
        uint32_t nib_h = (ms >> 27) & 15u;
        sm |= (nib_s << (i * 4));
        hi |= (nib_h << (i * 4));
    }
    smid4 = sm;
    hi4 = hi ^ mode32;
}

__device__ __forceinline__ void unpack8_fp32_28_4(const uint32_t lo[4], const uint32_t mid[2],
                                                  uint32_t smid4, uint32_t hi4,
                                                  uint32_t bias_sh, uint32_t mode32, uint32_t u[8]) {
    uint32_t hi = hi4 ^ mode32;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t l16 = (i & 1) ? (lo[i >> 1] >> 16) : (lo[i >> 1] & 0xFFFFu);
        uint32_t m8  = ((i < 4 ? mid[0] : mid[1]) >> ((i & 3) * 8)) & 0xFFu;
        uint32_t sn  = (smid4 >> (i * 4)) & 15u;
        uint32_t hn  = (hi >> (i * 4)) & 15u;
        uint32_t ms  = (hn << 27) | ((sn & 7u) << 24) | (m8 << 16) | l16;
        uint32_t mag = (ms - bias_sh) & 0x7FFFFFFFu;
        u[i] = ((sn & 8u) << 28) | mag;
    }
}

__global__ void pack_fp32_24_8_kernel(const uint32_t* __restrict__ src,
                                      uint32_t* __restrict__ lo16,
                                      uint32_t* __restrict__ mid8,
                                      uint32_t* __restrict__ hi8,
                                      size_t n_groups16,
                                      uint32_t bias_sh, uint32_t mode32) {
    const size_t st   = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint32_t tx = threadIdx.x;
    const size_t tx16 = static_cast<size_t>(tx) << 4;
    const size_t tx8  = static_cast<size_t>(tx) << 3;
    const size_t tx4  = static_cast<size_t>(tx) << 2;
    for (size_t base = static_cast<size_t>(blockIdx.x) * blockDim.x; base < n_groups16; base += st) {
        if (base + tx >= n_groups16) break;
        const uint32_t* sb = src  + (base << 4); // CTA-uniform -> UDP
        uint32_t*       lb = lo16 + (base << 3);
        uint32_t*       mb = mid8 + (base << 2);
        uint32_t*       hb = hi8  + (base << 2);
        uint32_t l[8], m[4], h[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint4 v = reinterpret_cast<const uint4*>(sb + tx16)[q];
            uint32_t u[4] = {v.x, v.y, v.z, v.w};
            pack4_fp32_24_8(u, bias_sh, mode32, l[q * 2], l[q * 2 + 1], m[q], h[q]);
        }
        uint4* lp = reinterpret_cast<uint4*>(lb + tx8);
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(lp),      "r"(l[0]), "r"(l[1]), "r"(l[2]), "r"(l[3]));
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(lp + 1),  "r"(l[4]), "r"(l[5]), "r"(l[6]), "r"(l[7]));
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(mb + tx4), "r"(m[0]), "r"(m[1]), "r"(m[2]), "r"(m[3]));
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(hb + tx4), "r"(h[0]), "r"(h[1]), "r"(h[2]), "r"(h[3]));
    }
}

__global__ void pack_fp32_28_4_kernel(const uint32_t* __restrict__ src,
                                      uint32_t* __restrict__ lo16,
                                      uint32_t* __restrict__ mid8,
                                      uint32_t* __restrict__ smid4,
                                      uint32_t* __restrict__ hi4,
                                      size_t n_groups16,
                                      uint32_t bias_sh, uint32_t mode32) {
    const size_t st   = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint32_t tx = threadIdx.x;
    const size_t tx16 = static_cast<size_t>(tx) << 4;
    const size_t tx8  = static_cast<size_t>(tx) << 3;
    const size_t tx4  = static_cast<size_t>(tx) << 2;
    const size_t tx2  = static_cast<size_t>(tx) << 1;
    for (size_t base = static_cast<size_t>(blockIdx.x) * blockDim.x; base < n_groups16; base += st) {
        if (base + tx >= n_groups16) break;
        const uint32_t* sb  = src   + (base << 4); // CTA-uniform -> UDP
        uint32_t*       lb  = lo16  + (base << 3);
        uint32_t*       mb  = mid8  + (base << 2);
        uint32_t*       smb = smid4 + (base << 1);
        uint32_t*       hb  = hi4   + (base << 1);
        uint32_t l[8], m[4], sm[2], h[2];
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint4 v0 = reinterpret_cast<const uint4*>(sb + tx16)[half * 2 + 0];
            uint4 v1 = reinterpret_cast<const uint4*>(sb + tx16)[half * 2 + 1];
            uint32_t u[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
            pack8_fp32_28_4(u, bias_sh, mode32, &l[half * 4], &m[half * 2], sm[half], h[half]);
        }
        uint4* lp = reinterpret_cast<uint4*>(lb + tx8);
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(lp),       "r"(l[0]), "r"(l[1]), "r"(l[2]), "r"(l[3]));
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(lp + 1),   "r"(l[4]), "r"(l[5]), "r"(l[6]), "r"(l[7]));
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(mb + tx4), "r"(m[0]), "r"(m[1]), "r"(m[2]), "r"(m[3]));
        asm volatile("st.global.v2.b32 [%0], {%1,%2};"       :: "l"(smb + tx2), "r"(sm[0]), "r"(sm[1]));
        asm volatile("st.global.v2.b32 [%0], {%1,%2};"       :: "l"(hb + tx2),  "r"(h[0]),  "r"(h[1]));
    }
}

__global__ void unpack_fp32_24_8_kernel(const uint32_t* __restrict__ lo16,
                                        const uint32_t* __restrict__ mid8,
                                        const uint32_t* __restrict__ hi8,
                                        uint32_t* __restrict__ dst,
                                        size_t n_groups16,
                                        uint32_t bias_sh, uint32_t mode32) {
    const size_t st   = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint32_t tx = threadIdx.x;
    const size_t tx16 = static_cast<size_t>(tx) << 4;
    const size_t tx8  = static_cast<size_t>(tx) << 3;
    const size_t tx4  = static_cast<size_t>(tx) << 2;
    for (size_t base = static_cast<size_t>(blockIdx.x) * blockDim.x; base < n_groups16; base += st) {
        if (base + tx >= n_groups16) break;
        const uint32_t* lb = lo16 + (base << 3); // CTA-uniform -> UDP
        const uint32_t* mb = mid8 + (base << 2);
        const uint32_t* hb = hi8  + (base << 2);
        uint32_t*       db = dst  + (base << 4);
        const uint32_t* lp = lb + tx8;
        uint32_t l[8], m[4], h[4];
        asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(l[0]),"=r"(l[1]),"=r"(l[2]),"=r"(l[3]) : "l"(lp));
        asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(l[4]),"=r"(l[5]),"=r"(l[6]),"=r"(l[7]) : "l"(lp + 4));
        asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(m[0]),"=r"(m[1]),"=r"(m[2]),"=r"(m[3]) : "l"(mb + tx4));
        asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(h[0]),"=r"(h[1]),"=r"(h[2]),"=r"(h[3]) : "l"(hb + tx4));
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t u[4];
            unpack4_fp32_24_8(l[q * 2], l[q * 2 + 1], m[q], h[q], bias_sh, mode32, u);
            reinterpret_cast<uint4*>(db + tx16)[q] = make_uint4(u[0], u[1], u[2], u[3]);
        }
    }
}

__global__ void unpack_fp32_28_4_kernel(const uint32_t* __restrict__ lo16,
                                        const uint32_t* __restrict__ mid8,
                                        const uint32_t* __restrict__ smid4,
                                        const uint32_t* __restrict__ hi4,
                                        uint32_t* __restrict__ dst,
                                        size_t n_groups16,
                                        uint32_t bias_sh, uint32_t mode32) {
    const size_t st   = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint32_t tx = threadIdx.x;
    const size_t tx16 = static_cast<size_t>(tx) << 4;
    const size_t tx8  = static_cast<size_t>(tx) << 3;
    const size_t tx4  = static_cast<size_t>(tx) << 2;
    const size_t tx2  = static_cast<size_t>(tx) << 1;
    for (size_t base = static_cast<size_t>(blockIdx.x) * blockDim.x; base < n_groups16; base += st) {
        if (base + tx >= n_groups16) break;
        const uint32_t* lb  = lo16  + (base << 3); // CTA-uniform -> UDP
        const uint32_t* mb  = mid8  + (base << 2);
        const uint32_t* smb = smid4 + (base << 1);
        const uint32_t* hb  = hi4   + (base << 1);
        uint32_t*       db  = dst   + (base << 4);
        const uint32_t* lp  = lb + tx8;
        uint32_t l[8], m[4], sm[2], h[2];
        asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(l[0]),"=r"(l[1]),"=r"(l[2]),"=r"(l[3]) : "l"(lp));
        asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(l[4]),"=r"(l[5]),"=r"(l[6]),"=r"(l[7]) : "l"(lp + 4));
        asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(m[0]),"=r"(m[1]),"=r"(m[2]),"=r"(m[3]) : "l"(mb + tx4));
        asm volatile("ld.global.ca.L2::256B.v2.b32 {%0,%1}, [%2];"       : "=r"(sm[0]),"=r"(sm[1]) : "l"(smb + tx2));
        asm volatile("ld.global.ca.L2::256B.v2.b32 {%0,%1}, [%2];"       : "=r"(h[0]), "=r"(h[1])  : "l"(hb + tx2));
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint32_t u[8];
            unpack8_fp32_28_4(&l[half * 4], &m[half * 2], sm[half], h[half], bias_sh, mode32, u);
            reinterpret_cast<uint4*>(db + tx16)[half * 2 + 0] = make_uint4(u[0], u[1], u[2], u[3]);
            reinterpret_cast<uint4*>(db + tx16)[half * 2 + 1] = make_uint4(u[4], u[5], u[6], u[7]);
        }
    }
}

// ============================================================================
// Exact scalar FP32 AdamW step (identical IEEE-754 op order in RAW and Zero-Plane!)
// ============================================================================
struct AdamWHyper {
    float lr = 1e-4f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float eps = 1e-8f;
    float weight_decay = 0.01f;
    float inv_bc1 = 1.0f;   // 1 / (1 - beta1^t)
    float inv_bc2 = 1.0f;   // 1 / (1 - beta2^t)
};

__device__ __forceinline__ void adamw_step_scalar(float& p, float& m, float& v, float g, const AdamWHyper& hp) {
    float wd_scale = 1.0f - hp.lr * hp.weight_decay;
    float step_size = hp.lr * hp.inv_bc1;
    p = p * wd_scale;
    m = fmaf(hp.beta1, m, (1.0f - hp.beta1) * g);
    v = fmaf(hp.beta2, v, (1.0f - hp.beta2) * (g * g));
    float denom = sqrtf(v * hp.inv_bc2) + hp.eps;
    p = p - step_size * (m / denom);
}

// ============================================================================
// 1. Standard FP32 FusedAdamW (BF16 grad, FP32 p/m/v) — 26 B/elem logical R+W
//    Uses identical hoisted ld.global.ca.L2::256B.v4 loads + coalesced v4 stores
//    as Zero-Plane kernels so comparison isolates 100% pure hardware compression gain!
// ============================================================================
__global__ void fused_adamw_raw_kernel(float* __restrict__ P,
                                       float* __restrict__ M,
                                       float* __restrict__ V,
                                       const __nv_bfloat16* __restrict__ G,
                                       size_t n_groups16,
                                       AdamWHyper hp) {
    const size_t st   = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint32_t tx = threadIdx.x;
    const size_t tx16 = static_cast<size_t>(tx) << 4;
    for (size_t base = static_cast<size_t>(blockIdx.x) * blockDim.x; base < n_groups16; base += st) {
        if (base + tx >= n_groups16) break;
        const size_t o16         = base << 4; // CTA-uniform -> UDP
        const __nv_bfloat16* gb  = G + o16;
        float*               pb  = P + o16;
        float*               mb  = M + o16;
        float*               vb  = V + o16;
        const __nv_bfloat16* gp  = gb + tx16;
        float*               pp  = pb + tx16;
        float*               mp  = mb + tx16;
        float*               vp  = vb + tx16;

        uint32_t gw[8];
        asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(gw[0]),"=r"(gw[1]),"=r"(gw[2]),"=r"(gw[3]) : "l"(gp));
        asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(gw[4]),"=r"(gw[5]),"=r"(gw[6]),"=r"(gw[7]) : "l"(gp + 8));

        float4 pv[4], mv[4], vv[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            asm volatile("ld.global.ca.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];"
                         : "=f"(pv[q].x),"=f"(pv[q].y),"=f"(pv[q].z),"=f"(pv[q].w) : "l"(pp + q * 4));
            asm volatile("ld.global.ca.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];"
                         : "=f"(mv[q].x),"=f"(mv[q].y),"=f"(mv[q].z),"=f"(mv[q].w) : "l"(mp + q * 4));
            asm volatile("ld.global.ca.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];"
                         : "=f"(vv[q].x),"=f"(vv[q].y),"=f"(vv[q].z),"=f"(vv[q].w) : "l"(vp + q * 4));
        }

        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t g01 = gw[q * 2 + 0], g23 = gw[q * 2 + 1];
            float g0 = __uint_as_float((g01 & 0xFFFFu) << 16);
            float g1 = __uint_as_float(g01 & 0xFFFF0000u);
            float g2 = __uint_as_float((g23 & 0xFFFFu) << 16);
            float g3 = __uint_as_float(g23 & 0xFFFF0000u);

            adamw_step_scalar(pv[q].x, mv[q].x, vv[q].x, g0, hp);
            adamw_step_scalar(pv[q].y, mv[q].y, vv[q].y, g1, hp);
            adamw_step_scalar(pv[q].z, mv[q].z, vv[q].z, g2, hp);
            adamw_step_scalar(pv[q].w, mv[q].w, vv[q].w, g3, hp);
        }

        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};"
                         :: "l"(pp + q * 4), "f"(pv[q].x),"f"(pv[q].y),"f"(pv[q].z),"f"(pv[q].w));
            asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};"
                         :: "l"(mp + q * 4), "f"(mv[q].x),"f"(mv[q].y),"f"(mv[q].z),"f"(mv[q].w));
            asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};"
                         :: "l"(vp + q * 4), "f"(vv[q].x),"f"(vv[q].y),"f"(vv[q].z),"f"(vv[q].w));
        }
    }
}

// ============================================================================
// 2. Zero-Plane 24+8 `v` FusedAdamW (bit-exact vs RAW, v byte-3 in COMP_GENERIC=1)
// ============================================================================
__device__ __forceinline__ void fused_adamw_zplane_v_group(
    float* __restrict__ pb,
    float* __restrict__ mb,
    uint32_t* __restrict__ vlb,
    uint32_t* __restrict__ vmb,
    uint32_t* __restrict__ vhb,
    const __nv_bfloat16* __restrict__ gb,
    size_t tx16, size_t tx8, size_t tx4,
    uint32_t v_bias_sh, uint32_t v_mode32,
    const AdamWHyper& hp) {
    const __nv_bfloat16* gp = gb + tx16;
    float*               pp = pb + tx16;
    float*               mp = mb + tx16;
    uint32_t*            vlp32 = vlb + tx8;
    uint32_t*            vmp32 = vmb + tx4;
    uint32_t*            vhp32 = vhb + tx4;

    uint32_t gw[8];
    asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(gw[0]),"=r"(gw[1]),"=r"(gw[2]),"=r"(gw[3]) : "l"(gp));
    asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(gw[4]),"=r"(gw[5]),"=r"(gw[6]),"=r"(gw[7]) : "l"(gp + 8));

    float4 pv[4], mv[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        asm volatile("ld.global.ca.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(pv[q].x),"=f"(pv[q].y),"=f"(pv[q].z),"=f"(pv[q].w) : "l"(pp + q * 4));
        asm volatile("ld.global.ca.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(mv[q].x),"=f"(mv[q].y),"=f"(mv[q].z),"=f"(mv[q].w) : "l"(mp + q * 4));
    }

    uint32_t vl[8], vm[4], vh[4];
    asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(vl[0]),"=r"(vl[1]),"=r"(vl[2]),"=r"(vl[3]) : "l"(vlp32));
    asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(vl[4]),"=r"(vl[5]),"=r"(vl[6]),"=r"(vl[7]) : "l"(vlp32 + 4));
    asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(vm[0]),"=r"(vm[1]),"=r"(vm[2]),"=r"(vm[3]) : "l"(vmp32));
    asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(vh[0]),"=r"(vh[1]),"=r"(vh[2]),"=r"(vh[3]) : "l"(vhp32));

    uint32_t out_vl[8], out_vm[4], out_vh[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        uint32_t vu[4];
        unpack4_fp32_24_8(vl[q * 2], vl[q * 2 + 1], vm[q], vh[q], v_bias_sh, v_mode32, vu);
        float4 vv = make_float4(__uint_as_float(vu[0]), __uint_as_float(vu[1]),
                                __uint_as_float(vu[2]), __uint_as_float(vu[3]));

        uint32_t g01 = gw[q * 2 + 0], g23 = gw[q * 2 + 1];
        float g0 = __uint_as_float((g01 & 0xFFFFu) << 16);
        float g1 = __uint_as_float(g01 & 0xFFFF0000u);
        float g2 = __uint_as_float((g23 & 0xFFFFu) << 16);
        float g3 = __uint_as_float(g23 & 0xFFFF0000u);

        adamw_step_scalar(pv[q].x, mv[q].x, vv.x, g0, hp);
        adamw_step_scalar(pv[q].y, mv[q].y, vv.y, g1, hp);
        adamw_step_scalar(pv[q].z, mv[q].z, vv.z, g2, hp);
        adamw_step_scalar(pv[q].w, mv[q].w, vv.w, g3, hp);

        uint32_t vu_out[4] = {__float_as_uint(vv.x), __float_as_uint(vv.y),
                              __float_as_uint(vv.z), __float_as_uint(vv.w)};
        pack4_fp32_24_8(vu_out, v_bias_sh, v_mode32, out_vl[q * 2], out_vl[q * 2 + 1], out_vm[q], out_vh[q]);
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};"
                     :: "l"(pp + q * 4), "f"(pv[q].x),"f"(pv[q].y),"f"(pv[q].z),"f"(pv[q].w));
        asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};"
                     :: "l"(mp + q * 4), "f"(mv[q].x),"f"(mv[q].y),"f"(mv[q].z),"f"(mv[q].w));
    }
    uint4* vlp = reinterpret_cast<uint4*>(vlp32);
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(vlp),     "r"(out_vl[0]), "r"(out_vl[1]), "r"(out_vl[2]), "r"(out_vl[3]));
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(vlp + 1), "r"(out_vl[4]), "r"(out_vl[5]), "r"(out_vl[6]), "r"(out_vl[7]));
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(vmp32),   "r"(out_vm[0]), "r"(out_vm[1]), "r"(out_vm[2]), "r"(out_vm[3]));
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(vhp32),   "r"(out_vh[0]), "r"(out_vh[1]), "r"(out_vh[2]), "r"(out_vh[3]));
}

__global__ void fused_adamw_zplane_v_kernel(float* __restrict__ P,
                                            float* __restrict__ M,
                                            uint32_t* __restrict__ V_lo16,
                                            uint32_t* __restrict__ V_mid8,
                                            uint32_t* __restrict__ V_hi8,
                                            const __nv_bfloat16* __restrict__ G,
                                            size_t n_groups16,
                                            uint32_t v_bias_sh, uint32_t v_mode32,
                                            AdamWHyper hp) {
    const size_t st   = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint32_t tx = threadIdx.x;
    const size_t tx16 = static_cast<size_t>(tx) << 4;
    const size_t tx8  = static_cast<size_t>(tx) << 3;
    const size_t tx4  = static_cast<size_t>(tx) << 2;
    for (size_t base = static_cast<size_t>(blockIdx.x) * blockDim.x; base < n_groups16; base += st) {
        if (base + tx >= n_groups16) break;
        const size_t o16 = base << 4; // CTA-uniform -> UDP (UIMAD/UIADD3)
        const size_t o8  = base << 3;
        const size_t o4  = base << 2;
        fused_adamw_zplane_v_group(
            P + o16, M + o16, V_lo16 + o8, V_mid8 + o4, V_hi8 + o4, G + o16,
            tx16, tx8, tx4, v_bias_sh, v_mode32, hp);
    }
}

// Opt-in B300 (sm_103a) dual-die home-die write-partitioned ZP-V kernel (RD7 #027).
__global__ void fused_adamw_zplane_v_die_local_kernel(float* __restrict__ P,
                                                      float* __restrict__ M,
                                                      uint32_t* __restrict__ V_lo16,
                                                      uint32_t* __restrict__ V_mid8,
                                                      uint32_t* __restrict__ V_hi8,
                                                      const __nv_bfloat16* __restrict__ G,
                                                      size_t n_groups16,
                                                      uint32_t v_bias_sh, uint32_t v_mode32,
                                                      AdamWHyper hp,
                                                      DieWritePartitionView part) {
    __shared__ uint32_t s_chunk_id;
    const uint32_t smid   = read_smid();
    const uint32_t my_die = (part.sm_die && smid < part.sm_count) ? (part.sm_die[smid] & 1u) : 0u;
    const uint32_t tx     = threadIdx.x;
    const size_t tx16     = static_cast<size_t>(tx) << 4;
    const size_t tx8      = static_cast<size_t>(tx) << 3;
    const size_t tx4      = static_cast<size_t>(tx) << 2;
    uint32_t cid = 0;
    while (claim_die_local_chunk(part, my_die, &s_chunk_id, &cid)) {
        const uint32_t u_cid = static_cast<uint32_t>(warp_uniform_i32(static_cast<int>(cid)));
        const size_t c_start = static_cast<size_t>(u_cid) * part.chunk_groups;
        const size_t c_end   = (c_start + part.chunk_groups < n_groups16)
                             ? (c_start + part.chunk_groups)
                             : n_groups16;
        for (size_t base = c_start; base < c_end; base += blockDim.x) {
            if (base + tx < c_end) {
                const size_t o16 = base << 4;
                const size_t o8  = base << 3;
                const size_t o4  = base << 2;
                fused_adamw_zplane_v_group(
                    P + o16, M + o16, V_lo16 + o8, V_mid8 + o4, V_hi8 + o4, G + o16,
                    tx16, tx8, tx4, v_bias_sh, v_mode32, hp);
            }
        }
    }
}

// ============================================================================
// 3. Full Zero-Plane FusedAdamW: v (24+8) + m (28+4) + p (28+4) — saves 4 B / 26 B (15.4% DRAM!)
// ============================================================================
__device__ __forceinline__ void fused_adamw_zplane_pmv_group(
    uint32_t* __restrict__ p_lob, uint32_t* __restrict__ p_mdb,
    uint32_t* __restrict__ p_smb, uint32_t* __restrict__ p_hib,
    uint32_t* __restrict__ m_lob, uint32_t* __restrict__ m_mdb,
    uint32_t* __restrict__ m_smb, uint32_t* __restrict__ m_hib,
    uint32_t* __restrict__ v_lob, uint32_t* __restrict__ v_mdb, uint32_t* __restrict__ v_hib,
    const __nv_bfloat16* __restrict__ gb,
    size_t tx16, size_t tx8, size_t tx4, size_t tx2,
    uint32_t p_bias_sh, uint32_t p_mode32,
    uint32_t m_bias_sh, uint32_t m_mode32,
    uint32_t v_bias_sh, uint32_t v_mode32,
    const AdamWHyper& hp) {
    const __nv_bfloat16* gp = gb + tx16;
    uint32_t* p_lo = p_lob + tx8; uint32_t* p_md = p_mdb + tx4;
    uint32_t* p_sm = p_smb + tx2; uint32_t* p_hi = p_hib + tx2;
    uint32_t* m_lo = m_lob + tx8; uint32_t* m_md = m_mdb + tx4;
    uint32_t* m_sm = m_smb + tx2; uint32_t* m_hi = m_hib + tx2;
    uint32_t* v_lo = v_lob + tx8; uint32_t* v_md = v_mdb + tx4; uint32_t* v_hi = v_hib + tx4;

    uint32_t gw[8];
    asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(gw[0]),"=r"(gw[1]),"=r"(gw[2]),"=r"(gw[3]) : "l"(gp));
    asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(gw[4]),"=r"(gw[5]),"=r"(gw[6]),"=r"(gw[7]) : "l"(gp + 8));

    uint32_t pl[8], pm[4], ps[2], ph[2];
    uint32_t ml[8], mm[4], ms[2], mh[2];
    uint32_t vl[8], vm[4], vh[4];

    asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(pl[0]),"=r"(pl[1]),"=r"(pl[2]),"=r"(pl[3]) : "l"(p_lo));
    asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(pl[4]),"=r"(pl[5]),"=r"(pl[6]),"=r"(pl[7]) : "l"(p_lo + 4));
    asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(pm[0]),"=r"(pm[1]),"=r"(pm[2]),"=r"(pm[3]) : "l"(p_md));
    asm volatile("ld.global.ca.L2::256B.v2.b32 {%0,%1}, [%2];"       : "=r"(ps[0]),"=r"(ps[1]) : "l"(p_sm));
    asm volatile("ld.global.ca.L2::256B.v2.b32 {%0,%1}, [%2];"       : "=r"(ph[0]),"=r"(ph[1]) : "l"(p_hi));

    asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(ml[0]),"=r"(ml[1]),"=r"(ml[2]),"=r"(ml[3]) : "l"(m_lo));
    asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(ml[4]),"=r"(ml[5]),"=r"(ml[6]),"=r"(ml[7]) : "l"(m_lo + 4));
    asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(mm[0]),"=r"(mm[1]),"=r"(mm[2]),"=r"(mm[3]) : "l"(m_md));
    asm volatile("ld.global.ca.L2::256B.v2.b32 {%0,%1}, [%2];"       : "=r"(ms[0]),"=r"(ms[1]) : "l"(m_sm));
    asm volatile("ld.global.ca.L2::256B.v2.b32 {%0,%1}, [%2];"       : "=r"(mh[0]),"=r"(mh[1]) : "l"(m_hi));

    asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(vl[0]),"=r"(vl[1]),"=r"(vl[2]),"=r"(vl[3]) : "l"(v_lo));
    asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(vl[4]),"=r"(vl[5]),"=r"(vl[6]),"=r"(vl[7]) : "l"(v_lo + 4));
    asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(vm[0]),"=r"(vm[1]),"=r"(vm[2]),"=r"(vm[3]) : "l"(v_md));
    asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(vh[0]),"=r"(vh[1]),"=r"(vh[2]),"=r"(vh[3]) : "l"(v_hi));

    uint32_t opl[8], opm[4], ops[2], oph[2];
    uint32_t oml[8], omm[4], oms[2], omh[2];
    uint32_t ovl[8], ovm[4], ovh[4];

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        uint32_t pu[8], mu[8], vu[8];
        unpack8_fp32_28_4(&pl[half * 4], &pm[half * 2], ps[half], ph[half], p_bias_sh, p_mode32, pu);
        unpack8_fp32_28_4(&ml[half * 4], &mm[half * 2], ms[half], mh[half], m_bias_sh, m_mode32, mu);
        unpack4_fp32_24_8(vl[half * 4 + 0], vl[half * 4 + 1], vm[half * 2 + 0], vh[half * 2 + 0], v_bias_sh, v_mode32, &vu[0]);
        unpack4_fp32_24_8(vl[half * 4 + 2], vl[half * 4 + 3], vm[half * 2 + 1], vh[half * 2 + 1], v_bias_sh, v_mode32, &vu[4]);

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t gw_k = gw[half * 4 + (k >> 1)];
            float gv = (k & 1) ? __uint_as_float(gw_k & 0xFFFF0000u) : __uint_as_float((gw_k & 0xFFFFu) << 16);
            float pf = __uint_as_float(pu[k]);
            float mf = __uint_as_float(mu[k]);
            float vf = __uint_as_float(vu[k]);
            adamw_step_scalar(pf, mf, vf, gv, hp);
            pu[k] = __float_as_uint(pf);
            mu[k] = __float_as_uint(mf);
            vu[k] = __float_as_uint(vf);
        }
        pack8_fp32_28_4(pu, p_bias_sh, p_mode32, &opl[half * 4], &opm[half * 2], ops[half], oph[half]);
        pack8_fp32_28_4(mu, m_bias_sh, m_mode32, &oml[half * 4], &omm[half * 2], oms[half], omh[half]);
        pack4_fp32_24_8(&vu[0], v_bias_sh, v_mode32, ovl[half * 4 + 0], ovl[half * 4 + 1], ovm[half * 2 + 0], ovh[half * 2 + 0]);
        pack4_fp32_24_8(&vu[4], v_bias_sh, v_mode32, ovl[half * 4 + 2], ovl[half * 4 + 3], ovm[half * 2 + 1], ovh[half * 2 + 1]);
    }

    uint4* plp = reinterpret_cast<uint4*>(p_lo);
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(plp),     "r"(opl[0]), "r"(opl[1]), "r"(opl[2]), "r"(opl[3]));
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(plp + 1), "r"(opl[4]), "r"(opl[5]), "r"(opl[6]), "r"(opl[7]));
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(p_md),    "r"(opm[0]), "r"(opm[1]), "r"(opm[2]), "r"(opm[3]));
    asm volatile("st.global.v2.b32 [%0], {%1,%2};"       :: "l"(p_sm),    "r"(ops[0]), "r"(ops[1]));
    asm volatile("st.global.v2.b32 [%0], {%1,%2};"       :: "l"(p_hi),    "r"(oph[0]), "r"(oph[1]));

    uint4* mlp = reinterpret_cast<uint4*>(m_lo);
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(mlp),     "r"(oml[0]), "r"(oml[1]), "r"(oml[2]), "r"(oml[3]));
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(mlp + 1), "r"(oml[4]), "r"(oml[5]), "r"(oml[6]), "r"(oml[7]));
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(m_md),    "r"(omm[0]), "r"(omm[1]), "r"(omm[2]), "r"(omm[3]));
    asm volatile("st.global.v2.b32 [%0], {%1,%2};"       :: "l"(m_sm),    "r"(oms[0]), "r"(oms[1]));
    asm volatile("st.global.v2.b32 [%0], {%1,%2};"       :: "l"(m_hi),    "r"(omh[0]), "r"(omh[1]));

    uint4* vlp = reinterpret_cast<uint4*>(v_lo);
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(vlp),     "r"(ovl[0]), "r"(ovl[1]), "r"(ovl[2]), "r"(ovl[3]));
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(vlp + 1), "r"(ovl[4]), "r"(ovl[5]), "r"(ovl[6]), "r"(ovl[7]));
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(v_md),    "r"(ovm[0]), "r"(ovm[1]), "r"(ovm[2]), "r"(ovm[3]));
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(v_hi),    "r"(ovh[0]), "r"(ovh[1]), "r"(ovh[2]), "r"(ovh[3]));
}

__global__ void fused_adamw_zplane_pmv_kernel(
    uint32_t* __restrict__ P_lo16, uint32_t* __restrict__ P_mid8, uint32_t* __restrict__ P_smid4, uint32_t* __restrict__ P_hi4,
    uint32_t* __restrict__ M_lo16, uint32_t* __restrict__ M_mid8, uint32_t* __restrict__ M_smid4, uint32_t* __restrict__ M_hi4,
    uint32_t* __restrict__ V_lo16, uint32_t* __restrict__ V_mid8, uint32_t* __restrict__ V_hi8,
    const __nv_bfloat16* __restrict__ G,
    size_t n_groups16,
    uint32_t p_bias_sh, uint32_t p_mode32,
    uint32_t m_bias_sh, uint32_t m_mode32,
    uint32_t v_bias_sh, uint32_t v_mode32,
    AdamWHyper hp) {
    const size_t st   = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint32_t tx = threadIdx.x;
    const size_t tx16 = static_cast<size_t>(tx) << 4;
    const size_t tx8  = static_cast<size_t>(tx) << 3;
    const size_t tx4  = static_cast<size_t>(tx) << 2;
    const size_t tx2  = static_cast<size_t>(tx) << 1;
    for (size_t base = static_cast<size_t>(blockIdx.x) * blockDim.x; base < n_groups16; base += st) {
        if (base + tx >= n_groups16) break;
        const size_t o16 = base << 4; // CTA-uniform -> UDP (UIMAD/UIADD3)
        const size_t o8  = base << 3;
        const size_t o4  = base << 2;
        const size_t o2  = base << 1;
        fused_adamw_zplane_pmv_group(
            P_lo16 + o8, P_mid8 + o4, P_smid4 + o2, P_hi4 + o2,
            M_lo16 + o8, M_mid8 + o4, M_smid4 + o2, M_hi4 + o2,
            V_lo16 + o8, V_mid8 + o4, V_hi8 + o4,
            G + o16, tx16, tx8, tx4, tx2,
            p_bias_sh, p_mode32, m_bias_sh, m_mode32, v_bias_sh, v_mode32, hp);
    }
}

// Opt-in B300 (sm_103a) dual-die home-die write-partitioned ZP-PMV kernel (RD7 #027).
__global__ void fused_adamw_zplane_pmv_die_local_kernel(
    uint32_t* __restrict__ P_lo16, uint32_t* __restrict__ P_mid8, uint32_t* __restrict__ P_smid4, uint32_t* __restrict__ P_hi4,
    uint32_t* __restrict__ M_lo16, uint32_t* __restrict__ M_mid8, uint32_t* __restrict__ M_smid4, uint32_t* __restrict__ M_hi4,
    uint32_t* __restrict__ V_lo16, uint32_t* __restrict__ V_mid8, uint32_t* __restrict__ V_hi8,
    const __nv_bfloat16* __restrict__ G,
    size_t n_groups16,
    uint32_t p_bias_sh, uint32_t p_mode32,
    uint32_t m_bias_sh, uint32_t m_mode32,
    uint32_t v_bias_sh, uint32_t v_mode32,
    AdamWHyper hp,
    DieWritePartitionView part) {
    __shared__ uint32_t s_chunk_id;
    const uint32_t smid   = read_smid();
    const uint32_t my_die = (part.sm_die && smid < part.sm_count) ? (part.sm_die[smid] & 1u) : 0u;
    const uint32_t tx     = threadIdx.x;
    const size_t tx16     = static_cast<size_t>(tx) << 4;
    const size_t tx8      = static_cast<size_t>(tx) << 3;
    const size_t tx4      = static_cast<size_t>(tx) << 2;
    const size_t tx2      = static_cast<size_t>(tx) << 1;
    uint32_t cid = 0;
    while (claim_die_local_chunk(part, my_die, &s_chunk_id, &cid)) {
        const uint32_t u_cid = static_cast<uint32_t>(warp_uniform_i32(static_cast<int>(cid)));
        const size_t c_start = static_cast<size_t>(u_cid) * part.chunk_groups;
        const size_t c_end   = (c_start + part.chunk_groups < n_groups16)
                             ? (c_start + part.chunk_groups)
                             : n_groups16;
        for (size_t base = c_start; base < c_end; base += blockDim.x) {
            if (base + tx < c_end) {
                const size_t o16 = base << 4;
                const size_t o8  = base << 3;
                const size_t o4  = base << 2;
                const size_t o2  = base << 1;
                fused_adamw_zplane_pmv_group(
                    P_lo16 + o8, P_mid8 + o4, P_smid4 + o2, P_hi4 + o2,
                    M_lo16 + o8, M_mid8 + o4, M_smid4 + o2, M_hi4 + o2,
                    V_lo16 + o8, V_mid8 + o4, V_hi8 + o4,
                    G + o16, tx16, tx8, tx4, tx2,
                    p_bias_sh, p_mode32, m_bias_sh, m_mode32, v_bias_sh, v_mode32, hp);
            }
        }
    }
}

// Host launch helpers selecting linear default or opt-in B300 die-local write path.
inline void launch_fused_adamw_zplane_v(int blocks,
                                        float* P, float* M,
                                        uint32_t* V_lo16, uint32_t* V_mid8, uint32_t* V_hi8,
                                        const __nv_bfloat16* G, size_t n_groups16,
                                        uint32_t v_bias_sh, uint32_t v_mode32, AdamWHyper hp,
                                        const DieWritePartition* die_part = nullptr,
                                        cudaStream_t stream = nullptr) {
    if (die_part != nullptr && die_part->d_die_cursor != nullptr) {
        die_part->reset_cursors(stream);
        fused_adamw_zplane_v_die_local_kernel<<<blocks, 256, 0, stream>>>(
            P, M, V_lo16, V_mid8, V_hi8, G, n_groups16, v_bias_sh, v_mode32, hp, die_part->view());
        return;
    }
    fused_adamw_zplane_v_kernel<<<blocks, 256, 0, stream>>>(
        P, M, V_lo16, V_mid8, V_hi8, G, n_groups16, v_bias_sh, v_mode32, hp);
}

inline void launch_fused_adamw_zplane_pmv(
    int blocks,
    uint32_t* P_lo16, uint32_t* P_mid8, uint32_t* P_smid4, uint32_t* P_hi4,
    uint32_t* M_lo16, uint32_t* M_mid8, uint32_t* M_smid4, uint32_t* M_hi4,
    uint32_t* V_lo16, uint32_t* V_mid8, uint32_t* V_hi8,
    const __nv_bfloat16* G, size_t n_groups16,
    uint32_t p_bias_sh, uint32_t p_mode32,
    uint32_t m_bias_sh, uint32_t m_mode32,
    uint32_t v_bias_sh, uint32_t v_mode32,
    AdamWHyper hp,
    const DieWritePartition* die_part = nullptr,
    cudaStream_t stream = nullptr) {
    if (die_part != nullptr && die_part->d_die_cursor != nullptr) {
        die_part->reset_cursors(stream);
        fused_adamw_zplane_pmv_die_local_kernel<<<blocks, 256, 0, stream>>>(
            P_lo16, P_mid8, P_smid4, P_hi4,
            M_lo16, M_mid8, M_smid4, M_hi4,
            V_lo16, V_mid8, V_hi8, G, n_groups16,
            p_bias_sh, p_mode32, m_bias_sh, m_mode32, v_bias_sh, v_mode32, hp, die_part->view());
        return;
    }
    fused_adamw_zplane_pmv_kernel<<<blocks, 256, 0, stream>>>(
        P_lo16, P_mid8, P_smid4, P_hi4,
        M_lo16, M_mid8, M_smid4, M_hi4,
        V_lo16, V_mid8, V_hi8, G, n_groups16,
        p_bias_sh, p_mode32, m_bias_sh, m_mode32, v_bias_sh, v_mode32, hp);
}

// ============================================================================
// 4. Isolated FP32 `v` Zero-Plane 24+8 Read-Only & R+W microbenchmark
// ============================================================================
__global__ void fp32_v_raw_rw_kernel(float* __restrict__ V, size_t n_groups16, float beta2, float c_g2) {
    const size_t st   = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint32_t tx = threadIdx.x;
    const size_t tx16 = static_cast<size_t>(tx) << 4;
    for (size_t base = static_cast<size_t>(blockIdx.x) * blockDim.x; base < n_groups16; base += st) {
        if (base + tx >= n_groups16) break;
        float* vb = V + (base << 4); // CTA-uniform -> UDP
        float* vp = vb + tx16;
        float4 vv[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            asm volatile("ld.global.ca.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];"
                         : "=f"(vv[q].x),"=f"(vv[q].y),"=f"(vv[q].z),"=f"(vv[q].w) : "l"(vp + q * 4));
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            vv[q].x = fmaf(beta2, vv[q].x, c_g2);
            vv[q].y = fmaf(beta2, vv[q].y, c_g2);
            vv[q].z = fmaf(beta2, vv[q].z, c_g2);
            vv[q].w = fmaf(beta2, vv[q].w, c_g2);
            asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};"
                         :: "l"(vp + q * 4), "f"(vv[q].x),"f"(vv[q].y),"f"(vv[q].z),"f"(vv[q].w));
        }
    }
}

__global__ void fp32_v_zplane_rw_kernel(uint32_t* __restrict__ V_lo16,
                                        uint32_t* __restrict__ V_mid8,
                                        uint32_t* __restrict__ V_hi8,
                                        size_t n_groups16,
                                        uint32_t v_bias_sh, uint32_t v_mode32,
                                        float beta2, float c_g2) {
    const size_t st   = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint32_t tx = threadIdx.x;
    const size_t tx8  = static_cast<size_t>(tx) << 3;
    const size_t tx4  = static_cast<size_t>(tx) << 2;
    for (size_t base = static_cast<size_t>(blockIdx.x) * blockDim.x; base < n_groups16; base += st) {
        if (base + tx >= n_groups16) break;
        uint32_t* vlb = V_lo16 + (base << 3); // CTA-uniform -> UDP
        uint32_t* vmb = V_mid8 + (base << 2);
        uint32_t* vhb = V_hi8  + (base << 2);
        uint32_t* vlp32 = vlb + tx8;
        uint32_t* vmp32 = vmb + tx4;
        uint32_t* vhp32 = vhb + tx4;
        uint32_t vl[8], vm[4], vh[4];
        asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(vl[0]),"=r"(vl[1]),"=r"(vl[2]),"=r"(vl[3]) : "l"(vlp32));
        asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(vl[4]),"=r"(vl[5]),"=r"(vl[6]),"=r"(vl[7]) : "l"(vlp32 + 4));
        asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(vm[0]),"=r"(vm[1]),"=r"(vm[2]),"=r"(vm[3]) : "l"(vmp32));
        asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(vh[0]),"=r"(vh[1]),"=r"(vh[2]),"=r"(vh[3]) : "l"(vhp32));

        uint32_t ovl[8], ovm[4], ovh[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t vu[4];
            unpack4_fp32_24_8(vl[q * 2], vl[q * 2 + 1], vm[q], vh[q], v_bias_sh, v_mode32, vu);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float f = fmaf(beta2, __uint_as_float(vu[k]), c_g2);
                vu[k] = __float_as_uint(f);
            }
            pack4_fp32_24_8(vu, v_bias_sh, v_mode32, ovl[q * 2], ovl[q * 2 + 1], ovm[q], ovh[q]);
        }
        uint4* vlp = reinterpret_cast<uint4*>(vlp32);
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(vlp),     "r"(ovl[0]), "r"(ovl[1]), "r"(ovl[2]), "r"(ovl[3]));
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(vlp + 1), "r"(ovl[4]), "r"(ovl[5]), "r"(ovl[6]), "r"(ovl[7]));
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(vmp32),   "r"(ovm[0]), "r"(ovm[1]), "r"(ovm[2]), "r"(ovm[3]));
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(vhp32),   "r"(ovh[0]), "r"(ovh[1]), "r"(ovh[2]), "r"(ovh[3]));
    }
}

} // namespace zplane

#ifndef ZPLANE_NO_MAIN

static inline uint64_t sm64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

int main(int argc, char** argv) {
    using namespace zplane;
    bool verify_only = false;
    bool die_local = b300_die_local_writes_enabled();
    size_t n_mb = 512; // 512 MiB per FP32 tensor = 134,217,728 parameters (~134M params!)
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--verify-only") == 0) verify_only = true;
        else if (strcmp(argv[i], "--b300-die-local") == 0) die_local = true;
        else if (strcmp(argv[i], "--mb") == 0 && i + 1 < argc) n_mb = static_cast<size_t>(atoi(argv[++i]));
    }
    if (verify_only) n_mb = 16;

    ensure_driver_init();
    int dev = 0;
    ZPLANE_CHECK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp dp;
    ZPLANE_CHECK_CUDA(cudaGetDeviceProperties(&dp, dev));
    printf("Device %d: %s (SM %d.%d, %d SMs, L2=%.1f MiB)%s\n",
           dev, dp.name, dp.major, dp.minor, dp.multiProcessorCount, dp.l2CacheSize / (1024.0 * 1024.0),
           die_local ? " [ZPLANE_B300_DIE_LOCAL_WRITES=1]" : "");

    const size_t SZ = n_mb * 1024ULL * 1024ULL;
    const size_t N  = SZ / sizeof(float);
    const size_t NG16 = N / 16;
    int blocks = dp.multiProcessorCount * 8;

    // Realistic continuous LLM training state (Box-Muller Gaussian p ~ N(0, 0.02), m ~ N(0, 5e-4), v ~ 2e-6..3.5e-6)
    std::vector<float> h_p(N), h_m(N), h_v(N);
    std::vector<__nv_bfloat16> h_g(N);
    uint64_t rng = 0x20261207ULL;
    constexpr double kTwoPi = 6.28318530717958647692;
    for (size_t i = 0; i < N; i += 2) {
        double u1 = (static_cast<double>(sm64(rng) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        double u2 = static_cast<double>(sm64(rng) >> 11) * (1.0 / 9007199254740992.0);
        double u3 = (static_cast<double>(sm64(rng) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        double u4 = static_cast<double>(sm64(rng) >> 11) * (1.0 / 9007199254740992.0);
        double rad_p = std::sqrt(-2.0 * std::log(u1)) * 0.02;
        double rad_g = std::sqrt(-2.0 * std::log(u3)) * 1.0e-3;
        float p0 = static_cast<float>(rad_p * std::cos(kTwoPi * u2));
        float p1 = static_cast<float>(rad_p * std::sin(kTwoPi * u2));
        float g0 = static_cast<float>(rad_g * std::cos(kTwoPi * u4));
        float g1 = static_cast<float>(rad_g * std::sin(kTwoPi * u4));
        h_p[i] = p0; h_m[i] = g0 * 0.5f; h_v[i] = 2.0e-6f + 0.5f * g0 * g0; h_g[i] = __float2bfloat16(g0);
        if (i + 1 < N) {
            h_p[i + 1] = p1; h_m[i + 1] = g1 * 0.5f; h_v[i + 1] = 2.0e-6f + 0.5f * g1 * g1; h_g[i + 1] = __float2bfloat16(g1);
        }
    }

    Fp32Calib28_4 cal_p = calibrate_fp32_28_4(reinterpret_cast<const uint32_t*>(h_p.data()), N);
    Fp32Calib28_4 cal_m = calibrate_fp32_28_4(reinterpret_cast<const uint32_t*>(h_m.data()), N);
    Fp32Calib24_8 cal_v = calibrate_fp32_24_8(reinterpret_cast<const uint32_t*>(h_v.data()), N);

    printf("Tensor size: %zu M params (%zu MiB/state, total FusedAdamW logical traffic = %.2f GB/step)\n",
           N / 1000000, n_mb, static_cast<double>(N) * 26.0 / 1e9);
    printf("  calib p (28+4): bias=%u mode=0x%x | elem0=%.2f%% 128B-zero=%.2f%%\n", cal_p.bias, cal_p.mode, cal_p.elem_zero_pct, cal_p.line128_zero_pct);
    printf("  calib m (28+4): bias=%u mode=0x%x | elem0=%.2f%% 128B-zero=%.2f%%\n", cal_m.bias, cal_m.mode, cal_m.elem_zero_pct, cal_m.line128_zero_pct);
    printf("  calib v (24+8): bias=%u mode=0x%02x | elem0=%.2f%% 128B-zero=%.2f%%\n", cal_v.bias, cal_v.mode, cal_v.elem_zero_pct, cal_v.line128_zero_pct);

    // Reference RAW buffers
    VmmBuffer d_p_raw = alloc_vmm(SZ, false);
    VmmBuffer d_m_raw = alloc_vmm(SZ, false);
    VmmBuffer d_v_raw = alloc_vmm(SZ, false);
    VmmBuffer d_g     = alloc_vmm(N * 2, false);
    VmmBuffer d_tmp   = alloc_vmm(SZ, false);

    // Zero-Plane buffers (both NOCMP control and COMP_GENERIC=1 treatment!)
    VmmBuffer d_p_lo = alloc_vmm(SZ / 2, false), d_p_md = alloc_vmm(SZ / 4, false), d_p_sm = alloc_vmm(SZ / 8, false);
    VmmBuffer d_p_hu = alloc_vmm(SZ / 8, false), d_p_hc = alloc_vmm(SZ / 8, true, true);
    VmmBuffer d_m_lo = alloc_vmm(SZ / 2, false), d_m_md = alloc_vmm(SZ / 4, false), d_m_sm = alloc_vmm(SZ / 8, false);
    VmmBuffer d_m_hu = alloc_vmm(SZ / 8, false), d_m_hc = alloc_vmm(SZ / 8, true, true);
    VmmBuffer d_v_lo = alloc_vmm(SZ / 2, false), d_v_md = alloc_vmm(SZ / 4, false);
    VmmBuffer d_v_hu = alloc_vmm(SZ / 4, false), d_v_hc = alloc_vmm(SZ / 4, true, true);

    printf("  VMM granted_comp: p_hi4=%d m_hi4=%d v_hi8=%d | VRAM_delta=0 B\n",
           d_p_hc.granted_comp, d_m_hc.granted_comp, d_v_hc.granted_comp);

    // Upload initial tensors + pack on GPU SM (so L2-ROP comptags are set!)
    auto reset_all = [&]() {
        ZPLANE_CHECK_CUDA(cudaMemcpy(d_p_raw.data(), h_p.data(), SZ, cudaMemcpyHostToDevice));
        ZPLANE_CHECK_CUDA(cudaMemcpy(d_m_raw.data(), h_m.data(), SZ, cudaMemcpyHostToDevice));
        ZPLANE_CHECK_CUDA(cudaMemcpy(d_v_raw.data(), h_v.data(), SZ, cudaMemcpyHostToDevice));
        ZPLANE_CHECK_CUDA(cudaMemcpy(d_g.data(),     h_g.data(), N * 2, cudaMemcpyHostToDevice));
        pack_fp32_28_4_kernel<<<blocks, 256>>>(d_p_raw.as<uint32_t>(), d_p_lo.as<uint32_t>(), d_p_md.as<uint32_t>(), d_p_sm.as<uint32_t>(), d_p_hc.as<uint32_t>(), NG16, cal_p.bias_sh(), cal_p.mode32());
        pack_fp32_28_4_kernel<<<blocks, 256>>>(d_p_raw.as<uint32_t>(), d_p_lo.as<uint32_t>(), d_p_md.as<uint32_t>(), d_p_sm.as<uint32_t>(), d_p_hu.as<uint32_t>(), NG16, cal_p.bias_sh(), cal_p.mode32());
        pack_fp32_28_4_kernel<<<blocks, 256>>>(d_m_raw.as<uint32_t>(), d_m_lo.as<uint32_t>(), d_m_md.as<uint32_t>(), d_m_sm.as<uint32_t>(), d_m_hc.as<uint32_t>(), NG16, cal_m.bias_sh(), cal_m.mode32());
        pack_fp32_28_4_kernel<<<blocks, 256>>>(d_m_raw.as<uint32_t>(), d_m_lo.as<uint32_t>(), d_m_md.as<uint32_t>(), d_m_sm.as<uint32_t>(), d_m_hu.as<uint32_t>(), NG16, cal_m.bias_sh(), cal_m.mode32());
        pack_fp32_24_8_kernel<<<blocks, 256>>>(d_v_raw.as<uint32_t>(), d_v_lo.as<uint32_t>(), d_v_md.as<uint32_t>(), d_v_hc.as<uint32_t>(), NG16, cal_v.bias_sh(), cal_v.mode32());
        pack_fp32_24_8_kernel<<<blocks, 256>>>(d_v_raw.as<uint32_t>(), d_v_lo.as<uint32_t>(), d_v_md.as<uint32_t>(), d_v_hu.as<uint32_t>(), NG16, cal_v.bias_sh(), cal_v.mode32());
        ZPLANE_CHECK_CUDA(cudaDeviceSynchronize());
    };

    AdamWHyper hp;
    hp.inv_bc1 = 1.0f / (1.0f - powf(hp.beta1, 100.0f));
    hp.inv_bc2 = 1.0f / (1.0f - powf(hp.beta2, 100.0f));

    DieWritePartition die_part;
    const DieWritePartition* die_ptr = nullptr;
    if (die_local) {
        // Probe strictly on uncompressed COMP_NONE plane `d_p_lo` via ATOMG.ADD (RD7 #027).
        die_part.init_from_atomg_probe(d_p_lo.as<uint32_t>(), NG16, /*groups_per_chunk=*/1024, /*u32_per_group=*/8);
        printf("  B300 ATOMG die probe: dual_die=%d, sm_split=%u+%u, sm_spread=%llu cyc, chunks=%u+%u\n",
               die_part.is_dual_die ? 1 : 0, die_part.die_sm_count[0], die_part.die_sm_count[1],
               static_cast<unsigned long long>(die_part.observed_sm_spread_cyc),
               die_part.die_chunk_count[0], die_part.die_chunk_count[1]);
        die_ptr = &die_part;
    }

    // ========================================================================
    // 1. Multi-step bit-exact verification (5 consecutive optimizer steps!)
    // ========================================================================
    printf("\n=== BIT-EXACT VERIFICATION (5 CONSECUTIVE FUSED ADAMW STEPS) ===\n");
    reset_all();
    // Run 5 steps on RAW into host reference vectors
    for (int step = 0; step < 5; ++step) {
        fused_adamw_raw_kernel<<<blocks, 256>>>(d_p_raw.as<float>(), d_m_raw.as<float>(), d_v_raw.as<float>(), d_g.as<__nv_bfloat16>(), NG16, hp);
    }
    ZPLANE_CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint32_t> ref_p(N), ref_m(N), ref_v(N), got(N);
    ZPLANE_CHECK_CUDA(cudaMemcpy(ref_p.data(), d_p_raw.data(), SZ, cudaMemcpyDeviceToHost));
    ZPLANE_CHECK_CUDA(cudaMemcpy(ref_m.data(), d_m_raw.data(), SZ, cudaMemcpyDeviceToHost));
    ZPLANE_CHECK_CUDA(cudaMemcpy(ref_v.data(), d_v_raw.data(), SZ, cudaMemcpyDeviceToHost));

    auto cmp_buf = [&](const char* label, const std::vector<uint32_t>& ref, const VmmBuffer& d_got) {
        ZPLANE_CHECK_CUDA(cudaMemcpy(got.data(), d_got.data(), SZ, cudaMemcpyDeviceToHost));
        size_t diffs = 0;
        for (size_t i = 0; i < N; ++i) if (ref[i] != got[i]) diffs++;
        printf("  %-34s | bit_diffs = %zu / %zu [%s]\n", label, diffs, N, diffs == 0 ? "BIT-EXACT" : "FAIL!");
        if (diffs != 0) exit(2);
    };

    // Verify ZP-V (24+8 on v)
    reset_all();
    for (int step = 0; step < 5; ++step) {
        launch_fused_adamw_zplane_v(
            blocks, d_p_raw.as<float>(), d_m_raw.as<float>(),
            d_v_lo.as<uint32_t>(), d_v_md.as<uint32_t>(), d_v_hc.as<uint32_t>(),
            d_g.as<__nv_bfloat16>(), NG16, cal_v.bias_sh(), cal_v.mode32(), hp, die_ptr);
    }
    unpack_fp32_24_8_kernel<<<blocks, 256>>>(d_v_lo.as<uint32_t>(), d_v_md.as<uint32_t>(), d_v_hc.as<uint32_t>(), d_tmp.as<uint32_t>(), NG16, cal_v.bias_sh(), cal_v.mode32());
    ZPLANE_CHECK_CUDA(cudaDeviceSynchronize());
    cmp_buf("ZP-V (24+8) p vs RAW (5 steps)", ref_p, d_p_raw);
    cmp_buf("ZP-V (24+8) m vs RAW (5 steps)", ref_m, d_m_raw);
    cmp_buf("ZP-V (24+8) v vs RAW (5 steps)", ref_v, d_tmp);

    // Verify ZP-PMV (28+4 on p, m + 24+8 on v)
    reset_all();
    for (int step = 0; step < 5; ++step) {
        launch_fused_adamw_zplane_pmv(
            blocks,
            d_p_lo.as<uint32_t>(), d_p_md.as<uint32_t>(), d_p_sm.as<uint32_t>(), d_p_hc.as<uint32_t>(),
            d_m_lo.as<uint32_t>(), d_m_md.as<uint32_t>(), d_m_sm.as<uint32_t>(), d_m_hc.as<uint32_t>(),
            d_v_lo.as<uint32_t>(), d_v_md.as<uint32_t>(), d_v_hc.as<uint32_t>(),
            d_g.as<__nv_bfloat16>(), NG16,
            cal_p.bias_sh(), cal_p.mode32(), cal_m.bias_sh(), cal_m.mode32(), cal_v.bias_sh(), cal_v.mode32(), hp, die_ptr);
    }
    unpack_fp32_28_4_kernel<<<blocks, 256>>>(d_p_lo.as<uint32_t>(), d_p_md.as<uint32_t>(), d_p_sm.as<uint32_t>(), d_p_hc.as<uint32_t>(), d_tmp.as<uint32_t>(), NG16, cal_p.bias_sh(), cal_p.mode32());
    ZPLANE_CHECK_CUDA(cudaDeviceSynchronize());
    cmp_buf("ZP-PMV (28+4/24+8) p vs RAW", ref_p, d_tmp);
    unpack_fp32_28_4_kernel<<<blocks, 256>>>(d_m_lo.as<uint32_t>(), d_m_md.as<uint32_t>(), d_m_sm.as<uint32_t>(), d_m_hc.as<uint32_t>(), d_tmp.as<uint32_t>(), NG16, cal_m.bias_sh(), cal_m.mode32());
    ZPLANE_CHECK_CUDA(cudaDeviceSynchronize());
    cmp_buf("ZP-PMV (28+4/24+8) m vs RAW", ref_m, d_tmp);
    unpack_fp32_24_8_kernel<<<blocks, 256>>>(d_v_lo.as<uint32_t>(), d_v_md.as<uint32_t>(), d_v_hc.as<uint32_t>(), d_tmp.as<uint32_t>(), NG16, cal_v.bias_sh(), cal_v.mode32());
    ZPLANE_CHECK_CUDA(cudaDeviceSynchronize());
    cmp_buf("ZP-PMV (28+4/24+8) v vs RAW", ref_v, d_tmp);

    if (!verify_only) {
        ColdL2Flusher flusher;
        flusher.init(512ULL * 1024 * 1024);

        auto bench_cold = [&](auto fn, int reps) -> double {
            std::vector<float> ts;
            cudaEvent_t s, e;
            ZPLANE_CHECK_CUDA(cudaEventCreate(&s)); ZPLANE_CHECK_CUDA(cudaEventCreate(&e));
            for (int r = 0; r < reps; ++r) {
                flusher.flush();
                ZPLANE_CHECK_CUDA(cudaEventRecord(s));
                fn();
                ZPLANE_CHECK_CUDA(cudaEventRecord(e));
                ZPLANE_CHECK_CUDA(cudaEventSynchronize(e));
                float ms = 0.0f;
                ZPLANE_CHECK_CUDA(cudaEventElapsedTime(&ms, s, e));
                ts.push_back(ms);
            }
            ZPLANE_CHECK_CUDA(cudaEventDestroy(s)); ZPLANE_CHECK_CUDA(cudaEventDestroy(e));
            std::sort(ts.begin(), ts.end());
            return ts[ts.size() / 2];
        };

        // Paired AB/BA benchmark helper
        auto bench_pair = [&](const char* label, auto fnA, auto fnB, double logical_gb, int reps) {
            std::vector<float> ta, tb;
            int wins = 0;
            cudaEvent_t s, e;
            ZPLANE_CHECK_CUDA(cudaEventCreate(&s)); ZPLANE_CHECK_CUDA(cudaEventCreate(&e));
            for (int r = 0; r < reps; ++r) {
                float ma = 0, mb = 0;
                if ((r & 1) == 0) {
                    flusher.flush(); ZPLANE_CHECK_CUDA(cudaEventRecord(s)); fnA(); ZPLANE_CHECK_CUDA(cudaEventRecord(e)); ZPLANE_CHECK_CUDA(cudaEventSynchronize(e)); ZPLANE_CHECK_CUDA(cudaEventElapsedTime(&ma, s, e));
                    flusher.flush(); ZPLANE_CHECK_CUDA(cudaEventRecord(s)); fnB(); ZPLANE_CHECK_CUDA(cudaEventRecord(e)); ZPLANE_CHECK_CUDA(cudaEventSynchronize(e)); ZPLANE_CHECK_CUDA(cudaEventElapsedTime(&mb, s, e));
                } else {
                    flusher.flush(); ZPLANE_CHECK_CUDA(cudaEventRecord(s)); fnB(); ZPLANE_CHECK_CUDA(cudaEventRecord(e)); ZPLANE_CHECK_CUDA(cudaEventSynchronize(e)); ZPLANE_CHECK_CUDA(cudaEventElapsedTime(&mb, s, e));
                    flusher.flush(); ZPLANE_CHECK_CUDA(cudaEventRecord(s)); fnA(); ZPLANE_CHECK_CUDA(cudaEventRecord(e)); ZPLANE_CHECK_CUDA(cudaEventSynchronize(e)); ZPLANE_CHECK_CUDA(cudaEventElapsedTime(&ma, s, e));
                }
                ta.push_back(ma); tb.push_back(mb);
                if (mb < ma) wins++;
            }
            ZPLANE_CHECK_CUDA(cudaEventDestroy(s)); ZPLANE_CHECK_CUDA(cudaEventDestroy(e));
            std::sort(ta.begin(), ta.end()); std::sort(tb.begin(), tb.end());
            double medA = ta[reps / 2], medB = tb[reps / 2];
            printf("  %-36s | RAW: %6.3f ms (%6.1f GB/s) | ZP-COMP: %6.3f ms (%6.1f GB/s) | %5.3fx (%+5.1f%%) | wins=%2d/%d\n",
                   label, medA, logical_gb / (medA / 1e3), medB, logical_gb / (medB / 1e3),
                   medA / medB, (medB / medA - 1.0) * 100.0, wins, reps);
        };

        printf("\n=== COLD-L2 BENCHMARK: FP32 ADAMW VARIANCE `v` (24+8) & FULL FUSED ADAMW ===\n");
        reset_all();
        double gb_v_rw = 2.0 * static_cast<double>(SZ) / 1e9;
        double gb_full = static_cast<double>(N) * 26.0 / 1e9;
        float c_g2 = (1.0f - hp.beta2) * 2.5e-6f; // stationary mean so v stays in realistic band across reps

        // 1. Isolated `v` R+W (Zero-Plane 24+8)
        double tv_nocmp = bench_cold([&]() {
            fp32_v_zplane_rw_kernel<<<blocks, 256>>>(d_v_lo.as<uint32_t>(), d_v_md.as<uint32_t>(), d_v_hu.as<uint32_t>(), NG16, cal_v.bias_sh(), cal_v.mode32(), hp.beta2, c_g2);
        }, 15);
        printf("  [Control] `v` R+W ZP-24+8 NOCMP      : %6.3f ms (%6.1f GB/s)\n", tv_nocmp, gb_v_rw / (tv_nocmp / 1e3));
        reset_all();
        bench_pair("AdamW `v` EMA R+W (ZP 24+8)",
                   [&]() { fp32_v_raw_rw_kernel<<<blocks, 256>>>(d_v_raw.as<float>(), NG16, hp.beta2, c_g2); },
                   [&]() { fp32_v_zplane_rw_kernel<<<blocks, 256>>>(d_v_lo.as<uint32_t>(), d_v_md.as<uint32_t>(), d_v_hc.as<uint32_t>(), NG16, cal_v.bias_sh(), cal_v.mode32(), hp.beta2, c_g2); },
                   gb_v_rw, 15);

        // 2. Full FusedAdamW: ZP-V (24+8 on v only)
        reset_all();
        double tf_v_nocmp = bench_cold([&]() {
            launch_fused_adamw_zplane_v(blocks, d_p_raw.as<float>(), d_m_raw.as<float>(), d_v_lo.as<uint32_t>(), d_v_md.as<uint32_t>(), d_v_hu.as<uint32_t>(), d_g.as<__nv_bfloat16>(), NG16, cal_v.bias_sh(), cal_v.mode32(), hp, die_ptr);
        }, 15);
        printf("  [Control] FusedAdamW ZP-V NOCMP      : %6.3f ms (%6.1f GB/s)\n", tf_v_nocmp, gb_full / (tf_v_nocmp / 1e3));
        reset_all();
        bench_pair("FusedAdamW ZP-V (24+8 on v)",
                   [&]() { fused_adamw_raw_kernel<<<blocks, 256>>>(d_p_raw.as<float>(), d_m_raw.as<float>(), d_v_raw.as<float>(), d_g.as<__nv_bfloat16>(), NG16, hp); },
                   [&]() { launch_fused_adamw_zplane_v(blocks, d_p_raw.as<float>(), d_m_raw.as<float>(), d_v_lo.as<uint32_t>(), d_v_md.as<uint32_t>(), d_v_hc.as<uint32_t>(), d_g.as<__nv_bfloat16>(), NG16, cal_v.bias_sh(), cal_v.mode32(), hp, die_ptr); },
                   gb_full, 15);

        // 3. Full FusedAdamW: ZP-PMV (28+4 on p, m + 24+8 on v)
        reset_all();
        double tf_pmv_nocmp = bench_cold([&]() {
            launch_fused_adamw_zplane_pmv(
                blocks,
                d_p_lo.as<uint32_t>(), d_p_md.as<uint32_t>(), d_p_sm.as<uint32_t>(), d_p_hu.as<uint32_t>(),
                d_m_lo.as<uint32_t>(), d_m_md.as<uint32_t>(), d_m_sm.as<uint32_t>(), d_m_hu.as<uint32_t>(),
                d_v_lo.as<uint32_t>(), d_v_md.as<uint32_t>(), d_v_hu.as<uint32_t>(),
                d_g.as<__nv_bfloat16>(), NG16,
                cal_p.bias_sh(), cal_p.mode32(), cal_m.bias_sh(), cal_m.mode32(), cal_v.bias_sh(), cal_v.mode32(), hp, die_ptr);
        }, 15);
        printf("  [Control] FusedAdamW ZP-PMV NOCMP    : %6.3f ms (%6.1f GB/s)\n", tf_pmv_nocmp, gb_full / (tf_pmv_nocmp / 1e3));
        reset_all();
        bench_pair("FusedAdamW ZP-PMV (28+4 p,m + 24+8 v)",
                   [&]() { fused_adamw_raw_kernel<<<blocks, 256>>>(d_p_raw.as<float>(), d_m_raw.as<float>(), d_v_raw.as<float>(), d_g.as<__nv_bfloat16>(), NG16, hp); },
                   [&]() { launch_fused_adamw_zplane_pmv(
                       blocks,
                       d_p_lo.as<uint32_t>(), d_p_md.as<uint32_t>(), d_p_sm.as<uint32_t>(), d_p_hc.as<uint32_t>(),
                       d_m_lo.as<uint32_t>(), d_m_md.as<uint32_t>(), d_m_sm.as<uint32_t>(), d_m_hc.as<uint32_t>(),
                       d_v_lo.as<uint32_t>(), d_v_md.as<uint32_t>(), d_v_hc.as<uint32_t>(),
                       d_g.as<__nv_bfloat16>(), NG16,
                       cal_p.bias_sh(), cal_p.mode32(), cal_m.bias_sh(), cal_m.mode32(), cal_v.bias_sh(), cal_v.mode32(), hp, die_ptr); },
                   gb_full, 15);

        flusher.destroy();
    }

    die_part.destroy();

    free_vmm(d_p_raw); free_vmm(d_m_raw); free_vmm(d_v_raw); free_vmm(d_g); free_vmm(d_tmp);
    free_vmm(d_p_lo); free_vmm(d_p_md); free_vmm(d_p_sm); free_vmm(d_p_hu); free_vmm(d_p_hc);
    free_vmm(d_m_lo); free_vmm(d_m_md); free_vmm(d_m_sm); free_vmm(d_m_hu); free_vmm(d_m_hc);
    free_vmm(d_v_lo); free_vmm(d_v_md); free_vmm(d_v_hu); free_vmm(d_v_hc);
    return 0;
}
#endif
