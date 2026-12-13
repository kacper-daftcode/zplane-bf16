// zplane_bf16_gemv.cu — Zero-Plane 12+4 Lossless BF16 GEMV (B=1..8) + Dynamic GPU KV-Cache
//
// Exploits Blackwell's L2-ROP Tier-0 Zero-Clear comptag compression (CU_MEM_ALLOCATION_COMP_GENERIC=1)
// with ZERO extra VRAM (8 + 4 + 4 = 16 bits/weight) and 100% bit-exactness across all 65,536 BF16 values.
//
// Encoding per BF16 weight u16 = [S:1][E:8][M:7] with auto-calibrated (bias in 0..15, mode in 1..15):
//   mag_sh = ((u16 & 0x7FFF) + (bias << 7)) & 0x7FFF
//   lo8    = mag_sh & 0xFF                                  (uncompressed)
//   mid4   = ((u16 >> 12) & 0x8) | ((mag_sh >> 8) & 0x7)    (uncompressed, packed 2/byte)
//   hi4    = ((mag_sh >> 11) & 0xF) ^ mode                  (COMP_GENERIC=1, packed 2/byte -> ~95-98% all-zero 128B lines!)
//
// Cache-policy note (Notes #014/#021): 128-bit (.v4.b32) and 64-bit (.v2.b32) loads use
// ld.global.ca.L2::256B because ptxas 13.2/13.3 silently drops .ENL2 on L1::evict_first.{v4,v2}
// (emitting LDG.E.EF.{128,64} -> 1-way L2 eviction and throwing away SM120's 2.5x compressed-L2
// 128-160 MiB window up to 2.04x), while 256-bit .v8.b32 loads retain LDG.E.EF.ENL2.LTC256B.256.
//
// Co-scheduling & energy notes (RD7 Notes #026/#027):
//   - Default GEMV uses __launch_bounds__(256, 4) (occ = 4 CTAs/SM) for dedicated decode.
//     When latency-sensitive sub-chip decode is co-scheduled behind saturating prefill on a
//     shared context, opt into ZPLANE_GEMV_PERSISTENT_1CTA=1 (or launch_gemv_*_bf16_f32(..., true)),
//     which runs a persistent 1 CTA/SM kernel (__launch_bounds__(256, 1) + dynamic SMEM floor)
//     to eliminate #026's 4.69-4.88x GigaThread greedy-drain pile-up (1.00-1.05x).
//   - Warp/CTA-uniform base pointers & loop strides are hoisted onto UDP (UIMAD/UIADD3/UR)
//     per #027 (+3.96% B300 @ 0% dcyc; +4.82%-8.00% SM120 under 400 W TDP cap).
//
// License: MIT (see LICENSE)

#include "zplane_vmm.cuh"
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace zplane {

#define ZPLANE_CHECK_BLAS(call) do {                                             \
    cublasStatus_t _e = (call);                                                  \
    if (_e != CUBLAS_STATUS_SUCCESS) {                                           \
        fprintf(stderr, "[zplane] cuBLAS error %d at %s:%d\n",                   \
                static_cast<int>(_e), __FILE__, __LINE__);                       \
        exit(1);                                                                 \
    }                                                                            \
} while (0)

struct Bf16Calibration {
    uint32_t bias = 4;      // in [0..15], shift = bias << 7
    uint32_t mode = 7;      // in [1..15], XOR dominant top-4 nibble (non-zero guarantees no wrap in fast-path)
    double elem_zero_pct = 0.0;
    double line128_zero_pct = 0.0;

    uint32_t bias_sh() const { return bias << 7; }
    uint32_t base32() const {
        uint32_t b16 = (mode << 11) - (bias << 7);
        return b16 | (b16 << 16);
    }
};

// Auto-calibrator: samples up to 4M weights (< 5 ms CPU) to choose (bias, mode) maximizing
// 128B all-zero lines in hi4 (256 weights = 128 bytes of packed 4-bit hi4).
inline Bf16Calibration calibrate_bf16(const uint16_t* w, size_t n_elem) {
    size_t sample_n = std::min(n_elem, static_cast<size_t>(4194304));
    sample_n = (sample_n / 256) * 256;
    if (sample_n == 0) return {};

    Bf16Calibration best = {4, 7, 0.0, -1.0};
    for (uint32_t b = 0; b < 16; ++b) {
        uint32_t bsh = b << 7;
        uint32_t hist[16] = {};
        for (size_t i = 0; i < sample_n; i += 4) {
            uint16_t ms = static_cast<uint16_t>(((w[i] & 0x7FFFu) + bsh) & 0x7FFFu);
            hist[(ms >> 11) & 15u]++;
        }
        uint32_t best_m = 1;
        for (uint32_t m = 1; m < 16; ++m) {
            if (hist[m] > hist[best_m]) best_m = m;
        }
        size_t lines = sample_n / 256;
        size_t zlines = 0, zelems = 0;
        for (size_t l = 0; l < lines; ++l) {
            bool all_zero = true;
            const uint16_t* row = w + l * 256;
            for (size_t j = 0; j < 256; ++j) {
                uint16_t ms = static_cast<uint16_t>(((row[j] & 0x7FFFu) + bsh) & 0x7FFFu);
                if (((ms >> 11) & 15u) == best_m) zelems++;
                else all_zero = false;
            }
            if (all_zero) zlines++;
        }
        double lp = 100.0 * static_cast<double>(zlines) / static_cast<double>(lines);
        if (lp > best.line128_zero_pct) {
            best.bias = b;
            best.mode = best_m;
            best.elem_zero_pct = 100.0 * static_cast<double>(zelems) / static_cast<double>(lines * 256);
            best.line128_zero_pct = lp;
        }
    }
    return best;
}

// Host packer (exact 12+4 bit-split -> 0 B extra VRAM).
inline void pack_bf16_zplane_host(const uint16_t* w, size_t n_elem, const Bf16Calibration& cal,
                                  uint8_t* lo8, uint8_t* mid4, uint8_t* hi4) {
    uint32_t bsh = cal.bias_sh();
    uint32_t mode = cal.mode;
    for (size_t i = 0; i < n_elem; ++i) {
        uint16_t ms = static_cast<uint16_t>(((w[i] & 0x7FFFu) + bsh) & 0x7FFFu);
        lo8[i] = static_cast<uint8_t>(ms & 0xFFu);
    }
    for (size_t i = 0; i < n_elem / 2; ++i) {
        uint16_t u0 = w[2 * i], u1 = w[2 * i + 1];
        uint16_t ms0 = static_cast<uint16_t>(((u0 & 0x7FFFu) + bsh) & 0x7FFFu);
        uint16_t ms1 = static_cast<uint16_t>(((u1 & 0x7FFFu) + bsh) & 0x7FFFu);
        mid4[i] = static_cast<uint8_t>(
            (((ms0 >> 8) & 7u) | ((u0 >> 12) & 8u)) |
            ((((ms1 >> 8) & 7u) | ((u1 >> 12) & 8u)) << 4));
        hi4[i] = static_cast<uint8_t>(
            (((ms0 >> 11) & 15u) ^ mode) |
            ((((ms1 >> 11) & 15u) ^ mode) << 4));
    }
}

// Device unpackers: proven bijective for all 65,536 BF16 bit patterns (mode in 1..15).
__device__ __forceinline__ uint32_t unpack2_fast(uint32_t lo16, uint32_t mid8, uint32_t base32) {
    uint32_t lo_sp = (lo16 & 0x00FFu) | ((lo16 & 0xFF00u) << 8);
    uint32_t m_sp  = ((mid8 & 0x07u) << 8) | ((mid8 & 0x70u) << 20);
    uint32_t s_sp  = ((mid8 & 0x08u) << 12) | ((mid8 & 0x80u) << 24);
    return (base32 + (m_sp | lo_sp)) | s_sp;
}

__device__ __forceinline__ uint32_t unpack2_full(uint32_t lo16, uint32_t mid8, uint32_t hi8,
                                                 uint32_t bias_sh, uint32_t mode) {
    uint32_t h0 = (hi8 & 0x0Fu) ^ mode;
    uint32_t h1 = ((hi8 >> 4) & 0x0Fu) ^ mode;
    uint32_t w0_sh = (h0 << 11) | ((mid8 & 0x07u) << 8) | (lo16 & 0xFFu);
    uint32_t w1_sh = (h1 << 11) | (((mid8 >> 4) & 0x07u) << 8) | ((lo16 >> 8) & 0xFFu);
    uint32_t w0 = ((w0_sh - bias_sh) & 0x7FFFu) | ((mid8 & 0x08u) << 12);
    uint32_t w1 = ((w1_sh - bias_sh) & 0x7FFFu) | ((mid8 & 0x80u) << 8);
    return w0 | (w1 << 16);
}

__device__ __forceinline__ float dot_bf16x2_f32(uint32_t w_bf2, float2 x2, float acc) {
    float w0 = __uint_as_float((w_bf2 & 0xFFFFu) << 16);
    float w1 = __uint_as_float(w_bf2 & 0xFFFF0000u);
    acc = fmaf(w0, x2.x, acc);
    acc = fmaf(w1, x2.y, acc);
    return acc;
}

// ============================================================================
// BF16 GEMV / Skinny GEMM (B in {1, 2, 4, 8}, FP32 accumulation, K % 1024 == 0)
// ============================================================================
// Shared tile helper (100% bit-identical across occ=4 default and persistent 1 CTA/SM).
// Hoists CTA-uniform tile base pointers & k0 strides onto UDP (UIMAD/UIADD3/UR, #027)
// while keeping per-thread warp/lane offsets minimal and loop-invariant.
template <int B>
__device__ __forceinline__ void gemv_raw_tile_bf16_f32(
    const uint16_t* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ Y,
    int M, int K,
    int tile,
    __nv_bfloat162 (&sx)[B][512]) {
    const int tx   = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int tile_row0 = tile * 8; // CTA-uniform -> UR
    const int row       = tile_row0 + warp;
    const uint32_t* wr_tile_k = reinterpret_cast<const uint32_t*>(
        W + static_cast<size_t>(tile_row0) * K); // CTA-uniform -> UDP UIMAD.WIDE + UIADD3
    const size_t wl_off = ((static_cast<size_t>(warp) * K) >> 1) + (static_cast<size_t>(lane) << 3);
    const int lane_sx   = lane << 3;

    float acc[B];
    #pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 1024) {
        const __nv_bfloat16* x_k0 = X + k0; // CTA-uniform -> UR
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            const uint4* src = reinterpret_cast<const uint4*>(x_k0 + static_cast<size_t>(b) * K);
            uint4* dst = reinterpret_cast<uint4*>(sx[b]);
            if (tx < 128) dst[tx] = src[tx];
        }
        __syncthreads();
        if (row < M) {
            const uint32_t* wr_lane = wr_tile_k + wl_off;
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                int kk = step * 256 + lane_sx;
                uint32_t w[8];
                asm volatile(
                    "ld.global.L1::evict_first.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                    : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]),
                      "=r"(w[4]), "=r"(w[5]), "=r"(w[6]), "=r"(w[7])
                    : "l"(wr_lane + step * 256));
                #pragma unroll
                for (int b = 0; b < B; ++b) {
                    uint4 xv0 = *reinterpret_cast<const uint4*>(sx[b] + kk);
                    uint4 xv1 = *reinterpret_cast<const uint4*>(sx[b] + kk + 4);
                    uint32_t xw[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float2 xf = make_float2(__uint_as_float((xw[j] & 0xFFFFu) << 16),
                                                __uint_as_float(xw[j] & 0xFFFF0000u));
                        acc[b] = dot_bf16x2_f32(w[j], xf, acc[b]);
                    }
                }
            }
        }
        wr_tile_k += 512; // CTA-uniform stride (+2048 B) -> UDP UIADD3
        __syncthreads();
    }
    if (row < M) {
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            float v = acc[b];
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
            if (lane == 0) Y[static_cast<size_t>(b) * M + row] = v;
        }
    }
}

template <int B>
__device__ __forceinline__ void gemv_zplane_tile_bf16_f32(
    const uint32_t* __restrict__ W_lo8,
    const uint32_t* __restrict__ W_mid4,
    const uint32_t* __restrict__ W_hi4,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ Y,
    int M, int K,
    uint32_t bias_sh, uint32_t mode, uint32_t base32,
    int tile,
    __nv_bfloat162 (&sx)[B][512]) {
    const int tx   = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int tile_row0 = tile * 8; // CTA-uniform -> UR
    const int row       = tile_row0 + warp;
    const size_t tile_k = static_cast<size_t>(tile_row0) * K; // CTA-uniform -> UDP UIMAD.WIDE
    const uint32_t* wlo_tile = W_lo8  + (tile_k >> 2);        // CTA-uniform -> UR
    const uint32_t* wmd_tile = W_mid4 + (tile_k >> 3);        // CTA-uniform -> UR
    const uint32_t* whi_tile = W_hi4  + (tile_k >> 3);        // CTA-uniform -> UR
    // Single 32-bit loop-invariant per-thread tile offset (K % 1024 == 0 => wl_lo == wl_m4 << 1;
    // max value < 2^31 for every int K > 0, freeing 6 vector GPRs and eliminating B=8 spills!)
    const uint32_t wl_m4 = static_cast<uint32_t>(
        ((static_cast<uint64_t>(warp) * static_cast<uint32_t>(K)) >> 3) +
        (static_cast<uint32_t>(lane) << 1));
    const int lane_sx    = lane << 3;

    float acc[B];
    #pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 1024) {
        const __nv_bfloat16* x_k0 = X + k0; // CTA-uniform -> UR
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            const uint4* src = reinterpret_cast<const uint4*>(x_k0 + static_cast<size_t>(b) * K);
            uint4* dst = reinterpret_cast<uint4*>(sx[b]);
            if (tx < 128) dst[tx] = src[tx];
        }
        __syncthreads();
        if (row < M) {
            const size_t k_m4        = static_cast<size_t>(k0) >> 3; // CTA-uniform -> UR
            const uint32_t* wlo_k    = wlo_tile + (k_m4 << 1);       // CTA-uniform -> UDP UIADD3
            const uint32_t* wmd_k    = wmd_tile + k_m4;              // CTA-uniform -> UDP UIADD3
            const uint32_t* whi_k    = whi_tile + k_m4;              // CTA-uniform -> UDP UIADD3
            const uint32_t* wlo_lane = wlo_k + (static_cast<size_t>(wl_m4) << 1);
            const uint32_t* wmd_lane = wmd_k + static_cast<size_t>(wl_m4);
            const uint32_t* whi_lane = whi_k + static_cast<size_t>(wl_m4);
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                int kk = step * 256 + lane_sx;
                uint32_t l0, l1, l2, l3, m0, m1, h0, h1;
                // Use .ca.L2::256B on .v4/.v2: ptxas 13.2/13.3 drops .ENL2 on L1::evict_first.{v4,v2}
                // (LDG.E.EF.{128,64}), causing 1-way L2 eviction and losing SM120's 2.5x compressed-L2 window.
                asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
                             : "=r"(l0), "=r"(l1), "=r"(l2), "=r"(l3) : "l"(wlo_lane + step * 128));
                asm volatile("ld.global.ca.L2::256B.v2.b32 {%0,%1}, [%2];"
                             : "=r"(m0), "=r"(m1) : "l"(wmd_lane + step * 64));
                asm volatile("ld.global.ca.L2::256B.v2.b32 {%0,%1}, [%2];"
                             : "=r"(h0), "=r"(h1) : "l"(whi_lane + step * 64));
                uint32_t w[8];
                if (__all_sync(0xffffffff, (h0 | h1) == 0u)) {
                    w[0] = unpack2_fast(l0 & 0xFFFFu, m0 & 0xFFu,         base32);
                    w[1] = unpack2_fast(l0 >> 16,     (m0 >> 8) & 0xFFu,  base32);
                    w[2] = unpack2_fast(l1 & 0xFFFFu, (m0 >> 16) & 0xFFu, base32);
                    w[3] = unpack2_fast(l1 >> 16,     m0 >> 24,           base32);
                    w[4] = unpack2_fast(l2 & 0xFFFFu, m1 & 0xFFu,         base32);
                    w[5] = unpack2_fast(l2 >> 16,     (m1 >> 8) & 0xFFu,  base32);
                    w[6] = unpack2_fast(l3 & 0xFFFFu, (m1 >> 16) & 0xFFu, base32);
                    w[7] = unpack2_fast(l3 >> 16,     m1 >> 24,           base32);
                } else {
                    w[0] = unpack2_full(l0 & 0xFFFFu, m0 & 0xFFu,         h0 & 0xFFu,         bias_sh, mode);
                    w[1] = unpack2_full(l0 >> 16,     (m0 >> 8) & 0xFFu,  (h0 >> 8) & 0xFFu,  bias_sh, mode);
                    w[2] = unpack2_full(l1 & 0xFFFFu, (m0 >> 16) & 0xFFu, (h0 >> 16) & 0xFFu, bias_sh, mode);
                    w[3] = unpack2_full(l1 >> 16,     m0 >> 24,           h0 >> 24,           bias_sh, mode);
                    w[4] = unpack2_full(l2 & 0xFFFFu, m1 & 0xFFu,         h1 & 0xFFu,         bias_sh, mode);
                    w[5] = unpack2_full(l2 >> 16,     (m1 >> 8) & 0xFFu,  (h1 >> 8) & 0xFFu,  bias_sh, mode);
                    w[6] = unpack2_full(l3 & 0xFFFFu, (m1 >> 16) & 0xFFu, (h1 >> 16) & 0xFFu, bias_sh, mode);
                    w[7] = unpack2_full(l3 >> 16,     m1 >> 24,           h1 >> 24,           bias_sh, mode);
                }
                #pragma unroll
                for (int b = 0; b < B; ++b) {
                    uint4 xv0 = *reinterpret_cast<const uint4*>(sx[b] + kk);
                    uint4 xv1 = *reinterpret_cast<const uint4*>(sx[b] + kk + 4);
                    uint32_t xw[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float2 xf = make_float2(__uint_as_float((xw[j] & 0xFFFFu) << 16),
                                                __uint_as_float(xw[j] & 0xFFFF0000u));
                        acc[b] = dot_bf16x2_f32(w[j], xf, acc[b]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (row < M) {
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            float v = acc[b];
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
            if (lane == 0) Y[static_cast<size_t>(b) * M + row] = v;
        }
    }
}

template <int B>
__global__ __launch_bounds__(256, 4)
void gemv_raw_bf16_f32_kernel(const uint16_t* __restrict__ W,
                              const __nv_bfloat16* __restrict__ X,
                              float* __restrict__ Y,
                              int M, int K) {
    __shared__ __nv_bfloat162 sx[B][512];
    gemv_raw_tile_bf16_f32<B>(W, X, Y, M, K, static_cast<int>(blockIdx.x), sx);
}

template <int B>
__global__ __launch_bounds__(256, 4)
void gemv_zplane_bf16_f32_kernel(const uint32_t* __restrict__ W_lo8,
                                 const uint32_t* __restrict__ W_mid4,
                                 const uint32_t* __restrict__ W_hi4,
                                 const __nv_bfloat16* __restrict__ X,
                                 float* __restrict__ Y,
                                 int M, int K,
                                 uint32_t bias_sh, uint32_t mode, uint32_t base32) {
    __shared__ __nv_bfloat162 sx[B][512];
    gemv_zplane_tile_bf16_f32<B>(W_lo8, W_mid4, W_hi4, X, Y, M, K, bias_sh, mode, base32,
                                 static_cast<int>(blockIdx.x), sx);
}

// ============================================================================
// RD7 #026: Opt-in Persistent 1 CTA/SM GEMV Variants (Co-Scheduled Decode QoS)
// ============================================================================
// Launched with gridDim.x = min((M+7)/8, sm_count) and a dynamic SMEM residency
// floor (> 50% of SM SMEM) so hardware residency is strictly 1 CTA/SM. Prevents
// GigaThread greedy-drain pile-up (4.69-4.88x -> 1.00-1.05x) when latency-critical
// decode queues behind saturating prefill on a shared CUDA context.
template <int B>
__global__ __launch_bounds__(256, 1)
void gemv_raw_bf16_f32_persistent_1cta_kernel(const uint16_t* __restrict__ W,
                                              const __nv_bfloat16* __restrict__ X,
                                              float* __restrict__ Y,
                                              int M, int K) {
    __shared__ __nv_bfloat162 sx[B][512];
    const int num_tiles = (M + 7) >> 3;
    const int gstride   = static_cast<int>(gridDim.x);
    for (int tile = static_cast<int>(blockIdx.x); tile < num_tiles; tile += gstride) {
        gemv_raw_tile_bf16_f32<B>(W, X, Y, M, K, tile, sx);
    }
}

template <int B>
__global__ __launch_bounds__(256, 1)
void gemv_zplane_bf16_f32_persistent_1cta_kernel(const uint32_t* __restrict__ W_lo8,
                                                 const uint32_t* __restrict__ W_mid4,
                                                 const uint32_t* __restrict__ W_hi4,
                                                 const __nv_bfloat16* __restrict__ X,
                                                 float* __restrict__ Y,
                                                 int M, int K,
                                                 uint32_t bias_sh, uint32_t mode, uint32_t base32) {
    __shared__ __nv_bfloat162 sx[B][512];
    const int num_tiles = (M + 7) >> 3;
    const int gstride   = static_cast<int>(gridDim.x);
    for (int tile = static_cast<int>(blockIdx.x); tile < num_tiles; tile += gstride) {
        gemv_zplane_tile_bf16_f32<B>(W_lo8, W_mid4, W_hi4, X, Y, M, K, bias_sh, mode, base32,
                                     tile, sx);
    }
}

inline bool gemv_persistent_1cta_enabled() {
    const char* v = getenv("ZPLANE_GEMV_PERSISTENT_1CTA");
    return v != nullptr && v[0] != '\0' && atoi(v) != 0;
}

// Compute and configure the minimum dynamic SMEM floor guaranteeing active_blocks == 1 CTA/SM
// across SM120 (100 KiB/SM), B200, and B300 (228 KiB/SM) via cudaOccupancyMaxActiveBlocksPerMultiprocessor.
template <typename KernelFn>
inline size_t compute_1cta_per_sm_dyn_smem(KernelFn kernel, int dev, int* out_active_blocks = nullptr) {
    cudaFuncAttributes attr = {};
    ZPLANE_CHECK_CUDA(cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(kernel)));
    int smem_per_sm = 0, smem_optin = 0;
    ZPLANE_CHECK_CUDA(cudaDeviceGetAttribute(&smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
    ZPLANE_CHECK_CUDA(cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));

    size_t target_total = (static_cast<size_t>(smem_per_sm) / 2u + 1024u + 1023u) & ~size_t(1023u);
    size_t max_total    = static_cast<size_t>(smem_optin);
    if (target_total > max_total) target_total = max_total;
    size_t dyn_smem = (target_total > attr.sharedSizeBytes) ? (target_total - attr.sharedSizeBytes) : 0u;

    if (dyn_smem > 0) {
        ZPLANE_CHECK_CUDA(cudaFuncSetAttribute(
            reinterpret_cast<const void*>(kernel),
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(dyn_smem)));
    }
    int active_blocks = 0;
    ZPLANE_CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active_blocks, reinterpret_cast<const void*>(kernel), 256, dyn_smem));
    while (active_blocks > 1 && (dyn_smem + attr.sharedSizeBytes + 1024u) <= max_total) {
        dyn_smem += 1024u;
        ZPLANE_CHECK_CUDA(cudaFuncSetAttribute(
            reinterpret_cast<const void*>(kernel),
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(dyn_smem)));
        ZPLANE_CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &active_blocks, reinterpret_cast<const void*>(kernel), 256, dyn_smem));
    }
    if (out_active_blocks) *out_active_blocks = active_blocks;
    return dyn_smem;
}

template <int B>
inline void launch_gemv_raw_bf16_f32(const uint16_t* W,
                                     const __nv_bfloat16* X,
                                     float* Y,
                                     int M, int K,
                                     bool persistent_1cta = gemv_persistent_1cta_enabled(),
                                     cudaStream_t stream = nullptr) {
    const int grd = (M + 7) / 8;
    if (!persistent_1cta) {
        gemv_raw_bf16_f32_kernel<B><<<grd, 256, 0, stream>>>(W, X, Y, M, K);
        return;
    }
    static int cached_dev = -1, cached_sm = 0;
    static size_t cached_dyn_smem = 0;
    int dev = 0;
    ZPLANE_CHECK_CUDA(cudaGetDevice(&dev));
    if (dev != cached_dev) {
        ZPLANE_CHECK_CUDA(cudaDeviceGetAttribute(&cached_sm, cudaDevAttrMultiProcessorCount, dev));
        cached_dyn_smem = compute_1cta_per_sm_dyn_smem(gemv_raw_bf16_f32_persistent_1cta_kernel<B>, dev);
        cached_dev = dev;
    }
    const int pgrid = (grd < cached_sm) ? grd : cached_sm;
    gemv_raw_bf16_f32_persistent_1cta_kernel<B><<<pgrid, 256, cached_dyn_smem, stream>>>(W, X, Y, M, K);
}

template <int B>
inline void launch_gemv_zplane_bf16_f32(const uint32_t* W_lo8,
                                        const uint32_t* W_mid4,
                                        const uint32_t* W_hi4,
                                        const __nv_bfloat16* X,
                                        float* Y,
                                        int M, int K,
                                        uint32_t bias_sh, uint32_t mode, uint32_t base32,
                                        bool persistent_1cta = gemv_persistent_1cta_enabled(),
                                        cudaStream_t stream = nullptr) {
    const int grd = (M + 7) / 8;
    if (!persistent_1cta) {
        gemv_zplane_bf16_f32_kernel<B><<<grd, 256, 0, stream>>>(
            W_lo8, W_mid4, W_hi4, X, Y, M, K, bias_sh, mode, base32);
        return;
    }
    static int cached_dev = -1, cached_sm = 0;
    static size_t cached_dyn_smem = 0;
    int dev = 0;
    ZPLANE_CHECK_CUDA(cudaGetDevice(&dev));
    if (dev != cached_dev) {
        ZPLANE_CHECK_CUDA(cudaDeviceGetAttribute(&cached_sm, cudaDevAttrMultiProcessorCount, dev));
        cached_dyn_smem = compute_1cta_per_sm_dyn_smem(gemv_zplane_bf16_f32_persistent_1cta_kernel<B>, dev);
        cached_dev = dev;
    }
    const int pgrid = (grd < cached_sm) ? grd : cached_sm;
    gemv_zplane_bf16_f32_persistent_1cta_kernel<B><<<pgrid, 256, cached_dyn_smem, stream>>>(
        W_lo8, W_mid4, W_hi4, X, Y, M, K, bias_sh, mode, base32);
}

// ============================================================================
// Dynamic GPU BF16 KV-Cache Read + Write (coalesced 512 B/warp L2-ROP stores)
// ============================================================================
__global__ void kv_write_raw_kernel(const uint4* __restrict__ src_bf16,
                                    uint4* __restrict__ dst_raw,
                                    size_t n_u4) {
    const size_t st   = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint32_t tx = threadIdx.x;
    for (size_t base = static_cast<size_t>(blockIdx.x) * blockDim.x; base < n_u4; base += st) {
        if (base + tx >= n_u4) break;
        const uint4* sb = src_bf16 + base; // CTA-uniform -> UDP
        uint4*       db = dst_raw  + base; // CTA-uniform -> UDP
        uint4 v = sb[tx];
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                     :: "l"(db + tx), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
    }
}

__global__ void kv_write_zplane_kernel(const uint32_t* __restrict__ src_bf16,
                                       uint32_t* __restrict__ dst_lo8,
                                       uint32_t* __restrict__ dst_mid4,
                                       uint32_t* __restrict__ dst_hi4,
                                       size_t n_groups32,
                                       uint32_t bias_sh, uint32_t mode) {
    // 32 BF16/thread -> 32B lo8 + 16B mid4 + 16B hi4 (512B contiguous/warp on hi4!)
    const size_t st   = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint32_t tx = threadIdx.x;
    const size_t tx16 = static_cast<size_t>(tx) << 4;
    const size_t tx8  = static_cast<size_t>(tx) << 3;
    const size_t tx4  = static_cast<size_t>(tx) << 2;
    for (size_t base = static_cast<size_t>(blockIdx.x) * blockDim.x; base < n_groups32; base += st) {
        if (base + tx >= n_groups32) break;
        const uint32_t* sb  = src_bf16 + (base << 4); // CTA-uniform -> UDP
        uint32_t*       lb  = dst_lo8  + (base << 3); // CTA-uniform -> UDP
        uint32_t*       mb  = dst_mid4 + (base << 2); // CTA-uniform -> UDP
        uint32_t*       hb  = dst_hi4  + (base << 2); // CTA-uniform -> UDP
        const uint32_t* sp  = sb + tx16;
        uint32_t lo[8], mid[4], hi[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t m_w = 0, h_w = 0, l_w0 = 0, l_w1 = 0;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t pair = sp[q * 4 + p];
                uint32_t u0 = pair & 0xFFFFu, u1 = pair >> 16;
                uint32_t ms0 = ((u0 & 0x7FFFu) + bias_sh) & 0x7FFFu;
                uint32_t ms1 = ((u1 & 0x7FFFu) + bias_sh) & 0x7FFFu;
                uint32_t b_lo = (ms0 & 0xFFu) | ((ms1 & 0xFFu) << 8);
                if (p < 2) l_w0 |= (b_lo << (p * 16));
                else       l_w1 |= (b_lo << ((p - 2) * 16));
                uint32_t m0 = ((ms0 >> 8) & 7u) | ((u0 >> 12) & 8u);
                uint32_t m1 = ((ms1 >> 8) & 7u) | ((u1 >> 12) & 8u);
                uint32_t h0 = ((ms0 >> 11) & 15u) ^ mode;
                uint32_t h1 = ((ms1 >> 11) & 15u) ^ mode;
                m_w |= ((m0 | (m1 << 4)) << (p * 8));
                h_w |= ((h0 | (h1 << 4)) << (p * 8));
            }
            lo[q * 2] = l_w0; lo[q * 2 + 1] = l_w1;
            mid[q] = m_w; hi[q] = h_w;
        }
        uint4* lp = reinterpret_cast<uint4*>(lb + tx8);
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(lp),     "r"(lo[0]), "r"(lo[1]), "r"(lo[2]), "r"(lo[3]));
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(lp + 1), "r"(lo[4]), "r"(lo[5]), "r"(lo[6]), "r"(lo[7]));
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(mb + tx4), "r"(mid[0]), "r"(mid[1]), "r"(mid[2]), "r"(mid[3]));
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(hb + tx4), "r"(hi[0]),  "r"(hi[1]),  "r"(hi[2]),  "r"(hi[3]));
    }
}

__global__ void kv_read_raw_hash_kernel(const uint32_t* __restrict__ p, size_t n_groups32, uint64_t* out) {
    const size_t st   = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint32_t tx = threadIdx.x;
    const size_t tx16 = static_cast<size_t>(tx) << 4;
    uint64_t h = 0;
    for (size_t base = static_cast<size_t>(blockIdx.x) * blockDim.x; base < n_groups32; base += st) {
        if (base + tx >= n_groups32) break;
        const uint32_t* pb = p + (base << 4); // CTA-uniform -> UDP
        const uint32_t* pt = pb + tx16;
        uint32_t a[8], b[8];
        asm volatile("ld.global.L1::evict_first.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]),"=r"(a[4]),"=r"(a[5]),"=r"(a[6]),"=r"(a[7])
                     : "l"(pt));
        asm volatile("ld.global.L1::evict_first.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=r"(b[0]),"=r"(b[1]),"=r"(b[2]),"=r"(b[3]),"=r"(b[4]),"=r"(b[5]),"=r"(b[6]),"=r"(b[7])
                     : "l"(pt + 8));
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            h ^= (static_cast<uint64_t>(a[i]) * 0x9e3779b97f4a7c15ULL) ^ (static_cast<uint64_t>(b[i]) << 17);
    }
    for (int off = 16; off > 0; off >>= 1) h ^= __shfl_down_sync(0xffffffff, h, off);
    if ((threadIdx.x & 31) == 0)
        atomicXor(reinterpret_cast<unsigned long long*>(&out[blockIdx.x & 255]), static_cast<unsigned long long>(h));
}

__global__ void kv_read_zplane_hash_kernel(const uint32_t* __restrict__ wlo,
                                           const uint32_t* __restrict__ wmid,
                                           const uint32_t* __restrict__ whi,
                                           size_t n_groups32,
                                           uint32_t bias_sh, uint32_t mode, uint32_t base32,
                                           uint64_t* out) {
    const size_t st   = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint32_t tx = threadIdx.x;
    const size_t tx8  = static_cast<size_t>(tx) << 3;
    const size_t tx4  = static_cast<size_t>(tx) << 2;
    uint64_t hh = 0;
    for (size_t base = static_cast<size_t>(blockIdx.x) * blockDim.x; base < n_groups32; base += st) {
        if (base + tx >= n_groups32) break;
        const uint32_t* lb = wlo  + (base << 3); // CTA-uniform -> UDP
        const uint32_t* mb = wmid + (base << 2); // CTA-uniform -> UDP
        const uint32_t* hb = whi  + (base << 2); // CTA-uniform -> UDP
        uint32_t l[8], m[4], hi[4];
        asm volatile("ld.global.L1::evict_first.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=r"(l[0]),"=r"(l[1]),"=r"(l[2]),"=r"(l[3]),"=r"(l[4]),"=r"(l[5]),"=r"(l[6]),"=r"(l[7])
                     : "l"(lb + tx8));
        // .v4 loads use .ca.L2::256B to avoid ptxas dropping .ENL2 (Notes #014/#021); .v8 above keeps .ENL2.
        asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(m[0]),"=r"(m[1]),"=r"(m[2]),"=r"(m[3]) : "l"(mb + tx4));
        asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(hi[0]),"=r"(hi[1]),"=r"(hi[2]),"=r"(hi[3]) : "l"(hb + tx4));
        bool allz = __all_sync(0xffffffff, (hi[0] | hi[1] | hi[2] | hi[3]) == 0u);
        uint32_t r[16];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t l0 = l[q * 2], l1 = l[q * 2 + 1], mq = m[q], hq = hi[q];
            if (allz) {
                r[q * 4 + 0] = unpack2_fast(l0 & 0xFFFFu, mq & 0xFFu,         base32);
                r[q * 4 + 1] = unpack2_fast(l0 >> 16,     (mq >> 8) & 0xFFu,  base32);
                r[q * 4 + 2] = unpack2_fast(l1 & 0xFFFFu, (mq >> 16) & 0xFFu, base32);
                r[q * 4 + 3] = unpack2_fast(l1 >> 16,     mq >> 24,           base32);
            } else {
                r[q * 4 + 0] = unpack2_full(l0 & 0xFFFFu, mq & 0xFFu,         hq & 0xFFu,         bias_sh, mode);
                r[q * 4 + 1] = unpack2_full(l0 >> 16,     (mq >> 8) & 0xFFu,  (hq >> 8) & 0xFFu,  bias_sh, mode);
                r[q * 4 + 2] = unpack2_full(l1 & 0xFFFFu, (mq >> 16) & 0xFFu, (hq >> 16) & 0xFFu, bias_sh, mode);
                r[q * 4 + 3] = unpack2_full(l1 >> 16,     mq >> 24,           hq >> 24,           bias_sh, mode);
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            hh ^= (static_cast<uint64_t>(r[i]) * 0x9e3779b97f4a7c15ULL) ^ (static_cast<uint64_t>(r[i + 8]) << 17);
    }
    for (int off = 16; off > 0; off >>= 1) hh ^= __shfl_down_sync(0xffffffff, hh, off);
    if ((threadIdx.x & 31) == 0)
        atomicXor(reinterpret_cast<unsigned long long*>(&out[blockIdx.x & 255]), static_cast<unsigned long long>(hh));
}

} // namespace zplane

#ifndef ZPLANE_NO_MAIN

static inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void fill_realistic_llm_bf16(std::vector<uint16_t>& dst, float sigma, uint64_t seed) {
    uint64_t rng = seed;
    constexpr double kTwoPi = 6.28318530717958647692;
    for (size_t i = 0; i < dst.size(); i += 2) {
        // Continuous Box-Muller Gaussian N(0, sigma^2) matching real trained BF16 LLM weights
        // (no discrete exact-zero grid artifacts) + ~0.01% heavy-tail outliers exercising fallback path.
        double u1 = (static_cast<double>(splitmix64(rng) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        double u2 = static_cast<double>(splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0);
        double rad = std::sqrt(-2.0 * std::log(u1)) * sigma;
        float v0 = static_cast<float>(rad * std::cos(kTwoPi * u2));
        float v1 = static_cast<float>(rad * std::sin(kTwoPi * u2));
        if ((splitmix64(rng) & 0x3FFFu) == 0) v0 *= 6.0f;
        __nv_bfloat16 b0 = __float2bfloat16(v0);
        memcpy(&dst[i], &b0, 2);
        if (i + 1 < dst.size()) {
            __nv_bfloat16 b1 = __float2bfloat16(v1);
            memcpy(&dst[i + 1], &b1, 2);
        }
    }
}

int main(int argc, char** argv) {
    using namespace zplane;
    bool verify_only = false;
    bool persistent_1cta = gemv_persistent_1cta_enabled();
    std::string weight_path;
    int custom_m = 65536, custom_k = 5120;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--verify-only") == 0) verify_only = true;
        else if (strcmp(argv[i], "--persistent-1cta") == 0) persistent_1cta = true;
        else if (strcmp(argv[i], "--weights") == 0 && i + 1 < argc) weight_path = argv[++i];
        else if (strcmp(argv[i], "--M") == 0 && i + 1 < argc) custom_m = atoi(argv[++i]);
        else if (strcmp(argv[i], "--K") == 0 && i + 1 < argc) custom_k = atoi(argv[++i]);
    }

    ensure_driver_init();
    int dev = 0;
    ZPLANE_CHECK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp dp;
    ZPLANE_CHECK_CUDA(cudaGetDeviceProperties(&dp, dev));
    printf("Device %d: %s (SM %d.%d, %d SMs, L2=%.1f MiB)%s\n",
           dev, dp.name, dp.major, dp.minor, dp.multiProcessorCount, dp.l2CacheSize / (1024.0 * 1024.0),
           persistent_1cta ? " [ZPLANE_GEMV_PERSISTENT_1CTA=1]" : "");

    cublasHandle_t blas;
    ZPLANE_CHECK_BLAS(cublasCreate(&blas));
    ColdL2Flusher flusher;
    flusher.init(verify_only ? 16ULL * 1024 * 1024 : 512ULL * 1024 * 1024);

    auto bench_cold = [&](auto fn, int reps) -> double {
        std::vector<float> ts;
        cudaEvent_t s, e;
        ZPLANE_CHECK_CUDA(cudaEventCreate(&s));
        ZPLANE_CHECK_CUDA(cudaEventCreate(&e));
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
        ZPLANE_CHECK_CUDA(cudaEventDestroy(s));
        ZPLANE_CHECK_CUDA(cudaEventDestroy(e));
        std::sort(ts.begin(), ts.end());
        return ts[ts.size() / 2];
    };

    struct Spec { std::string name; std::string path; int M; int K; float sigma; };
    std::vector<Spec> specs;
    if (!weight_path.empty()) {
        specs.push_back({"custom", weight_path, custom_m, custom_k, 0.02f});
    } else if (verify_only) {
        specs.push_back({"verify_4096x4096", "", 4096, 4096, 0.02f});
    } else {
        specs.push_back({"LLM lm_head 65536x5120 (640 MiB)", "", 65536, 5120, 0.02f});
        specs.push_back({"LLM embed 248320x1024 (485 MiB)",  "", 248320, 1024, 0.02f});
        specs.push_back({"LLM o_proj 4096x16384 (128 MiB)",  "", 4096, 16384, 0.02f});
        specs.push_back({"LLM gate_proj 12288x4096 (96 MiB)","", 12288, 4096, 0.02f});
    }

    printf("\n=== ZERO-PLANE 12+4 BF16 GEMV (B=1..8) vs cuBLAS & RAW LDG.256 (COLD-L2) ===\n");
    for (size_t si = 0; si < specs.size(); ++si) {
        const auto& sp = specs[si];
        size_t n_elem = static_cast<size_t>(sp.M) * sp.K;
        std::vector<uint16_t> h_W(n_elem);
        if (!sp.path.empty()) {
            FILE* fp = fopen(sp.path.c_str(), "rb");
            if (!fp) { fprintf(stderr, "Cannot open %s\n", sp.path.c_str()); exit(1); }
            size_t nr = fread(h_W.data(), 2, n_elem, fp);
            fclose(fp);
            if (nr < n_elem) { fprintf(stderr, "Short read (%zu < %zu) on %s\n", nr, n_elem, sp.path.c_str()); exit(1); }
        } else {
            fill_realistic_llm_bf16(h_W, sp.sigma, 0xCAFE0001ULL + si);
        }

        Bf16Calibration cal = calibrate_bf16(h_W.data(), n_elem);
        std::vector<uint8_t> h_lo8(n_elem), h_mid4(n_elem / 2), h_hi4(n_elem / 2);
        pack_bf16_zplane_host(h_W.data(), n_elem, cal, h_lo8.data(), h_mid4.data(), h_hi4.data());

        VmmBuffer d_W  = alloc_vmm(n_elem * 2, false);
        VmmBuffer d_lo = alloc_vmm(n_elem, false);
        VmmBuffer d_md = alloc_vmm(n_elem / 2, false);
        VmmBuffer d_hu = alloc_vmm(n_elem / 2, false);
        VmmBuffer d_hc = alloc_vmm(n_elem / 2, true, true);

        ZPLANE_CHECK_CUDA(cudaMemcpy(d_W.data(),  h_W.data(),    n_elem * 2, cudaMemcpyHostToDevice));
        ZPLANE_CHECK_CUDA(cudaMemcpy(d_lo.data(), h_lo8.data(),  n_elem,     cudaMemcpyHostToDevice));
        ZPLANE_CHECK_CUDA(cudaMemcpy(d_md.data(), h_mid4.data(), n_elem / 2, cudaMemcpyHostToDevice));
        ZPLANE_CHECK_CUDA(cudaMemcpy(d_hu.data(), h_hi4.data(),  n_elem / 2, cudaMemcpyHostToDevice));
        // CRITICAL: write COMP_GENERIC=1 via GPU SM L2-ROP path!
        write_via_sm(d_hu.data(), d_hc, n_elem / 2);
        ZPLANE_CHECK_CUDA(cudaDeviceSynchronize());

        __nv_bfloat16* d_X = nullptr;
        float *d_Yraw = nullptr, *d_Yzp = nullptr, *d_Yblas = nullptr;
        ZPLANE_CHECK_CUDA(cudaMalloc(&d_X, 8 * sp.K * 2));
        ZPLANE_CHECK_CUDA(cudaMalloc(&d_Yraw,  8 * sp.M * 4));
        ZPLANE_CHECK_CUDA(cudaMalloc(&d_Yzp,   8 * sp.M * 4));
        ZPLANE_CHECK_CUDA(cudaMalloc(&d_Yblas, 8 * sp.M * 4));

        std::vector<__nv_bfloat16> h_X(8 * sp.K);
        uint64_t rng = 0x12345 + si;
        for (int i = 0; i < 8 * sp.K; ++i)
            h_X[i] = __float2bfloat16((static_cast<int>(splitmix64(rng) & 1023) - 512) / 512.0f);
        ZPLANE_CHECK_CUDA(cudaMemcpy(d_X, h_X.data(), 8 * sp.K * 2, cudaMemcpyHostToDevice));

        double gb = static_cast<double>(n_elem * 2) / 1e9;
        printf("\n[%s] shape=[%d x %d] (%.1f MiB) | calib: bias=%u mode=%u | elem0=%.2f%% 128B-zero=%.2f%% | granted_comp=%d | VRAM_delta=0 B\n",
               sp.name.c_str(), sp.M, sp.K, (n_elem * 2) / (1024.0 * 1024.0),
               cal.bias, cal.mode, cal.elem_zero_pct, cal.line128_zero_pct, d_hc.granted_comp);

        float alpha = 1.0f, beta = 0.0f;
        int batches[4] = {1, 2, 4, 8};
        int nb = verify_only ? 2 : 4;
        for (int bi = 0; bi < nb; ++bi) {
            int B = batches[bi];
            auto run_raw = [&]() {
                if      (B == 1) launch_gemv_raw_bf16_f32<1>(d_W.as<uint16_t>(), d_X, d_Yraw, sp.M, sp.K, persistent_1cta);
                else if (B == 2) launch_gemv_raw_bf16_f32<2>(d_W.as<uint16_t>(), d_X, d_Yraw, sp.M, sp.K, persistent_1cta);
                else if (B == 4) launch_gemv_raw_bf16_f32<4>(d_W.as<uint16_t>(), d_X, d_Yraw, sp.M, sp.K, persistent_1cta);
                else             launch_gemv_raw_bf16_f32<8>(d_W.as<uint16_t>(), d_X, d_Yraw, sp.M, sp.K, persistent_1cta);
            };
            auto run_zp = [&](const VmmBuffer& hbuf) {
                uint32_t bsh = cal.bias_sh(), b32 = cal.base32();
                if      (B == 1) launch_gemv_zplane_bf16_f32<1>(d_lo.as<uint32_t>(), d_md.as<uint32_t>(), hbuf.as<uint32_t>(), d_X, d_Yzp, sp.M, sp.K, bsh, cal.mode, b32, persistent_1cta);
                else if (B == 2) launch_gemv_zplane_bf16_f32<2>(d_lo.as<uint32_t>(), d_md.as<uint32_t>(), hbuf.as<uint32_t>(), d_X, d_Yzp, sp.M, sp.K, bsh, cal.mode, b32, persistent_1cta);
                else if (B == 4) launch_gemv_zplane_bf16_f32<4>(d_lo.as<uint32_t>(), d_md.as<uint32_t>(), hbuf.as<uint32_t>(), d_X, d_Yzp, sp.M, sp.K, bsh, cal.mode, b32, persistent_1cta);
                else             launch_gemv_zplane_bf16_f32<8>(d_lo.as<uint32_t>(), d_md.as<uint32_t>(), hbuf.as<uint32_t>(), d_X, d_Yzp, sp.M, sp.K, bsh, cal.mode, b32, persistent_1cta);
            };
            auto run_blas = [&]() {
                ZPLANE_CHECK_BLAS(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, sp.M, B, sp.K,
                                               &alpha, d_W.data(), CUDA_R_16BF, sp.K,
                                               d_X, CUDA_R_16BF, sp.K,
                                               &beta, d_Yblas, CUDA_R_32F, sp.M,
                                               CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            };

            run_raw(); run_zp(d_hc); run_blas();
            ZPLANE_CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<float> y0(B * sp.M), y1(B * sp.M), yb(B * sp.M);
            ZPLANE_CHECK_CUDA(cudaMemcpy(y0.data(), d_Yraw,  B * sp.M * 4, cudaMemcpyDeviceToHost));
            ZPLANE_CHECK_CUDA(cudaMemcpy(y1.data(), d_Yzp,   B * sp.M * 4, cudaMemcpyDeviceToHost));
            ZPLANE_CHECK_CUDA(cudaMemcpy(yb.data(), d_Yblas, B * sp.M * 4, cudaMemcpyDeviceToHost));
            int bit_diffs = 0; double max_abs = 0.0, max_ref = 1e-12;
            for (size_t i = 0; i < y0.size(); ++i) {
                if (memcmp(&y0[i], &y1[i], 4) != 0) bit_diffs++;
                max_abs = std::max(max_abs, fabs(static_cast<double>(y1[i]) - static_cast<double>(yb[i])));
                max_ref = std::max(max_ref, fabs(static_cast<double>(yb[i])));
            }
            if (bit_diffs != 0) { fprintf(stderr, "FAIL: bit_diffs=%d\n", bit_diffs); exit(2); }
            if (verify_only) {
                printf("  Verify B=%d: bit_diffs=%d/%zu vs RAW, max_rel_err=%.2e vs cuBLAS [PASS]\n",
                       B, bit_diffs, y0.size(), max_abs / max_ref);
                continue;
            }
            int reps = 15;
            double t_blas = bench_cold(run_blas, reps);
            double t_raw  = bench_cold(run_raw, reps);
            double t_zpu  = bench_cold([&]() { run_zp(d_hu); }, reps);
            double t_zpc  = bench_cold([&]() { run_zp(d_hc); }, reps);
            printf("  B=%d | cuBLAS: %6.1f us (%6.1f GB/s) | RAW: %6.1f us | ZP-NOCMP: %6.1f us | ZP-COMP: %6.1f us (%6.1f GB/s) | vs cuBLAS: %5.3fx | vs RAW: %5.3fx | diffs=%d rel=%.1e\n",
                   B, t_blas * 1e3, gb / (t_blas / 1e3), t_raw * 1e3, t_zpu * 1e3,
                   t_zpc * 1e3, gb / (t_zpc / 1e3), t_blas / t_zpc, t_raw / t_zpc, bit_diffs, max_abs / max_ref);
        }

        free_vmm(d_W); free_vmm(d_lo); free_vmm(d_md); free_vmm(d_hu); free_vmm(d_hc);
        cudaFree(d_X); cudaFree(d_Yraw); cudaFree(d_Yzp); cudaFree(d_Yblas);
    }

    // Dynamic GPU BF16 KV-Cache Read + Write benchmark
    printf("\n=== DYNAMIC GPU BF16 KV-CACHE ZERO-PLANE 12+4 (WRITE + READ, COLD-L2) ===\n");
    std::vector<size_t> kv_sizes = verify_only ? std::vector<size_t>{16ULL} : std::vector<size_t>{256ULL, 512ULL};
    uint64_t* d_hash = nullptr;
    ZPLANE_CHECK_CUDA(cudaMalloc(&d_hash, 256 * sizeof(uint64_t)));
    int fblk = dp.multiProcessorCount * 8;

    for (size_t kv_mb : kv_sizes) {
        size_t kv_bytes = kv_mb * 1024 * 1024;
        size_t n_u16 = kv_bytes / 2;
        std::vector<uint16_t> h_kv(n_u16);
        fill_realistic_llm_bf16(h_kv, 0.25f, 0x55551111ULL + kv_mb);
        Bf16Calibration cal = calibrate_bf16(h_kv.data(), n_u16);

        VmmBuffer d_src = alloc_vmm(kv_bytes, false);
        VmmBuffer d_raw = alloc_vmm(kv_bytes, false);
        VmmBuffer d_lo  = alloc_vmm(kv_bytes / 2, false);
        VmmBuffer d_md  = alloc_vmm(kv_bytes / 4, false);
        VmmBuffer d_hu  = alloc_vmm(kv_bytes / 4, false);
        VmmBuffer d_hc  = alloc_vmm(kv_bytes / 4, true, true);
        ZPLANE_CHECK_CUDA(cudaMemcpy(d_src.data(), h_kv.data(), kv_bytes, cudaMemcpyHostToDevice));
        ZPLANE_CHECK_CUDA(cudaMemset(d_hc.data(), 0xA5, kv_bytes / 4)); // poison before dynamic GPU write

        size_t ng32 = n_u16 / 32;
        uint32_t bsh = cal.bias_sh(), b32 = cal.base32();

        kv_write_raw_kernel<<<fblk, 256>>>(d_src.as<uint4>(), d_raw.as<uint4>(), kv_bytes / 16);
        kv_write_zplane_kernel<<<fblk, 256>>>(d_src.as<uint32_t>(), d_lo.as<uint32_t>(), d_md.as<uint32_t>(), d_hc.as<uint32_t>(), ng32, bsh, cal.mode);
        ZPLANE_CHECK_CUDA(cudaDeviceSynchronize());

        uint64_t h0[256], h1[256];
        ZPLANE_CHECK_CUDA(cudaMemset(d_hash, 0, 256 * 8));
        kv_read_raw_hash_kernel<<<fblk, 256>>>(d_raw.as<uint32_t>(), ng32, d_hash);
        ZPLANE_CHECK_CUDA(cudaMemcpy(h0, d_hash, 256 * 8, cudaMemcpyDeviceToHost));
        ZPLANE_CHECK_CUDA(cudaMemset(d_hash, 0, 256 * 8));
        kv_read_zplane_hash_kernel<<<fblk, 256>>>(d_lo.as<uint32_t>(), d_md.as<uint32_t>(), d_hc.as<uint32_t>(), ng32, bsh, cal.mode, b32, d_hash);
        ZPLANE_CHECK_CUDA(cudaMemcpy(h1, d_hash, 256 * 8, cudaMemcpyDeviceToHost));
        bool exact = (memcmp(h0, h1, 256 * 8) == 0);
        if (!exact) { fprintf(stderr, "FAIL: KV-cache hash mismatch!\n"); exit(2); }

        if (verify_only) {
            printf("  Verify KV %zu MiB (bias=%u mode=%u, 128B-zero=%.1f%%): BIT-EXACT [PASS]\n",
                   kv_mb, cal.bias, cal.mode, cal.line128_zero_pct);
        } else {
            double tw_raw = bench_cold([&]() { kv_write_raw_kernel<<<fblk, 256>>>(d_src.as<uint4>(), d_raw.as<uint4>(), kv_bytes / 16); }, 11);
            double tw_zpc = bench_cold([&]() { kv_write_zplane_kernel<<<fblk, 256>>>(d_src.as<uint32_t>(), d_lo.as<uint32_t>(), d_md.as<uint32_t>(), d_hc.as<uint32_t>(), ng32, bsh, cal.mode); }, 11);
            double tr_raw = bench_cold([&]() { kv_read_raw_hash_kernel<<<fblk, 256>>>(d_raw.as<uint32_t>(), ng32, d_hash); }, 15);
            double tr_zpu = bench_cold([&]() { kv_read_zplane_hash_kernel<<<fblk, 256>>>(d_lo.as<uint32_t>(), d_md.as<uint32_t>(), d_hu.as<uint32_t>(), ng32, bsh, cal.mode, b32, d_hash); }, 15);
            double tr_zpc = bench_cold([&]() { kv_read_zplane_hash_kernel<<<fblk, 256>>>(d_lo.as<uint32_t>(), d_md.as<uint32_t>(), d_hc.as<uint32_t>(), ng32, bsh, cal.mode, b32, d_hash); }, 15);
            double gb = static_cast<double>(kv_bytes) / 1e9;
            printf("  KV %3zu MiB (bias=%u mode=%u, 128B-zero=%.1f%%) | WRITE raw:%6.1f zp-c:%6.1f GB/s (%5.3fx) | READ raw:%6.1f zp-u:%6.1f zp-c:%6.1f GB/s (%5.3fx) | BIT-EXACT\n",
                   kv_mb, cal.bias, cal.mode, cal.line128_zero_pct,
                   2.0 * gb / (tw_raw / 1e3), 2.0 * gb / (tw_zpc / 1e3), tw_raw / tw_zpc,
                   gb / (tr_raw / 1e3), gb / (tr_zpu / 1e3), gb / (tr_zpc / 1e3), tr_raw / tr_zpc);
        }

        free_vmm(d_src); free_vmm(d_raw); free_vmm(d_lo); free_vmm(d_md); free_vmm(d_hu); free_vmm(d_hc);
    }

    cudaFree(d_hash);
    flusher.destroy();
    cublasDestroy(blas);
    return 0;
}
#endif
