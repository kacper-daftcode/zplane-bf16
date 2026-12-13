// test_bitexact.cu — Exhaustive Bit-Exact Bijection & End-to-End Kernel Verification Suite
//
// Proves 0 bit differences across:
//   1. ALL 65,536 BF16 values x 16 biases x 15 modes = 15,728,640 Zero-Plane 12+4 roundtrips on GPU
//      (covering +/-0, subnormals, normals, +/-Inf, and all NaNs; both fast-path and full-path!)
//   2. 1,048,576 FP32 values (including all IEEE-754 corner cases) across Zero-Plane 24+8 & 28+4
//   3. End-to-end Zero-Plane 12+4 BF16 GEMV (B=1,2,4,8) vs RAW BF16 GEMV (0 bit diffs)
//   4. End-to-end dynamic GPU BF16 KV-cache Write + Read (0 bit diffs)
//   5. End-to-end Zero-Plane 24+8 and 28+4 FP32 FusedAdamW vs RAW FP32 AdamW (10 steps, 0 bit diffs)
//   6. Fail-closed single-GPU P2P CUDA 700 guardrail on CU_MEM_ALLOCATION_COMP_GENERIC = 1 handles (Note #010)
//   7. RD7 #026 Persistent 1 CTA/SM BF16 GEMV (B=1,2,4,8; multi-wave & sub-chip tails; active_blocks==1) vs baseline (0 bit diffs)
//   8. RD7 #027 B300 Dual-Die Write Partitioning (live ATOMG.ADD probe + 2-die FusedAdamW ZP-V/ZP-PMV + VMM copy, 0 bit diffs)
//
// License: MIT (see LICENSE)

#define ZPLANE_NO_MAIN
#include "../csrc/zplane_bf16_gemv.cu"
#include "../csrc/zplane_fp32_adamw.cu"

using namespace zplane;

// Exhaustive GPU kernel testing all 65,536 BF16 pairs for a given (bias, mode)
__global__ void test_bf16_bijection_kernel(uint32_t bias, uint32_t mode, uint32_t* err_count) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 32768u) return;

    uint32_t u0 = idx * 2u;
    uint32_t u1 = idx * 2u + 1u;
    uint32_t bias_sh = bias << 7;
    uint32_t b16 = (mode << 11) - bias_sh;
    uint32_t base32 = b16 | (b16 << 16);

    uint32_t ms0 = ((u0 & 0x7FFFu) + bias_sh) & 0x7FFFu;
    uint32_t ms1 = ((u1 & 0x7FFFu) + bias_sh) & 0x7FFFu;

    uint32_t lo16 = (ms0 & 0xFFu) | ((ms1 & 0xFFu) << 8);
    uint32_t mid8 = (((ms0 >> 8) & 7u) | ((u0 >> 12) & 8u)) |
                    ((((ms1 >> 8) & 7u) | ((u1 >> 12) & 8u)) << 4);
    uint32_t hi8  = (((ms0 >> 11) & 15u) ^ mode) |
                    ((((ms1 >> 11) & 15u) ^ mode) << 4);

    uint32_t expected = u0 | (u1 << 16);
    uint32_t got_full = unpack2_full(lo16, mid8, hi8, bias_sh, mode);
    if (got_full != expected) atomicAdd(err_count, 1u);

    if (hi8 == 0u) {
        uint32_t got_fast = unpack2_fast(lo16, mid8, base32);
        if (got_fast != expected) atomicAdd(err_count, 1u);
    }
}

// Exhaustive corner-case + random FP32 bijection test for Zero-Plane 24+8 & 28+4
__global__ void test_fp32_bijection_kernel(const uint32_t* __restrict__ in_u32,
                                           size_t n_groups8,
                                           uint32_t bias24, uint32_t mode24,
                                           uint32_t bias28, uint32_t mode28,
                                           uint32_t* err_count) {
    size_t g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= n_groups8) return;

    uint32_t u[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) u[i] = in_u32[g * 8 + i];

    // Test 24+8
    uint32_t m24_32 = mode24 | (mode24 << 8) | (mode24 << 16) | (mode24 << 24);
    uint32_t lo0, lo1, mid, hi, out4[4];
    pack4_fp32_24_8(&u[0], bias24 << 23, m24_32, lo0, lo1, mid, hi);
    unpack4_fp32_24_8(lo0, lo1, mid, hi, bias24 << 23, m24_32, out4);
    for (int i = 0; i < 4; ++i) if (out4[i] != u[i]) atomicAdd(err_count, 1u);
    pack4_fp32_24_8(&u[4], bias24 << 23, m24_32, lo0, lo1, mid, hi);
    unpack4_fp32_24_8(lo0, lo1, mid, hi, bias24 << 23, m24_32, out4);
    for (int i = 0; i < 4; ++i) if (out4[i] != u[4 + i]) atomicAdd(err_count, 1u);

    // Test 28+4
    uint32_t mb = mode28 | (mode28 << 4);
    uint32_t m28_32 = mb | (mb << 8) | (mb << 16) | (mb << 24);
    uint32_t lo[4], md[2], sm4, hi4, out8[8];
    pack8_fp32_28_4(u, bias28 << 23, m28_32, lo, md, sm4, hi4);
    unpack8_fp32_28_4(lo, md, sm4, hi4, bias28 << 23, m28_32, out8);
    for (int i = 0; i < 8; ++i) if (out8[i] != u[i]) atomicAdd(err_count, 1u);
}

static inline uint64_t sm64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

int main() {
    ensure_driver_init();
    int dev = 0;
    ZPLANE_CHECK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp dp;
    ZPLANE_CHECK_CUDA(cudaGetDeviceProperties(&dp, dev));
    printf("Running zplane-bf16 exhaustive bit-exactness suite on Device %d: %s (SM %d.%d)\n",
           dev, dp.name, dp.major, dp.minor);

    uint32_t* d_err = nullptr;
    ZPLANE_CHECK_CUDA(cudaMalloc(&d_err, sizeof(uint32_t)));
    ZPLANE_CHECK_CUDA(cudaMemset(d_err, 0, sizeof(uint32_t)));

    // 1. Exhaustive BF16 12+4 bijection: 65,536 values x 16 biases x 15 modes = 15,728,640 cases
    for (uint32_t bias = 0; bias < 16; ++bias) {
        for (uint32_t mode = 1; mode < 16; ++mode) {
            test_bf16_bijection_kernel<<<128, 256>>>(bias, mode, d_err);
        }
    }
    ZPLANE_CHECK_CUDA(cudaDeviceSynchronize());
    uint32_t h_err = 0;
    ZPLANE_CHECK_CUDA(cudaMemcpy(&h_err, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    printf("  [1/8] Exhaustive BF16 12+4 bijection (15,728,640 cases) : errors = %u [%s]\n",
           h_err, h_err == 0 ? "PASS" : "FAIL");
    if (h_err != 0) return 1;

    // 2. FP32 24+8 & 28+4 bijection across 1,048,576 values including all IEEE-754 special values
    const size_t N_FP32 = 1048576;
    std::vector<uint32_t> h_fp32(N_FP32);
    const uint32_t specials[] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
        0x007FFFFFu, 0x807FFFFFu, 0x00800000u, 0x80800000u,
        0x3F800000u, 0xBF800000u, 0x7F7FFFFFu, 0xFF7FFFFFu,
        0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFC00000u,
        0x7F800001u, 0xFFFFFFFFu, 0x35800000u, 0x36FFFFFFu
    };
    uint64_t rng = 0xDEADBEEF2026ULL;
    for (size_t i = 0; i < N_FP32; ++i) {
        h_fp32[i] = (i < sizeof(specials) / sizeof(specials[0]))
            ? specials[i]
            : static_cast<uint32_t>(sm64(rng));
    }
    uint32_t* d_fp32 = nullptr;
    ZPLANE_CHECK_CUDA(cudaMalloc(&d_fp32, N_FP32 * sizeof(uint32_t)));
    ZPLANE_CHECK_CUDA(cudaMemcpy(d_fp32, h_fp32.data(), N_FP32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    for (uint32_t b28 = 0; b28 < 16; ++b28) {
        test_fp32_bijection_kernel<<<(N_FP32 / 8 + 255) / 256, 256>>>(
            d_fp32, N_FP32 / 8, b28 & 1u, (b28 * 17u) & 0xFFu, b28, (b28 * 7u + 3u) & 15u, d_err);
    }
    ZPLANE_CHECK_CUDA(cudaDeviceSynchronize());
    ZPLANE_CHECK_CUDA(cudaMemcpy(&h_err, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    printf("  [2/8] FP32 24+8 & 28+4 bijection (16M corner+rand cases): errors = %u [%s]\n",
           h_err, h_err == 0 ? "PASS" : "FAIL");
    cudaFree(d_fp32);
    if (h_err != 0) return 1;

    // 3. End-to-end BF16 GEMV (B=1,2,4,8) with COMP_GENERIC=1 VMM + GPU SM writer
    {
        const int M = 2048, K = 2048;
        const size_t NE = static_cast<size_t>(M) * K;
        std::vector<uint16_t> h_W(NE);
        for (size_t i = 0; i < NE; ++i) {
            float v = (static_cast<int>(sm64(rng) & 1023) - 512) * 0.0001f;
            if ((i & 511) == 0) v *= 50.0f; // force full fallback path hits
            __nv_bfloat16 b = __float2bfloat16(v);
            memcpy(&h_W[i], &b, 2);
        }
        Bf16Calibration cal = calibrate_bf16(h_W.data(), NE);
        std::vector<uint8_t> h_lo(NE), h_md(NE / 2), h_hi(NE / 2);
        pack_bf16_zplane_host(h_W.data(), NE, cal, h_lo.data(), h_md.data(), h_hi.data());

        VmmBuffer d_W = alloc_vmm(NE * 2, false);
        VmmBuffer d_lo = alloc_vmm(NE, false);
        VmmBuffer d_md = alloc_vmm(NE / 2, false);
        VmmBuffer d_hc = alloc_vmm(NE / 2, true, true);
        ZPLANE_CHECK_CUDA(cudaMemcpy(d_W.data(), h_W.data(), NE * 2, cudaMemcpyHostToDevice));
        ZPLANE_CHECK_CUDA(cudaMemcpy(d_lo.data(), h_lo.data(), NE, cudaMemcpyHostToDevice));
        ZPLANE_CHECK_CUDA(cudaMemcpy(d_md.data(), h_md.data(), NE / 2, cudaMemcpyHostToDevice));
        upload_via_sm(h_hi.data(), d_hc, NE / 2);

        __nv_bfloat16* d_X; float *d_Y0, *d_Y1;
        ZPLANE_CHECK_CUDA(cudaMalloc(&d_X, 8 * K * 2));
        ZPLANE_CHECK_CUDA(cudaMalloc(&d_Y0, 8 * M * 4));
        ZPLANE_CHECK_CUDA(cudaMalloc(&d_Y1, 8 * M * 4));
        std::vector<__nv_bfloat16> h_X(8 * K);
        for (int i = 0; i < 8 * K; ++i) h_X[i] = __float2bfloat16((static_cast<int>(sm64(rng) & 255) - 128) / 128.0f);
        ZPLANE_CHECK_CUDA(cudaMemcpy(d_X, h_X.data(), 8 * K * 2, cudaMemcpyHostToDevice));

        int grd = (M + 7) / 8;
        size_t total_diffs = 0;
        for (int B : {1, 2, 4, 8}) {
            if      (B == 1) { gemv_raw_bf16_f32_kernel<1><<<grd,256>>>(d_W.as<uint16_t>(), d_X, d_Y0, M, K); gemv_zplane_bf16_f32_kernel<1><<<grd,256>>>(d_lo.as<uint32_t>(), d_md.as<uint32_t>(), d_hc.as<uint32_t>(), d_X, d_Y1, M, K, cal.bias_sh(), cal.mode, cal.base32()); }
            else if (B == 2) { gemv_raw_bf16_f32_kernel<2><<<grd,256>>>(d_W.as<uint16_t>(), d_X, d_Y0, M, K); gemv_zplane_bf16_f32_kernel<2><<<grd,256>>>(d_lo.as<uint32_t>(), d_md.as<uint32_t>(), d_hc.as<uint32_t>(), d_X, d_Y1, M, K, cal.bias_sh(), cal.mode, cal.base32()); }
            else if (B == 4) { gemv_raw_bf16_f32_kernel<4><<<grd,256>>>(d_W.as<uint16_t>(), d_X, d_Y0, M, K); gemv_zplane_bf16_f32_kernel<4><<<grd,256>>>(d_lo.as<uint32_t>(), d_md.as<uint32_t>(), d_hc.as<uint32_t>(), d_X, d_Y1, M, K, cal.bias_sh(), cal.mode, cal.base32()); }
            else             { gemv_raw_bf16_f32_kernel<8><<<grd,256>>>(d_W.as<uint16_t>(), d_X, d_Y0, M, K); gemv_zplane_bf16_f32_kernel<8><<<grd,256>>>(d_lo.as<uint32_t>(), d_md.as<uint32_t>(), d_hc.as<uint32_t>(), d_X, d_Y1, M, K, cal.bias_sh(), cal.mode, cal.base32()); }
            ZPLANE_CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<uint32_t> y0(B * M), y1(B * M);
            ZPLANE_CHECK_CUDA(cudaMemcpy(y0.data(), d_Y0, B * M * 4, cudaMemcpyDeviceToHost));
            ZPLANE_CHECK_CUDA(cudaMemcpy(y1.data(), d_Y1, B * M * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < y0.size(); ++i) if (y0[i] != y1[i]) total_diffs++;
        }
        printf("  [3/8] End-to-end BF16 GEMV (B=1,2,4,8, COMP_GENERIC=1)  : diffs  = %zu [%s]\n",
               total_diffs, total_diffs == 0 ? "PASS" : "FAIL");
        free_vmm(d_W); free_vmm(d_lo); free_vmm(d_md); free_vmm(d_hc);
        cudaFree(d_X); cudaFree(d_Y0); cudaFree(d_Y1);
        if (total_diffs != 0) return 1;
    }

    // 4. End-to-end Dynamic GPU BF16 KV-cache Write + Read
    {
        const size_t KV_BYTES = 16ULL * 1024 * 1024;
        const size_t N16 = KV_BYTES / 2;
        std::vector<uint16_t> h_kv(N16);
        for (size_t i = 0; i < N16; ++i) {
            float v = (static_cast<int>(sm64(rng) & 1023) - 512) * 0.001f;
            __nv_bfloat16 b = __float2bfloat16(v);
            memcpy(&h_kv[i], &b, 2);
        }
        Bf16Calibration cal = calibrate_bf16(h_kv.data(), N16);
        VmmBuffer d_src = alloc_vmm(KV_BYTES, false);
        VmmBuffer d_raw = alloc_vmm(KV_BYTES, false);
        VmmBuffer d_lo = alloc_vmm(KV_BYTES / 2, false);
        VmmBuffer d_md = alloc_vmm(KV_BYTES / 4, false);
        VmmBuffer d_hc = alloc_vmm(KV_BYTES / 4, true, true);
        ZPLANE_CHECK_CUDA(cudaMemcpy(d_src.data(), h_kv.data(), KV_BYTES, cudaMemcpyHostToDevice));
        uint64_t* d_hash = nullptr;
        ZPLANE_CHECK_CUDA(cudaMalloc(&d_hash, 256 * 8));

        kv_write_raw_kernel<<<256, 256>>>(d_src.as<uint4>(), d_raw.as<uint4>(), KV_BYTES / 16);
        kv_write_zplane_kernel<<<256, 256>>>(d_src.as<uint32_t>(), d_lo.as<uint32_t>(), d_md.as<uint32_t>(), d_hc.as<uint32_t>(), N16 / 32, cal.bias_sh(), cal.mode);
        uint64_t h0[256], h1[256];
        ZPLANE_CHECK_CUDA(cudaMemset(d_hash, 0, 256 * 8));
        kv_read_raw_hash_kernel<<<256, 256>>>(d_raw.as<uint32_t>(), N16 / 32, d_hash);
        ZPLANE_CHECK_CUDA(cudaMemcpy(h0, d_hash, 256 * 8, cudaMemcpyDeviceToHost));
        ZPLANE_CHECK_CUDA(cudaMemset(d_hash, 0, 256 * 8));
        kv_read_zplane_hash_kernel<<<256, 256>>>(d_lo.as<uint32_t>(), d_md.as<uint32_t>(), d_hc.as<uint32_t>(), N16 / 32, cal.bias_sh(), cal.mode, cal.base32(), d_hash);
        ZPLANE_CHECK_CUDA(cudaMemcpy(h1, d_hash, 256 * 8, cudaMemcpyDeviceToHost));
        bool exact = (memcmp(h0, h1, 256 * 8) == 0);
        printf("  [4/8] Dynamic GPU BF16 KV-Cache Write + Read (16 MiB)   : %s\n", exact ? "BIT-EXACT [PASS]" : "FAIL");
        cudaFree(d_hash);
        free_vmm(d_src); free_vmm(d_raw); free_vmm(d_lo); free_vmm(d_md); free_vmm(d_hc);
        if (!exact) return 1;
    }

    // 5. End-to-end 10-step FP32 FusedAdamW (ZP-V & ZP-PMV) vs RAW FP32 AdamW
    {
        const size_t N = 1048576;
        const size_t SZ = N * sizeof(float);
        std::vector<float> h_p(N), h_m(N), h_v(N);
        std::vector<__nv_bfloat16> h_g(N);
        for (size_t i = 0; i < N; ++i) {
            float gv = (static_cast<int>(sm64(rng) & 1023) - 512) * 3e-6f;
            h_p[i] = (static_cast<int>(sm64(rng) & 1023) - 512) * 1e-4f;
            h_m[i] = gv * 0.5f;
            h_v[i] = 2.0e-6f + gv * gv;
            h_g[i] = __float2bfloat16(gv);
        }
        Fp32Calib28_4 cal_p = calibrate_fp32_28_4(reinterpret_cast<const uint32_t*>(h_p.data()), N);
        Fp32Calib28_4 cal_m = calibrate_fp32_28_4(reinterpret_cast<const uint32_t*>(h_m.data()), N);
        Fp32Calib24_8 cal_v = calibrate_fp32_24_8(reinterpret_cast<const uint32_t*>(h_v.data()), N);

        VmmBuffer d_p = alloc_vmm(SZ, false), d_m = alloc_vmm(SZ, false), d_v = alloc_vmm(SZ, false), d_g = alloc_vmm(N * 2, false), d_tmp = alloc_vmm(SZ, false);
        VmmBuffer d_pl = alloc_vmm(SZ / 2, false), d_pm = alloc_vmm(SZ / 4, false), d_ps = alloc_vmm(SZ / 8, false), d_ph = alloc_vmm(SZ / 8, true, true);
        VmmBuffer d_ml = alloc_vmm(SZ / 2, false), d_mm = alloc_vmm(SZ / 4, false), d_ms = alloc_vmm(SZ / 8, false), d_mh = alloc_vmm(SZ / 8, true, true);
        VmmBuffer d_vl = alloc_vmm(SZ / 2, false), d_vm = alloc_vmm(SZ / 4, false), d_vh = alloc_vmm(SZ / 4, true, true);

        ZPLANE_CHECK_CUDA(cudaMemcpy(d_p.data(), h_p.data(), SZ, cudaMemcpyHostToDevice));
        ZPLANE_CHECK_CUDA(cudaMemcpy(d_m.data(), h_m.data(), SZ, cudaMemcpyHostToDevice));
        ZPLANE_CHECK_CUDA(cudaMemcpy(d_v.data(), h_v.data(), SZ, cudaMemcpyHostToDevice));
        ZPLANE_CHECK_CUDA(cudaMemcpy(d_g.data(), h_g.data(), N * 2, cudaMemcpyHostToDevice));
        pack_fp32_28_4_kernel<<<256, 256>>>(d_p.as<uint32_t>(), d_pl.as<uint32_t>(), d_pm.as<uint32_t>(), d_ps.as<uint32_t>(), d_ph.as<uint32_t>(), N / 16, cal_p.bias_sh(), cal_p.mode32());
        pack_fp32_28_4_kernel<<<256, 256>>>(d_m.as<uint32_t>(), d_ml.as<uint32_t>(), d_mm.as<uint32_t>(), d_ms.as<uint32_t>(), d_mh.as<uint32_t>(), N / 16, cal_m.bias_sh(), cal_m.mode32());
        pack_fp32_24_8_kernel<<<256, 256>>>(d_v.as<uint32_t>(), d_vl.as<uint32_t>(), d_vm.as<uint32_t>(), d_vh.as<uint32_t>(), N / 16, cal_v.bias_sh(), cal_v.mode32());

        AdamWHyper hp;
        hp.inv_bc1 = 1.0f / (1.0f - powf(hp.beta1, 50.0f));
        hp.inv_bc2 = 1.0f / (1.0f - powf(hp.beta2, 50.0f));
        for (int s = 0; s < 10; ++s) {
            fused_adamw_raw_kernel<<<256, 256>>>(d_p.as<float>(), d_m.as<float>(), d_v.as<float>(), d_g.as<__nv_bfloat16>(), N / 16, hp);
            fused_adamw_zplane_pmv_kernel<<<256, 256>>>(
                d_pl.as<uint32_t>(), d_pm.as<uint32_t>(), d_ps.as<uint32_t>(), d_ph.as<uint32_t>(),
                d_ml.as<uint32_t>(), d_mm.as<uint32_t>(), d_ms.as<uint32_t>(), d_mh.as<uint32_t>(),
                d_vl.as<uint32_t>(), d_vm.as<uint32_t>(), d_vh.as<uint32_t>(),
                d_g.as<__nv_bfloat16>(), N / 16,
                cal_p.bias_sh(), cal_p.mode32(), cal_m.bias_sh(), cal_m.mode32(), cal_v.bias_sh(), cal_v.mode32(), hp);
        }
        ZPLANE_CHECK_CUDA(cudaDeviceSynchronize());

        size_t diffs = 0;
        std::vector<uint32_t> r(N), g(N);
        auto chk = [&](const VmmBuffer& ref_b) {
            ZPLANE_CHECK_CUDA(cudaMemcpy(r.data(), ref_b.data(), SZ, cudaMemcpyDeviceToHost));
            ZPLANE_CHECK_CUDA(cudaMemcpy(g.data(), d_tmp.data(), SZ, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < N; ++i) if (r[i] != g[i]) diffs++;
        };
        unpack_fp32_28_4_kernel<<<256, 256>>>(d_pl.as<uint32_t>(), d_pm.as<uint32_t>(), d_ps.as<uint32_t>(), d_ph.as<uint32_t>(), d_tmp.as<uint32_t>(), N / 16, cal_p.bias_sh(), cal_p.mode32());
        ZPLANE_CHECK_CUDA(cudaDeviceSynchronize()); chk(d_p);
        unpack_fp32_28_4_kernel<<<256, 256>>>(d_ml.as<uint32_t>(), d_mm.as<uint32_t>(), d_ms.as<uint32_t>(), d_mh.as<uint32_t>(), d_tmp.as<uint32_t>(), N / 16, cal_m.bias_sh(), cal_m.mode32());
        ZPLANE_CHECK_CUDA(cudaDeviceSynchronize()); chk(d_m);
        unpack_fp32_24_8_kernel<<<256, 256>>>(d_vl.as<uint32_t>(), d_vm.as<uint32_t>(), d_vh.as<uint32_t>(), d_tmp.as<uint32_t>(), N / 16, cal_v.bias_sh(), cal_v.mode32());
        ZPLANE_CHECK_CUDA(cudaDeviceSynchronize()); chk(d_v);

        printf("  [5/8] 10-step FP32 FusedAdamW ZP-PMV vs RAW (3M floats) : diffs  = %zu [%s]\n",
               diffs, diffs == 0 ? "PASS" : "FAIL");
        free_vmm(d_p); free_vmm(d_m); free_vmm(d_v); free_vmm(d_g); free_vmm(d_tmp);
        free_vmm(d_pl); free_vmm(d_pm); free_vmm(d_ps); free_vmm(d_ph);
        free_vmm(d_ml); free_vmm(d_mm); free_vmm(d_ms); free_vmm(d_mh);
        free_vmm(d_vl); free_vmm(d_vm); free_vmm(d_vh);
        if (diffs != 0) return 1;
    }

    // 6. Fail-closed single-GPU P2P CUDA 700 guardrail (Note #010)
    {
        VmmBuffer d_comp = alloc_vmm(2ULL * 1024 * 1024, true, true);
        VmmBuffer d_raw  = alloc_vmm(2ULL * 1024 * 1024, false, true);
        bool ok = true;
        char err_buf[512] = {};

        // 6a. Live handle compression introspection
        if (!is_handle_compressed(d_comp.handle) || is_handle_compressed(d_raw.handle)) {
            fprintf(stderr, "[6/6] FAIL: is_handle_compressed returned wrong status\n");
            ok = false;
        }

        // 6b. Remote peer cuMemSetAccess on COMP_GENERIC=1 must be refused before driver call
        CUmemAccessDesc peer_descs[2] = {};
        peer_descs[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        peer_descs[0].location.id   = dev;
        peer_descs[0].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        peer_descs[1].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        peer_descs[1].location.id   = dev + 1;
        peer_descs[1].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

        CUresult rc_peer = set_vmm_access(d_comp, peer_descs, 2, /*fail_closed=*/false, err_buf, sizeof(err_buf));
        if (rc_peer != CUDA_ERROR_NOT_PERMITTED ||
            strstr(err_buf, "CUDA_ERROR_ILLEGAL_ADDRESS (700)") == nullptr ||
            strstr(err_buf, "Note #010") == nullptr) {
            fprintf(stderr, "[6/6] FAIL: set_vmm_access did not refuse remote peer (rc=%d, msg=%s)\n",
                    static_cast<int>(rc_peer), err_buf);
            ok = false;
        }

        // 6c. set_vmm_peer_access rejects remote peer and permits owner-only access
        int peers_remote[2] = {dev, dev + 1};
        err_buf[0] = '\0';
        CUresult rc_remote = set_vmm_peer_access(d_comp, peers_remote, 2, /*fail_closed=*/false, err_buf, sizeof(err_buf));
        if (rc_remote != CUDA_ERROR_NOT_PERMITTED ||
            strstr(err_buf, "CUDA_ERROR_ILLEGAL_ADDRESS (700)") == nullptr) {
            fprintf(stderr, "[6/6] FAIL: set_vmm_peer_access did not refuse remote peer (rc=%d)\n",
                    static_cast<int>(rc_remote));
            ok = false;
        }
        int peers_local[1] = {dev};
        CUresult rc_local = set_vmm_peer_access(d_comp, peers_local, 1, /*fail_closed=*/false, err_buf, sizeof(err_buf));
        if (rc_local != CUDA_SUCCESS) {
            fprintf(stderr, "[6/6] FAIL: set_vmm_peer_access rejected owner-only access (rc=%d)\n",
                    static_cast<int>(rc_local));
            ok = false;
        }

        // 6d. Forged metadata on a live COMP_GENERIC=1 handle is STILL caught via driver handle query
        VmmBuffer forged = d_comp;
        forged.granted_comp = CU_MEM_ALLOCATION_COMP_NONE;
        forged.requested_comp = CU_MEM_ALLOCATION_COMP_NONE;
        err_buf[0] = '\0';
        CUresult rc_forged = set_vmm_peer_access(forged, peers_remote, 2, /*fail_closed=*/false, err_buf, sizeof(err_buf));
        if (rc_forged != CUDA_ERROR_NOT_PERMITTED) {
            fprintf(stderr, "[6/6] FAIL: live handle query did not catch forged metadata (rc=%d)\n",
                    static_cast<int>(rc_forged));
            ok = false;
        }

        // 6e. check_not_compressed_for_p2p rejects COMP_GENERIC=1 and allows COMP_NONE
        err_buf[0] = '\0';
        CUresult rc_chk_comp = check_not_compressed_for_p2p(d_comp, "unit_test_p2p", /*fail_closed=*/false, err_buf, sizeof(err_buf));
        CUresult rc_chk_raw  = check_not_compressed_for_p2p(d_raw,  "unit_test_p2p", /*fail_closed=*/false, err_buf, sizeof(err_buf));
        if (rc_chk_comp != CUDA_ERROR_NOT_PERMITTED || rc_chk_raw != CUDA_SUCCESS) {
            fprintf(stderr, "[6/6] FAIL: check_not_compressed_for_p2p mismatch (comp=%d raw=%d)\n",
                    static_cast<int>(rc_chk_comp), static_cast<int>(rc_chk_raw));
            ok = false;
        }

        // 6f. Descriptor validator permits remote peer on uncompressed (compressed=false)
        CUresult rc_val_uncomp = validate_vmm_access_descs(dev, false, peer_descs, 2, err_buf, sizeof(err_buf));
        if (rc_val_uncomp != CUDA_SUCCESS) {
            fprintf(stderr, "[6/6] FAIL: validate_vmm_access_descs rejected uncompressed P2P (rc=%d)\n",
                    static_cast<int>(rc_val_uncomp));
            ok = false;
        }

        free_vmm(d_comp);
        free_vmm(d_raw);
        printf("  [6/8] Fail-closed P2P CUDA 700 guard (Note #010)        : %s\n", ok ? "GUARDED [PASS]" : "FAIL");
        if (!ok) return 1;
    }

    // 7. RD7 #026 Persistent 1 CTA/SM BF16 GEMV (B=1,2,4,8) bit-exactness & 1-CTA/SM occupancy proof
    {
        bool occ_ok = true;
        int act = 0;
        compute_1cta_per_sm_dyn_smem(gemv_raw_bf16_f32_persistent_1cta_kernel<1>, dev, &act);    if (act != 1) occ_ok = false;
        compute_1cta_per_sm_dyn_smem(gemv_raw_bf16_f32_persistent_1cta_kernel<2>, dev, &act);    if (act != 1) occ_ok = false;
        compute_1cta_per_sm_dyn_smem(gemv_raw_bf16_f32_persistent_1cta_kernel<4>, dev, &act);    if (act != 1) occ_ok = false;
        compute_1cta_per_sm_dyn_smem(gemv_raw_bf16_f32_persistent_1cta_kernel<8>, dev, &act);    if (act != 1) occ_ok = false;
        compute_1cta_per_sm_dyn_smem(gemv_zplane_bf16_f32_persistent_1cta_kernel<1>, dev, &act); if (act != 1) occ_ok = false;
        compute_1cta_per_sm_dyn_smem(gemv_zplane_bf16_f32_persistent_1cta_kernel<2>, dev, &act); if (act != 1) occ_ok = false;
        compute_1cta_per_sm_dyn_smem(gemv_zplane_bf16_f32_persistent_1cta_kernel<4>, dev, &act); if (act != 1) occ_ok = false;
        compute_1cta_per_sm_dyn_smem(gemv_zplane_bf16_f32_persistent_1cta_kernel<8>, dev, &act); if (act != 1) occ_ok = false;
        if (!occ_ok) {
            fprintf(stderr, "[7/8] FAIL: persistent 1 CTA/SM dynamic SMEM floor did not enforce active_blocks == 1\n");
            return 1;
        }

        // Test both multi-wave (M=2048 -> 256 tiles > 188 SMs) and sub-chip non-aligned tail (M=1003 -> 126 tiles < 188 SMs)
        const int test_shapes[2][2] = {{2048, 2048}, {1003, 1024}};
        size_t total_diffs = 0;

        // Verify env toggle ZPLANE_GEMV_PERSISTENT_1CTA=1 as well as explicit persistent_1cta=true
        setenv("ZPLANE_GEMV_PERSISTENT_1CTA", "1", 1);
        if (!gemv_persistent_1cta_enabled()) {
            fprintf(stderr, "[7/8] FAIL: ZPLANE_GEMV_PERSISTENT_1CTA=1 env toggle not detected\n");
            return 1;
        }

        for (int si = 0; si < 2; ++si) {
            const int M = test_shapes[si][0];
            const int K = test_shapes[si][1];
            const size_t NE = static_cast<size_t>(M) * K;
            std::vector<uint16_t> h_W(NE);
            for (size_t i = 0; i < NE; ++i) {
                float v = (static_cast<int>(sm64(rng) & 1023) - 512) * 0.0001f;
                if ((i & 511) == 0) v *= 50.0f; // exercise outlier full-unpack path
                __nv_bfloat16 b = __float2bfloat16(v);
                memcpy(&h_W[i], &b, 2);
            }
            Bf16Calibration cal = calibrate_bf16(h_W.data(), NE);
            std::vector<uint8_t> h_lo(NE), h_md(NE / 2), h_hi(NE / 2);
            pack_bf16_zplane_host(h_W.data(), NE, cal, h_lo.data(), h_md.data(), h_hi.data());

            VmmBuffer d_W  = alloc_vmm(NE * 2, false);
            VmmBuffer d_lo = alloc_vmm(NE, false);
            VmmBuffer d_md = alloc_vmm(NE / 2, false);
            VmmBuffer d_hc = alloc_vmm(NE / 2, true, true);
            ZPLANE_CHECK_CUDA(cudaMemcpy(d_W.data(), h_W.data(), NE * 2, cudaMemcpyHostToDevice));
            ZPLANE_CHECK_CUDA(cudaMemcpy(d_lo.data(), h_lo.data(), NE, cudaMemcpyHostToDevice));
            ZPLANE_CHECK_CUDA(cudaMemcpy(d_md.data(), h_md.data(), NE / 2, cudaMemcpyHostToDevice));
            upload_via_sm(h_hi.data(), d_hc, NE / 2);

            __nv_bfloat16* d_X = nullptr;
            float *d_Ybase = nullptr, *d_Yraw1 = nullptr, *d_Yzp1 = nullptr;
            ZPLANE_CHECK_CUDA(cudaMalloc(&d_X,     8 * K * 2));
            ZPLANE_CHECK_CUDA(cudaMalloc(&d_Ybase, 8 * M * 4));
            ZPLANE_CHECK_CUDA(cudaMalloc(&d_Yraw1, 8 * M * 4));
            ZPLANE_CHECK_CUDA(cudaMalloc(&d_Yzp1,  8 * M * 4));
            std::vector<__nv_bfloat16> h_X(8 * K);
            for (int i = 0; i < 8 * K; ++i) h_X[i] = __float2bfloat16((static_cast<int>(sm64(rng) & 255) - 128) / 128.0f);
            ZPLANE_CHECK_CUDA(cudaMemcpy(d_X, h_X.data(), 8 * K * 2, cudaMemcpyHostToDevice));

            for (int B : {1, 2, 4, 8}) {
                ZPLANE_CHECK_CUDA(cudaMemset(d_Ybase, 0xA5, B * M * 4));
                ZPLANE_CHECK_CUDA(cudaMemset(d_Yraw1, 0x5A, B * M * 4));
                ZPLANE_CHECK_CUDA(cudaMemset(d_Yzp1,  0x3C, B * M * 4));
                // Baseline occ=4 vs persistent 1 CTA/SM (using env default on si==0 and explicit arg on si==1)
                const bool use_env = (si == 0);
                if (B == 1) {
                    launch_gemv_raw_bf16_f32<1>(d_W.as<uint16_t>(), d_X, d_Ybase, M, K, /*persistent_1cta=*/false);
                    if (use_env) {
                        launch_gemv_raw_bf16_f32<1>(d_W.as<uint16_t>(), d_X, d_Yraw1, M, K);
                        launch_gemv_zplane_bf16_f32<1>(d_lo.as<uint32_t>(), d_md.as<uint32_t>(), d_hc.as<uint32_t>(), d_X, d_Yzp1, M, K, cal.bias_sh(), cal.mode, cal.base32());
                    } else {
                        launch_gemv_raw_bf16_f32<1>(d_W.as<uint16_t>(), d_X, d_Yraw1, M, K, /*persistent_1cta=*/true);
                        launch_gemv_zplane_bf16_f32<1>(d_lo.as<uint32_t>(), d_md.as<uint32_t>(), d_hc.as<uint32_t>(), d_X, d_Yzp1, M, K, cal.bias_sh(), cal.mode, cal.base32(), /*persistent_1cta=*/true);
                    }
                } else if (B == 2) {
                    launch_gemv_raw_bf16_f32<2>(d_W.as<uint16_t>(), d_X, d_Ybase, M, K, false);
                    launch_gemv_raw_bf16_f32<2>(d_W.as<uint16_t>(), d_X, d_Yraw1, M, K, true);
                    launch_gemv_zplane_bf16_f32<2>(d_lo.as<uint32_t>(), d_md.as<uint32_t>(), d_hc.as<uint32_t>(), d_X, d_Yzp1, M, K, cal.bias_sh(), cal.mode, cal.base32(), true);
                } else if (B == 4) {
                    launch_gemv_raw_bf16_f32<4>(d_W.as<uint16_t>(), d_X, d_Ybase, M, K, false);
                    launch_gemv_raw_bf16_f32<4>(d_W.as<uint16_t>(), d_X, d_Yraw1, M, K, true);
                    launch_gemv_zplane_bf16_f32<4>(d_lo.as<uint32_t>(), d_md.as<uint32_t>(), d_hc.as<uint32_t>(), d_X, d_Yzp1, M, K, cal.bias_sh(), cal.mode, cal.base32(), true);
                } else {
                    launch_gemv_raw_bf16_f32<8>(d_W.as<uint16_t>(), d_X, d_Ybase, M, K, false);
                    launch_gemv_raw_bf16_f32<8>(d_W.as<uint16_t>(), d_X, d_Yraw1, M, K, true);
                    launch_gemv_zplane_bf16_f32<8>(d_lo.as<uint32_t>(), d_md.as<uint32_t>(), d_hc.as<uint32_t>(), d_X, d_Yzp1, M, K, cal.bias_sh(), cal.mode, cal.base32(), true);
                }
                ZPLANE_CHECK_CUDA(cudaDeviceSynchronize());
                std::vector<uint32_t> ybase(B * M), yraw1(B * M), yzp1(B * M);
                ZPLANE_CHECK_CUDA(cudaMemcpy(ybase.data(), d_Ybase, B * M * 4, cudaMemcpyDeviceToHost));
                ZPLANE_CHECK_CUDA(cudaMemcpy(yraw1.data(), d_Yraw1, B * M * 4, cudaMemcpyDeviceToHost));
                ZPLANE_CHECK_CUDA(cudaMemcpy(yzp1.data(),  d_Yzp1,  B * M * 4, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < ybase.size(); ++i) {
                    if (ybase[i] != yraw1[i]) total_diffs++;
                    if (ybase[i] != yzp1[i])  total_diffs++;
                }
            }
            free_vmm(d_W); free_vmm(d_lo); free_vmm(d_md); free_vmm(d_hc);
            cudaFree(d_X); cudaFree(d_Ybase); cudaFree(d_Yraw1); cudaFree(d_Yzp1);
        }
        unsetenv("ZPLANE_GEMV_PERSISTENT_1CTA");

        printf("  [7/8] RD7 #026 Persistent 1-CTA/SM GEMV (B=1..8, occ=1) : diffs  = %zu [%s]\n",
               total_diffs, (occ_ok && total_diffs == 0) ? "PASS" : "FAIL");
        if (!occ_ok || total_diffs != 0) return 1;
    }

    // 8. RD7 #027 B300 Die-Local Write Partitioning (live ATOMG.ADD probe + 2-die FusedAdamW & VMM copy)
    {
        const size_t N  = 524288; // 512K floats = 32,768 groups16
        const size_t NG = N / 16;
        const size_t SZ = N * sizeof(float);
        std::vector<float> h_p(N), h_m(N), h_v(N);
        std::vector<__nv_bfloat16> h_g(N);
        for (size_t i = 0; i < N; ++i) {
            float gv = (static_cast<int>(sm64(rng) & 1023) - 512) * 3e-6f;
            h_p[i] = (static_cast<int>(sm64(rng) & 1023) - 512) * 1e-4f;
            h_m[i] = gv * 0.5f;
            h_v[i] = 2.0e-6f + gv * gv;
            h_g[i] = __float2bfloat16(gv);
        }
        Fp32Calib28_4 cal_p = calibrate_fp32_28_4(reinterpret_cast<const uint32_t*>(h_p.data()), N);
        Fp32Calib28_4 cal_m = calibrate_fp32_28_4(reinterpret_cast<const uint32_t*>(h_m.data()), N);
        Fp32Calib24_8 cal_v = calibrate_fp32_24_8(reinterpret_cast<const uint32_t*>(h_v.data()), N);

        VmmBuffer d_p = alloc_vmm(SZ, false), d_m = alloc_vmm(SZ, false), d_v = alloc_vmm(SZ, false);
        VmmBuffer d_p_v = alloc_vmm(SZ, false), d_m_v = alloc_vmm(SZ, false);
        VmmBuffer d_g = alloc_vmm(N * 2, false), d_tmp = alloc_vmm(SZ, false);
        VmmBuffer d_pl = alloc_vmm(SZ / 2, false), d_pm = alloc_vmm(SZ / 4, false), d_ps = alloc_vmm(SZ / 8, false), d_ph = alloc_vmm(SZ / 8, true, true);
        VmmBuffer d_ml = alloc_vmm(SZ / 2, false), d_mm = alloc_vmm(SZ / 4, false), d_ms = alloc_vmm(SZ / 8, false), d_mh = alloc_vmm(SZ / 8, true, true);
        VmmBuffer d_vl = alloc_vmm(SZ / 2, false), d_vm = alloc_vmm(SZ / 4, false), d_vh = alloc_vmm(SZ / 4, true, true);
        VmmBuffer d_vl2 = alloc_vmm(SZ / 2, false), d_vm2 = alloc_vmm(SZ / 4, false), d_vh2 = alloc_vmm(SZ / 4, true, true);

        ZPLANE_CHECK_CUDA(cudaMemcpy(d_p.data(),   h_p.data(), SZ, cudaMemcpyHostToDevice));
        ZPLANE_CHECK_CUDA(cudaMemcpy(d_m.data(),   h_m.data(), SZ, cudaMemcpyHostToDevice));
        ZPLANE_CHECK_CUDA(cudaMemcpy(d_v.data(),   h_v.data(), SZ, cudaMemcpyHostToDevice));
        ZPLANE_CHECK_CUDA(cudaMemcpy(d_p_v.data(), h_p.data(), SZ, cudaMemcpyHostToDevice));
        ZPLANE_CHECK_CUDA(cudaMemcpy(d_m_v.data(), h_m.data(), SZ, cudaMemcpyHostToDevice));
        ZPLANE_CHECK_CUDA(cudaMemcpy(d_g.data(),   h_g.data(), N * 2, cudaMemcpyHostToDevice));
        pack_fp32_28_4_kernel<<<256, 256>>>(d_p.as<uint32_t>(), d_pl.as<uint32_t>(), d_pm.as<uint32_t>(), d_ps.as<uint32_t>(), d_ph.as<uint32_t>(), NG, cal_p.bias_sh(), cal_p.mode32());
        pack_fp32_28_4_kernel<<<256, 256>>>(d_m.as<uint32_t>(), d_ml.as<uint32_t>(), d_mm.as<uint32_t>(), d_ms.as<uint32_t>(), d_mh.as<uint32_t>(), NG, cal_m.bias_sh(), cal_m.mode32());
        pack_fp32_24_8_kernel<<<256, 256>>>(d_v.as<uint32_t>(), d_vl.as<uint32_t>(), d_vm.as<uint32_t>(), d_vh.as<uint32_t>(), NG, cal_v.bias_sh(), cal_v.mode32());
        pack_fp32_24_8_kernel<<<256, 256>>>(d_v.as<uint32_t>(), d_vl2.as<uint32_t>(), d_vm2.as<uint32_t>(), d_vh2.as<uint32_t>(), NG, cal_v.bias_sh(), cal_v.mode32());
        ZPLANE_CHECK_CUDA(cudaDeviceSynchronize());

        // 8a. Live ATOMG.ADD probe on uncompressed COMP_NONE buffer (must leave data 100% untouched)
        std::vector<uint32_t> pl_before(SZ / 8), pl_after(SZ / 8);
        ZPLANE_CHECK_CUDA(cudaMemcpy(pl_before.data(), d_pl.data(), SZ / 2, cudaMemcpyDeviceToHost));
        DieWritePartition live_probe;
        live_probe.init_from_atomg_probe(d_pl.as<uint32_t>(), NG, /*groups_per_chunk=*/300, /*u32_per_group=*/8);
        ZPLANE_CHECK_CUDA(cudaMemcpy(pl_after.data(), d_pl.data(), SZ / 2, cudaMemcpyDeviceToHost));
        size_t diffs = 0;
        for (size_t i = 0; i < pl_before.size(); ++i) if (pl_before[i] != pl_after[i]) diffs++;
        if (live_probe.sm_count != static_cast<uint32_t>(dp.multiProcessorCount)) diffs++;
        if (!is_device_b300_dual_die(dev) && live_probe.is_dual_die) diffs++;
        live_probe.destroy();

        // 8b. Synthetic 2-die (50/50 striped, non-aligned chunk size 300) FusedAdamW ZP-V & ZP-PMV
        //     across both full-chip grid (256 CTAs) and 1-CTA asymmetric tail-stealing grid!
        DieWritePartition syn2;
        syn2.init_synthetic_2die(NG, /*groups_per_chunk=*/300);

        AdamWHyper hp;
        hp.inv_bc1 = 1.0f / (1.0f - powf(hp.beta1, 50.0f));
        hp.inv_bc2 = 1.0f / (1.0f - powf(hp.beta2, 50.0f));
        for (int s = 0; s < 5; ++s) {
            const int launch_blks = (s == 0) ? 1 : 256; // step 0 tests 1-CTA cross-die tail stealing!
            fused_adamw_raw_kernel<<<256, 256>>>(d_p.as<float>(), d_m.as<float>(), d_v.as<float>(), d_g.as<__nv_bfloat16>(), NG, hp);
            launch_fused_adamw_zplane_v(
                launch_blks, d_p_v.as<float>(), d_m_v.as<float>(),
                d_vl2.as<uint32_t>(), d_vm2.as<uint32_t>(), d_vh2.as<uint32_t>(),
                d_g.as<__nv_bfloat16>(), NG, cal_v.bias_sh(), cal_v.mode32(), hp, &syn2);
            launch_fused_adamw_zplane_pmv(
                launch_blks,
                d_pl.as<uint32_t>(), d_pm.as<uint32_t>(), d_ps.as<uint32_t>(), d_ph.as<uint32_t>(),
                d_ml.as<uint32_t>(), d_mm.as<uint32_t>(), d_ms.as<uint32_t>(), d_mh.as<uint32_t>(),
                d_vl.as<uint32_t>(), d_vm.as<uint32_t>(), d_vh.as<uint32_t>(),
                d_g.as<__nv_bfloat16>(), NG,
                cal_p.bias_sh(), cal_p.mode32(), cal_m.bias_sh(), cal_m.mode32(), cal_v.bias_sh(), cal_v.mode32(), hp, &syn2);
        }
        ZPLANE_CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<uint32_t> r(N), g(N);
        auto chk = [&](const VmmBuffer& ref_b, const VmmBuffer& got_b) {
            ZPLANE_CHECK_CUDA(cudaMemcpy(r.data(), ref_b.data(), SZ, cudaMemcpyDeviceToHost));
            ZPLANE_CHECK_CUDA(cudaMemcpy(g.data(), got_b.data(), SZ, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < N; ++i) if (r[i] != g[i]) diffs++;
        };
        chk(d_p, d_p_v);
        chk(d_m, d_m_v);
        unpack_fp32_24_8_kernel<<<256, 256>>>(d_vl2.as<uint32_t>(), d_vm2.as<uint32_t>(), d_vh2.as<uint32_t>(), d_tmp.as<uint32_t>(), NG, cal_v.bias_sh(), cal_v.mode32());
        ZPLANE_CHECK_CUDA(cudaDeviceSynchronize()); chk(d_v, d_tmp);
        unpack_fp32_28_4_kernel<<<256, 256>>>(d_pl.as<uint32_t>(), d_pm.as<uint32_t>(), d_ps.as<uint32_t>(), d_ph.as<uint32_t>(), d_tmp.as<uint32_t>(), NG, cal_p.bias_sh(), cal_p.mode32());
        ZPLANE_CHECK_CUDA(cudaDeviceSynchronize()); chk(d_p, d_tmp);
        unpack_fp32_28_4_kernel<<<256, 256>>>(d_ml.as<uint32_t>(), d_mm.as<uint32_t>(), d_ms.as<uint32_t>(), d_mh.as<uint32_t>(), d_tmp.as<uint32_t>(), NG, cal_m.bias_sh(), cal_m.mode32());
        ZPLANE_CHECK_CUDA(cudaDeviceSynchronize()); chk(d_m, d_tmp);
        unpack_fp32_24_8_kernel<<<256, 256>>>(d_vl.as<uint32_t>(), d_vm.as<uint32_t>(), d_vh.as<uint32_t>(), d_tmp.as<uint32_t>(), NG, cal_v.bias_sh(), cal_v.mode32());
        ZPLANE_CHECK_CUDA(cudaDeviceSynchronize()); chk(d_v, d_tmp);

        // 8c. Die-local VMM SM copy kernel bit-exactness check
        DieWritePartition syn_copy;
        syn_copy.init_synthetic_2die(SZ / 16, /*groups_per_chunk=*/500);
        ZPLANE_CHECK_CUDA(cudaMemset(d_tmp.data(), 0, SZ));
        syn_copy.reset_cursors();
        vmm_sm_copy_u4_die_local_kernel<<<256, 256>>>(d_p.as<uint4>(), d_tmp.as<uint4>(), SZ / 16, syn_copy.view());
        ZPLANE_CHECK_CUDA(cudaDeviceSynchronize());
        chk(d_p, d_tmp);
        syn_copy.destroy();
        syn2.destroy();

        printf("  [8/8] RD7 #027 B300 Die-Local Partition (ATOMG + 2-die) : diffs  = %zu [%s]\n",
               diffs, diffs == 0 ? "PASS" : "FAIL");
        free_vmm(d_p); free_vmm(d_m); free_vmm(d_v); free_vmm(d_p_v); free_vmm(d_m_v); free_vmm(d_g); free_vmm(d_tmp);
        free_vmm(d_pl); free_vmm(d_pm); free_vmm(d_ps); free_vmm(d_ph);
        free_vmm(d_ml); free_vmm(d_mm); free_vmm(d_ms); free_vmm(d_mh);
        free_vmm(d_vl); free_vmm(d_vm); free_vmm(d_vh);
        free_vmm(d_vl2); free_vmm(d_vm2); free_vmm(d_vh2);
        if (diffs != 0) return 1;
    }

    cudaFree(d_err);
    printf("\nALL 8/8 BIT-EXACT, P2P GUARD & RD7 (#026/#027) VERIFICATION SUITES PASSED (0 bit differences)!\n");
    return 0;
}
