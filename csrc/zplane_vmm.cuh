// zplane_vmm.cuh — CUDA Driver API VMM Allocator for Blackwell L2-ROP Hardware Compression
// (CU_MEM_ALLOCATION_COMP_GENERIC = 1) with fail-closed grant verification & GPU-SM L2-ROP writer.
//
// Silicon laws (verified on SM120 RTX PRO 6000 GDDR7 and B300 sm_103a HBM3e):
//   1. Compression is requested via cuMemCreate with CU_MEM_ALLOCATION_COMP_GENERIC (0x1)
//      in 2 MiB VMM granularity and verified via cuMemGetAllocationPropertiesFromHandle.
//   2. Physical VRAM footprint is unchanged (100% allocated); savings are pure DRAM/L2 bandwidth.
//   3. CRITICAL: Populating a COMP_GENERIC=1 buffer via host DMA (cudaMemcpyHtoD) bypasses
//      the L2-ROP compression engine and leaves comptags uncompressed (1.000x). Always write
//      through a GPU SM kernel using coalesced 128B+ stores (st.global.v4.b32 = 512 B/warp).
//
// License: MIT (see LICENSE)

#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace zplane {

#define ZPLANE_CHECK_CU(call) do {                                               \
    CUresult _e = (call);                                                        \
    if (_e != CUDA_SUCCESS) {                                                    \
        const char* _s = nullptr;                                                \
        cuGetErrorString(_e, &_s);                                               \
        fprintf(stderr, "[zplane] CUDA Driver error %d (%s) at %s:%d\n",         \
                static_cast<int>(_e), _s ? _s : "?", __FILE__, __LINE__);        \
        exit(1);                                                                 \
    }                                                                            \
} while (0)

#define ZPLANE_CHECK_CUDA(call) do {                                             \
    cudaError_t _e = (call);                                                     \
    if (_e != cudaSuccess) {                                                     \
        fprintf(stderr, "[zplane] CUDA Runtime error %d (%s) at %s:%d\n",        \
                static_cast<int>(_e), cudaGetErrorString(_e), __FILE__, __LINE__);\
        exit(1);                                                                 \
    }                                                                            \
} while (0)

// Coalesced GPU-SM writer (512 B/warp via st.global.v4.b32) that routes writes through
// Blackwell's L2-ROP hardware compressor so comptags are populated deterministically.
__global__ void vmm_sm_copy_u4_kernel(const uint4* __restrict__ src,
                                      uint4* __restrict__ dst,
                                      size_t n_u4) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n_u4; i += stride) {
        uint4 v = src[i];
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                     :: "l"(dst + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
    }
}

__global__ void vmm_sm_copy_tail_kernel(const uint8_t* __restrict__ src,
                                        uint8_t* __restrict__ dst,
                                        size_t offset,
                                        size_t total_bytes) {
    size_t idx = offset + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total_bytes) dst[idx] = src[idx];
}

// Un-DCE'd 256-bit streaming L2 flusher (512 MiB defeats both SM120 128 MiB and B300 126.5 MiB L2).
__global__ void l2_flush_256b_kernel(const uint4* __restrict__ p, size_t n_u4, uint64_t* out) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint64_t acc = 0;
    size_t n_pairs = n_u4 >> 1;
    for (size_t i = tid; i < n_pairs; i += stride) {
        uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
        asm volatile(
            "ld.global.L1::evict_first.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3), "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
            : "l"(reinterpret_cast<const char*>(p) + (i << 5)));
        acc ^= static_cast<uint64_t>(r0 ^ r2 ^ r4 ^ r6) |
               (static_cast<uint64_t>(r1 ^ r3 ^ r5 ^ r7) << 32);
    }
    for (int off = 16; off > 0; off >>= 1) acc ^= __shfl_down_sync(0xffffffff, acc, off);
    if ((threadIdx.x & 31) == 0) {
        atomicXor(reinterpret_cast<unsigned long long*>(&out[blockIdx.x & 255]),
                  static_cast<unsigned long long>(acc));
    }
}

struct VmmBuffer {
    CUdeviceptr ptr = 0;
    CUmemGenericAllocationHandle handle = 0;
    size_t requested_bytes = 0;
    size_t aligned_bytes = 0;
    int device_id = 0;
    int granted_comp = 0;

    void* data() const { return reinterpret_cast<void*>(ptr); }
    template <typename T> T* as() const { return reinterpret_cast<T*>(ptr); }
    bool is_compressed() const { return granted_comp == CU_MEM_ALLOCATION_COMP_GENERIC; }
};

inline void ensure_driver_init() {
    static bool initialized = false;
    if (!initialized) {
        ZPLANE_CHECK_CU(cuInit(0));
        // Ensure a CUDA runtime primary context exists on the active device
        int dev = 0;
        ZPLANE_CHECK_CUDA(cudaGetDevice(&dev));
        ZPLANE_CHECK_CUDA(cudaFree(nullptr));
        initialized = true;
    }
}

// Allocate VMM memory on the active CUDA device with optional hardware compression.
// If fail_closed == true and compress == true, aborts with a clear diagnostic if the
// GPU/driver does not grant CU_MEM_ALLOCATION_COMP_GENERIC.
inline VmmBuffer alloc_vmm(size_t bytes, bool compress, bool fail_closed = true) {
    ensure_driver_init();
    int dev = 0;
    ZPLANE_CHECK_CUDA(cudaGetDevice(&dev));

    VmmBuffer buf;
    buf.requested_bytes = bytes;
    buf.device_id = dev;

    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    prop.allocFlags.compressionType =
        compress ? CU_MEM_ALLOCATION_COMP_GENERIC : CU_MEM_ALLOCATION_COMP_NONE;

    size_t gran = 0;
    ZPLANE_CHECK_CU(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    if (bytes == 0) bytes = gran;
    buf.aligned_bytes = ((bytes + gran - 1) / gran) * gran;

    ZPLANE_CHECK_CU(cuMemCreate(&buf.handle, buf.aligned_bytes, &prop, 0));

    CUmemAllocationProp granted = {};
    ZPLANE_CHECK_CU(cuMemGetAllocationPropertiesFromHandle(&granted, buf.handle));
    buf.granted_comp = static_cast<int>(granted.allocFlags.compressionType);

    if (compress && fail_closed && buf.granted_comp != CU_MEM_ALLOCATION_COMP_GENERIC) {
        cuMemRelease(buf.handle);
        fprintf(stderr,
                "[zplane] FAIL-CLOSED: Requested CU_MEM_ALLOCATION_COMP_GENERIC (1) on device %d "
                "but driver granted compressionType=%d.\n",
                dev, buf.granted_comp);
        exit(1);
    }

    ZPLANE_CHECK_CU(cuMemAddressReserve(&buf.ptr, buf.aligned_bytes, gran, 0, 0));
    ZPLANE_CHECK_CU(cuMemMap(buf.ptr, buf.aligned_bytes, 0, buf.handle, 0));

    CUmemAccessDesc access = {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = dev;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    ZPLANE_CHECK_CU(cuMemSetAccess(buf.ptr, buf.aligned_bytes, &access, 1));
    return buf;
}

inline void free_vmm(VmmBuffer& buf) {
    if (buf.ptr != 0) {
        ZPLANE_CHECK_CU(cuMemUnmap(buf.ptr, buf.aligned_bytes));
        ZPLANE_CHECK_CU(cuMemAddressFree(buf.ptr, buf.aligned_bytes));
        ZPLANE_CHECK_CU(cuMemRelease(buf.handle));
        buf.ptr = 0;
        buf.handle = 0;
        buf.aligned_bytes = 0;
        buf.granted_comp = 0;
    }
}

// Write device buffer `d_src` -> `dst` via GPU SM L2-ROP path (coalesced 128b stores)
// so Blackwell hardware compression comptags are guaranteed to be set.
inline void write_via_sm(const void* d_src, const VmmBuffer& dst, size_t bytes, cudaStream_t stream = nullptr) {
    int dev = 0;
    ZPLANE_CHECK_CUDA(cudaGetDevice(&dev));
    int sm_count = 0;
    ZPLANE_CHECK_CUDA(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev));
    size_t n_u4 = bytes / 16;
    if (n_u4 > 0) {
        int blocks = sm_count * 8;
        vmm_sm_copy_u4_kernel<<<blocks, 256, 0, stream>>>(
            static_cast<const uint4*>(d_src), dst.as<uint4>(), n_u4);
    }
    size_t rem_off = n_u4 * 16;
    if (rem_off < bytes) {
        size_t rem = bytes - rem_off;
        vmm_sm_copy_tail_kernel<<<(rem + 255) / 256, 256, 0, stream>>>(
            static_cast<const uint8_t*>(d_src), dst.as<uint8_t>(), rem_off, bytes);
    }
    ZPLANE_CHECK_CUDA(cudaGetLastError());
}

// Upload host data into a COMP_GENERIC=1 VMM buffer safely through a staging buffer + GPU SM L2-ROP writer.
inline void upload_via_sm(const void* h_src, const VmmBuffer& dst, size_t bytes, cudaStream_t stream = nullptr) {
    void* d_stage = nullptr;
    ZPLANE_CHECK_CUDA(cudaMalloc(&d_stage, bytes));
    ZPLANE_CHECK_CUDA(cudaMemcpyAsync(d_stage, h_src, bytes, cudaMemcpyHostToDevice, stream));
    write_via_sm(d_stage, dst, bytes, stream);
    ZPLANE_CHECK_CUDA(cudaStreamSynchronize(stream));
    ZPLANE_CHECK_CUDA(cudaFree(d_stage));
}

struct ColdL2Flusher {
    VmmBuffer buf;
    uint64_t* d_sink = nullptr;
    int blocks = 0;

    void init(size_t flush_bytes = 512ULL * 1024 * 1024) {
        int dev = 0;
        ZPLANE_CHECK_CUDA(cudaGetDevice(&dev));
        int sm_count = 0;
        ZPLANE_CHECK_CUDA(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev));
        blocks = sm_count * 8;
        buf = alloc_vmm(flush_bytes, false, false);
        ZPLANE_CHECK_CUDA(cudaMemset(buf.data(), 0x5A, flush_bytes));
        ZPLANE_CHECK_CUDA(cudaMalloc(&d_sink, 256 * sizeof(uint64_t)));
        ZPLANE_CHECK_CUDA(cudaMemset(d_sink, 0, 256 * sizeof(uint64_t)));
    }

    void flush(cudaStream_t stream = nullptr) const {
        l2_flush_256b_kernel<<<blocks, 256, 0, stream>>>(
            buf.as<uint4>(), buf.requested_bytes / 16, d_sink);
    }

    void destroy() {
        free_vmm(buf);
        if (d_sink) { cudaFree(d_sink); d_sink = nullptr; }
    }
};

} // namespace zplane
