// zplane_vmm.cuh — CUDA Driver API VMM Allocator for Blackwell L2-ROP Hardware Compression
// (CU_MEM_ALLOCATION_COMP_GENERIC = 1) with fail-closed grant verification, fail-closed
// single-GPU P2P guardrail (CUDA 700 trap), & GPU-SM L2-ROP writer.
//
// Silicon laws (verified on SM120 RTX PRO 6000 GDDR7 and B300 sm_103a HBM3e):
//   1. Compression is requested via cuMemCreate with CU_MEM_ALLOCATION_COMP_GENERIC (0x1)
//      in 2 MiB VMM granularity and verified via cuMemGetAllocationPropertiesFromHandle.
//   2. Physical VRAM footprint is unchanged (100% allocated); savings are pure DRAM/L2 bandwidth.
//   3. CRITICAL (SM120 HtoD vs B300 HtoD, Notes #006/#014): On SM120, populating a COMP_GENERIC=1
//      buffer via host DMA (cudaMemcpyHtoD) bypasses L2-ROP (1.08x), whereas B300 HtoD compresses
//      natively (2.20x). For cross-architecture safety, always populate via a GPU SM kernel
//      (zplane::write_via_sm / zplane::upload_via_sm) using coalesced 128B+ stores
//      (st.global.v4.b32 = 512 B/warp) or TMA S2G.
//   4. CRITICAL P0 GUARDRAIL (Single-GPU-only P2P trap, Note #010): NEVER expose a
//      CU_MEM_ALLOCATION_COMP_GENERIC = 1 VMM handle to remote PCIe P2P peers via cuMemSetAccess
//      (or IPC/NCCL). On SM120, cuMemSetAccess with a remote peer silently returns CUDA_SUCCESS (0),
//      and the first remote peer load hard-faults with CUDA_ERROR_ILLEGAL_ADDRESS (700), poisoning
//      the peer CUDA context. All cuMemSetAccess calls in this header are routed through the
//      fail-closed guard (validate_vmm_access_descs / set_vmm_access / set_vmm_peer_access).
//
// License: MIT (see LICENSE)

#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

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
    int requested_comp = 0;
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

// Query live CUDA Driver handle properties to determine whether `handle` has
// CU_MEM_ALLOCATION_COMP_GENERIC = 1. Fails closed (returns true) if `handle`
// is non-zero and cannot be queried cleanly.
inline bool is_handle_compressed(CUmemGenericAllocationHandle handle) {
    if (handle == 0) return false;
    CUmemAllocationProp prop = {};
    CUresult rc = cuMemGetAllocationPropertiesFromHandle(&prop, handle);
    if (rc != CUDA_SUCCESS) return true; // fail-closed on unverifiable handle
    return prop.allocFlags.compressionType == CU_MEM_ALLOCATION_COMP_GENERIC;
}

// Fail-closed validator preventing remote peer P2P cuMemSetAccess exposure of
// CU_MEM_ALLOCATION_COMP_GENERIC = 1 allocations (Note #010: PCIe BAR1 peer traffic
// bypasses the owner GPU's local L2-ROP comptag decompression path; cuMemSetAccess
// silently returns CUDA_SUCCESS (0) and the first remote peer load hard-faults with
// CUDA_ERROR_ILLEGAL_ADDRESS (700), poisoning the peer CUDA context).
inline CUresult validate_vmm_access_descs(int owner_device,
                                          bool compressed,
                                          const CUmemAccessDesc* descs,
                                          size_t count,
                                          char* err_buf = nullptr,
                                          size_t err_buf_len = 0) {
    if (count > 0 && descs == nullptr) {
        if (err_buf && err_buf_len > 0) {
            snprintf(err_buf, err_buf_len,
                     "[zplane] FAIL-CLOSED P2P GUARD: null CUmemAccessDesc array with count=%zu.",
                     count);
        }
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (!compressed) return CUDA_SUCCESS;

    for (size_t i = 0; i < count; ++i) {
        if (descs[i].flags == CU_MEM_ACCESS_FLAGS_PROT_NONE) continue;
        const bool is_owner_device =
            (descs[i].location.type == CU_MEM_LOCATION_TYPE_DEVICE) &&
            (descs[i].location.id == owner_device);
        if (!is_owner_device) {
            char msg[512];
            snprintf(
                msg, sizeof(msg),
                "[zplane] FAIL-CLOSED P2P GUARD: REFUSING cuMemSetAccess peer exposure "
                "(location.type=%d, location.id=%d != owner device=%d) on "
                "CU_MEM_ALLOCATION_COMP_GENERIC=1 allocation. Per Note #010, PCIe P2P over "
                "COMP_GENERIC=1 silently passes cuMemSetAccess(CUDA_SUCCESS=0) and then "
                "hard-faults CUDA_ERROR_ILLEGAL_ADDRESS (700) on first remote peer load, "
                "poisoning the peer CUDA context. Keep COMP_GENERIC=1 buffers strictly "
                "single-GPU local or allocate CU_MEM_ALLOCATION_COMP_NONE (0) for P2P/IPC/NCCL.",
                static_cast<int>(descs[i].location.type), descs[i].location.id, owner_device);
            if (err_buf && err_buf_len > 0) {
                snprintf(err_buf, err_buf_len, "%s", msg);
            } else {
                fprintf(stderr, "%s\n", msg);
            }
            return CUDA_ERROR_NOT_PERMITTED;
        }
    }
    return CUDA_SUCCESS;
}

// Guarded wrapper around cuMemSetAccess: checks both VmmBuffer metadata and live driver
// handle properties via cuMemGetAllocationPropertiesFromHandle before allowing access.
// When fail_closed == true, aborts on any peer P2P violation; when false, returns
// CUDA_ERROR_NOT_PERMITTED without invoking cuMemSetAccess.
inline CUresult set_vmm_access(const VmmBuffer& buf,
                               const CUmemAccessDesc* descs,
                               size_t count,
                               bool fail_closed = true,
                               char* err_buf = nullptr,
                               size_t err_buf_len = 0) {
    const bool compressed =
        buf.is_compressed() ||
        (buf.requested_comp == CU_MEM_ALLOCATION_COMP_GENERIC) ||
        (buf.handle != 0 && is_handle_compressed(buf.handle));

    char local_err[512] = {};
    CUresult guard_rc = validate_vmm_access_descs(
        buf.device_id, compressed, descs, count, local_err, sizeof(local_err));
    if (guard_rc != CUDA_SUCCESS) {
        if (err_buf && err_buf_len > 0) {
            snprintf(err_buf, err_buf_len, "%s", local_err);
        }
        if (fail_closed || !err_buf) {
            fprintf(stderr, "%s\n", local_err);
        }
        if (fail_closed) exit(1);
        return guard_rc;
    }

    CUresult rc = cuMemSetAccess(buf.ptr, buf.aligned_bytes, descs, count);
    if (rc != CUDA_SUCCESS && fail_closed) {
        ZPLANE_CHECK_CU(rc);
    }
    return rc;
}

// Configure peer GPU access on a VmmBuffer. Refuses any remote peer (device != buf.device_id)
// on CU_MEM_ALLOCATION_COMP_GENERIC = 1 handles before calling cuMemSetAccess (Note #010).
// Passing only buf.device_id (or num_peers == 0) grants local-only access cleanly.
inline CUresult set_vmm_peer_access(const VmmBuffer& buf,
                                    const int* peer_devices,
                                    size_t num_peers,
                                    bool fail_closed = true,
                                    char* err_buf = nullptr,
                                    size_t err_buf_len = 0) {
    std::vector<CUmemAccessDesc> descs;
    descs.reserve(1 + num_peers);

    CUmemAccessDesc owner = {};
    owner.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    owner.location.id = buf.device_id;
    owner.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    descs.push_back(owner);

    for (size_t i = 0; i < num_peers; ++i) {
        int pd = peer_devices[i];
        if (pd == buf.device_id) continue;
        bool dup = false;
        for (size_t j = 1; j < descs.size(); ++j) {
            if (descs[j].location.id == pd) { dup = true; break; }
        }
        if (dup) continue;
        CUmemAccessDesc peer = {};
        peer.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        peer.location.id = pd;
        peer.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        descs.push_back(peer);
    }

    return set_vmm_access(buf, descs.data(), descs.size(), fail_closed, err_buf, err_buf_len);
}

// Fail-closed helper to refuse passing a COMP_GENERIC=1 VmmBuffer into any multi-GPU
// P2P, IPC, or NCCL path (Note #010: CUDA_ERROR_ILLEGAL_ADDRESS 700 silent trap).
inline CUresult check_not_compressed_for_p2p(const VmmBuffer& buf,
                                             const char* context = "P2P",
                                             bool fail_closed = true,
                                             char* err_buf = nullptr,
                                             size_t err_buf_len = 0) {
    const bool compressed =
        buf.is_compressed() ||
        (buf.requested_comp == CU_MEM_ALLOCATION_COMP_GENERIC) ||
        (buf.handle != 0 && is_handle_compressed(buf.handle));
    if (!compressed) return CUDA_SUCCESS;

    char msg[512];
    snprintf(
        msg, sizeof(msg),
        "[zplane] FAIL-CLOSED P2P GUARD: REFUSING %s on COMP_GENERIC=1 VMM buffer "
        "(owner dev=%d, ptr=0x%llx). Per Note #010, PCIe P2P over COMP_GENERIC=1 silently "
        "passes cuMemSetAccess(CUDA_SUCCESS=0) then hard-faults CUDA_ERROR_ILLEGAL_ADDRESS "
        "(700) on first remote peer load, poisoning the peer CUDA context. Keep COMP_GENERIC=1 "
        "single-GPU only.",
        context ? context : "P2P", buf.device_id, static_cast<unsigned long long>(buf.ptr));
    if (err_buf && err_buf_len > 0) {
        snprintf(err_buf, err_buf_len, "%s", msg);
    }
    if (fail_closed || !err_buf) {
        fprintf(stderr, "%s\n", msg);
    }
    if (fail_closed) exit(1);
    return CUDA_ERROR_NOT_PERMITTED;
}

// Allocate device-private VMM memory on the active CUDA device with optional hardware
// compression. If fail_closed == true and compress == true, aborts with a clear diagnostic
// if the GPU/driver does not grant CU_MEM_ALLOCATION_COMP_GENERIC.
inline VmmBuffer alloc_vmm(size_t bytes, bool compress, bool fail_closed = true) {
    ensure_driver_init();
    int dev = 0;
    ZPLANE_CHECK_CUDA(cudaGetDevice(&dev));

    VmmBuffer buf;
    buf.requested_bytes = bytes;
    buf.device_id = dev;

    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE; // device-private: never export IPC/P2P
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    prop.allocFlags.compressionType =
        compress ? CU_MEM_ALLOCATION_COMP_GENERIC : CU_MEM_ALLOCATION_COMP_NONE;
    buf.requested_comp = static_cast<int>(prop.allocFlags.compressionType);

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
    set_vmm_access(buf, &access, 1, /*fail_closed=*/true);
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
        buf.requested_comp = 0;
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
