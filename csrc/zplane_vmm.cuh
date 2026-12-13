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
//   5. DUAL B300 NV-HBI WRITE LAW (Note #027, sm_103a 76+72 dual-die):
//      - Clean read-only weights (<= 32 MiB/die) transparently replicate into local peer-L2 shadow
//        cache across NV-HBI at 21.96 TB/s and +0.48 pJ/B dyn (~0% tax) -> no die-pinning needed.
//      - Dirty STG writes crossing NV-HBI to the remote home die drop BW 1.72x (8.065 -> 4.682 TB/s),
//        surge +99.01 W (478.05 -> 577.06 W), and pay +39.78 pJ/B dyn (2.54x) / +63.98 pJ/B tot
//        (2.08x, 76.5% of HBM3e cost). Use opt-in DieWritePartition (calibrated via ATOMG.ADD's
//        +407.4 cyc home-die cliff, NEVER LDG.E.CG) on write-heavy B300 kernels.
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

// ============================================================================
// RD7 #027: UDP Uniform Addressing & Hardware Introspection Helpers
// ============================================================================
// Explicit warp-uniform broadcast (SHFL.IDX lane 0) so ptxas lowers warp-uniform
// base pointers and loop strides onto UDP (UIMAD/UIADD3/UR), reclaiming TDP
// headroom (+3.96% B300 @ 0% dcyc; +4.82%-8.00% SM120 under 400 W cap).
__device__ __forceinline__ int warp_uniform_i32(int v) {
    return __shfl_sync(0xffffffffu, v, 0);
}

__device__ __forceinline__ uint32_t read_smid() {
    uint32_t id;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
    return id;
}

__device__ __forceinline__ uint64_t read_globaltimer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Coalesced GPU-SM writer (512 B/warp via st.global.v4.b32) that routes writes through
// Blackwell's L2-ROP hardware compressor so comptags are populated deterministically.
__global__ void vmm_sm_copy_u4_kernel(const uint4* __restrict__ src,
                                      uint4* __restrict__ dst,
                                      size_t n_u4) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint32_t tx   = threadIdx.x;
    for (size_t base = static_cast<size_t>(blockIdx.x) * blockDim.x;
         base < n_u4;
         base += stride) {
        if (base + tx >= n_u4) break;
        const uint4* s_base = src + base; // CTA-uniform -> UDP (UIMAD/UIADD3)
        uint4*       d_base = dst + base; // CTA-uniform -> UDP (UIMAD/UIADD3)
        uint4 v = s_base[tx];
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                     :: "l"(d_base + tx), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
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
    const size_t stride  = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint32_t tx    = threadIdx.x;
    const size_t n_pairs = n_u4 >> 1;
    uint64_t acc = 0;
    for (size_t base = static_cast<size_t>(blockIdx.x) * blockDim.x;
         base < n_pairs;
         base += stride) {
        if (base + tx >= n_pairs) break;
        const char* p_base = reinterpret_cast<const char*>(p) + (base << 5); // CTA-uniform -> UDP
        uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
        asm volatile(
            "ld.global.L1::evict_first.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3), "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
            : "l"(p_base + (static_cast<size_t>(tx) << 5)));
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

// ============================================================================
// RD7 #027: B300 (sm_103a) Dual-Die Write Partitioning Helper (76+72 SMs)
// ============================================================================
// Compile-time B300 dual-die architecture metadata (also selectable at runtime
// via DieWritePartition::init_from_atomg_probe or ZPLANE_B300_DIE_LOCAL_WRITES=1):
//   - B300 packages 148 SMs as Die 0 = 76 SMs + Die 1 = 72 SMs over a 10 TB/s
//     NV-HBI bridge with 50/50 L2 homing (24,576 + 24,576 blocks).
//   - Clean read-only weights <= 32 MiB/die replicate transparently into local
//     peer-L2 shadow cache (+0.48 pJ/B dyn, 21.96 TB/s) -> no die-pinning needed.
//   - Dirty STG writes crossing NV-HBI pay +39.78 pJ/B dyn (2.54x), +63.98 pJ/B
//     total (2.08x), +99.01 W chip power, and a 1.72x BW drop (8.065 -> 4.682 TB/s).
//   - Ground-truth die mapping MUST probe ATOMG.ADD (+407.4 cyc cliff: 312c local
//     vs 720c remote) on an UNCOMPRESSED (COMP_NONE) buffer — NEVER LDG.E.CG
//     (masked by peer-L2 shadow caching) and NEVER ATOMG on COMP_GENERIC=1 on B300
//     (where L2 atomics wipe comptags per Notes #014/#022).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1030)
constexpr bool kArchIsB300DualDie = true;
#else
constexpr bool kArchIsB300DualDie = false;
#endif
constexpr int    kB300Die0SmCount                = 76;
constexpr int    kB300Die1SmCount                = 72;
constexpr int    kB300TotalSmCount               = 148;
constexpr size_t kB300PeerL2ShadowMaxBytesPerDie = 32ULL * 1024ULL * 1024ULL;
constexpr uint64_t kB300AtomgDieCliffCycles      = 150ULL; // separates ~312c local vs ~720c NV-HBI (+407.4c cliff)

inline bool b300_die_local_writes_enabled() {
    const char* v = getenv("ZPLANE_B300_DIE_LOCAL_WRITES");
    return v != nullptr && v[0] != '\0' && atoi(v) != 0;
}

inline bool is_device_b300_dual_die(int dev) {
    int major = 0, minor = 0;
    ZPLANE_CHECK_CUDA(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    ZPLANE_CHECK_CUDA(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    return (major == 10 && minor == 3);
}

// Lightweight POD view passed by value to opt-in die-local write kernels.
// Uses scalar fields (no dynamic-indexed small arrays) so NVCC keeps all fields
// in registers / constant bank with 0 local stack spills (STACK:0).
struct DieWritePartitionView {
    const uint8_t*  sm_die = nullptr;            // [sm_count], 0 or 1 (ATOMG.ADD calibrated)
    const uint32_t* die0_chunks = nullptr;       // chunk IDs homed on Die 0
    const uint32_t* die1_chunks = nullptr;       // chunk IDs homed on Die 1
    uint32_t*       die_cursor = nullptr;        // [2] atomic chunk cursors (reset per launch)
    size_t          chunk_groups = 0;            // work groups per chunk
    uint32_t        die0_chunk_count = 0;
    uint32_t        die1_chunk_count = 0;
    uint32_t        sm_count = 0;
    uint32_t        is_dual_die = 0;             // 1 on B300 dual-die, 0 on single-die (SM120)
};

// CTA-wide home-die chunk claimer with wait-free peer-die tail stealing:
//   - Full-chip B300 grids keep local SMs draining home-die STG chunks (avoiding
//     +39.78 pJ/B dyn / +99.01 W cross-die NV-HBI write tax).
//   - Once local-die work finishes, stealing from (my_die ^ 1) guarantees 100%
//     exact once-only coverage under any grid size, GreenCtx split, or B300 N<=8
//     Die-1 GigaThread placement (Note #026), with zero deadlock risk.
__device__ __forceinline__ bool claim_die_local_chunk(const DieWritePartitionView& part,
                                                      uint32_t my_die,
                                                      uint32_t* s_chunk_id,
                                                      uint32_t* out_chunk_id) {
    if (threadIdx.x == 0) {
        uint32_t cid = 0xFFFFFFFFu;
        const uint32_t d = my_die & 1u;
        const uint32_t local_cnt = (d == 0u) ? part.die0_chunk_count : part.die1_chunk_count;
        const uint32_t* local_ptr = (d == 0u) ? part.die0_chunks : part.die1_chunks;
        if (local_cnt > 0u) {
            uint32_t slot = atomicAdd(&part.die_cursor[d], 1u);
            if (slot < local_cnt) {
                cid = local_ptr[slot];
            }
        }
        if (cid == 0xFFFFFFFFu) {
            const uint32_t od = d ^ 1u;
            const uint32_t peer_cnt = (od == 0u) ? part.die0_chunk_count : part.die1_chunk_count;
            const uint32_t* peer_ptr = (od == 0u) ? part.die0_chunks : part.die1_chunks;
            if (peer_cnt > 0u) {
                uint32_t oslot = atomicAdd(&part.die_cursor[od], 1u);
                if (oslot < peer_cnt) {
                    cid = peer_ptr[oslot];
                }
            }
        }
        *s_chunk_id = cid;
    }
    __syncthreads();
    uint32_t cid = *s_chunk_id;
    __syncthreads(); // ensure every thread reads *s_chunk_id before next claim overwrites it
    *out_chunk_id = cid;
    return cid != 0xFFFFFFFFu;
}

__global__ void capture_globaltimer_kernel(uint64_t* out_t0) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *out_t0 = read_globaltimer();
}

// Uncontended ATOMG.ADD per-SM home-die latency probe (time-slotted via %globaltimer).
// On B300 sm_103a, local vs remote die separates cleanly by +407.4 cyc (312 vs 720 cyc).
// On single-die SM120, spread stays well below kB300AtomgDieCliffCycles (150 cyc).
__global__ void probe_sm_atomg_latency_kernel(uint32_t* anchor,
                                              uint32_t* sm_claimed,
                                              unsigned long long* sm_lat,
                                              const uint64_t* d_t0,
                                              int sm_count) {
    if (threadIdx.x != 0) return;
    uint32_t sm = read_smid();
    if (sm >= static_cast<uint32_t>(sm_count)) return;
    if (atomicExch(&sm_claimed[sm], 1u) != 0u) return;

    // Exclusive 4 us time slot per SM (<= 0.75 ms chip-wide) avoids atomic queuing noise.
    const uint64_t target_ns = (*d_t0) + static_cast<uint64_t>(sm + 1u) * 4000ULL;
    const uint64_t entry_ns  = read_globaltimer();
    while (read_globaltimer() < target_ns && (read_globaltimer() - entry_ns) < 5000000ULL) {}

    uint32_t dep = atomicAdd(anchor, 1u); // warmup (d_anchor is private scratch)
    unsigned long long t0 = clock64();
    #pragma unroll 1
    for (int i = 0; i < 8; ++i) {
        dep = atomicAdd(anchor, 1u + (dep & 1u));
    }
    unsigned long long t1 = clock64();
    if (dep == 0xFFFFFFFFu) *anchor = dep; // prevent DCE
    sm_lat[sm] = (t1 - t0) >> 3;
}

// Single-SM uncontended ATOMG.ADD chunk home-die classifier on an UNCOMPRESSED (COMP_NONE)
// buffer (adds 0u via runtime zero_mask so buffer contents are untouched while preserving
// a true serial RAW dependency chain; NEVER invoke on COMP_GENERIC=1 on B300).
__global__ void probe_chunk_home_die_atomg_kernel(uint32_t* probe_buf_u32,
                                                  size_t chunk_stride_u32,
                                                  uint32_t num_chunks,
                                                  const uint8_t* sm_die,
                                                  int sm_count,
                                                  uint32_t* job_claimed,
                                                  uint64_t lat_threshold,
                                                  uint32_t zero_mask,
                                                  uint8_t* out_chunk_die) {
    if (threadIdx.x != 0) return;
    uint32_t sm = read_smid();
    if (sm >= static_cast<uint32_t>(sm_count)) return;
    if (sm_die[sm] != 0u) return; // measure strictly from a Die-0 anchor SM
    if (atomicExch(job_claimed, 1u) != 0u) return;

    for (uint32_t c = 0; c < num_chunks; ++c) {
        uint32_t* addr = probe_buf_u32 + static_cast<size_t>(c) * chunk_stride_u32;
        uint32_t dep = atomicAdd(addr, 0u);
        unsigned long long t0 = clock64();
        #pragma unroll 1
        for (int i = 0; i < 4; ++i) {
            dep = atomicAdd(addr, dep & zero_mask); // runtime zero_mask==0 -> unmodified, serial RAW dep
        }
        unsigned long long t1 = clock64();
        if ((dep & zero_mask) == 1u) *addr = dep; // impossible at runtime, prevents DCE
        uint64_t avg_lat = (t1 - t0) >> 2;
        out_chunk_die[c] = (avg_lat >= lat_threshold) ? 1u : 0u;
    }
}

// Opt-in die-local coalesced GPU-SM writer (512 B/warp STG.128) using DieWritePartitionView.
__global__ void vmm_sm_copy_u4_die_local_kernel(const uint4* __restrict__ src,
                                                uint4* __restrict__ dst,
                                                size_t n_u4,
                                                DieWritePartitionView part) {
    __shared__ uint32_t s_chunk_id;
    const uint32_t smid   = read_smid();
    const uint32_t my_die = (part.sm_die && smid < part.sm_count) ? (part.sm_die[smid] & 1u) : 0u;
    const uint32_t tx     = threadIdx.x;
    uint32_t cid = 0;
    while (claim_die_local_chunk(part, my_die, &s_chunk_id, &cid)) {
        const uint32_t u_cid = static_cast<uint32_t>(warp_uniform_i32(static_cast<int>(cid)));
        const size_t c_start = static_cast<size_t>(u_cid) * part.chunk_groups;
        const size_t c_end   = (c_start + part.chunk_groups < n_u4) ? (c_start + part.chunk_groups) : n_u4;
        for (size_t base = c_start; base < c_end; base += blockDim.x) {
            if (base + tx < c_end) {
                const uint4* s_base = src + base;
                uint4*       d_base = dst + base;
                uint4 v = s_base[tx];
                asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                             :: "l"(d_base + tx), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
            }
        }
    }
}

// Host manager for B300 dual-die write partitioning (ATOMG.ADD calibrated or synthetic for testing).
struct DieWritePartition {
    uint8_t*  d_sm_die = nullptr;
    uint32_t* d_die_chunks[2] = {nullptr, nullptr};
    uint32_t* d_die_cursor = nullptr;
    uint32_t  die_chunk_count[2] = {0, 0};
    uint32_t  die_sm_count[2] = {0, 0};
    size_t    chunk_groups = 0;
    uint32_t  sm_count = 0;
    bool      is_dual_die = false;
    uint64_t  observed_sm_spread_cyc = 0;

    void destroy() {
        if (d_sm_die)        { cudaFree(d_sm_die); d_sm_die = nullptr; }
        if (d_die_chunks[0]) { cudaFree(d_die_chunks[0]); d_die_chunks[0] = nullptr; }
        if (d_die_chunks[1]) { cudaFree(d_die_chunks[1]); d_die_chunks[1] = nullptr; }
        if (d_die_cursor)    { cudaFree(d_die_cursor); d_die_cursor = nullptr; }
        die_chunk_count[0] = die_chunk_count[1] = 0;
        die_sm_count[0] = die_sm_count[1] = 0;
        chunk_groups = 0;
        sm_count = 0;
        is_dual_die = false;
        observed_sm_spread_cyc = 0;
    }

    // Calibrate SM->die (76+72 on B300, single-die on SM120) and per-chunk home-die worklists
    // via ground-truth ATOMG.ADD probing on an UNCOMPRESSED (COMP_NONE) buffer `probe_buf_u32`.
    void init_from_atomg_probe(uint32_t* probe_buf_u32,
                               size_t total_groups,
                               size_t groups_per_chunk,
                               size_t u32_per_group) {
        destroy();
        int dev = 0;
        ZPLANE_CHECK_CUDA(cudaGetDevice(&dev));
        int smc = 0;
        ZPLANE_CHECK_CUDA(cudaDeviceGetAttribute(&smc, cudaDevAttrMultiProcessorCount, dev));
        sm_count = static_cast<uint32_t>(smc);
        chunk_groups = (groups_per_chunk > 0) ? groups_per_chunk : 256;
        uint32_t num_chunks = static_cast<uint32_t>((total_groups + chunk_groups - 1) / chunk_groups);

        uint32_t *d_anchor = nullptr, *d_sm_claimed = nullptr;
        unsigned long long* d_sm_lat = nullptr;
        uint64_t* d_t0 = nullptr;
        ZPLANE_CHECK_CUDA(cudaMalloc(&d_anchor, sizeof(uint32_t)));
        ZPLANE_CHECK_CUDA(cudaMalloc(&d_sm_claimed, sm_count * sizeof(uint32_t)));
        ZPLANE_CHECK_CUDA(cudaMalloc(&d_sm_lat, sm_count * sizeof(unsigned long long)));
        ZPLANE_CHECK_CUDA(cudaMalloc(&d_t0, sizeof(uint64_t)));
        ZPLANE_CHECK_CUDA(cudaMemset(d_anchor, 0, sizeof(uint32_t)));
        ZPLANE_CHECK_CUDA(cudaMemset(d_sm_claimed, 0, sm_count * sizeof(uint32_t)));
        ZPLANE_CHECK_CUDA(cudaMemset(d_sm_lat, 0, sm_count * sizeof(unsigned long long)));

        capture_globaltimer_kernel<<<1, 1>>>(d_t0);
        probe_sm_atomg_latency_kernel<<<sm_count * 2, 32>>>(d_anchor, d_sm_claimed, d_sm_lat, d_t0, smc);
        ZPLANE_CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<unsigned long long> h_lat(sm_count, 0);
        ZPLANE_CHECK_CUDA(cudaMemcpy(h_lat.data(), d_sm_lat, sm_count * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        cudaFree(d_anchor); cudaFree(d_sm_claimed); cudaFree(d_sm_lat); cudaFree(d_t0);

        uint64_t min_lat = UINT64_MAX, max_lat = 0;
        for (uint32_t s = 0; s < sm_count; ++s) {
            if (h_lat[s] > 0) {
                if (h_lat[s] < min_lat) min_lat = h_lat[s];
                if (h_lat[s] > max_lat) max_lat = h_lat[s];
            }
        }
        observed_sm_spread_cyc = (max_lat > min_lat) ? (max_lat - min_lat) : 0;
        const bool arch_b300 = is_device_b300_dual_die(dev);
        is_dual_die = arch_b300 && (observed_sm_spread_cyc >= kB300AtomgDieCliffCycles);
        const uint64_t threshold = (min_lat + max_lat) / 2;

        std::vector<uint8_t> h_sm_die(sm_count, 0);
        die_sm_count[0] = die_sm_count[1] = 0;
        for (uint32_t s = 0; s < sm_count; ++s) {
            uint8_t d = (is_dual_die && h_lat[s] >= threshold) ? 1u : 0u;
            h_sm_die[s] = d;
            die_sm_count[d]++;
        }

        ZPLANE_CHECK_CUDA(cudaMalloc(&d_sm_die, sm_count * sizeof(uint8_t)));
        ZPLANE_CHECK_CUDA(cudaMemcpy(d_sm_die, h_sm_die.data(), sm_count * sizeof(uint8_t), cudaMemcpyHostToDevice));

        std::vector<uint32_t> chunks[2];
        if (is_dual_die && probe_buf_u32 != nullptr && num_chunks > 0) {
            uint8_t* d_chunk_die = nullptr;
            uint32_t* d_job = nullptr;
            ZPLANE_CHECK_CUDA(cudaMalloc(&d_chunk_die, num_chunks * sizeof(uint8_t)));
            ZPLANE_CHECK_CUDA(cudaMalloc(&d_job, sizeof(uint32_t)));
            ZPLANE_CHECK_CUDA(cudaMemset(d_chunk_die, 0, num_chunks * sizeof(uint8_t)));
            ZPLANE_CHECK_CUDA(cudaMemset(d_job, 0, sizeof(uint32_t)));

            probe_chunk_home_die_atomg_kernel<<<sm_count * 2, 32>>>(
                probe_buf_u32, chunk_groups * u32_per_group, num_chunks,
                d_sm_die, smc, d_job, threshold, /*zero_mask=*/0u, d_chunk_die);
            ZPLANE_CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<uint8_t> h_cdie(num_chunks, 0);
            ZPLANE_CHECK_CUDA(cudaMemcpy(h_cdie.data(), d_chunk_die, num_chunks * sizeof(uint8_t), cudaMemcpyDeviceToHost));
            cudaFree(d_chunk_die); cudaFree(d_job);

            for (uint32_t c = 0; c < num_chunks; ++c) chunks[h_cdie[c] & 1u].push_back(c);
        } else {
            chunks[0].reserve(num_chunks);
            for (uint32_t c = 0; c < num_chunks; ++c) chunks[0].push_back(c);
        }

        upload_chunk_lists(chunks[0], chunks[1]);
    }

    // Build a deterministic 2-die partition (emulating B300's 76+72 SM split and 50/50
    // striped chunks) for unit-testing die-local write routing on single-die SM120 GPUs.
    void init_synthetic_2die(size_t total_groups, size_t groups_per_chunk) {
        destroy();
        int dev = 0;
        ZPLANE_CHECK_CUDA(cudaGetDevice(&dev));
        int smc = 0;
        ZPLANE_CHECK_CUDA(cudaDeviceGetAttribute(&smc, cudaDevAttrMultiProcessorCount, dev));
        sm_count = static_cast<uint32_t>(smc);
        chunk_groups = (groups_per_chunk > 0) ? groups_per_chunk : 256;
        is_dual_die = true;

        std::vector<uint8_t> h_sm_die(sm_count, 0);
        uint32_t split_sm = (sm_count == kB300TotalSmCount)
                          ? static_cast<uint32_t>(kB300Die0SmCount)
                          : (sm_count / 2);
        die_sm_count[0] = die_sm_count[1] = 0;
        for (uint32_t s = 0; s < sm_count; ++s) {
            uint8_t d = (s < split_sm) ? 0u : 1u;
            h_sm_die[s] = d;
            die_sm_count[d]++;
        }
        ZPLANE_CHECK_CUDA(cudaMalloc(&d_sm_die, sm_count * sizeof(uint8_t)));
        ZPLANE_CHECK_CUDA(cudaMemcpy(d_sm_die, h_sm_die.data(), sm_count * sizeof(uint8_t), cudaMemcpyHostToDevice));

        uint32_t num_chunks = static_cast<uint32_t>((total_groups + chunk_groups - 1) / chunk_groups);
        std::vector<uint32_t> chunks[2];
        for (uint32_t c = 0; c < num_chunks; ++c) chunks[c & 1u].push_back(c);
        upload_chunk_lists(chunks[0], chunks[1]);
    }

    void reset_cursors(cudaStream_t stream = nullptr) const {
        if (d_die_cursor) {
            ZPLANE_CHECK_CUDA(cudaMemsetAsync(d_die_cursor, 0, 2 * sizeof(uint32_t), stream));
        }
    }

    DieWritePartitionView view() const {
        DieWritePartitionView v;
        v.sm_die = d_sm_die;
        v.die0_chunks = d_die_chunks[0];
        v.die1_chunks = d_die_chunks[1];
        v.die_cursor = d_die_cursor;
        v.chunk_groups = chunk_groups;
        v.die0_chunk_count = die_chunk_count[0];
        v.die1_chunk_count = die_chunk_count[1];
        v.sm_count = sm_count;
        v.is_dual_die = is_dual_die ? 1u : 0u;
        return v;
    }

private:
    void upload_chunk_lists(const std::vector<uint32_t>& c0, const std::vector<uint32_t>& c1) {
        die_chunk_count[0] = static_cast<uint32_t>(c0.size());
        die_chunk_count[1] = static_cast<uint32_t>(c1.size());
        if (!c0.empty()) {
            ZPLANE_CHECK_CUDA(cudaMalloc(&d_die_chunks[0], c0.size() * sizeof(uint32_t)));
            ZPLANE_CHECK_CUDA(cudaMemcpy(d_die_chunks[0], c0.data(), c0.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        }
        if (!c1.empty()) {
            ZPLANE_CHECK_CUDA(cudaMalloc(&d_die_chunks[1], c1.size() * sizeof(uint32_t)));
            ZPLANE_CHECK_CUDA(cudaMemcpy(d_die_chunks[1], c1.data(), c1.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        }
        ZPLANE_CHECK_CUDA(cudaMalloc(&d_die_cursor, 2 * sizeof(uint32_t)));
        ZPLANE_CHECK_CUDA(cudaMemset(d_die_cursor, 0, 2 * sizeof(uint32_t)));
    }
};

} // namespace zplane
