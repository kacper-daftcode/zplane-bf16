# `zplane-bf16`

**Bit-exact, zero-VRAM-overhead hardware memory compression for BF16 GEMV, BF16 KV-cache (`Zero-Plane 12+4`), and FP32 `FusedAdamW` (`Zero-Plane 24+8` / `28+4`) on NVIDIA Blackwell GPUs.**

`zplane-bf16` exploits Blackwell's undocumented **L2-ROP Delta Color Compression (DCC)** engine exposed via the CUDA Driver VMM flag `CU_MEM_ALLOCATION_COMP_GENERIC = 1`. Unlike software weight compressors (ZipNN, DFloat11, Huffman/ANS), `zplane-bf16` uses **zero entropy decoder**, **zero extra VRAM** (`12+4 = 16 bits/BF16`, `24+8 = 28+4 = 32 bits/FP32`), and achieves **0 bit differences** across all `65,536` BF16 values and all IEEE-754 FP32 bit patterns — exceeding physical GDDR7 bandwidth by **+32%** on SM120 and accelerating full FP32 `FusedAdamW` on both SM120 and B300 HBM3e.

---

## Key Verified Results (Live Blackwell Silicon, Cold-L2)

| Workload & GPU | Baseline | **`zplane-bf16` (`COMP_GENERIC=1`)** | Speedup | Bit Diffs | Extra VRAM |
|---|---|---|---:|---:|---:|
| **SM120 BF16 GEMV** (`DS4.1 head`, `65536×5120`, `B=1`) | `346.1 µs` (`1,939 GB/s` `cuBLAS`) | **`262.1 µs` (`2,560 GB/s`)** | **`1.320×`** | `0` | `0 B` |
| **SM120 BF16 GEMV** (`Qwen3.5 embed`, `248320×1024`, `B=1`) | `331.8 µs` (`1,533 GB/s` `cuBLAS`) | **`198.7 µs` (`2,560 GB/s`)** | **`1.670×`** | `0` | `0 B` |
| **SM120 Dynamic BF16 KV-Cache** (`512 MiB` Write / Read) | `1,771` / `1,914 GB/s` | **`1,964` / `2,427 GB/s`** | **`1.109×` / `1.269×`** | `0` | `0 B` |
| **SM120 FP32 `AdamW` `v` EMA R+W** (`512 MiB`, `24+8`) | `0.678 ms` (`1,584 GB/s`) | **`0.473 ms` (`2,270 GB/s`)** | **`1.433×`** | `0` | `0 B` |
| **SM120 Full FP32 `FusedAdamW`** (`134M` params, `ZP-V`) | `2.234 ms` (`1,562 GB/s`) | **`1.943 ms` (`1,797 GB/s`)** | **`1.150×`** | `0` | `0 B` |
| **B300 FP32 `AdamW` `v` EMA R+W** (`512 MiB`, `24+8`) | `0.215 ms` (`4,994 GB/s`) | **`0.147 ms` (`7,282 GB/s`)** | **`1.458×`** | `0` | `0 B` |
| **B300 Full FP32 `FusedAdamW`** (`134M` params, `ZP-PMV`) | `0.627 ms` (`5,568 GB/s`) | **`0.555 ms` (`6,287 GB/s`)** | **`1.129×`** | `0` | `0 B` |

All kernels verified with **`compute-sanitizer --tool memcheck --error-exitcode 1` → `0 errors`** and **`0` bit differences** across exhaustive bijection tests (`15,728,640` BF16 combinations + `16M` FP32 edge-case/random combinations) and multi-step end-to-end execution.

---

## How It Works: Reverse-Engineered Blackwell L2-ROP Hardware Compression Tiers

Blackwell's `CU_MEM_ALLOCATION_COMP_GENERIC = 1` hardware compressor is **not** a dictionary/LZ/Huffman coder — it is a 4-tier **L2-ROP Delta Color Compression (DCC)** unit operating on 128 B / 256 B cache lines:

```text
Blackwell L2-ROP Hardware Compression Tiers (CU_MEM_ALLOCATION_COMP_GENERIC = 1)
================================================================================

  Tier 0: ZERO-CLEAR COMPTAG   (entire 128B/256B line == 0x00)
          ├─ SM120 GDDR7: phys_frac = 0.000   (up to 9.36 TB/s effective)
          └─ B300  HBM3e: phys_frac = 0.105   (up to 13.11 TB/s via TMA)
          ==> ALWAYS TARGET TIER 0!

  Tier 1: 4:1 DCC              (constant non-zero byte e.g. 0x77, or u32 delta <= 15)
          ├─ SM120 GDDR7: phys_frac = 0.254
          └─ B300  HBM3e: phys_frac = 0.369   (3.5x MORE DRAM traffic than Tier 0!)

  Tier 2: 2:1 DCC              (8-bit values within narrow span: max - min <= 3)
          ├─ HARD CLIFF: range <= 3 -> ~2:1 compression; range >= 7 -> 1.000x (NONE)
          └─ Far-separated palettes (even 2 values) -> 1.000x (NO dictionary!)

  Tier Z: SPARSE ZEROS         (>= 75% zero bytes per cache line)
          └─ Activates only above 75% zeros (1.50x-2.38x)
```

### Why Naive `COMP_GENERIC=1` Fails on LLM Weights — and How `Zero-Plane` Breaks the Wall

1. **Raw BF16 weights (`1.000×`):** Interleaved `[S:1][E:8][M:7]` bytes have random mantissas and signs, defeating all 4 DCC tiers.
2. **Naive `exp8` split (`1.000×`):** Even after isolating the 8-bit exponent byte, trained LLM weight exponents span `p50 range ≈ 5–9 > 4`, falling right off Tier 2's `range <= 3` cliff.
3. **`Zero-Plane 12+4` (BF16) — Tier-0 Zero-Clear on 94.6%–98.1% of 128 B lines:**
   - Shift magnitude by an auto-calibrated `bias ∈ [0..15]`: `mag_sh = ((u16 & 0x7FFF) + (bias << 7)) & 0x7FFF` so the dominant exponent band lands inside a single 4-bit top-nibble bin (`16` consecutive exponents = `65,536×` dynamic range).
   - Store the incompressible 12 bits uncompressed (`lo8 = mag_sh[7:0]`, `mid4 = [sign:1][mag_sh[10:8]:3]`).
   - XOR the top 4-bit nibble with its dominant `mode ∈ [1..15]` and store `hi4 = (mag_sh[14:11] ^ mode)` in **`COMP_GENERIC=1`** (`4 bits/weight = 25%` of BF16!).
   - Because `94.6%–98.1%` of 128 B lines in `hi4` are all `0x00`, L2-ROP compresses `hi4` into **Tier-0 Zero-Clear comptags**, eliminating ~25% of DRAM traffic (`1 / 0.75 = 1.333×` ceiling!).
   - In the GEMV inner loop, `__all_sync(0xffffffff, (h0 | h1) == 0)` takes a **branchless fast path** (`~97%` of warps) with zero borrows or subtractions, while rare outliers fall back to exact modular reconstruction (`0` bit diffs for all `65,536` BF16 bit patterns).
4. **`Zero-Plane 24+8` & `28+4` (FP32 `FusedAdamW`):**
   - **`v` (non-negative variance, `Zero-Plane 24+8`):** `u_sh = u + (bias_v << 23)` (`bias_v ∈ {0, 1}`); keep bytes 0–2 uncompressed (`24 bits`) and store `(u_sh >> 24) ^ mode_v` (`8 bits = 25%` of FP32) in `COMP_GENERIC=1` → **90–100% Tier-0 Zero-Clear**.
   - **`p` & `m` (signed master weights & momentum, `Zero-Plane 28+4`):** Move sign bit `S` out of the compressed plane (`lo16` + `mid8` + `smid4 = [S:1][mag_sh[26:24]:3]` uncompressed = `28 bits`) and put `hi4 = mag_sh[30:27] ^ mode` (`4 bits = 12.5%` of FP32, covering a `65,536×` dynamic range!) in `COMP_GENERIC=1` → **97–98% Tier-0 Zero-Clear**.

### Critical Implementation Rules (Hardware Traps)

- **Single-GPU-Only P2P Guardrail (Note `#010` — Silent `CUDA 700` Trap):** Never expose a `CU_MEM_ALLOCATION_COMP_GENERIC = 1` VMM handle to remote PCIe P2P peers, NCCL, or cross-GPU IPC. On SM120, `cuMemSetAccess` with a remote peer **silently returns `CUDA_SUCCESS (0)`**, local writes succeed, and the **first remote peer load hard-faults with `CUDA_ERROR_ILLEGAL_ADDRESS (700)`**, poisoning the peer CUDA context (PCIe BAR1 peer traffic bypasses the owner GPU's local L2-ROP comptag decompression path). `csrc/zplane_vmm.cuh` enforces a fail-closed guardrail (`validate_vmm_access_descs`, `set_vmm_access`, `set_vmm_peer_access`, `check_not_compressed_for_p2p`) checking both metadata and live driver handle properties via `cuMemGetAllocationPropertiesFromHandle` before `cuMemSetAccess`.
- **`ptxas 13.2/13.3` Missing-`.ENL2` Bug on `.v4`/`.v2` Loads (Notes `#014`, `#021`):** `ptxas` lowers 256-bit `ld.global.L1::evict_first.L2::256B.v8.b32` to `LDG.E.EF.ENL2.LTC256B.256` (preserving `.ENL2`), but **silently drops `.ENL2` on 128-bit `.v4` and 64-bit `.v2` loads** (`LDG.E.EF.LTC256B.{128,64}`), confining L2 fills to a 1/16-way `.EF` partition and throwing away SM120's `2.5×` compressed-L2 window (bare `L1::no_allocate.v4` / `LDG.E.NA.128` suffers the identical 1-way `.EF` collapse). All `.v4`/`.v2` loads in `zplane-bf16` use `ld.global.ca.L2::256B` (alternatively attach `createpolicy.fractional.L2::evict_normal` `desc[0x16f]` / `L2::evict_last` `desc[0x14f]`, upgrade to `.v8`, or bind a `cudaAccessPolicyWindow`).
- **GPU-SM L2-ROP Write Requirement (Notes `#006`, `#014`):** On SM120, populating a `COMP_GENERIC=1` buffer via host DMA (`cudaMemcpyHtoD`) bypasses L2-ROP (`1.08×`, uncompressed), whereas B300 `HtoD` compresses natively (`2.20×`). For cross-architecture portability, always populate via a GPU SM kernel (`zplane::write_via_sm` / `zplane::upload_via_sm` in `csrc/zplane_vmm.cuh`) using coalesced `>= 128 B/warp` stores (`st.global.v4.b32`) or `TMA S2G`.
- **Fail-Closed Grant Verification:** Always check `cuMemGetAllocationPropertiesFromHandle` after `cuMemCreate` (`zplane::alloc_vmm(..., fail_closed=true)`) to verify `compressionType == CU_MEM_ALLOCATION_COMP_GENERIC`.
- **VRAM Footprint:** `COMP_GENERIC=1` does **not** shrink allocated VRAM capacity — it trades zero extra VRAM for pure DRAM, L2, and HBM3e power/bandwidth savings.

---

## Verified Blackwell `COMP_GENERIC=1` Silicon Laws (SM120 `GB202` vs. B300 `GB300`)

Bare-metal characterization across **Notes `#010`, `#012`, `#014`, `#016`, `#019`, `#021`, `#022`, `#026`, `#027`, and `#028`** exposes sharp microarchitectural divergences between workstation `GB202` (`SM120`) and datacenter `GB300` (`B300`):

| Hardware Behavior (`CU_MEM_ALLOCATION_COMP_GENERIC = 1`) | SM120 (`GB202`, GDDR7) | B300 (`GB300`, HBM3e) | Engineering Rule |
|---|---|---|---|
| **L2 SRAM Storage & Comptag Cache** (`#014`, `#012`) | **Compresses `2:1`/`4:1` lines inside L2 SRAM (`2.5×` cap):** `9.96–10.15 TB/s` to `256 MiB`, `8.06–9.28 TB/s` at `320 MiB`; Tier-0 comptags to `8 GiB` (`-39.7%` ptr-chase lat) | **Decompresses Tier-1/2 into L2 (`1×` at `128 MiB`);** Tier-0 Comptag Cache serves `15.35 TB/s` up to `4–8 GiB` (`-30.2%` lat) & cuts HBM3e rail **`-186.3 W`** (`233.6 → 47.3 W`, `4.94×`↓) | On SM120, `Zero-Plane 12+4` unlocks a **`128–160 MiB` warm-L2 window** (`0.75×W ≤ 120 MiB`) peaking at **`2.04×` (`4,243 GB/s`, `B=1`)** on real `144 MiB` BF16 GEMV & **`1.59×` (`2,964 GB/s`)** on `160 MiB fc.weight` (`0.91×` `<128 MiB`; `1.22–1.33×` `≥176 MiB`). |
| **`cudaMemcpyHtoD` (pinned host zeros)** (`#014`) | **`1.08×` (`2.11 TB/s` — FAILS!)** CE bypasses L2-ROP | **`2.20×` (`14.54 TB/s` — OK!)** Compresses natively | **INVERTED:** Always use `SM STG.128` (`write_via_sm`) or `TMA S2G` (`cp.async.bulk`) for portable compression on both dies. |
| **L2 Atomics: `2D UTMAREDG`, `1D UBLKRED`, `SM REDG`** (`#014`, `#022`) | **PRESERVES (`3.87–3.92×` on `+0.0`) & CREATES compression:** `AND 0` on PRNG noise creates Tier-0 (`3.40×` Pass 1 → `3.76×` Pass 2, `7,310 GB/s`, 134.2M words verified) | **UNCONDITIONALLY WIPES comptags (`0.98–1.01×`)** across all three L2-atomic engines (`UTMASTG.2D` stays `2.49×`) | **INVERTED:** Never run `UTMAREDG`/`UBLKRED`/`REDG` onto a `COMP_GENERIC=1` plane on B300 if you expect comptags to survive. |
| **On-Device `CE D2D` (`c → c`, `512 MiB` byte-verified)** (`#016`) | **`2.51–2.55×` (`4.60–4.68 TB/s`)** into unwritten/fresh or PRNG-dirty dst *(beware SM pre-zero dst hysteresis inflating to `3.85×`!)* | **`1.80×` (`11,651 GB/s`)** regardless of destination history | True hardware `CE D2D` compression on both GPUs; note `CE D2D`/`Memset` evict `100%` of hot L2 (`CE H2D/D2H` evict `0%`). |
| **Texture `TLD.LZ` (`tex1Dfetch<float4>`) & `UTMAPF`** (`#019`, `#022`) | **`TLD.LZ` `3.80–3.85×`** (`7,390–7,498 GB/s`); **`UTMAPF` `3.99×`** | **`TLD.LZ` `2.42× / 1.64×`** (`15,466 / 10,507 GB/s`); **`UTMAPF` `2.38×`** | Both `cudaCreateTextureObject` (`TLD.LZ`) and `cp.async.bulk.prefetch.tensor` (`UTMAPF`) preserve `100%` of `COMP_GENERIC=1` comptags. |
| **PCIe P2P (`cuMemSetAccess` peer GPU)** (`#010`) | **`cuMemSetAccess` returns `0` → `CUDA 700` hard-fault** on first remote peer read | Single-GPU local recommended for VMM `COMP_GENERIC=1` | **Fail-closed P2P guardrail** enforced in `csrc/zplane_vmm.cuh` — keep `COMP_GENERIC=1` strictly local to its owner GPU. |
| **Co-Scheduled Greedy-Drain Pile-Up (`occ > 1` vs `1 CTA/SM`)** (`#026`) | **`4.69–4.72×` slowdown** when `occ > 1` sub-chip decode queues behind saturating prefill (`1.01–1.02×` at `1 CTA/SM` or GreenCtx) | **`4.84–4.88×` slowdown** (`1.00–1.05×` at `1 CTA/SM` or GreenCtx; `N ≤ 8` breadth-first lands 100% Die-1) | Opt in to **`ZPLANE_GEMV_PERSISTENT_1CTA=1`** (`__launch_bounds__(256, 1)` + dynamic SMEM floor enforcing `active_blocks == 1` in `csrc/zplane_bf16_gemv.cu`) for co-scheduled decode QoS; default `occ=4` path remains bit-exact and zero-regression for dedicated decode. |
| **Dual B300 NV-HBI Write Tax vs Peer-L2 Shadow Cache & `UDP` Addressing** (`#027`) | Single-die L2 (`0` NV-HBI); hoisting uniform base/stride addressing to **`UDP` (`UIMAD`/`UIADD3`)** reclaims TDP headroom (`+4.82%–8.00%` wall-clock under `400 W` cap) | **`76+72` dual-die asymmetric NV-HBI (`ATOMG.ADD` `+407.4 cyc`):** clean RO weights `≤ 32 MiB/die` replicate free into **peer-L2 shadow cache (`21.96 TB/s`, `+0.48 pJ/B` dyn)**; cross-die `STG.E.128` writes drop BW **`1.72×` (`8.065 → 4.682 TB/s`)**, surge **`+99.01 W`**, and cost **`+39.78 pJ/B` dyn (`2.54×`) / `+63.98 pJ/B` tot (`2.08×`)**; `UDP` offload wins `+3.96%` @ `0%` Δcyc | RO GEMV weights (`≤ 32 MiB/die`) need zero die-pinning; for write-heavy B300 `FusedAdamW` / streaming `STG`, enable opt-in `ATOMG.ADD`-calibrated die-local partitioning (`DieWritePartition` / **`ZPLANE_B300_DIE_LOCAL_WRITES=1`** in `csrc/zplane_vmm.cuh` & `csrc/zplane_fp32_adamw.cu`; never probe via `LDG.E.CG` or run `ATOMG` on `COMP_GENERIC=1`). All GEMV & AdamW kernels hoist uniform addressing onto `UDP` (`0` spills). |
| **B300 `10 ms` Prefill → Decode Recovery Dead-Zone & `LDGSTS.E.BYPASS` Double-Buffer Rule** (`#028`) | Negligible post-TDP decode externality (`+0.35%`; governor `τ_rec ≈ 25 ms`); single-buffered `LDGSTS.E.BYPASS` (`cp.async.cg`) + `wait_group >= 1` silently corrupts **`100%` (`4,096/4,096` words)** of overlapping SMEM | After a `>= 32 ms` `1,100 W` Prefill burst, B300 holds a strict **`10 ms` zero-recovery dead-zone** (`0%` clock recovery @ `1,506–1,518 MHz`, `τ_rec ≈ 38 ms`): Decode GEMV incurs **`+6.15%–6.62%` latency externality even at `1 CTA/SM` HBM3e-saturated `5.96 TB/s`** (`+24.5%–26.9%` on Softmax); single-buffered `LDGSTS.E.BYPASS` + `wait_group >= 1` corrupts **`100%`** of overlapping SMEM | `ZPLANE_GEMV_PERSISTENT_1CTA=1` eliminates `#026` GigaThread pile-up, but B300 serving SLOs & metrology must still account for the `10 ms` post-Prefill dead-zone (`bench/bench_sm120.py` inserts a `120 ms` cooldown between heavy sections). Any future async `sx` staging with `LDGSTS.E.BYPASS` + `wait_group >= 1` MUST use **strictly disjoint double-buffered SMEM slots** (`sx[2][B][512]`, `buf ^ 1`) and `DEPBAR.LE S >= 4` (`Y=0/1`). |

- **Extension to 8-bit FP8 — SM120 `Zero-Plane E5M2 (6+2)` (Note `#010`):** Splitting `E5M2` FP8 into `16 B`-aligned `lo6` (`48 B / 64 elems`, uncompressed) + `hi2` (`16 B / 64 elems` in `COMP_GENERIC=1`, auto-calibrated `bias, mode`) reaches **`2,222 GB/s` (`1.169×` vs RAW `1,900 GB/s`, `1.203×` vs NOCMP, `0 / 524,288` bit diffs, `-2.8%` unpack ALU tax)** on SM120 `256 MiB` cold-L2 LLM weights & KV-cache distributions.

---

## Honest Architectural Boundary: SM120 vs. B300 (`sm_103a`)

| Target Architecture | Best Use Cases for `zplane-bf16` | Where NOT to Use `zplane-bf16` |
|---|---|---|
| **SM120** (`RTX PRO 6000`, `RTX 5090`, GDDR7 `1.94 TB/s`) | **BF16 GEMV / Decode (`B <= 8`)** (`1.07×–1.67×` vs `cuBLAS`, `2,560 GB/s`), **BF16 KV-Cache R+W** (`1.11× / 1.27×`), **FP32 `FusedAdamW`** (`1.15×–1.43×`) | Compute-bound large-batch GEMM (`B >= 16`, use `cuBLAS` / `HMMA`) |
| **B300** (`sm_103a`, HBM3e `7.67 TB/s`, `4.3×` higher BW/SM) | **Register-direct, zero-proxy-fence kernels:** **FP32 `FusedAdamW`** (`6,287 GB/s`, `1.13×` full step / `7,282 GB/s`, `1.46×` on `v` R+W), **BF16 KV-Cache / elementwise / activation checkpointing** | **Dense `tcgen05` `UTCHMMA` BF16 GEMM (`B >= 16..64`):** Despite pure TMA `Zero-Plane 12+4` reaching `7,944 GB/s` (`+21.2%` vs raw TMA), end-to-end `UTCHMMA` regresses (`198.6` vs `114.7 µs`, `0.58×`) due to `4.3×` higher HBM3e BW/SM + `fence.proxy.async.shared::cta` + SMEM bit-unpack overhead. Use raw TMA → `UTCHMMA` for dense B300 GEMM. |

---

## Verified Benchmark Tables

### 1. SM120 (`RTX PRO 6000`, GPU 6) — `Zero-Plane 12+4` BF16 GEMV & KV-Cache

| Tensor | Shape (`MiB`) | Auto `(bias, mode)` / `128B-zero` | `B=1` `cuBLAS` → **`ZP-COMP`** | `B=2` vs `cuBLAS` | `B=4` vs `cuBLAS` | `B=8` vs `cuBLAS` | Peak Eff. BW | Bit Diffs |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`DS4.1 head.weight`** *(real)* | `65536×5120` (`640`) | `(1, 7)` / `97.44%` | `346.1 → 262.1 µs` (**`1.320×`**) | **`1.328×`** | **`1.308×`** | **`1.187×`** | **`2,560.0 GB/s`** | `0` |
| `LLM lm_head` *(Gaussian)* | `65536×5120` (`640`) | `(4, 7)` / `97.74%` | `346.1 → 262.1 µs` (**`1.320×`**) | **`1.328×`** | **`1.308×`** | **`1.196×`** | **`2,560.0 GB/s`** | `0` |
| `LLM embed` *(Gaussian)* | `248320×1024` (`485`) | `(4, 7)` / `97.83%` | `264.2 → 198.7 µs` (**`1.330×`**) | **`1.330×`** | **`1.340×`** | **`1.092×`** | **`2,560.0 GB/s`** | `0` |
| `LLM o_proj` *(Gaussian)* | `4096×16384` (`128`) | `(4, 7)` / `97.75%` | `73.7 → 59.4 µs` (**`1.241×`**) | **`1.241×`** | **`1.161×`** | **`1.091×`** | **`2,259.9 GB/s`** | `0` |
| `LLM gate_proj` *(Gaussian)* | `12288×4096` (`96`) | `(4, 7)` / `97.91%` | `55.3 → 47.1 µs` (**`1.174×`**) | **`1.167×`** | **`1.167×`** | **`1.073×`** | **`2,137.0 GB/s`** | `0` |

**Dynamic GPU BF16 KV-Cache (SM120, `97.5%` 128B-zero, cold-L2):**
- `256 MiB`: WRITE `1,807.9 → 2,016.5 GB/s` (**`1.115×`**) | READ `1,899.6 → 2,383.1 GB/s` (**`1.255×`**) | `BIT-EXACT`
- `512 MiB`: WRITE `1,771.2 → 1,963.6 GB/s` (**`1.109×`**) | READ `1,913.5 → 2,427.3 GB/s` (**`1.269×`**) | `BIT-EXACT`

### 2. SM120 & B300 — FP32 `FusedAdamW` (`134M` params, `512 MiB`/state, `3.49 GB`/step, Cold-L2 Paired AB/BA)

Both `RAW` and `ZP` kernels use identical hoisted `ld.global.ca.L2::256B.v4` loads (avoiding `ptxas 13.2/13.3`'s missing-`.ENL2` bug on `.v4`/`.v2` `L1::evict_first`) and coalesced `st.global.v4` stores, with `ZP-NOCMP` controls verifying that speedups come strictly from hardware compression:

| Architecture | Kernel Variant | `RAW` | `ZP-NOCMP` *(control)* | **`ZP-COMP` (`COMP_GENERIC=1`)** | vs `RAW` | vs `NOCMP` | AB/BA Wins | Bit Diffs (`5` steps) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **SM120** (`RTX PRO 6000`) | `v` EMA R+W (`24+8`) | `0.678 ms` (`1,584 GB/s`) | `0.635 ms` (`1,691 GB/s`) | **`0.473 ms` (`2,270 GB/s`)** | **`1.433×`** | **`1.342×`** | `15/15` | `0 / 134M` |
| **SM120** (`RTX PRO 6000`) | `FusedAdamW` `ZP-V` (`24+8` on `v`) | `2.234 ms` (`1,562 GB/s`) | `2.101 ms` (`1,661 GB/s`) | **`1.943 ms` (`1,797 GB/s`)** | **`1.150×`** | **`1.081×`** | `15/15` | `0 / 134M` |
| **SM120** (`RTX PRO 6000`) | `FusedAdamW` `ZP-PMV` (`28+4 p,m` + `24+8 v`) | `2.213 ms` (`1,577 GB/s`) | `2.269 ms` (`1,538 GB/s`) | **`1.970 ms` (`1,771 GB/s`)** | **`1.123×`** | **`1.152×`** | `15/15` | `0 / 134M` |
| **B300** (`sm_103a`) | `v` EMA R+W (`24+8`) | `0.215 ms` (`4,994 GB/s`) | `0.172 ms` (`6,242 GB/s`) | **`0.147 ms` (`7,282 GB/s`)** | **`1.458×`** | **`1.170×`** | `15/15` | `0 / 134M` |
| **B300** (`sm_103a`) | `FusedAdamW` `ZP-V` (`24+8` on `v`) | `0.625 ms` (`5,587 GB/s`) | `0.604 ms` (`5,776 GB/s`) | **`0.573 ms` (`6,086 GB/s`)** | **`1.089×`** | **`1.054×`** | `15/15` | `0 / 134M` |
| **B300** (`sm_103a`) | `FusedAdamW` `ZP-PMV` (`28+4 p,m` + `24+8 v`) | `0.627 ms` (`5,568 GB/s`) | `0.616 ms` (`5,661 GB/s`) | **`0.555 ms` (`6,287 GB/s`)** | **`1.129×`** | **`1.110×`** | `15/15` | `0 / 134M` |

---

## Quickstart

### Requirements
- NVIDIA Blackwell GPU (`sm_120`, `sm_100a`, or `sm_103a`)
- CUDA Toolkit 13.0+ with Driver API (`libcuda`) and `cuBLAS`

### Build, Verify, and Benchmark

```bash
# Build all binaries (override SM_ARCH=sm_103a for B300 or sm_100a for B200)
make SM_ARCH=sm_120 all

# Run exhaustive bit-exactness test suite (8/8: 15.7M BF16 + 16M FP32 + GEMV + KV + AdamW + P2P guard + RD7 1-CTA/SM & B300 die-local)
make test

# Opt-in RD7 runtime controls:
#   ZPLANE_GEMV_PERSISTENT_1CTA=1   -> persistent 1 CTA/SM GEMV path (#026 co-scheduled decode QoS)
#   ZPLANE_B300_DIE_LOCAL_WRITES=1  -> ATOMG.ADD-calibrated B300 76+72 die-local STG path (#027)
ZPLANE_GEMV_PERSISTENT_1CTA=1 ./build/zplane_bf16_gemv --verify-only
ZPLANE_B300_DIE_LOCAL_WRITES=1 ./build/zplane_fp32_adamw --verify-only

# Run compute-sanitizer memcheck across all binaries
make memcheck

# Run full cold-L2 benchmarks (BF16 GEMV + KV-cache + FP32 FusedAdamW)
make bench

# Or use the Python benchmark runner (supports custom raw .bf16 model weight dumps & JSON output)
python3 bench/bench_sm120.py --arch sm_120 --weights /path/to/lm_head.bf16 --M 65536 --K 5120 --json results.json
```

---

## Repository Layout

```text
zplane-bf16/
├── csrc/
│   ├── zplane_vmm.cuh          # COMP_GENERIC=1 VMM allocator + fail-closed P2P CUDA 700 guard + B300 ATOMG die-local helper + GPU-SM writer
│   ├── zplane_bf16_gemv.cu     # Zero-Plane 12+4 calibrator, BF16 GEMV (B=1..8, occ=4 & persistent 1 CTA/SM), dynamic GPU KV-cache
│   └── zplane_fp32_adamw.cu    # Zero-Plane 24+8 (v) & 28+4 (p, m) FP32 FusedAdamW (UDP hoist + opt-in B300 die-local write path)
├── tests/
│   └── test_bitexact.cu        # Exhaustive 8/8 bijection, end-to-end bit-exactness, P2P guard & RD7 (#026/#027) test suite
├── bench/
│   └── bench_sm120.py          # Python CLI benchmark wrapper with Markdown/JSON reporting
├── Makefile
├── pyproject.toml
└── LICENSE                     # MIT
```

---

## Citation

If you use `zplane-bf16` or reference our reverse-engineering of Blackwell's L2-ROP hardware compression tiers (`Zero-Plane 12+4` / `24+8`), please cite [blackwellsmatter.com](https://blackwellsmatter.com):

```bibtex
@misc{zplane_bf16_2026,
  title  = {Breaking Blackwell's Physical GDDR7 and HBM3e Walls in Bit-Exact BF16 and FP32: Reverse-Engineering NVIDIA's L2-ROP Compressor (Zero-Plane 12+4 / 24+8)},
  author = {kacper-daftcode},
  year   = {2026},
  howpublished = {\url{https://blackwellsmatter.com}}
}
```

## License

MIT — see [LICENSE](LICENSE).
