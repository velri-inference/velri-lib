# Kernel Architecture: Multi-ISA C23 (CPU) & GLSL 460 / SPIR-V 1.6 (Vulkan)

[Русский](../RU/kernels.md)

`Velri-lib`'s kernel layer pairs **portable multi-ISA C23 kernels on CPU** with **ahead-of-time compiled GLSL 460 → SPIR-V 1.6 compute shaders on Vulkan**, sharing a single cross-language math constants header (`velri-lib/src/math/math_constants.h`) and verified against common FP64/F32 C23 reference implementations (`velri-lib/tests/reference/reference.c`).

**Status:** active implementation across `velri-lib/src/math/math_constants.h` (shared hardware-agnostic C23/GLSL constants) and each backend brick's `kernels/` directory (`src/backend/cpu/kernels/`, `src/backend/vulkan/kernels/`). Backends are toggled via `-DVELRI_BACKENDS` (`""`, `"cpu"`, `"vulkan"`, `"cpu;vulkan"`):
- CPU-only builds (`-DVELRI_BACKENDS="cpu"`) require **only a C23 compiler** (Clang 18+ or GCC 14+) — zero external shader compilers, LLVM tools, or Vulkan SDKs.
- Vulkan builds (`vulkan` in `VELRI_BACKENDS`) compile GLSL 460 compute shaders AOT at build time via `glslc` (preferred) or `glslangValidator` (+ optional `spirv-opt`) and validate every emitted `.spv` with `spirv-val --target-env vulkan1.3`.
- `-DVELRI_BUILD_BENCHMARKS=ON` builds optional `bench_cpu` and (with Vulkan) `bench_vulkan` + ceiling calibration shaders.
- The earlier prototype C23/SIMD backend is preserved for historical reference on branch `archive/c23-cpu-legacy`.

---

## 1. Core Principles: Single Source, Multi-ISA, Zero Runtime Compilers

1. **Shared cross-language constants & single-source ABIs:**
   - `velri-lib/src/math/math_constants.h` defines epilogue bitflags, FWHT modes, softmax/attention sentinels, symmetric INT8 quantization bounds, and polynomial constants (`fast_exp2f`, `SiLU`, `GELU`, `erf`) using pure preprocessor macros valid in both C23 and GLSL 460 (statically asserted in `velri-lib/src/ops/ops_internal.h`).
   - `velri-lib/src/backend/vulkan/vk_abi_types.h` defines all 45 Vulkan push-constant and BDA descriptor structs once via X-macros, expanding into C23 `typedef struct` (with `static_assert(sizeof(...) <= 128)`) and GLSL `layout(push_constant, scalar)` / `layout(buffer_reference, scalar)` byte-for-byte.
2. **No per-ISA copy-paste on CPU:**
   - One set of portable C23 kernel files (`src/backend/cpu/kernels/*.c`) compiles into `OBJECT` libraries `velri_cpu_kernels_{base,avx2,avx512}` using compiler vector types (`__attribute__((vector_size(N)))`) and zero `<immintrin.h>` intrinsics.
   - The only intentional ISA-intrinsics exceptions are hardware dot-product instructions that compilers do not auto-vectorize from portable C23: the canonical `w8a8.c` / `w8a8_vnni.h` engine for AVX-512 VNNI (`vpdpbusd`), and the single-TU `velri_cpu_linear_avx512_bf16` variant folded into `kernels/linear.c` for AVX-512 BF16 (`vdpbf16ps`, reusing the shared BLIS outer loops, epilogue, and GEMV path).
3. **Pure build-time AOT — zero compiler at runtime:** the shipped Velri binary has no runtime dependency on `glslc`, `glslang`, `shaderc`, LLVM, Python, or PyTorch.

```text
velri-lib/src/math/math_constants.h               (shared C23 + GLSL 460 math constants)
velri-lib/src/backend/cpu/kernels/*.c + w8a8.c    ──► Clang/GCC C23 (base / avx2 / avx512) ──► CPU backend (velri_pool)
velri-lib/src/backend/vulkan/kernels/**/*.comp    ──► glslc / glslangValidator (+ spirv-val) ──► embedded .spv ──► Vulkan backend
velri-lib/src/backend/vulkan/vk_abi_types.h       ──► C23 + GLSL single-source ABI + vk_abi.cmake (SMEM & <=128B PC checks)
```

---

## 2. CPU Path: Portable Multi-ISA C23 Kernels (`src/backend/cpu/`)

### Multi-ISA compilation of a single C23 source tree
Each family in `velri-lib/src/backend/cpu/kernels/` (`norm.c`, `rope.c`, `elementwise.c`, `batch_fusion.c`, `gather_copy.c`, `linear.c`, `batched_linear.c`, `flash_sdpa.c`, plus headers `common.h` and `linear_shared.h`) is compiled by `velri_add_cpu_kernel_variant` into target-specific `OBJECT` libraries (`VELRI_CPU_FN(name)` → `velri_cpu_<isa>_<name>`, 59 vtable symbols):

| Variant | `MR` | `NR_F32` / `NR_F64` | F16 Path | Compiler Target Flags |
| :--- | :---: | :---: | :--- | :--- |
| `base` | `3` (`4` on AArch64) | `16` / `8` | IEEE-754 RNE `soft_f16` on x86-64 (`_Float16` on AArch64) | `${VELRI_BASE_FLAGS}` (`-march=x86-64` on x86-64) |
| `avx2` | `3` | `32` / `16` | Native `_Float16` (F16C) | `-mavx2 -mfma -mf16c` (`/arch:AVX2` on clang-cl) |
| `avx512` | `6` | `64` / `32` | Native `_Float16` (F16C) | `-mavx2 -mavx512f -mavx512bw -mavx512dq -mavx512vl -mfma -mf16c -mprefer-vector-width=512` |

- **Strict ISA isolation:** host runtime files (`device.c`, `dispatch.c`, `pipeline.c`, `memory.c`, `lowering.c`, `pool.c`, `cpu_caps.c`) compile strictly with `${VELRI_BASE_FLAGS}` so the same binary safely dispatches on baseline x86-64, AVX2, or AVX-512 CPUs via runtime CPUID.
- **Compiler flags:** strict C23 (`-std=c23 -Wall -Wextra -Wpedantic -Werror -fno-fast-math`), plus `-ffp-contract=fast -fno-math-errno` on kernel `OBJECT` libraries so Clang and GCC emit native `vfmadd`, `vcvtph2ps`, and `vcvtps2ph` without `-ffast-math`.
- **Portable SIMD with zero UB:** fixed-width vector types (`vf32_t` / `vf64_t` via `__attribute__((vector_size(N)))` with `N = 16/32/64` bytes) and `memcpy` for unaligned loads/stores. Software IEEE-754 RNE `soft_f16` on baseline x86-64 eliminates external `__extendhfsf2` / `__truncsfhf2` libcalls across Linux, Windows MSVC ABI, and RISC-V `rv64gc`.

### Dense Linear, Flash SDPA, and Canonical W8A8
- **Dense float GEMM/GEMV (`linear.c`, `linear_shared.h`, `batched_linear.c`):** streaming single-row GEMV (`rows < 4`, streaming one weight row at a time from depth 256 on vectorized x86 when input and output do not overlap), vectorized portable C23 8×8 `pack_b` transpose, L1-packed BLIS `MR×NR` microkernels (`12`/`12`/`24` vector accumulators with zero register spills, `VELRI_MC = 516`, next-slab L2 software prefetch), a 5-loop L2-resident BLIS path (`MR == 6 && nrows > 516`) backed by a 256 KiB pre-allocated per-worker scratch buffer, runtime-dispatched AVX-512 BF16 `vdpbf16ps` folded into `linear.c` (`velri_cpu_linear_avx512_bf16`, `dev->vt_storage` patching), exact 2D `(panel, row)` work balancing, universal `VELRI_REGION_MULTI_LINEAR` across all dense modes, and 2D / sequence-strided batched matmul.
- **Flash SDPA (`flash_sdpa.c`):** small-head (`MAX_D = 256`, `BK = 64/32/16`) and wide-head (`MAX_D = 2048`, `BK = 32`) online-softmax Flash SDPA, Split-KV + reduction, ring-buffered sliding-window KV, and paged-KV batch attention across all ISA variants.
- **Canonical CPU W8A8 panel engine (`w8a8.c` / `w8a8_vnni.h`):** compiled into `velri_w8a8_{portable,avx2,vnni}` with `-ffp-contract=off`. Portable/AVX2 compute tiled GEMM over signed 32-channel panels (`ROW_BLOCK = 128`). AVX-512 VNNI uses biased (`+128`) weights interleaved in depth quartets across 64 channels, a `6 × 64` (plus `4×64`/`2×64`/`1×64`) 4× quartet (16-byte) K-unrolled `vpdpbusd` microkernel (`ROW_BLOCK = 256`), and reserves exactly `M × K` bytes before allocator alignment; packed decode and narrow slices (`rows < 4`) read the same packed bytes.
- **Core-pinned thread pool (`velri_pool`):** coordinates 1-to-1 physical-core pinning across pools on symmetric Linux topologies (skipping heterogeneous CPUs and oversubscribed pools), uses a CCD-friendly 64-bit home-task-first bitmap for `num_tasks <= 64` to preserve per-CCD L3 locality, and excludes worker cores from the caller thread's affinity mask during parallel sections.

---

## 3. GPU Path: GLSL 460 → Vulkan 1.3 / SPIR-V 1.6 (`src/backend/vulkan/`)

### Build-time GLSL → SPIR-V toolchain (`spirv_helpers.cmake`, `vk_abi.cmake`, `embed_spv.cmake`)
- **Compiler discovery (`velri_find_glsl_compiler`, override via `-DVELRI_GLSL_COMPILER=...`):**
  1. `glslc` (preferred): `glslc -fshader-stage=compute --target-env=vulkan1.3 --target-spv=spv1.6 -O -I... -D... <src> -o <out.spv>`.
  2. `glslangValidator` (fallback): `glslangValidator -V --target-env vulkan1.3 --target-env spirv1.6 -S comp -I... -D... <src> -o <out.spv>`, followed by `spirv-opt -O` when available.
- **Mandatory validation:** every emitted `.spv` (117 production pipelines + 6 benchmark calibration shaders + 3 VTQ format plugin shaders) is validated by `spirv-val --target-env vulkan1.3` at build time and embedded into C `uint32_t` arrays via `embed_spv.cmake`.
- **Single-source ABI & SMEM verification (`vk_abi_types.h` + `vk_abi.cmake`):** `vk_abi.cmake` parses every compiled `.spv` binary directly to emit exact `VK_SPV_SMEM_BYTES_<stem>` workgroup shared-memory budgets (checked by `static_assert` in `pipeline.c`) and verifies every shader's `PushConstant` block fits within 128 bytes.
- **Shader organization:** shared GLSL helpers live in `src/backend/vulkan/kernels/common/` (`vk_common.glsl`, `activations.glsl`, `epilogue.glsl`, `key_iter.glsl`, `reductions.glsl`, `reductions_wide.glsl`), pure MatOp shaders at `kernels/*.comp` (`norm`, `rope`, `gather_copy`, `elementwise`, `ortho`, `batched_linear`, `gemv`, `gemm_short`, `gemm_f32`, `gemm_coopmat`), and fused subgraph kernels under `kernels/fused/` (`batch_fusion`, `decode_fusion`, `sdpa_args.glsl`, `sdpa_decode`, `sdpa_prefill`, `w8_fast_decode`). Multi-entry `.comp` files compile each variant via `-DVK_ENTRY_<name>=1` with `shared` arrays strictly guarded per variant so workgroup SMEM stays minimal.

### Capabilities, Memory Access, and Kernel Selection
- **Baseline & accelerated extensions:** all production SPIR-V modules require `shaderInt64` for 64-bit buffer device address (BDA) arithmetic (`buffer_reference` with `buffer_reference_align = 16` for 128-bit `LDG.128`/`STG.128` vector loads/stores). Accelerated paths (`GL_KHR_cooperative_matrix`, `GL_EXT_bfloat16`, `GL_EXT_shader_16bit_storage`, `GL_EXT_integer_dot_product`, `GL_KHR_memory_scope_semantics`, subgroup vote/control) are queried independently per device and enabled **only when confirmed supported**.
- **Pipeline management:** AOT specialization selection and `VkPipeline` creation happen in `prepare`; on-disk pipeline cache compatibility is checked against device and driver identity.
- **Dense GEMV / GEMM:** F32 prefill uses a double-buffered XOR-swizzled `128×128 BK=16` (`32 KiB` SMEM, zero bank conflicts, `vk_gemm_f32_128`) kernel for larger batches alongside `64×128` (`vk_gemm_f32`) for smaller shapes, plus strict-F32 weight-unpacking tiled GEMMs (`vk_gemm_f32x_{f16w,bf16w}_f32`) when `allow_f16_matmul` is disabled. Cooperative-matrix GEMM supports FP16, BF16, mixed F32×F16 / F32×BF16 (with dynamic-seq `Split-K` reduction for SM saturation at moderate prompt lengths), and W8A8 (`dotPacked4x8EXT` / `CoopMat` INT8, including `256T` `w8a8_64_k128` for `T=128`).
- **Prefill attention (`rows >= 2`)** selects its kernel in strict priority order — **KHR cooperative FA2 → scalar FlashAttention → generic prefill / wide fallback** — identically across captured and uncaptured execution:
  - **KHR cooperative FlashAttention-2 (`vk_prefill_fa2_d{64,128,256}`):** selected starting from 32 query rows for out-of-place (`Q != O`), non-ring-KV, 16-byte-aligned dense prefill (`d_k == d_v ∈ {64, 128, 256}`) on 32-lane subgroup devices supporting `VK_KHR_cooperative_matrix` (FP16 with F32 accumulation) and subgroup vote. Four warps process 64 queries per workgroup sharing a 32-key KV tile for `D = 64/128` (16 keys for `D = 256`) in at most 27 KiB of shared memory. By default, queries and softmax weights are decomposed into two binary16 halves so a second matrix product restores the rounding residual; with F16 KV, setting `backends.vulkan.prefill-attention-bits = 16` permits uncompensated binary16 operands while keeping QK/PV accumulation, softmax, and normalization in F32.
  - **Subgroup-size-independent scalar FlashAttention (`vk_flash_attention_f32`):** selected starting from 2 query rows (`VK_FLASH_PREFILL_MIN_ROWS = 2`) for 16-byte-aligned dense and ring-buffered sliding-window KV caches (`d_k == d_v ∈ {32, 64, 128, 256}`) on subgroup sizes 16, 32, or 64 (pinned via Vulkan 1.3 `subgroupSizeControl` / `computeFullSubgroups` where supported), covering `t ∈ [2, 31]`, `D = 32`, `Q == O`, `ring_kv`, and devices without KHR cooperative matrices. [FlashAttention, Dao et al.](https://arxiv.org/abs/2205.14135)
  - **Fallback kernels (`vk_attention_prefill_f32` / `vk_attention_wide_f32`):** non-wide shapes (`d_k, d_v <= 256`) outside FA2/flash criteria use the 4-partition online-softmax prefill kernel; wide head dimensions (`d_k > 256` or `d_v > 256`, up to 2048) use the 4-key tiled wide online-softmax kernel.
- **Single-token decode attention & Split-KV:** on 32-lane subgroups, aligned K/V layouts (`D ∈ {32, 64, 128}`) assign eight output channels per workgroup for short contexts (up to 256 keys) and switch to Split-KV with stable softmax reduction at longer contexts. For long single-token decode with F16 KV (`D = 64`) and GQA groups of 3–4 Q heads per KV head, one workgroup reads each K/V row once for the whole group (up to 64 partitions at 4096+ keys).
- **Single-token decode fusions:** the Vulkan encoder fuses adjacent dense F32 projections (LayerNorm + Linear [+ GELU_TANH] in `PIPE_LN_GEMV_F32` with `8 KiB` SMEM and bit-exact 0-ULP parity, Linear + GELU_TANH, Q/K/V + RoPE + KV append, gate/up + SiLU + mul, projection + residual, and aligned RMSNorm up to 2048 elements) and provides a dedicated fast W8A8 T=1 decode suite (`w8_fast_decode.comp`: fused RMSNorm+quant, QKV+RoPE+KV, grouped/short SDPA + reduce, residual GEMV, and gated MLP) while preserving physical buffer-alias safety.

---

## 4. Numerical Contracts, Acceptance Rules, and Verification

Every new or optimized CPU or Vulkan kernel is accepted only after it:
- passes numerical verification against the independent FP64/F32 C23 reference (`velri-lib/tests/reference/reference.c`) via `test_kernels` and `backend_conformance`;
- passes strict C23 `-Werror`, GCC Debug ASan/UBSan + `guard pages` on CPU, ISA dispatch checks (`Nehalem`/`Haswell` under QEMU), and `spirv-val --target-env vulkan1.3` + Vulkan validation layers on GPU;
- reports measured throughput against physical device ceilings under [performance.md](https://github.com/velri-inference/velri/blob/main/docs/EN/performance.md).

Core numerical invariants:
- **Validate before the first write:** dimensions, strides, overflow, alignment, and forbidden overlaps are rejected before touching outputs; `rows == 0` performs zero writes.
- **Zero heap allocations on the hot path (`0 B`):** `scratch` is sized and allocated during `prepare`.
- **Floating-point ops (`F64`, `FP32`, `FP16`, `BF16`):** FMA, multiple accumulators, blocked reductions, and polynomial approximations are permitted; bitwise equality across ISAs or CPU/GPU is not required — explicit tolerances are verified against C23 references.
- **Integer and exact ops (`INT8`, indexing):** exact deterministic contracts (`INT8 Linear` accumulates modulo $2^{32}$ without signed-overflow UB).
- **Optional F16 matmul hint:** on a supported Vulkan device, F32 linear projections with `attr.linear.allow_f16_matmul` and at least 64 active rows may use a 64×64 cooperative matrix tile converting operands on load while accumulating and writing in F32 (requiring no persistent half-precision weight copy).
