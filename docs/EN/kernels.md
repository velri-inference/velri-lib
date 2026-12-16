# Kernel Architecture: Multi-ISA C23 (CPU) & GLSL 460 / SPIR-V 1.6 (Vulkan)

[Русский](../RU/kernels.md)

`Velri-lib`'s kernel layer pairs **portable multi-ISA C23 kernels on CPU** with **ahead-of-time compiled GLSL 460 → SPIR-V 1.6 compute shaders on Vulkan**, sharing `velri-lib/src/math/math_constants.h` and verified against independent FP64/F32 C23 reference implementations (`velri-lib/tests/reference/reference.c`).

- CPU-only builds (`-DVELRI_BACKENDS="cpu"`) require **only a C23 compiler** (Clang 18+ or GCC 14+) — zero external shader compilers, LLVM tools, or Vulkan SDKs.
- Vulkan builds (`vulkan` in `VELRI_BACKENDS`) compile GLSL 460 shaders AOT via `glslc` (preferred) or `glslangValidator` (+ optional `spirv-opt`) and validate every `.spv` with `spirv-val --target-env vulkan1.3`.

---

## 1. Single Source, Multi-ISA, Zero Runtime Compilers

1. **Shared cross-language constants & single-source ABIs:**
   - `velri-lib/src/math/math_constants.h` defines epilogue bitflags, FWHT modes, softmax/attention sentinels, symmetric INT8 quantization bounds, and polynomial constants using pure macros valid in both C23 and GLSL 460.
   - `velri-lib/src/backend/vulkan/vk_abi_types.h` defines **69** Vulkan push-constant and BDA descriptor structs once via X-macros, expanding byte-for-byte into C23 `typedef struct` (with `static_assert(sizeof(...) <= 128)`) and GLSL `layout(push_constant, scalar)` / `layout(buffer_reference, scalar)`.
2. **Portable multi-ISA C23 on CPU:**
   - **9** portable C23 kernel translation units (`src/backend/cpu/kernels/{norm,rope,elementwise,batch_fusion,gather_copy,linear,batched_linear,flash_sdpa,sequence_ops}.c`) compile into `base`, `avx2`, and `avx512` `OBJECT` libraries using compiler vector types (`__attribute__((vector_size(N)))`) with zero `<immintrin.h>`.
   - Intentional hardware dot-product exceptions: `w8a8.c` / `w8a8_vnni.h` for AVX-512 VNNI (`vpdpbusd`) and single-TU AVX-512 BF16 (`vdpbf16ps`) folded into `kernels/linear.c`.
3. **Zero runtime compiler dependency:** all `.spv` binaries are embedded as C arrays at build time.

```text
velri-lib/src/math/math_constants.h               (shared C23 + GLSL 460 math constants)
velri-lib/src/backend/cpu/kernels/*.c + w8a8.c    ──► Clang/GCC C23 (base / avx2 / avx512) ──► CPU backend (velri_pool)
velri-lib/src/backend/vulkan/kernels/**/*.comp    ──► glslc / glslangValidator (+ spirv-val) ──► embedded .spv ──► Vulkan backend
velri-lib/src/backend/vulkan/vk_abi_types.h       ──► C23 + GLSL single-source ABI + vk_abi.cmake (SMEM & <=128B PC checks)
```

---

## 2. CPU Path: Portable Multi-ISA C23 Kernels (`src/backend/cpu/`)

| Variant | `MR` | `NR_F32` / `NR_F64` | F16 Path | Compiler Target Flags |
| :--- | :---: | :---: | :--- | :--- |
| `base` | `3` (`4` on AArch64) | `16` / `8` | IEEE-754 RNE `soft_f16` on x86-64 (`_Float16` on AArch64) | `${VELRI_BASE_FLAGS}` (`-march=x86-64` on x86-64) |
| `avx2` | `3` | `32` / `16` | Native `_Float16` (F16C) | `-mavx2 -mfma -mf16c` (`/arch:AVX2` on clang-cl) |
| `avx512` | `6` | `64` / `32` | Native `_Float16` (F16C) | `-mavx2 -mavx512f -mavx512bw -mavx512dq -mavx512vl -mfma -mf16c -mprefer-vector-width=512` |

- **Strict ISA isolation:** runtime files (`device.c`, `dispatch.c`, `pipeline.c`, `memory.c`, `lowering.c`, `pool.c`, `cpu_caps.c`) compile with `${VELRI_BASE_FLAGS}` and dispatch via runtime CPUID.
- **Dense Linear, Flash SDPA, Sequence Ops & W8A8:**
  - Vectorized 8×8 `pack_b`, L1/L2 BLIS microkernels (`VELRI_MC = 516`), runtime AVX-512 BF16 `vdpbf16ps` (`8.78 TFLOPS`), exact 2D `(panel, row)` work balancing, universal `VELRI_REGION_MULTI_LINEAR`.
  - Flash SDPA (small/wide head, Split-KV, ring sliding window, paged-KV, sparse QSA).
  - `sequence_ops.c`: causal `CONV1D`, `DELTA_RULE` (decode + chunkwise WY prefill), `TOPK`, `INDEXED_LINEAR`, `AXIS_OP`, plus zero-alloc stack min-heap streaming `VELRI_REGION_SPARSE_INDEX_TOPK` (`k <= 512`, F32 & F16 keys) and on-the-fly double-precision `freq_mode` RoPE in `dispatch.c`.
  - Canonical `w8a8.c` (`ROW_BLOCK = 256`, `6×64` 4× quartet VNNI `vpdpbusd`, `18.16 TOPS`).
  - Core-pinned `velri_pool` with 64-bit CCD home-task-first bitmap.

---

## 3. GPU Path: GLSL 460 → Vulkan 1.3 / SPIR-V 1.6 (`src/backend/vulkan/`)

- **172 `spirv-val`-verified SPIR-V 1.6 pipelines** (`129` standalone + `17` F32/F16-KV pairs + FlashAttention SG16/32/64 + benchmark ceilings), plus **24** EXL3 format plugin shaders in `src/formats/exl3/kernels/`.
- **`vk_abi.cmake`** verifies every compiled `.spv` binary directly: exact `VK_SPV_SMEM_BYTES_*` shared-memory budgets (`static_assert` in `pipeline.c`) and `PushConstant <= 128 B`.
- **Key Vulkan Compute Kernels:**
  - **Dense GEMV / GEMM:** double-buffered XOR-swizzled `128×128 BK=16` F32 GEMM (`25.1 TFLOPS`), strict-F32 F16W/BF16W tiled GEMM, `VK_KHR_cooperative_matrix` F16/BF16/INT8 GEMM + dynamic Split-K (`86.8 TFLOPS` F16, `236.5 TOPS` INT8), `790–800 GB/s` GEMV.
  - **Attention & Sparse Indexer:**
    - KHR cooperative FlashAttention-2 (`D ∈ {64, 128, 256}`, `rows >= 32`, compensated or F16), subgroup-independent scalar FlashAttention (`SG16/32/64`, `rows >= 2`), Split-KV decode, and `vec4` `ATTENTION_SPARSE`.
    - **`sparse_index_topk.comp`** (`VELRI_REGION_SPARSE_INDEX_TOPK`, F32 & F16 `k_pool`): eliminates `O(T × max_blocks)` score scratch completely via SMEM Batcher bitonic sort+merge (`k <= 512`, SMEM Q-cache) with adaptive Split-K (`0 B` global scratch & 0 atomics for prefill `T >= 32`, `<= 256 KiB` from `splitk_pool` for `T = 1` decode, exact identity fast path when `active_v <= k`).
  - **On-the-fly `freq_mode` RoPE (`vk_rope_eval_cs` in `vk_common.glsl`):** splits 24-bit integer token position `p_u` into two 12-bit integers (`p_hi`, `p_lo`) and stores `turns = inv_freq / (2π)` as 12-bit exact `hi` + 24-bit residual `lo`, making `p_hi * hi` and `p_lo * hi` exact 24-bit IEEE-754 F32 products even without hardware FMA (works on NVIDIA, AMD, Intel, mobile GPUs, and `llvmpipe` with `< 3e-5` error at `1M+` tokens using `528 B` instead of `512 MiB`).
  - **Recurrent & Hybrid Ops:** spill-free `DELTA_RULE` decode (`85.3%` STREAM) & chunkwise WY prefill, `CONV1D`, `STREAM_MIX` / `STREAM_COMBINE`, `RECURRENT_GATE`, `GATED_RMSNORM`, fused `QSA_IDX_QK_PREP` (F32 & F16KV), fused `QK_NORM_ROPE`, and `w8_fast_decode.comp`.

---

## 4. Numerical Contracts & Verification

Every CPU and Vulkan kernel is accepted only after passing:
- `test_conformance` (all 20 MatOps + all 15 regions across `cpu`, RTX 5070 Ti, `llvmpipe`, and `minimal_matops`, including `1M`-pos `freq_mode` RoPE and F32/F16 `SPARSE_INDEX_TOPK`);
- `test_kernels` (multi-ISA CPU + Vulkan edge cases against FP64/F32 C23 references);
- strict C23 `-Werror`, GCC Debug ASan/UBSan + `guard pages`, `spirv-val --target-env vulkan1.3`, and `0 B` hot-path allocation checks.
