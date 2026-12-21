# Velri-lib — C23 Tensor, Graph & Compute Library (CPU + Vulkan)

**[Website](https://velri-inference.github.io/)** · **[English Docs](docs/EN/architecture.md)** · **[Русский](docs/RU/architecture.md)** · **[CPU & Vulkan Kernels](docs/EN/kernels.md)** · **[Velri Engine](../README.md)** · **License: [MITNC-1.0](LICENSE)**

**Velri-lib** (`VelriLib::velri`, `v0.7.0`) is the standalone C23 neural-network computation library powering the [Velri](../README.md) inference engine. It provides zero-copy tensor views, liveness scratch memory planning, UMA-aware execution graphs, **20 pure MatOps** + `VELRI_OP_CUSTOM`, **15 semantic region emitters**, and modular compute backends — multi-ISA **C23 CPU** (x86-64 AVX2 / AVX-512 VNNI / BF16, ARM64, RISC-V 64) and AOT **GLSL 460 → Vulkan 1.3 / SPIR-V 1.6** — behind a public **C23 API** (`<velri_lib/velri_lib.h>`), with **zero Python, PyTorch, CUDA, LLVM, or shader-compiler runtime dependencies**.

---

## Measured Throughput

### CPU Multi-ISA Roofline (`bench_cpu --workers 16`, AMD Ryzen 9 9950X, 16 Physical Cores)

| Operation / Mode | `1024×4096×4096` GEMM | `512×4096×4096` GEMM | Cold-DRAM GEMV | Implementation |
| :--- | :---: | :---: | :---: | :--- |
| **FP32 (`F32`)** | **`4.363 TFLOPS`** | `4.276 TFLOPS` | `66.7–69.8 GB/s` | Portable C23 multi-ISA BLIS (`VELRI_MC=516`, 8×8 vec `pack_b`) |
| **FP16 → FP32 (`F16`)** | **`4.246 TFLOPS`** | `4.263 TFLOPS` | `71.2 GB/s` | Portable C23 multi-ISA (`_Float16` / IEEE-754 RNE) |
| **BF16 → FP32 (`BF16`)** | **`8.64–8.78 TFLOPS`** | `8.58–8.78 TFLOPS` | `68.7 GB/s` | Multi-ISA C23 `linear.c` + runtime `vdpbf16ps` (`79.2%` BF16 VNNI) |
| **F32 × BF16 (`F32xBF16`)** | **`4.465 TFLOPS`** | **`4.490 TFLOPS`** | `66.6–70.8 GB/s` | Mixed-precision C23 multi-ISA (`80.5%` FP32 FMA peak) |
| **FP64 (`F64`)** | **`2.031 TFLOPS`** | `1.986 TFLOPS` | `67.0–70.2 GB/s` | Zero-spill AVX-512 BLIS in portable C23 |
| **W8A8 INT8 (raw / packed)** | `17.35` / **`18.164 TOPS`** | `17.58` / **`18.160 TOPS`** | `65.6 GB/s` | Exact mod $2^{32}$ arithmetic (`82.0%` INT8 VNNI peak) |

### Vulkan 1.3 Compute Roofline (`bench_vulkan`, NVIDIA RTX 5070 Ti, GDDR7)

Measured against live physical ceilings (`814.2 GB/s` Read BW, `47.00 TFLOPS` FP32, `95.94 TFLOPS` CoopMat F16, `95.66 TFLOPS` CoopMat BF16, `380.76 TOPS` CoopMat INT8):

| Precision / Mode | `14336×4096` GEMV | `512×4096×4096` GEMM | `512×14336×4096` GEMM | Implementation |
| :--- | :---: | :---: | :---: | :--- |
| **FP32 (`F32`)** | **`799.8 GB/s`** (`98.2%`) | **`24.83 TFLOPS`** | **`25.14 TFLOPS`** | Double-buffered XOR-swizzled `128×128 BK=16` (`32 KiB` SMEM) |
| **FP16 → FP32 (`F16`)** | **`793.1 GB/s`** (`97.4%`) | **`72.48 TFLOPS`** | **`86.78 TFLOPS`** (`90.5%` sil.) | `VK_KHR_cooperative_matrix` + Split-K |
| **BF16 → FP32 (`BF16`)** | **`794.8 GB/s`** (`97.6%`) | **`72.36 TFLOPS`** | **`86.35 TFLOPS`** (`90.3%` sil.) | `VK_KHR_cooperative_matrix` + Split-K |
| **INT8 W8A8** | **`790.0 GB/s`** (`97.0%`) | **`236.47 TOPS`** | **`228.07 TOPS`** | `VK_KHR_cooperative_matrix` INT8 (`w8a8_64_k128` at `T=128`) |

- TinyLlama-1.1B W8A8 end-to-end 64-token single-request decode (`decode64`): **`563.16 tok/s`** (`113.64 ms` / 64 tokens; **`1.600 TOPS` / `95.84%`** on `32000×2048` `lm_head`).

---

## What Works Today

- **`VelriLib::velri`** (umbrella header `<velri_lib/velri_lib.h>`): single consolidated static library with public C23 headers for types, backends, graphs, custom ops (`ext_op.h`), and the graph builder + region emitters (`builder.h`):
  - **Core runtime:** `Storage` / `TensorView` (zero-copy subviews), central operation validator, device-agnostic graph builder, liveness scratch arena packer, UMA-aware memory report, plan-level shared `WEIGHT` bindings (`velri_plan_bind_weight_host`, `velri_plan_bind_weight_stream`), `velri_ext_op_desc` custom-op plugin ABI, device-resident `STATE` with explicit host sync (`velri_slot_sync_state_{from,to}_host`) and direct UVA/ReBAR host-KV access, refcounted `ctx`/`plan` lifetimes, automatic `Device A → RAM staging → Device B` transfers with residence deduplication, and concurrent isolated `velri_slot` execution (`0 B` hot-path allocations).
  - **Built-in CPU backend (`cpu` in `VELRI_BACKENDS`):** 9 portable multi-ISA C23 kernel translation units (`src/backend/cpu/kernels/*.c` compiled into `base`, `avx2`, `avx512` `OBJECT` libraries with zero `<immintrin.h>`, plus single-TU AVX-512 BF16 `vdpbf16ps` in `linear.c` and canonical `w8a8.c` for VNNI, 2D `(panel, row)` work balancing, streaming `SPARSE_INDEX_TOPK`, on-the-fly `freq_mode` RoPE, and universal `VELRI_REGION_MULTI_LINEAR`) dispatched over persistent 1-to-1 core-pinned `velri_pool` with CCD home-task locality.
  - **Built-in Vulkan backend (`vulkan` in `VELRI_BACKENDS`):** **172** modular GLSL 460 → `spirv-val`-verified SPIR-V 1.6 compute pipelines (`src/backend/vulkan/kernels/*.comp`, **69** single-source C23/GLSL `vk_abi_types.h` structs) with `VK_KHR_cooperative_matrix` + Split-K, XOR-swizzled F32 & strict-F32 F16W/BF16W tiled GEMMs, tiled FlashAttention-2, Split-KV decode, streaming `O(1)` `sparse_index_topk.comp` (adaptive Split-K, F32 & F16 keys), FMA-free 12-bit exact on-the-fly `freq_mode` RoPE (`1M+` ctx), GDN `DELTA_RULE` decode & chunkwise WY prefill, persistent captured decode command buffers, DAG barrier elision, and pre-allocated 8-slot async `VkFence` rings.
  - **20 pure MatOps + `VELRI_OP_CUSTOM`:** `LINEAR`, `BATCHED_MATMUL`, `RMSNORM`, `LAYERNORM`, `ROPE` (table & `freq_mode`), `ACTIVATION`, `SOFTMAX`, `MASK`, `VEC_AXPBY`, `VEC_MUL`, `FWHT`, `QUANTIZE_ROW`, `GATHER`, `SLICE_READ`, `SLICE_WRITE`, `CONV1D`, `DELTA_RULE`, `TOPK`, `INDEXED_LINEAR`, `AXIS_OP`, plus sanctioned `VELRI_OP_CUSTOM`.
  - **15 semantic regions:** `SDPA`, `ADD_RMSNORM`, `NORM_QUANT`, `GATED_ACT`, `MULTI_LINEAR`, `ROPE_QK`, `QKV_PROJ`, `GATED_MLP`, `LINEAR_RESIDUAL`, `STREAM_MIX`, `STREAM_COMBINE`, `RECURRENT_GATE`, `CONV1D_ACT`, `GATED_RMSNORM`, `SPARSE_INDEX_TOPK`.
  - **Verification:** `test_conformance` (all 20 MatOps + all 15 regions across CPU, Vulkan GPU, `llvmpipe`, and `minimal_matops`), `test_kernels`, `test_core_contract`, `test_cpu_pool`, `test_vulkan_splitkv`, and `test_vulkan_flash_threshold`.
- Public C headers are experimental and do not promise a stable binary ABI yet.

---

## Build and Test

Requires CMake 3.21+, Ninja, and Clang 18+ or GCC 14+ with C23 support (plus Vulkan Headers and `glslc` or `glslangValidator` when `"vulkan"` is enabled in `VELRI_BACKENDS`):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang
cmake --build build
ctest --test-dir build --output-on-failure
```

Standalone builds enable tests by default; as a subproject, tests are opt-in via `VELRI_LIB_BUILD_TESTS`. Key CMake options:

- `VELRI_BACKENDS` (`"cpu"` or `"cpu;vulkan"`): semicolon-separated list of backend bricks to compile (`""`, `"cpu"`, `"vulkan"`, `"cpu;vulkan"`).
- `VELRI_CPU_MULTIVERSION` (`ON`): build x86-64 AVX2 and AVX-512 C23 kernel variants alongside `base`.
- `VELRI_BUILD_BENCHMARKS` (`OFF`): build roofline tools `bench_cpu` and (with Vulkan) `bench_vulkan` + ceiling calibration shaders.
- `VELRI_SANITIZE` (`OFF`): enable ASan + UBSan on C23 host code.
- `VELRI_GLSL_COMPILER`: optional explicit path to `glslc` or `glslangValidator` when building `"vulkan"` (auto-discovered on `PATH` by default).

### Decode Projection Benchmarks

Build with `VELRI_BUILD_BENCHMARKS=ON` and run the applicable commands three times to compare independent runs:

```sh
build/bench_cpu --decode --workers 16 --isa avx2
build/bench_cpu --decode --workers 16 --isa avx512
build/bench_vulkan --decode
```

Omit `--isa` for automatic CPU dispatch or use `--isa base` for the portable path.

### Cross-Compilation (Linux, Windows, Android, macOS, ARM64, RISC-V 64)

Because CPU kernels are pure standard C23 with portable vector types (`__attribute__((vector_size(N)))`), CMake's C compiler builds them natively for any target architecture — **Linux (x86-64, AArch64, RISC-V 64 / RVV 1.0)**, **Windows (x86-64, ARM64)**, **Android (`arm64-v8a`, `x86_64`)**, and **macOS** — with zero external code generators. `src/platform/` selects native OS threads (`pthreads` on POSIX/Android, Win32 threads on Windows) and Vulkan dynamic loading (`libvulkan.so.1`/`libvulkan.so`, `vulkan-1.dll`, or `libvulkan.1.dylib`/`libMoltenVK.dylib`). When `"vulkan"` is enabled, host `glslc`/`glslangValidator` compiles target-independent SPIR-V 1.6 embedded as C arrays:

```sh
# Android ARM64 (or -DANDROID_ABI=x86_64), CPU + Vulkan
cmake -S . -B build-android -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 -DVELRI_BACKENDS="cpu;vulkan"
cmake --build build-android

# Linux -> Windows x86-64 (llvm-mingw / MinGW-w64 GCC 14+)
cmake -S . -B build-win64 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/x86_64-w64-mingw32.cmake
cmake --build build-win64

# Linux -> Linux ARM64 (aarch64-linux-gnu-gcc-14 or Clang + optional qemu-aarch64)
cmake -S . -B build-arm64 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/aarch64-linux-gnu.cmake
cmake --build build-arm64 && ctest --test-dir build-arm64 --output-on-failure

# Linux -> RISC-V 64 (Clang; add -DCMAKE_C_FLAGS="-march=rv64gcv -mabi=lp64d" for RVV 1.0)
cmake -S . -B build-riscv64 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/riscv64-linux-gnu.cmake
cmake --build build-riscv64 && ctest --test-dir build-riscv64 --output-on-failure
```

---

## Use from Another CMake Project

From source:

```cmake
add_subdirectory(path/to/velri-lib velri-lib-build)
target_link_libraries(my_application PRIVATE VelriLib::velri)
```

Or from an installed package (`VelriLib 0.7.0 EXACT`):

```sh
cmake --install build --prefix /path/to/velri-lib-install
```

```cmake
find_package(VelriLib 0.7.0 EXACT CONFIG REQUIRED)
target_link_libraries(my_application PRIVATE VelriLib::velri)
```

Consumers include `<velri_lib/velri_lib.h>` and link `VelriLib::velri`. `glslc`/`glslangValidator` is required only at build time when Vulkan is enabled; shipped binaries have zero runtime compiler or LLVM dependencies, and CPU-only builds require no Vulkan SDK, shader compiler, or network downloads.

---

## License & Citation

Original work is available under the **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)**. This is a source-available license, not OSI-approved open source. Third-party code retains its original licenses.

The Vulkan radix selector adapts GGML code under the [MIT license](LICENSE.ggml).

Citation metadata is provided in [`CITATION.cff`](CITATION.cff).
