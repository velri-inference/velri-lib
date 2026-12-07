# Velri-lib — C23 Tensor, Graph & Compute Library (CPU + Vulkan)

**[Website](https://velri-inference.github.io/)** · **[English Docs](docs/EN/architecture.md)** · **[Русский](docs/RU/architecture.md)** · **[CPU & Vulkan Kernels](docs/EN/kernels.md)** · **[Velri Engine](https://github.com/velri-inference/velri)** · **[VTQ Quantization](https://github.com/velri-inference/vtq-research)** · **[llms.txt](llms.txt)** · **License: [MIT](LICENSE)**

**Velri-lib** (`VelriLib::velri`, v0.7.0) is the standalone C23 neural-network computation library powering the [Velri](https://github.com/velri-inference/velri) inference engine. It provides zero-copy tensor views, liveness scratch memory planning, UMA-aware execution graphs, region emitters (`velri_region_sdpa`), and modular compute backends — multi-ISA **C23 CPU** (x86-64 AVX2 / AVX-512 VNNI, ARM64, RISC-V 64) and AOT **GLSL 460 → Vulkan 1.3 / SPIR-V 1.6** — behind a public **C23 API** (`<velri_lib/velri_lib.h>`), with **zero Python, PyTorch, CUDA, LLVM, or shader-compiler runtime dependencies**.

---

## Measured Throughput

### CPU Multi-ISA Roofline (`bench_cpu --workers 16`, AMD Ryzen 9 9950X, 16 Physical Cores)

| Operation / Mode | `1024×4096×4096` GEMM | `256×4096×4096` GEMM | Cold-DRAM GEMV | Implementation |
| :--- | :---: | :---: | :---: | :--- |
| **FP32 (`F32`)** | **`4.019 TFLOPS`** | `3.958 TFLOPS` | `66.4–71.3 GB/s` | 5-loop L2-resident BLIS in portable multi-ISA C23 |
| **FP16 → FP32 (`F16`)** | **`4.067 TFLOPS`** | `4.167 TFLOPS` | `66.4–71.3 GB/s` | Portable C23 multi-ISA (`_Float16` / IEEE-754 RNE) |
| **BF16 → FP32 (`BF16`)** | **`4.197 TFLOPS`** | `4.167 TFLOPS` | `66.4–71.3 GB/s` | Portable C23 multi-ISA |
| **F32 × BF16 (`F32xBF16`)** | **`4.156 TFLOPS`** | `4.293 TFLOPS` | `66.4–71.3 GB/s` | Mixed-precision C23 multi-ISA |
| **FP64 (`F64`)** | **`2.022 TFLOPS`** | `2.052 TFLOPS` | `66.4–71.3 GB/s` | Zero-spill AVX-512 BLIS in portable C23 |
| **W8A8 INT8 (raw / packed)** | `17.152` / **`17.866 TOPS`** | `17.028` / **`17.834 TOPS`** | `66.4–71.3 GB/s` | Exact mod $2^{32}$ arithmetic (`80.3%` VNNI peak) |

### Vulkan 1.3 Compute (`decode64`, NVIDIA RTX 5070 Ti, TinyLlama-1.1B W8A8)

- End-to-end 64-token single-request decode: **`563.16 tok/s`** (`113.64 ms` / 64 tokens).
- Weighted W8A8 projections across all 155 layers/heads: **`1.280 TOPS`** (`76.69%` of streaming memory ceiling; **`1.600 TOPS` / `95.84%`** on `32000×2048` `lm_head`).

---

## What Works Today

- **`VelriLib::velri`** (umbrella header `<velri_lib/velri_lib.h>`): single consolidated static library with public C23 headers for types, backends, graphs, and the graph builder + region emitters (`builder.h`):
  - **Core runtime:** `Storage` / `TensorView` (zero-copy subviews), central operation validator, device-agnostic graph builder, liveness scratch arena packer, UMA-aware memory report, plan-level shared `WEIGHT` bindings (`velri_plan_bind_weight_host`), device-resident `STATE` with explicit host sync (`velri_slot_sync_state_{from,to}_host`), refcounted `ctx`/`plan` lifetimes, automatic `Device A -> RAM staging -> Device B` transfers with residence deduplication, and concurrent isolated `velri_slot` execution (`0 B` hot-path allocations).
  - **Built-in CPU backend (`cpu` in `VELRI_BACKENDS`):** portable multi-ISA C23 kernels (`src/backend/cpu/kernels/*.c` compiled into `base`, `avx2`, `avx512` `OBJECT` libraries with zero `<immintrin.h>`, plus canonical `w8a8.c` for VNNI, including FP64 linear and 5-loop BLIS GEMM) dispatched over persistent 1-to-1 core-pinned `velri_pool`.
  - **Built-in Vulkan backend (`vulkan` in `VELRI_BACKENDS`):** modular GLSL 460 → `spirv-val`-verified SPIR-V 1.6 compute shaders (`src/backend/vulkan/kernels/*.comp`, single-source C23/GLSL `vk_abi_types.h`) with `VK_KHR_cooperative_matrix`, tiled FlashAttention-2, Split-KV decode, fused QKV+RoPE and gate/up+SiLU, DAG barrier elision, precompiled prepared pipelines, bounded chunked staging, and pre-allocated 8-slot async `VkFence` rings.
  - **Operations & data types:** `Linear` (`F32`, `F64`, `F16`, `BF16`, `F32×BF16`, `W8A8` raw/packed), `RMSNorm`, `LayerNorm`, `RoPE`, `Attention` (causal / sliding-window / GQA / FlashAttention / Split-KV), `Embedding`, `GatedMLP` (`SiLU`, `GELU`, `ReLU2`), `Elementwise`, `Softmax`, `FWHT`, `QuantRow`, and `Copy`.
  - **Verification:** `test_kernels` (unified CPU ISAs + Vulkan correctness across all 12 ops + edge cases against independent C23 references) and `test_core_contract`.
- The earlier handwritten C23/SIMD CPU backend and deprecated `VelriLib::cpu_linear` target are archived on branch `archive/c23-cpu-legacy` in [velri](https://github.com/velri-inference/velri). Public C headers are experimental and do not promise a stable binary ABI yet.

---

## Build and Test

Requires CMake 3.21+, Ninja, and Clang 18+ or GCC 14+ with C23 support (plus Vulkan Headers and `glslc` or `glslangValidator` when `"vulkan"` is enabled in `VELRI_BACKENDS`):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang
cmake --build build
ctest --test-dir build --output-on-failure
```

Standalone builds enable tests (`test_kernels` and `test_core_contract`) by default; as a subproject, tests are opt-in via `VELRI_LIB_BUILD_TESTS`. Key CMake options:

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

Omit `--isa` for automatic CPU dispatch or use `--isa base` for the portable path. Each CSV row measures one public graph projection. The 1-row and 64-row cases cycle through distinct `14336 × 4096` weight buffers; the smaller 64-row case reuses a `2048 × 2048` weight matrix. Multiply-accumulate counts as two operations; `ops_per_byte` counts one logical read of each input, weight, and scale and one write of each result.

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

## Velri Ecosystem

- **[velri-inference/velri](https://github.com/velri-inference/velri)** — Native C23 LLM inference engine built on `Velri-lib`
- **[velri-inference/vtq-research](https://github.com/velri-inference/vtq-research)** — **VTQ** (*Velri Trellis Quant*, `.vtq` v2) trellis weight quantization format (`1.5–6.0 bpw`)
- **[velri-inference.github.io](https://velri-inference.github.io/)** — Unified documentation hub, architecture summary, and [`llms-full.txt`](https://velri-inference.github.io/llms-full.txt)

---

## License & Citation

Licensed under the **[MIT License](LICENSE)**. Citation metadata is provided in [`CITATION.cff`](CITATION.cff).
