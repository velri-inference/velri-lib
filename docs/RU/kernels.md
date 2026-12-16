# Архитектура кернелов: Multi-ISA C23 (CPU) и GLSL 460 / SPIR-V 1.6 (Vulkan)

[English](../EN/kernels.md)

Слой кернелов `Velri-lib` сочетает **переносимые мульти-ISA C23-кернелы на CPU** с **AOT-компилируемыми шейдерами GLSL 460 → SPIR-V 1.6 на Vulkan**, разделяя единый заголовок математических констант (`velri-lib/src/math/math_constants.h`) и проверяясь против независимых эталонов FP64/F32 на C23 (`velri-lib/tests/reference/reference.c`).

- Сборка только с CPU (`-DVELRI_BACKENDS="cpu"`) требует **только C23-компилятор** (Clang 18+ или GCC 14+) — без шейдерных компиляторов, LLVM и Vulkan SDK.
- Сборка с Vulkan (`vulkan` в `VELRI_BACKENDS`) компилирует GLSL 460 AOT через `glslc` (предпочтительно) или `glslangValidator` (+ опциональный `spirv-opt`) и валидирует каждый `.spv` с помощью `spirv-val --target-env vulkan1.3`.

---

## 1. Единый исходник, Multi-ISA и ноль компиляторов в рантайме

1. **Общие кросс-языковые константы и единые ABI:**
   - `velri-lib/src/math/math_constants.h` определяет флаги эпилогов, режимы FWHT, константы softmax/attention и квантизации макросами, валидными одновременно в C23 и GLSL 460.
   - `velri-lib/src/backend/vulkan/vk_abi_types.h` описывает **69** структур push-констант и BDA-дескрипторов Vulkan один раз через X-макросы, побайтово разворачиваясь в C23 `typedef struct` (с `static_assert(sizeof(...) <= 128)`) и GLSL `layout(push_constant, scalar)` / `layout(buffer_reference, scalar)`.
2. **Портативный мульти-ISA C23 на CPU:**
   - **9** переносимых единиц трансляции C23 (`src/backend/cpu/kernels/{norm,rope,elementwise,batch_fusion,gather_copy,linear,batched_linear,flash_sdpa,sequence_ops}.c`) компилируются в `OBJECT`-библиотеки `base`, `avx2` и `avx512` через векторные типы компилятора (`__attribute__((vector_size(N)))`) без `<immintrin.h>`.
   - Осознанные исключения для аппаратных dot-product инструкций: `w8a8.c` / `w8a8_vnni.h` для AVX-512 VNNI (`vpdpbusd`) и однофайловый вариант AVX-512 BF16 (`vdpbf16ps`) внутри `kernels/linear.c`.
3. **Ноль компиляторов в рантайме:** все `.spv`-бинарники встраиваются как C-массивы на этапе сборки.

```text
velri-lib/src/math/math_constants.h               (общие константы C23 + GLSL 460)
velri-lib/src/backend/cpu/kernels/*.c + w8a8.c    ──► Clang/GCC C23 (base / avx2 / avx512) ──► CPU-бэкенд (velri_pool)
velri-lib/src/backend/vulkan/kernels/**/*.comp    ──► glslc / glslangValidator (+ spirv-val) ──► встроенные .spv ──► Vulkan
velri-lib/src/backend/vulkan/vk_abi_types.h       ──► единый C23 + GLSL ABI + vk_abi.cmake (проверки SMEM и <=128B PC)
```

---

## 2. Путь CPU: переносимые мульти-ISA C23-кернелы (`src/backend/cpu/`)

| Вариант | `MR` | `NR_F32` / `NR_F64` | Путь F16 | Флаги компилятора |
| :--- | :---: | :---: | :--- | :--- |
| `base` | `3` (`4` на AArch64) | `16` / `8` | IEEE-754 RNE `soft_f16` на x86-64 (`_Float16` на AArch64) | `${VELRI_BASE_FLAGS}` (`-march=x86-64` на x86-64) |
| `avx2` | `3` | `32` / `16` | Нативный `_Float16` (F16C) | `-mavx2 -mfma -mf16c` (`/arch:AVX2` на clang-cl) |
| `avx512` | `6` | `64` / `32` | Нативный `_Float16` (F16C) | `-mavx2 -mavx512f -mavx512bw -mavx512dq -mavx512vl -mfma -mf16c -mprefer-vector-width=512` |

- **Строгая изоляция ISA:** хост-файлы (`device.c`, `dispatch.c`, `pipeline.c`, `memory.c`, `lowering.c`, `pool.c`, `cpu_caps.c`) компилируются с `${VELRI_BASE_FLAGS}` и выбирают вариант по CPUID в рантайме.
- **Плотный Linear, Flash SDPA, Sequence Ops и W8A8:**
  - Векторизованная 8×8 `pack_b`, микрокернелы L1/L2 BLIS (`VELRI_MC = 516`), динамический AVX-512 BF16 `vdpbf16ps` (`8.78 TFLOPS`), точная 2D-балансировка `(panel, row)`, универсальный `VELRI_REGION_MULTI_LINEAR`.
  - Flash SDPA (обычные и широкие головы, Split-KV, кольцевое скользящее окно, paged-KV, разреженный QSA).
  - `sequence_ops.c`: каузальный `CONV1D`, `DELTA_RULE` (decode + чанковый WY prefill), `TOPK`, `INDEXED_LINEAR`, `AXIS_OP`, плюс потоковый `VELRI_REGION_SPARSE_INDEX_TOPK` со стековым min-heap (`0 B` аллокаций, `k <= 512`, F32 и F16) и on-the-fly `freq_mode` RoPE в FP64 в `dispatch.c`.
  - Канонический `w8a8.c` (`ROW_BLOCK = 256`, `6×64` 4×-квартетный VNNI `vpdpbusd`, `18.16 TOPS`).
  - Закреплённый по физическим ядрам `velri_pool` с 64-битной CCD-картой домашних задач.

---

## 3. Путь GPU: GLSL 460 → Vulkan 1.3 / SPIR-V 1.6 (`src/backend/vulkan/`)

- **172 проверенных `spirv-val` SPIR-V 1.6 пайплайна** (`129` базовых + `17` пар F32/F16-KV + FlashAttention SG16/32/64 + калибровочные потолки), плюс **24** шейдера плагина EXL3 в `src/formats/exl3/kernels/`.
- **`vk_abi.cmake`** напрямую анализирует каждый `.spv`: генерирует точные бюджеты SMEM `VK_SPV_SMEM_BYTES_*` (`static_assert` в `pipeline.c`) и проверяет `PushConstant <= 128 B`.
- **Ключевые вычислительные шейдеры Vulkan:**
  - **Плотные GEMV / GEMM:** дважды буферизованный XOR-swizzled `128×128 BK=16` F32 GEMM (`25.1 TFLOPS`), строгий F32 F16W/BF16W tiled GEMM, `VK_KHR_cooperative_matrix` F16/BF16/INT8 GEMM + динамический Split-K (`86.8 TFLOPS` F16, `236.5 TOPS` INT8), `790–800 GB/s` GEMV.
  - **Внимание и разреженный индексатор:**
    - Кооперативный KHR FlashAttention-2 (`D ∈ {64, 128, 256}`, `rows >= 32`), независимый от размера subgroup скалярный FlashAttention (`SG16/32/64`, `rows >= 2`), Split-KV decode и `vec4` `ATTENTION_SPARSE`.
    - **`sparse_index_topk.comp`** (`VELRI_REGION_SPARSE_INDEX_TOPK`, F32 и F16 `k_pool`): полностью убирает `O(T × max_blocks)` scratch через битоническую сортировку/слияние Бэтчера в SMEM (`k <= 512`, Q-кэш в SMEM) с адаптивным Split-K (`0 B` глобального scratch и 0 атомиков при prefill `T >= 32`, `<= 256 KiB` из `splitk_pool` при decode `T = 1`, быстрый путь тождественного вывода при `active_v <= k`).
  - **On-the-fly `freq_mode` RoPE (`vk_rope_eval_cs` в `vk_common.glsl`):** разбивает 24-битную целую позицию `p_u` на два 12-битных числа (`p_hi`, `p_lo`) и хранит `turns = inv_freq / (2π)` как точный 12-битный `hi` + 24-битный остаток `lo`, делая `p_hi * hi` и `p_lo * hi` точными 24-битными произведениями IEEE-754 F32 даже без аппаратного FMA (работает на NVIDIA, AMD, Intel, мобильных GPU и `llvmpipe` с ошибкой `< 3e-5` на `1M+` токенах за `528 B` вместо `512 MiB`).
  - **Рекуррентные и гибридные операции:** без-spill `DELTA_RULE` decode (`85.3%` STREAM) и чанковый WY prefill, `CONV1D`, `STREAM_MIX` / `STREAM_COMBINE`, `RECURRENT_GATE`, `GATED_RMSNORM`, слитые `QSA_IDX_QK_PREP` (F32 и F16KV), `QK_NORM_ROPE` и `w8_fast_decode.comp`.

---

## 4. Численные контракты и верификация

Каждый CPU и Vulkan кернел принимается только после прохождения:
- `test_conformance` (все 20 MatOps + все 15 регионов на `cpu`, RTX 5070 Ti, `llvmpipe` и `minimal_matops`, включая `1M`-позиционный `freq_mode` RoPE и F32/F16 `SPARSE_INDEX_TOPK`);
- `test_kernels` (мульти-ISA CPU + Vulkan граничные случаи против FP64/F32 C23-эталонов);
- строгого C23 `-Werror`, GCC Debug ASan/UBSan + `guard pages`, `spirv-val --target-env vulkan1.3` и проверки `0 B` аллокаций на горячем пути.
