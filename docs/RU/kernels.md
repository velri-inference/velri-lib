# Архитектура кернелов: много-ISA C23 (CPU) и GLSL 460 / SPIR-V 1.6 (Vulkan)

[English](../EN/kernels.md)

Слой кернелов `Velri-lib` сочетает **переносимые много-ISA кернелы на C23 для CPU** и **AOT-компилируемые compute-шейдеры GLSL 460 → SPIR-V 1.6 для Vulkan** поверх общего кросс-языкового заголовка математических констант (`velri-lib/src/math/math_constants.h`) и единых FP64/F32 C23-эталонов (`velri-lib/tests/reference/reference.c`).

**Статус:** активная реализация в `velri-lib/src/math/math_constants.h` (общие аппаратно-независимые константы C23/GLSL) и каталогах `kernels/` каждого бэкенд-кирпичика (`src/backend/cpu/kernels/`, `src/backend/vulkan/kernels/`). Бэкенды выбираются через `-DVELRI_BACKENDS` (`""`, `"cpu"`, `"vulkan"`, `"cpu;vulkan"`):
- CPU-сборки (`-DVELRI_BACKENDS="cpu"`) требуют **только компилятор C23** (Clang 18+ или GCC 14+) — без внешних компиляторов шейдеров, LLVM-инструментов и Vulkan SDK.
- Сборки с Vulkan (`vulkan` в `VELRI_BACKENDS`) компилируют compute-шейдеры GLSL 460 на этапе сборки через `glslc` (предпочтительно) или `glslangValidator` (+ опциональный `spirv-opt`) и валидируют каждый `.spv` утилитой `spirv-val --target-env vulkan1.3`.
- Флаг `-DVELRI_BUILD_BENCHMARKS=ON` добавляет опциональные бенчмарки `bench_cpu` и (при включённом Vulkan) `bench_vulkan` + шейдеры калибровки аппаратных потолков.
- Прежний прототипный C23/SIMD-бэкенд сохранён для исторических сравнений на ветке `archive/c23-cpu-legacy`.

---

## 1. Главные принципы: единый источник истины, много-ISA, 0 компиляторов в рантайме

1. **Общие кросс-языковые константы и единый ABI:**
   - `velri-lib/src/math/math_constants.h` определяет битовые флаги эпилога, режимы FWHT, границы softmax/attention, константы симметричного INT8-квантования и коэффициенты полиномов (`fast_exp2f`, `SiLU`, `GELU`, `erf`) чистыми `#define`-макросами, валидными одновременно в C23 и GLSL 460 (со статической проверкой через `static_assert` в `velri-lib/src/ops/ops_internal.h`).
   - `velri-lib/src/backend/vulkan/vk_abi_types.h` описывает все 45 структур push constants и BDA-дескрипторов Vulkan один раз макросами, разворачиваясь в C23 `typedef struct` (с `static_assert(sizeof(...) <= 128)`) и GLSL `layout(push_constant, scalar)` / `layout(buffer_reference, scalar)` байт-в-байт.
2. **Без копипасты по ISA на CPU:**
   - Один набор переносимых C23-исходников (`src/backend/cpu/kernels/*.c`) компилируется в `OBJECT`-библиотеки `velri_cpu_kernels_{base,avx2,avx512}` на базе векторных типов компилятора (`__attribute__((vector_size(N)))`) без единого `<immintrin.h>`.
   - Единственные намеренные исключения с ISA-интринсиками — аппаратные dot-product инструкции, которые компиляторы не автовекторизуют из переносимого C23: канонический движок панельного W8A8 (`w8a8.c` / `w8a8_vnni.h`) для AVX-512 VNNI (`vpdpbusd`) и однотаргетный вариант `velri_cpu_linear_avx512_bf16` внутри единого `kernels/linear.c` для AVX-512 BF16 (`vdpbf16ps`, переиспользующий общие BLIS-циклы, эпилог и GEMV-путь).
3. **Чистый AOT при сборке — `0` компиляторов в рантайме:** готовый бинарь Velri не зависит от `glslc`, `glslang`, `shaderc`, LLVM, Python или PyTorch.

```text
velri-lib/src/math/math_constants.h               (общие константы C23 + GLSL 460)
velri-lib/src/backend/cpu/kernels/*.c + w8a8.c    ──► Clang/GCC C23 (base / avx2 / avx512) ──► CPU-бэкенд (velri_pool)
velri-lib/src/backend/vulkan/kernels/**/*.comp    ──► glslc / glslangValidator (+ spirv-val) ──► встроенные .spv ──► Vulkan-бэкенд
velri-lib/src/backend/vulkan/vk_abi_types.h       ──► единый C23/GLSL ABI + vk_abi.cmake (проверки SMEM и <=128B PC)
```

---

## 2. CPU-путь: переносимые много-ISA кернелы на C23 (`src/backend/cpu/`)

### Много-ISA сборка одного дерева C23-исходников
Каждое семейство операций в `velri-lib/src/backend/cpu/kernels/` (`norm.c`, `rope.c`, `elementwise.c`, `batch_fusion.c`, `gather_copy.c`, `linear.c`, `batched_linear.c`, `flash_sdpa.c`, плюс заголовки `common.h` и `linear_shared.h`) компилируется функцией `velri_add_cpu_kernel_variant` в целевые `OBJECT`-библиотеки (`VELRI_CPU_FN(name)` → `velri_cpu_<isa>_<name>`, 59 символов vtable):

| Вариант | `MR` | `NR_F32` / `NR_F64` | Путь F16 | Флаги таргета компилятора |
| :--- | :---: | :---: | :--- | :--- |
| `base` | `3` (`4` на AArch64) | `16` / `8` | Программный IEEE-754 RNE `soft_f16` на x86-64 (`_Float16` на AArch64) | `${VELRI_BASE_FLAGS}` (`-march=x86-64` на x86-64) |
| `avx2` | `3` | `32` / `16` | Нативный `_Float16` (F16C) | `-mavx2 -mfma -mf16c` (`/arch:AVX2` в clang-cl) |
| `avx512` | `6` | `64` / `32` | Нативный `_Float16` (F16C) | `-mavx2 -mavx512f -mavx512bw -mavx512dq -mavx512vl -mfma -mf16c -mprefer-vector-width=512` |

- **Строгая изоляция ISA:** хост-код рантайма (`device.c`, `dispatch.c`, `pipeline.c`, `memory.c`, `lowering.c`, `pool.c`, `cpu_caps.c`) компилируется строго с `${VELRI_BASE_FLAGS}`, чтобы один бинарь безопасно выбирал профиль на базовых x86-64, AVX2 или AVX-512 процессорах по CPUID в рантайме.
- **Флаги компиляции:** строгий C23 (`-std=c23 -Wall -Wextra -Wpedantic -Werror -fno-fast-math`), плюс `-ffp-contract=fast -fno-math-errno` для кернельных `OBJECT`-целей, благодаря чему Clang и GCC генерируют нативные `vfmadd`, `vcvtph2ps` и `vcvtps2ph` без `-ffast-math`.
- **Переносимый SIMD без UB:** векторные типы фиксированной ширины (`vf32_t` / `vf64_t` через `__attribute__((vector_size(N)))` с `N = 16/32/64` байт) и `memcpy` для невыровненных загрузок/записей. Программный IEEE-754 RNE `soft_f16` на базовом x86-64 исключает внешние libcall `__extendhfsf2` / `__truncsfhf2` на Linux, Windows MSVC ABI и RISC-V `rv64gc`.

### Плотные Linear, Flash SDPA и канонический W8A8
- **Плотные вещественные GEMM/GEMV (`linear.c`, `linear_shared.h`, `batched_linear.c`):** потоковый однострочный GEMV (`rows < 4`, последовательное чтение по одной строке весов от глубины 256 на векторных профилях x86 при отсутствии пересечения входа и выхода), переносимый C23 векторизованный 8×8 transpose в `pack_b`, L1-упакованные BLIS-микроядра `MR×NR` (`12`/`12`/`24` векторных аккумуляторов без register spill, `VELRI_MC = 516`, L2 software prefetch следующего slab), 5-цикловый L2-резидентный BLIS-путь (`MR == 6 && nrows > 516`) поверх предвыделенного 256 КиБ scratch-буфера на воркер, runtime-диспетчеризуемый AVX-512 BF16 `vdpbf16ps` внутри `linear.c` (`velri_cpu_linear_avx512_bf16`, патчинг `dev->vt_storage`), точный 2D `(panel, row)` балансировщик, универсальный `VELRI_REGION_MULTI_LINEAR` для всех плотных режимов, а также 2D и seq-strided пакетный matmul.
- **Flash SDPA (`flash_sdpa.c`):** online-softmax Flash SDPA для малых голов (`MAX_D = 256`, `BK = 64/32/16`) и широких голов (`MAX_D = 2048`, `BK = 32`), Split-KV + редукция, кольцевой KV-кэш со скользящим окном и paged-KV батчинг на всех ISA-вариантах.
- **Канонический движок CPU W8A8 (`w8a8.c` / `w8a8_vnni.h`):** собирается в `velri_w8a8_{portable,avx2,vnni}` с `-ffp-contract=off`. Переносимый и AVX2 варианты считают блочный GEMM по знаковым панелям из 32 каналов (`ROW_BLOCK = 128`). AVX-512 VNNI использует веса со смещением (`+128`), уложенные четвёрками по глубине для 64 каналов, микроядро `6 × 64` (плюс `4×64`/`2×64`/`1×64`) с 4× развёрткой четвёрок (16 байт по K) на `vpdpbusd` (`ROW_BLOCK = 256`), и резервирует ровно `M × K` байт до выравнивания аллокатором; упакованный decode и узкие срезы (`rows < 4`) читают те же байты.
- **Пул потоков с привязкой к ядрам (`velri_pool`):** на симметричных Linux-топологиях координирует распределение потоков 1-к-1 по свободным физическим ядрам между пулами (отключая пиннинг на гетерогенных CPU и при оверподписке), использует CCD-дружественный 64-битный home-task-first bitmap для `num_tasks <= 64` (сохраняя локальность в L3) и исключает ядра воркеров из маски аффинности вызывающего потока во время параллельных секций.

---

## 3. GPU-путь: GLSL 460 → Vulkan 1.3 / SPIR-V 1.6 (`src/backend/vulkan/`)

### Тулчейн сборки GLSL → SPIR-V (`spirv_helpers.cmake`, `vk_abi.cmake`, `embed_spv.cmake`)
- **Поиск компилятора (`velri_find_glsl_compiler`, переопределяется через `-DVELRI_GLSL_COMPILER=...`):**
  1. `glslc` (предпочтительно): `glslc -fshader-stage=compute --target-env=vulkan1.3 --target-spv=spv1.6 -O -I... -D... <src> -o <out.spv>`.
  2. `glslangValidator` (fallback): `glslangValidator -V --target-env vulkan1.3 --target-env spirv1.6 -S comp -I... -D... <src> -o <out.spv>`, с последующей оптимизацией `spirv-opt -O` при его наличии.
- **Обязательная валидация:** каждый сгенерированный `.spv` (117 рабочих пайплайнов + 6 калибровочных шейдеров бенчмарка + 3 шейдера плагина формата VTQ) проверяется `spirv-val --target-env vulkan1.3` при сборке и встраивается в C-массивы `uint32_t` скриптом `embed_spv.cmake`.
- **Единый ABI и контроль SMEM (`vk_abi_types.h` + `vk_abi.cmake`):** `vk_abi.cmake` парсит каждый скомпилированный `.spv` напрямую, генерируя точные бюджеты общей памяти `VK_SPV_SMEM_BYTES_<stem>` (проверяемые `static_assert` в `pipeline.c`), и контролирует, что блок `PushConstant` каждого шейдера укладывается в 128 байт.
- **Структура шейдеров:** общие GLSL-хелперы находятся в `src/backend/vulkan/kernels/common/` (`vk_common.glsl`, `activations.glsl`, `epilogue.glsl`, `key_iter.glsl`, `reductions.glsl`, `reductions_wide.glsl`), чистые MatOp-шейдеры — в `kernels/*.comp` (`norm`, `rope`, `gather_copy`, `elementwise`, `ortho`, `batched_linear`, `gemv`, `gemm_short`, `gemm_f32`, `gemm_coopmat`), а слитые подграфы — в `kernels/fused/` (`batch_fusion`, `decode_fusion`, `sdpa_args.glsl`, `sdpa_decode`, `sdpa_prefill`, `w8_fast_decode`). Многовариантные `.comp`-файлы компилируются с `-DVK_ENTRY_<name>=1`, а все массивы `shared` строго изолированы по вариантам через `#ifdef`, чтобы не раздувать бюджет общей памяти.

### Возможности устройства, доступ к памяти и выбор ядер
- **Базовый профиль и ускоренные расширения:** все рабочие модули SPIR-V требуют `shaderInt64` для 64-битной арифметики адресов BDA (`buffer_reference` с `buffer_reference_align = 16` для 128-битных векторных загрузок/записей `LDG.128`/`STG.128`). Ускоренные пути (`GL_KHR_cooperative_matrix`, `GL_EXT_bfloat16`, `GL_EXT_shader_16bit_storage`, `GL_EXT_integer_dot_product`, `GL_KHR_memory_scope_semantics`, subgroup vote/control) запрашиваются независимо на каждом устройстве и включаются **только при подтверждённой поддержке**.
- **Управление пайплайнами:** выбор AOT-специализаций и создание `VkPipeline` происходят в `prepare`; совместимость дискового pipeline cache проверяется по идентификатору устройства и драйвера.
- **Плотные GEMV / GEMM:** F32 prefill использует double-buffered XOR-swizzled тайл `128×128 BK=16` (`32 КиБ` SMEM, 0 конфликтов банков, `vk_gemm_f32_128`) для крупных батчей наряду с `64×128` (`vk_gemm_f32`) для малых форм, а также строгие F32-распаковывающие тайловые GEMM (`vk_gemm_f32x_{f16w,bf16w}_f32`) при выключенном `allow_f16_matmul`. Кооперативный GEMM поддерживает FP16, BF16, смешанные F32×F16 / F32×BF16 (с dynamic-seq `Split-K` редукцией для насыщения SM на средних промптах) и W8A8 (`dotPacked4x8EXT` / `CoopMat` INT8, включая `256T` `w8a8_64_k128` для `T=128`).
- **Prefill-внимание (`rows >= 2`)** выбирает ядро в строгом приоритетном порядке — **кооперативный KHR FA2 → скалярный FlashAttention → универсальный prefill / wide fallback** — одинаково в captured- и uncaptured-режимах:
  - **Кооперативный KHR FlashAttention-2 (`vk_prefill_fa2_d{64,128,256}`):** выбирается начиная с 32 строк запроса для непересекающегося (`Q != O`), некольцевого (`!ring_kv`), выровненного по 16 байтам плотного prefill (`d_k == d_v ∈ {64, 128, 256}`) на устройствах с подгруппами из 32 потоков, поддерживающих `VK_KHR_cooperative_matrix` (FP16 с накоплением в F32) и subgroup vote. Четыре варпа обрабатывают 64 запроса на рабочую группу, разделяя тайл из 32 ключей KV для `D = 64/128` (16 ключей для `D = 256`) в не более чем 27 КиБ общей памяти. По умолчанию запросы и веса softmax раскладываются на две части binary16, чтобы второе матричное произведение восстанавливало ошибку округления; для F16 KV параметр `backends.vulkan.prefill-attention-bits = 16` разрешает некомпенсированные операнды binary16 при сохранении накопления QK/PV, softmax и нормализации в F32.
  - **Независимый от размера подгруппы скалярный FlashAttention (`vk_flash_attention_f32`):** выбирается начиная с 2 строк запроса (`VK_FLASH_PREFILL_MIN_ROWS = 2`) для выровненных по 16 байтам плотных и кольцевых (`ring_kv`) KV-кэшей со скользящим окном (`d_k == d_v ∈ {32, 64, 128, 256}`) на подгруппах размера 16, 32 или 64 (фиксируемых через `subgroupSizeControl` / `computeFullSubgroups` в Vulkan 1.3 при наличии поддержки), покрывая `t ∈ [2, 31]`, `D = 32`, `Q == O`, `ring_kv` и устройства без кооперативных матриц KHR. [FlashAttention, Dao и др.](https://arxiv.org/abs/2205.14135)
  - **Резервные ядра (`vk_attention_prefill_f32` / `vk_attention_wide_f32`):** неширокие формы (`d_k, d_v <= 256`) вне критериев FA2/flash используют 4-секционное ядро online-softmax prefill; широкие головы (`d_k > 256` или `d_v > 256`, до 2048) используют широкое 4-ключевое тайловое ядро online softmax.
- **Однотокенный decode attention и Split-KV:** на подгруппах из 32 потоков выровненные K/V (`D ∈ {32, 64, 128}`) назначают по восемь выходных каналов на рабочую группу для короткого контекста (до 256 ключей) и переходят на Split-KV с устойчивой редукцией softmax на длинном контексте. При длинном однотокенном декоде с F16 KV (`D = 64`) и группах GQA из 3–4 Q-голов на одну KV-голову одна рабочая группа читает каждую строку K/V один раз для всей группы (до 64 секций от 4096 ключей).
- **Однотокенные decode-слияния:** кодировщик Vulkan объединяет соседние плотные F32-проекции (`LAYERNORM + LINEAR [+ GELU_TANH]` в `PIPE_LN_GEMV_F32` с `8 КиБ` SMEM и бит-в-бит 0 ULP, `LINEAR + GELU_TANH`, Q/K/V + RoPE + запись в KV-кэш, gate/up + SiLU + умножение, проекция + residual и выровненный RMSNorm до 2048 элементов), а также содержит выделенный быстрый набор W8A8 T=1 decode (`w8_fast_decode.comp`: слитые RMSNorm+quant, QKV+RoPE+KV, grouped/short SDPA + редукция, residual GEMV и gated MLP) с проверкой физических диапазонов памяти против алиасинга.

---

## 4. Численные контракты, критерии приёмки и верификация

Каждый новый или оптимизированный CPU- или Vulkan-кернел принимается только после того, как:
- проходит численную верификацию против независимого FP64/F32 C23-эталона (`velri-lib/tests/reference/reference.c`) в `test_kernels` и `backend_conformance`;
- проходит строгий C23 `-Werror`, GCC Debug ASan/UBSan + `guard pages` на CPU, проверку ISA-диспетчера (`Nehalem`/`Haswell` под QEMU), а для GPU — `spirv-val --target-env vulkan1.3` и Vulkan validation layers;
- подтверждает измеренную скорость относительно физического потолка устройства по [правилам измерений](https://github.com/velri-inference/velri/blob/main/docs/RU/performance.md).

Базовые численные инварианты:
- **Валидация до первой записи:** размеры, шаги, переполнения, выравнивание и запрещённые пересечения проверяются до изменения выхода; `rows == 0` ничего не пишет.
- **Нулевые аллокации на горячем пути (`0 B`):** рабочая память `scratch` рассчитывается и выделяется в `prepare`.
- **Вещественные операции (`F64`, `FP32`, `FP16`, `BF16`):** разрешены FMA, несколько аккумуляторов, блочные редукции и полиномиальные приближения; побитовое совпадение между ISA и CPU/GPU не требуется — проверяются явные допуски против C23-эталонов.
- **Целочисленные и точные операции (`INT8`, индексы):** детерминированный контракт (`INT8 Linear` накапливает по модулю $2^{32}$ без signed-overflow UB).
- **Опциональный флаг F16 matmul:** на совместимом Vulkan-устройстве F32-проекции с `attr.linear.allow_f16_matmul` от 64 активных строк могут использовать тайл кооперативных матриц 64×64 с преобразованием операндов при загрузке и накоплением/записью в F32 (без хранения отдельной копии весов в F16).
