# Архитектура Velri-lib

[English](../EN/architecture.md)

**Velri-lib** (`VelriLib::velri`, `v0.7.0`) — автономная C23-библиотека вычислений в каталоге `velri-lib/`. Она предоставляет **20 чистых MatOps** + санкционированный `VELRI_OP_CUSTOM`, **15 эмиттеров семантических регионов**, zero-copy представления тензоров, планировщик scratch по времени жизни и модульные бэкенды устройств за общим **C23 API** (`include/velri_lib/`). Библиотека написана на строгом **C23** (`LANGUAGES C`, включая мульти-ISA CPU-кернелы) и AOT-компилируемых **GLSL 460 → SPIR-V 1.6** шейдерах Vulkan, собирается и тестируется автономно без Python, PyTorch, CUDA, LLVM и runtime-компиляторов шейдеров.

---

## 1. Граница между Velri-lib и Velri

Добавление новой архитектуры модели или слоя движка не требует изменений в `velri-lib`. Добавление нового вычислительного бэкенда для поддержанных операций не требует изменений в движке Velri.

| Velri-lib | Velri (движок) |
| :--- | :--- |
| Представления тензоров, дескрипторы хранилищ (`logical_id`), раскладки и типы данных | Метаданные моделей (`velri_model_params`), разбор конфигов, отображение имён HF и архитектуры |
| Мульти-ISA **C23 CPU** (9 TU кернелов) и AOT **GLSL 460 → SPIR-V 1.6** Vulkan (**172** пайплайна) + C23-эталоны | JSON-области размещения (`input-layer`, `hidden-layers`, `attention`, `kv-cache`, `indexer.keys`, `dense-mlp`, `moe`, `ple.table`, `lm-head`) |
| Граф IR, `velri_builder`, **20 чистых MatOps** + `VELRI_OP_CUSTOM` и **15 семантических регионов** (`SDPA`, `ADD_RMSNORM`, `NORM_QUANT`, `GATED_ACT`, `MULTI_LINEAR`, `ROPE_QK`, `QKV_PROJ`, `GATED_MLP`, `LINEAR_RESIDUAL`, `STREAM_MIX`, `STREAM_COMBINE`, `RECURRENT_GATE`, `CONV1D_ACT`, `GATED_RMSNORM`, `SPARSE_INDEX_TOPK`) | Внутренние переиспользуемые блоки и слои (`src/blocks/blocks.h`, `src/models/layers/`), именованный `velri_manifest`, `velri_model_builder`, расчёт KV-кэша и хуки форматов |
| Валидация, выбор кернелов, планировщик scratch, упаковка весов, передачи RAM/UVA и планы запуска | Политики размещения, бюджеты, плагины форматов (`src/formats/exl3/`), токенизатор, `Session`, `BatchEngine`, CLI и OAI-сервер |

Движок использует `velri-lib` строго через `include/velri_lib/` и цель `VelriLib::velri` (проверяется `tools/check_architecture.py`).

---

## 2. Трёхслойная структура библиотеки

```mermaid
flowchart TD
    API["Публичный C23 API (include/velri_lib/)"] --> Core["1. Ядро: Tensor/Storage, Graph IR, 20 MatOps, 15 регионов, планировщик"]
    Core --> Backends["2. Симметричные Lego-бэкенды (C23): память, очереди, синхронизация, диспатч"]
    Kernels["3. Слой кернелов: Multi-ISA C23 (CPU) + GLSL 460 -> SPIR-V 1.6 (Vulkan) + C23-эталоны"] --> Backends
    Backends --> CPU["CPU (velri_pool)"]
    Backends --> VK["Vulkan 1.3 (динамический загрузчик, replay графов)"]
    Backends --> Next["Будущее: Metal / CUDA / DX12 / WebGPU"]
```

1. **Ядро (`core`, `ops`, `graph`, `plan`, `runtime`):** ноль `#ifdef VELRI_CORE_HAS_*`, ноль захардкоженных vtable бэкендов, компилируется и проходит `test_core_contract` даже при `-DVELRI_BACKENDS=""`.
2. **Слой кернелов ([kernels.md](kernels.md)):** переносимые мульти-ISA **C23** CPU-кернелы и AOT **GLSL 460 → SPIR-V 1.6** Vulkan-шейдеры с общим `velri-lib/src/math/math_constants.h`.
3. **Симметричные Lego-бэкенды (`src/backend/<name>/`):** каждый бэкенд имеет идентичную структуру (`CMakeLists.txt`, `backend.h`, `device.c`, `memory.c`, `pipeline.c`, `lowering.c`, `dispatch.c`, `kernels/`). Удаление любого каталога бэкенда не оставляет ни одного сломанного `#include` или символа.

---

## 3. Память, представления и роли K/V

- **`Storage`** владеет физическим выделением (устройство, выравнивание, накладные расходы, время жизни).
- **`TensorView`** ссылается на `Storage` с формой, `dtype`, смещением и шагами (zero-copy подпредставления).
- **K и V — роли входов, а не требование двух буферов:** поддерживаются раздельные K/V, F16 KV, latent KV, сжатые пулы разреженного индексатора (`idx_k_pool`), рекуррентные состояния `GDN`/conv и многопоточные `Hyper-Connections`.

| Объект | Владелец и время жизни |
| :--- | :--- |
| Сырые и упакованные веса | Неизменяемы после подготовки; разделяются между планами через `share_weights_from` и между сессиями |
| Подготовленный план запуска и пайплайны | Неизменяемый план; разделяется между конкурентными слотами исполнения |
| Состояние последовательности (`KV`, `GDN`, `conv`, `idx_k_pool`) | На сессию; разделяется между decode/prefill планами через `velri_slot_create_shared_state` |
| Рабочий `scratch`, динамические аргументы, staging | На слот; переиспользуется по интервалам жизни (`0 B` аллокаций на горячем пути) |

---

## 4. Реестр бэкендов, уровни и семантические регионы

Бэкенды регистрируются статически на этапе сборки через `-DVELRI_BACKENDS` (`""`, `"cpu"`, `"vulkan"`, `"cpu;vulkan"`). Каждый бэкенд реализует 6 групп функций в простой C-структуре (`registration`, `device`, `memory`, `preparation`, `execution`, `completion`).

- **Уровни конформности (`T0`/`T1`/`T2`) и `supported_regions_mask`:**
  - `T0`: все 20 чистых MatOps (`minimal_matops`).
  - `T1`: `T0` + `VELRI_REGION_SDPA`.
  - `T2`: `T1` + базовые фузируемые регионы (`ADD_RMSNORM`, `NORM_QUANT`, `GATED_ACT`) и любое подмножество **15 семантических регионов** (`VELRI_REGION_KIND_COUNT = 15`, включая `SPARSE_INDEX_TOPK`, `STREAM_MIX`, `STREAM_COMBINE`, `RECURRENT_GATE`, `CONV1D_ACT`, `GATED_RMSNORM`).
  - Иерархический откат внешний регион → внутренние регионы → чистые MatOps гарантирует чистое исполнение при любом `UNSUPPORTED`.
  - `test_conformance` (`backend_conformance`) проверяет все 20 MatOps (включая `ROPE` `freq_mode` на позиции `1,048,500`) и все 15 регионов на всех собранных бэкендах и `minimal_matops`.
- **Прямой UVA/ReBAR и шина RAM:** межбэкендные пересылки идут через RAM хоста (`Device A → RAM staging → Device B`), а буферы состояния в `ram:0` (`kv-cache` и `idx_k_pool`) читаются Vulkan-шейдерами напрямую по UVA/ReBAR без промежуточного копирования.

---

## 5. Структура каталога `velri-lib/`

| Каталог | Содержание |
| :--- | :--- |
| `include/velri_lib/` | Публичный C23 API (`types.h`, `backend.h`, `backend_util.h`, `ext_op.h`, `graph.h`, `builder.h`, `velri_lib.h`) |
| `src/platform/` | Абстракция ОС (`os.h`, `os_posix.c`, `os_win32.c`, `cpu_caps.c`) и динамический загрузчик Vulkan |
| `src/math/` | Переносимые аппаратно-независимые константы C23 + GLSL 460 (`math_constants.h`) |
| `src/core/`, `src/ops/`, `src/graph/` | Тензоры, статический реестр, валидатор операций/регионов (`registry.c`), граф IR, `builder.c` и 15 эмиттеров регионов (`regions.c`) |
| `src/plan/`, `src/runtime/` | Планировщик scratch-арен (`arenas.c`), lowering (`lowering.c`), шина RAM/UVA, пакетные слоты и отмена |
| `src/backend/cpu/` | Самодостаточный мульти-ISA C23 CPU-бэкенд + `velri_pool` + `w8a8.c` + 9 TU кернелов (`kernels/`) |
| `src/backend/vulkan/` | Самодостаточный Vulkan 1.3 / GLSL 460 → SPIR-V 1.6 бэкенд (`capture.c`, `vk_abi_types.h`, `kernels/`, **172** пайплайна) |
| `tests/`, `tools/`, `cmake/` | Эталоны FP64/F32 (`reference.c`), `test_conformance`, `test_kernels`, `test_core_contract`, `test_cpu_pool`, `test_vulkan_*`, `bench_cpu`, `bench_vulkan` |
