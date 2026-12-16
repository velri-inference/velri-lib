# Velri-lib Architecture

[Русский](../RU/architecture.md)

**Velri-lib** (`VelriLib::velri`, `v0.7.0`) is the standalone C23 computation library living in `velri-lib/`. It provides **20 pure MatOps** + sanctioned `VELRI_OP_CUSTOM`, **15 semantic region emitters**, zero-copy tensor views, liveness scratch planning, and modular device backends behind a public **C23 API** (`include/velri_lib/`). It is implemented in strict **C23** (`LANGUAGES C`, including multi-ISA CPU kernels) plus AOT-compiled **GLSL 460 → SPIR-V 1.6** Vulkan compute shaders, and builds and tests standalone with zero Python, PyTorch, CUDA, LLVM, or runtime shader-compiler dependencies.

---

## 1. Boundary Between Velri-lib and Velri

Adding a new model architecture or engine layer requires zero changes to `velri-lib`. Adding a new compute backend for supported operations requires zero changes to the Velri engine.

| Velri-lib | Velri (Engine) |
| :--- | :--- |
| Tensor views, storage descriptors (`logical_id`), layouts, and numeric formats | Model metadata (`velri_model_params`), config parsing, HF tensor-name mapping, and architectures |
| Multi-ISA **C23 CPU** (9 kernel TUs) & AOT **GLSL 460 → SPIR-V 1.6** Vulkan (**172** pipelines) + C23 references | Placement JSON scopes (`input-layer`, `hidden-layers`, `attention`, `kv-cache`, `indexer.keys`, `dense-mlp`, `moe`, `ple.table`, `lm-head`) |
| Graph IR, `velri_builder`, **20 pure MatOps** + `VELRI_OP_CUSTOM`, and **15 semantic region emitters** (`SDPA`, `ADD_RMSNORM`, `NORM_QUANT`, `GATED_ACT`, `MULTI_LINEAR`, `ROPE_QK`, `QKV_PROJ`, `GATED_MLP`, `LINEAR_RESIDUAL`, `STREAM_MIX`, `STREAM_COMBINE`, `RECURRENT_GATE`, `CONV1D_ACT`, `GATED_RMSNORM`, `SPARSE_INDEX_TOPK`) | Engine-internal reusable blocks & layers (`src/blocks/blocks.h`, `src/models/layers/`), named `velri_manifest`, `velri_model_builder`, KV-cache sizing, and format hooks |
| Validation, kernel selection, liveness scratch planner, weight packing, RAM/UVA transfers, and launch plans | Placement policies, resource budgets, format plugins (`src/formats/exl3/`), tokenizer, `Session`, `BatchEngine`, CLI, and OAI server |

The engine consumes `velri-lib` strictly through `include/velri_lib/` and `VelriLib::velri` (enforced by `tools/check_architecture.py`).

---

## 2. Three-Layer Library Design

```mermaid
flowchart TD
    API["Public C23 API (include/velri_lib/)"] --> Core["1. Core: Tensor/Storage, Graph IR, 20 MatOps, 15 Regions, Planner"]
    Core --> Backends["2. Symmetric Lego-Brick Backends (C23): memory, queues, sync, dispatch"]
    Kernels["3. Kernel Layer: Multi-ISA C23 (CPU) + GLSL 460 -> SPIR-V 1.6 (Vulkan) + C23 refs"] --> Backends
    Backends --> CPU["CPU (velri_pool)"]
    Backends --> VK["Vulkan 1.3 (dynamic loader, captured replay)"]
    Backends --> Next["Future: Metal / CUDA / DX12 / WebGPU"]
```

1. **Core (`core`, `ops`, `graph`, `plan`, `runtime`):** zero `#ifdef VELRI_CORE_HAS_*`, zero hardcoded backend vtables, compiles and passes `test_core_contract` even with `-DVELRI_BACKENDS=""`.
2. **Kernel layer ([kernels.md](kernels.md)):** portable multi-ISA **C23** CPU kernels and AOT **GLSL 460 → SPIR-V 1.6** Vulkan compute shaders sharing `velri-lib/src/math/math_constants.h`.
3. **Symmetric Lego-brick backends (`src/backend/<name>/`):** every backend follows the identical canonical layout (`CMakeLists.txt`, `backend.h`, `device.c`, `memory.c`, `pipeline.c`, `lowering.c`, `dispatch.c`, `kernels/`). Deleting any backend directory leaves zero broken includes or symbols anywhere else.

---

## 3. Memory, Views, and K/V Roles

- **`Storage`** owns physical allocation (device, alignment, overhead, lifetime).
- **`TensorView`** references a `Storage` with shape, `dtype`, offset, and strides (zero-copy subviews).
- **K and V are input roles, not a mandate to allocate two buffers:** supports separate K/V, F16 KV, latent KV, compressed sparse-indexer pools (`idx_k_pool`), recurrent `GDN`/conv states, and multi-stream `Hyper-Connections`.

| Object | Owner and Lifetime |
| :--- | :--- |
| Raw and prepared weights | Immutable after preparation; shared across plans via `share_weights_from` and across sessions |
| Prepared launch graph & pipelines | Immutable prepared plan; shared across concurrent execution slots |
| Sequence state (`KV`, `GDN`, `conv`, `idx_k_pool`) | Per-session; shared across split decode/prefill plans via `velri_slot_create_shared_state` |
| Working `scratch`, dynamic args, staging | Per-slot; reused via liveness interval packing (`0 B` hot-path allocations) |

---

## 4. Backend Registry, Tiers & Semantic Regions

Backends register statically at build time via `-DVELRI_BACKENDS` (`""`, `"cpu"`, `"vulkan"`, `"cpu;vulkan"`). Each backend implements six plain-C vtable groups (`registration`, `device`, `memory`, `preparation`, `execution`, `completion`).

- **Conformance tiers (`T0`/`T1`/`T2`) & `supported_regions_mask`:**
  - `T0`: all 20 pure MatOps (`minimal_matops`).
  - `T1`: `T0` + `VELRI_REGION_SDPA`.
  - `T2`: `T1` + core fused regions (`ADD_RMSNORM`, `NORM_QUANT`, `GATED_ACT`) and any subset of the **15 semantic regions** (`VELRI_REGION_KIND_COUNT = 15`, including `SPARSE_INDEX_TOPK`, `STREAM_MIX`, `STREAM_COMBINE`, `RECURRENT_GATE`, `CONV1D_ACT`, `GATED_RMSNORM`).
  - Hierarchical outer → inner → pure-MatOp fallback ensures an `UNSUPPORTED` outer region cleanly descends to child regions or pure MatOps.
  - `test_conformance` (`backend_conformance`) verifies all 20 MatOps (including `ROPE` `freq_mode` at `pos = 1,048,500`) and all 15 regions across every built backend and `minimal_matops`.
- **Direct UVA/ReBAR & RAM transfer bus:** cross-device transfers route through host RAM (`Device A → RAM staging → Device B`), while host-stored `STATE` buffers (`kv-cache` and `idx_k_pool` in `ram:0`) are directly shader-readable via Vulkan UVA/ReBAR with zero intermediate staging copy.

---

## 5. `velri-lib/` Directory Layout

| Directory | Contents |
| :--- | :--- |
| `include/velri_lib/` | Public C23 API (`types.h`, `backend.h`, `backend_util.h`, `ext_op.h`, `graph.h`, `builder.h`, `velri_lib.h`) |
| `src/platform/` | OS abstraction (`os.h`, `os_posix.c`, `os_win32.c`, `cpu_caps.c`) and dynamic Vulkan loader |
| `src/math/` | Portable hardware-agnostic cross-language (C23 + GLSL 460) constants (`math_constants.h`) |
| `src/core/`, `src/ops/`, `src/graph/` | Tensors, static backend registry, op/region validator (`registry.c`), graph IR, `builder.c`, and 15 region emitters (`regions.c`) |
| `src/plan/`, `src/runtime/` | Liveness scratch arena packer (`arenas.c`), lowering (`lowering.c`), RAM/UVA planner, batched execution slots, cancellation |
| `src/backend/cpu/` | Self-contained multi-ISA C23 CPU backend brick + `velri_pool` + `w8a8.c` + 9 kernel TUs (`kernels/`) |
| `src/backend/vulkan/` | Self-contained Vulkan 1.3 / GLSL 460 → SPIR-V 1.6 backend brick (`capture.c`, `vk_abi_types.h`, `kernels/`, **172** pipelines) |
| `tests/`, `tools/`, `cmake/` | FP64/F32 references (`reference.c`), `test_conformance`, `test_kernels`, `test_core_contract`, `test_cpu_pool`, `test_vulkan_*`, `bench_cpu`, `bench_vulkan` |
