# Velri-lib Architecture

[Русский](../RU/architecture.md)

**Velri-lib** is the computation library living in the `velri-lib/` directory of the Velri repository. It provides mathematical operations, a unified compute kernel layer, compute graphs, and device backends behind a common **C23 API** (`include/velri_lib/`). It is implemented in **C23** (`LANGUAGES C`, including multi-ISA CPU kernels) plus AOT-compiled **GLSL 460 → SPIR-V 1.6** Vulkan compute shaders, and builds and runs tests standalone through CMake with no Python or PyTorch dependency.

**Status:** the consolidated `VelriLib::velri` library is implemented and verified today: `Storage`/`TensorView`, operation graph, liveness memory planner, plan-shared weights, device-resident state, Backend Contract v6 with batched async execution, hierarchical semantic regions, RAM transfer bus, and modular Lego-brick backends selected by `-DVELRI_BACKENDS` (`""`, `"cpu"`, `"vulkan"`, `"cpu;vulkan"`, see [kernels.md](kernels.md)). The earlier handwritten C23/SIMD backend is preserved on branch `archive/c23-cpu-legacy`.

---

## 1. Boundary Between Velri-lib and Velri

Adding a new model architecture or engine layer descriptor built from supported blocks and operations requires no changes to `Velri-lib`. Adding a new backend for supported operations requires no changes to `Velri`.

| Velri-lib | Velri (Engine) |
| :--- | :--- |
| Tensor views, storage descriptors (`logical_id`), layouts, and numeric formats | Model metadata (`velri_model_params`), config parsing, weight-name mapping, and family adapters |
| Multi-ISA **C23 CPU** & AOT **GLSL 460 → SPIR-V 1.6** Vulkan kernels, plus independent C23 references | Placement JSON scopes (`input-layer`, `hidden-layers`, `attention`, `kv-cache`, `dense-mlp`, `lm-head`), metadata-driven layer helpers (`src/models/layers.{h,c}`), and model architectures (`src/models/arch/`) |
| Operation graph, `velri_builder` (`builder.h`, explicit `velri_b_set_devices`), MatOp constructors, and 9 semantic region emitters (`SDPA`, `ADD_RMSNORM`, `NORM_QUANT`, `GATED_ACT`, `MULTI_LINEAR`, `ROPE_QK`, `QKV_PROJ`, `GATED_MLP`, `LINEAR_RESIDUAL`) | Engine-internal reusable blocks & layers (`src/blocks/blocks.h`: named weight/state registry, placement builder `velri_model_builder`, KV-cache sizing, format hooks, `norm`, `embedding`, `attention`, `mlp`, `lm_head`, `pre_norm`) |
| Validation, kernel selection, memory planning, weight packing, RAM transfers, and launch plans | Placement policies, resource budgets, and workload limits |
| Backend registry, devices, `velri_pool`, GPU queues, and completion | `Model`, `Program`, `Session`, request batching, generation, and sampling |
| Mathematical decoding of quantized weight formats | Model file/container I/O, metadata, tokenization, and CLI/HTTP |
| Operation references, contract tests, and kernel benchmarks | Full-model fixtures, logit verification, and end-to-end benchmarks |

The engine consumes the library strictly through public headers in `include/velri_lib/` and the exported CMake target `VelriLib::velri`. Private headers under `velri-lib/src/` are never exposed.

---

## 2. Three-Layer Library Design

To ensure adding a GPU API does not require rewriting math and adding an operation does not bloat backend vtables, the library is split into three layers:

```mermaid
flowchart TD
    API["Public C23 API (include/velri_lib/)"] --> Core["1. Core: Tensor/Storage, Graph IR, Planner, Memory"]
    Core --> Backends["2. Thin Device Backends (C23): memory, queues, sync, dispatch"]
    Kernels["3. Kernel Layer: Multi-ISA C23 (CPU) + GLSL 460 -> SPIR-V 1.6 (Vulkan) + C23 references"] --> Backends
    Backends --> CPU["CPU (velri_pool)"]
    Backends --> VK["Vulkan (volk + VMA)"]
    Backends --> Next["Future: Metal / CUDA / DX12 / WebGPU"]
```

1. **Core (`core`, `ops`, `graph`, `plan`, `runtime`):** validates shapes, dtypes, strides, and state accesses; builds memory plans; places operations across allowed devices; inserts explicit transfers and layout conversions.
2. **Kernel layer ([kernels.md](kernels.md)):** portable multi-ISA **C23** kernels on CPU (`base`/`avx2`/`avx512`, plus canonical `w8a8.c` for VNNI) and AOT-compiled **GLSL 460 → SPIR-V 1.6** compute shaders on Vulkan (`vk_abi_types.h`), sharing `velri-lib/src/math/math_constants.h` and verified against independent C23 FP64/F32 references.
3. **Thin device backends (`src/backend/`):** handle device discovery, physical memory, queues/threads, synchronization, and launching precompiled artifacts. The first two backends are **CPU** and **Vulkan**.

---

## 3. Memory, Views, and K/V Roles

Tensor descriptions are separated from memory ownership:
- **`Storage`** has an owner, device, actual physical allocation size (including alignment and allocator overhead), and lifetime.
- **`TensorView`** references a `Storage` with shape, `dtype`, offset, and strides. Creating a view copies no data.

A core invariant for model state: **K and V are input roles to attention, not a mandate to allocate two buffers.** An architecture may:
- store K and V separately;
- bind both roles to one shared storage;
- store only V and reconstruct K via an explicit transform (`K = RoPE(V * w_k)` in Gemma 4);
- derive K and V from a shared compressed/latent state;
- maintain recurrent state (`GatedDeltaNet`), convolution history, or multi-stream residuals (`Hyper-Connections`).

The allocator allocates only explicitly declared storages and never branches on model-family names.

| Object | Owner and Lifetime |
| :--- | :--- |
| Raw and prepared weights | Client / `Model`; immutable after preparation, shared across sessions. Packing identity = owner + weight version + device + implementation + packing format |
| Graph plan and selected kernels | Immutable prepared plan; shared across concurrent execution slots |
| Sequence state (KV, GDN, conv) | Specific session; persists across steps |
| Working memory (`scratch`), dynamic args, staging | Individual execution slot; reused by lifetime analysis after its last consumer |

---

## 4. Operation Graph and Launch Graph

- **Operation graph** describes the math: coarse-grained operation nodes (`Linear`, `RMSNorm`, `RoPE`, `Attention`, `GDN`, `FWHT`, etc.), value edges, and explicit state reads/writes. Building the graph runs no compute and is device-agnostic.
- **Preparation (`prepare`)** lowers the operation graph into a **launch graph**: queries allowed devices, selects AOT kernels (including AOT-fused variants), computes memory budgets, packs constant weights, and inserts explicit transfers and layout conversions.
- **Repeated execution** reuses the prepared plan with bounded dynamic parameters (token count, positions, history length, MoE routes) without rebuilding the graph or allocating heap memory (`0 B`).

---

## 5. Backend Registry and Shared Contract

Backends are registered **statically at build time** through an explicit CMake registration list (disabled backends pull in no headers, SDKs, or build dependencies; CPU builds never require the Vulkan SDK). Dynamic `.so`/`.dll` plugin loading and a stable binary ABI are out of scope for the initial version.

Each backend implements six function groups in a plain C struct — without adding a separate function pointer per operation (`gemm`, `rope`, `qsa`, etc.):

| Group | Responsibility |
| :--- | :--- |
| Registration | Name (`cpu`, `vulkan`, ...), internal contract version, `backends.<name>` option validation, device enumeration |
| Device | Open, capability/limit queries (`velri_device_caps`: conformance `tier` `T0`/`T1`/`T2`, `supported_regions_mask`), close after dependent resources are released |
| Memory | Size/alignment checks, allocate/free, transfer to and from a host RAM buffer, optional `describe_weight_pack` / `describe_region_weight_pack` / `pack_weight` (propagating per-input `packed_inputs_mask`) |
| Preparation | `query_operation` (full shape, dtype, stride, aliasing, state, and accuracy check), optional `query_region` / `prepare_region` with hierarchical outer→inner→MatOp fallback (no `plan_extend_lifetimes` hook), prepare implementations |
| Execution | `submit` prepared work with slot, buffers, and bounded dynamic arguments |
| Completion | `poll` / `wait`, final status, release completion record |

**Shared contract rules:**
- **No backend-name branches** in models or the common planner; new operations are added to the operation registry (with validator and reference), and each backend either supports them or explicitly returns `VELRI_ERR_UNSUPPORTED`.
- **Conformance tiers, hierarchical regions, and region mask:** each device advertises its `velri_backend_tier` (`T0` pure MatOps, `T1` T0 + `SDPA` region, `T2` T1 + `ADD_RMSNORM`, `NORM_QUANT`, `GATED_ACT` regions) and `supported_regions_mask` covering all 9 semantic region kinds (`SDPA`, `ADD_RMSNORM`, `NORM_QUANT`, `GATED_ACT`, `MULTI_LINEAR`, `ROPE_QK`, `QKV_PROJ`, `GATED_MLP`, `LINEAR_RESIDUAL`). Regions may be strictly nested in preorder (outer enclosing regions precede inner children); during lowering, an accepted outer region collapses its entire span and drops internal scratch (so `plan_extend_lifetimes` is no longer needed), while an `UNSUPPORTED` outer region descends to inner child regions and finally to pure MatOps. A bit set in `supported_regions_mask` means at least one instance of that region kind lowers natively; `query_region` decides per instance. `test_conformance` (`backend_conformance`) verifies MatOp parity, all 9 regions, hierarchical fallback, and tier caps across every built backend and `minimal_matops`.
- **No silent CPU fallback mid-step:** selecting another allowed device or an equivalent operation decomposition happens only during `prepare` when policy permits, and appears in the plan report.
- **RAM transfer bus between any two backends:** the baseline path `Device A → agreed RAM buffer → Device B` avoids quadratic pairwise adapters. Direct device-to-device copies can be added later as optional accelerators.
- **Acceptance ≠ completion:** if an error occurs after partial submission, the backend must still return a completion object covering all accepted work so the runtime waits before releasing memory. See [execution.md](execution.md).

---

## 6. Data Types

Target compute and storage formats are **`F64`, `FP32`, `FP16`, `BF16`, `INT8`**, plus low-bit quantized weights with explicit mathematical decoding.

Input storage, weight storage, accumulator, and output dtypes are specified independently. Devices validate support for the full combination. Numerical accuracy contracts and verification rules are defined in [kernels.md](kernels.md#4-numerical-contracts-acceptance-rules-and-verification).

---

## 7. `velri-lib/` Directory Layout

| Directory | Status | Purpose |
| :--- | :--- | :--- |
| `include/velri_lib/` | Implemented (`types.h`, `backend.h`, `backend_util.h`, `ext_op.h`, `graph.h`, `builder.h`, `velri_lib.h`) | Public C23 library API (graph + backends only; zero model vocabulary) |
| `src/backend/cpu/` | Implemented (`cpu` in `VELRI_BACKENDS`: `backend.h`, `device.c`, `memory.c`, `pipeline.c`, `lowering.c`, `dispatch.c`, `pool.{h,c}`, `w8a8.c`, `kernels/`) | Self-contained multi-ISA C23 CPU backend brick + `velri_pool` + `backend_cpu_ext.h` |
| `src/platform/` | Implemented (`os.h`, `os_posix.c`, `os_win32.c`, `cpu_caps.c`) | OS abstraction boundary and CPU ISA detection |
| `src/math/` | Implemented (`math_constants.h`) | Portable hardware-agnostic cross-language (C23 + GLSL 460) math constants shared across backends |
| `src/core/`, `src/ops/`, `src/graph/` | Implemented (`tensor.c`, `runtime_ctx.c`, `registry.c`, `graph.c`, `builder.c`, `regions.c`) | Tensors, storage, op validator, static backend registry, graph IR, graph builder, and 9 semantic region emitters (`velri_region_sdpa`, `velri_region_add_rmsnorm`, `velri_region_norm_quant`, `velri_region_gated_act`, `velri_region_multi_linear`, `velri_region_rope_qk`, `velri_region_qkv_proj`, `velri_region_gated_mlp`, `velri_region_linear_residual`) |
| `src/plan/`, `src/runtime/` | Implemented (`planner.c`, `executor.c`) | Liveness scratch planner, RAM transfers, batched execution slots, cancellation |
| `src/backend/vulkan/` | Implemented (`vulkan` in `VELRI_BACKENDS`: `backend.h`, `device.c`, `memory.c`, `pipeline.c`, `lowering.c`, `dispatch.c`, `capture.c`, `vk_abi_types.h`, `cmake/spirv_helpers.cmake`, `kernels/`) | Self-contained Vulkan 1.3 / GLSL 460 → SPIR-V 1.6 backend brick with async `VkFence` ring + `backend_vulkan_ext.h` |
| `tests/`, `tools/`, `cmake/` | Implemented | References (`reference.c`), `test_kernels`, `test_core_contract` (+ `mock_async`), `test_conformance` (`backend_conformance`), optional `bench_cpu`/`bench_vulkan`, `velri_strict.cmake`, `VelriLibConfig.cmake.in` |

Planned directories are not populated with stub APIs ahead of working code. Standalone and integrated build instructions live in [velri-lib/README.md](../../README.md) and [Velri Architecture](https://github.com/velri-inference/velri/blob/main/docs/EN/architecture.md).
