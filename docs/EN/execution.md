# Preparation, Memory, and Hybrid Execution

[Русский](../RU/execution.md)

This document defines the execution model of `Velri-lib`: what runs during `prepare`, how CPU and Vulkan cooperate, how UVA/ReBAR direct host-memory reads and command-buffer capture work, and how errors and cancellation behave.

---

## 1. Preparation (`prepare`) vs. Execution Step

| Done once in `prepare` | Done on every step |
| :--- | :--- |
| Validate graph, shapes, dtypes, strides, and state accesses | Validate dynamic bounds (`active_t`, positions, KV lengths, MoE routes) |
| Query allowed devices (`query_operation` / `query_region`) | Populate compact dynamic parameters in an execution slot |
| Lower semantic regions, elide DAG barriers, insert transfers | Replay persistent captured Vulkan graphs or submit prepared batches |
| Compute full liveness memory plan & reserve arenas/slots | Wait for completion (`wait`) and return outputs |
| Pack immutable weights once and build `VkPipeline`s | `0 B` heap or device allocations, zero JSON or string lookup |

- **Split Decode / Prefill Plans with Zero Duplication:** `velri_plan_prepare` supports `share_weights_from` (immutable `WEIGHT` slabs shared across plans) and `velri_slot_create_shared_state` (`STATE` arenas shared between decode `max_t=1` and prefill `max_t=chunk` slots).
- **Memory Budgets & UMA:** reports account for every live allocation (`weights`, `state`, `io`, packed `scratch`, `ram_staging`, and allocator overhead). On UMA devices (iGPUs, Android), CPU and GPU share physical RAM and are never double-counted.

---

## 2. Hybrid CPU + Vulkan, Direct UVA/ReBAR, and Disk Streaming

### RAM Transfer Bus
Cross-device transfers route through host RAM (`Device A → RAM staging → Device B`) with residence deduplication so a shared tensor is never staged twice. Staging slots track concrete accepted work IDs before reuse.

### Direct-Shader UVA / ReBAR Access (`analyze_storage_accesses`)
For host-stored `STATE` buffers (such as `kv-cache` and QSA `idx_k_pool` placed in `ram:0`) and sparse/small tensors (`GATHER`, `ROPE`, norms), Vulkan maps host-pinned memory directly as shader-readable/writable BDA addresses via UVA/ReBAR:
- Zero staging copies or `ram_transfers` on decode/prefill when KV cache and `idx_k_pool` live in `ram:0` while compute runs on `vulkan:0`.
- Enables **`1M+` context** (`20+ GiB` KV + `idx_k_pool` in host RAM) on a 16 GB discrete GPU with zero VRAM overflow.

### Zero-Copy Disk Streaming (`store: "disk"`)
Massive read-only lookup tables (`input-layer`, `ple.table`) stream rows on demand via 64-bit `pread` (`0 B` RAM/VRAM table allocation) into tiny bounded slot I/O buffers before GPU upload, keeping multi-gigabyte tables completely out of RAM and VRAM.

---

## 3. Vulkan Synchronization, Staging & Persistent Capture

- **Baseline is Vulkan 1.3** (dynamic loader in `src/platform/`): pre-allocated 8-slot async `VkFence` ring, precise per-batch barriers with post-packing DAG barrier elision, and zero per-op `vkQueueWaitIdle`.
- **Upload & Staging:** `4×16 MiB` write-combined async upload ring for weights; `<= 4 MiB` chunked transfer buffer for runtime copies; ReBAR coherent device-local mapping for small slot I/O arenas (`<= 256 KiB`–`4 MiB`).
- **Persistent Captured Decode Graphs (`capture.c`):** Vulkan records stable `max_t=1` decode subgraphs once into reusable command buffers parameterized by a GPU `step_params` BDA buffer (`active_t`, `pos_offset`, `kv_pos`, paged-batch descriptors), replaying the entire decode graph with minimal CPU submission overhead and optional inline copy of outputs into a CPU-cached readback buffer before signaling the same fence.

---

## 4. Completion, Errors, and Cancellation

`velri_slot_run` is synchronous to the caller while backends submit batched work asynchronously internally:
1. **Rejection before acceptance:** if `submit` fails before launching device work, nothing runs and no caller buffers are retained.
2. **Failure after partial acceptance:** the backend returns a completion handle covering all accepted work; the runtime waits until all launched GPU/CPU memory accesses finish before freeing or reusing buffers.
3. **In-flight cancellation:** stops submitting new batches and drains already-accepted work cleanly. Cancellation before first accepted work preserves prior session state; cancellation after state mutation requires an explicit session `reset`.
4. **Device loss (`VK_ERROR_DEVICE_LOST`):** runs cleanup safely without reusing affected resources until confirmed released.
