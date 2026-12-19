# llama250.cpp patches

Patches applied on top of upstream llama.cpp

- Upstream base: `ggml-org/llama.cpp` commit `8f3abefc738d5bd2a69160ec861281716094ece5`
- Format: `git format-patch` files with English commit messages and unified diffs
- Apply to a clean upstream checkout in numeric order:

```sh
git am /path/to/llama250.cpp/patches/00*.patch
```

The source tree in this repository already has all patches applied.

| # | Patch | Files | Purpose |
|---|-------|-------|---------|
| 0001 | `0001-rpc-fix-async-graph-lifetime-and-internal-op.patch` | `ggml/src/ggml-rpc/ggml-rpc.cpp` | Keep cached/uncached RPC graph metadata and pairwise allreduce contexts alive until backends are synchronized, fixing use-after-free crashes during async compute and graph-cache rebuild/eviction. Serialize internal op ids so internal custom ops such as `ggml_internal_top_k_rows` are not treated as client function pointers. |
| 0002 | `0002-vulkan-split-K-for-skinny-partial-N-matmuls.patch` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Split K once for skinny partial-N matmuls when the tile count does not cover the shader core count on RDNA1/non-coopmat devices, improving occupancy without extra weight reads. |
| 0003 | `0003-common-warm-up-full-ubatch-with-varied-tokens.patch` | `common/common.cpp` | Warm up a full physical ubatch with varied tokens instead of one repeated token, compiling prefill pipelines, touching all MoE experts, and warming PLE/ngram rows. |
| 0004 | `0004-llama-independent-device-sequence-state-snapshots.patch` | `include/llama.h`, `src/llama-context.h`, `src/llama-context.cpp`, `common/common.h`, `common/common.cpp` | Add independent per-sequence device state snapshots, ordered metadata/tensor chunk storage, device-to-host state materialization, and thread-safe checkpoint payload helpers. |
| 0005 | `0005-server-device-prompt-checkpoints-async-eviction.patch` | `common/arg.cpp`, `common/common.h`, `tools/server/server-context.cpp`, `tools/server/server-slot-sched.h` | Add `--cache-ckpt-device` (`--cache-ckpt-vulkan`) and `-cvram` / `--cache-ckpt-vram` options. Keep prompt checkpoints in Vulkan/RPC device buffers up to the configured total size limit and move the oldest checkpoints back to host memory on a background CPU thread with 1 MiB copy slices. |
| 0006 | `0006-kv-cache-add-swa-cache-types.patch` | `common/arg.cpp`, `common/common.cpp`, `common/common.h`, `common/speculative.cpp`, `include/llama.h`, `src/llama-context.cpp`, `src/llama-kv-cache-iswa.*`, `src/llama-kv-cache-dsv4.cpp`, `src/llama-memory-hybrid-iswa.*`, `src/llama-memory.h`, `src/llama-model.*`, `src/models/deepseek4.cpp`, `src/models/dflash.cpp` | Add `--cache-type-k-swa` / `--cache-type-v-swa` so hybrid SWA models can use a separate KV cache type for sliding-window layers. From upstream PR #35154. |
| 0007 | `0007-kv-cache-simplify-swa-cache-types.patch` | `common/arg.cpp`, `common/common.cpp`, `common/common.h`, `examples/training/finetune.cpp`, `include/llama.h`, `src/llama-context.cpp`, `src/llama-kv-cache-*.cpp`, `src/llama-model.*`, `src/models/*.cpp`, `tests/llama-context/*`, `tools/*/README.md` | Resolve default SWA cache types once in `llama_init_from_model()`, validate block size per layer, support DSA iSWA caches, ignore SWA types on models without SWA layers, and add coverage. From upstream PR #35154. |
| 0008 | `0008-kv-cache-support-swa-cache-types-deepseek-v4.1.patch` | `docs/multi-gpu.md`, `src/llama-kv-cache-dsv4.*`, `src/models/deepseek4.cpp`, `tests/llama-context/cases-kv.cpp`, `tests/test-kv-cache.cpp` | Support SWA cache types with DeepSeek V4.1, extend K/V mismatch tests, and document the new flags. From upstream PR #35154. |
| 0009 | `0009-vulkan-enable-scalar-FA-shmem-staging-on-AMD-RDNA-UMA.patch` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Enable shared-memory K/V staging in the scalar flash-attention path on AMD RDNA UMA devices (BC-250 / gfx1013), leaving the NVIDIA gate, GCN, and coopmat paths unchanged. Based on issue #25207 and PR #28507. |
| 0010 | `0010-vulkan-skip-dequant-cache-on-AMD-RDNA1.patch` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Skip the `dequant_cache` whole-cache F16 conversion on AMD RDNA1 scalar flash attention, where it regressed Qwen4 prefill by 4-9% at 16k-128k and grew `prealloc_x`. Based on issue #34753. |
| 0011 | `0011-rpc-age-out-cached-server-graphs.patch` | `ggml/include/ggml-rpc.h`, `ggml/src/ggml-rpc/ggml-rpc.cpp`, `tests/test-rpc-multi-server.cpp` | Track graph-command sequence and last use on both RPC client and server, evict cached graphs idle for more than 1024 commands, retire evicted graphs until the next backend sync, and evict oldest-first at the size cap. Bumps RPC minor version to 1 with an exact minor check so both sides share the eviction policy. Based on issue #34917. |
