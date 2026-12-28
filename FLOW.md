# FLOW.md — working memory, findings and ranked plan for llama250.cpp

Last updated: 2026-12-28
Repository: `/home/nik/Documents/llama250.cpp` (`Naster17/llama250.cpp`, remote `fork`)
Current tested code: upstream `df263f8d2` + patch series 0001-0028, merged into `master` at
`f9d392907`, with docs/patches exports at `361fef9b6` (check `git log --oneline -1` for the exact
current docs HEAD).
Upstream base in `patches/README.md`: `df263f8d2`
Hosts: `.104` (`bc250`) and `.105` (`bc500`), both reset to `361fef9b6` and rebuilt; binaries
include upstream `df263f8d2` and patch series 0001-0028. `.104:8080` runs from
`/home/nik/tmp/start_llama_104.sh` with `-c 330000 --cache-disk-max-size 16384`, log
`/home/nik/tmp/llama-server-8080.log`; `.105:50052` runs `./build/bin/ggml-rpc-server` with log
`/home/nik/tmp/ggml-rpc-server-50052.log`.

This file is the persistent work log / memory for the BC-250 llama.cpp work. Keep it in English
(repository artifact rule). Append new findings and measurements under "Session log"; do not erase
older entries unless they are proven wrong, in which case correct them explicitly.

---

## 0. Active project (2026-12-21): BC-250 fused Vulkan kernel microbench

**Goal:** determine whether hand-written Vulkan compute kernels specialized for the BC-250
(gfx1013, RDNA1, 40 CU, wave32, FP16, no INT8 dot / no coopmat2, 16 GiB UMA) can beat the
current `ggml-vulkan` kernels on the real Muse-Glimmer Q5_K_XL + rank-1 LoRA workload, and
integrate only measured winners into `ggml-vulkan` (preferred) or a narrow Muse runner if the
gain is large and repeatable.

**Work items, in priority order:**
1. **Q5_K dequant+FMA matmul** — prefill shapes `m=19968 n=512 k=6656` and
   `m=6656 n=512 k=19968`, decode `n=1` and `n=4`; custom RDNA1 workgroup/tile/weight layout.
2. **Fused rank-1 LoRA + Q5_K matmul** — `W*x + B*(A*x)` in one shader (no extra matmul
   dispatch/scale/add); Muse LoRA has 105 F32 rank-1 adapters, currently costs ~8-10% tg.
3. **Fused dense ops where they clear the gate** — QKV and gate+up+SwiGLU fusion in the matmul
   shader if the shapes make it simple; SWA-2048 + global FlashAttention for the gfx1013
   scalar/no-coopmat path after matmul+LoRA is measured.
4. **Graph/command-buffer overhead** — only after kernel wins are confirmed; measure and
   quantify dispatch savings (expected single digits %).

**Method / decision gate:**
- Build a standalone Vulkan C/C++ + GLSL microbench first in `/tmp/opencode/vk_fused`
  (source archived in repo only if it wins), runs on `.104`/`.105` Vulkan0 gfx1013, validates
  every kernel against a CPU reference, and reports repeated timings with warm buffers.
- Compare against the current llama.cpp/ggml-vulkan path on the exact same matrices (small
  C++ bench using the repo `libggml` + Vulkan backend, or equivalent exact op timing).
- **Gate:** if custom fused Q5_K matmul is at least **+15-20%** faster than llama.cpp's main
  matmul, add it to `ggml-vulkan` behind a BC-250/RDNA1 path or env flag, run
  `test-backend-ops` Q5_K and end-to-end Muse A/B. If only **2-5%**, do not integrate and
  keep patching llama.cpp.
- Correctness rule: same quantized values and outputs within tight FP16 accumulation
  tolerance; no quality regressions; both hosts rebuilt when `ggml-vulkan` changes.
- No ROCm or raw PM4 path on BC-250; RADV/Vulkan + glslc is the practical route (toolchain
  confirmed on both hosts). Qwen4 MoE/PLE/hybrid is out of scope until Muse matmul+LoRA wins.

**Starting point (baseline):** Muse Q5_K_XL + LoRA single-stream text 14.8-15.6 tg,
code 16.5 tg; no-LoRA Q5 16.7-17.0 tg; profile 64k: `MUL_MAT` 192.5 s / 235.5 s (82%),
`FLASH_ATTN` 38.3 s (16%). First checkpoint = Q5_K scalar baseline + optimized kernel + CPU
reference + llama.cpp comparison table.

### Result (2026-12-21): standalone microbench built, measured, archived

Sources and full numbers are now in `bench/vk_fused/` (`bench_vk.cpp`, `ggml_ref.cpp`,
`shaders/*.comp`, `RESULTS.md`, `README.md`). Harness forces subgroup size 32 through
`VK_EXT_subgroup_size_control` (RADV default on gfx1013 is 64); CPU Q5_K reference validates all
kernels (`max_rel <= 4e-5`). Empty dispatch overhead is 0.017 ms; pure read of the 91 MB Q5_K
weights is 0.211 ms (433 GB/s).

| Kernel | Layout | n | Tensor reps | Single dispatch | vs ggml-vulkan |
|---|---|---:|---:|---:|---:|
| `ggml-vulkan` MUL_MAT | original | 1 | — | 0.284 ms | baseline |
| `ggml-vulkan` MUL_MAT | original | 4 | — | 0.477 ms | baseline |
| custom v3 | original 176 B | 1 | 0.302 ms | — | -6% |
| custom v5 | qh repack 176 B | 1 | 0.274 ms | — | ~0% |
| custom v6 | pair+qh repack 180 B | 1 | 0.274 ms | 0.313 ms | ~0% (reps) / -10% (single) |
| custom v12 | stream+vector batch | 1 | 0.281 ms | — | ~0% |
| **custom v6** | pair+qh repack 180 B | **4** | **0.329 ms** | **0.370 ms** | **+22% single (vs 0.477 ms)** |
| custom v5 | qh repack 176 B | 4 | 0.389 ms | — | +12% |
| custom v3 | original 176 B | 4 | 0.407 ms | — | +8% |

Reference prefill unchanged: `m=19968 n=512 k=6656` 13.98 ms (~9.8 TFLOP/s, near BC-250 FP32
peak), `m=6656 n=512 k=19968` 20.58 ms; no custom prefill GEMM attempted.

Findings:
- n=1 is already close to the practical gfx1013 limit: custom best 0.274 ms vs ggml ~0.28 ms
  (~2% kernel win, not +15-20%). Probe kernels show the limiter is small per-block memory
  transactions/latency (`qs`-only 0.263 ms, split streams 0.267 ms, vectorized stream 0.28 ms),
  and once loads are vectorized the scalar unpack/cvt/FMA issue rate limits at ~0.27 ms.
- **n=4 wins ~22%** with 4 rows x 4 tokens per wave (weights read once, activation/dot
  factorized over the row batch) and the pair+qh repacked layout. Batch-width sweep on the same
  single-dispatch harness: n=1 0.284 vs 0.313 ms (-10%), n=2 0.323 vs 0.322 (~0%), n=3 0.381 vs
  0.344 (+10%), n=4 0.477 vs 0.370 (+22%), n=6 0.682 vs 0.490 (+28%), n=8 0.811 vs 0.577 (+29%),
  n=9 ggml falls back to mul_mm (1.169 ms). The server target model processes `1+n_draft` tokens
  per active slot per round: single stream with DFlash2 `n_max=3` -> n=3..4; two active slots
  (`-np 2`) -> up to n=8. Two-stream `-np 2` is where the custom kernel gains most (+22-29%).
- **Gate decision:** do not replace general MUL_MAT/engine. The main n=1/prefill gate is not met;
  the n=4 speculative-decode gate is met. Next: verify in a real Muse DFlash2 trace that target
  `MUL_MAT` is predominantly n=4, then prototype the v6 repacked n=4 kernel behind an
  env/BC-250 flag in `ggml-vulkan`; A/B `test-backend-ops` Q5_K + Muse tg. Memory cost of the
  v6 layout is +2.3% (180 B vs 176 B/block, ~+0.45 GiB for Q5_K_XL); v5 qh-only repack stays at
  176 B and gives ~+12%.
- **Still open:** fused rank-1 LoRA microbench (previously measured ~8-10% end-to-end tg cost),
  SWA/global FlashAttention microbench, QKV/gate+up fusion. These are next only after the n=4
  decision.

### Result (2026-12-21): live trace + integrated prototype rejected end-to-end

- Live perf-logger trace on `.104` (local Vulkan0, `-ts 570,430`, Muse Q5_K_XL+LoRA+DFlash2):
  single stream uses n=2/4 (n=4 dominant); `-np 2` parallel uses n=7/8. Local matmuls are
  mixed quant: q4_K 12.6%, q5_K 46.9%, q6_K 38.4%, q8_0 2.1% of logged matmul time.
- Temporary `GGML_VK_Q5K_BATCH=1` prototype (original 176 B layout, v3 algorithm, 128 threads
  = 4 wave32 subgroups, ROWS=8, N_TOK=4..8, no repack) passed all 94 Q5_K `test-backend-ops`
  cases and 35/35 n=5/n=8 cases. Repeated-graph kernel comparison: n=4 0.496->0.455 ms (+9%),
  n=7 0.775->0.607 ms (+22%), n=8 0.844->0.632 ms (+25%).
- End-to-end Muse A/B (same prompt/seed, 160 output tokens): single 15.00 -> 15.13 tg (+0.9%);
  parallel a 11.07 -> 11.02, b 13.52 -> 13.77; acceptance unchanged. **Gate failed** because
  local `.104` q5_K is only ~9% of wall time and RPC layer split/remote compute dominates.
- Prototype reverted; no llama.cpp code change kept; `bench/vk_fused/RESULTS.md` records the
  negative result. Next levers are RPC transport/balance and critical-path attention, not
  local Q5_K kernels.

---

## 1. Mission and hard constraints

Goal: get the best real prompt-processing (pp) and token-generation (tg) performance out of two
AMD BC-250 boards (`gfx1013`, RDNA1-class APU) running llama.cpp with Vulkan + RPC, without quality
or stability regressions.

Primary workloads:

1. **Qwen4-35B-A3B** (`qwen4exp`, MoE, 256 experts / top-8) at **300k-400k context**, Q8_0 K/V,
   Q8_0 PLE on CPU, MTP/speculative decoding, two slots (`-np 2`).
2. **Muse-Glimmer-1.5-30B** (`muse-glimmer`, dense 30B, 52 layers, 2 KV heads, SWA 2048 every 4th
   layer, 13 global / 39 SWA layers) with **DFlash-2** draft, 256k context, two slots.
3. General MoE/dense model benchmarks on the same two boards.

Hard rules:

- User speaks Russian, informal, wants concrete measurements, no hand-waving.
- **Context requirement: at least 300k, ideally 400k tokens.**
- **Do not reduce PLE precision for memory reasons.** PLE is lazy-mmap and evictable; Q8_0 PLE is
  already speed-neutral / better quality.
- **No quality or stability regressions.** Anything that produces garbage at 64k is rejected,
  even if fast.
- All repository artifacts (commits, README, patch names, this file) are in **English**.
- Apply identical source/builds on both hosts. If RPC protocol/code changed, both sides must be
  rebuilt. Only binaries from `~/llama250.cpp/build/bin/` may be run, including
  `ggml-rpc-server`.
- Remote `~/llama.cpp` is vanilla upstream and must stay untouched. All work and builds live in
  `~/llama250.cpp`.
- Perf patches must be verified before commit: `test-backend-ops`, clean `git am` replay, and/or
  actual A/B measurement on the boards.
- Never trust old documentation blindly. Some old branches had 36 patches and env knobs
  (`GGML_VK_BC250_*`, `GGML_VK_HOST_MALLOC_CACHED`, `GGML_VK_FA_QUANT_STAGING`) that are **not**
  present in the current lean 11-patch fork.
- **Retracted:** the old Mesa/bc250-mesa integer-dot patch. gfx1013 dot opcodes (`v_dot2/4/8`)
  write zero or execute SI-era legacy min; enabling int dot makes garbage. Stock Mesa has
  `int dot: 0` and is correct. Do not re-enable or vendor it.

---

## 2. Current repository and host state

### Current state (2026-12-28)

- Upstream base is `df263f8d2` (`llama_moe_cache: add disk-backed host cache (#33248)`), merged
  by `f9d392907` (`merge: sync upstream llama.cpp df263f8d2 and preserve BC-250 patch series`).
  Replayed patches 0001-0028 on `sync/upstream-df263f8d2`; clean `git am -3` into
  `/tmp/opencode/verify-df263` gave `AM_RC=0`, 28 commits, code tree identical to the sync branch.
  Exported patches 0001-0028 against `df263f8d2`; pushed `master` to `fork` at `361fef9b6`.
- Both `.104` and `.105` reset to `361fef9b6` and rebuilt (`llama-server`; `.104` also
  `test-server-component`, `.105` also `ggml-rpc-server`). `.104` `test-server-component`:
  88 tests / 557 assertions / 0 failures. Local tests: `test-server-component` 88/557/0;
  `test-arg-parser` OK; `test-llama-mmap` 7 tests / 493 assertions / 0 failures / 1 skipped.
- `.104:8080` currently runs clean from `/home/nik/tmp/start_llama_104.sh` (PID 5924 at handoff)
  with `-c 330000`, `--cache-disk-max-size 16384`, `--cache-disk /home/nik/.cache/llama-server-prompt-direct`,
  `--no-cache-idle-slots`, `--cache-disk-autosave`, `--cache-ckpt-device -cvram 1024`, no
  `--cache-ckpt-disk`. `n_ctx_slot = 330240`, `kv_unified = true`, both slots idle.
  Disk cache after cleanup: 4 prompts + 7 other (old compat) files, 7416.227 MiB (7.2 GiB on disk),
  limit 16384 MiB. `.105:50052` runs `ggml-rpc-server`.
- Live `-c 330000` 300k-token test: 300000 prompt tokens in 3446.32 s (avg 87.05 t/s, health
  mostly 0.7-2.9 ms, one 412 ms spike); autosave wrote one 2385.471 MiB state file (2,501,347,232 B)
  in 16.39 s (145.5 MiB/s); 4-token extension reused `cache_n=300000` in 425 ms with +4 KB process
  writes; restart restore loaded the 2385.471 MiB state in 12.027 s (198.3 MiB/s) and served the
  prompt with `cache_n=299999`, `prompt_n=1` in 13.19 s total with +4 KB writes. Graceful stop
  did not rewrite the state. Detailed metrics are in the 2026-12-28 session log entry below.
- The older bullets below describe historical states up to 2026-12-25; keep them for history,
  but use the current state above and the session log for current facts.

### Git

- Local repo: `/home/nik/Documents/llama250.cpp`
- Remotes:
  - `fork` = `https://github.com/Naster17/llama250.cpp.git`
  - `upstream` = `https://github.com/ggml-org/llama.cpp`
- `master` was `2ce887385` before the 2026-12-20 sync; the 2026-12-21 sync merge was
  `e3acaf47a`; the 2026-12-25 sync merge commit is `eeb40a5c3`
  (`merge: sync upstream llama.cpp 5090ef288 and preserve BC-250 patch series`).
- Sync branch `sync/upstream-5090ef288` = upstream `5090ef288` + replayed patches 0001-0020
  (code `7201f11f5`); merged into `master` preserving the fork history.
- Sync highlights: 129 upstream commits (`50283ac0e..5090ef288`), including upstream superseding
  the former patches 0012/0013 (short-row `GET_ROWS` #34419) and 0016 (density gate for
  `MUL_MAT_VEC_ID` #27332), GLM-5.4 text support #35707, FP8 KV flash attention in Vulkan
  #35377, MoE host-resident prefetch skip #35518, DFlash target feature gather #35642, OpenCL
  qwen4exp sparse flash attention #35463, server disk prompt cache #32303 and sparse-attention
  KV mmap offload #34174. Patched `glm-dsa.cpp` was updated for the SWA cache-type constructor.
  No upstream RPC protocol changes; patched protocol remains major 12 minor 2.
- Replayed code commits on upstream `5090ef288`:
  - `7201f11f5` lora : scale rank intermediates instead of full deltas
  - `3b5352360` rpc : optional BF16 and Q8_0 activation wire
  - `34a941d0b` speculative : use uniform DFlash draft block length across parallel sequences
  - `48f6896d8` speculative : expose DFlash adaptive EMA and allowance parameters
  - `742211674` speculative : adapt DFlash draft length to recent acceptance
  - `3e0d1544b` qwen4exp : cache hot PLE rows in RAM and upload dequantized embeddings
  - `9ac6b130b` vulkan : fix density gate call in codegen
  - `2c251be29` llama : use MADV_POPULATE_READ on Linux to improve TTFT
  - `0749353a6` vulkan : write unpinned async uploads directly into host-visible buffers
  - `e9340bbbc` rpc : age out cached server graphs to bound worker memory
  - `7a2c97f0d` vulkan : skip whole-cache dequantization in scalar FA on AMD RDNA1
  - `e2eb2ca96` vulkan : enable scalar FA shmem staging on AMD RDNA UMA
  - `3cc59f52c` kv-cache: support the SWA cache types with DeepSeek V4.1
  - `007db3c0f` kv-cache: simplify the SWA cache types (also fixes the glm-dsa call site)
  - `e1c7b0b04` kv-cache : add --cache-type-k-swa / --cache-type-v-swa
  - `202a27a08` server : keep prompt checkpoints in device buffers with async eviction
  - `1f4d5f5e5` llama : add independent on-device sequence-state snapshots
  - `8a76784c4` common : warm up full ubatch with diverse tokens
  - `3c439570e` vulkan : split K for skinny partial-N matmuls
  - `cbe3c3c66` rpc : fix async graph lifetime and internal op serialization
- Worktrees: `/home/nik/Documents/llama250.cpp` main; `/home/nik/tmp/llama-sync-5090`
  clean replay of patches 0001-0020 on `5090ef288` (`sync/upstream-5090ef288`). Old verification
  worktrees removed during /tmp cleanup; keep only the active sync worktree.
- Branches: `master`; old `pr-35154`, `pr-35154-swa-cache`, `sparse-full-attn`,
  `sync/upstream-*`, `vulkan-uma-cached-host-buffers` (historical/exploration).
- Remote `~/llama250.cpp` has only `origin = ggml-org/llama.cpp`; it has **no `fork` remote**.
  Deliver local commits with `git bundle` + `git fetch /tmp/bundle master && git reset --hard FETCH_HEAD`.
- Patch 0018 (`34a941d0b`, formerly 0021) fixes the parallel-slot DFlash2 crash: adaptive draft
  lengths were per-sequence but the combined DFlash draft batch assumed a uniform
  `[block_size, n_blocks]` layout. `common_draft_len()` now uses the shortest pending length
  among active sequences and records the actual submitted length before building
  base/DFlash2/DSpark blocks.
- Patch 0019 (`3b5352360`, formerly 0022) adds opt-in `GGML_RPC_WIRE_BF16` /
  `GGML_RPC_WIRE_Q8_0` activation wire compression and bumps RPC minor to 2
  (`rpc_msg_get_tensor_req` gains `flags`). It is deliberately not enabled by default; on
  Q5_K_XL Muse BF16 gives ~+7% pp while Q8_0 is neutral (and lossy), and boundary traffic is
  mostly hidden by pipeline overlap.
- Patch 0020 (`7201f11f5`, formerly 0023) moves LoRA scalar scaling from the full `[out, ...]`
  delta to the small `[rank, ...]` intermediate before the B matmul (and skips scale when it is
  1.0), covering `build_lora_mm`, `build_lora_mm_id`, and token-embedding LoRA. Muse Q5_K_XL +
  LoRA + DFlash2 acceptance/draft counts are unchanged.
- Hosts `.104` and `.105` are synced to `eeb40a5c3` (sync merge) and full-built with
  `cmake --build build -j16` rc=0 on 2026-12-25; binaries include upstream `5090ef288` and
  patches 0001-0020. **All test servers were stopped after verification; no `llama-server` or
  `ggml-rpc-server` is running on either host.**
- GitHub CI/CD is disabled for the fork: `200a75d2f` renames all 69 active
  `.github/workflows/*.{yml,yaml}` to `.disabled` (so upstream syncs cannot silently re-enable
  them without another rename), repo Actions permissions are `enabled=false` via API, and all
  queued/in-progress runs were cancelled (`completed=100`).
- Muse server OOM incident (2026-12-21 late): `.104:8080` hit `vk:Device:createEvent
  ErrorOutOfDeviceMemory` after the 3h session grew to ~150k tokens; both boards had almost no
  available RAM (`.104` 1.3G, `.105` 0.2G) and `.105` worker had been started without
  `GGML_VK_MAX_NODES_PER_SUBMIT=500`. The server process died on a repro request; its in-memory
  150k prompt context/checkpoints were lost (no disk prompt cache was configured).
- Old 2026-12-21 launch config (superseded 2026-12-25, see patch 0022/0023 session logs):
  `.104:8080` used `-ts 535,465 -c 262144 -cvram 256 -cram 8192 --cache-disk
  /home/nik/.cache/llama-server-prompt --cache-disk-max-size 32768`. `--cache-disk` then
  disabled device checkpoints (`ckpt_on_device` required empty disk cache path), moving huge
  host checkpoints/prompt states into RAM; this caused later `bad_alloc` and UMA Vulkan OOM.
  Current safe config: `-ts 550,450 -c 330000 -ctxcp 2 -cms 8192 -cram 0`, remove
  `--cache-disk*`, keep `--cache-prompt`, `--lazy-tensor '^token_embd\.weight$'`.
  With patch 0023, opt-in persistence is possible with `--cache-ram 256 --cache-disk DIR
  --cache-disk-max-size 8192 --cache-ckpt-device -cvram 256 --cache-ckpt-disk DIR` (graceful
  shutdown saves oversized live states by streaming, no multi-GiB host vector).
- `patches/` contains 0001-0023 re-exported against `5090ef288` (README base updated); replay
  `git am -3 patches/00*.patch` on `5090ef288` rc=0, 23 commits, code tree identical to `master`.
- Patch replay on `5090ef288`: `git am -3 patches/00*.patch` -> `AM_RC=0`, 20 commits, code tree
  identical to `master` (excluding docs/patches/bench files).

### Hosts

- `.104` hostname `bc250` — main node / `llama-server`; 16 GB unified (14.9 GiB visible), Alpine
  Linux 3.24 (musl), BusyBox userland, zsh default shell, Mesa 26.1.6 / RADV, Vulkan 1.4.347.
- `.105` hostname `bc500` — RPC worker / `ggml-rpc-server` (`:50052`; a spare often on `:50053`);
  same OS/GPU/Mesa.
- Hardware facts: AMD BC-250, `gfx1013` (RDNA1-class / Oberon), 40 CU (`cu_mask=0x3ff` unlocked),
  16 Zen2 threads (8 cores / 16 threads after core unlock), ~14.9 GiB unified memory, fp16 yes,
  bf16 no, int dot no, matrix cores none, rebar 1, max memory allocation ~`0xfffffffc`,
  shared memory 65536 B, warp/wave size 32. ~357 GB/s memory, ridge ~10 FLOP/byte. No coopmat,
  no WMMA, no accelerated int8 dot. Packed FP16 / mixed FMA / INT24 are the useful paths.
- GPU clocks/governor on `bc250`: governor does not see GPU load (`load 0.00 status -5`) and clocks
  can drop; forcing `min=2000` took measured compute from 6200 to 10912 GFLOPS. SMU-OC venv fix:
  Python 3.14 -> 3.12 symlink; `busy-flag` + `min=2000`; r3 persistent and
  `/usr/local/bin/bc250-r3-gpu-ready.py` + init.d service. CPU boost on `.105` was measured
  1396 vs 3194 MHz and may not hold; check per board. Do not interpolate clocks/voltages.
- `/etc/drirc` on both hosts contains `radv_enable_unified_heap_on_apu value="false"`.
  HOST_CACHED memory types are present (3 types). This fixes the old uncached logits readback.
- Do not enable `LLAMA_ARG_OVERRIDE_TENSOR` for Qwen4/Muse; it is only relevant to tied Gemma 4
  embeddings (issue #32743).
- Network between boards is 1 GbE in current setup. A 2.5GbE USB NIC (~$15-20) is the best
  hardware-per-dollar RPC upgrade; 4claps cluster uses a dedicated 2.5GbE link.

### Remote operations gotchas

- Remote zsh has NOMATCH: `ls /tmp/*.log` can fail the whole command if no match. Avoid globs or
  use `ls ... 2>/dev/null || true`.
- Broad `pkill -f "ggml-rpc-server..."` over ssh can match and kill the ssh shell itself (exit
  255). Kill by PID, or use precise `kill` and `ps -ef | grep ... | grep -v grep`.
- BusyBox `ps` has no `-C`, no `-p`, no `-o ... -p`; use `ps -ef`.
- `stat -c "%n %y"` works; GNU `ls --time-style` does not.
- No gdb/lldb/strace/valgrind/journalctl; no passwordless sudo.
- `kill $(pgrep -f ...)` may return 255 over ssh; chain robustly.
- After rebuilding, `stat build/bin/llama-server` may transiently fail mid-build.
- Do not leave test servers running; user may run their own server on `.104:8080`.

---

## 3. Repository layout and exported patches

Current fork is fresh upstream `ddf699022` + applied patches + exported `patches/0001..0023`.
`patches/README.md` is the source of truth. Apply patches to a clean checkout with:

```sh
git am /path/to/llama250.cpp/patches/00*.patch
```

(Old docs said `000*.patch`; that misses 0010+. Corrected to `00*.patch`.)

| Patch | Files | Purpose / measured effect |
|---|---|---|
| `0001-rpc-fix-async-graph-lifetime-and-internal-op.patch` | `ggml-rpc.cpp` | Fixes RPC tensor-split UAF crash; keeps cached/uncached graph metadata and pairwise allreduce contexts alive until backend sync. Also serializes internal op ids (`ggml_internal_top_k_rows`). Verified crashing before, clean after. |
| `0002-vulkan-split-K-for-skinny-partial-N-matmuls.patch` | `ggml-vulkan.cpp` | Split-K once for skinny partial-N matmuls when tile count does not cover shader cores on RDNA1/non-coopmat. Measured `m=260 n=512 k=8192`: 645 -> 420 us (-35%). |
| `0003-common-warm-up-full-ubatch-with-varied-tokens.patch` | `common/common.cpp` | Warm up a full physical ubatch with varied tokens instead of one repeated token. First request pp 515 -> 684 t/s (+33%) by compiling pipelines/touching all MoE experts/PLE rows. |
| `0004-llama-independent-device-sequence-state-snapshots.patch` | `llama.h`, `llama-context.*`, `common.*` | Independent per-sequence device state snapshots, ordered metadata/tensor chunk storage, D2H materialization, thread-safe checkpoint payload helpers. |
| `0005-server-device-prompt-checkpoints-async-eviction.patch` | `arg.cpp`, `common.*`, `server-context.cpp`, `server-slot-sched.h` | Adds `--cache-ckpt-device`, `-cvram`; keeps prompt checkpoints in Vulkan/RPC device memory up to total budget; oldest checkpoints evicted to host by background thread in 1 MiB slices. 73 MiB checkpoint ~37 ms vs ~0.7 s. |
| `0006/0007/0008` SWA cache patches | KV cache/model/server files | Upstream PR #35154: `--cache-type-k-swa` / `--cache-type-v-swa`; SWA-aware cache types; DeepSeek V4.1 support; tests/docs. |
| `0009-vulkan-enable-scalar-FA-shmem-staging-on-AMD-RDNA-UMA.patch` | `ggml-vulkan.cpp` | Scalar FA K/V shmem staging on AMD RDNA **UMA** (`device->uma`), based on PR #28507/issue #25207. PR reference: +12.3% / +33.7% / +50.0% pp on gemma-4-26B-A4B at d0/d4096/d8192 on BC-250. Gate narrowed to UMA because broad PR crashed discrete RDNA2 in test-backend-ops. Verified `hsk=256` 261/261. |
| `0010-vulkan-skip-dequant-cache-on-AMD-RDNA1.patch` | `ggml-vulkan.cpp` | Skip `dequant_cache` whole-cache F16 conversion on `AMD_RDNA1` scalar FA. Fixes issue #34753: Qwen4 pp +4.1% / +7.3% / +9.4% at 16k/64k/128k, tg 128k +2.5%, +~300 MiB available RAM. |
| `0011-rpc-age-out-cached-server-graphs.patch` | `ggml-rpc.h`, `ggml-rpc.cpp`, `tests/test-rpc-multi-server.cpp` | Fixes server-side graph-cache RSS growth (issue #34917). Per-device graph command seq + `last_used` on **both** client and server; `GRAPH_CACHE_MAX_AGE = 1024` commands; `GRAPH_RETIRE_MAX = 64` retired graphs kept alive until sync; oldest-first eviction at `GRAPH_CACHE_MAX = 1024`. RPC minor version bumped to 1 with exact minor check so mixed binaries fail explicitly. |
| `0012-vulkan-faster-get-rows-for-short-rows.patch` | `ggml-vulkan-types.h`, `ggml-vulkan.cpp`, `get_rows*.comp`, `vulkan-shaders-gen.cpp`, `tests/test-backend-ops/other.cpp` | Upstream PR #34419: 32x16 workgroup + vec4 load path for short `GET_ROWS`. `test-backend-ops -o GET_ROWS` 273/273. |
| `0013-vulkan-fix-get-rows-shader-recipe-types.patch` | `ggml-vulkan.cpp` | Follow-up to #34419: correct recipe type dispatch. |
| `0014-vulkan-write-unpinned-async-uploads-directly-into-host-visible-buffers.patch` | `ggml-vulkan.cpp` | Upstream PR #34454: unpinned async host uploads write directly to host-visible/UMA buffers instead of staging through a GPU copy. Build/load smoke-tested; no isolated pp gain measured on BC-250. |
| `0015-llama-use-MADV_POPULATE_READ-on-Linux-to-improve-TTFT.patch` | `llama-mmap.*`, `llama-model.cpp`, `llama-moe-cache.cpp`, `tests/test-llama-mmap.cpp` | Upstream PR #34869: `MADV_POPULATE_READ` for lazy mmap. `test-llama-mmap` 7 tests / 493 assertions pass (populate subtest skipped on tmpfs). Qwen4 startup ~54-58 s. |
| `0016-vulkan-use-density-gate-for-MUL_MAT_VEC_ID-path.patch` | `ggml-vulkan-common.h`, `ggml-vulkan.cpp` | Upstream PR #27332: keep `MUL_MAT_ID` on MMV while token-expert density is low. `test-backend-ops -o MUL_MAT_ID` 1749/1749 pass; Qwen4 pp not isolated. |
| `0017-vulkan-fix-density-gate-call-in-codegen.patch` | `ggml-vulkan-codegen.cpp` | Follow-up to #27332: pass context and use the same gate in epilogue planning. |
| `0018-qwen4exp-cache-hot-PLE-rows-in-RAM-and-upload-dequantized-embeddings.patch` | `models.h`, `qwen4exp.cpp` | Upstream PR #33976 ported to current base: host-dequantize PLE rows, 4-way hot-row cache (68 MiB for Q8_0), direct F32 upload; `LLAMA_QWEN4_PLE_CACHE=0` off. Measured **neutral** on BC-250: 64k pp 475.4 vs 476.1, 128k (93k prompt) 532.4 vs 535.1, tg within noise. |
| `0019-speculative-adapt-DFlash-draft-length-to-recent-acceptance.patch` | `common/speculative.cpp` | Issue #34109: per-sequence EMA of accepted draft tokens sizes the next DFlash block, clamped to n_min..n_max; `LLAMA_DFLASH_ADAPTIVE=0` off. Greedy n15 128 tok: tg 11.44 vs 6.17, drafts 130 vs 886, accepted 53 vs 64, identical output head. Mixed on n7: reason 16.16 vs 20.45, code 23.75 vs 14.84. |
| `0020-speculative-expose-DFlash-adaptive-EMA-parameters.patch` | `common/speculative.cpp` | Expose `LLAMA_DFLASH_EMA_ALPHA` (default 0.30) and `LLAMA_DFLASH_ALLOWANCE` (default 0.50) for adaptive DFlash; defaults preserve behavior. Measured alpha 0.5/allowance 0.5 ~neutral; allowance 1.0 helps code (+11%) but hurts prose (-7-9%) and is opt-in only. |
| `0021-speculative-use-uniform-DFlash-draft-block-length.patch` | `common/speculative.cpp` | Fix crash with two parallel generating slots (`dflash2.cpp:67` `GGML_ASSERT(n_tokens % n_blocks == 0)`): adaptive DFlash draft lengths stay per-sequence, but a combined draft batch must use one uniform block size. Uses the shortest active `n_draft_next` for the round and records actual `n_draft_last`; covers base DFlash, DSpark, and DFlash2. Verified with the user Q5+LoRA+DFlash2 `-np 2` two-stream test and clean `git am` 0001-0021. |

Important: `0010` and `0011` are already committed and pushed. `0011` changes the RPC protocol
minor version: an old `ggml-rpc-server` against a new client (or vice versa) must not be mixed.
Both hosts have the rebuilt binaries.

Verification workflow used for patches:

```sh
# clean replay in a temporary worktree
cd /home/nik/Documents/llama250.cpp
git worktree add --detach /tmp/opencode/llama-verify-p0p1 8f3abefc738d5bd2a69160ec861281716094ece5
cd /tmp/opencode/llama-verify-p0p1
git am /home/nik/Documents/llama250.cpp/patches/00*.patch
diff -qr --exclude=.git --exclude=build --exclude=patches . /home/nik/Documents/llama250.cpp
```

For applying to hosts, use bundle:

```sh
cd /home/nik/Documents/llama250.cpp
git bundle create /tmp/opencode/llama250.bundle <old-head>..master
scp /tmp/opencode/llama250.bundle nik@192.168.1.104:/tmp/
scp /tmp/opencode/llama250.bundle nik@192.168.1.105:/tmp/
for h in 192.168.1.104 192.168.1.105; do
  ssh nik@$h 'cd ~/llama250.cpp && git fetch /tmp/llama250.bundle master && git reset --hard FETCH_HEAD'
done
# then rebuild both:
ssh nik@192.168.1.104 'cd ~/llama250.cpp && cmake --build build -j8'
ssh nik@192.168.1.105 'cd ~/llama250.cpp && cmake --build build -j8'
```

Build dependencies on Alpine: `cmake ninja gcc g++ vulkan-headers spirv-headers glslang-dev
libdrm-dev wayland-dev python3 mako`; config has Vulkan + RPC, Release.

---

## 4. Models, architecture facts and workload settings

### Qwen4-35B-A3B (`qwen4exp`)

- 41 layers, 256 experts / 8 used, `embedding_length=2048`, PLE 128, heads 16 / KV 2,
  key/value length 256, indexer 4 heads/top_k 2048, `hyper_connection.count=4 / low_rank=256`,
  `nextn_predict_layers=1` (MTP).
- PLE `GET_ROWS` on host was measured at ~83.6 ms/block in the old 400k profile; PLE must stay on
  CPU. Q8_0 PLE is speed-neutral and better quality.
- QSA: `build_qsa_sel` `src/models/qwen4exp.cpp:986`; `sel_group` :845;
  `n_sel_rows = n_group*GGML_PAD(n_sel,256)`; `build_attn_mha(q,k,v,sel,sel_rows,...)` :1267.
  `sel_group=1` is **broken** (garbage at 64k) and stays 8.
- QSA `get_rows` shapes are many short rows (e.g. f16 8256 x 128) — candidate for the `get_rows`
  short-row Vulkan optimization (#34419).
- HC matmul shape `m = 256 + 4 = 260`, `k = 8192`, `n = tokens` — split-K patch 0002 targets
  this shape.
- Current model files on `.104` (not a directory; split GGUF files):
  - `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` 14.6 G
  - `Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf` 18.6 G
  - `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` 14.5 G
  - `Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf` 15.5 G
  - `Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf` 19.5 G
  - also `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf`, `Ripple-65B-Preview-AD-IQ3_XXS.gguf`,
    `Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf`, `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`,
    `Qwen3.8-27B-UD-Q4_K_XL.gguf`, `Qwen3-VL-8B-Instruct-Q8_0.gguf`,
    `embeddinggemma-2-Q8_0.gguf`, dirs `dflash/`, `lora/`, `mmproj/`.
- There is **no** `~/models/Qwen4-35B-A3B-GSQ-RCO/` directory; only split files.
- Qwen4 recommended production bench flags at long context: `-ts 600,400` (RPC split),
  `-ub 512`, `-ctk q8_0 -ctv q8_0`, `-fa on`, `-np 2`, `-kvu`, `-ctxcp 8`,
  `--cache-ckpt-device -cvram 1536` recommended for 400k, `-cms 8192`, `-cram` capped lower
  (see memory hygiene), MTP `--spec-draft-n-max 3` (user preference; 5 also tested).
- Qwen4 MTP with `n_max 3` keeps verify batch <= 4-6, below the Vulkan 8-token cliff. If ever
  using DFlash/n_max > 7 on Qwen4, revisit dense/MoE batch 9-20 cliff and density gate.

### Muse-Glimmer-1.5-30B (`muse-glimmer`)

- Dense 30B, 52 layers, embd 6656, FFN 19968, 32 heads / 2 KV heads, head k/v 128,
  context_length 1048576, rope base 500000, final logit softcapping 20.0, logit_scale 0.196,
  vocab 202048, 731 tensors, 14.6 GiB GGUF. SWA 2048 standard every 4th layer (13 global /
  39 SWA). Per-layer `blk.N` 259.70 MiB; `token_embd` = `output` 721.42 MiB.
- **Official sampling: `temperature=1.0`, `top_p=0.95`, `top_k=64`, `min_p=0.0`** — do not
  change for official quality.
- Draft model `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` (2.8 GiB): `block_size=16`,
  `mask_token_id=201818`, `n_extract=5`, 6 layers (4 repeating), per-layer 495.78 MiB,
  `fc` 224.45 MiB, selectors 52.41 MiB each. Official draft quants: BF16, Q8_0, Q4_0;
  Q4_K_M is not official. User moved to Q8_0 draft; good.
- DFlash source: `src/models/dflash2.cpp`; driver `common_speculative_impl_draft_dflash` in
  `common/speculative.cpp:985`. `LLAMA_DFLASH_DEV=0` forces host copies for DFlash target
  features (`use_dev_features` at `common/speculative.cpp:1151`, log at :1165).
- With `-ts 530,470` + Q8 draft: pp 145.9 / tg 27.2; no-spec 170.2 pp / 27.2 tg;
  single-node all-53-GPU no draft 181.0 pp; layer0 on CPU gives 37.0 pp (bad placement).
  Recommended: **`-ts 470,530 -devd Vulkan0` + `LLAMA_DFLASH_DEV=0` -> 163.8 pp / 32.6 tg**
  (vs baseline 145.9 / 27.2). Current last user launch used `-ts 550,450`; switch if still so.
- Auto-fit pitfall: auto-fit cannot measure the draft model and may leave layer 0 on CPU
  (`CPU_Mapped = 981.12 MiB`, pp 37.0) instead of healthy `721.42 MiB`, offloaded 53/53 layers.
  Keep `-fit off` and verify logs.
- Muse reasoning: default `reasoning_effort` is `xhigh` -> template emits `Reasoning strength: 512`.
  Levels: `low` -> 8, `medium` -> 32, `high` -> 256, `xhigh` -> 512. `minimal`/`max` return
  HTTP 400. `none`/`off` are not forwarded to template and fall back to default 512 (cannot
  disable reasoning without PR #35191). For tasks not needing deep reasoning, low/medium cuts
  generated reasoning tokens (fewer tokens -> lower wall time; not a kernel speedup).
- Reasoning-phase low tg (7.1-7.4 t/s) after removing `--spec-draft-p-min`: DFlash2 always
  drafts the full block (up to `n_max 15`); reasoning acceptance is low, so target verifies
  ~16 tokens and gains little. Mitigations: restore `--spec-draft-p-min 0.5` (try 0.4/0.5/0.6)
  and/or `--spec-draft-n-max 7` or `3`. This is the next immediate Muse tuning item.
- Muse currently recommended flags: Q8 draft, `-ngld 99`, `-devd Vulkan0`, `--lazy-mode on`,
  `-fit off`, `-lm mmap`, RPC to `.105:50052`, `-sm layer`, `-ts 470,530`, `-t 8 -tb 8`,
  `--poll 50`, `-b 4096`, `-ub 512`, `-ctk q8_0 -ctv q8_0`, `--cache-type-k-swa f16
  --cache-type-v-swa f16`, `-fa on`, `-c 256000`, `-np 2`, `-kvu -ctxcp 16`, `-cms 8192`,
  `--cache-prompt`, `--cache-ckpt-device -cvram 512` (increase if needed), `--jinja`,
  `--reasoning-format auto`, official sampling, `--host 0.0.0.0 --port 8080`, mmproj etc.
  Env: `GGML_VK_ALLOW_SYSMEM_FALLBACK=0 LLAMA_DFLASH_DEV=0 GGML_VK_MAX_NODES_PER_SUBMIT=500`.
- Current user launch had `-cram 8192`; on 16 GiB UMA this is risky for long sessions. Prefer
  `--cache-ram 1024` (or 2048) and optionally `--no-cache-idle-slots`, unless prompt-cache hit
  rate is proven critical.

---

## 5. Ranked master plan — current status and next work

Ranking is by expected impact on the actual Qwen4 400k / Muse workloads, not by novelty.
P0 items are done. Items 1-12 are the remaining ranked opportunities.

### P0 — DONE (2026-12-19)

1. **`dequant_cache` RDNA1 guard** (`06914f828`, patch 0010). Already inside the current binary
   because upstream #34421 is in base `8f3abefc7`. Exclude `AMD_RDNA1` from whole-cache F16
   conversion. Expected from issue #34753: Qwen4 pp +4.1/+7.3/+9.4% at 16/64/128k, tg +2.5% at
   128k, and less `prealloc_x` / ~300 MiB more available RAM. **Not yet end-to-end re-measured
   on our host after applying** — next time a Qwen4 server is started, A/B or at least record
   16/64/128k pp and RSS.
2. **RPC graph-cache age eviction** (`3a3fa4c98`, patch 0011). Issue #34917: worker RSS grew
   ~40 MiB/min on Qwen4 131k and OOMed in 20-30 min. New behavior: seq + last_used on both
   sides, age 1024 graph commands, retired graphs held until sync (batch 64), oldest-first cap,
   RPC minor 1 exact-match. `test-rpc-multi-server` passed including 1100-command idle reuse.
   **Not yet RSS-profiled on a live long Qwen4 request**; verify worker RSS over 10-15 min.

### P1 — immediate high-value work (next 1-3 sessions)

#### 1. Muse DFlash: keep verify batch <= 8, restore p_min

**Why:** Vulkan has a dense decode cliff at 9-20 rows (issue #34078: 7900XTX 8 rows 555 t/s,
9 rows 293 t/s, 16 rows 465 t/s). `mul_mat_vec_max_cols = 8` in
`ggml/src/ggml-vulkan/ggml-vulkan-types.h:408`; above 8 rows dense `mul_mat` leaves MMV for
tiled path, which is slower for small batches. Muse DFlash `n_max 15` verifies 16 rows; `n_max 7`
verifies 8 rows; `n_max 3` verifies 4 rows.

**DONE (2026-12-20): measured on the live Muse Q4_K_XL + Q4_K_M draft, 384-token chat,
temp 1, adaptive on unless noted, `-ts 450,550`, `LLAMA_DFLASH_DEV=1`:**

| n_max / p_min | text tg | code tg | reason tg |
|---|---:|---:|---:|
| 7 / 0.5 (user baseline) | 16.09 | 20.86 | 21.51 |
| 7 / 0.5, adaptive off | 13.82 | 18.65 | 20.42 |
| 7 / 0.3 | 17.42 | 21.07 | 22.45 |
| 7 / 0.1 | 17.54 | 21.67 | 22.55 |
| 5 / 0.3 | 17.97 | 21.19 | 22.45 |
| 5 / 0.1 | 18.23 | 21.94 | **23.28** |
| 3 / 0.1 | **19.21** | 21.92 | 22.91 |
| 2 / 0.0 | 19.19 | **22.04** | 22.46 |
| 15 / 0.5 | 16.19 | 19.70 | 21.00 |

- Adaptive is a real win: same n7/p0.5 goes 13.82/18.65/20.42 -> 16.09/20.86/21.51.
- `p_min 0.1` and `n_max 3..5` beat the user's n7/p0.5 by **+10..19%** text and
  **+5..8%** code/reason.
- `-ts 400,600` and `500,500` were worse than `450,550` (n5/p0.3: 17.84/21.18/22.02 and
  17.56/20.97/21.84).
- `LLAMA_DFLASH_DEV=0` was identical to `1` with adaptive off (13.85 vs 13.82 text); keep `1`.
- With `chat_template_kwargs.reasoning_effort=low`, code reached **24.66 tg** (n3/p0.1) and
  text **20.73**, versus ~22-23 code with default xhigh.
- No-spec control: text/code/reason **19.8-20.0 tg**. Spec is better for code/reason, roughly
  neutral for prose; keep spec for coding, consider no-spec only for prose.

**Recommendation:** `--spec-draft-n-max 3 --spec-draft-p-min 0.1`, adaptive on, `-ts 430,570`,
`-b 4096 -ub 512`, `LLAMA_DFLASH_DEV=1`; use `reasoning_effort=low` for code requests. This
config is currently running on `.104:8080`.

**PP follow-up (2026-12-20):** measured pp at 2.75k and 10.55k prompt tokens, max 48 output,
low effort, same n3/p0.1:

| config | pp 2.75k | pp 10.55k |
|---|---:|---:|
| `-b 4096 -ub 512 -ts 450,550` | 188.96 | 216.15 |
| `-b 4096 -ub 1024 -ts 450,550` | 153.36 | 184.83 |
| `-b 8192 -ub 1024 -ts 450,550` | 151.91 | 193.59 |
| `-b 8192 -ub 512 -ts 450,550` | 189.02 | 222.02 |
| `-b 4096 -ub 512 -ts 470,530` | 185.82 | 213.50 |
| `-b 4096 -ub 512 -ts 430,570` | 188.94 | **225.34** |
| `-b 8192 -ub 512 -ts 430,570` | 185.23 | **229.79** |
| `-b 8192 -ub 512 -ts 470,530` | 186.71 | 220.17 |

`-ub 1024` is clearly worse on this 1GbE layer split. `-ts 430,570` is best; `-b 8192` adds
only ~2% over `-b 4096` at 10k but ~800 MiB extra RAM (after 65k prompt: only 1005 MiB
available vs 1974 MiB at `-b 4096`). For 256k production keep `-b 4096`; b8192 reached 210 pp
at 65k and stayed healthy, but tight. `-ub 1024` not used.

**Real-prompt A/B n3 vs n5** (mean of 2 seeds, 512 output, low effort except reason xhigh,
b8192/430): code_lru 24.62 vs 24.49, code_ts 22.76 vs 22.88, text_cap 21.56 vs 21.36,
reason 22.98 vs 23.11 — a tie within noise. Keep `n_max 3` (fewer draft tokens, lower overhead).

**Full-disable-on-low-acceptance heuristic: tested and reverted (negative).** An env-gated
`LLAMA_DFLASH_ADAPTIVE_OFF` fraction was added to stop drafting when `acc_ema < ratio*n_max`
and skip the block in base/DFlash2/DSpark `draft()`. At 0.60/0.55 it triggered after the first
weak round and disabled even code (code tg 19.7-20.1 vs 24.9 with spec) because it never
re-enabled. No-spec control on the same four real prompts is 19.95 tg across the board, while
speculative is 21.1-24.9 — i.e. DFlash is not neutral on these prompts, so full disable would
lose. Code reverted; no patch 0020. Do not add an acceptance threshold without a safe
re-enable/cache-catchup design.

**Original action list (for reference):**

- `--spec-draft-n-max 7 --spec-draft-p-min 0.5`
- `--spec-draft-n-max 3 --spec-draft-p-min 0.5`
- `--spec-draft-n-max 7 --spec-draft-p-min 0.0`
- `--spec-draft-n-max 15 --spec-draft-p-min 0.5`

Record acceptance (`accepted/drafted`), reasoning tokens, tg. Reference from #34109 on
Qwen4: no-spec 57.7 t/s; `n_max 7` prose 45.1; `n_max 3` prose 63.8; `n_max 7 + p_min 0.6`
prose 60.6; code stays ~80-84. Do not blindly set 16; optional later code experiment:
raise dense `mul_mat_vec_max_cols` only to 10/12 (RDNA3.5 optimum was 12, 16 regressed at B16),
test on gfx1013 before committing. This is not a ready patch.

#### 2. Density gate for `MUL_MAT_ID` — PR #27332 — **DONE (patches 0016/0017)**

**Why:** fixed `ids->ne[1] <= 8` cutoff evicts MMV too early on 256-expert/top-8 Qwen4;
for batch 9-64, token-expert overlap is still low. PR measured on **BC-250 gfx1013**:
B=9 **+36%**, B=16 **+27%**, B=64 **+21%**, B<=8 neutral, pp512 neutral (303-304 t/s),
`test-backend-ops -o MUL_MAT_ID` 872/872.

**Status:** applied in patches 0016/0017; `test-backend-ops -b Vulkan0 -o MUL_MAT_ID`
1749/1749 pass. Qwen4 pp was not isolated from the other new patches.

**Action:** apply 9-line gate in `ggml_vk_use_mul_mat_vec_id`:
`n_tokens = ids->ne[1]`, `n_expert_used = ids->ne[0]`, `n_expert = src0->ne[2]`;
return false if `n_tokens > 64` or `n_tokens * n_expert_used > 2 * n_expert`; keep type filter.
Affects Qwen4 MoE only, **not Muse dense**. Useful when Qwen4 runs DFlash or multi-slot batches
with >8 rows. Verify `test-backend-ops -b Vulkan0 -o MUL_MAT_ID`, export patch 0012, rebuild
both hosts (Vulkan code executes on both local and RPC peer).

#### 3. Qwen4 PLE hot-row cache — PR #33976 — **DONE (patch 0018), NEUTRAL**

**Why:** Qwen4 `qwen4exp` PLE is lazy-mmap CPU; old profile showed `GET_ROWS` 83.6 ms/block.
PR caches hot quantized PLE rows in RAM (4-way set-associative, 524,288 rows, 36 MiB for IQ4_NL),
dequantizes rows on host, uploads `ple_embd` directly as F32 graph input, removes graph split on
`ggml_get_rows` and per-step vector allocations. `LLAMA_QWEN4_PLE_CACHE=0` disables.

Reference (Windows/CUDA, Qwen4 Q3_K_XL): pp 13.2 -> 17.4 t/s (+32%), tg 20.5 -> 23.5 t/s
(+15%), greedy output identical. Needs port/test on Vulkan/BC-250; likely good because PLE is
CPU/lazy, but cache only helps repeated n-grams. Add env off switch, verify greedy parity.

#### 4. Vulkan `get_rows` short rows — PR #34419 — **DONE (patches 0012/0013)**

**Why:** QSA has many short `get_rows` rows. PR adds 32x16 workgroup shape and vec4 path for
f16/f32. Reference 4070: `8256x128` 26.97 -> 9.58 -> **5.05 us**; Qwen4 5090 tg 32k +1.4%,
131k +5.7%. On BC-250 old `GET_ROWS` was 83.6 ms/block, so relative gain may be larger.
Pure Vulkan shader. Applied in patches 0012/0013; `test-backend-ops -o GET_ROWS` 273/273.
No isolated Qwen4 tg A/B was run; the expected 131k gain remains unconfirmed on BC-250.

#### 5. Adaptive DFlash draft length — issue #34109 — **DONE (patch 0019)**

**Why:** DFlash-family always drafts `n_max`; when acceptance is low, the verify batch costs
more than it returns. Issue proposes EMA of accepted count per sequence in `common/speculative.cpp`
(`accept()` is currently no-op for this family), sizing next block = EMA + allowance clamped to
`n_min..n_max`, reset at `begin()`, opt-out via `LLAMA_DFLASH_ADAPTIVE=0`.

Reference (M5 Pro, Qwen4 Q4_K_M, greedy): code 83.5 (same), prose 45.1 -> **62.4**, story
43.3 -> **53.0**; `n_max 7` alone prose 45.1, `n_max 3` 63.8. This is the proper code fix for
Muse reasoning slowness, after trying flags 1. Not merged; test multi-slot and acceptance.
Previous adaptive MTP v1-v3 was reverted; DFlash adaptive is a different family.

**Measured on BC-250 Muse (patches applied, official sampling unless noted):**
- greedy 128 tokens, `n_max 15`: adaptive **11.44 tg** vs fixed **6.17 tg**; drafts 130 vs 886,
  accepted 53 vs 64, identical output head. This is the strongest result.
- deterministic chat `temperature=0`, 128 tokens, `n_max 15`: reason 13.82 vs 13.44, code
  15.38 vs 12.46 (adaptive better).
- deterministic chat, `n_max 7`: reason 16.16 vs **20.45** (adaptive worse), code **23.75** vs
  14.84 (adaptive better). Use `n_max 15` + adaptive for the production Muse recipe; do not
  assume `n_max 7` + adaptive is universally better.
- stochastic official sampling gave 13.29 vs 15.59 on one reason run and 15.04 vs 14.45 on
  code; variance is high because accepted content changes. Judge with greedy/deterministic runs.

### P2 — medium / conditional

#### 6. Direct async upload to host-visible buffers — PR #34454 — **DONE (patch 0014)**

Qwen4 pp **+34-35%** on 7900XTX with all experts CPU (`-ncmoe 99`) when copying unpinned host
RAM directly into host-visible/UMA buffers. BC-250 is UMA with host-visible buffers, but our
Qwen4 experts are on GPU/RPC, not CPU; PLE/token uploads may benefit. Test with Qwen4 pp and
Muse; don't promise +30% on BC-250. Applied in patch 0014; both hosts build and load models. No
isolated Qwen4/Muse A/B was run, so treat the gain as unconfirmed on BC-250.

#### 7. `-bs` / `--backend-sampling` — **TESTED, NEGATIVE**

Issue #34857 showed on broken uncached UMA: logits read 19.45 ms of 24.33 ms/token at 26 MB/s;
`-bs` gave Vulkan 185.8 vs 38.4 t/s. On our hosts `/etc/drirc` already fixes uncached heap, so
the 4x issue is gone; remaining gain is avoiding CPU logits readback + sampler overhead, likely
single-digit %. Test on Muse without grammar/tools: `-bs --temp 1.0 --top-p 0.95 --top-k 64
--min-p 0.0`. Backend sampling is incompatible with grammar, reasoning budget, TTS, tensor split;
our layer split is fine. Compare fixed seed; stochastic CPU/backend can differ.

**Measured on Muse (n_max 15, adaptive off, official sampling, same prompt):** `-bs` on
reason tg **11.59** / pp **92.74**; off **12.50** / **105.36**. Backend sampling is a regression
on this Vulkan/BC-250 setup; do not enable it.

#### 8. Infrastructure: TTM/GTT, 2.5GbE, RPC weight cache `-c` — **CHECKED**

- **TTM/GTT** (from `4claps/bc250-llama-cluster`): validated values
  `bc250_ttm_pages_limit=3014656`, `bc250_ttm_page_pool_size=3014656` -> 11.5 GiB GTT /
  ~12 GiB Vulkan-visible vs Fedora default ~7.9 GiB. Check our actual Vulkan heap first
  (`amdgpu.gttsize=15200` custom kernel may already be larger). Do not raise limits just to fit
  a model; requires memory-pressure/load/fault qualification.
- **2.5GbE**: 4claps uses isolated 2.5GbE backend. Ministral 3 8B layer-split: prefill +55.85%,
  but tg -29.53% vs single board. Helps prefill/big models, not a tg miracle. USB 2.5GbE ~$15-20.
- **Checked on both hosts:** `ttm.pages_limit = ttm.page_pool_size = 3891200` (~14.8 GiB),
  already above the 3014656 recommendation; do not lower it. NIC is 1000 Mb/s full duplex on
  both boards, so 2.5GbE requires new hardware. `ggml-rpc-server -c` is active on `.105`.
- **`ggml-rpc-server -c`**: disk weight-hash cache. Previous docs measured ~105 s re-transfer
  without it on restart. Start peer with `-c`; cache in `~/.cache/llama.cpp/rpc` or `$LLAMA_CACHE/rpc`.
  This is separate from graph cache; RPC graph cache is fixed in patch 0011.

#### 9. Memory hygiene on 16 GiB UMA

- `--cache-ram 8192` is a maximum, not preallocation, but long sessions can let prompt cache
  compete with PLE/mmap. Prefer `--cache-ram 1024`..`2048`, optionally `--no-cache-idle-slots`.
- `--cache-ckpt-device -cvram 512` on Muse may cause evictions; 1024-1536 for 400k Qwen4.
- Check `MemAvailable`, swap, worker RSS, Vulkan heap under long load after patch 0011.

#### 10. `MADV_POPULATE_READ` — PR #34869 — **DONE (patch 0015)**

Replaces `MAP_POPULATE` with `MADV_POPULATE_READ` for lazy mmap. Report: Qwen4 35B Q8 on 24 GiB
606 s -> 165 s load; 32 GiB 147 -> 90 s; QFN Q6 230 -> 36 s. Only load/TTFT; no steady pp/tg
change. Worth applying if startup with lazy/mmap PLE is slow/swappy on 16 GiB.

#### 11. Conditional / older experiments to re-test

- **small-n split-K** (old patch 0017): +27-31% on pp16/pp32; current patch 0002 covers only
  partial-N skinny, not small-n. Mostly relevant to Muse DFlash batch16 or small batch dense;
  first test `n_max 7` to avoid batch >8 entirely.
- **MoE MMID tile tuning** (old env `GGML_VK_BC250_MMID_TUNE=1`): +7.6% MoE pp at ub512 on
  gemma4 in old branch. Current base has newer tile configs; re-test Qwen4 before keeping.
- **RPC BF16 wire** (old patch 0002): +16% pp on LFM3 cluster, greedy identical; could matter
  more for Muse hidden 6656 than Qwen4 hidden 2048, but needs rebase.
- **Dense MMV cutoff** (issue #34078 / old PR #27652): test max_cols 10/12/16 on gfx1013 for
  Muse; RDNA3.5 preferred 12, 16 regressed at B16. Do not commit without gfx1013 A/B.
- **Lazy-memory fit reporting** PR #34455/#35010: fit/props report lazy weights separately
  instead of charging host; useful for capacity diagnostics, not speed.
- **DFlash device feature check** PR #35226: fixes unnecessary 260 MiB `layer_inp_dev` copy on
  tensor-split target + single-GPU draft; user already works around with `LLAMA_DFLASH_DEV=0`.
  Low priority; would remove env workaround when ported.
- **Muse thinking-disable** PR #35191: honors `enable_thinking:false` / `reasoning_effort:none`
  and `tool_choice:none`; correctness/template, not speed.

#### 12. Low priority / not applicable now

- **Tied Gemma 4 embeddings** issue #32743: `token_embd.weight` duplicated ~650 MiB GTT;
  `--override-tensor token_embd.weight=Vulkan0` saves memory. Only Gemma 4; not Qwen4/Muse.
- **ACE compute queues** `DryhoppedIPA/bc250-gfx1013-fix`: kernel + RADV fixes enable compute
  queues; +25%/20.8% in Cyberpunk, CTS sync pass. No llama.cpp benchmark; risky kernel/Mesa
  patches; not a priority for inference.
- **40 CU unlock / core unlock**: already applied (40 CU, 8c/16t). `duggasco/bc250-40cu-unlock`
  1.61x compute; `rw-r-r-0644/bc250-core-unlock` 2 extra cores; done.
- **BF16 activations** PR #33975: CUDA-only allowlist, BC-250 has no bf16; not applicable.
- **Muse SWA cache types**: patch 0006-0008 already integrated; f16 SWA + q8_0 global works.
- **RPC graph cache live RSS**: verify after patch 0011; if memory still high, consider lowering
  `GRAPH_CACHE_MAX_AGE` to 256 on **both** sides (must rebuild both; protocol minor exact).
- **RPC weight cache** and `ggml-rpc-server -c` — do this operationally.
- **Row-split RPC** (`-sm row`): old docs mention A/B on 1GbE; no current data that it beats
  layer split; allreduce overhead likely hurts. Low priority experiment.
- **Old Qwen4 400k profile artifacts**: `/home/nik/Documents/qwen4-400k-profile/` (charts 01-06
  and raw logs). Re-run profile after accepted patches.
- **`turbo*` KV types**: old branch had TurboQuant; not in current upstream base/patches. KV is
  already q8_0, quality risk; do not chase for Qwen4 400k. PLE Q8_0 recommended.

---

## 6. Verified measurements and baseline numbers

Use these for comparing future A/Bs. All numbers are historical unless marked.

### RPC / split mode

- RPC tensor-split crash fixed by patch 0001; layer split remains preferred on 1GbE.
- RPC layer split flags: `--rpc` before `-dev`; `-ot` only backend buffer names; PLE must stay
  CPU. RPC `-ts` order: server comma `-ts 600,400`; `llama-bench` slash `-ts 600/400`.
- RPC pre-split reserve: before patch OOM-inducing 1790 MiB compute; after patch ~534 MiB.
- `-ub 128` cost ~20% pp vs larger; `-ub 512` at 400k, `-ub 1024` at 32-64k (Muse 1024 was
  worse than 512: no-spec 161.1 vs 170.2).
- RPC weight hash cache: old test showed ~105 s re-transfer without `-c`.
- RPC graph cache before patch 0011: Qwen4 IQ3_XXS 131k worker 73 -> 757 MiB over 17.3 min
  (~40 MiB/min), OOM 20-30 min; issue's patched run 73 -> 108 MiB over 10 requests/15 min.
- `GGML_VK_MAX_NODES_PER_SUBMIT=500` on both hosts; `GGML_VK_ALLOW_SYSMEM_FALLBACK=0`.

### Qwen4 / 400k history

- Split-K: `m=260 n=512 k=8192` 645 -> 420 us (-35%).
- Diverse-token full-ubatch warmup: first request pp 515 -> 684 t/s (+33%).
- Device checkpoint: 73.17 MiB save ~37 ms vs ~0.7 s host/old path; total old checkpoint
  overhead ~1.4-1.5 s/request; `-cvram` budgets device checkpoints, async oldest-first eviction.
- 400k + Q8 KV + `-np 2` + `-cvram 1024` verified; `-cvram 128` forced evictions on background
  thread and server kept serving; old profile files under `/home/nik/Documents/qwen4-400k-profile/`.
- PLE `GET_ROWS` 83.6 ms/block in old profile (strong candidate for PR #33976/#34419).
- `sel_group=1` produces garbage at 64k even without spec; stay group 8.
- Adaptive MTP v1-v3 tried and fully reverted; do not reintroduce without a new design.
- `dequant_cache` issue #34753 on same board/model: ON vs OFF 16k 526.47 -> 548.83,
  64k 461.45 -> 497.73, 128k 383.96 -> 423.84, 128k tg 59.10 -> 60.59, RAM 608/160/502 ->
  914/853/241 MiB. Patch 0010 applied.
- 2026-12-19 final Qwen4 Q3 (`-ts 600,400`, `-ub 512`, RPC `.105`, PLE cache on/off):
  16k pp 630.4/638.9; 64k pp 475.4/476.1; 93k prompt at 128k ctx pp 532.4/535.1;
  64k tg 46.7/47.5; startup 54-58 s. PLE cache is neutral; no crash, coherent output.

### Muse / DFlash history

- Baseline `-ts 530,470` + Q8 draft: pp 145.9 / tg 27.2; no-spec 170.2 pp; single-node
  all-53-GPU no draft 181.0 pp; layer0-on-CPU 37.0 pp.
- `-ts 470,530 -devd Vulkan0` + `LLAMA_DFLASH_DEV=0`: **163.8 pp / 32.6 tg**.
- `LLAMA_DFLASH_DEV=0` switches target-feature copy from device buffer (520 MiB) to host copies;
  log says `DFlash target features via host copies` vs `via device buffer`.
- Official sampling verified live via `/props` and `/apply-template`:
  `chat_template_caps.supports_reasoning_effort = true`,
  `reasoning_effort_levels = ["low","medium","high","xhigh"]`,
  `reasoning_effort_rejected = ["minimal","max"]`.
  `/apply-template` verified `low=8`, `medium=32`, `high=256`, `xhigh=512`; no parameter -> 512;
  `none`/`off` -> 512 (not forwarded); `minimal`/`max` -> HTTP 400. Works both top-level
  `reasoning_effort` and `chat_template_kwargs`.
- Live reasoning slowdown: task 144 had `n_decoded` 612 -> 1254, tg 7.1-7.4 t/s; memory/swap
  fine; root cause was low acceptance with full DFlash block after removing p_min. Restore
  `--spec-draft-p-min 0.5` or use `n_max 7/3`.
- Low-acceptance diagnosis on live server: Q4_K_M draft + p_min 0.7: temp 0 -> 48/71 67.6%,
  tg 21.27; temp 1 one run 44/100 44.0%, tg 16.65; another 100/161 62.1%, tg 21.47; repetitive
  59/59 100%, tg 46.88. Official draft quant and sampling matter.
- Muse build: 52 layers; all offloaded 53/53 expected; `CPU_Mapped` healthy 721.42 MiB; bad
  auto-fit leaves layer0/981.12 MiB -> pp 37.
- DFlash batch cliff: issue #34078; ALiBi/other details not needed; keep verify <=8.
- Adaptive DFlash (patch 0019) greedy 128 tok, n15: **11.44 tg / 130 drafts / 53 accepted**
  vs fixed **6.17 tg / 886 drafts / 64 accepted**; identical output head. Deterministic chat:
  n15 reason 13.82 vs 13.44, code 15.38 vs 12.46; n7 reason 16.16 vs 20.45, code 23.75 vs
  14.84. Use n15 + adaptive; n7 is content-dependent.
- `-bs` backend sampling on Muse n15: reason tg 11.59 / pp 92.74 vs off 12.50 / 105.36;
  regression, do not enable.

### Patch verification run (2026-12-19, patches 0001-0020)

- `test-llama-mmap` on both hosts: 7 tests / 493 assertions / 0 failures; `populate` subtest
  skipped on tmpfs. Exercises the `MADV_POPULATE_READ` path.
- `test-backend-ops -b Vulkan0 -o GET_ROWS` on `.105`: **273/273 passed**.
- `test-backend-ops -b Vulkan0 -o MUL_MAT_ID` on `.105`: **1749/1749 passed**, 3/3 backends.
- `test-rpc-multi-server` on `.105` with two `ggml-rpc-server` processes on `Vulkan0` (ports
  50352/50353): **TEST_RC=0**. Exercises graph reuse, free-buffer cache sync, cap eviction, and
  1100-command idle reuse after age expiry.
- `test-backend-ops -b Vulkan0 -o FLASH_ATTN_EXT -p "hsk=256"` on `.105`: **261/261 tests
  passed, 3/3 backends OK** (quant K/V cases included).
- Full `FLASH_ATTN_EXT` run exceeded 300 s and was killed (not a failure; target subset passed).
- Clean `git am patches/00*.patch` on `8f3abefc7` in `/tmp/opencode/llama-verify-all`:
  **AM_RC=0** for all 19 patches (new commits `ebaf84db3` etc. replayed).
- Builds on both hosts after the final commit: `cmake --build build -j8` rc=0; both at
  `fb17f400e` (code `ebaf84db3`); `.105` RPC worker restarted from the new binary with `-c`.

---

## 7. Launch recipes / quick flags

### RPC peer (.105)

```sh
cd ~/llama250.cpp
./build/bin/ggml-rpc-server -H 0.0.0.0 -p 50052 -t 6 -c
```

`-c` enables disk weight hash cache; keep it on. Expose `Vulkan0` (`-d Vulkan0`), not CPU; remote
`~/llama.cpp/build/bin/ggml-rpc-server` is old/vanilla and must not be used with new client
(protocol minor 1 mismatch is now explicit).

### Qwen4 400k (main .104)

Recommended starting point, not exact user launch:
```sh
GGML_VK_ALLOW_SYSMEM_FALLBACK=0 GGML_VK_MAX_NODES_PER_SUBMIT=500 \
./build/bin/llama-server -m ~/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --rpc 192.168.1.105:50052 -ngl 99 -sm layer -ts 600,400 -fa on \
  -c 400000 -np 2 -b 4096 -ub 512 -ctk q8_0 -ctv q8_0 \
  -kvu -ctxcp 8 -cms 8192 -cram 1024 --cache-prompt \
  --cache-ckpt-device -cvram 1536 \
  --jinja --reasoning-format auto --host 0.0.0.0 --port 8080 \
  ...
```
PLE must stay CPU with Q8_0; MTP `--spec-draft-n-max 3` (or 5). If `-cram 8192` is currently in
launch script, reduce to 1024/2048 for memory headroom; check actual need.

### Muse 256k (main .104)

```sh
GGML_VK_ALLOW_SYSMEM_FALLBACK=0 LLAMA_DFLASH_DEV=1 GGML_VK_MAX_NODES_PER_SUBMIT=500 \
./build/bin/llama-server -m ~/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  -md <draft.gguf> \
  --spec-type draft-dflash2 --spec-draft-n-max 3 --spec-draft-p-min 0.1 \
  -ngl 99 -ngld 99 --spec-draft-device Vulkan0 -fit off --lazy-mode on -lm mmap \
  --rpc 192.168.1.105:50052 -sm layer --device RPC0,Vulkan0 -ts 430,570 \
  -t 8 -tb 8 --poll 50 -b 4096 -ub 512 \
  -ctk q8_0 -ctv q8_0 --cache-type-k-swa f16 --cache-type-v-swa f16 -fa on \
  -c 256000 -np 2 -kvu -ctxcp 16 -cms 8192 -cram 1024 \
  --cache-prompt --cache-ckpt-device -cvram 512 \
  --jinja --reasoning-format auto \
  --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0 \
  --presence-penalty 0.0 --repeat-penalty 1.0 \
  --host 0.0.0.0 --port 8080 \
  --mmproj <mmproj.gguf> \
  --image-min-tokens 1024 --image-max-tokens 4096 --video-fps 2
```

Notes: `<draft.gguf>` is `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` and `<mmproj.gguf>` is
`mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`; check `~/models/`, `~/models/dflash/` and
`~/models/mmproj/` for the exact paths. If `-ts 550,450` is still in script, switch to `470,530`
and confirm `-devd Vulkan0`. `--spec-draft-n-max 3 --spec-draft-p-min 0.1` is the measured best for this setup; adaptive
DFlash is on by default. Do not change official sampling unless explicitly comparing quality.

### Useful env / diagnostics

- `GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_FREQUENCY=1` for per-op profiling.
- `GGML_RPC_DEBUG=1` on peer/client for RPC graph behavior (verbose).
- `LLAMA_QWEN4_PLE_CACHE=0` disables the ported PLE hot-row cache (patch 0018).
- `LLAMA_DFLASH_ADAPTIVE=0` disables adaptive DFlash (patch 0019).
- Server `/props` and `/apply-template` are useful to verify template/sampling/reasoning.
- `curl /health`, `/slots`, `/metrics` (if `--metrics`); collect `timings.predicted_ms`,
  `n_decoded`, acceptance counters.

---

## 8. Verification and A/B protocol

- One change at a time; ABBA or at least fixed order + sentinel run; record wall time, pp/tg,
  acceptance, memory, clocks.
- Kernel tests: `./build/bin/test-backend-ops -b Vulkan0 -o <OP>`; targeted `-p "hsk=256"` etc.
  Full FA suite can take >5 min; use targeted patterns or allow long timeout.
- RPC integration test: start two `ggml-rpc-server` on `.105` and run
  `./build/bin/test-rpc-multi-server 127.0.0.1:PORT1 127.0.0.1:PORT2`; ensure processes cleaned
  by PID.
- RPC graph cache correctness requirements:
  - client and server must agree on evicted uids at every command; both increment seq on every
    graph command including uid 0; both prune stale entries before lookup;
  - `free_buffer` clears maps on both sides; seq stays monotonic (currently not reset);
  - retired graphs must remain alive until backend sync;
  - protocol minor exact match prevents mixed builds.
- If changing `GRAPH_CACHE_MAX_AGE` or `GRAPH_CACHE_MAX` / `GRAPH_RETIRE_MAX`, update both sides
  and rebuild both hosts; run `test-rpc-multi-server` and live RSS profile.
- Quality: greedy temp 0/seed fixed comparison for patches; perplexity/KLD not available, but
  compare token IDs on prompts where possible. Never accept a patch that breaks 64k output.
- `git am` clean replay and `git diff --check` before commit; never commit unverified perf.

---

## 9. Artifact / script map

- Local repo: `/home/nik/Documents/llama250.cpp`; local temp artifacts: `/tmp/opencode/`.
- 400k profile and charts: `/home/nik/Documents/qwen4-400k-profile/` (`01_startup_memory.png`,
  `02_prefill_op_breakdown.png`, etc.).
- Old historical docs (from old 36-patch branch): `/tmp/opencode/olddocs/` — useful background,
  not current build state. Contains stale advice (int-dot, old split-K/MMID env knobs, 2.5GbE,
  old core count etc.). Treat as history only.
- Old bench/diagnostic scripts on local: `/tmp/opencode/` (`bench_32k.py`, `bench_64k*.py`,
  `bench_q3q4.py`, `ab*.py`, `analyze_profile.py`, etc.); on `.104:/tmp/`:
  `req_muse.py`, `muse_run.sh`, `muse_*.sh`, `muse_probe*.py`, `gguf_sizes.py`,
  `test_reason.py`, `test_apply_reason.py`, etc.
- Recent bundle/patch dirs: `/tmp/opencode/p0p1/`, `/tmp/opencode/llama250-p0-p1.bundle`,
  `/tmp/opencode/llama250-p0p1-docs.bundle`, `/tmp/opencode/llama-verify-p0p1/`.
- Current patch list: `patches/0001..0023`, README table; patch names canonical.
- Web research artifacts (issues/PRs saved): `/tmp/opencode/gh/` (`body-*.md`, `prbody-*.md`,
  `repos-readmes.md`, `4claps-*.md`, etc.); key links can be re-fetched with `gh`.

Key upstream issues/PRs to revisit:

- #34753 dequant_cache RDNA1 regression (fixed in patch 0010)
- #34917 RPC graph-cache RSS growth (server fix in patch 0011; live RSS verify pending)
- #27332 density gate MUL_MAT_ID (next code patch candidate)
- #34109 adaptive DFlash draft length (next longer code project)
- #33976 Qwen4 PLE cache, #34419 short get_rows, #34454 async upload
- #34869 MADV_POPULATE_READ, #34857 logits host read/`-bs`, #34078 batch 9-20 cliff
- #28507 FA shmem staging (patch 0009), #25207 original FA issue
- #35154 SWA cache types (patches 0006-0008)
- #30954 RPC tensor-split crash (patch 0001), #32634 HOST_CACHED (drirc fixed)
- #303?/old `#27332` discussion #25356; PR #27652 dense MMV override closed (per-device tuning)
- Community: `4claps/bc250-llama-cluster` (TTM, 2.5GbE, benchmark matrix),
  `DryhoppedIPA/bc250-gfx1013-fix` (compute queue; not inference priority),
  `duggasco/bc250-40cu-unlock`, `rw-r-r-0644/bc250-core-unlock`,
  `mothenjoyer69/bc250-documentation`, `elektricM/amd-bc250-docs`.

---

## 10. Dead ends / do not repeat

- Mesa int-dot patch on gfx1013: retracted, produces garbage. Keep stock Mesa `int dot: 0`.
- RPC tensor split for these workloads on 1GbE: crash fixed, but layer split is practical;
  don't chase tensor split.
- Adaptive MTP v1/v2/v3: implemented, measured, reverted. DFlash adaptive is separate; don't
  resurrect MTP adaptive without new evidence.
- `sel_group=1`: broken/un-grouped path gives garbage at 64k; keep 8.
- Forcing large/small `MUL_MAT_ID` tiles: old experiments neutral/negative; density gate is the
  selected approach.
- FA staging extensions for prefill/shallow other head dims: no gain, prefill slightly negative.
- RPC async cross-backend copy on 1GbE: neutral; only for faster interconnect.
- Import-based HOST_CACHED workaround patch (`GGML_VK_HOST_MALLOC_CACHED`): not needed; root
  cause fixed by `/etc/drirc`; old custom import approach was based on a custom kernel config
  missing HOST_CACHED heaps and was abandoned.
- `GGML_VK_FA_QUANT_STAGING=1` old optional path: neutral at tested depths; not in current lean
  patch series.
- BF16 activations (`--act-type bf16` upstream PR #33975): CUDA/no-bf16 hardware, not now.
- `--override-tensor token_embd.weight=Vulkan0` for Qwen4/Muse: only tied-Gemma issue.
- Full-disable DFlash on low acceptance (adaptive off_ratio): tested, triggered too early and
  cannot safely re-enable draft KV; spec beats no-spec on real prompts. Reverted.
- Q8_0 draft (2.8 GiB) vs Q4_K_M: acceptance not higher and code tg 22.5 vs 24.9; not worth the
  +1 GiB. Draft KV q8_0: identical tg/acceptance. `-np 1`: identical tg, only +115 MiB.
- `draft-dflash` equals `draft-dflash2` on this model; `draft-dspark`/`draft-lilicorr` load but
  produce no drafts (missing markov/scorer metadata) and fall back to ~19.8 tg.
- Auto high-allowance from acceptance rate (rate_ema threshold) hurt prose; do not default it.
- `-bs` / backend sampling on Muse/BC-250: measured slower (11.59 vs 12.50 tg, 92.74 vs
  105.36 pp); do not enable.
- Qwen4 PLE hot-row cache (#33976) on BC-250: neutral at 64k/128k; do not claim a win.
- Adaptive DFlash with `n_max 7` is content-dependent (code +60%, reason -21%); use `n_max 15`
  + adaptive or judge per workload.
- Raising TTM limits: current `pages_limit` / `page_pool_size` = 3891200 (~14.8 GiB), already
  above the community 3014656 value; do not lower it.
- `GGML_VK_DISABLE_COOPMAT=1`? Not needed on gfx1013 (no coopmat); don't add unnecessary env.
- Full FA test with 300s timeout — it takes longer; use targeted `-p` or long timeout, don't
  conclude failure from timeout.
- Don't restart test servers and leave them running; user's own server may use 8080.

---

## 11. Session log

### 2026-12-19 — P0 dequant guard + RPC graph cache

- Read old docs / issue research; identified that current fork base `8f3abefc7` already includes
  upstream #34421 `dequant_cache`, so issue #34753 regression is live in current binaries.
- Applied one-line RDNA1 guard in `ggml-vulkan.cpp`; exported patch 0010; commit `06914f828`.
- Implemented RPC graph cache age eviction on both client and server; added retire queue and
  oldest-first cap fallback; bumped RPC minor to 1 with exact minor check; added age-eviction
  test to `tests/test-rpc-multi-server.cpp`; commit `3a3fa4c98` (amended to include test).
- Exported patch 0011; updated `patches/README.md` rows 0010/0011 and fixed `git am` glob to
  `patches/00*.patch`; docs commit `83f646bb3`.
- Verified clean `git am` on upstream `8f3abefc7`; built both hosts; ran RPC multi-server test
  (rc 0) and targeted FA 261/261; pushed `fork/master`; hosts reset to `83f646bb3`.
- No servers left running. Not yet measured live Qwen4 pp/tg or worker RSS after fixes.

### 2026-12-20 — Muse DFlash config sweep on the user's live setup

- Stopped the user's `.104:8080` Muse server and ran a controlled matrix on port 18085 with the
  same model/draft/256k/RPC layout: n_max 2/3/4/5/6/7/8/15, p_min 0.0/0.1/0.2/0.3/0.4/0.5/0.7,
  adaptive on/off, `-ts 400,600` / `450,550` / `500,500`, `LLAMA_DFLASH_DEV=1/0`.
- Adaptive on vs off (n7/p0.5): text 16.09 vs 13.82, code 20.86 vs 18.65, reason 21.51 vs 20.42.
- Best balanced: **n3/p0.1** text 19.21, code 21.92, reason 22.91; **n5/p0.1** text 18.23,
  code 21.94, reason 23.28; **n2/p0.0** text 19.19, code 22.04, reason 22.46.
- `reasoning_effort=low` on code: 24.66 tg (n3/p0.1) vs ~22 with default xhigh. No-spec control
  is 19.8-20.0 tg across text/code/reason.
- Restored `.104:8080` with n3/p0.1, adaptive on, `-ts 450,550`, `LLAMA_DFLASH_DEV=1`; server is
  running. `.105` RPC worker unchanged.
- No code changes this round; recommendation is flags + `reasoning_effort=low` for code.

### 2026-12-20 — Muse 64k/240k profile, RPC traffic, adaptive env, variants

- Clean 65k prefill: pp 201.3, wall 326 s; `.105` RPC counters: rx 6.75 GB, tx 5.26 GB,
  rx avg 20.7 MB/s, peak 86.6 MB/s (p95 68.5), tx peak 41.2 MB/s. Peak ~693 Mbps on 1GbE.
- Clean 240k prefill: prompt 239,353 tokens, pp 133.9, tg 12.0, wall 1789 s, 1.4 GiB
  available after; `.105` rx 68.57 GB / tx 19.45 GB, rx avg 38.2 MB/s, **peak 123.0 MB/s,
  p95 122.9 MB/s** -> 1GbE line rate saturated during long prefill. 2.5GbE is justified for
  256k (pp gain plausible ~10-20%); at 64k there is still headroom.
- Per-op profile at 64k (local Vulkan, `GGML_VK_PERF_LOGGER=1`; logger serializes so pp
  dropped to 125, use only op shares): local op total 235.5 s: `MUL_MAT` 192.5 s (81.7%),
  `FLASH_ATTN` 38.3 s (16.3%), `RMS_NORM` 2.1 s, `GLU` 1.2 s. Top matmuls:
  `m=19968 n=512 k=6656` 92.9 s, `m=6656 n=512 k=19968` 53.3 s, `m=4096 n=512 k=6656`
  20.6 s. Attention shares rise with depth (240k pp drops to 134 due to long-context FA).
- Adaptive env A/B (n3/p0.1, 384 tok): baseline a0.3/allow0.5 sea/cap/code/reason =
  21.1/22.5/24.9/22.8. alpha 0.5: 21.3/22.5/25.3/22.7 (noise). allowance 0.0:
  21.3/22.5/24.2/22.6. allowance 1.0: 19.6/20.4/**27.6**/23.3 (code +11%, prose -7-9%);
  opt-in only. Auto high-allowance from rate_ema hurt prose and was reverted. Exported patch
  0020 with defaults 0.3/0.5.
- Variants: Q8_0 draft ready 70 s, sea/cap/code/reason 20.5/20.3/22.5/22.0, worse than Q4
  (21.0/22.5/24.9/22.8); draft KV q8_0 identical; `-np 1` identical tg and only +115 MiB
  (2089 vs 1974 MiB). `draft-dflash` identical to DFlash2; `draft-dspark` and
  `draft-lilicorr` load but draft_n=null, tg ~19.8 (no compatible draft metadata).
- Final launch stays: n3/p0.1, adaptive on, `-b 4096 -ub 512 -ts 430,570`,
  `LLAMA_DFLASH_DEV=1`; patch 0020 env knobs optional. Final server restored, `.105` worker
  restarted, smoke request ok.

### 2026-12-20 — Muse pp tuning, n3/n5 real-prompt A/B, full-off experiment (negative)

- Stopped the live Muse server and measured pp at 2.75k/10.55k tokens across `-b`, `-ub`, `-ts`.
  Best production-safe: `-b 4096 -ub 512 -ts 430,570` (pp 189/225 vs 189/216 at 450,550);
  `-ub 1024` regressed to 153/185; `-b 8192` gave 229 at 10k but ate ~800 MiB and left only
  1005 MiB available after 65k, so b4096 kept.
- Real-prompt A/B n3 vs n5 on 4 prompts x 2 seeds: tie (code 24.6 vs 24.5, TS 22.8 vs 22.9,
  text 21.6 vs 21.4, reason 23.0 vs 23.1); keep n3.
- Tested and reverted full-disable-on-low-acceptance code (`LLAMA_DFLASH_ADAPTIVE_OFF`):
  early threshold disabled code and never re-enabled; spec also beats no-spec (19.95) on all
  real prompts. No patch for the full-off experiment; code back to `fc1a7274c` at that point.
  Patch 0020 is the separate adaptive EMA/allowance env tuning.
- Final `.104:8080` server: n3/p0.1 adaptive on, `-ts 430,570`, `-b 4096 -ub 512`,
  `LLAMA_DFLASH_DEV=1`; health ok, ~1974 MiB available at 256k.

### 2026-12-19 — roadmap items 4-8 (get_rows, PLE, adaptive DFlash, async upload, -bs, infra)

- Applied upstream PR #34419 + follow-up (patches 0012/0013), #34454 (0014), #34869 (0015),
  #27332 + codegen fix (0016/0017), ported #33976 to the current qwen4exp base (0018), and
  implemented issue #34109 adaptive DFlash (0019). Rebuilt both hosts and restarted `.105`
  `ggml-rpc-server` with `-c`.
- Verification: `test-llama-mmap` 7/493 pass; `GET_ROWS` 273/273; `MUL_MAT_ID` 1749/1749;
  clean `git am` 0001-0019 on `8f3abefc7` rc=0.
- Measurements: Qwen4 64k pp 475.4/476.1 (PLE cache on/off), 128k 532.4/535.1, startup 54-58 s;
  PLE cache neutral. Muse adaptive DFlash greedy n15 11.44 vs 6.17 tg (+85%), drafts 130 vs
  886; deterministic n15 code +23%, n7 code +60% but n7 reason -21%. `-bs` regressed Muse
  (11.59 vs 12.50 tg, 92.74 vs 105.36 pp).
- Infrastructure: `ttm.pages_limit=page_pool_size=3891200` (~14.8 GiB) already above the
  3014656 recommendation; both links are 1 GbE, 2.5GbE not present. No servers left running
  except the `.105` RPC worker.
- Remaining: live worker RSS profile after patch 0011; isolated Qwen4 A/B for density gate and
  get_rows; TTM/NIC are hardware/ops only; older conditional experiments (split-K small-n,
  MMID tile tuning, RPC BF16 wire, MMV max_cols 10/12) not re-tested.

### 2026-12-20 — upstream sync ddf699022 (39 commits) + patch replay and host builds

- Fetched upstream `8f3abefc7..ddf699022` (39 commits). Replayed patches 0001-0020 on
  `ddf699022`; 0001-0011, 0013-0015, 0017-0020 applied cleanly, 0012 needed 3-way context
  adjustment, 0016 conflicted only on upstream-removed BF16 `MUL_MAT_ID` guard and was resolved
  by keeping upstream BF16 support (the density-gate code is unchanged otherwise).
- Re-exported all 20 patches; clean `git am patches/00*.patch` on `ddf699022` rc=0 and resulting
  tree matches code commit `a2e078863`. `patches/README.md` base updated to `ddf699022...`.
- Built both hosts from `a2e078863`: `cmake --build build -j8` rc=0 on `.104` and `.105`.
  Binaries include upstream fused MoE expert kernels, command-buffer capture/reuse, device-lost
  handling, BF16 activations/dst, and the existing BC-250 patches.
- `.105` tests on the new build: `GET_ROWS` 273/273; `MUL_MAT_ID` 1780/1780 (upstream added
  BF16 cases); `FLASH_ATTN_EXT -p hsk=256` 261/261; `MOE.*` fusion 781/781; `MUL_MAT_ID_FUSION`
  14/14; `test-rpc-multi-server` (two temp workers on 50352/50353) rc=0; `test-llama-mmap`
  7 tests / 493 assertions / 0 failures (1 skip).
- Smoke tests from new binaries on temp ports 18085/50052 (no servers left running):
  - Qwen4 Q4_K_S RPC+MoE+PLE+MTP, temp `-c 65536 -np 1`: 28 prompt / 28 output tokens,
    response ok, draft acceptance 0.60, graphs reused 9.
  - Muse Glimmer 1.5 Q4_K_XL + DFlash2, temp `-c 16384 -np 1`, SWA f16 + global q8_0, `-ts 430,570`,
    adaptive on alpha 0.30/allowance 0.50: 158 prompt / 64 output, pp 41.55, tg 16.96,
    draft acceptance 0.882 (45/51), log confirms `DFlash target features via device buffer`.
- Production servers/workers were not left running by this sync; launch from the rebuilt
  `~/llama250.cpp/build/bin/` on both hosts. Host HEAD reset to final docs commit; no perf A/B
  against the old upstream base was run in this sync (smoke only).

### 2026-12-21 — fix DFlash2 crash with two parallel generating streams (patch 0021)

- Symptom: Muse-Glimmer Q5_K_XL + LoRA + DFlash2 (`-np 2 -c 300000`, checkpoints on) aborts as
  soon as two slots generate at once: `src/models/dflash2.cpp:67:
  GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0) failed`, stack through
  `common_speculative_impl_draft_dflash2::draft()` -> `build_dflash2_conv()`.
- Root cause: patch 0019 made adaptive draft length per-sequence; all drafting sequences are
  combined into one draft-batch decode, but the DFlash graphs reshape tokens as
  `[block_size, n_blocks]` and require equal block sizes. When two slots had different
  `n_draft_next` (e.g. slot 0 adapted to 2, new slot 1 starts at 3), total tokens were not
  divisible by active sequence count.
- Fix (commit `0752219ac`, patch 0021): `common_draft_len()` in the shared DFlash base picks the
  shortest active sequence's `next_draft_len()` for the combined round and sets `n_draft_last`
  to the actually submitted length. Base DFlash, DSpark and DFlash2 collect active sequences first
  (DSpark keeps markov-state/context-fit filters) and build uniform blocks. LiliCorr already uses
  full `block_size`. No RPC or model-format change.
- Verification: clean `git am patches/00*.patch` on upstream `ddf699022` -> rc=0, 21 commits, code
  tree matches master; rebuilt both hosts rc=0. Exact user command (Q5_K_XL + LoRA + `-ts 570,430`
  + DFlash2, temp port 18085, `-c 65536 -np 2`, `.105` worker `:50052`) passed two concurrent
  requests with default env (`alpha=0.30 allowance=0.50`), and a forced unequal-length test
  (`LLAMA_DFLASH_EMA_ALPHA=1.0 LLAMA_DFLASH_ALLOWANCE=0.0`, two 512-token requests) completed
  both slots with health `ok` (slot acceptance 0.601 / 0.861). No assertion/crash.
- Temp server stopped; `.105` user worker left running; `.104:8080` not left running.

### 2026-12-21 — Q5_K_XL + LoRA speed diagnosis (no code regression)

- User reported 10-15 t/s with `Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf` + Uncensored LoRA + DFlash2
  (`-ts 570,430`, `-c 300000 -np 2`) vs earlier 20-22 t/s. Reproduced on `.104` with `/tmp/muse_q5_diag.py`
  (exact command except temp port 18085/127.0.0.1); JSONs archived in `/tmp/opencode/q5diag/`.
- Measured matrix (official sampling, `cache_prompt=false`, same text prompt; single = 2 runs, parallel =
  2 concurrent 320-token requests, `.105` worker `:50052`):
  - Q4 no LoRA: single **18.92 / 19.05 tg** (pp 100-104, acc 0.535); parallel 13.44 / 15.34.
  - Q4 + LoRA: single **16.90 / 17.63** (pp 94-102, acc 0.572); parallel 11.58 / 14.03.
  - Q5 no LoRA: single **16.65 / 16.95** (pp 84-87, acc 0.572); parallel 11.47 / 13.06.
  - Q5 + LoRA: single text **14.81 / 15.63** (pp 80-85, acc 0.589), code **16.50** (acc 0.673);
    parallel 11.07 / 12.60. Idle MemAvailable 2.39 GiB, swap ~37 MiB (no swapping).
  - Q5 + LoRA no-spec control: single **12.93** text / 12.91 code; parallel 10.81 / 11.63. DFlash2
    still gives +16-28% per stream and slightly higher aggregate.
  - Q5 + LoRA adaptive off: text 12.84, code 17.32, parallel 8.17 / 11.23; adaptive on is better
    overall (code fixed n3 slightly higher 17.32 vs 16.54, but text/parallel worse).
  - Q5 + LoRA `-ts 520,480`: single 14.86 / 15.72 (same), idle MemAvailable 1.45 GiB (less headroom);
    no gain, keep `-ts 570,430`.
- Cause of the speed difference (additive, no throughput bug):
  1. **Q5_K_XL vs Q4_K_XL**: 20.3 GB vs 14.6 GB weights -> tg -11%, pp -16% (memory-bandwidth bound).
     Current Q4 no-LoRA 19.0 tg matches the earlier 19.21 measurement; no upstream regression.
  2. **Runtime LoRA**: 105 rank-1 adapters (`attn_output` + `ffn_down`), F32, alpha=1, adds 210 tiny
     matmuls + scale/add per token -> ~-8-10% tg. LoRA acceptance itself is unchanged.
  3. **Two parallel streams**: per-stream tg ~0.65-0.75x single, while aggregate is ~1.4-1.5x single
     (Q5+LoRA 11.1+12.6 = 23.7 t/s total vs 15.6 single). The old 20-22 t/s was single-stream
     Q4_K_XL without LoRA (code/reason prompts); 10-15 per stream under two-stream Q5+LoRA+300k is
     expected.
  4. 300k context at `-ts 570,430` leaves 2.4 GiB on `.104`; `520,480` fits but is not faster;
     `430,570` would need local weights that do not fit 16 GiB UMA at 300k.
- Tried skipping no-op `ggml_scale(..., 1.0f)` in `build_lora_mm*` / embedding LoRA path: measured
  14.77 / 15.63 / 16.54 (no change), reverted (unverified perf changes not committed).
- Options if more per-stream speed is needed: Q4_K_XL (+~11% tg/+16% pp, 5.7 GiB less RAM, fits
  `-ts 430,570`), drop/merge LoRA offline (`llama-export-lora` outputs F16 then requantization —
  quality check needed; not done), or avoid two concurrent streams when benchmarking per-stream speed.
  Keep DFlash2 `n_max=3 p_min=0.1` adaptive on, `-ts 570,430`, `-b 4096 -ub 512`.

### 2026-12-21 — active goal switched to fused Vulkan kernel microbench

- User set the next objective: test whether hand-written gfx1013/RDNA1 Vulkan fused kernels
  (Q5_K dequant+FMA, rank-1 LoRA folded into matmul, eventually QKV/gate+up and SWA/global
  FlashAttention) beat current `ggml-vulkan` on Muse Q5_K_XL + LoRA, then integrate winners
  into `ggml-vulkan` (or a narrow Muse runner only if justified).
- Added section 0 with scope, work items, microbench plan (`/tmp/opencode/vk_fused`), CPU
  reference validation, exact-matrix llama.cpp comparison, and the +15-20% integration gate /
  revert-if-2-5% rule.
- Toolchain check on `.104`/`.105`: `glslc`, `glslangValidator`, Vulkan headers, `vulkaninfo`,
  GCC/G++ 15.2 are present; both hosts have `libggml-vulkan.so`.
- First execution step: standalone Vulkan C/C++ microbench for Q5_K scalar baseline vs tuned
  RDNA1 kernel, CPU reference, then LoRA fused variant; compare with ggml-vulkan on
  `m=19968 n=512 k=6656`, `m=6656 n=512 k=19968`, and decode n=1/n=4.

### 2026-12-21 — standalone Q5_K Vulkan microbench results and gate decision

- Built `/tmp/opencode/vk_fused` (now archived in repo `bench/vk_fused/`) with `bench_vk.cpp`,
  `ggml_ref.cpp`, and experimental GLSL shaders `q5k_gemv_v1..v12.comp`, probes, bw/empty.
- Fixed GLSL compile issues (uint ternary, SPIR-V 1.3 subgroup ops) and found RADV default
  subgroup size is 64 on gfx1013; forcing 32 via `VK_EXT_subgroup_size_control` fixed all
  validation errors.
- Measured baseline `ggml-vulkan`: decode n=1 0.284 ms, decode n=4 0.477 ms; prefill up 13.98 ms,
  down 20.58 ms. Pure weight read 0.211 ms (433 GB/s); empty dispatch 0.017 ms.
- Best custom kernels: original-layout v3 (n1 0.302 ms, n4 0.407 ms), qh-only repack v5
  (n1 0.274 ms, n4 0.389 ms), pair+qh 180 B v6 (n1 0.274 ms reps / 0.313 single, **n4 0.370
  single vs ggml 0.477 = +22%**), vector stream v12 (n1 0.281 ms).
- Weight-only probes explain the n1 wall: per-block `qs`-only 0.263 ms, global split streams
  individually qs 0.190 / qh 0.116 / pairs 0.105 / dm 0.046, all 0.267 ms; small stream
  transactions/latency, then scalar unpack/cvt/FMA issue at ~0.27 ms. Vectorizing streams
  (v8/v12) does not beat v6 for n1.
- Gate: n=1/prefill NOT met -> do not replace engine or general MUL_MAT. n=4 meets (+15-20%)
  and corresponds to DFlash2 target batch with `n_max=3`; next step is real trace verification
  and optional `ggml-vulkan` n=4 prototype behind env flag. LoRA fusion is still open.
- Committed microbench sources + `RESULTS.md` + `README.md`; no llama.cpp code change, hosts
  unchanged (already at docs HEAD `4d964c2f0` code `0752219ac`).

### 2026-12-21 — batch-width sweep confirms n=4..8 gains

- Extended `ggml_ref.cpp` shapes and compiled v6 for N_TOK=2,3,6,8 (R4 unless noted), all
  CPU-validated (`max_rel` 6e-6..1.2e-4):
  - n=2: ggml 0.323 ms, custom 0.322 ms (R4; R2 0.348) -> ~0%;
  - n=3: ggml 0.381 ms, custom 0.344 ms -> +10%;
  - n=6: ggml 0.682 ms, custom 0.490 ms -> +28%;
  - n=8: ggml 0.811 ms, custom 0.577 ms -> +29%;
  - n=9: ggml 1.169 ms (falls back to mul_mm, > `mul_mat_vec_max_cols=8`).
- Server `handle_last_sampled_token` adds sampled + `spec_draft` per active slot; `-np 2`,
  `n_max=3` max batch width 8 (one slot 1-4). Therefore custom n=4-8 is relevant; next concrete
  step is live target batch-width confirmation + prototype repacked kernel in `ggml-vulkan`
  behind env/BC-250 flag. Updated `bench/vk_fused/RESULTS.md`.

### 2026-12-21 — live batch-width trace and integrated Q5_K batch kernel rejected

- Ran real Muse server on `.104` with `GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_FREQUENCY=1000000`
  (single and two parallel requests): single target batch n=2/4 (n=4 dominant, no n=3);
  parallel n=7/8. Local Vulkan matmul mix: q4_K 12.6%, q5_K 46.9%, q6_K 38.4%, q8_0 2.1%.
- Integrated a temporary `GGML_VK_Q5K_BATCH` prototype in `ggml-vulkan`: original 176 B Q5_K
  layout, 128 threads (4 wave32 subgroups), ROWS=8, N_TOK=4..8; forced subgroup size 32.
  All 94 Q5_K `test-backend-ops` cases passed; n5/n8 subset 35/35 passed.
- Fair repeated-graph kernel gains: n=4 0.496->0.455 ms (+9%), n=7 0.775->0.607 ms (+22%),
  n=8 0.844->0.632 ms (+25%). End-to-end Muse A/B (160 tokens): single 15.00->15.13 tg
  (+0.9%), parallel 11.07->11.02 / 13.52->13.77; acceptance unchanged (0.642/0.717).
- Local `.104` q5_K is only ~9% of wall time (RPC layer split dominates); prototype reverted,
  no llama.cpp code change kept. Recorded in `bench/vk_fused/RESULTS.md` and FLOW section 0.
- Earlier n=4 +17-22% table entries compared kernel-only reps with single-dispatch sync
  overhead; corrected conclusion is the integrated gain above.

### 2026-12-21 — RPC activation wire and pipeline-overlap measurements (patch 0022)

- Restored the opt-in RPC activation-wire idea from the old fork into the fresh upstream tree:
  `GGML_RPC_WIRE_BF16` and `GGML_RPC_WIRE_Q8_0` compress F32 split-boundary tensors >= 64 KiB;
  weights/hash-cache transfers stay raw; Q8_0 takes precedence. Async `set_tensor` uses the same
  path, async `get_tensor` stays raw. `rpc_msg_get_tensor_req` gained `flags`, so RPC minor is now
  2; both hosts must run the new binary.
- Fixed a prototype bug before measuring: a `shared_ptr<vector<uint8_t>>` converted to
  `shared_ptr<const void>` points at the vector object, not its bytes; the compressed SET_TENSOR
  path now aliases `request->data()`.
- Verified both hosts build rc=0, LFM3 and Muse end-to-end, and `test-rpc-multi-server` rc=0.
  `git am patches/00*.patch` on `ddf699022` -> 22 commits, code tree identical to `master`.
- Warm measurements (first request after server start is cold; use the second):
  - LFM3-1.7B Q8, RPC layer split, 1200-token prompt: F32 1777 t/s; BF16 1844 t/s (+3.8%);
    Q8_0 1761 t/s (0%).
  - Muse-Glimmer Q4_K_XL, `-c 32768 -np 2`, 7953-token prompt, `-ts 430,570`: F32 265.6 t/s;
    BF16 268.1 t/s (+0.9%); Q8_0 265.7 t/s (0%).
- Explains the old +15-16% BF16 result: the current upstream scheduler has pipeline parallelism
  and overlaps the RPC stage with the local Vulkan stage across ubatches. All-local 8k pp was
  168.8 t/s, all-remote 154.7 t/s (161.9 with the worker Vulkan env below), split 430/570 was
  262.6-264.8 t/s. The split wall is close to max(local stage, remote stage) plus pipeline
  fill/drain (~3 s at 8k); boundary upload/download is off the critical path.
- Split sweep with warm second request: 400/600 258.7, 430/570 264.8, 450/550 264.4,
  460/540 ~247, 490/510 ~244, 520/480 ~228 (earlier single-request numbers are noisy).
  Keep `-ts 430,570` for this model/pipeline; more remote layers make the remote stage slower.
- `.105` worker env `GGML_VK_ALLOW_SYSMEM_FALLBACK=0 GGML_VK_MAX_NODES_PER_SUBMIT=500` improved
  all-remote 8k pp 154.7 -> 161.9 t/s in one A/B, but the split result at 430/570 was unchanged
  because the local stage dominates. Treat this as a small/noisy effect, not a validated win.
- Decision: keep patch 0022 opt-in only; do not enable either wire mode by default. RPC is not the
  remaining Muse bottleneck. Further RPC ideas (2.5GbE, async copy, graph-cache tuning) cannot
  beat the measured pipeline overlap by much; the remaining lever is compute (kernels/quant) or a
  different split/placement, not wire compression.

### 2026-12-21 — Q5_K_XL Muse: BF16 wire pp win and LoRA scale fix (patch 0023)

- User requested validation on the production **Q5_K_XL + LoRA + DFlash2** model, not Q4. Ran
  `/tmp/muse_q5_wire.py` on `.104` with the user's flags (`-ts 570,430`, `-c 65536/300000 -np 2`,
  Q8 global KV, f16 SWA, DFlash2 n3/p0.1 adaptive, `LLAMA_DFLASH_DEV=1`, `-b 4096 -ub 512`).
- Q5_K_XL 4k pp, warm second request, A/B/A: F32 142.64 / 142.83 t/s; BF16 **152.75 t/s
  (+7.1%)**; Q8_0 142.47 t/s (+0.6% vs base). 8k pp at 65k ctx: F32 143.63; BF16
  **154.27 t/s (+7.4%)**. 8k pp at `-c 300000`: F32 142.51; BF16 **152.95 t/s (+7.3%)**.
  So the Q5 production config does benefit from BF16 activation wire (~+7% pp), unlike Q4
  (`-ts 430,570`) where the local stage dominated. Keep BF16 opt-in (`GGML_RPC_WIRE_BF16=1`),
  not default; Q8_0 is lossy and gives no meaningful gain.
- Q5 tg with DFlash2 (256 tokens, same prompts): BF16 acceptance/tokens varied with sampling;
  no clear tg gain. Greedy 128-token code prompt had identical acceptance 73/102 and tg 15.61 ->
  15.79 (noise). Keep tg conclusion: wire compression is a pp lever only.
- LoRA fix (patch 0023): moved scalar scale from the full `[out, ...]` LoRA delta to the small
  `[rank, ...]` intermediate before the B matmul in `build_lora_mm`, `build_lora_mm_id`, and
  token-embedding LoRA; skip `ggml_scale` when scale == 1.0. On Q5_K_XL + LoRA + DFlash2, the
  same prompts/seed produced identical acceptance and draft counts (text 105/178, code 117/161,
  reason 123/153); tg text 12.31 -> 13.20/13.43 t/s, code 16.98 -> 17.10, reason 17.81 -> 17.86.
  No regression; exact output path preserved for unit-scale Muse LoRA (scale 1.0 skips the scale).
- Both hosts are synced to this docs commit; all test servers were stopped (none running).

### 2026-12-21 — Upstream sync `ddf699022 → 50283ac0e` (26 commits)

- Fetched `upstream/master` at `50283ac0e2d0eb3ff3b7b12cbf24cb46ffad9abb` (26 commits after
  `ddf699022`). Replayed all 23 BC-250 patches on a clean worktree
  `/home/nik/tmp/llama-sync-50283`: `git am -3 patches/00*.patch` -> `AM_RC=0`; all 23
  commits applied cleanly after 3-way context merge. Merged `sync/upstream-50283ac0e` into
  `master` with no conflicts (`e3acaf47a`), preserving docs/bench/patches.
- Upstream relevant changes: sparse-attn KV offload `--kv-offload-dir` #34174; MoE cache warmup
  #35301; DFlash2 redundant-copy removal #35371 (verified acceptance unchanged in smoke);
  token-aware Muse Glimmer/Spark parser #35283 (parser file renamed to `common/parsers/muse.cpp`);
  Vulkan BF16 matmul CI fix #35244; server router eviction guard #35268; OpenCL/model additions.
  RPC protocol unchanged (major 12 minor 2).
- Re-exported all `patches/0001..0023` against `50283ac0e`; README base/verification updated;
  `git am -3 patches/00*.patch` replay verification rc=0 (23 commits, code tree identical to
  `master`).
- Full builds on both hosts (`cmake --build build -j16`) at `e3acaf47a`: **rc=0** on `.104` and
  `.105`.
- Verification on the new binaries: `test-rpc-multi-server 192.168.1.105:50052` rc=0;
  `test-backend-ops -b Vulkan0 -o GET_ROWS` rc=0; `-o MUL_MAT_ID` rc=0;
  `-o FLASH_ATTN_EXT -p "hsk=256"` rc=0; `test-llama-mmap` 493 assertions / 0 failures;
  `test-chat` all tests passed. Q5_K_XL + LoRA + DFlash2 smoke on `.104` with `.105` worker:
  startup 81.1 s, warm 4k pp 142.54 t/s, acceptance identical to pre-sync
  (text 105/178, code 117/161, reason 123/153), tg text 12.16 (noisy single request),
  code 17.15, reason 17.96 t/s.
- Stopped all RPC/llama servers after testing (`pkill` on `.104` and `.105`); verified no
  `llama-server`/`ggml-rpc-server` processes or listeners remain. Removed old `/tmp` bundles and
  stale worktrees for space.

### 2026-12-21 — Disable all GitHub Actions workflows in the fork

- User reported all workflows failing on `Naster17/llama250.cpp`; upstream CI does not apply to
  the BC-250 fork.
- Renamed all 69 active `.github/workflows/*.yml` / `*.yaml` files to `*.disabled` in commit
  `200a75d2f` and pushed to `fork/master` (upstream's `bench.yml.disabled` already was disabled;
  now 0 active workflow files remain).
- Disabled Actions at repository level: `PUT /repos/Naster17/llama250.cpp/actions/permissions`
  with `enabled=false` (confirmed `{"enabled":false,...}`), so existing workflow records cannot
  trigger even if files return in a future upstream sync.
- Cancelled all queued/in-progress/pending runs (`CANCEL_OK=81`, then the remaining queued runs);
  final run state has no non-completed runs and `gh run list` shows `completed=100`.
- Note: `gh workflow disable <id>` returned HTTP 404 for all records after the workflow files
  were removed from the default branch; repo-level Actions disable + file rename is the durable
  fix.

### 2026-12-21 — Muse `vk:Device:createEvent ErrorOutOfDeviceMemory` crash triage

- User reported `.104:8080` returning `vk:Device:createEvent ErrorOutOfDeviceMemory` with a
  ~150k-token session; process was pid 24077 (3h09 runtime), `.105` worker pid 32680 (3h10).
  `.104` had 1.3G available + 4.7G swap used; `.105` had 0.2G available, 14.4G used. The
  150k context state/checkpoints + 3h graph/worker growth had exhausted UMA; creating a Vulkan
  event failed. A repro request caused the `.104` server process to die and release memory; the
  in-memory prompt context was not recoverable (no `--cache-disk` configured). User confirmed no
  need to preserve the prompt.
- Tried clean worker/restarts; measured startup used memory by `-ts`: first `-ts` is allocated
  to `RPC0`/`.105`, second to `Vulkan0`/`.104`. `-ts 570,430` put 57% on `.105` and left only
  ~1.0G there; moving to `-ts 535,465` balanced available memory to ~1.7G `.104` / ~2.2G `.105`.
  `-ts 480,520` overloaded `.104` (0.5G); `-ts 600,400` overloaded `.105` (0.74G).
- Enabled `--cache-disk /home/nik/.cache/llama-server-prompt --cache-disk-max-size 32768`; this
  also turns off device checkpoints by design (`cache_disk_path` non-empty), removing RPC
  device-checkpoint allocations. Server currently running with `-ts 535,465 -c 262144
  -cvram 256 -cram 8192 -ctxcp 16 -cms 8192`, `--cache-prompt`, clean `.105` worker with
  `GGML_VK_ALLOW_SYSMEM_FALLBACK=0 GGML_VK_MAX_NODES_PER_SUBMIT=500`. Health/tiny request OK;
  server remains running on `.104:8080` (do not kill without user approval). Full 150k prompt
  repro not rerun because prefill is ~18 min.

### 2026-12-25 — Upstream sync `50283ac0e → 5090ef288` (129 commits)

- Fetched `upstream/master` at `5090ef2882aa8c665218b633b840ef48afd186c0` (129 commits after
  `50283ac0e`). Created worktree `/home/nik/tmp/llama-sync-5090` and branch
  `sync/upstream-5090ef288`; replayed old patches on the new base.
- Upstream already includes former patches 0012/0013 (short-row `GET_ROWS` #34419) and 0016
  (density gate for `MUL_MAT_VEC_ID` #27332): dropped there. Remaining 20 patches replayed with
  `git am -3`; conflicts resolved: patch 0013 (`MADV_POPULATE_READ`) merged with upstream MoE
  prefetch skip #35518 and Apple speculative-page fix #34961, and patch 0014 (density gate in
  codegen, `if (plan)` branch) kept. Patch 0007 needed one new call site in upstream
  `src/models/glm-dsa.cpp` (SWA cache-type args); folded into the 0007 commit via autosquash.
- Merged `sync/upstream-5090ef288` into `master` as `eeb40a5c3`; code tree identical to
  `sync/upstream-5090ef288`; no active GitHub workflow files returned (all remain `.disabled`).
- Re-exported 20 patches against `5090ef288` (former 0014→0012, 0015→0013, 0017→0014,
  0018→0015, 0019→0016, 0020→0017, 0021→0018, 0022→0019, 0023→0020); README updated.
  Clean replay on `5090ef288` in `/tmp/opencode/llama-verify-5090`: `AM_RC=0`, 20 commits, code
  tree identical to `master`.
- Initial host build failed on both hosts at `src/models/glm-dsa.cpp:263` (old
  `llama_kv_cache_dsa_iswa` argument list); fixed in patch 0007, rebased sync branch, re-merged.
  Rebuilt both hosts from `eeb40a5c3`: `cmake --build build -j16` **rc=0** on `.104` and `.105`.
- Verification on `.105` (build from `eeb40a5c3`): `test-backend-ops -b Vulkan0 -o GET_ROWS`
  OK 3/3 backends; `-o MUL_MAT_ID` OK 3/3; `-o FLASH_ATTN_EXT -p "hsk=256"` OK 3/3;
  `test-llama-mmap` 493 assertions / 0 failures / 1 skipped; `test-chat` all tests passed;
  `test-rpc-multi-server 127.0.0.1:50352 127.0.0.1:50353` rc=0 with two local
  `ggml-rpc-server` processes on `Vulkan0`, killed afterwards.
- Both hosts remain idle; no `llama-server` or `ggml-rpc-server` processes running. No model
  inference smoke or perf benchmark was run in this sync. All `/tmp` bundles from this sync
  are under `/tmp/opencode/llama250-5090*.bundle`.

### 2026-12-25 — Lazy `token_embd` SSD reads and per-ubatch row eviction (patch 0021)

- User asked to test before/after a mode where `token_embd.weight` stays on SSD instead of
  resident in RAM/VRAM on the 16 GiB UMA BC-250. Existing `llama_lazy_mode`/`lazy_read` only
  marks PLE tensors via `TENSOR_READ_LAZY`, and AUTO only applies to tensors >4 GiB; normal
  `token_embd` was still populated at load and by `populate_host_mapped_ranges`.
- Implemented opt-in `--lazy-tensor PATTERN` (regex; bypasses AUTO threshold, forces matched
  tensors to CPU mapped lazy read) and `--lazy-evict` (evict lazy token embedding rows after
  each ubatch via `MADV_DONTNEED` + `POSIX_FADV_DONTNEED`). Added `llama_mmap::evict`,
  `llama_model::evict_rows`, `llama-bench` fields/help, and `test-llama-mmap` eviction checks;
  both flags default off and require `-lm mmap` and lazy mode not `off` (AUTO works for matched
  tensors). Exported patch `patches/0021-llama-add-lazy-tensor-pattern-and-per-ubatch-row-eviction.patch`;
  changes are not committed or pushed yet.
- Baseline A/B on `.104` Vulkan0 + `.105` RPC0 (`-ts 530,470`, Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S,
  `-ngl 99 -sm layer -fa on -ub 512 -b 4096 -t 8 -ctk q8_0 -ctv q8_0 -lm mmap -lzm on -p 512
  -n 128 -r 3`), cold model page cache before each run:
  - baseline: pp512 **189.98 / 190.22 t/s**, tg128 **17.68 / 17.69 t/s** (2 runs);
  - `--lazy-tensor token_embd.weight` only: pp512 **187.59 t/s**, tg128 **17.47 t/s** (plus one
    first-run outlier pp 183.23 ±6.71);
  - `--lazy-tensor token_embd.weight --lazy-evict`: pp512 **187.61 / 187.68 t/s**, tg128
    **17.51 / 17.42 t/s** (2 runs). Eviction adds no measurable overhead beyond lazy reads.
- Memory (0.25 s sampler, both hosts): total system `MemAvailable`/`Cached` did not materially
  change (baseline min ~9.62 GiB / max ~8.08 GiB cached; patched min ~9.64 GiB / max ~9.23 GiB)
  because other mapped model weight pages refill the page cache. Direct `/proc/<pid>/pagemap`
  check at server idle showed `token_embd` resident **1871 MiB** in baseline vs **0 MiB** with
  lazy+evict after load and after a 162-token request; patched server `VmRSS` 223 MiB vs 2.83 GiB
  baseline right after load. Total `Cached` is not a good proxy for this feature on 16 GiB UMA.
- Tests/builds: `test-llama-mmap` on `.104`: 7 tests / 493 assertions / 0 failures / 1 skipped on
  tmpfs, 497 assertions / 0 failures / 0 skipped on btrfs; `.105` same tmpfs result; `cmake --build
  build -j12` rc=0 on both hosts; verbose 16-token run confirmed `lazy read enabled`,
  `lazy eviction enabled`, and per-ubatch `evicted ... rows of token_embd.weight`.
- Tradeoff: lazy token_embd costs ~1.2-1.3% pp/tg on this split because prefill/decode rows fault
  from disk instead of resident cache. Not default-enabled; keep opt-in unless a workload with
  tighter RAM and repeated single-token decode proves a benefit. Restart/re-run after stopping
  the test RPC worker was not needed; no servers left running.

### 2026-12-25 — Muse Q5_K_XL 330k context `-ts` sweep with lazy `token_embd`

- Base command: user's latest history entry (timestamp `1798068443`): Q5_K_XL + Q4_K_M
  DFlash2 draft, `--device RPC0,Vulkan0 -ts 600,400 -c 300000 -np 2 -kvu`, no LoRA/mmproj,
  `-ctxcp 16 -cms 8192 -cram 8192`, cache disk 8192. Tested with `-c 330000` and
  `--lazy-tensor '^token_embd\.weight$'` (no `--lazy-evict`), port 18080, `-ts` in
  `RPC0,Vulkan0` order (first value = `.105` share). All runs reached health and served a
  482-token prompt + 32 generated tokens; `n_ctx_slot = 330240`, `n_slots = 2`, `kv_unified=true`.
- Memory after request (MemAvailable, `.104` Vulkan0 / `.105` RPC0) and steady-state speed
  (second identical request, after graph/draft warmup):
  - `600,400`: 2.33 / 1.17 GiB, pp 103.3 / tg 29.4 t/s
  - `570,430`: 2.25 / 1.53 GiB, pp 102.6 / tg 29.3 t/s
  - `560,440`: 1.61 / 1.89 GiB, pp 102.8 / tg 29.6 t/s
  - `550,450`: 1.62 / 1.87 GiB, pp 103.3 / tg 29.1 t/s
  - `545,455`: 1.35 / 2.31 GiB, pp 103.5 / tg 29.6 t/s
  - `540,460`: 1.31 / 2.30 GiB, pp 104.1 / tg 29.7 t/s
  - `530,470`: 1.26 / 2.28 GiB, pp 103.8 / tg 29.4 t/s
  Layer assignment is discrete: 550/560 are effectively the same placement; 570 and 600
  shift another layer to `.105`, 540/545 shift one to `.104`. Best 330k fit/margin is
  `-ts 550,450` or `-ts 560,440` (~1.6 GiB headroom on `.104`, ~1.9 GiB on `.105`);
  speed difference across splits is within ~1% noise.
- Recommended final change to user command for 330k: `-c 330000`, `-ts 550,450` (or
  `560,440`), `--lazy-tensor '^token_embd\.weight$'`; also change `-cram 8192` ->
  `-cram 1024`/`0` for long sessions because a 330k prompt-cache state (~multi-GiB) would
  otherwise try to allocate in host RAM with only ~1.6 GiB headroom. Re-tested `550,450` +
  `-cram 1024`: 1.62 / 1.90 GiB free after request, pp 103.2 / tg 29.6 t/s. `.105` worker
  left running on 50052; no `.104` test server left. Changes not committed (same uncommitted
  patch 0021 tree).

### 2026-12-25 — bound prompt cache/checkpoint allocations to fix bad_alloc and Vulkan OOM (patch 0022)

- User reported random `VulkanDevice out of memory` / `bad allocation` after long
  Muse-Glimmer Q5_K_XL sessions and compactions with `-ctxcp 16 -cms 8192 -cram 8192
  --cache-disk /home/nik/.cache/llama-server-prompt --cache-disk-max-size 8192`.
- Root cause from measured state sizes and existing 1.5 GiB cache file on `.104` (Dec 23):
  Muse SWA/hybrid states grow ~7 KiB/token for 13 global q8_0 layers plus ~84 MiB fixed
  SWA/draft; measured checkpoint 19 MiB at 482 tokens, 67.1 MiB at 1686, 81.5 MiB at 2198,
  prompt cache state 96.5 MiB at 2217 (draft 40 MiB). At 330k one checkpoint/state is
  ~2.4 GiB, while `.104` has ~1.6-1.8 GiB MemAvailable after load/compute reserve.
  `--cache-disk` forces checkpoints to host; `-ctxcp 16` can accumulate many GiB; `-cram 8192`
  allows prompt cache `resize`/disk load to attempt multiple GiB; OOM on UMA also makes
  Vulkan allocations/events fail. This matches the 2026-12-21 150k-token incident.
- Patch 0022: refuse `server_prompt_cache::alloc` states over half of
  `llama_get_memory_available()`; refuse disk cache files over limit or headers whose state
  exceeds limit or half available memory before resizing; host checkpoints keep a
  `max(256 MiB, avail/4)` reserve, cap a new checkpoint at 96 MiB, evict the slot's oldest
  checkpoint or skip it, and catch `std::bad_alloc` around checkpoint writes.
- Recommended config for Muse Q5_K_XL 330k (supersedes `-ctxcp 16 -cram 8192 --cache-disk`):
  `-ts 550,450 -c 330000 -ctxcp 2 -cms 8192 -cram 0`, remove `--cache-disk` and
  `--cache-disk-max-size`, keep `--cache-prompt --lazy-tensor '^token_embd\.weight$' -lm mmap`.
  `-cram 0` disables prompt cache (and idle-slot cache) while short-prompt slot checkpoints
  keep reuse; 330k states are never cached. Stale user cache file not deleted and not read.
- Verified on `.104`/`.105` after build rc=0: safe config starts in ~75 s; `-lv 4` logs
  `prompt cache is disabled`, creates 19.0 MiB short-prompt checkpoints; identical second
  request evaluates 5 prompt tokens (first 482), appended prompt 10 tokens; MemAvailable
  after requests ~1.60 GiB `.104`. Crafted 1.2 GiB sparse cache file with valid header/tokens
  and hash: patch logs `state size 1265.944 MiB exceeds available memory budget 874.307 MiB`
  and serves the request without allocation. `.105` RPC worker left running; test servers
  stopped; sources uncommitted, patch 0022 and README exported.

### 2026-12-25 — spill device checkpoints to disk and stream prompt states without host copies (patch 0023)

- Follow-up to user review: `--cache-ckpt-device -cvram 256` no longer conflicts with
  `--cache-disk`/`--slot-save-path`; older device checkpoints can now be evicted directly to
  disk instead of host RAM/swap, and full prompt states can be persisted/restored with
  streaming file I/O instead of a 2 GiB `common_state_data` host buffer.
- New option `--cache-ckpt-disk PATH` (`LLAMA_ARG_CACHE_CKPT_DISK`): on `-cvram` overflow the
  eviction thread writes the device snapshot to a temporary checkpoint file with aligned 1 MiB
  slices and frees the device buffers; rollback loads it back into the live KV with
  `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`. Disk-backed checkpoint files are unlinked when the
  last checkpoint reference is destroyed.
- New public streaming APIs `llama_state_seq_get_data_file`, `llama_state_seq_set_data_file`
  and `llama_state_seq_device_to_file` (offset-aware); `llama_io_write_file`/`llama_io_read_file`
  now copy tensors in aligned 4 MiB slices. Device/disk/host checkpoint payloads serialize
  through one path, so device checkpoints also work with slot save files and disk prompt cache.
- `server_prompt_cache_disk::save_from_context` streams a live slot state that does not fit the
  RAM cache directly to the disk cache on graceful shutdown; `load_into_context` restores it
  directly into the KV cache during the next request and keeps stored checkpoints as disk-backed
  side files. Host checkpoint guard changed from 96 MiB per checkpoint to a 512 MiB total budget
  across slots/prompt cache vs available memory, so f16 SWA checkpoints (~122 MiB) are not all
  skipped.
- Tested on `.104` with `-c 8192 -cram 1 --cache-disk /home/nik/tmp/exp23/cache --cache-disk-max-size 1024 --cache-disk-min-tokens 1 --cache-ckpt-device -cvram 64 --cache-ckpt-disk /home/nik/tmp/exp23/ckpt`:
  background log `moved context checkpoint to disk (n_tokens = 478, 27.553 MiB freed, 224.14 ms)`
  and checkpoint files appeared in the ckpt directory; identical/rollback requests reused the
  live prefix (prompt_n 5 / 38). Graceful SIGTERM saved a 634-token state:
  `saved prompt with 634 tokens to disk, 111.507 MiB`; restart loaded it with
  `loaded prompt with 634 tokens from disk, 111.507 MiB` and served the same prompt with
  `cache_n=629, prompt_n=5`. Test server stopped and `/home/nik/tmp/exp23` removed; `.105`
  worker left on `:50052`.
- Caveat: direct save of an oversized live state runs on graceful shutdown or explicit slot
  save; a hard kill does not persist live state. Loading a saved prompt also chooses the best
  prefix match on the next request; disk cache files are still experimental format.
- Patch exported: `patches/0023-server-spill-device-checkpoints-to-disk-and-stream-prompt-states.patch`;
  changes not committed/pushed yet.


### 2026-12-25 — autosave prompts, graceful shutdown drain, smooth cache I/O and load readahead (patch 0024)

- Follow-up to user request for smooth long sessions (~100 pp/s, 10-15 tg/s): do not wait for
  shutdown to persist prompt state, drain active requests gracefully on SIGINT/SIGTERM, keep
  background checkpoint writes from competing with inference, and speed up cold GGUF load.
- New flags:
  - `--cache-disk-autosave` (`LLAMA_ARG_CACHE_DISK_AUTOSAVE`): when all slots are idle, write
    changed prompt states to `--cache-disk` right away without waiting for exit; tracks the last
    saved token hash per slot. Also in `update_prompt_cache()` / `cache_idle_slots()`, if a live
    state does not fit `--cache-ram`, stream it directly to disk before loading the next prompt
    so large states (2.3 GiB at 330k) are not lost and can still be restored on demand.
  - RAM prompt cache accounting: `server_prompt_cache_state::size()` and `alloc()` count only
    host-resident checkpoint payload (`common_prompt_checkpoint::host_size()`); device/disk
    checkpoint payloads are already bounded by `-cvram` / `--cache-ckpt-disk`, so a 12k-token
    state (about 204 MiB + device checkpoints) can fit `--cache-ram 256` instead of being rejected.
  - `--shutdown-drain N` (`LLAMA_ARG_SHUTDOWN_DRAIN`, default 0 = old immediate exit): on
    SIGINT/SIGTERM, let in-flight requests finish for up to N seconds, reject new tasks with
    `server is shutting down`, autosave finished slots, then leave `start_loop()` and flush
    live state. If the deadline expires, active requests are cancelled and `flush_prompt_cache()`
    still saves active slots before `destroy()`. A second Ctrl-C still exits immediately.
  - `--cache-io-rate N` (`LLAMA_ARG_CACHE_IO_RATE`, MiB/s, default 0 = unlimited): paced
    background context-checkpoint eviction writes between checkpoints by waiting on the
    eviction condition variable (no checkpoint lock held while waiting). Streamed state files
    call `posix_fadvise(DONTNEED)` after writing/reading to release page cache.
  - `--load-readahead N` (`LLAMA_ARG_LOAD_READAHEAD`, MiB, default 0): while loading mapped
    tensors, issue a sliding `madvise(POSIX_MADV_WILLNEED)` window of N MiB ahead per file
    (bypasses the existing all-or-nothing prefetch heuristic for models larger than RAM).
- Also fixed `flush_prompt_cache()` to save active/cancelled slots (previously skipped while
  `is_processing()`, losing state on Ctrl-C during generation) and added INFO logging for disk
  cache/checkpoint operations (writes, reads, copies, removals, timings, MiB/s) from patch 0023
  follow-up; `update_prompt_cache()` now falls back to direct disk streaming when RAM cache alloc fails.
- Verification: local `build-local` `llama-server`, `test-server-component` (84 tests / 520
  assertions / 0 failures, including new `server_queue_drain`), `test-llama-mmap` (493 assertions,
  1 skipped), `test-arg-parser` OK; synced modified source files to `.104`/`.105` and rebuilt
  `llama-server` / `ggml-rpc-server` rc=0; `llama-server --help` on `.104` lists all four new
  flags. User's running `.104:8080` server was not restarted; end-to-end restart with the new
  flags remains to be verified by the user. Patch exported as
  `patches/0024-server-autosave-prompts-drain-shutdown-and-smooth-disk-cache-io.patch`.
- Suggested additions to the 330k launch command (optional, opt-in): `--cache-disk-autosave
  --shutdown-drain 15 --load-readahead 128`; use `--cache-io-rate 64` only if background
  checkpoint evictions visibly disturb prefill (throttling not benchmarked yet).
- Follow-up built into the code, no new flags: full prompt-state disk writes are skipped when
  the best saved prefix on disk is less than 8192 tokens behind the live state; the first save
  (no usable disk prefix), growth of at least 8192 tokens, 5 minutes of slot idle time, and
  graceful drain/shutdown flush still write the full state. This avoids rewriting a ~2.3 GiB
  330k state on every small turn while bounding lost work on a hard kill to 8192 tokens.
- Disk-I/O audit follow-up: checkpoint snapshots from device buffers are written directly at
  the destination file offset (`common_prompt_checkpoint::write_tgt_file` / `write_dft_file`);
  the `/tmp/llama-ckpt-*.tmp` materialization and second copy are gone. Loading a prompt from
  disk pins the checkpoint payloads with one hard link to the cache file inode instead of
  copying ~236 MiB of `.ckpt-*` side files (hard-link failure falls back to copying);
  `evict_rows()` has a single-row fast path without vector allocation/sort for decoding.
  Added `checkpoint_payload_file` tests for offset writes and owner cleanup.
  Verified locally (`test-server-component` 87 tests / 526 assertions, `test-llama-mmap`,
  `test-arg-parser` pass) and rebuilt `llama-server` on `.104` / `ggml-rpc-server` on `.105` rc=0.
  Exported as `patches/0025-server-write-checkpoint-payloads-directly-and-defer-full-cache-saves.patch`.
  Repaired `patches/0024-...patch` (it carried only the 3-line `fadvise_dontneed` hunk) and verified
  all patches `0001-0025` apply cleanly to upstream `5090ef288` with source dirs matching the
  working tree; committed on `master` and pushed to `fork/master`.

### 2026-12-26 — fix Vulkan map_count leak on long Muse sessions (patch 0026)

- Repeat `std::bad_alloc` / Vulkan OOM on the production `.104` server running `d57920747`
  was traced read-only to `vm.max_map_count = 65530` exhaustion: `/proc/<pid>/maps` had 53408
  lines, 51283 of them separate 4 KiB `/dev/dri/renderD128` mappings, and grew about 54 per
  10 s of generation while idle stayed flat; RAM and GTT were not exhausted (`MemAvailable`
  ~1.9 GB, `gtt_used` ~12.3/15.9 GB).
- Root cause in `ggml/src/ggml-vulkan/ggml-vulkan.cpp`: `vk_graphs_retired` captures were
  freed only by `ggml_vk_graph_cleanup()` via `ggml_backend_vk_synchronize()`, while the DFlash
  draft context with device-side embedding rows never calls backend synchronize. Its adaptive
  graph shapes retired captures forever; its command pool (`ctx->compute_cmd_pool`), retained
  `gc.contexts`, timeline semaphores and events also only reset in graph cleanup.
- Patch 0026:
  - `ggml_vk_synchronize()` now frees `vk_graphs_retired` after the queue fence wait and clears
    `in_flight` on cached graphs except `active_capture_graph`, so captured graphs replay again
    after host readback.
  - `ggml_vk_graph_maybe_trim()` at both graph-compute exit paths runs synchronize + full graph
    cleanup when `vk_graphs_retired.size() >= 16` or `gc.contexts.size() >= 256`, bounding
    contexts that never call backend synchronize (DFlash draft).
  - No CLI flags or format changes; patch exported as
    `patches/0026-vulkan-free-retired-graphs-and-command-pools-between-syncs.patch`.
- Verification: local Vulkan-enabled build (`cmake -B build-vk -DGGML_VULKAN=ON`, target
  `ggml-vulkan`) compiles with rc=0 on Mesa RADV `AMD Radeon 760M`; patch series 0001-0026
  replays cleanly with `git am` on upstream `5090ef288`, and `ggml-vulkan.cpp` matches `master`.
  `.104` and `.105` full `cmake --build build -j8` rebuilt rc=0 after syncing `bd84bd2e7`.
  `.105` `ggml-rpc-server` restarted (PID 27626, v12.2.0, log
  `/home/nik/tmp/ggml-rpc-server-50052.log`); `.104` `llama-server` started detached via
  `/home/nik/tmp/start_llama_104.sh` (PID 27086, log `/home/nik/tmp/llama-server-8080.log`) with
  the exact production env/config (`cram 512`, `GGML_VK_ALLOW_SYSMEM_FALLBACK=0`,
  `GGML_VK_MAX_NODES_PER_SUBMIT=500`, DFlash adaptive 0.30/0.50), loaded model and listening on
  `:8080`. Initial idle maps: `.104` 522 total / 73 dri, `.105` 390 / 67 (down from 53408 /
  51283 before restart).
- Live check on the restarted `.104`: 30 short chat requests (~1.7k generated tokens) moved
  `/proc/27086/maps` from 522/73 to 1833-1973/~1000-1121 dri after the 256-entry live graph
  cache filled, then maps fluctuated within that range (no monotonic growth; the old binary
  grew +54 maps/10 s to 53408 absent cleanup). The retained small mappings match cached graph
  resources (~250 x 80 KiB, ~250 x 16 KiB, ~490 x 4 KiB), far below `vm.max_map_count=65530`.
  Server remains running with log `/home/nik/tmp/llama-server-8080.log`; production prompt
  cache and checkpoints were left intact.
- Existing local tests were not rerun because the change is Vulkan-only. Note the local focused
  RADV smoke test did not reproduce the production map growth on the 760M device, so the live
  `.104` session remains the deciding check.
- Follow-up 2026-12-27: the 70,884-token session that ran until 20:53 grew `.104` `/proc/27086/maps`
  to 18,881 total / 17,430 `/dev/dri`, so patch 0026 alone did not bound the live `vk_graphs`
  cache: 256 retained captures on BC-250 cost roughly 65 small /dev/dri mappings each.
  At ~01:39 the `.105` RPC worker crashed during a new 10,509-token prompt prefill; the `.104`
  log (`/home/nik/tmp/llama-server-8080.log.prev`) ends with
  `recv failed (bytes_recv=0, size_to_recv=8)` and
  `ggml-rpc.cpp:919: Remote RPC server crashed or returned malformed response`, followed by a
  gdb backtrace. The old worker log was overwritten on restart, but both processes had the
  same unbounded capture-cache mapping growth.
- Patch 0027: lower `VK_MAX_CACHED_GRAPHS` from 256 to 128 and evict cached graph captures
  unused for more than 512 graph lookups in `ggml_vk_graph_cleanup()` while the queue is idle,
  freeing their command/descriptor pools. No graph format, disk cache or CLI changes; active
  graphs of the current computation stay cached (cap 128, age 512 lookups).
- Verification: patch series 0001-0027 replays cleanly on upstream `5090ef288` and
  `ggml-vulkan.cpp` matches `master`; local synthetic 300-distinct-graph test on RADV 760M:
  `/dev/dri` mappings 778 with cap 256 -> 394 with cap 128; `.104`/`.105` full builds rc=0.
  Restarted `.105` worker (PID 26546) and `.104` server (PID 5574, old log rotated to
  `/home/nik/tmp/llama-server-8080.log.prev`). Long-context check: existing slot-0 request
  prefilled 71,162 tokens at ~145-172 t/s, saved 835.988 MiB to disk cache, then continued
  generation; after prefill `/proc` maps were `.104` 1,675 total / 921 dri and `.105` 1,405 /
  847 dri (versus 18,881 / 17,430 after the previous 70k session). Server and worker healthy.

### 2026-12-28 — smart disk prompt cache writes and lazy idle-slot eviction

- Problem: production `.104` wrote ~12.5 GB in 97 min and `nvme smart-log` shows 20% wear.
  The 5-minute autosave force rewrote full 0.5-1.5 GB states after nearly every turn, and
  unified KV cleared idle slots on each new task even when the state was only a few tokens
  behind the saved disk entry.
- Changes in commit `e17b42edb` / patch 0028 (source synced and built on `.104`/`.105`):
  - new `--cache-disk-save-step N` (`LLAMA_ARG_CACHE_DISK_SAVE_STEP`, default 0 = adaptive):
    full state writes need `clamp(tokens/8, 8192, 32768)` new tokens since the best saved prefix
    (or the fixed N when set). A longer saved prompt that starts with the current prompt makes
    the write unnecessary (`covered` skip).
  - `--cache-disk-autosave`: removed the 5-minute deferred force save; autosave now obeys the
    save step. `--shutdown-drain`/destroy still forces one final flush.
  - lazy idle slots: `cache_idle_slots()` clears a unified-KV idle slot only when its state is
    saved to RAM/disk/covered; unsaved idle cells stay live until decode pressure or prompt
    restore needs them. `try_clear_idle_slots()` picks the LRU idle slot and saves it first;
    `update_prompt_cache()` can evict unshared idle slots one by one for a restore even with
    `--no-cache-idle-slots`.
  - metrics: `prompt_cache_disk_skips_total{reason="step"|"covered"}`.
- Verification: local `test-server-component` 87 tests / 530 assertions / 0 failures (new
  `save_step` assertions), local `llama-server` built; source synced to `.104`/`.105`, both built
  (`llama-server` + `ggml-rpc-server`), `.104` `test-server-component` 87/530 pass. Running
  production server on `.104` was left untouched (old PID still serving); live A/B with the new
  flags and restart still to be run. Exported as patch 0028.

### 2026-12-28 — live cache tests on `.104`, shutdown save gating fix

- Restarted `.104` with the new build and updated `/home/nik/tmp/start_llama_104.sh`
  (`Q5_K_XL`, `-c 400000`, `-ts 550,450`, `-cram 512`, `--no-cache-idle-slots`,
  `--cache-disk-autosave`, no `--cache-ckpt-disk`). Old process had written ~20 GB total.
- Tests against `http://127.0.0.1:8080`, `Muse-Glimmer-1.5-30B-UD-Q5_K_XL` + dflash:
  - 9000-token prompt: PP 140 t/s (64 s), slot picked by LRU; autosave wrote one 435 MB
    file (415 MiB: target 139, draft 40, 2 checkpoints 236) in 2.2 s, 190 MiB/s.
  - same prompt + 4 tokens: slot hit by LCP, `cache_n=9000`, 4 tokens in 173 ms;
    `write_bytes` and disk sectors did not change (step skip).
  - unrelated 2000-token prompt on slot 0: 119-143 t/s, slot 0 stayed live, no disk file
    (2k < 8192 step), only 8 KB process writes; then 9004-token prompt on slot 1 reused
    `cache_n=9004`, 1 token in 0.8 s, no writes. `--no-cache-idle-slots` kept both slots.
  - restart restore: 9005-token state loaded from disk in 807 ms (297 MiB, 368 MiB/s),
    1 token eval; `write_bytes` +4 KB, disk write sectors unchanged.
- Found shutdown bypass: `flush_prompt_cache()` saved slots to the 512 MiB RAM cache and
  `server_prompt_cache::flush_to_disk()` called `disk.save()` unconditionally, so a 5-token
  growth rewrote ~300 MB on graceful stop; `pop_oldest()` had the same un-gated path.
- Fix: shared `server_prompt_cache_disk::skip_save()` used by both `save()` and
  `save_from_context()` (same name, longer-prefix coverage, save_step unless force);
  shutdown flush no longer forces step bypass. Exact existing file marks skipped+covered.
  Tests updated (87 tests / 548 assertions) with step/covered/force save assertions.
- Re-test with fixed binary: graceful shutdown after 9006-token prompt wrote only 56 KB
  (no state file rewrite), vs ~316 MB before the fix.

### 2026-12-28 - patch 0028 export, upstream df263f8d2 sync, 300k test and SSD writes

- Committed disk-cache write gating as `e17b42edb` (`server : gate disk prompt cache writes by
  token growth`) and exported patch 0028 (`--cache-disk-save-step`, adaptive
  `clamp(tokens/8, 8192, 32768)`, covered skip, gating for RAM spills/shutdown flush/autosave/live
  streaming, lazy LRU idle-slot eviction, `step`/`covered` metrics + tests). Recorded patch 0028
  in `FLOW.md` and `patches/README.md` (`c4a647634`) and pushed `fork`.
- Fetched upstream `df263f8d2` (48 commits after `5090ef288`, including upstream server disk prompt
  cache changes and `llama_moe_cache` disk-backed host cache). Replayed all 28 patches with
  `git am -3` on `sync/upstream-df263f8d2`; resolved conflicts in 0006/0007 (kept both upstream
  `--act-type` and `--cache-type-k/v-swa`) and 0013 (kept upstream `llama_mem_available()` call
  site). Merged into `master` as `f9d392907`; renamed 0024 export to
  `0024-server-autosave-prompts-drain-shutdown-and-smooth-disk-cache-io.patch`; re-exported
  0001-0028 against `df263f8d2`; verified clean replay in `/tmp/opencode/verify-df263`
  (`AM_RC=0`, 28 commits, code tree identical). Updated `patches/README.md` base and verification
  (`361fef9b6`, pushed `fork`).
- Reset `.104` and `.105` to `361fef9b6` and rebuilt (`llama-server` + `test-server-component` on
  `.104`; `llama-server` + `ggml-rpc-server` on `.105`). Local `test-server-component` 88 tests /
  557 assertions / 0 failures; `.104` same 88/557/0; local `test-arg-parser` OK;
  `test-llama-mmap` 7 tests / 493 assertions / 0 failures / 1 skipped.
- Updated `/home/nik/tmp/start_llama_104.sh`: `-c 330000` (was 400000) and
  `--cache-disk-max-size 16384` (was 8192), other flags unchanged (Q5_K_XL + dflash,
  `-np 2 -kvu -fa on -ctxcp 2 -cms 8192 -cram 512 --cache-prompt --no-cache-idle-slots
  --cache-disk-autosave -cvram 1024 --shutdown-drain 15 --load-readahead 128`,
  `--rpc 192.168.1.105:50052 -sm layer --device RPC0,Vulkan0 -ts 550,450`, no
  `--cache-ckpt-disk`). Startup: `n_ctx_slot = 330240`, `kv_unified = true`, disk cache
  7416.227 MiB (4 prompts + 7 old-compat files); model loaded, health 200 after ~77-79 s.
- 300k-token test on `.104` (300000 repeated tokens, `/completion` `n_predict=1`, `temperature=0`,
  `cache_prompt=true`, background `/tmp/monitor_104.py` 10 s samples):
  - Prefill 300000 tokens in 3446.32 s (57m26s), average 87.05 t/s; throughput declined smoothly
    from ~152 t/s early to ~87 t/s at 300k context. Total request 3447.27 s.
  - During prefill, server process `write_bytes` stayed ~315 KB (from 12 KB) and the cache dir
    was unchanged; health latency mostly 0.7-2.9 ms (one 412.1 ms spike at 17:11:19 during
    checkpoint/state write). Monitor: MemAvailable min 957 MiB, GTT max 13.69 GB, VRAM max 511 MB,
    inference RSS ~0.34 GB (new server startup mapping peak 5.4 GB), no OOM.
  - At task completion, autosave wrote one 2,501,347,232 B file (2385.471 MiB: target 2104.773,
    draft 43.457, checkpoints 236.096 = 2 x 118.048) in 16.39 s = 145.5 MiB/s. Server process
    `write_bytes` reached 2,501,967,872 B (~2.50 GB). pswpout increased by 57,599 pages
    (~225 MiB) during the save (page-cache pressure pushed anonymous pages to swap); disk sectors
    grew 6,696,472 (3.27 GB) over the whole test including swap and an unrelated active `wget`
    download.
  - Follow-up prompt 300000 + 4 suffix tokens: `cache_n=300000`, `prompt_n=4`, 425 ms (106 ms per
    token at 300k attention), `write_bytes` +4 KB, no cache file rewrite (step skip).
  - Unrelated 2000-token prompt on slot 1 restored its 329 MiB state from disk in 547 ms while
    slot 0's 300k prompt stayed live (`--no-cache-idle-slots`); exact skip touched the file mtime
    only (+8 KB process writes). Returning to slot 0 with +1 token: `cache_n=300004`,
    `prompt_n=1`, 216 ms, no disk writes.
  - Graceful stop after 300k prompt did not rewrite the 2.5 GB state (shutdown log hit
    `skip_save` exact match; second stop after restore moved 128 disk sectors / 64 KB).
  - Restart + restore: server health after 77 s; sending the exact 300000-token prompt loaded
    the 2385.471 MiB state from disk in 12.027 s (198.3 MiB/s) and
    served with `cache_n=299999`, `prompt_n=1` in 13.19 s total, `write_bytes` +4 KB, no disk
    write. This reduces the 57-minute prefill to ~13 s across restarts.
  - Cleanup: removed 3 test cache entries (300k 2.5 GB `d044...`, 9k `956e...`, 2k `544b...`);
    remaining user cache 7416.227 MiB. Restarted clean server (PID 5924, both slots idle).
- SSD wear findings: idle llama-server writes ~16 KiB / 10 s; main observed writers were external:
  `/var/log/cyan-skillfish-governor-smu.log` (~169 MB, growing, root service with `--verbose`;
  disable verbose/truncate needs root), an interactive shell with ~69 GB lifetime `write_bytes`,
  and an active `wget` of a Qwen4 GGUF into `/home/nik/models` during the test. Swap observed
  225 MiB written during the 2.5 GB cache save; consider lowering `vm.swappiness` or tuning memory
  headroom with root. No passwordless `doas`, so these host tweaks were not applied.
- Remaining: long-term real-usage write monitoring (expected one full state per >=32768 token
  growth at 300k context, plus no writes on small extensions or exact restores); optional cleanup
  of 7 old-compat files (~3.2 GiB) in cache dir; governor log verbose disable + truncate; `.105`
  disk 95% full cleanup; `fstrim -av`.

### Earlier history (compressed)

- Fixed RPC tensor-split UAF and internal top-k serialization (patch 0001); layer split + RPC
  flags tuned; `-ub` tradeoffs; Q8 PLE recommended.
- Added split-K patch 0002 (+35% target shape), diverse warmup 0003 (+33% first pp), device
  checkpoints 0004/0005 (73 MiB ~37 ms, async eviction), upstream syncs to `ce045362e`,
  `e922afc6e`, `8f3abefc7`, SWA cache types PR #35154 (0006-0008), FA shmem staging PR #28507
  narrowed to UMA (0009).
- Measured Muse slider: `-ts 470,530` + `LLAMA_DFLASH_DEV=0` = 163.8 pp / 32.6 tg; Q8 draft
  official; reasoning_effort verified; reasoning slowness traced to full DFlash block without
  p_min; recommended p_min 0.5 / n_max 7.
- Research sweep of issues/PRs/community docs recorded in section 5 plan; top future code
  candidates: #27332 density gate, #33976 PLE cache, #34419 short get_rows, #34109 adaptive
  DFlash, #34454 async upload; operational: `rpc-server -c`, TTM check, 2.5GbE, `-cram` cap.

---

## 12. How to update this file

- After every non-trivial action, add a dated entry under "Session log" with: what changed,
  commit/patch, host build status, exact tests/measurements, and what remains unverified.
- Update the "Current repository and host state" section when HEAD or host state changes.
- Mark plan items as DONE / REJECTED with commit/issue and numbers; keep rejected items in dead
  ends so future sessions do not repeat them.
- Record exact commands only when verified on these hosts; mark stale/old branch commands clearly.
- Keep this file in English and commit it with the rest of the docs (`docs : ...`), push `fork`,
  and deliver the bundle to both hosts when source or patch docs change.
