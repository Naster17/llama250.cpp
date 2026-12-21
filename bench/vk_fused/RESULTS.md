# BC-250 fused Vulkan microbench — results (2026-12-21)

Standalone Vulkan C++/GLSL microbench, built and run on `.104` (`AMD BC-250 (RADV GFX1013)`,
40 CU, 16 GiB UMA, Mesa 26.1.6, Vulkan 1.4.354).

## Method

- `bench_vk.cpp`: raw Vulkan compute harness, storage buffers in UMA, push constants,
  `VK_EXT_subgroup_size_control` forcing **subgroup size 32** (RADV default here is 64), CPU
  Q5_K reference validation, warm buffers, median/mean timing. Single-dispatch mode includes
  queue-submit/wait overhead (~0.017 ms measured with an empty shader); `VK_REPS=10` gives
  kernel-dominated timing.
- `ggml_ref.cpp`: same host, same generated random Q5_K matrix, `ggml_mul_mat` through the
  current `ggml-vulkan` backend (`ggml_backend_graph_compute` + synchronize).
- Matrix: `M=19968 K=6656` (Muse FFN up projection), Q5_K weights; activations F32.
- Repacking is done once on the host before upload; the CPU reference validates against the
  original Q5_K blocks (`max_rel <= 4e-5`, FP accumulation only).
- exp shaders kept for reproducibility; the winners are `q5k_gemv_v6.comp` (repacked 180 B/block)
  and `q5k_gemv_v3.comp` / `q5k_gemv_v5.comp` (176 B/block, no/minimal repack).

## Measured timings

| Kernel | Layout | n | Rows/wave | Tensor reps | Single dispatch | vs ggml-vulkan |
|---|---|---:|---:|---:|---:|---:|
| `ggml-vulkan` MUL_MAT | original | 1 | 2 | — | 0.284 ms | baseline |
| `ggml-vulkan` MUL_MAT | original | 4 | 2 | — | 0.477 ms | baseline |
| custom group | original | 1 | 1 | 10 | 0.326 ms | -15% |
| custom v3 | original 176 B | 1 | 4 | 10 | 0.302 ms | -6% |
| custom v5 | qh repack 176 B | 1 | 4 | 10 | 0.274 ms | ~0% |
| **custom v6** | pair+qh repack 180 B | 1 | 4 | 10 | 0.274 ms | ~0% (single 0.313 ms, -10%) |
| custom v12 | stream+vector batch | 1 | 1 | 10 | 0.281 ms | ~0% |
| custom v6 | pair+qh repack 180 B | **4** | **4** | 10 | **0.329 ms** | **+22% (single 0.370 vs 0.477 ms)** |
| custom v5 | qh repack 176 B | 4 | 4 | 10 | 0.389 ms | +12% |
| custom v3 | original 176 B | 4 | 4 | 10 | 0.407 ms | +8% |

### Target batch shape sweep (single dispatch, `M=19968 K=6656`)

The server target model processes `1 + n_draft` tokens per active slot per verification
round; with `-np 2` and `n_max=3`, batch width `n` can be 1–8. Measured on the same harness:

| n | ggml-vulkan | custom v6 R4 | gain |
|---:|---:|---:|---:|
| 1 | 0.284 ms | 0.313 ms | −10% |
| 2 | 0.323 ms | 0.322 ms | ~0% |
| 3 | 0.381 ms | 0.344 ms | +10% |
| 4 | 0.477 ms | 0.370 ms | +22% |
| 6 | 0.682 ms | 0.490 ms | +28% |
| 8 | 0.811 ms | 0.577 ms | +29% |
| 9 | 1.169 ms | — | — |

ggml-vulkan DMMV degrades badly as `n` grows; the custom 4-row/4-token-per-wave structure
amortizes weights across rows and tokens. Note n=9 exceeds `mul_mat_vec_max_cols=8` and falls
back to `mul_mm` in ggml (0.9–1.2 ms); with two slots × 4 tokens the maximum needed is n=8.

Reference prefill (ggml-vulkan, unchanged): `m=19968 n=512 k=6656` 13.98 ms (~9.8 TFLOP/s,
near the BC-250 FP32 peak), `m=6656 n=512 k=19968` 20.58 ms. No custom prefill GEMM was
implemented; there is no obvious headroom in that path without matrix accelerators.

## Findings

- **n=1 decode is already near the gfx1013 practical limit.** Pure read of the 91 MB weights
  takes 0.211 ms (433 GB/s); ggml-vulkan takes 0.284 ms. A custom Q5_K GEMV reaches 0.274 ms
  kernel time (~2% under ggml), not the required +15-20%. Probe kernels show why:
  - one 128 B per-block `qs` load with 52 B block header holes: 0.263 ms;
  - split per-block streams: 0.267 ms (memory instruction/transaction bound, not DRAM bytes);
  - vectorized 512 B batch-4 stream layout (`v8`/`v12`): compute/issue bound at ~0.28 ms;
  - large per-block streams do not help because the scalar unpack/convert/FMA work becomes
    the limiter at ~0.27 ms.
- **n=4 decode wins clearly: ~22% faster** (`0.370 ms` single vs `0.477 ms` ggml-vulkan,
  `0.329 ms` amortized vs ggml ~0.46). The win comes from processing **4 rows x 4 tokens per
  wave** with weights loaded once and activation/dot work factorized over the row batch, plus
  the pair+qh repacked layout. This is exactly the target-model batch shape for speculative
  decoding with `n_max=3` (1 + 3 draft tokens -> 4 columns) used by Muse DFlash2.
- **Repacked layout cost:** v6 block is 180 B vs 176 B (+2.3% weight memory, ~+0.45 GiB for
  Q5_K_XL); v5 qh-only repack is 176 B and still gives ~+12% at n=4.
- **LoRA fusion** has not been microbenched yet; previous end-to-end diagnosis says runtime
  rank-1 LoRA costs ~8-10% tg (105 adapters). This remains the next kernel target after the
  n=4 decision, together with SWA/global FlashAttention.

## Gate decision

- Main matmul gate (+15-20%) is **not met for n=1 or prefill**. Do not replace the general
  `MUL_MAT` path or write a new engine.
- The **n=4..8 paths meet the gate (+22% to +29%)** and match speculative decode. Next step:
  instrument/observe the real Muse DFlash2 target batch width (1+draft per active slot; 1–4
  single stream, up to 8 with two slots), then prototype the v6 repacked kernel for N=1..8
  behind an env/BC-250 flag in `ggml-vulkan`; A/B `test-backend-ops` Q5_K and Muse tg. If single
  stream is dominated by n=1–2, the gain is small; two-stream `-np 2` is the main payoff.

## Follow-up (2026-12-21): live batch trace + integrated prototype rejected

Live `GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_FREQUENCY=1000000` trace of the real Muse
Q5_K_XL + LoRA + DFlash2 server on `.104` (local Vulkan0 only, `-ts 570,430`):
- single request: verification batch is **n=2 or n=4** (n=4 dominant, no n=3 in the trace);
- two parallel requests (`-np 2`): batch is **n=7 or n=8** (mixed draft lengths);
- local Vulkan matmuls are a **mixed quant model**, not pure Q5_K:
  q4_K 12.6%, **q5_K 46.9%**, q6_K 38.4%, q8_0 2.1% of logged matmul time (single stream).

A temporary `GGML_VK_Q5K_BATCH` prototype (original 176 B layout, 128 threads = 4 wave32
subgroups, `ROWS=8`, `N_TOK=4..8`, no repack) was integrated into `ggml-vulkan`:
- `test-backend-ops`: all 94 Q5_K cases passed; n=5/n=8 subset 35/35 passed.
- Same-backend repeated-graph measurement (amortizes launch/sync properly):
  n=4 0.496 → 0.455 ms (**+9%**), n=7 0.775 → 0.607 ms (**+22%**),
  n=8 0.844 → 0.632 ms (**+25%**).
- End-to-end Muse (`-c 65536`, 160 output tokens, same prompt/seed):
  single 15.00 → 15.13 tg (+0.9%); parallel a 11.07 → 11.02, b 13.52 → 13.77;
  draft acceptance unchanged (0.642 / 0.717). No measurable speedup.
- Why: the local `.104` q5_K kernel is only roughly **9% of wall time** (166 × ~0.455 ms ≈
  75 ms per 12-token run at ~15 tg); layer-split RPC (`-ts 570,430`) and remote compute
  dominate. Earlier "+17-22% at n=4" figures compared kernel-only reps against a single
  dispatch that includes graph/sync overhead; the fair integrated gain for original layout
  at n=4 is +9%, and even a repacked v6 (+~18% at n=4, +2.3% weight memory) would yield only
  ~1.6% end-to-end.

**Decision:** the n=4..8 kernel meets the isolated n>=7 kernel gate but **fails the
end-to-end 10-15% gate**. Prototype reverted; no llama.cpp code change kept. Further local
Q5_K kernel work is not worthwhile for the RPC layer-split workload. The remaining wall-time
levers are RPC transport/remote-compute balance (e.g. 2.5GbE or reduced RPC serialization),
all-quant local kernels on both hosts only as a <2% incremental item, and SWA/global
attention if it can be shown to be on the critical path.
