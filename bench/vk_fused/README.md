# vk_fused microbench

Minimal standalone Vulkan compute bench for Q5_K GEMV experiments on BC-250/gfx1013.

Build on `.104`:
```
cd bench/vk_fused
g++ -O2 -std=c++17 bench_vk.cpp -lvulkan -o bench_vk
glslc -O --target-env=vulkan1.1 -DN_TOK=1 -DROWS=4 shaders/q5k_gemv_v6.comp -o q5k_gemv_v6_n1_r4.spv
glslc -O --target-env=vulkan1.1 -DN_TOK=4 -DROWS=4 shaders/q5k_gemv_v6.comp -o q5k_gemv_v6_n4_r4.spv
# run (REPACK=2 -> v6 180 B layout; no REPACK -> original 176 B for v3)
REPACK=2 VK_REPS=10 ./bench_vk q5k_gemv_v6_n1_r4.spv 1 19968 6656 4
REPACK=2 VK_REPS=10 ./bench_vk q5k_gemv_v6_n4_r4.spv 4 19968 6656 4
```
`ggml_ref.cpp` links the repo `libggml` + Vulkan backend and measures the same shapes through
`ggml_mul_mat` (see `RESULTS.md`).

Environment variables used by the experimental harness:
- `REPACK=0..7` selects the weight repack layout matching the shader under test;
- `V8=1` / `V12=1` select descriptor/grid mapping for v8/v12 stream layouts;
- `VK_REPS=N` records N dispatches per submit to amortize launch overhead.

See `RESULTS.md` for the measured table and gate decision.
