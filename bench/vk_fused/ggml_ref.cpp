#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <chrono>
#include <algorithm>

static uint16_t f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t exp = ((x >> 23) & 0xff) - 127 + 15;
    uint32_t mant = x & 0x7fffff;
    if (exp <= 0) { if (exp < -10) return (uint16_t)sign; exp += 10; mant = (mant | 0x800000) >> (14 - exp); return (uint16_t)(sign | ((mant + 1) >> 1)); }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00);
    uint32_t h = (uint32_t)exp << 10 | (mant >> 13);
    h += (mant >> 12) & 1;
    return (uint16_t)(sign | h);
}

static void fill_q5k(std::vector<uint8_t>& data, size_t nblocks, uint64_t seed) {
    struct Block { uint16_t d, dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
    static_assert(sizeof(Block) == 176, "q5k block size");
    data.resize(nblocks * sizeof(Block));
    Block* b = reinterpret_cast<Block*>(data.data());
    uint64_t s = seed;
    auto rnd = [&]() -> uint32_t { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)s; };
    for (size_t i = 0; i < nblocks; i++) {
        b[i].d = f32_to_f16(0.01f);
        b[i].dmin = f32_to_f16(0.002f);
        for (int j = 0; j < 12; j++) b[i].scales[j] = (uint8_t)rnd();
        for (int j = 0; j < 32; j++) b[i].qh[j] = (uint8_t)rnd();
        for (int j = 0; j < 128; j++) b[i].qs[j] = (uint8_t)rnd();
    }
}
static void fill_f32(std::vector<float>& v, size_t n, uint64_t seed) {
    v.resize(n); uint64_t s = seed;
    auto rnd = [&]() -> uint32_t { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)s; };
    for (size_t i = 0; i < n; i++) v[i] = ((int32_t)(rnd() >> 16) - 32768) / 32768.0f;
}

struct Result { double avg_ms; double max_ms; };
static Result bench(ggml_backend_t backend, ggml_context* ctx, ggml_cgraph* gf, ggml_tensor* out, int warm, int iters) {
    for (int i = 0; i < warm; i++) {
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) { fprintf(stderr, "compute failed\n"); exit(1); }
    }
    ggml_backend_synchronize(backend);
    std::vector<double> ts; ts.reserve(iters);
    for (int i = 0; i < iters; i++) {
        auto t0 = std::chrono::steady_clock::now();
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) { fprintf(stderr, "compute failed\n"); exit(1); }
        ggml_backend_synchronize(backend);
        auto t1 = std::chrono::steady_clock::now();
        ts.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    double sum = 0, mx = 0; for (double v : ts) { sum += v; mx = std::max(mx, v); }
    return {sum / ts.size(), mx};
}

int main(int argc, char** argv) {
    int dev = 0;
    if (argc > 1) dev = atoi(argv[1]);
    printf("Vulkan device count: %d\n", ggml_backend_vk_get_device_count());
    char desc[256] = {};
    ggml_backend_vk_get_device_description(dev, desc, sizeof(desc));
    printf("Device %d: %s\n", dev, desc);
    ggml_backend_t backend = ggml_backend_vk_init(dev);
    if (!backend) { fprintf(stderr, "vk init failed\n"); return 1; }
    struct Shape { int M, K, N; const char* name; };
    Shape shapes[] = {
        {19968, 6656, 512, "prefill_up  m=19968 n=512 k=6656"},
        {6656, 19968, 512, "prefill_down m=6656 n=512 k=19968"},
        {19968, 6656, 1,   "decode_up   m=19968 n=1 k=6656"},
        {19968, 6656, 4,   "decode_up4  m=19968 n=4 k=6656"},
    };
    for (auto &sh : shapes) {
        size_t nblocks = (size_t)sh.M * (sh.K / 256);
        std::vector<uint8_t> wdata; fill_q5k(wdata, nblocks, 0x12345678ULL + sh.K + sh.N);
        std::vector<float> bdata; fill_f32(bdata, (size_t)sh.K * sh.N, 0x9abcdefULL + sh.M);
        ggml_init_params ip = { ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, true };
        ggml_context* ctx = ggml_init(ip);
        ggml_tensor* a = ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_K, sh.K, sh.M);
        ggml_tensor* b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, sh.K, sh.N);
        ggml_tensor* c = ggml_mul_mat(ctx, a, b);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, c);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buf) { fprintf(stderr, "alloc failed\n"); return 1; }
        ggml_backend_tensor_set(a, wdata.data(), 0, wdata.size());
        ggml_backend_tensor_set(b, bdata.data(), 0, bdata.size()*sizeof(float));
        int warm = sh.N > 16 ? 2 : 10;
        int iters = sh.N > 16 ? 8 : 50;
        auto r = bench(backend, ctx, gf, c, warm, iters);
        double bytes = (double)wdata.size() + (double)bdata.size()*4 + (double)sh.M*sh.N*4;
        printf("%-38s avg %.3f ms  min/max? max %.3f ms  eff %.1f GB/s  %s\n", sh.name, r.avg_ms, r.max_ms, bytes / (r.avg_ms*1e-3) / 1e9, ggml_op_desc(c));
        fflush(stdout);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_free(backend);
    return 0;
}
