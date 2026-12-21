#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <chrono>
#include <algorithm>
#include <string>

#define CHECK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { fprintf(stderr, "Vulkan error %d at %s:%d\n", (int)_r, __FILE__, __LINE__); exit(1); } } while(0)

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
static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t x;
    if (exp == 0) { if (mant == 0) x = sign; else { exp = 1; while (!(mant & 0x400)) { mant <<= 1; exp--; } mant &= 0x3ff; x = sign | ((exp + 127 - 15) << 23) | (mant << 13); } }
    else if (exp == 31) x = sign | 0x7f800000 | (mant << 13);
    else x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    float f; memcpy(&f, &x, 4); return f;
}
static void fill_q5k(std::vector<uint8_t>& data, size_t nblocks, uint64_t seed) {
    struct Block { uint16_t d, dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
    static_assert(sizeof(Block) == 176, "q5k block size");
    data.resize(nblocks * sizeof(Block));
    Block* b = reinterpret_cast<Block*>(data.data());
    uint64_t s = seed;
    auto rnd = [&]() -> uint32_t { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)s; };
    for (size_t i = 0; i < nblocks; i++) {
        b[i].d = f32_to_f16(0.01f); b[i].dmin = f32_to_f16(0.002f);
        for (int j = 0; j < 12; j++) b[i].scales[j] = (uint8_t)rnd();
        for (int j = 0; j < 32; j++) b[i].qh[j] = (uint8_t)rnd();
        for (int j = 0; j < 128; j++) b[i].qs[j] = (uint8_t)rnd();
    }
}

static void repack_qh(std::vector<uint8_t>& data) {
    struct Block { uint16_t d, dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
    size_t nb = data.size() / sizeof(Block);
    Block* b = reinterpret_cast<Block*>(data.data());
    for (size_t i = 0; i < nb; i++) {
        uint8_t nq[32];
        for (int lane = 0; lane < 32; lane++) {
            int g = lane >> 3, li = lane & 7;
            uint8_t bits = 0;
            for (int j = 0; j < 4; j++) {
                uint8_t q = b[i].qh[li * 4 + j];
                if (q & (1u << (2 * g))) bits |= (1u << j);
                if (q & (1u << (2 * g + 1))) bits |= (1u << (j + 4));
            }
            nq[lane] = bits;
        }
        memcpy(b[i].qh, nq, 32);
    }
}

static void repack_v6(std::vector<uint8_t>& data, size_t nblocks) {
    struct OrigBlock { uint16_t d, dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
    struct NewBlock { uint32_t dm; uint32_t pairs[4]; uint32_t qh[8]; uint32_t qs[32]; };
    static_assert(sizeof(OrigBlock) == 176, "");
    static_assert(sizeof(NewBlock) == 180, "");
    std::vector<uint8_t> out(nblocks * sizeof(NewBlock));
    const OrigBlock* in = reinterpret_cast<const OrigBlock*>(data.data());
    NewBlock* nb = reinterpret_cast<NewBlock*>(out.data());
    for (size_t i = 0; i < nblocks; i++) {
        uint32_t dm; memcpy(&dm, &in[i].d, 4);
        nb[i].dm = dm;
        uint16_t pairs[8];
        for (int q = 0; q < 8; q++) {
            uint8_t sc, mn;
            if (q < 4) { sc = in[i].scales[q] & 63; mn = in[i].scales[q + 4] & 63; }
            else { sc = (in[i].scales[q + 4] & 0xF) | ((in[i].scales[q - 4] >> 6) << 4);
                   mn = (in[i].scales[q + 4] >> 4) | ((in[i].scales[q] >> 6) << 4); }
            pairs[q] = (uint16_t)((sc & 63) | ((mn & 63) << 6));
        }
        for (int g = 0; g < 4; g++) {
            nb[i].pairs[g] = (uint32_t)pairs[2*g] | ((uint32_t)pairs[2*g+1] << 16);
        }
        uint8_t nq[32];
        for (int lane = 0; lane < 32; lane++) {
            int g = lane >> 3, li = lane & 7;
            uint8_t bits = 0;
            for (int j = 0; j < 4; j++) {
                uint8_t q = in[i].qh[li * 4 + j];
                if (q & (1u << (2 * g))) bits |= (1u << j);
                if (q & (1u << (2 * g + 1))) bits |= (1u << (j + 4));
            }
            nq[lane] = bits;
        }
        memcpy(nb[i].qh, nq, 32);
        memcpy(nb[i].qs, in[i].qs, 128);
    }
    data.swap(out);
}

static void repack_v7(std::vector<uint8_t>& data, size_t nblocks) {
    struct OrigBlock { uint16_t d, dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
    struct NewBlock { uint32_t qh[8]; uint32_t pairs[4]; uint32_t dm; uint32_t qs[32]; };
    static_assert(sizeof(OrigBlock) == 176, "");
    static_assert(sizeof(NewBlock) == 180, "");
    std::vector<uint8_t> out(nblocks * sizeof(NewBlock));
    const OrigBlock* in = reinterpret_cast<const OrigBlock*>(data.data());
    NewBlock* nb = reinterpret_cast<NewBlock*>(out.data());
    for (size_t i = 0; i < nblocks; i++) {
        uint32_t dm; memcpy(&dm, &in[i].d, 4);
        nb[i].dm = dm;
        uint16_t pairs[8];
        for (int q = 0; q < 8; q++) {
            uint8_t sc, mn;
            if (q < 4) { sc = in[i].scales[q] & 63; mn = in[i].scales[q + 4] & 63; }
            else { sc = (in[i].scales[q + 4] & 0xF) | ((in[i].scales[q - 4] >> 6) << 4);
                   mn = (in[i].scales[q + 4] >> 4) | ((in[i].scales[q] >> 6) << 4); }
            pairs[q] = (uint16_t)((sc & 63) | ((mn & 63) << 6));
        }
        for (int g = 0; g < 4; g++) nb[i].pairs[g] = (uint32_t)pairs[2*g] | ((uint32_t)pairs[2*g+1] << 16);
        uint8_t nq[32];
        for (int lane = 0; lane < 32; lane++) {
            int g = lane >> 3, li = lane & 7;
            uint8_t bits = 0;
            for (int j = 0; j < 4; j++) {
                uint8_t q = in[i].qh[li * 4 + j];
                if (q & (1u << (2 * g))) bits |= (1u << j);
                if (q & (1u << (2 * g + 1))) bits |= (1u << (j + 4));
            }
            nq[lane] = bits;
        }
        memcpy(nb[i].qh, nq, 32);
        memcpy(nb[i].qs, in[i].qs, 128);
    }
    data.swap(out);
}

static void repack_v8(std::vector<uint8_t>& data, size_t nblocks, int M, int K) {
    struct OrigBlock { uint16_t d, dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
    static_assert(sizeof(OrigBlock) == 176, "");
    uint32_t nb = (uint32_t)(K / 256);
    uint32_t row_stride = ((nb * 180u + 15u) / 16u) * 16u;
    std::vector<uint8_t> out((size_t)M * row_stride, 0);
    const OrigBlock* in = reinterpret_cast<const OrigBlock*>(data.data());
    for (int row = 0; row < M; row++) {
        uint8_t* rb = out.data() + (size_t)row * row_stride;
        const OrigBlock* rblocks = in + (size_t)row * nb;
        for (uint32_t ib = 0; ib < nb; ib++) {
            const OrigBlock& blk = rblocks[ib];
            uint16_t pairs[8];
            for (int q = 0; q < 8; q++) {
                uint8_t sc, mn;
                if (q < 4) { sc = blk.scales[q] & 63; mn = blk.scales[q + 4] & 63; }
                else { sc = (blk.scales[q + 4] & 0xF) | ((blk.scales[q - 4] >> 6) << 4);
                       mn = (blk.scales[q + 4] >> 4) | ((blk.scales[q] >> 6) << 4); }
                pairs[q] = (uint16_t)((sc & 63) | ((mn & 63) << 6));
            }
            memcpy(rb + nb * 160u + ib * 16u, pairs, 16);
            uint32_t dm; memcpy(&dm, &blk.d, 4);
            memcpy(rb + nb * 176u + ib * 4u, &dm, 4);
            for (uint32_t sub = 0; sub < 8; sub++) {
                uint8_t nib_bytes[16];
                uint32_t hbits = 0;
                auto q4 = [&](int l) -> uint8_t {
                    uint8_t qb = blk.qs[(sub >> 1) * 32 + l];
                    return (sub & 1) ? (uint8_t)(qb >> 4) : (uint8_t)(qb & 0xF);
                };
                auto hb = [&](int l) -> uint32_t {
                    return (blk.qh[l] >> sub) & 1u;
                };
                for (int t = 0; t < 4; t++) {
                    uint8_t hbyte = 0;
                    for (int j = 0; j < 4; j++) {
                        uint8_t lo = q4(8*t + j);
                        uint8_t hi = q4(8*t + 4 + j);
                        nib_bytes[t * 4 + j] = (uint8_t)(lo | (hi << 4));
                        hbyte |= (uint8_t)(hb(8*t + j) << j);
                        hbyte |= (uint8_t)(hb(8*t + 4 + j) << (4 + j));
                    }
                    hbits |= (uint32_t)hbyte << (t * 8);
                }
                memcpy(rb + ib * 128u + sub * 16u, nib_bytes, 16);
                memcpy(rb + nb * 128u + ib * 32u + sub * 4u, &hbits, 4);
            }
        }
    }
    data.swap(out);
}

static void repack_v9(std::vector<uint8_t>& data, size_t nblocks, int M, int K) {
    struct OrigBlock { uint16_t d, dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
    static_assert(sizeof(OrigBlock) == 176, "");
    uint32_t nb = (uint32_t)(K / 256);
    uint32_t row_stride = ((nb * 180u + 15u) / 16u) * 16u;
    std::vector<uint8_t> out((size_t)M * row_stride, 0);
    const OrigBlock* in = reinterpret_cast<const OrigBlock*>(data.data());
    for (int row = 0; row < M; row++) {
        uint8_t* rb = out.data() + (size_t)row * row_stride;
        const OrigBlock* rblocks = in + (size_t)row * nb;
        for (uint32_t ib = 0; ib < nb; ib++) {
            const OrigBlock& blk = rblocks[ib];
            // qs stream
            memcpy(rb + ib * 128u, blk.qs, 128);
            // qh repacked lane bytes
            uint8_t nq[32];
            for (int lane = 0; lane < 32; lane++) {
                int g = lane >> 3, li = lane & 7;
                uint8_t bits = 0;
                for (int j = 0; j < 4; j++) {
                    uint8_t q = blk.qh[li * 4 + j];
                    if (q & (1u << (2 * g))) bits |= (1u << j);
                    if (q & (1u << (2 * g + 1))) bits |= (1u << (j + 4));
                }
                nq[lane] = bits;
            }
            memcpy(rb + nb * 128u + ib * 32u, nq, 32);
            // pairs
            uint16_t pairs[8];
            for (int q = 0; q < 8; q++) {
                uint8_t sc, mn;
                if (q < 4) { sc = blk.scales[q] & 63; mn = blk.scales[q + 4] & 63; }
                else { sc = (blk.scales[q + 4] & 0xF) | ((blk.scales[q - 4] >> 6) << 4);
                       mn = (blk.scales[q + 4] >> 4) | ((blk.scales[q] >> 6) << 4); }
                pairs[q] = (uint16_t)((sc & 63) | ((mn & 63) << 6));
            }
            uint32_t pw[4];
            for (int gg = 0; gg < 4; gg++) pw[gg] = (uint32_t)pairs[2*gg] | ((uint32_t)pairs[2*gg+1] << 16);
            memcpy(rb + nb * 160u + ib * 16u, pw, 16);
            uint32_t dm; memcpy(&dm, &blk.d, 4);
            memcpy(rb + nb * 176u + ib * 4u, &dm, 4);
        }
    }
    data.swap(out);
}

static void repack_v10(std::vector<uint8_t>& data, size_t nblocks, int M, int K) {
    struct OrigBlock { uint16_t d, dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
    static_assert(sizeof(OrigBlock) == 176, "");
    uint32_t nb = (uint32_t)(K / 256);
    size_t qs_sz = (size_t)M * nb * 128, qh_sz = (size_t)M * nb * 32;
    size_t p_sz = (size_t)M * nb * 16, d_sz = (size_t)M * nb * 4;
    std::vector<uint8_t> out(qs_sz + qh_sz + p_sz + d_sz, 0);
    uint8_t* qs_out = out.data();
    uint8_t* qh_out = qs_out + qs_sz;
    uint8_t* p_out = qh_out + qh_sz;
    uint8_t* d_out = p_out + p_sz;
    const OrigBlock* in = reinterpret_cast<const OrigBlock*>(data.data());
    for (int row = 0; row < M; row++) {
        const OrigBlock* rblocks = in + (size_t)row * nb;
        for (uint32_t ib = 0; ib < nb; ib++) {
            const OrigBlock& blk = rblocks[ib];
            size_t bi = (size_t)row * nb + ib;
            memcpy(qs_out + bi * 128, blk.qs, 128);
            uint8_t nq[32];
            for (int lane = 0; lane < 32; lane++) {
                int g = lane >> 3, li = lane & 7;
                uint8_t bits = 0;
                for (int j = 0; j < 4; j++) {
                    uint8_t q = blk.qh[li * 4 + j];
                    if (q & (1u << (2 * g))) bits |= (1u << j);
                    if (q & (1u << (2 * g + 1))) bits |= (1u << (j + 4));
                }
                nq[lane] = bits;
            }
            memcpy(qh_out + bi * 32, nq, 32);
            uint16_t pairs[8];
            for (int q = 0; q < 8; q++) {
                uint8_t sc, mn;
                if (q < 4) { sc = blk.scales[q] & 63; mn = blk.scales[q + 4] & 63; }
                else { sc = (blk.scales[q + 4] & 0xF) | ((blk.scales[q - 4] >> 6) << 4);
                       mn = (blk.scales[q + 4] >> 4) | ((blk.scales[q] >> 6) << 4); }
                pairs[q] = (uint16_t)((sc & 63) | ((mn & 63) << 6));
            }
            uint32_t pw[4];
            for (int gg = 0; gg < 4; gg++) pw[gg] = (uint32_t)pairs[2*gg] | ((uint32_t)pairs[2*gg+1] << 16);
            memcpy(p_out + bi * 16, pw, 16);
            uint32_t dm; memcpy(&dm, &blk.d, 4);
            memcpy(d_out + bi * 4, &dm, 4);
        }
    }
    data.swap(out);
}

static void repack_v12(std::vector<uint8_t>& data, size_t nblocks, int M, int K) {
    struct OrigBlock { uint16_t d, dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
    static_assert(sizeof(OrigBlock) == 176, "");
    uint32_t nb = (uint32_t)(K / 256);
    uint32_t nb4 = nb / 4;
    uint32_t row_stride = ((nb * 180u + 15u) / 16u) * 16u;
    std::vector<uint8_t> out((size_t)M * row_stride, 0);
    const OrigBlock* in = reinterpret_cast<const OrigBlock*>(data.data());
    for (int row = 0; row < M; row++) {
        uint8_t* rb = out.data() + (size_t)row * row_stride;
        const OrigBlock* rblocks = in + (size_t)row * nb;
        for (uint32_t ib = 0; ib < nb; ib++) {
            const OrigBlock& blk = rblocks[ib];
            uint32_t b = ib / 4, t = ib % 4;
            // qs: lane word
            for (int lane = 0; lane < 32; lane++) {
                uint32_t qw; memcpy(&qw, blk.qs + lane * 4, 4);
                if (t < 4 && ib < nb4 * 4) {
                    memcpy(rb + b * 512u + lane * 16u + t * 4u, &qw, 4);
                } else {
                    uint32_t lane_t = ib - nb4 * 4;
                    memcpy(rb + nb4 * 512u + lane * 8u + lane_t * 4u, &qw, 4);
                }
            }
            // qh repacked lane bytes
            uint8_t nq[32];
            for (int lane = 0; lane < 32; lane++) {
                int gg = lane >> 3, li = lane & 7;
                uint8_t bits = 0;
                for (int j = 0; j < 4; j++) {
                    uint8_t q = blk.qh[li * 4 + j];
                    if (q & (1u << (2 * gg))) bits |= (1u << j);
                    if (q & (1u << (2 * gg + 1))) bits |= (1u << (j + 4));
                }
                nq[lane] = bits;
            }
            for (int lane = 0; lane < 32; lane++) {
                if (ib < nb4 * 4) {
                    rb[nb * 128u + b * 128u + lane * 4u + t] = nq[lane];
                } else {
                    uint32_t lane_t = ib - nb4 * 4;
                    rb[nb * 128u + nb4 * 128u + lane * 2u + lane_t] = nq[lane];
                }
            }
            // pairs
            uint16_t pairs[8];
            for (int q = 0; q < 8; q++) {
                uint8_t sc, mn;
                if (q < 4) { sc = blk.scales[q] & 63; mn = blk.scales[q + 4] & 63; }
                else { sc = (blk.scales[q + 4] & 0xF) | ((blk.scales[q - 4] >> 6) << 4);
                       mn = (blk.scales[q + 4] >> 4) | ((blk.scales[q] >> 6) << 4); }
                pairs[q] = (uint16_t)((sc & 63) | ((mn & 63) << 6));
            }
            uint32_t pw[4];
            for (int gg = 0; gg < 4; gg++) pw[gg] = (uint32_t)pairs[2*gg] | ((uint32_t)pairs[2*gg+1] << 16);
            for (int gg = 0; gg < 4; gg++) {
                if (ib < nb4 * 4) {
                    memcpy(rb + nb * 160u + b * 64u + gg * 16u + t * 4u, &pw[gg], 4);
                } else {
                    uint32_t lane_t = ib - nb4 * 4;
                    memcpy(rb + nb * 160u + nb4 * 64u + gg * 8u + lane_t * 4u, &pw[gg], 4);
                }
            }
            uint32_t dm; memcpy(&dm, &blk.d, 4);
            memcpy(rb + nb * 176u + ib * 4u, &dm, 4);
        }
    }
    data.swap(out);
}
static void fill_f32(std::vector<float>& v, size_t n, uint64_t seed) {
    v.resize(n); uint64_t s = seed;
    auto rnd = [&]() -> uint32_t { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)s; };
    for (size_t i = 0; i < n; i++) v[i] = ((int32_t)(rnd() >> 16) - 32768) / 32768.0f;
}
static float cpu_q5k_dot(const uint8_t* wdata, const float* b, int row, int K, int tok, int N) {
    struct Block { uint16_t d, dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
    static_assert(sizeof(Block) == 176, "");
    const Block* blocks = reinterpret_cast<const Block*>(wdata);
    const int nblocks = K / 256;
    const Block* rb = blocks + (size_t)row * nblocks;
    float acc = 0.0f;
    for (int ib = 0; ib < nblocks; ib++) {
        const Block& blk = rb[ib];
        float d = f16_to_f32(blk.d), dmin = f16_to_f32(blk.dmin);
        for (int q = 0; q < 8; q++) {
            uint8_t sc, mn;
            if (q < 4) { sc = blk.scales[q] & 63; mn = blk.scales[q + 4] & 63; }
            else { sc = (blk.scales[q + 4] & 0xF) | ((blk.scales[q - 4] >> 6) << 4); mn = (blk.scales[q + 4] >> 4) | ((blk.scales[q] >> 6) << 4); }
            for (int l = 0; l < 32; l++) {
                uint8_t qs = blk.qs[(q >> 1) * 32 + l];
                int val = (q & 1) ? (qs >> 4) : (qs & 0xF);
                if (blk.qh[l] & (1u << q)) val |= 16;
                float w = d * sc * val - dmin * mn;
                int k = ib * 256 + q * 32 + l;
                acc = fmaf(w, b[tok * K + k], acc);
            }
        }
    }
    return acc;
}

struct VkCtx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkCommandPool cmdpool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkDescriptorPool descpool = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
};
static VkCtx g;

static uint32_t find_mem_type(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags fallback = 0) {
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(g.phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
    if (fallback) for (uint32_t i = 0; i < mp.memoryTypeCount; i++) if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & fallback) == fallback) return i;
    fprintf(stderr, "no memory type\n"); exit(1);
}
struct Buf { VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; size_t size = 0; void* ptr = nullptr; };
static Buf make_buf(size_t size) {
    Buf b; b.size = size;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size = size; bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    CHECK(vkCreateBuffer(g.dev, &bi, nullptr, &b.buf));
    VkMemoryRequirements req; vkGetBufferMemoryRequirements(g.dev, b.buf, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ai.allocationSize = req.size;
    ai.memoryTypeIndex = find_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    CHECK(vkAllocateMemory(g.dev, &ai, nullptr, &b.mem));
    CHECK(vkBindBufferMemory(g.dev, b.buf, b.mem, 0));
    CHECK(vkMapMemory(g.dev, b.mem, 0, size, 0, &b.ptr));
    return b;
}
static void free_buf(Buf& b) { if (b.buf) vkDestroyBuffer(g.dev, b.buf, nullptr); if (b.mem) vkFreeMemory(g.dev, b.mem, nullptr); b = Buf{}; }

static std::vector<uint32_t> load_spv(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb"); if (!f) { fprintf(stderr, "missing spv %s\n", path.c_str()); exit(1); }
    fseek(f, 0, SEEK_END); size_t sz = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint32_t> data(sz / 4); if (fread(data.data(), 1, sz, f) != sz) exit(1); fclose(f); return data;
}

static void init_vk() {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.pApplicationName = "vk_fused"; app.apiVersion = VK_API_VERSION_1_1;
    const char* layers[] = {};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app; ici.enabledLayerCount = 0; ici.enabledExtensionCount = 0;
    CHECK(vkCreateInstance(&ici, nullptr, &g.instance));
    uint32_t n = 1; CHECK(vkEnumeratePhysicalDevices(g.instance, &n, &g.phys)); if (n == 0) { fprintf(stderr, "no vulkan device\n"); exit(1); }
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(g.phys, &props);
    printf("Vulkan device: %s (api %u.%u.%u)\n", props.deviceName, VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion), VK_VERSION_PATCH(props.apiVersion));
    VkPhysicalDevice8BitStorageFeatures f8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES};
    VkPhysicalDevice16BitStorageFeatures f16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; f2.pNext = &f8; f8.pNext = &f16;
    vkGetPhysicalDeviceFeatures2(g.phys, &f2);
    f8.storageBuffer8BitAccess = VK_TRUE; f8.uniformAndStorageBuffer8BitAccess = VK_TRUE;
    f16.storageBuffer16BitAccess = VK_TRUE; f16.uniformAndStorageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDeviceSubgroupSizeControlFeaturesEXT subctl{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT};
    VkPhysicalDeviceSubgroupSizeControlPropertiesEXT subprops{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT};
    subprops.pNext = nullptr;
    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2}; props2.pNext = &subprops;
    vkGetPhysicalDeviceProperties2(g.phys, &props2);
    printf("subgroup min=%u max=%u\n", subprops.minSubgroupSize, subprops.maxSubgroupSize);
    VkPhysicalDeviceFeatures2 enable{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; enable.pNext = &f8; f8.pNext = &f16; f16.pNext = &subctl; subctl.pNext = nullptr;
    vkGetPhysicalDeviceFeatures2(g.phys, &enable);
    printf("subgroupSizeControl feature=%d storageBuffer8Bit=%d\n", (int)subctl.subgroupSizeControl, (int)f8.storageBuffer8BitAccess);
    if (!subctl.subgroupSizeControl) { fprintf(stderr, "missing subgroupSizeControl\n"); exit(1); }
    subctl.subgroupSizeControl = VK_TRUE;
    f8.storageBuffer8BitAccess = VK_TRUE; f8.uniformAndStorageBuffer8BitAccess = VK_TRUE;
    f16.storageBuffer16BitAccess = VK_TRUE; f16.uniformAndStorageBuffer16BitAccess = VK_TRUE;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; float prio = 1.0f; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    uint32_t qfcount = 0; vkGetPhysicalDeviceQueueFamilyProperties(g.phys, &qfcount, nullptr);
    std::vector<VkQueueFamilyProperties> qf(qfcount); vkGetPhysicalDeviceQueueFamilyProperties(g.phys, &qfcount, qf.data());
    g.qfam = UINT32_MAX; for (uint32_t i = 0; i < qfcount; i++) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { g.qfam = i; break; }
    if (g.qfam == UINT32_MAX) { fprintf(stderr, "no compute queue\n"); exit(1); }
    qci.queueFamilyIndex = g.qfam;
    const char* dev_exts[] = {VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.pNext = &enable; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci; dci.enabledExtensionCount = 1; dci.ppEnabledExtensionNames = dev_exts;
    CHECK(vkCreateDevice(g.phys, &dci, nullptr, &g.dev));
    vkGetDeviceQueue(g.dev, g.qfam, 0, &g.queue);
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpci.queueFamilyIndex = g.qfam; cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    CHECK(vkCreateCommandPool(g.dev, &cpci, nullptr, &g.cmdpool));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cbai.commandPool = g.cmdpool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    CHECK(vkAllocateCommandBuffers(g.dev, &cbai, &g.cmd));
    VkDescriptorSetLayoutBinding binds[5] = {};
    for (int i = 0; i < 5; i++) { binds[i].binding = i; binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; binds[i].descriptorCount = 1; binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; }
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dslci.bindingCount = 5; dslci.pBindings = binds;
    CHECK(vkCreateDescriptorSetLayout(g.dev, &dslci, nullptr, &g.dsl));
    VkPushConstantRange pcr{}; pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; pcr.offset = 0; pcr.size = 16;
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; plci.setLayoutCount = 1; plci.pSetLayouts = &g.dsl; plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
    CHECK(vkCreatePipelineLayout(g.dev, &plci, nullptr, &g.pl));
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &ps;
    CHECK(vkCreateDescriptorPool(g.dev, &dpci, nullptr, &g.descpool));
}
static void make_pipeline(const std::string& spv) {
    auto code = load_spv(spv);
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; smci.codeSize = code.size() * 4; smci.pCode = code.data();
    VkShaderModule sm; CHECK(vkCreateShaderModule(g.dev, &smci, nullptr, &sm));
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req_sub{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    req_sub.requiredSubgroupSize = 32;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; cpci.stage.pNext = &req_sub; cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpci.stage.module = sm; cpci.stage.pName = "main";
    cpci.layout = g.pl;
    CHECK(vkCreateComputePipelines(g.dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &g.pipe));
    vkDestroyShaderModule(g.dev, sm, nullptr);
}
static VkDescriptorSet make_desc(Buf& w, Buf& b, Buf& c) {
    VkDescriptorSetLayout layouts[1] = {g.dsl};
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; ai.descriptorPool = g.descpool; ai.descriptorSetCount = 1; ai.pSetLayouts = layouts;
    VkDescriptorSet ds; CHECK(vkAllocateDescriptorSets(g.dev, &ai, &ds));
    VkDescriptorBufferInfo infos[5];
    if (getenv("V8")) {
        infos[0] = {w.buf, 0, w.size}; infos[1] = {w.buf, 0, w.size}; infos[2] = {w.buf, 0, w.size};
        infos[3] = {b.buf, 0, b.size}; infos[4] = {c.buf, 0, c.size};
    } else {
        infos[0] = {w.buf, 0, w.size}; infos[1] = {b.buf, 0, b.size}; infos[2] = {c.buf, 0, c.size};
        infos[3] = {w.buf, 0, w.size}; infos[4] = {w.buf, 0, w.size};
    }
    VkWriteDescriptorSet writes[5] = {};
    for (int i = 0; i < 5; i++) { writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; writes[i].dstSet = ds; writes[i].dstBinding = i; writes[i].descriptorCount = 1; writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[i].pBufferInfo = &infos[i]; }
    vkUpdateDescriptorSets(g.dev, 5, writes, 0, nullptr);
    return ds;
}
static int g_reps = 1;
static void record_dispatch(VkDescriptorSet ds, uint32_t wg_x, uint32_t pc[4]) {
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
    CHECK(vkBeginCommandBuffer(g.cmd, &bi));
    vkCmdBindPipeline(g.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g.pipe);
    vkCmdBindDescriptorSets(g.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g.pl, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(g.cmd, g.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
    for (int r = 0; r < g_reps; r++) vkCmdDispatch(g.cmd, wg_x, 1, 1);
    CHECK(vkEndCommandBuffer(g.cmd));
}
static double time_cmd(int warm, int iters) {
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &g.cmd;
    for (int i = 0; i < warm; i++) { CHECK(vkQueueSubmit(g.queue, 1, &si, VK_NULL_HANDLE)); CHECK(vkQueueWaitIdle(g.queue)); }
    std::vector<double> ts;
    for (int i = 0; i < iters; i++) {
        auto t0 = std::chrono::steady_clock::now();
        CHECK(vkQueueSubmit(g.queue, 1, &si, VK_NULL_HANDLE));
        CHECK(vkQueueWaitIdle(g.queue));
        auto t1 = std::chrono::steady_clock::now();
        ts.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    double sum = 0, mx = 0; for (double v : ts) { sum += v; mx = std::max(mx, v); }
    return sum / ts.size();
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <gemv.spv> <N> [M K]\n", argv[0]); return 1; }
    std::string spv = argv[1];
    int N = atoi(argv[2]);
    int M = argc > 3 ? atoi(argv[3]) : 19968;
    int K = argc > 4 ? atoi(argv[4]) : 6656;
    int ROWS = argc > 5 ? atoi(argv[5]) : 1;
    if (getenv("VK_REPS")) g_reps = atoi(getenv("VK_REPS"));
    init_vk();
    make_pipeline(spv);
    size_t nblocks = (size_t)M * (K / 256);
    std::vector<uint8_t> wdata; fill_q5k(wdata, nblocks, 0x12345678ULL + K + N);
    std::vector<uint8_t> wdata_orig = wdata;
    int rp = getenv("REPACK") ? atoi(getenv("REPACK")) : 0;
    if (rp == 1) repack_qh(wdata);
    else if (rp == 2) repack_v6(wdata, nblocks);
    else if (rp == 3) repack_v7(wdata, nblocks);
    else if (rp == 4) repack_v8(wdata, nblocks, M, K);
    else if (rp == 5) repack_v9(wdata, nblocks, M, K);
    else if (rp == 6) repack_v10(wdata, nblocks, M, K);
    else if (rp == 7) repack_v12(wdata, nblocks, M, K);
    std::vector<float> bdata; fill_f32(bdata, (size_t)K * N, 0x9abcdefULL + M);
    std::vector<float> cdata((size_t)M * N, 0.0f);
    Buf W = make_buf(wdata.size()), B = make_buf(bdata.size() * 4), C = make_buf(cdata.size() * 4);
    memcpy(W.ptr, wdata.data(), wdata.size()); memcpy(B.ptr, bdata.data(), bdata.size() * 4); memset(C.ptr, 0, cdata.size() * 4);
    VkDescriptorSet ds = make_desc(W, B, C);
    uint32_t pc[4] = {(uint32_t)M, (uint32_t)K, (uint32_t)N, (uint32_t)(K / 4)};
    record_dispatch(ds, getenv("V12") ? (M + 4 * ROWS - 1) / (4 * ROWS) : (getenv("V8") ? (M + 15) / 16 : (M + 3) / 4 / ROWS + (((M + 3) / 4) % ROWS ? 1 : 0)), pc);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &g.cmd;
    CHECK(vkQueueSubmit(g.queue, 1, &si, VK_NULL_HANDLE)); CHECK(vkQueueWaitIdle(g.queue));
    memcpy(cdata.data(), C.ptr, cdata.size() * 4);
    // validate several rows/tokens
    double max_abs = 0, max_rel = 0;
    int rows[] = {0, 1, M / 2, M - 1};
    for (int t = 0; t < N; t++) for (int r : rows) {
        float ref = cpu_q5k_dot(wdata_orig.data(), bdata.data(), r, K, t, N);
        float got = cdata[(size_t)t * M + r];
        double ad = fabs(ref - got), rd = ad / (fabs(ref) + 1e-6);
        max_abs = std::max(max_abs, ad); max_rel = std::max(max_rel, rd);
    }
    printf("validated rows=%d N=%d max_abs=%.6g max_rel=%.6g\n", M, N, max_abs, max_rel);
    for (int r : rows) { float ref = cpu_q5k_dot(wdata_orig.data(), bdata.data(), r, K, 0, N); float got = cdata[r]; printf("row %d ref %.6f got %.6f\n", r, ref, got); }
    int warm = N > 1 ? 10 : 20, iters = N > 1 ? 50 : 100;
    double avg = time_cmd(warm, iters);
    double bytes = (double)wdata.size() + (double)bdata.size() * 4 + (double)cdata.size() * 4;
    printf("custom gemv %-24s N=%d R=%d reps=%d M=%d K=%d avg %.4f ms  eff %.1f GB/s\n", spv.c_str(), N, ROWS, g_reps, M, K, avg / g_reps, bytes / ((avg / g_reps) * 1e-3) / 1e9);
    free_buf(W); free_buf(B); free_buf(C);
    vkDestroyPipeline(g.dev, g.pipe, nullptr); vkDestroyPipelineLayout(g.dev, g.pl, nullptr); vkDestroyDescriptorSetLayout(g.dev, g.dsl, nullptr);
    vkDestroyDescriptorPool(g.dev, g.descpool, nullptr); vkDestroyCommandPool(g.dev, g.cmdpool, nullptr); vkDestroyDevice(g.dev, nullptr); vkDestroyInstance(g.instance, nullptr);
    return 0;
}
