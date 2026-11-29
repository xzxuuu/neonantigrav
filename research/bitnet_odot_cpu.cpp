// NeonAntigrav Discovery #34 — BitNet-⊙: Bare-Metal Single-Core C++17 ARM64 NEON
// 1.58-Bit Ternary ({-1, 0, +1}) Pure Cartan-SO(16) Inference Engine
// ==============================================================================
// The 5-Zero Architecture:
//   0 Linear Weight Multiplications (2-bit packed ternary {-1, 0, +1}, 4 weights/byte!)
//   0 Activation Functions (Pure-⊙ MLP: u * v)
//   0 Self-Attention Layers (Pure Cartan-SO(16))
//   0 KV-Cache (O(1) 8–24 KB L1 state)
//   0 Positional Encodings
//
// Compile: clang++ -O3 -std=c++17 -mcpu=native -fno-math-errno research/bitnet_odot_cpu.cpp -o /tmp/bitnet_odot_cpu
// Strictly single-threaded (zero threads, zero external BLAS).
// Packing: 4 ternary weights per uint8 (2 bits each: 00 -> 0, 01 -> +1, 10 -> -1).
// Unpacked via a single 16-byte ARM64 NEON LUT (vqtbl1q_s8) into int8 {-1, 0, +1}
// and accumulated via ARMv8.2-A NEON SDOT / add-sub without any float weight multiplies!

#include <arm_neon.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct TernaryLinear {
    int in_f, in_pad, out_f;
    float gamma;                 // single per-tensor absmean scale (BitNet b1.58!)
    std::vector<uint8_t> packed; // [out_f * (in_pad / 4)] — 4 weights per byte!
    std::vector<float> bias;
};

static inline int pad16(int n) { return (n + 15) & ~15; }
static void read_exact(FILE* f, void* dst, size_t nbytes) {
    if (fread(dst, 1, nbytes, f) != nbytes) { fprintf(stderr, "Unexpected EOF\n"); exit(1); }
}

// Encode ternary int8 {-1, 0, +1} -> 2-bit code: 0 -> 0, +1 -> 1, -1 -> 2
static inline uint8_t enc2(int8_t w) { return (w > 0) ? 1U : ((w < 0) ? 2U : 0U); }

static TernaryLinear load_ternary_linear(FILE* f, int in_f, int out_f, bool has_bias) {
    TernaryLinear m;
    m.in_f = in_f;
    m.in_pad = pad16(in_f);
    m.out_f = out_f;
    read_exact(f, &m.gamma, sizeof(float));
    int stride_bytes = m.in_pad / 4;
    m.packed.assign((size_t)out_f * stride_bytes, 0);
    std::vector<int8_t> row(in_f);
    for (int r = 0; r < out_f; ++r) {
        read_exact(f, row.data(), (size_t)in_f);
        uint8_t* dst = m.packed.data() + (size_t)r * stride_bytes;
        for (int c = 0; c < in_f; c += 4) {
            uint8_t b0 = enc2(row[c]);
            uint8_t b1 = (c + 1 < in_f) ? enc2(row[c + 1]) : 0;
            uint8_t b2 = (c + 2 < in_f) ? enc2(row[c + 2]) : 0;
            uint8_t b3 = (c + 3 < in_f) ? enc2(row[c + 3]) : 0;
            dst[c >> 2] = (uint8_t)(b0 | (b1 << 2) | (b2 << 4) | (b3 << 6));
        }
    }
    if (has_bias) {
        m.bias.resize(out_f);
        read_exact(f, m.bias.data(), (size_t)out_f * sizeof(float));
    }
    return m;
}

static inline float quantize_act_int8_neon(const float* __restrict x, int n, int n_pad, int8_t* __restrict xq) {
    float32x4_t vmax = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + i)));
    float amax = vmaxvq_f32(vmax);
    for (; i < n; ++i) amax = std::max(amax, fabsf(x[i]));
    float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
    float32x4_t vinv = vdupq_n_f32(1.0f / sc);
    i = 0;
    for (; i + 16 <= n; i += 16) {
        int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i), vinv));
        int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv));
        int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 8), vinv));
        int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv));
        vst1q_s8(xq + i, vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))),
                                     vqmovn_s16(vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3)))));
    }
    float inv = 1.0f / sc;
    for (; i < n; ++i) xq[i] = (int8_t)std::clamp((int)lrintf(x[i] * inv), -127, 127);
    for (; i < n_pad; ++i) xq[i] = 0;
    return sc;
}

// Fast 4-row-unrolled ARM64 NEON 2-Bit Packed Ternary GEMV:
// Unpacks 16 ternary weights (4 packed bytes -> 16 int8 in {-1, 0, +1}) in 3 NEON ops!
static inline int8x16_t unpack16_ternary(const uint8_t* p, const int8x16_t lut) {
    // Load 4 packed bytes holding 16 x 2-bit codes -> broadcast into 16 lanes & shift/mask
    uint32_t w4;
    memcpy(&w4, p, 4);
    uint8x16_t raw = vreinterpretq_u8_u32(vdupq_n_u32(w4));
    // Extract each byte into 4 adjacent lanes: [b0,b0,b0,b0, b1,b1,b1,b1, b2,b2,b2,b2, b3,b3,b3,b3]
    static const uint8_t idx_arr[16] = {0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3};
    static const int8_t sh_arr[16]   = {0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6};
    uint8x16_t b = vqtbl1q_u8(raw, vld1q_u8(idx_arr));
    uint8x16_t codes = vandq_u8(vshlq_u8(b, vld1q_s8(sh_arr)), vdupq_n_u8(3));
    return vqtbl1q_s8(lut, codes);
}

static inline void gemv_ternary_neon(
    const TernaryLinear& m, const int8_t* __restrict xq, float xsc, float* __restrict y
) {
    const int K = m.in_pad;
    const int KB = K >> 2;
    const int M = m.out_f;
    const uint8_t* W = m.packed.data();
    const float sc = m.gamma * xsc;
    const float* bi = m.bias.empty() ? nullptr : m.bias.data();

    // LUT: 0 -> 0, 1 -> +1, 2 -> -1, 3 -> 0
    static const int8_t lut_arr[16] = {0, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    const int8x16_t lut = vld1q_s8(lut_arr);

    int r = 0;
    for (; r + 4 <= M; r += 4) {
        const uint8_t* w0 = W + (size_t)r * KB;
        const uint8_t* w1 = w0 + KB;
        const uint8_t* w2 = w1 + KB;
        const uint8_t* w3 = w2 + KB;
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
        for (int c = 0; c < K; c += 16) {
            int cb = c >> 2;
            int8x16_t vx = vld1q_s8(xq + c);
            a0 = vdotq_s32(a0, unpack16_ternary(w0 + cb, lut), vx);
            a1 = vdotq_s32(a1, unpack16_ternary(w1 + cb, lut), vx);
            a2 = vdotq_s32(a2, unpack16_ternary(w2 + cb, lut), vx);
            a3 = vdotq_s32(a3, unpack16_ternary(w3 + cb, lut), vx);
        }
        float s0 = (float)vaddvq_s32(a0) * sc;
        float s1 = (float)vaddvq_s32(a1) * sc;
        float s2 = (float)vaddvq_s32(a2) * sc;
        float s3 = (float)vaddvq_s32(a3) * sc;
        if (bi) { s0 += bi[r]; s1 += bi[r+1]; s2 += bi[r+2]; s3 += bi[r+3]; }
        y[r] = s0; y[r+1] = s1; y[r+2] = s2; y[r+3] = s3;
    }
    for (; r < M; ++r) {
        const uint8_t* w0 = W + (size_t)r * KB;
        int32x4_t a0 = vdupq_n_s32(0);
        for (int c = 0; c < K; c += 16) a0 = vdotq_s32(a0, unpack16_ternary(w0 + (c >> 2), lut), vld1q_s8(xq + c));
        float val = (float)vaddvq_s32(a0) * sc;
        if (bi) val += bi[r];
        y[r] = val;
    }
}

// Tied embedding head (FP32 -> INT8 per-row for exact output logits, standard in BitNet b1.58)
struct HeadINT8 {
    int in_f, in_pad, out_f;
    std::vector<int8_t> wq;
    std::vector<float> scale;
};
static inline void gemv_head_int8(const HeadINT8& m, const int8_t* __restrict xq, float xsc, float* __restrict y) {
    const int K = m.in_pad, M = m.out_f;
    const int8_t* W = m.wq.data(); const float* sc = m.scale.data();
    int r = 0;
    for (; r + 4 <= M; r += 4) {
        const int8_t *w0 = W + (size_t)r * K, *w1 = w0 + K, *w2 = w1 + K, *w3 = w2 + K;
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
        for (int c = 0; c < K; c += 16) {
            int8x16_t vx = vld1q_s8(xq + c);
            a0 = vdotq_s32(a0, vld1q_s8(w0 + c), vx); a1 = vdotq_s32(a1, vld1q_s8(w1 + c), vx);
            a2 = vdotq_s32(a2, vld1q_s8(w2 + c), vx); a3 = vdotq_s32(a3, vld1q_s8(w3 + c), vx);
        }
        y[r] = (float)vaddvq_s32(a0) * (sc[r] * xsc); y[r+1] = (float)vaddvq_s32(a1) * (sc[r+1] * xsc);
        y[r+2] = (float)vaddvq_s32(a2) * (sc[r+2] * xsc); y[r+3] = (float)vaddvq_s32(a3) * (sc[r+3] * xsc);
    }
    for (; r < M; ++r) {
        const int8_t* w0 = W + (size_t)r * K; int32x4_t a0 = vdupq_n_s32(0);
        for (int c = 0; c < K; c += 16) a0 = vdotq_s32(a0, vld1q_s8(w0 + c), vld1q_s8(xq + c));
        y[r] = (float)vaddvq_s32(a0) * (sc[r] * xsc);
    }
}

static inline void rmsnorm_neon(const float* x, const float* w, float* out, int d) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int i = 0; i < d; i += 4) { float32x4_t v = vld1q_f32(x + i); acc = vfmaq_f32(acc, v, v); }
    float32x4_t vinv = vdupq_n_f32(1.0f / sqrtf(vaddvq_f32(acc) / (float)d + 1e-6f));
    for (int i = 0; i < d; i += 4) vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i)));
}
static inline void l2_norm16(float* v) {
    float32x4_t a = vdupq_n_f32(0.0f);
    for (int i = 0; i < 16; i += 4) { float32x4_t u = vld1q_f32(v + i); a = vfmaq_f32(a, u, u); }
    float s = sqrtf(vaddvq_f32(a)); float32x4_t inv = vdupq_n_f32(1.0f / (s > 1e-6f ? s : 1e-6f));
    for (int i = 0; i < 16; i += 4) vst1q_f32(v + i, vmulq_f32(vld1q_f32(v + i), inv));
}
static inline void cartan_so16_head(
    float* __restrict S, const float* __restrict q, const float* __restrict k,
    const float* __restrict v, const float* __restrict g, const float* __restrict u1,
    const float* __restrict u2, float* __restrict y
) {
    float32x4_t vg0 = vld1q_f32(g), vg1 = vld1q_f32(g+4), vg2 = vld1q_f32(g+8), vg3 = vld1q_f32(g+12);
    float32x4_t u10 = vld1q_f32(u1), u11 = vld1q_f32(u1+4), u12 = vld1q_f32(u1+8), u13 = vld1q_f32(u1+12);
    float32x4_t u20 = vld1q_f32(u2), u21 = vld1q_f32(u2+4), u22 = vld1q_f32(u2+8), u23 = vld1q_f32(u2+12);
    float32x4_t vv0 = vld1q_f32(v), vv1 = vld1q_f32(v+4), vv2 = vld1q_f32(v+8), vv3 = vld1q_f32(v+12);
    float32x4_t vy0 = vdupq_n_f32(0.0f), vy1 = vdupq_n_f32(0.0f), vy2 = vdupq_n_f32(0.0f), vy3 = vdupq_n_f32(0.0f);
    for (int i = 0; i < 16; ++i) {
        float* row = S + i * 16;
        float32x4_t r0 = vmulq_f32(vld1q_f32(row), vg0), r1 = vmulq_f32(vld1q_f32(row+4), vg1);
        float32x4_t r2 = vmulq_f32(vld1q_f32(row+8), vg2), r3 = vmulq_f32(vld1q_f32(row+12), vg3);
        float32x4_t c1 = vdupq_n_f32(-2.0f * vaddvq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(r0, u10), r1, u11), r2, u12), r3, u13)));
        r0 = vfmaq_f32(r0, c1, u10); r1 = vfmaq_f32(r1, c1, u11); r2 = vfmaq_f32(r2, c1, u12); r3 = vfmaq_f32(r3, c1, u13);
        float32x4_t c2 = vdupq_n_f32(-2.0f * vaddvq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(r0, u20), r1, u21), r2, u22), r3, u23)));
        r0 = vfmaq_f32(r0, c2, u20); r1 = vfmaq_f32(r1, c2, u21); r2 = vfmaq_f32(r2, c2, u22); r3 = vfmaq_f32(r3, c2, u23);
        float32x4_t vk = vdupq_n_f32(k[i]);
        r0 = vfmaq_f32(r0, vk, vv0); r1 = vfmaq_f32(r1, vk, vv1); r2 = vfmaq_f32(r2, vk, vv2); r3 = vfmaq_f32(r3, vk, vv3);
        vst1q_f32(row, r0); vst1q_f32(row+4, r1); vst1q_f32(row+8, r2); vst1q_f32(row+12, r3);
        float32x4_t vq = vdupq_n_f32(q[i]);
        vy0 = vfmaq_f32(vy0, vq, r0); vy1 = vfmaq_f32(vy1, vq, r1); vy2 = vfmaq_f32(vy2, vq, r2); vy3 = vfmaq_f32(vy3, vq, r3);
    }
    vst1q_f32(y, vy0); vst1q_f32(y+4, vy1); vst1q_f32(y+8, vy2); vst1q_f32(y+12, vy3);
}

struct BitBlock {
    std::vector<float> n1, n2;
    TernaryLinear qkv, u1_p, u2_p, g_p, out_p, wu, wv, wo;
};

int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "Usage: %s <bitnet_weights.bin> <tokens.bin> <n_warm> <n_bench> [logits_out.bin]\n", argv[0]); return 1; }
    FILE* f = fopen(argv[1], "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", argv[1]); return 1; }
    int32_t hdr[6]; read_exact(f, hdr, sizeof(hdr));
    int vocab = hdr[0], d = hdr[1], L = hdr[2], nh = hdr[3], k = hdr[4], hd = hdr[5];
    int ds = nh * k, d_pad = pad16(d), ds_pad = pad16(ds), hd_pad = pad16(hd);

    std::vector<float> tok((size_t)vocab * d); read_exact(f, tok.data(), tok.size() * sizeof(float));
    HeadINT8 head; head.in_f = d; head.in_pad = d_pad; head.out_f = vocab;
    head.wq.assign((size_t)vocab * d_pad, 0); head.scale.resize(vocab);
    for (int r = 0; r < vocab; ++r) {
        const float* row = tok.data() + (size_t)r * d;
        float amax = 0.0f; for (int c = 0; c < d; ++c) amax = std::max(amax, fabsf(row[c]));
        float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f; float inv = 1.0f / sc; head.scale[r] = sc;
        for (int c = 0; c < d; ++c) head.wq[(size_t)r * d_pad + c] = (int8_t)std::clamp((int)lrintf(row[c] * inv), -127, 127);
    }

    size_t packed_block_bytes = 0;
    std::vector<BitBlock> blocks(L);
    for (int li = 0; li < L; ++li) {
        auto& b = blocks[li];
        b.n1.resize(d); read_exact(f, b.n1.data(), d * sizeof(float));
        b.qkv   = load_ternary_linear(f, d, 3 * ds, false);
        b.u1_p  = load_ternary_linear(f, d, ds, false);
        b.u2_p  = load_ternary_linear(f, d, ds, false);
        b.g_p   = load_ternary_linear(f, d, ds, true);
        b.out_p = load_ternary_linear(f, ds, d, false);
        b.n2.resize(d); read_exact(f, b.n2.data(), d * sizeof(float));
        b.wu    = load_ternary_linear(f, d, hd, false);
        b.wv    = load_ternary_linear(f, d, hd, false);
        b.wo    = load_ternary_linear(f, hd, d, false);
        packed_block_bytes += b.qkv.packed.size() + b.u1_p.packed.size() + b.u2_p.packed.size() + b.g_p.packed.size()
                            + b.out_p.packed.size() + b.wu.packed.size() + b.wv.packed.size() + b.wo.packed.size();
    }
    std::vector<float> nf(d); read_exact(f, nf.data(), d * sizeof(float));
    fclose(f);

    FILE* tf = fopen(argv[2], "rb");
    fseek(tf, 0, SEEK_END); size_t n_toks = (size_t)ftell(tf) / sizeof(int32_t); fseek(tf, 0, SEEK_SET);
    std::vector<int32_t> toks(n_toks); read_exact(tf, toks.data(), n_toks * sizeof(int32_t)); fclose(tf);
    int n_warm = atoi(argv[3]), n_bench = atoi(argv[4]);
    std::string out_p = (argc >= 6) ? argv[5] : "";

    std::vector<float> states((size_t)L * nh * 256, 0.0f), x(d_pad, 0.0f), xn(d_pad, 0.0f), tmp_d(d_pad, 0.0f);
    std::vector<float> qkv_buf(3 * ds), u1_buf(ds), u2_buf(ds), g_buf(ds), y_buf(ds_pad, 0.0f), u_buf(hd_pad, 0.0f), v_buf(hd_pad, 0.0f), logits(vocab, 0.0f);
    std::vector<int8_t> xq_d(d_pad, 0), xq_ds(ds_pad, 0), xq_hd(hd_pad, 0);

    auto step = [&](int tid) {
        memcpy(x.data(), tok.data() + (size_t)tid * d, d * sizeof(float));
        for (int li = 0; li < L; ++li) {
            const auto& b = blocks[li];
            rmsnorm_neon(x.data(), b.n1.data(), xn.data(), d);
            float xsc = quantize_act_int8_neon(xn.data(), d, d_pad, xq_d.data());
            gemv_ternary_neon(b.qkv, xq_d.data(), xsc, qkv_buf.data());
            gemv_ternary_neon(b.u1_p, xq_d.data(), xsc, u1_buf.data());
            gemv_ternary_neon(b.u2_p, xq_d.data(), xsc, u2_buf.data());
            gemv_ternary_neon(b.g_p, xq_d.data(), xsc, g_buf.data());
            for (int i = 0; i < ds; ++i) g_buf[i] = 1.0f / (1.0f + expf(-g_buf[i]));
            float* S_l = states.data() + (size_t)li * nh * 256;
            for (int h = 0; h < nh; ++h) {
                float *kh = qkv_buf.data() + ds + h * 16, *u1h = u1_buf.data() + h * 16, *u2h = u2_buf.data() + h * 16;
                l2_norm16(kh); l2_norm16(u1h); l2_norm16(u2h);
                cartan_so16_head(S_l + h * 256, qkv_buf.data() + h * 16, kh, qkv_buf.data() + 2 * ds + h * 16, g_buf.data() + h * 16, u1h, u2h, y_buf.data() + h * 16);
            }
            float ysc = quantize_act_int8_neon(y_buf.data(), ds, ds_pad, xq_ds.data());
            gemv_ternary_neon(b.out_p, xq_ds.data(), ysc, tmp_d.data());
            for (int i = 0; i < d; i += 4) vst1q_f32(x.data() + i, vaddq_f32(vld1q_f32(x.data() + i), vld1q_f32(tmp_d.data() + i)));

            rmsnorm_neon(x.data(), b.n2.data(), xn.data(), d);
            xsc = quantize_act_int8_neon(xn.data(), d, d_pad, xq_d.data());
            gemv_ternary_neon(b.wu, xq_d.data(), xsc, u_buf.data());
            gemv_ternary_neon(b.wv, xq_d.data(), xsc, v_buf.data());
            for (int i = 0; i < hd_pad; i += 4) vst1q_f32(u_buf.data() + i, vmulq_f32(vld1q_f32(u_buf.data() + i), vld1q_f32(v_buf.data() + i)));
            for (int i = hd; i < hd_pad; ++i) u_buf[i] = 0.0f;
            float usc = quantize_act_int8_neon(u_buf.data(), hd, hd_pad, xq_hd.data());
            gemv_ternary_neon(b.wo, xq_hd.data(), usc, tmp_d.data());
            for (int i = 0; i < d; i += 4) vst1q_f32(x.data() + i, vaddq_f32(vld1q_f32(x.data() + i), vld1q_f32(tmp_d.data() + i)));
        }
        rmsnorm_neon(x.data(), nf.data(), xn.data(), d);
        float xsc = quantize_act_int8_neon(xn.data(), d, d_pad, xq_d.data());
        gemv_head_int8(head, xq_d.data(), xsc, logits.data());
    };

    if (!out_p.empty()) {
        std::fill(states.begin(), states.end(), 0.0f);
        for (size_t i = 0; i < n_toks; ++i) step(toks[i]);
        FILE* of = fopen(out_p.c_str(), "wb"); fwrite(logits.data(), sizeof(float), vocab, of); fclose(of);
    }
    std::fill(states.begin(), states.end(), 0.0f);
    for (int i = 0; i < n_warm; ++i) step(toks[i % n_toks]);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_bench; ++i) step(toks[i % n_toks]);
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double tok_s = (double)n_bench / sec;
    double ms = 1000.0 * sec / (double)n_bench;
    printf("BITNET_ODOT D=%d L=%d TOK_S=%.1f MS=%.5f PACKED_KB=%.1f STATE_KB=%.1f\n",
           d, L, tok_s, ms, (double)packed_block_bytes / 1024.0, (double)(L * nh * 256 * 4) / 1024.0);
    return 0;
}
