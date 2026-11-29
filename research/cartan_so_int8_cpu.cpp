// NeonAntigrav Discovery #30 (Part B) — Native Single-Core ARM64 NEON INT8 Engine
// for Pure Cartan-SO(8) & Pure Cartan-SO(16) Hutter-Prize Inference (0% KV-Cache)
// ================================================================================
// Compile: clang++ -O3 -std=c++17 -mcpu=native -fno-math-errno research/cartan_so_int8_cpu.cpp -o /tmp/cartan_so_int8_cpu
// Strictly single-threaded (zero threads, zero external BLAS/Accelerate, pure C++17 + <arm_neon.h>).
// Implements exact per-row symmetric INT8 GEMV via ARMv8.2-A SDOT (vdotq_s32),
// exact Pure-⊙ MLP (zero nonlinearities), RMSNorm, and L1-resident NEON 2-Householder SO(k) scan.

#include <arm_neon.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct LinearINT8 {
    int in_f;
    int in_pad;   // multiple of 16
    int out_f;
    std::vector<int8_t> wq;   // [out_f * in_pad]
    std::vector<float> scale; // [out_f]
    std::vector<float> bias;  // [out_f] or empty
    std::vector<float> wf;    // optional fp32 reference copy [out_f * in_pad]
};

static inline int pad16(int n) { return (n + 15) & ~15; }

static void read_exact(FILE* f, void* dst, size_t nbytes) {
    if (fread(dst, 1, nbytes, f) != nbytes) {
        fprintf(stderr, "Unexpected EOF reading binary weights\n");
        exit(1);
    }
}

static LinearINT8 load_linear(FILE* f, int in_f, int out_f, bool has_bias) {
    LinearINT8 m;
    m.in_f = in_f;
    m.in_pad = pad16(in_f);
    m.out_f = out_f;
    m.wq.assign((size_t)out_f * m.in_pad, 0);
    m.wf.assign((size_t)out_f * m.in_pad, 0.0f);
    m.scale.resize(out_f);
    std::vector<float> row(in_f);
    for (int r = 0; r < out_f; ++r) {
        read_exact(f, row.data(), (size_t)in_f * sizeof(float));
        float amax = 0.0f;
        for (int c = 0; c < in_f; ++c) {
            float v = fabsf(row[c]);
            if (v > amax) amax = v;
            m.wf[(size_t)r * m.in_pad + c] = row[c];
        }
        float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        float inv = 1.0f / sc;
        m.scale[r] = sc;
        int8_t* dst = m.wq.data() + (size_t)r * m.in_pad;
        for (int c = 0; c < in_f; ++c) {
            int q = (int)lrintf(row[c] * inv);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dst[c] = (int8_t)q;
        }
    }
    if (has_bias) {
        m.bias.resize(out_f);
        read_exact(f, m.bias.data(), (size_t)out_f * sizeof(float));
    }
    return m;
}

// Quantize float vector x[0..n) -> int8 xq[0..pad16(n)) and return scale
static inline float quantize_vec_neon(const float* __restrict x, int n, int n_pad, int8_t* __restrict xq) {
    float32x4_t vmax = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + i)));
    }
    float amax = vmaxvq_f32(vmax);
    for (; i < n; ++i) {
        float v = fabsf(x[i]);
        if (v > amax) amax = v;
    }
    float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    float32x4_t vinv = vdupq_n_f32(1.0f / sc);
    i = 0;
    for (; i + 16 <= n; i += 16) {
        int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i), vinv));
        int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv));
        int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 8), vinv));
        int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv));
        int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
        int8x16_t b = vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23));
        vst1q_s8(xq + i, b);
    }
    float inv = 1.0f / sc;
    for (; i < n; ++i) {
        int q = (int)lrintf(x[i] * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        xq[i] = (int8_t)q;
    }
    for (; i < n_pad; ++i) xq[i] = 0;
    return sc;
}

// 4-row-unrolled ARM64 NEON SDOT INT8 GEMV: y[out] = W[out x in] @ x[in] (+ bias)
static inline void gemv_int8_neon(
    const LinearINT8& m,
    const int8_t* __restrict xq,
    float x_scale,
    float* __restrict y
) {
    const int K = m.in_pad;
    const int M = m.out_f;
    const int8_t* W = m.wq.data();
    const float* sc = m.scale.data();
    const float* bi = m.bias.empty() ? nullptr : m.bias.data();

    int r = 0;
    for (; r + 4 <= M; r += 4) {
        const int8_t* w0 = W + (size_t)(r + 0) * K;
        const int8_t* w1 = W + (size_t)(r + 1) * K;
        const int8_t* w2 = W + (size_t)(r + 2) * K;
        const int8_t* w3 = W + (size_t)(r + 3) * K;

        int32x4_t a0 = vdupq_n_s32(0);
        int32x4_t a1 = vdupq_n_s32(0);
        int32x4_t a2 = vdupq_n_s32(0);
        int32x4_t a3 = vdupq_n_s32(0);

        int c = 0;
        for (; c + 32 <= K; c += 32) {
            int8x16_t vx0 = vld1q_s8(xq + c);
            int8x16_t vx1 = vld1q_s8(xq + c + 16);
            a0 = vdotq_s32(a0, vld1q_s8(w0 + c), vx0);
            a0 = vdotq_s32(a0, vld1q_s8(w0 + c + 16), vx1);
            a1 = vdotq_s32(a1, vld1q_s8(w1 + c), vx0);
            a1 = vdotq_s32(a1, vld1q_s8(w1 + c + 16), vx1);
            a2 = vdotq_s32(a2, vld1q_s8(w2 + c), vx0);
            a2 = vdotq_s32(a2, vld1q_s8(w2 + c + 16), vx1);
            a3 = vdotq_s32(a3, vld1q_s8(w3 + c), vx0);
            a3 = vdotq_s32(a3, vld1q_s8(w3 + c + 16), vx1);
        }
        for (; c < K; c += 16) {
            int8x16_t vx = vld1q_s8(xq + c);
            a0 = vdotq_s32(a0, vld1q_s8(w0 + c), vx);
            a1 = vdotq_s32(a1, vld1q_s8(w1 + c), vx);
            a2 = vdotq_s32(a2, vld1q_s8(w2 + c), vx);
            a3 = vdotq_s32(a3, vld1q_s8(w3 + c), vx);
        }

        float s0 = (float)vaddvq_s32(a0) * (sc[r + 0] * x_scale);
        float s1 = (float)vaddvq_s32(a1) * (sc[r + 1] * x_scale);
        float s2 = (float)vaddvq_s32(a2) * (sc[r + 2] * x_scale);
        float s3 = (float)vaddvq_s32(a3) * (sc[r + 3] * x_scale);
        if (bi) {
            s0 += bi[r + 0]; s1 += bi[r + 1]; s2 += bi[r + 2]; s3 += bi[r + 3];
        }
        y[r + 0] = s0; y[r + 1] = s1; y[r + 2] = s2; y[r + 3] = s3;
    }
    for (; r < M; ++r) {
        const int8_t* w0 = W + (size_t)r * K;
        int32x4_t a0 = vdupq_n_s32(0);
        for (int c = 0; c < K; c += 16) {
            a0 = vdotq_s32(a0, vld1q_s8(w0 + c), vld1q_s8(xq + c));
        }
        float val = (float)vaddvq_s32(a0) * (sc[r] * x_scale);
        if (bi) val += bi[r];
        y[r] = val;
    }
}

// Reference 4-row-unrolled FP32 NEON GEMV for strict INT8 vs FP32 speedup comparison
static inline void gemv_fp32_neon(const LinearINT8& m, const float* __restrict x, float* __restrict y) {
    const int K = m.in_pad;
    const int M = m.out_f;
    const float* W = m.wf.data();
    const float* bi = m.bias.empty() ? nullptr : m.bias.data();

    int r = 0;
    for (; r + 4 <= M; r += 4) {
        const float* w0 = W + (size_t)(r + 0) * K;
        const float* w1 = W + (size_t)(r + 1) * K;
        const float* w2 = W + (size_t)(r + 2) * K;
        const float* w3 = W + (size_t)(r + 3) * K;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
        for (int c = 0; c < K; c += 8) {
            float32x4_t vx0 = vld1q_f32(x + c);
            float32x4_t vx1 = vld1q_f32(x + c + 4);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + c), vx0);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + c + 4), vx1);
            a1 = vfmaq_f32(a1, vld1q_f32(w1 + c), vx0);
            a1 = vfmaq_f32(a1, vld1q_f32(w1 + c + 4), vx1);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + c), vx0);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + c + 4), vx1);
            a3 = vfmaq_f32(a3, vld1q_f32(w3 + c), vx0);
            a3 = vfmaq_f32(a3, vld1q_f32(w3 + c + 4), vx1);
        }
        float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
        if (bi) { s0 += bi[r]; s1 += bi[r + 1]; s2 += bi[r + 2]; s3 += bi[r + 3]; }
        y[r] = s0; y[r + 1] = s1; y[r + 2] = s2; y[r + 3] = s3;
    }
    for (; r < M; ++r) {
        const float* w0 = W + (size_t)r * K;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        for (int c = 0; c < K; c += 4) a0 = vfmaq_f32(a0, vld1q_f32(w0 + c), vld1q_f32(x + c));
        float val = vaddvq_f32(a0);
        if (bi) val += bi[r];
        y[r] = val;
    }
}

static inline void rmsnorm_neon(const float* x, const float* w, float* out, int d) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int i = 0; i < d; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        acc = vfmaq_f32(acc, v, v);
    }
    float inv = 1.0f / sqrtf(vaddvq_f32(acc) / (float)d + 1e-6f);
    float32x4_t vinv = vdupq_n_f32(inv);
    for (int i = 0; i < d; i += 4) {
        float32x4_t v = vmulq_f32(vld1q_f32(x + i), vinv);
        vst1q_f32(out + i, vmulq_f32(v, vld1q_f32(w + i)));
    }
}

static inline void l2_normalize_k(float* v, int K) {
    float sum = 0.0f;
    for (int i = 0; i < K; ++i) sum += v[i] * v[i];
    float inv = 1.0f / (sqrtf(sum) > 1e-6f ? sqrtf(sum) : 1e-6f);
    for (int i = 0; i < K; ++i) v[i] *= inv;
}

// Exact O(k^2) L1-resident NEON 2-Householder SO(k) head update (k = 8 or 16)
static inline void cartan_sok_step_head(
    float* __restrict S, // [K * K]
    const float* __restrict q,
    const float* __restrict k,
    const float* __restrict v,
    const float* __restrict g,
    const float* __restrict u1,
    const float* __restrict u2,
    float* __restrict y,
    int K
) {
    // 1) Sg = S * g[col]; 2) Householder u1; 3) Householder u2; 4) + k[:,None]*v[None,:]; 5) y = q^T S
    for (int j = 0; j < K; ++j) y[j] = 0.0f;
    if (K == 16) {
        float32x4_t vg0 = vld1q_f32(g), vg1 = vld1q_f32(g + 4), vg2 = vld1q_f32(g + 8), vg3 = vld1q_f32(g + 12);
        float32x4_t vu1_0 = vld1q_f32(u1), vu1_1 = vld1q_f32(u1 + 4), vu1_2 = vld1q_f32(u1 + 8), vu1_3 = vld1q_f32(u1 + 12);
        float32x4_t vu2_0 = vld1q_f32(u2), vu2_1 = vld1q_f32(u2 + 4), vu2_2 = vld1q_f32(u2 + 8), vu2_3 = vld1q_f32(u2 + 12);
        float32x4_t vv0 = vld1q_f32(v), vv1 = vld1q_f32(v + 4), vv2 = vld1q_f32(v + 8), vv3 = vld1q_f32(v + 12);
        float32x4_t vy0 = vdupq_n_f32(0.0f), vy1 = vdupq_n_f32(0.0f), vy2 = vdupq_n_f32(0.0f), vy3 = vdupq_n_f32(0.0f);

        for (int i = 0; i < 16; ++i) {
            float* row = S + i * 16;
            float32x4_t r0 = vmulq_f32(vld1q_f32(row), vg0);
            float32x4_t r1 = vmulq_f32(vld1q_f32(row + 4), vg1);
            float32x4_t r2 = vmulq_f32(vld1q_f32(row + 8), vg2);
            float32x4_t r3 = vmulq_f32(vld1q_f32(row + 12), vg3);

            float32x4_t d1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(r0, vu1_0), r1, vu1_1), r2, vu1_2), r3, vu1_3);
            float32x4_t c1 = vdupq_n_f32(-2.0f * vaddvq_f32(d1));
            r0 = vfmaq_f32(r0, c1, vu1_0); r1 = vfmaq_f32(r1, c1, vu1_1);
            r2 = vfmaq_f32(r2, c1, vu1_2); r3 = vfmaq_f32(r3, c1, vu1_3);

            float32x4_t d2 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(r0, vu2_0), r1, vu2_1), r2, vu2_2), r3, vu2_3);
            float32x4_t c2 = vdupq_n_f32(-2.0f * vaddvq_f32(d2));
            r0 = vfmaq_f32(r0, c2, vu2_0); r1 = vfmaq_f32(r1, c2, vu2_1);
            r2 = vfmaq_f32(r2, c2, vu2_2); r3 = vfmaq_f32(r3, c2, vu2_3);

            float32x4_t vk = vdupq_n_f32(k[i]);
            r0 = vfmaq_f32(r0, vk, vv0); r1 = vfmaq_f32(r1, vk, vv1);
            r2 = vfmaq_f32(r2, vk, vv2); r3 = vfmaq_f32(r3, vk, vv3);

            vst1q_f32(row, r0); vst1q_f32(row + 4, r1);
            vst1q_f32(row + 8, r2); vst1q_f32(row + 12, r3);

            float32x4_t vq = vdupq_n_f32(q[i]);
            vy0 = vfmaq_f32(vy0, vq, r0); vy1 = vfmaq_f32(vy1, vq, r1);
            vy2 = vfmaq_f32(vy2, vq, r2); vy3 = vfmaq_f32(vy3, vq, r3);
        }
        vst1q_f32(y, vy0); vst1q_f32(y + 4, vy1); vst1q_f32(y + 8, vy2); vst1q_f32(y + 12, vy3);
    } else { // K == 8
        float32x4_t vg0 = vld1q_f32(g), vg1 = vld1q_f32(g + 4);
        float32x4_t vu1_0 = vld1q_f32(u1), vu1_1 = vld1q_f32(u1 + 4);
        float32x4_t vu2_0 = vld1q_f32(u2), vu2_1 = vld1q_f32(u2 + 4);
        float32x4_t vv0 = vld1q_f32(v), vv1 = vld1q_f32(v + 4);
        float32x4_t vy0 = vdupq_n_f32(0.0f), vy1 = vdupq_n_f32(0.0f);

        for (int i = 0; i < 8; ++i) {
            float* row = S + i * 8;
            float32x4_t r0 = vmulq_f32(vld1q_f32(row), vg0);
            float32x4_t r1 = vmulq_f32(vld1q_f32(row + 4), vg1);

            float32x4_t c1 = vdupq_n_f32(-2.0f * vaddvq_f32(vfmaq_f32(vmulq_f32(r0, vu1_0), r1, vu1_1)));
            r0 = vfmaq_f32(r0, c1, vu1_0); r1 = vfmaq_f32(r1, c1, vu1_1);

            float32x4_t c2 = vdupq_n_f32(-2.0f * vaddvq_f32(vfmaq_f32(vmulq_f32(r0, vu2_0), r1, vu2_1)));
            r0 = vfmaq_f32(r0, c2, vu2_0); r1 = vfmaq_f32(r1, c2, vu2_1);

            float32x4_t vk = vdupq_n_f32(k[i]);
            r0 = vfmaq_f32(r0, vk, vv0); r1 = vfmaq_f32(r1, vk, vv1);

            vst1q_f32(row, r0); vst1q_f32(row + 4, r1);

            float32x4_t vq = vdupq_n_f32(q[i]);
            vy0 = vfmaq_f32(vy0, vq, r0); vy1 = vfmaq_f32(vy1, vq, r1);
        }
        vst1q_f32(y, vy0); vst1q_f32(y + 4, vy1);
    }
}

struct BlockW {
    std::vector<float> n1;
    LinearINT8 qkv;   // d -> 3 * ds
    LinearINT8 u1_p;  // d -> ds
    LinearINT8 u2_p;  // d -> ds
    LinearINT8 g_p;   // d -> ds (+bias)
    LinearINT8 out_p; // ds -> d
    std::vector<float> n2;
    LinearINT8 wu;    // d -> hd
    LinearINT8 wv;    // d -> hd
    LinearINT8 wo;    // hd -> d
};

struct CartanModel {
    int vocab, d, L, nh, k, ds, hd;
    std::vector<float> tok; // [vocab * d]
    LinearINT8 head;        // d -> vocab (tied weights)
    std::vector<float> nf;  // [d]
    std::vector<BlockW> blocks;
};

static CartanModel load_model(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path.c_str()); exit(1); }
    int32_t hdr[6];
    read_exact(f, hdr, sizeof(hdr));
    CartanModel m;
    m.vocab = hdr[0]; m.d = hdr[1]; m.L = hdr[2];
    m.nh = hdr[3]; m.k = hdr[4]; m.hd = hdr[5];
    m.ds = m.nh * m.k;

    m.tok.resize((size_t)m.vocab * m.d);
    read_exact(f, m.tok.data(), m.tok.size() * sizeof(float));
    // Build tied head INT8 matrix from tok
    m.head.in_f = m.d;
    m.head.in_pad = pad16(m.d);
    m.head.out_f = m.vocab;
    m.head.wq.assign((size_t)m.vocab * m.head.in_pad, 0);
    m.head.wf.assign((size_t)m.vocab * m.head.in_pad, 0.0f);
    m.head.scale.resize(m.vocab);
    for (int r = 0; r < m.vocab; ++r) {
        const float* row = m.tok.data() + (size_t)r * m.d;
        float amax = 0.0f;
        for (int c = 0; c < m.d; ++c) {
            float v = fabsf(row[c]);
            if (v > amax) amax = v;
            m.head.wf[(size_t)r * m.head.in_pad + c] = row[c];
        }
        float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        float inv = 1.0f / sc;
        m.head.scale[r] = sc;
        int8_t* dst = m.head.wq.data() + (size_t)r * m.head.in_pad;
        for (int c = 0; c < m.d; ++c) {
            int q = (int)lrintf(row[c] * inv);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dst[c] = (int8_t)q;
        }
    }

    m.blocks.resize(m.L);
    for (int li = 0; li < m.L; ++li) {
        auto& b = m.blocks[li];
        b.n1.resize(m.d); read_exact(f, b.n1.data(), m.d * sizeof(float));
        b.qkv   = load_linear(f, m.d, 3 * m.ds, false);
        b.u1_p  = load_linear(f, m.d, m.ds, false);
        b.u2_p  = load_linear(f, m.d, m.ds, false);
        b.g_p   = load_linear(f, m.d, m.ds, true);
        b.out_p = load_linear(f, m.ds, m.d, false);
        b.n2.resize(m.d); read_exact(f, b.n2.data(), m.d * sizeof(float));
        b.wu    = load_linear(f, m.d, m.hd, false);
        b.wv    = load_linear(f, m.d, m.hd, false);
        b.wo    = load_linear(f, m.hd, m.d, false);
    }
    m.nf.resize(m.d);
    read_exact(f, m.nf.data(), m.d * sizeof(float));
    fclose(f);
    return m;
}

int main(int argc, char** argv) {
    if (argc < 6) {
        fprintf(stderr, "Usage: %s <weights.bin> <tokens.bin> <n_warmup> <n_bench> <int8|fp32> [logits_out.bin]\n", argv[0]);
        return 1;
    }
    std::string w_path = argv[1];
    std::string t_path = argv[2];
    int n_warmup = atoi(argv[3]);
    int n_bench = atoi(argv[4]);
    bool use_int8 = (std::string(argv[5]) == "int8");
    std::string out_path = (argc >= 7) ? argv[6] : "";

    CartanModel m = load_model(w_path);

    FILE* tf = fopen(t_path.c_str(), "rb");
    if (!tf) { fprintf(stderr, "Cannot open %s\n", t_path.c_str()); return 1; }
    fseek(tf, 0, SEEK_END);
    size_t n_toks = (size_t)ftell(tf) / sizeof(int32_t);
    fseek(tf, 0, SEEK_SET);
    std::vector<int32_t> toks(n_toks);
    read_exact(tf, toks.data(), n_toks * sizeof(int32_t));
    fclose(tf);

    const int d = m.d, ds = m.ds, hd = m.hd, K = m.k, H = m.nh, L = m.L;
    const int d_pad = pad16(d), ds_pad = pad16(ds), hd_pad = pad16(hd);

    std::vector<float> states((size_t)L * H * K * K, 0.0f);
    std::vector<float> x(d_pad, 0.0f), xn(d_pad, 0.0f), tmp_d(d_pad, 0.0f);
    std::vector<float> qkv_buf(3 * ds), u1_buf(ds), u2_buf(ds), g_buf(ds), y_buf(ds_pad, 0.0f);
    std::vector<float> u_buf(hd_pad, 0.0f), v_buf(hd_pad, 0.0f);
    std::vector<float> logits(m.vocab, 0.0f);
    std::vector<int8_t> xq_d(d_pad, 0), xq_ds(ds_pad, 0), xq_hd(hd_pad, 0);

    auto run_step = [&](int tok_id) {
        memcpy(x.data(), m.tok.data() + (size_t)tok_id * d, d * sizeof(float));
        for (int li = 0; li < L; ++li) {
            const auto& b = m.blocks[li];
            rmsnorm_neon(x.data(), b.n1.data(), xn.data(), d);
            if (use_int8) {
                float xsc = quantize_vec_neon(xn.data(), d, d_pad, xq_d.data());
                gemv_int8_neon(b.qkv,  xq_d.data(), xsc, qkv_buf.data());
                gemv_int8_neon(b.u1_p, xq_d.data(), xsc, u1_buf.data());
                gemv_int8_neon(b.u2_p, xq_d.data(), xsc, u2_buf.data());
                gemv_int8_neon(b.g_p,  xq_d.data(), xsc, g_buf.data());
            } else {
                gemv_fp32_neon(b.qkv,  xn.data(), qkv_buf.data());
                gemv_fp32_neon(b.u1_p, xn.data(), u1_buf.data());
                gemv_fp32_neon(b.u2_p, xn.data(), u2_buf.data());
                gemv_fp32_neon(b.g_p,  xn.data(), g_buf.data());
            }
            float* q_all = qkv_buf.data();
            float* k_all = qkv_buf.data() + ds;
            float* v_all = qkv_buf.data() + 2 * ds;
            for (int i = 0; i < ds; ++i) g_buf[i] = 1.0f / (1.0f + expf(-g_buf[i]));

            float* S_layer = states.data() + (size_t)li * H * K * K;
            for (int h = 0; h < H; ++h) {
                float* kh = k_all + h * K;
                float* u1h = u1_buf.data() + h * K;
                float* u2h = u2_buf.data() + h * K;
                l2_normalize_k(kh, K);
                l2_normalize_k(u1h, K);
                l2_normalize_k(u2h, K);
                cartan_sok_step_head(
                    S_layer + (size_t)h * K * K,
                    q_all + h * K, kh, v_all + h * K, g_buf.data() + h * K,
                    u1h, u2h, y_buf.data() + h * K, K
                );
            }
            if (use_int8) {
                float ysc = quantize_vec_neon(y_buf.data(), ds, ds_pad, xq_ds.data());
                gemv_int8_neon(b.out_p, xq_ds.data(), ysc, tmp_d.data());
            } else {
                gemv_fp32_neon(b.out_p, y_buf.data(), tmp_d.data());
            }
            for (int i = 0; i < d; i += 4) {
                vst1q_f32(x.data() + i, vaddq_f32(vld1q_f32(x.data() + i), vld1q_f32(tmp_d.data() + i)));
            }

            // Pure-⊙ MLP (zero nonlinearities!)
            rmsnorm_neon(x.data(), b.n2.data(), xn.data(), d);
            if (use_int8) {
                float xsc = quantize_vec_neon(xn.data(), d, d_pad, xq_d.data());
                gemv_int8_neon(b.wu, xq_d.data(), xsc, u_buf.data());
                gemv_int8_neon(b.wv, xq_d.data(), xsc, v_buf.data());
            } else {
                gemv_fp32_neon(b.wu, xn.data(), u_buf.data());
                gemv_fp32_neon(b.wv, xn.data(), v_buf.data());
            }
            for (int i = 0; i < hd_pad; i += 4) {
                vst1q_f32(u_buf.data() + i, vmulq_f32(vld1q_f32(u_buf.data() + i), vld1q_f32(v_buf.data() + i)));
            }
            for (int i = hd; i < hd_pad; ++i) u_buf[i] = 0.0f;
            if (use_int8) {
                float usc = quantize_vec_neon(u_buf.data(), hd, hd_pad, xq_hd.data());
                gemv_int8_neon(b.wo, xq_hd.data(), usc, tmp_d.data());
            } else {
                gemv_fp32_neon(b.wo, u_buf.data(), tmp_d.data());
            }
            for (int i = 0; i < d; i += 4) {
                vst1q_f32(x.data() + i, vaddq_f32(vld1q_f32(x.data() + i), vld1q_f32(tmp_d.data() + i)));
            }
        }
        rmsnorm_neon(x.data(), m.nf.data(), xn.data(), d);
        if (use_int8) {
            float xsc = quantize_vec_neon(xn.data(), d, d_pad, xq_d.data());
            gemv_int8_neon(m.head, xq_d.data(), xsc, logits.data());
        } else {
            gemv_fp32_neon(m.head, xn.data(), logits.data());
        }
    };

    // Mode "int8_eval" or "fp32_eval": compute exact autoregressive NLL & bpc on entire token stream (including softmax!)
    std::string mode_str = argv[5];
    bool eval_stream = (mode_str == "int8_eval" || mode_str == "fp32_eval");
    use_int8 = (mode_str == "int8" || mode_str == "int8_eval");

    if (eval_stream) {
        std::fill(states.begin(), states.end(), 0.0f);
        double total_bits = 0.0;
        int n_eval = (int)n_toks - 1;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n_eval; ++i) {
            run_step(toks[i]);
            int tgt = toks[i + 1];
            float mx = logits[0];
            for (int v = 1; v < m.vocab; ++v) if (logits[v] > mx) mx = logits[v];
            double sum_exp = 0.0;
            for (int v = 0; v < m.vocab; ++v) sum_exp += exp((double)(logits[v] - mx));
            double logp = (double)(logits[tgt] - mx) - log(sum_exp);
            total_bits += (-logp / log(2.0));
        }
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        double tok_s = (double)n_eval / sec;
        if (!out_path.empty()) {
            FILE* of = fopen(out_path.c_str(), "wb");
            fwrite(logits.data(), sizeof(float), m.vocab, of);
            fclose(of);
        }
        printf("EVAL MODE=%s N=%d TOTAL_BITS=%.2f SEC=%.4f TOK_S=%.1f\n",
               use_int8 ? "int8" : "fp32", n_eval, total_bits, sec, tok_s);
        return 0;
    }

    // If dumping logits for parity check, run exact deterministic sequence without warmup
    if (!out_path.empty()) {
        std::fill(states.begin(), states.end(), 0.0f);
        for (int i = 0; i < (int)n_toks; ++i) run_step(toks[i]);
        FILE* of = fopen(out_path.c_str(), "wb");
        fwrite(logits.data(), sizeof(float), m.vocab, of);
        fclose(of);
    }

    // Reset state & run strict timing benchmark
    std::fill(states.begin(), states.end(), 0.0f);
    for (int i = 0; i < n_warmup; ++i) run_step(toks[i % n_toks]);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_bench; ++i) run_step(toks[i % n_toks]);
    auto t1 = std::chrono::steady_clock::now();

    double sec = std::chrono::duration<double>(t1 - t0).count();
    double ms_per_tok = 1000.0 * sec / (double)n_bench;
    double tok_s = (double)n_bench / sec;
    double state_kb = (double)(L * H * K * K * 4) / 1024.0;
    printf("MODE=%s K=%d D=%d L=%d MS=%.5f TOK_S=%.1f STATE_KB=%.2f SUM=%.4f\n",
           use_int8 ? "int8" : "fp32", K, d, L, ms_per_tok, tok_s, state_kb, logits[0]);
    return 0;
}
