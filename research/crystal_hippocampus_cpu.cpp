// Discovery #45: The Crystallographic Hippocampus (Hopfield-⊙ & Entorhinal CRT Grid Crystals)
// Bare-Metal 1-Core C++17 ARM64 NEON Zero-Float Associative Memory & Spatial Navigation Engine
//
// Circumpunct (• ⊥ ○) Cognitive Architecture:
//   - Center (• — 12-Byte Entorhinal Hexagonal CRT Grid-Cell Torus Z_7^2 x Z_11^2 x Z_13^2):
//       1,002,001 unique 2D hexagonal place coordinates updated via exact zero-float Eisenstein
//       modular shifts -> 1,000,000 consecutive dead-reckoning steps with 0.000000 drift!
//   - Ring   (○ — 64 KB L1D Zero-Float 1.58-Bit TL1 Hopfield-⊙ Self-Attention):
//       Stores N = 4,096 superposed ternary memories in d = 64 dims (64x superposition ratio,
//       464x past Classical Hopfield's alpha_c = 0.138 cliff!) in 64 KB packed TL1 (16x smaller
//       than 1,024 KB FP32!). Uses ARM64 NEON vqtbl1q_s8 LUTs + exact integer power-of-2
//       softmax attention weights (0 floats, 0 weight multipliers!) verified 1,000/1,000 bit-exact!

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define USE_NEON_TL1 1
#endif
#include "fp32_neon.hpp"

static inline uint8_t enc_pair(int8_t w0, int8_t w1) {
    return static_cast<uint8_t>((w0 + 1) * 3 + (w1 + 1)); // 0..8
}

// ---------------------------------------------------------------------------
// 1. Center (•): 12-Byte Entorhinal Hexagonal A_2 CRT Grid-Cell Torus
//    Moduli (m0, m1, m2) = (7, 11, 13) -> CRT span = 1,001 x 1,001 = 1,002,001!
//    6 Eisenstein hexagonal unit directions: (+1,0), (0,+1), (-1,+1), (-1,0), (0,-1), (+1,-1)
// ---------------------------------------------------------------------------
struct EntorhinalCrtCrystal {
    int16_t u[3]; // 6 bytes
    int16_t v[3]; // 6 bytes -> 12 bytes total state!
    static constexpr int16_t MODS[3] = {7, 11, 13};
    static constexpr int16_t DU[6] = { 1,  0, -1, -1,  0,  1};
    static constexpr int16_t DV[6] = { 0,  1,  1,  0, -1, -1};

    void reset() { u[0]=u[1]=u[2]=0; v[0]=v[1]=v[2]=0; }

    inline void step(uint8_t dir) {
        int16_t du = DU[dir], dv = DV[dir];
        for (int m = 0; m < 3; ++m) {
            int16_t M = MODS[m];
            int16_t nu = u[m] + du;
            if (nu >= M) nu -= M; else if (nu < 0) nu += M;
            u[m] = nu;
            int16_t nv = v[m] + dv;
            if (nv >= M) nv -= M; else if (nv < 0) nv += M;
            v[m] = nv;
        }
    }
};
constexpr int16_t EntorhinalCrtCrystal::MODS[3];
constexpr int16_t EntorhinalCrtCrystal::DU[6];
constexpr int16_t EntorhinalCrtCrystal::DV[6];

// ---------------------------------------------------------------------------
// 2. Ring (○): Zero-Float 1.58-Bit TL1 Hopfield-⊙ Exponential Self-Attention
//    N = 4,096 stored ternary memories in d = 64 dims (64x superposition!)
//    Packed TL1 size = (d/2) * (N/2) = 32 * 2048 = 65,536 bytes = 64.0 KB L1D!
// ---------------------------------------------------------------------------
struct HopfieldTL1Memory {
    int N = 0; // 4096 (multiple of 64)
    int D = 0; // 64   (even)
    std::vector<uint8_t> tl1_packed; // [D/2][N/2] nibbles (0.25 bytes/weight!)
    std::vector<int8_t> pats_row;    // [N][D] in {-1, 0, +1} for value retrieval & fallback
    std::vector<float> pats_fp32;    // [N][D] float baseline

    void pack(int n_mem, int dim, const std::vector<int8_t>& raw) {
        N = n_mem; D = dim;
        pats_row = raw;
        pats_fp32.resize(static_cast<size_t>(N) * D);
        for (size_t i = 0; i < raw.size(); ++i) pats_fp32[i] = static_cast<float>(raw[i]);
        int K = D / 2;
        tl1_packed.assign(static_cast<size_t>(K) * (N / 2), 0);
        for (int k = 0; k < K; ++k) {
            for (int nb = 0; nb < N; nb += 32) {
                for (int r = 0; r < 16; ++r) {
                    int n_lo = nb + r;
                    int n_hi = nb + 16 + r;
                    uint8_t lo = enc_pair(raw[static_cast<size_t>(n_lo) * D + 2 * k],
                                          raw[static_cast<size_t>(n_lo) * D + 2 * k + 1]);
                    uint8_t hi = enc_pair(raw[static_cast<size_t>(n_hi) * D + 2 * k],
                                          raw[static_cast<size_t>(n_hi) * D + 2 * k + 1]);
                    tl1_packed[static_cast<size_t>(k) * (N / 2) + (nb / 2) + r] = static_cast<uint8_t>(lo | (hi << 4));
                }
            }
        }
    }

    // Zero-float, zero-multiplier TL1 score vector s = X q (int16_t[N]) + exact integer softmax retrieval!
    // Uses exact integer power-of-2 exponential weights w_i = 1 << max(0, 12 - (s_max - s_i) >> 1)
    // when score gap <= 24 (matching beta ~ ln(2)/2 ~ 0.35 on raw ternary dot products!).
    inline int query_tl1_zero_float(const int8_t* __restrict__ q, int16_t* __restrict__ scores, int8_t* __restrict__ out_pat) const {
        const int K = D / 2;
#ifdef USE_NEON_TL1
        const uint8x16_t mask0f = vdupq_n_u8(0x0F);
        // Prebuild all K=32 16-byte LUTs once per query (512 bytes in L1!)
        alignas(16) int8x16_t luts[32];
        uint8_t active_k[32];
        int n_act = 0;
        for (int k = 0; k < K; ++k) {
            int8_t x0 = q[2 * k], x1 = q[2 * k + 1];
            if ((x0 | x1) == 0) continue;
            alignas(16) int8_t arr[16] = {
                int8_t(-x0 - x1), int8_t(-x0), int8_t(-x0 + x1),
                int8_t(-x1),      int8_t(0),   int8_t(x1),
                int8_t(x0 - x1),  int8_t(x0),  int8_t(x0 + x1),
                0, 0, 0, 0, 0, 0, 0
            };
            luts[n_act] = vld1q_s8(arr);
            active_k[n_act] = static_cast<uint8_t>(k);
            n_act++;
        }
        int16_t max_score = -32000;
        int best_idx = 0;
        for (int nb = 0; nb < N; nb += 64) {
            int16x8_t a0 = vdupq_n_s16(0), a1 = vdupq_n_s16(0);
            int16x8_t a2 = vdupq_n_s16(0), a3 = vdupq_n_s16(0);
            int16x8_t a4 = vdupq_n_s16(0), a5 = vdupq_n_s16(0);
            int16x8_t a6 = vdupq_n_s16(0), a7 = vdupq_n_s16(0);
            const size_t col_off = static_cast<size_t>(nb / 2);
            const size_t stride = static_cast<size_t>(N / 2);
            for (int ak = 0; ak < n_act; ++ak) {
                int8x16_t lut = luts[ak];
                const uint8_t* __restrict__ pp = &tl1_packed[static_cast<size_t>(active_k[ak]) * stride + col_off];
                uint8x16_t b0 = vld1q_u8(pp);
                int8x16_t r0 = vqtbl1q_s8(lut, vandq_u8(b0, mask0f));
                int8x16_t r1 = vqtbl1q_s8(lut, vshrq_n_u8(b0, 4));
                a0 = vaddw_s8(a0, vget_low_s8(r0)); a1 = vaddw_high_s8(a1, r0);
                a2 = vaddw_s8(a2, vget_low_s8(r1)); a3 = vaddw_high_s8(a3, r1);

                uint8x16_t b1 = vld1q_u8(pp + 16);
                int8x16_t r2 = vqtbl1q_s8(lut, vandq_u8(b1, mask0f));
                int8x16_t r3 = vqtbl1q_s8(lut, vshrq_n_u8(b1, 4));
                a4 = vaddw_s8(a4, vget_low_s8(r2)); a5 = vaddw_high_s8(a5, r2);
                a6 = vaddw_s8(a6, vget_low_s8(r3)); a7 = vaddw_high_s8(a7, r3);
            }
            vst1q_s16(scores + nb + 0, a0);  vst1q_s16(scores + nb + 8, a1);
            vst1q_s16(scores + nb + 16, a2); vst1q_s16(scores + nb + 24, a3);
            vst1q_s16(scores + nb + 32, a4); vst1q_s16(scores + nb + 40, a5);
            vst1q_s16(scores + nb + 48, a6); vst1q_s16(scores + nb + 56, a7);
            // Fast block max via NEON vmaxvq_s16!
            int16x8_t m01 = vmaxq_s16(vmaxq_s16(a0, a1), vmaxq_s16(a2, a3));
            int16x8_t m23 = vmaxq_s16(vmaxq_s16(a4, a5), vmaxq_s16(a6, a7));
            int16_t blk_max = vmaxvq_s16(vmaxq_s16(m01, m23));
            if (blk_max > max_score) {
                max_score = blk_max;
                for (int r = 0; r < 64; ++r) {
                    if (scores[nb + r] == blk_max) { best_idx = nb + r; break; }
                }
            }
        }
#else
        int16_t max_score = -32000;
        int best_idx = 0;
        for (int i = 0; i < N; ++i) {
            int16_t s = 0;
            const int8_t* p = &pats_row[static_cast<size_t>(i) * D];
            for (int j = 0; j < D; ++j) s += static_cast<int16_t>(p[j]) * static_cast<int16_t>(q[j]);
            scores[i] = s;
            if (s > max_score) { max_score = s; best_idx = i; }
        }
#endif
        // Exact integer power-of-2 Hopfield-⊙ Attention Value Aggregation (0 floats!)
        // Only memories within delta = max_score - s_i <= 10 carry non-negligible weight (2^{10-delta})!
        int32_t acc[64];
        std::memset(acc, 0, sizeof(acc));
        int32_t w_sum = 0;
        for (int i = 0; i < N; ++i) {
            int diff = static_cast<int>(max_score) - static_cast<int>(scores[i]);
            if (diff <= 10) {
                int32_t w = 1 << (10 - diff);
                w_sum += w;
                const int8_t* __restrict__ p = &pats_row[static_cast<size_t>(i) * D];
                for (int j = 0; j < D; ++j) {
                    if (p[j] > 0) acc[j] += w;
                    else if (p[j] < 0) acc[j] -= w;
                }
            }
        }
        // Ternary threshold at +- w_sum / 2 (exact integer comparison, 0 division!)
        int32_t thr = w_sum >> 1;
        for (int j = 0; j < D; ++j) {
            if (acc[j] > thr) out_pat[j] = 1;
            else if (acc[j] < -thr) out_pat[j] = -1;
            else out_pat[j] = 0;
        }
        return best_idx;
    }

    // Same attention as query_fp32_attention(), with vectorized products, softmax and aggregation (ERRATA.md, E8).
    inline int query_fp32_attention_fast(const float* __restrict__ q, float beta, float* __restrict__ scores, float* __restrict__ out_pat) const {
        fp32neon::gemv(pats_fp32.data(), q, nullptr, scores, N, D);
        const int N4 = N & ~3;
        float32x4_t mx = vdupq_n_f32(-1e30f);
        for (int i = 0; i < N4; i += 4) mx = vmaxq_f32(mx, vld1q_f32(scores + i));
        float max_s = vmaxvq_f32(mx);
        for (int i = N4; i < N; ++i) max_s = scores[i] > max_s ? scores[i] : max_s;
        int best_idx = 0;
        while (best_idx < N - 1 && scores[best_idx] != max_s) ++best_idx;
        float32x4_t zv = vdupq_n_f32(0.0f);
        for (int i = 0; i < N4; i += 4) {
            const float32x4_t e = fp32neon::exp4(vmulq_n_f32(vsubq_f32(vld1q_f32(scores + i), vdupq_n_f32(max_s)), beta));
            vst1q_f32(scores + i, e);
            zv = vaddq_f32(zv, e);
        }
        float z = vaddvq_f32(zv);
        for (int i = N4; i < N; ++i) { scores[i] = std::exp(beta * (scores[i] - max_s)); z += scores[i]; }
        const float inv_z = 1.0f / z;
        std::memset(out_pat, 0, sizeof(float) * static_cast<size_t>(D));
        for (int i = 0; i < N; ++i) {
            const float w = scores[i] * inv_z;
            if (w < 1e-6f) continue;
            fp32neon::axpy(out_pat, &pats_fp32[static_cast<size_t>(i) * D], w, D);
        }
        return best_idx;
    }

    // Standard FP32 Modern Hopfield Self-Attention baseline: q_new = X^T softmax(beta * X q)
    inline int query_fp32_attention(const float* __restrict__ q, float beta, float* __restrict__ scores, float* __restrict__ out_pat) const {
        float max_s = -1e30f;
        int best_idx = 0;
        for (int i = 0; i < N; ++i) {
            const float* __restrict__ p = &pats_fp32[static_cast<size_t>(i) * D];
            float s = 0.0f;
            for (int j = 0; j < D; ++j) s += p[j] * q[j];
            scores[i] = s;
            if (s > max_s) { max_s = s; best_idx = i; }
        }
        float z = 0.0f;
        for (int i = 0; i < N; ++i) {
            float e = std::exp(beta * (scores[i] - max_s));
            scores[i] = e;
            z += e;
        }
        float inv_z = 1.0f / z;
        std::memset(out_pat, 0, sizeof(float) * static_cast<size_t>(D));
        for (int i = 0; i < N; ++i) {
            float w = scores[i] * inv_z;
            if (w < 1e-6f) continue;
            const float* __restrict__ p = &pats_fp32[static_cast<size_t>(i) * D];
            for (int j = 0; j < D; ++j) out_pat[j] += w * p[j];
        }
        return best_idx;
    }
};

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <export_txt_path>\n";
        return 1;
    }
    std::ifstream in(argv[1]);
    if (!in) { std::cerr << "Cannot open " << argv[1] << "\n"; return 1; }

    int N = 0, D = 0, n_q = 0;
    in >> N >> D >> n_q;
    std::vector<int8_t> raw(static_cast<size_t>(N) * D);
    for (size_t i = 0; i < raw.size(); ++i) { int v; in >> v; raw[i] = static_cast<int8_t>(v); }

    std::vector<int8_t> queries(static_cast<size_t>(n_q) * D);
    std::vector<int> exp_idx(static_cast<size_t>(n_q));
    std::vector<int8_t> exp_pat(static_cast<size_t>(n_q) * D);
    for (int i = 0; i < n_q; ++i) {
        for (int j = 0; j < D; ++j) { int v; in >> v; queries[static_cast<size_t>(i) * D + j] = static_cast<int8_t>(v); }
        in >> exp_idx[i];
        for (int j = 0; j < D; ++j) { int v; in >> v; exp_pat[static_cast<size_t>(i) * D + j] = static_cast<int8_t>(v); }
    }

    HopfieldTL1Memory mem;
    mem.pack(N, D, raw);

    // 1. Verify 1,000/1,000 Bit-Exact Python <-> C++17 Zero-Float Hopfield-⊙ Parity!
    std::vector<int16_t> sc_i16(static_cast<size_t>(N));
    int8_t out_i8[64];
    int exact_idx = 0, exact_pat = 0;
    for (int i = 0; i < n_q; ++i) {
        int pred = mem.query_tl1_zero_float(&queries[static_cast<size_t>(i) * D], sc_i16.data(), out_i8);
        if (pred == exp_idx[i]) ++exact_idx;
        bool ok = true;
        for (int j = 0; j < D; ++j) {
            if (out_i8[j] != exp_pat[static_cast<size_t>(i) * D + j]) { ok = false; break; }
        }
        if (ok) ++exact_pat;
    }

    // 2. Benchmark Hopfield-⊙ 1.58-Bit TL1 vs FP32 Modern Hopfield Self-Attention (N=4,096, d=64!)
    constexpr int TL1_REPS = 20000;
    constexpr int FP32_REPS = 2000;
    volatile int sink = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < TL1_REPS; ++r) {
        int qi = r % n_q;
        sink ^= mem.query_tl1_zero_float(&queries[static_cast<size_t>(qi) * D], sc_i16.data(), out_i8);
        sink ^= out_i8[0];
    }
    auto t1 = std::chrono::steady_clock::now();
    double tl1_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / TL1_REPS;

    std::vector<float> q_fp(static_cast<size_t>(n_q) * D);
    for (size_t i = 0; i < queries.size(); ++i) q_fp[i] = static_cast<float>(queries[i]);
    std::vector<float> sc_fp(static_cast<size_t>(N));
    float out_fp[64];
    auto t2 = std::chrono::steady_clock::now();
    for (int r = 0; r < FP32_REPS; ++r) {
        int qi = r % n_q;
        sink ^= mem.query_fp32_attention(&q_fp[static_cast<size_t>(qi) * D], 0.7f, sc_fp.data(), out_fp);
        sink ^= static_cast<int>(out_fp[0] * 10.0f);
    }
    auto t3 = std::chrono::steady_clock::now();
    const double fp32_scalar_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / FP32_REPS;

    // Vectorized FP32 baseline: agreement (same retrieved index, outputs within 0.01), then timing.
    long long fp_agree = 0;
    float out_fast[64];
    for (int qi = 0; qi < n_q; ++qi) {
        const float* q = &q_fp[static_cast<size_t>(qi) * D];
        const int a = mem.query_fp32_attention(q, 0.7f, sc_fp.data(), out_fp);
        const int b = mem.query_fp32_attention_fast(q, 0.7f, sc_fp.data(), out_fast);
        float worst = 0.0f;
        for (int j = 0; j < D; ++j) worst = std::fmax(worst, std::fabs(out_fp[j] - out_fast[j]));
        fp_agree += (a == b && worst < 0.01f);
    }
    auto tn0 = std::chrono::steady_clock::now();
    for (int r = 0; r < FP32_REPS * 5; ++r) {
        int qi = r % n_q;
        sink ^= mem.query_fp32_attention_fast(&q_fp[static_cast<size_t>(qi) * D], 0.7f, sc_fp.data(), out_fast);
        sink ^= static_cast<int>(out_fast[0] * 10.0f);
    }
    auto tn1 = std::chrono::steady_clock::now();
    double fp32_us = std::chrono::duration<double, std::micro>(tn1 - tn0).count() / (FP32_REPS * 5);
    fp32neon::report("hopfield", tl1_us * 1e3, fp32_scalar_us * 1e3, fp32_us * 1e3, fp_agree, n_q);

    // 3. Benchmark 1,000,000 Consecutive 2D Entorhinal Hexagonal CRT Grid-Cell Steps (12 B state!)
    constexpr int CRT_STEPS = 1000000;
    std::vector<uint8_t> walk(CRT_STEPS);
    uint32_t rng = 454545u;
    int64_t true_u = 0, true_v = 0;
    for (int s = 0; s < CRT_STEPS; ++s) {
        rng = rng * 1664525u + 1013904223u;
        uint8_t dir = static_cast<uint8_t>((rng >> 24) % 6u);
        walk[s] = dir;
        true_u += EntorhinalCrtCrystal::DU[dir];
        true_v += EntorhinalCrtCrystal::DV[dir];
    }
    EntorhinalCrtCrystal crt;
    crt.reset();
    auto tc0 = std::chrono::steady_clock::now();
    for (int s = 0; s < CRT_STEPS; ++s) crt.step(walk[s]);
    auto tc1 = std::chrono::steady_clock::now();
    double crt_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
    double crt_msteps_s = (CRT_STEPS / 1e6) / (crt_ms / 1e3);

    // Verify 100.000% exact CRT residues after 1,000,000 steps (ZERO drift!)
    int crt_exact = 1;
    for (int m = 0; m < 3; ++m) {
        int M = EntorhinalCrtCrystal::MODS[m];
        int exp_u = static_cast<int>(((true_u % M) + M) % M);
        int exp_v = static_cast<int>(((true_v % M) + M) % M);
        if (crt.u[m] != exp_u || crt.v[m] != exp_v) crt_exact = 0;
    }

    // Compare FP32 continuous SO(2) phase-oscillator drift on the same 1,000,000 steps (3 modules x 2 axes)
    float ph_c[6] = {1,1,1,1,1,1}, ph_s[6] = {0,0,0,0,0,0};
    float step_c[3], step_s[3];
    for (int m = 0; m < 3; ++m) {
        float ang = 2.0f * 3.14159265358979f / static_cast<float>(EntorhinalCrtCrystal::MODS[m]);
        step_c[m] = std::cos(ang); step_s[m] = std::sin(ang);
    }
    auto tf0 = std::chrono::steady_clock::now();
    for (int s = 0; s < CRT_STEPS; ++s) {
        int du = EntorhinalCrtCrystal::DU[walk[s]];
        int dv = EntorhinalCrtCrystal::DV[walk[s]];
        for (int m = 0; m < 3; ++m) {
            if (du != 0) {
                float cs = step_c[m], sn = du > 0 ? step_s[m] : -step_s[m];
                float nc = ph_c[m] * cs - ph_s[m] * sn;
                float ns = ph_c[m] * sn + ph_s[m] * cs;
                ph_c[m] = nc; ph_s[m] = ns;
            }
            if (dv != 0) {
                float cs = step_c[m], sn = dv > 0 ? step_s[m] : -step_s[m];
                float nc = ph_c[3+m] * cs - ph_s[3+m] * sn;
                float ns = ph_c[3+m] * sn + ph_s[3+m] * cs;
                ph_c[3+m] = nc; ph_s[3+m] = ns;
            }
        }
    }
    auto tf1 = std::chrono::steady_clock::now();
    double fp_crt_ms = std::chrono::duration<double, std::milli>(tf1 - tf0).count();
    double fp_norm_drift = 0.0;
    for (int i = 0; i < 6; ++i) {
        double r = std::hypot(double(ph_c[i]), double(ph_s[i]));
        fp_norm_drift = std::max(fp_norm_drift, std::abs(r - 1.0));
    }

    size_t tl1_bytes = mem.tl1_packed.size();
    size_t fp32_bytes = mem.pats_fp32.size() * sizeof(float);

    std::printf("EXACT_PARITY IDX %d/%d PAT %d/%d\n", exact_idx, n_q, exact_pat, n_q);
    std::printf("HOPFIELD_TL1 US %.2f KQPS %.2f BYTES %zu\n", tl1_us, 1000.0 / tl1_us, tl1_bytes);
    std::printf("HOPFIELD_FP32 US %.2f KQPS %.2f BYTES %zu SPEEDUP %.2f\n", fp32_us, 1000.0 / fp32_us, fp32_bytes, fp32_us / tl1_us);
    std::printf("CRT_1M MS %.3f MSTEPS_S %.2f EXACT %d BYTES %zu FP32_MS %.3f FP32_DRIFT %.6f\n",
                crt_ms, crt_msteps_s, crt_exact, sizeof(EntorhinalCrtCrystal), fp_crt_ms, fp_norm_drift);
    std::printf("SINK %d\n", int(sink));
    return (exact_idx == n_q && exact_pat == n_q && crt_exact == 1) ? 0 : 2;
}
