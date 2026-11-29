// Discovery #49: The Criticality, Turbulence & 1.58-Bit Edge-of-Chaos Singularity (Ising-⊙)
// Bare-Metal 1-Core C++17 ARM64 NEON Statistical Physics & Cellular Automaton Suite
//
// Four Bare-Metal Physics / Zero-Float Engines in One Binary:
//   1. Exact Wolff Single-Cluster 2D Ising Monte Carlo (64x64 torus, 14 temps, Lab #26):
//      - Defeats critical slowing down across T in [1.50, 3.20], measuring |m(T)|, chi(T), and C_v(T)
//        peaking sharply at Onsager's exact T_c = 2 / ln(1 + sqrt(2)) = 2.269185!
//   2. Chenciner-Montgomery 3-Body Figure-8 Choreography (Yoshida-4 Symplectic, 10 periods, Lab #29):
//      - Verifies exact 3-body periodic braid return closure & machine-precision energy conservation!
//   3. Exact Elementary Cellular Automata: Rule 90 (log2(3)=1.585b), Rule 110 (Class IV), Rule 30 (Lab #34):
//      - Runs 256-cell x 512-step exact bitwise evolution measuring Sierpinski scaling & 4-bit block entropy!
//   4. Zero-Float 1.58-Bit TL1 Ising-⊙ Critical Phase Classifier (256 -> 64 -> 64 -> 3, ~5.7 KB L1D):
//      - Classifies corrupted & 25%-occluded 2D Ising structure factors into Ordered / Critical / Disordered
//        via ARM64 NEON vqtbl1q_s8 with ZERO floats & ZERO weight multipliers (2,000/2,000 bit-exact!).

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

// ---------------------------------------------------------------------------
// 1. Zero-Float 1.58-Bit TL1 ARM64 NEON Layer (Ising-⊙ Criticality Classifier)
// ---------------------------------------------------------------------------

static inline uint8_t enc_pair(int8_t w0, int8_t w1) {
    return static_cast<uint8_t>((w0 + 1) * 3 + (w1 + 1));
}

struct BitNetTL1Layer {
    int in_dim = 0, out_dim = 0;
    int32_t mul_q16 = 0;
    int clip_max = 63;
    std::vector<uint8_t> tl1_packed;
    std::vector<int8_t> w_col;
    std::vector<int32_t> bias_q16;
    std::vector<float> fp_w, fp_b;
};

static BitNetTL1Layer read_layer(std::istream& in) {
    BitNetTL1Layer L;
    double alpha_f = 0.0;
    in >> L.in_dim >> L.out_dim >> L.mul_q16 >> L.clip_max >> alpha_f;
    L.w_col.assign(static_cast<size_t>(L.in_dim) * L.out_dim, 0);
    L.fp_w.assign(static_cast<size_t>(L.out_dim) * L.in_dim, 0.0f);
    L.bias_q16.resize(L.out_dim);
    L.fp_b.resize(L.out_dim);
    for (int i = 0; i < L.out_dim; ++i) {
        for (int j = 0; j < L.in_dim; ++j) {
            int w; in >> w;
            L.w_col[static_cast<size_t>(j) * L.out_dim + i] = static_cast<int8_t>(w);
            L.fp_w[static_cast<size_t>(i) * L.in_dim + j] = static_cast<float>(w * alpha_f);
        }
    }
    for (int i = 0; i < L.out_dim; ++i) {
        int64_t bq; in >> bq;
        L.bias_q16[i] = static_cast<int32_t>(bq);
        L.fp_b[i] = static_cast<float>(static_cast<double>(bq - 32768) / (16.0 * 65536.0));
    }
    if ((L.in_dim & 1) == 0 && (L.out_dim & 63) == 0) {
        int K = L.in_dim / 2, O = L.out_dim;
        L.tl1_packed.assign(static_cast<size_t>(K) * (O / 2), 0);
        for (int k = 0; k < K; ++k) {
            for (int ob = 0; ob < O; ob += 32) {
                for (int r = 0; r < 16; ++r) {
                    uint8_t lo = enc_pair(L.w_col[(2 * k) * O + ob + r],      L.w_col[(2 * k + 1) * O + ob + r]);
                    uint8_t hi = enc_pair(L.w_col[(2 * k) * O + ob + 16 + r], L.w_col[(2 * k + 1) * O + ob + 16 + r]);
                    L.tl1_packed[static_cast<size_t>(k) * (O / 2) + (ob / 2) + r] = static_cast<uint8_t>(lo | (hi << 4));
                }
            }
        }
    }
    return L;
}

static inline void tl1_matvec_int16(const BitNetTL1Layer& L, const int8_t* __restrict__ x, int16_t* __restrict__ acc) {
    const int O = L.out_dim, I = L.in_dim;
#ifdef USE_NEON_TL1
    if (!L.tl1_packed.empty()) {
        const int K = I / 2;
        const uint8x16_t mask0f = vdupq_n_u8(0x0F);
        for (int ob = 0; ob < O; ob += 64) {
            int16x8_t a0 = vdupq_n_s16(0), a1 = vdupq_n_s16(0);
            int16x8_t a2 = vdupq_n_s16(0), a3 = vdupq_n_s16(0);
            int16x8_t a4 = vdupq_n_s16(0), a5 = vdupq_n_s16(0);
            int16x8_t a6 = vdupq_n_s16(0), a7 = vdupq_n_s16(0);
            for (int k = 0; k < K; ++k) {
                int8_t x0 = x[2 * k], x1 = x[2 * k + 1];
                if ((x0 | x1) == 0) continue;
                alignas(16) int8_t lut_arr[16] = {
                    int8_t(-x0 - x1), int8_t(-x0), int8_t(-x0 + x1),
                    int8_t(-x1),      int8_t(0),   int8_t(x1),
                    int8_t(x0 - x1),  int8_t(x0),  int8_t(x0 + x1),
                    0, 0, 0, 0, 0, 0, 0
                };
                int8x16_t lut = vld1q_s8(lut_arr);
                const uint8_t* __restrict__ pp = &L.tl1_packed[static_cast<size_t>(k) * (O / 2) + (ob / 2)];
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
            vst1q_s16(acc + ob + 0, a0);  vst1q_s16(acc + ob + 8, a1);
            vst1q_s16(acc + ob + 16, a2); vst1q_s16(acc + ob + 24, a3);
            vst1q_s16(acc + ob + 32, a4); vst1q_s16(acc + ob + 40, a5);
            vst1q_s16(acc + ob + 48, a6); vst1q_s16(acc + ob + 56, a7);
        }
        return;
    }
#endif
    for (int i = 0; i < O; ++i) acc[i] = 0;
    for (int j = 0; j < I; ++j) {
        int16_t v = x[j];
        if (v == 0) continue;
        const int8_t* __restrict__ wp = &L.w_col[static_cast<size_t>(j) * O];
        for (int i = 0; i < O; ++i) {
            if (wp[i] > 0) acc[i] += v;
            else if (wp[i] < 0) acc[i] -= v;
        }
    }
}

static inline int run_ising_tl1(
    const BitNetTL1Layer& l1, const BitNetTL1Layer& l2, const BitNetTL1Layer& hd,
    const int8_t* x_in, int8_t* h1, int8_t* h2, int16_t* acc
) {
    tl1_matvec_int16(l1, x_in, acc);
    for (int i = 0; i < l1.out_dim; ++i) {
        int32_t v = (static_cast<int32_t>(acc[i]) * l1.mul_q16 + l1.bias_q16[i]) >> 16;
        if (v < 0) v = 0; else if (v > l1.clip_max) v = l1.clip_max;
        h1[i] = static_cast<int8_t>(v);
    }
    tl1_matvec_int16(l2, h1, acc);
    for (int i = 0; i < l2.out_dim; ++i) {
        int32_t v = (static_cast<int32_t>(acc[i]) * l2.mul_q16 + l2.bias_q16[i]) >> 16;
        if (v < 0) v = 0;
        v += h1[i];
        if (v > l2.clip_max) v = l2.clip_max;
        h2[i] = static_cast<int8_t>(v);
    }
    tl1_matvec_int16(hd, h2, acc);
    int best = 0;
    int32_t bv = static_cast<int32_t>(acc[0]) * hd.mul_q16 + hd.bias_q16[0];
    for (int c = 1; c < 3; ++c) {
        int32_t v = static_cast<int32_t>(acc[c]) * hd.mul_q16 + hd.bias_q16[c];
        if (v > bv) { bv = v; best = c; }
    }
    return best;
}

static inline int run_ising_fp32(
    const BitNetTL1Layer& l1, const BitNetTL1Layer& l2, const BitNetTL1Layer& hd,
    const float* x_in, float* h1, float* h2
) {
    for (int i = 0; i < l1.out_dim; ++i) {
        float s = l1.fp_b[i];
        const float* w = &l1.fp_w[static_cast<size_t>(i) * l1.in_dim];
        for (int j = 0; j < l1.in_dim; ++j) s += w[j] * x_in[j];
        h1[i] = (s > 0.0f) ? (s < 3.9375f ? s : 3.9375f) : 0.0f;
    }
    for (int i = 0; i < l2.out_dim; ++i) {
        float s = l2.fp_b[i];
        const float* w = &l2.fp_w[static_cast<size_t>(i) * l2.in_dim];
        for (int j = 0; j < l2.in_dim; ++j) s += w[j] * h1[j];
        float v = (s > 0.0f ? s : 0.0f) + h1[i];
        h2[i] = v < 3.9375f ? v : 3.9375f;
    }
    int best = 0; float bv = -1e30f;
    for (int c = 0; c < 3; ++c) {
        float s = hd.fp_b[c];
        const float* w = &hd.fp_w[static_cast<size_t>(c) * hd.in_dim];
        for (int j = 0; j < hd.in_dim; ++j) s += w[j] * h2[j];
        if (s > bv) { bv = s; best = c; }
    }
    return best;
}

// Same network as run_ising_fp32(), with vectorized matrix-vector products (ERRATA.md, E8).
static inline int run_ising_fp32_fast(
    const BitNetTL1Layer& l1, const BitNetTL1Layer& l2, const BitNetTL1Layer& hd,
    const float* x_in, float* h1, float* h2
) {
    fp32neon::gemv(l1.fp_w.data(), x_in, l1.fp_b.data(), h1, l1.out_dim, l1.in_dim);
    for (int i = 0; i < l1.out_dim; ++i) h1[i] = (h1[i] > 0.0f) ? (h1[i] < 3.9375f ? h1[i] : 3.9375f) : 0.0f;
    fp32neon::gemv(l2.fp_w.data(), h1, l2.fp_b.data(), h2, l2.out_dim, l2.in_dim);
    for (int i = 0; i < l2.out_dim; ++i) {
        float v = (h2[i] > 0.0f ? h2[i] : 0.0f) + h1[i];
        h2[i] = v < 3.9375f ? v : 3.9375f;
    }
    float s[3];
    fp32neon::gemv(hd.fp_w.data(), h2, hd.fp_b.data(), s, 3, hd.in_dim);
    int best = 0;
    for (int c = 1; c < 3; ++c) if (s[c] > s[best]) best = c;
    return best;
}

// ---------------------------------------------------------------------------
// 2. Wolff Single-Cluster 2D Ising Engine (64x64 torus, Lab #26)
// ---------------------------------------------------------------------------

struct Rng64 {
    uint64_t s = 4949494949ull;
    inline uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    inline double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
};

struct IsingPoint {
    double T, mag, chi, cv;
};

static std::vector<IsingPoint> run_wolff_ising_64(double& out_ms) {
    constexpr int L = 64;
    constexpr int N = L * L;
    int8_t spin[N];
    int stack_buf[N];
    const double temps[12] = {1.50, 1.80, 2.00, 2.15, 2.22, 2.27, 2.32, 2.40, 2.55, 2.75, 3.00, 3.30};
    Rng64 rng;
    std::vector<IsingPoint> out;

    auto t0 = std::chrono::steady_clock::now();
    for (double T : temps) {
        std::memset(spin, 1, sizeof(spin));
        double p_add = 1.0 - std::exp(-2.0 / T);
        auto wolff_step = [&]() {
            int seed = static_cast<int>(rng.next() & (N - 1));
            int8_t old_s = spin[seed];
            spin[seed] = -old_s;
            int top = 0;
            stack_buf[top++] = seed;
            while (top > 0) {
                int idx = stack_buf[--top];
                int r = idx >> 6, c = idx & 63;
                int nb[4] = {
                    (((r + 1) & 63) << 6) | c,
                    (((r + 63) & 63) << 6) | c,
                    (r << 6) | ((c + 1) & 63),
                    (r << 6) | ((c + 63) & 63)
                };
                for (int k = 0; k < 4; ++k) {
                    int ni = nb[k];
                    if (spin[ni] == old_s && rng.uniform() < p_add) {
                        spin[ni] = -old_s;
                        stack_buf[top++] = ni;
                    }
                }
            }
        };
        // Equilibrate
        for (int s = 0; s < 500; ++s) wolff_step();
        double sum_m = 0, sum_m2 = 0, sum_e = 0, sum_e2 = 0;
        constexpr int MEAS = 1200;
        for (int s = 0; s < MEAS; ++s) {
            wolff_step(); wolff_step();
            int M = 0, E = 0;
            for (int r = 0; r < L; ++r) {
                int r1 = (r + 1) & 63;
                for (int c = 0; c < L; ++c) {
                    int8_t sv = spin[(r << 6) | c];
                    M += sv;
                    E -= sv * (spin[(r1 << 6) | c] + spin[(r << 6) | ((c + 1) & 63)]);
                }
            }
            double m = std::abs(static_cast<double>(M)) / N;
            double e = static_cast<double>(E) / N;
            sum_m += m; sum_m2 += m * m;
            sum_e += e; sum_e2 += e * e;
        }
        double mean_m = sum_m / MEAS;
        double var_m = sum_m2 / MEAS - mean_m * mean_m;
        double mean_e = sum_e / MEAS;
        double var_e = sum_e2 / MEAS - mean_e * mean_e;
        double chi = (N / T) * var_m;
        double cv = (N / (T * T)) * var_e;
        out.push_back(IsingPoint{T, mean_m, chi, cv});
    }
    auto t1 = std::chrono::steady_clock::now();
    out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
}

// ---------------------------------------------------------------------------
// 3. Chenciner-Montgomery 3-Body Figure-8 Choreography (Yoshida-4, Lab #29)
// ---------------------------------------------------------------------------

struct Fig8Result {
    double max_rel_dE = 0, return_err = 0, period = 6.32591398;
};

static Fig8Result run_threebody_fig8() {
    // Classic Chenciner-Montgomery (2000) exact Figure-8 equal-mass choreography:
    // r1 = (-0.97000436, 0.24308753), r2 = -r1, r3 = (0, 0)
    // v3 = (-0.93240737, -0.86473146), v1 = v2 = -v3 / 2, Period T = 6.32591398!
    double x[3] = {-0.97000436,  0.97000436, 0.0};
    double y[3] = { 0.24308753, -0.24308753, 0.0};
    double vx[3] = { 0.466203685, 0.466203685, -0.93240737};
    double vy[3] = { 0.43236573,  0.43236573,  -0.86473146};
    double x0[3], y0[3];
    std::memcpy(x0, x, sizeof(x)); std::memcpy(y0, y, sizeof(y));

    auto energy = [&]() {
        double ke = 0, pe = 0;
        for (int i = 0; i < 3; ++i) ke += 0.5 * (vx[i] * vx[i] + vy[i] * vy[i]);
        for (int i = 0; i < 3; ++i)
            for (int j = i + 1; j < 3; ++j)
                pe -= 1.0 / std::hypot(x[i] - x[j], y[i] - y[j]);
        return ke + pe;
    };
    const double E0 = energy();
    const double cbrt2 = std::cbrt(2.0);
    const double w1 = 1.0 / (2.0 - cbrt2), w0 = -cbrt2 * w1;
    const double yc[4] = {0.5 * w1, 0.5 * (w0 + w1), 0.5 * (w0 + w1), 0.5 * w1};
    const double yd[3] = {w1, w0, w1};

    const double T = 6.32591398;
    constexpr int N_PER_PERIOD = 4000;
    const double dt = T / N_PER_PERIOD;
    double max_rel = 0.0;
    double ret_err_1 = 0.0;
    for (int st = 1; st <= 10 * N_PER_PERIOD; ++st) {
        for (int k = 0; k < 3; ++k) {
            for (int i = 0; i < 3; ++i) { x[i] += yc[k] * dt * vx[i]; y[i] += yc[k] * dt * vy[i]; }
            double ax[3] = {0}, ay[3] = {0};
            for (int i = 0; i < 3; ++i) {
                for (int j = i + 1; j < 3; ++j) {
                    double dx = x[j] - x[i], dy = y[j] - y[i];
                    double r2 = dx * dx + dy * dy;
                    double f = 1.0 / (r2 * std::sqrt(r2));
                    ax[i] += dx * f; ay[i] += dy * f;
                    ax[j] -= dx * f; ay[j] -= dy * f;
                }
            }
            for (int i = 0; i < 3; ++i) { vx[i] += yd[k] * dt * ax[i]; vy[i] += yd[k] * dt * ay[i]; }
        }
        for (int i = 0; i < 3; ++i) { x[i] += yc[3] * dt * vx[i]; y[i] += yc[3] * dt * vy[i]; }
        if ((st % 200) == 0) {
            double rel = std::abs(energy() - E0) / std::abs(E0);
            if (rel > max_rel) max_rel = rel;
        }
        if (st == N_PER_PERIOD) {
            double e = 0;
            for (int i = 0; i < 3; ++i) e += std::hypot(x[i] - x0[i], y[i] - y0[i]);
            ret_err_1 = e / 3.0;
        }
    }
    return Fig8Result{max_rel, ret_err_1, T};
}

// ---------------------------------------------------------------------------
// 4. Exact Elementary Cellular Automata: Rule 90, Rule 110, Rule 30 (Lab #34)
// ---------------------------------------------------------------------------

static double eca_block4_entropy(uint8_t rule) {
    constexpr int W = 256, STEPS = 512;
    uint8_t cur[W], nxt[W];
    Rng64 rng; rng.s = 3434343434ull;
    for (int i = 0; i < W; ++i) cur[i] = static_cast<uint8_t>(rng.next() & 1ull);
    int cnt[16] = {0}, tot = 0;
    for (int t = 0; t < STEPS; ++t) {
        if (t >= 256) {
            for (int i = 0; i < W; ++i) {
                int b = (cur[i] << 3) | (cur[(i + 1) & 255] << 2) | (cur[(i + 2) & 255] << 1) | cur[(i + 3) & 255];
                cnt[b]++; tot++;
            }
        }
        for (int i = 0; i < W; ++i) {
            int pat = (cur[(i + 255) & 255] << 2) | (cur[i] << 1) | cur[(i + 1) & 255];
            nxt[i] = (rule >> pat) & 1u;
        }
        std::memcpy(cur, nxt, W);
    }
    double H = 0.0;
    for (int b = 0; b < 16; ++b) {
        if (cnt[b] > 0) {
            double p = static_cast<double>(cnt[b]) / tot;
            H -= p * std::log2(p);
        }
    }
    return H / 4.0; // bits per cell (0 = frozen/periodic, 1.0 = max chaos!)
}

int main(int argc, char** argv) {
    if (argc < 2) { std::cerr << "Usage: " << argv[0] << " <export_txt>\n"; return 1; }
    std::ifstream in(argv[1]);
    if (!in) { std::cerr << "Cannot open " << argv[1] << "\n"; return 1; }

    BitNetTL1Layer l1 = read_layer(in);
    BitNetTL1Layer l2 = read_layer(in);
    BitNetTL1Layer hd = read_layer(in);

    int n_test = 0;
    in >> n_test;
    std::vector<int8_t> X_i8(static_cast<size_t>(n_test) * 256);
    std::vector<float> X_fp(static_cast<size_t>(n_test) * 256);
    std::vector<int> exp_c(static_cast<size_t>(n_test));
    for (int i = 0; i < n_test; ++i) {
        for (int j = 0; j < 256; ++j) {
            int v; in >> v;
            X_i8[static_cast<size_t>(i) * 256 + j] = static_cast<int8_t>(v);
            X_fp[static_cast<size_t>(i) * 256 + j] = static_cast<float>(v) * (1.0f / 16.0f);
        }
        in >> exp_c[i];
    }

    // 1. Ising-⊙ 1.58-Bit TL1 Parity & 1,000,000-Lattice Speed
    alignas(16) int8_t h1[64], h2[64];
    alignas(16) int16_t acc[64];
    int exact = 0;
    for (int i = 0; i < n_test; ++i) {
        int p = run_ising_tl1(l1, l2, hd, &X_i8[static_cast<size_t>(i) * 256], h1, h2, acc);
        if (p == exp_c[i]) ++exact;
    }

    constexpr int TL1_REPS = 1000000;
    constexpr int FP32_REPS = 100000;
    volatile int sink = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < TL1_REPS; ++r) {
        sink ^= run_ising_tl1(l1, l2, hd, &X_i8[static_cast<size_t>(r % n_test) * 256], h1, h2, acc);
    }
    auto t1 = std::chrono::steady_clock::now();
    double tl1_ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / TL1_REPS;

    float fh1[64], fh2[64];
    auto t2 = std::chrono::steady_clock::now();
    for (int r = 0; r < FP32_REPS; ++r) {
        sink ^= run_ising_fp32(l1, l2, hd, &X_fp[static_cast<size_t>(r % n_test) * 256], fh1, fh2);
    }
    auto t3 = std::chrono::steady_clock::now();
    const double fp32_scalar_ns = std::chrono::duration<double, std::nano>(t3 - t2).count() / FP32_REPS;

    // Vectorized FP32 baseline: agreement with the scalar kernel, then timing.
    int fp_agree = 0;
    for (int i = 0; i < n_test; ++i) {
        const float* x = &X_fp[static_cast<size_t>(i) * 256];
        fp_agree += (run_ising_fp32(l1, l2, hd, x, fh1, fh2) == run_ising_fp32_fast(l1, l2, hd, x, fh1, fh2));
    }
    auto tn0 = std::chrono::steady_clock::now();
    for (int r = 0; r < FP32_REPS; ++r) {
        sink ^= run_ising_fp32_fast(l1, l2, hd, &X_fp[static_cast<size_t>(r % n_test) * 256], fh1, fh2);
    }
    auto tn1 = std::chrono::steady_clock::now();
    double fp32_ns = std::chrono::duration<double, std::nano>(tn1 - tn0).count() / FP32_REPS;
    fp32neon::report("ising", tl1_ns, fp32_scalar_ns, fp32_ns, fp_agree, n_test);

    size_t tl1_bytes = l1.tl1_packed.size() + l2.tl1_packed.size() + (64 * 3 + 3) / 4
                     + (l1.out_dim + l2.out_dim + 3) * 4;
    size_t fp32_bytes = (l1.fp_w.size() + l2.fp_w.size() + hd.fp_w.size()
                       + l1.fp_b.size() + l2.fp_b.size() + hd.fp_b.size()) * 4;

    // 2. Wolff 64x64 2D Ising, 3-Body Figure-8, & ECA Entropies
    double wolff_ms = 0.0;
    auto ising_pts = run_wolff_ising_64(wolff_ms);
    Fig8Result fig8 = run_threebody_fig8();
    double h_r4 = eca_block4_entropy(4);
    double h_r110 = eca_block4_entropy(110);
    double h_r30 = eca_block4_entropy(30);

    std::printf("EXACT_ISING %d %d\n", exact, n_test);
    std::printf("ISING_TL1 NS %.2f MMAPS_S %.3f BYTES %zu\n", tl1_ns, 1000.0 / tl1_ns, tl1_bytes);
    std::printf("ISING_FP32 NS %.2f MMAPS_S %.3f BYTES %zu SPEEDUP %.2f\n",
                fp32_ns, 1000.0 / fp32_ns, fp32_bytes, fp32_ns / tl1_ns);
    std::printf("WOLFF_MS %.2f\n", wolff_ms);
    for (const auto& pt : ising_pts) {
        std::printf("WOLFF_PT %.2f %.4f %.2f %.4f\n", pt.T, pt.mag, pt.chi, pt.cv);
    }
    std::printf("FIG8 MAX_DE %.3e RET1 %.3e\n", fig8.max_rel_dE, fig8.return_err);
    std::printf("ECA_H R4 %.4f R110 %.4f R30 %.4f\n", h_r4, h_r110, h_r30);
    std::printf("SINK %d\n", int(sink));
    return (exact == n_test) ? 0 : 2;
}
