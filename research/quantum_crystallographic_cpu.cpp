// Discovery #40: The Quantum Crystallographic Singularity
// Bare-Metal 1-Core C++17 Zero-Float 10,000,000-Gate Quantum Stabilizer Engine
// Executes 10,000,000 consecutive neurally-discovered 1.58-bit Clifford gates:
//   - 1-Qubit Clifford Crystal in B_3^+ (3x3 Pauli Transfer Matrices, |C_1/P_1| = 24)
//   - 2-Qubit Entangling Clifford Crystal in B_15^+ (15x15 PTMs: H1, S1, H2, CNOT, CZ!)
// Pure int8 signed-permutation composition (0 floats, 0 hardware multipliers) vs
// hardware FP32 SO(15) matrix multiplication head-to-head on Apple M4!

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "fp32_neon.hpp"

template <int K>
struct MatK { int8_t a[K][K]; };

template <int K>
struct SignedPermK {
    uint8_t col[K];
    int8_t sgn[K];
};

template <int K>
static inline SignedPermK<K> sp_eye() {
    SignedPermK<K> sp;
    for (int i = 0; i < K; ++i) { sp.col[i] = static_cast<uint8_t>(i); sp.sgn[i] = 1; }
    return sp;
}

template <int K>
static inline bool to_sp(const MatK<K>& M, SignedPermK<K>& sp) {
    for (int i = 0; i < K; ++i) {
        int cnt = 0;
        for (int j = 0; j < K; ++j) {
            int8_t v = M.a[i][j];
            if (v == 1 || v == -1) {
                sp.col[i] = static_cast<uint8_t>(j);
                sp.sgn[i] = v;
                cnt++;
            } else if (v != 0) return false;
        }
        if (cnt != 1) return false;
    }
    return true;
}

template <int K>
static inline SignedPermK<K> sp_mul(const SignedPermK<K>& a, const SignedPermK<K>& b) {
    SignedPermK<K> c;
    for (int i = 0; i < K; ++i) {
        uint8_t mid = a.col[i];
        c.col[i] = b.col[mid];
        c.sgn[i] = (a.sgn[i] == b.sgn[mid]) ? int8_t(1) : int8_t(-1);
    }
    return c;
}

template <int K>
static inline bool sp_eq(const SignedPermK<K>& a, const SignedPermK<K>& b) {
    for (int i = 0; i < K; ++i)
        if (a.col[i] != b.col[i] || a.sgn[i] != b.sgn[i]) return false;
    return true;
}

template <int K>
static MatK<K> read_mat(std::istream& in) {
    MatK<K> m{};
    for (int i = 0; i < K; ++i)
        for (int j = 0; j < K; ++j) {
            int v; in >> v;
            m.a[i][j] = static_cast<int8_t>(v);
        }
    return m;
}

static inline uint32_t xorshift32(uint32_t& s) {
    uint32_t x = s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    s = x;
    return x;
}

template <int K>
int run_clifford_bench(std::istream& in, const std::string& tag) {
    int G;
    int64_t N_STEPS;
    uint32_t seed;
    in >> G >> N_STEPS >> seed;

    std::vector<SignedPermK<K>> learned(G), truth(G);
    for (int g = 0; g < G; ++g) {
        MatK<K> m = read_mat<K>(in);
        if (!to_sp<K>(m, learned[g])) {
            std::cerr << "ERROR: learned gate " << g << " in " << tag << " is not in B_" << K << "!\n";
            return 2;
        }
    }
    for (int g = 0; g < G; ++g) {
        MatK<K> m = read_mat<K>(in);
        if (!to_sp<K>(m, truth[g])) {
            std::cerr << "ERROR: truth gate " << g << " in " << tag << " is not in B_" << K << "!\n";
            return 3;
        }
    }

    // Generate N_STEPS gate indices once so timing measures pure quantum gate execution!
    std::vector<uint8_t> seq(N_STEPS);
    uint32_t rng = seed;
    for (int64_t i = 0; i < N_STEPS; ++i) seq[i] = static_cast<uint8_t>(xorshift32(rng) % G);

    auto t0 = std::chrono::steady_clock::now();
    SignedPermK<K> H_lrn = sp_eye<K>();
    for (int64_t i = 0; i < N_STEPS; ++i) {
        H_lrn = sp_mul<K>(H_lrn, learned[seq[i]]);
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();

    // Compute exact ground truth on the same N_STEPS sequence
    SignedPermK<K> H_gt = sp_eye<K>();
    for (int64_t i = 0; i < N_STEPS; ++i) {
        H_gt = sp_mul<K>(H_gt, truth[seq[i]]);
    }

    // Because learned generators may be conjugated by a global B_K gauge P (H_lrn = P^T H_gt P),
    // read optional gauge P (in B_K) to verify exact gauge-conjugated equality!
    MatK<K> P_mat = read_mat<K>(in);
    SignedPermK<K> P, P_inv;
    if (!to_sp<K>(P_mat, P)) {
        std::cerr << "ERROR: gauge P not in B_" << K << "!\n";
        return 4;
    }
    for (int i = 0; i < K; ++i) { P_inv.col[P.col[i]] = static_cast<uint8_t>(i); P_inv.sgn[P.col[i]] = P.sgn[i]; }
    SignedPermK<K> H_aligned = sp_mul<K>(P, sp_mul<K>(H_lrn, P_inv));
    bool exact = sp_eq<K>(H_aligned, H_gt);

    // Also benchmark hardware FP32 dense K x K matmul on 200,000 steps for direct speedup ratio!
    int64_t fp_steps = (K == 15) ? 200000 : 1000000;
    std::vector<float> fp_gates(G * K * K, 0.0f);
    for (int g = 0; g < G; ++g)
        for (int i = 0; i < K; ++i)
            fp_gates[g * K * K + i * K + learned[g].col[i]] = static_cast<float>(learned[g].sgn[i]);
    std::vector<float> H_fp(K * K, 0.0f), tmp(K * K, 0.0f);
    for (int i = 0; i < K; ++i) H_fp[i * K + i] = 1.0f;

    auto tf0 = std::chrono::steady_clock::now();
    for (int64_t s = 0; s < fp_steps; ++s) {
        const float* B = &fp_gates[seq[s] * K * K];
        std::fill(tmp.begin(), tmp.end(), 0.0f);
        for (int i = 0; i < K; ++i)
            for (int m = 0; m < K; ++m) {
                float v = H_fp[i * K + m];
                for (int j = 0; j < K; ++j)
                    tmp[i * K + j] += v * B[m * K + j];
            }
        H_fp.swap(tmp);
    }
    auto tf1 = std::chrono::steady_clock::now();
    double fp_sec = std::chrono::duration<double>(tf1 - tf0).count();
    const double fp_scalar_ns = fp_sec * 1e9 / static_cast<double>(fp_steps);

    // Vectorized FP32 baseline: the same dense products with rows padded to a multiple of four.
    constexpr int S = fp32neon::stride<K>();
    std::vector<float> pad_gates(static_cast<size_t>(G) * K * S, 0.0f);
    for (int g = 0; g < G; ++g)
        for (int i = 0; i < K; ++i)
            for (int j = 0; j < K; ++j)
                pad_gates[(static_cast<size_t>(g) * K + i) * S + j] = fp_gates[(g * K + i) * K + j];
    float buf_h[K * S] = {0.0f}, buf_t[K * S] = {0.0f};
    for (int i = 0; i < K; ++i) buf_h[i * S + i] = 1.0f;
    float *cur = buf_h, *nxt = buf_t;
    auto tn0 = std::chrono::steady_clock::now();
    for (int64_t s = 0; s < fp_steps; ++s) {
        fp32neon::matmul<K>(cur, &pad_gates[static_cast<size_t>(seq[s]) * K * S], nxt);
        std::swap(cur, nxt);
    }
    auto tn1 = std::chrono::steady_clock::now();
    const double fp_fast_sec = std::chrono::duration<double>(tn1 - tn0).count();
    long long fp_agree = 0;
    for (int i = 0; i < K; ++i)
        for (int j = 0; j < K; ++j) fp_agree += std::fabs(cur[i * S + j] - H_fp[i * K + j]) < 1e-3f;
    double fp_mgates_s = (fp_fast_sec > 0) ? (fp_steps / fp_fast_sec / 1e6) : 0.0;
    fp32neon::report(tag.c_str(), sec * 1e9 / static_cast<double>(N_STEPS), fp_scalar_ns,
                     fp_fast_sec * 1e9 / static_cast<double>(fp_steps), fp_agree, K * K);
    double crys_mgates_s = (sec > 0) ? (N_STEPS / sec / 1e6) : 0.0;

    int ternary_weights = G * K * K;
    int packed_2bit_bytes = (ternary_weights + 3) / 4;

    std::cout << tag << "_N_STEPS=" << N_STEPS << "\n";
    std::cout << tag << "_EXACT_MATCH=" << (exact ? 1 : 0) << "\n";
    std::cout << tag << "_SEC=" << sec << "\n";
    std::cout << tag << "_MGATES_S=" << crys_mgates_s << "\n";
    std::cout << tag << "_FP32_MGATES_S=" << fp_mgates_s << "\n";
    std::cout << tag << "_SPEEDUP=" << (fp_mgates_s > 0 ? crys_mgates_s / fp_mgates_s : 0.0) << "\n";
    std::cout << tag << "_TERNARY_WEIGHTS=" << ternary_weights << "\n";
    std::cout << tag << "_PACKED_BYTES=" << packed_2bit_bytes << "\n";
    // Prevent dead-code elimination of H_fp
    if (H_fp[0] > 1e30f) std::cout << "DUMMY=" << H_fp[0] << "\n";
    return exact ? 0 : 5;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <q1|q2> <spec_file>\n";
        return 1;
    }
    std::string mode = argv[1];
    std::ifstream in(argv[2]);
    if (!in) {
        std::cerr << "Failed to open: " << argv[2] << "\n";
        return 1;
    }
    if (mode == "q1") return run_clifford_bench<3>(in, "Q1_CLIFFORD_B3");
    if (mode == "q2") return run_clifford_bench<15>(in, "Q2_ENTANGLING_B15");
    std::cerr << "Unknown mode: " << mode << "\n";
    return 1;
}
