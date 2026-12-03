// Re-check of #47's C++ (ERRATA E792-): reuses research/modular_heegner_cpu.cpp as is (main renamed).
//   clang++ -O3 -std=c++17 -mcpu=native -Iresearch errata/d47_bench.cpp -o BIN ; BIN export.txt
#define main modular_main
#include "../research/modular_heegner_cpu.cpp"
#undef main

static double now_ns() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void plain_matvec(const BitNetTL1Layer& L, const int8_t* x, int16_t* acc) {
    const int O = L.out_dim, I = L.in_dim;
    for (int i = 0; i < O; ++i) acc[i] = 0;
    for (int j = 0; j < I; ++j) { int16_t v = x[j]; if (v == 0) continue; const int8_t* wp = &L.w_col[(size_t)j * O];
        for (int i = 0; i < O; ++i) { if (wp[i] > 0) acc[i] += v; else if (wp[i] < 0) acc[i] -= v; } }
}
static int run_plain(const BitNetTL1Layer& l1, const BitNetTL1Layer& l2, const BitNetTL1Layer& hd, const int8_t* x, int8_t* h1, int8_t* h2, int16_t* acc) {
    plain_matvec(l1, x, acc);
    for (int i = 0; i < l1.out_dim; ++i) { int32_t v = ((int32_t)acc[i] * l1.mul_q16 + l1.bias_q16[i]) >> 16; if (v < 0) v = 0; else if (v > l1.clip_max) v = l1.clip_max; h1[i] = (int8_t)v; }
    plain_matvec(l2, h1, acc);
    for (int i = 0; i < l2.out_dim; ++i) { int32_t v = ((int32_t)acc[i] * l2.mul_q16 + l2.bias_q16[i]) >> 16; if (v < 0) v = 0; v += h1[i]; if (v > l2.clip_max) v = l2.clip_max; h2[i] = (int8_t)v; }
    plain_matvec(hd, h2, acc);
    int32_t s0 = (int32_t)acc[0] * hd.mul_q16 + hd.bias_q16[0], s1 = (int32_t)acc[1] * hd.mul_q16 + hd.bias_q16[1];
    return s1 > s0;
}

int main(int argc, char** argv) {
    std::ifstream in(argv[1]);
    BitNetTL1Layer l1 = read_layer(in), l2 = read_layer(in), hd = read_layer(in);
    int n; in >> n; std::vector<int8_t> X((size_t)n * 64); std::vector<float> XF((size_t)n * 64); std::vector<int> E(n);
    for (int i = 0; i < n; ++i) { for (int j = 0; j < 64; ++j) { int v; in >> v; X[(size_t)i * 64 + j] = (int8_t)v; XF[(size_t)i * 64 + j] = v / 16.0f; } in >> E[i]; }
    alignas(16) int8_t h1[64], h2[64]; alignas(16) int16_t acc[64]; float fh1[64], fh2[64];
    int ok = 0, okp = 0, okf = 0, okff = 0, nz = 0;
    for (int i = 0; i < n; ++i) { ok += run_modular_tl1(l1, l2, hd, &X[(size_t)i * 64], h1, h2, acc) == E[i]; okp += run_plain(l1, l2, hd, &X[(size_t)i * 64], h1, h2, acc) == E[i];
        okf += run_modular_fp32(l1, l2, hd, &XF[(size_t)i * 64], fh1, fh2) == E[i]; okff += run_modular_fp32_fast(l1, l2, hd, &XF[(size_t)i * 64], fh1, fh2) == E[i]; }
    for (int j = 0; j < 64 * n; ++j) nz += (X[j] == 0);
    volatile int sink = 0;
    auto bench = [&](auto f, int reps, int distinct) { double t0 = now_ns(); for (int r = 0; r < reps; ++r) sink ^= f(r % distinct); return (now_ns() - t0) / reps; };
    auto ft = [&](int i) { return run_modular_tl1(l1, l2, hd, &X[(size_t)i * 64], h1, h2, acc); };
    auto fp = [&](int i) { return run_plain(l1, l2, hd, &X[(size_t)i * 64], h1, h2, acc); };
    auto fs = [&](int i) { return run_modular_fp32(l1, l2, hd, &XF[(size_t)i * 64], fh1, fh2); };
    auto ff = [&](int i) { return run_modular_fp32_fast(l1, l2, hd, &XF[(size_t)i * 64], fh1, fh2); };
    double a = 1e18, b = 1e18, c = 1e18, d = 1e18, e1 = 1e18;
    for (int rep = 0; rep < 5; ++rep) { a = std::min(a, bench(ft, 300000, n)); e1 = std::min(e1, bench(ft, 300000, 1)); b = std::min(b, bench(fp, 100000, n)); c = std::min(c, bench(fs, 50000, n)); d = std::min(d, bench(ff, 200000, n)); }
    std::printf("CLF n %d parity tl1 %d plain %d fp32scalar %d fp32fast %d zero_frac %.4f\n", n, ok, okp, okf, okff, (double)nz / (64.0 * n));
    std::printf("CLF_NS tl1 %.1f tl1_1input %.1f plain_int8 %.1f fp32_scalar %.1f fp32_fast %.1f\n", a, e1, b, c, d);
    std::printf("CLF_BYTES packed %zu+%zu head 32 biases %d mul_q16 12 int8_weights %zu\n", l1.tl1_packed.size(), l2.tl1_packed.size(), (l1.out_dim + l2.out_dim + 2) * 4, (size_t)(64 * 64 * 2 + 64 * 2));

    // hyperbolic 'LCA': the script's loop, then variants. Depth-60 random words; every node in the script has the same depth, so the min() / lcp-clamp never matters.
    constexpr int REPS = 20000000;
    for (int N : {4096, 1 << 20}) {
        std::vector<HyperbolicNode> nodes(N); std::vector<uint64_t> bits(N); uint64_t rng = 4747474747ull;
        for (int i = 0; i < N; ++i) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; nodes[i] = HyperbolicNode{rng & ((1ull << 60) - 1ull), 60u, 0u}; bits[i] = nodes[i].bits; }
        double best_s = 1e18, best_x = 1e18, best_seq = 1e18, best_f32 = 1e18; uint64_t sk = 0;
        for (int rep = 0; rep < 5; ++rep) {
            double t0 = now_ns(); for (int r = 0; r < REPS; ++r) sk += sl2z_exact_tree_dist(nodes[r & (N - 1)], nodes[(r * 131 + 17) & (N - 1)]); best_s = std::min(best_s, (now_ns() - t0) / REPS);
            t0 = now_ns(); for (int r = 0; r < REPS; ++r) sk += 120 - 2 * (uint32_t)__builtin_ctzll(bits[r & (N - 1)] ^ bits[(r * 131 + 17) & (N - 1)] | (1ull << 60)); best_x = std::min(best_x, (now_ns() - t0) / REPS);
            t0 = now_ns(); for (int r = 0; r < REPS; ++r) sk += 120 - 2 * (uint32_t)__builtin_ctzll(bits[r & (N - 1)] ^ bits[(r + 1) & (N - 1)] | (1ull << 60)); best_seq = std::min(best_seq, (now_ns() - t0) / REPS);
            // FP32 Poincare distance for the same number of random pairs of points (what the tree replaces): acosh(1+2|u-v|^2/((1-|u|^2)(1-|v|^2)))
            std::vector<float> px(2 * 4096); for (int i = 0; i < 4096; ++i) { px[2 * i] = 0.3f * ((i * 7919 % 1000) / 1000.f - .5f); px[2 * i + 1] = 0.3f * ((i * 104729 % 1000) / 1000.f - .5f); }
            float fs_ = 0; t0 = now_ns(); for (int r = 0; r < REPS / 4; ++r) { int i = r & 4095, j = (r * 131 + 17) & 4095; float dx = px[2*i]-px[2*j], dy = px[2*i+1]-px[2*j+1]; float u2 = px[2*i]*px[2*i]+px[2*i+1]*px[2*i+1], v2 = px[2*j]*px[2*j]+px[2*j+1]*px[2*j+1];
                fs_ += acoshf(1.f + 2.f * (dx*dx+dy*dy) / ((1.f-u2)*(1.f-v2))); } best_f32 = std::min(best_f32, (now_ns() - t0) / (REPS / 4)); sink ^= (int)fs_;
        }
        std::printf("HYP N %d script_loop_ns %.3f ctz_only_ns %.3f sequential_pairs_ns %.3f fp32_poincare_dist_ns %.3f (sk %llu)\n", N, best_s, best_x, best_seq, best_f32, (unsigned long long)(sk & 1));
    }
    return 0;
}
