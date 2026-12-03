// Re-check of #46's C++ (ERRATA E784-): reuses research/topo_chern_arctic_cpu.cpp as is (main renamed).
//   clang++ -O3 -std=c++17 -mcpu=native -Iresearch errata/d46_bench.cpp -o BIN
//   BIN chern export.txt            # parity over 20,000 maps + timing incl. a plain scalar int8 loop
//   BIN aztec                       # tiling counts/uniformity at N=2,3,4; coverage check at N=64; GFF covariance, several seeds / sizes
#define main chern_main
#include "../research/topo_chern_arctic_cpu.cpp"
#undef main
#include <map>
#include <set>
#include <string>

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
    int best = 0; int32_t bv = (int32_t)acc[0] * hd.mul_q16 + hd.bias_q16[0];
    for (int c = 1; c < 3; ++c) { int32_t v = (int32_t)acc[c] * hd.mul_q16 + hd.bias_q16[c]; if (v > bv) { bv = v; best = c; } }
    return best;
}

int main(int argc, char** argv) {
    std::string mode = argv[1];
    if (mode == "chern") {
        std::ifstream in(argv[2]);
        BitNetTL1Layer l1 = read_layer(in), l2 = read_layer(in), hd = read_layer(in);
        int n; in >> n; std::vector<int8_t> X((size_t)n * 256); std::vector<float> XF((size_t)n * 256); std::vector<int> E(n);
        for (int i = 0; i < n; ++i) { for (int j = 0; j < 256; ++j) { int v; in >> v; X[(size_t)i * 256 + j] = (int8_t)v; XF[(size_t)i * 256 + j] = v / 16.0f; } in >> E[i]; }
        alignas(16) int8_t h1[64], h2[64]; alignas(16) int16_t acc[64]; float fh1[64], fh2[64];
        int ok = 0, okp = 0, okf = 0, okff = 0, nz = 0;
        for (int i = 0; i < n; ++i) { ok += run_chern_tl1(l1, l2, hd, &X[(size_t)i * 256], h1, h2, acc) == E[i]; okp += run_plain(l1, l2, hd, &X[(size_t)i * 256], h1, h2, acc) == E[i];
            okf += run_chern_fp32(l1, l2, hd, &XF[(size_t)i * 256], fh1, fh2) == E[i]; okff += run_chern_fp32_fast(l1, l2, hd, &XF[(size_t)i * 256], fh1, fh2) == E[i]; }
        for (int j = 0; j < 256 * n; ++j) nz += (X[j] == 0);
        volatile int sink = 0;
        auto bench = [&](auto f, int reps, int distinct) { double t0 = now_ns(); for (int r = 0; r < reps; ++r) sink ^= f(r % distinct); return (now_ns() - t0) / reps; };
        auto ft = [&](int i) { return run_chern_tl1(l1, l2, hd, &X[(size_t)i * 256], h1, h2, acc); };
        auto fp = [&](int i) { return run_plain(l1, l2, hd, &X[(size_t)i * 256], h1, h2, acc); };
        auto fs = [&](int i) { return run_chern_fp32(l1, l2, hd, &XF[(size_t)i * 256], fh1, fh2); };
        auto ff = [&](int i) { return run_chern_fp32_fast(l1, l2, hd, &XF[(size_t)i * 256], fh1, fh2); };
        double t_tl1 = 1e18, t_tl1_2k = 1e18, t_tl1_1 = 1e18, t_pl = 1e18, t_fs = 1e18, t_ff = 1e18;
        for (int rep = 0; rep < 5; ++rep) {
            t_tl1 = std::min(t_tl1, bench(ft, 200000, n)); t_tl1_2k = std::min(t_tl1_2k, bench(ft, 200000, 2000)); t_tl1_1 = std::min(t_tl1_1, bench(ft, 200000, 1));
            t_pl = std::min(t_pl, bench(fp, 50000, n)); t_fs = std::min(t_fs, bench(fs, 20000, n)); t_ff = std::min(t_ff, bench(ff, 100000, n));
        }
        std::printf("CHERN n %d parity tl1 %d plain %d fp32scalar %d fp32fast %d zero_frac %.4f\n", n, ok, okp, okf, okff, (double)nz / (256.0 * n));
        std::printf("CHERN_NS tl1_all %.1f tl1_2000 %.1f tl1_1 %.1f plain_int8 %.1f fp32_scalar %.1f fp32_fast %.1f\n", t_tl1, t_tl1_2k, t_tl1_1, t_pl, t_fs, t_ff);
        size_t tl1_bytes = l1.tl1_packed.size() + l2.tl1_packed.size() + (64 * 3 + 3) / 4 + (l1.out_dim + l2.out_dim + 3) * 4;
        std::printf("CHERN_BYTES packed_l1 %zu packed_l2 %zu head_as_counted %d biases %d mul_q16 12 counted %zu int8_weights %zu\n", l1.tl1_packed.size(), l2.tl1_packed.size(), (64 * 3 + 3) / 4, (l1.out_dim + l2.out_dim + 3) * 4, tl1_bytes, (size_t)(256 * 64 + 64 * 64 + 64 * 3));
        return 0;
    }
    // aztec
    static AztecShuffler sh;
    // (1) exact counts: order-n Aztec diamond has 2^(n(n+1)/2) tilings
    for (int N = 2; N <= 4; ++N) {
        sh.rng_state = 88172645463325252ull + N;
        std::map<std::string, int> cnt; int M = 2 * N; long T = N == 4 ? 400000 : 100000; int bad = 0;
        for (long t = 0; t < T; ++t) {
            sh.shuffle(N); std::string key; int covered = 0;
            for (int r = 0; r < M; ++r) for (int c = 0; c < M; ++c) { uint8_t k = sh.cov[r][c]; key.push_back('0' + k); bool in = AztecShuffler::in_aztec(r, c, N); covered += (k != 0); if ((k != 0) != in) bad++; }
            cnt[key]++;
        }
        double exp = (double)T / (double)cnt.size(), chi = 0; for (auto& kv : cnt) chi += (kv.second - exp) * (kv.second - exp) / exp;
        int mn = 1 << 30, mx = 0; for (auto& kv : cnt) { mn = std::min(mn, kv.second); mx = std::max(mx, kv.second); }
        std::printf("AZTEC_COUNT N %d distinct %zu expected %d trials %ld min %d max %d chi2 %.1f dof %zu bad_cells %d\n", N, cnt.size(), 1 << (N * (N + 1) / 2), T, mn, mx, chi, cnt.size() - 1, bad);
    }
    // (2) N=64 coverage and the GFF covariance for several seeds, 4,000 tilings each
    const int N = 64, M = 2 * N;
    int nseeds = argc > 2 ? atoi(argv[2]) : 6; int trials = argc > 3 ? atoi(argv[3]) : 4000;
    for (int s = 0; s < nseeds; ++s) {
        sh.rng_state = 4646464646ull + 1000003ull * s;
        double hs[32] = {0}, hp[32] = {0}, h0v = 0; int badcov = 0;
        for (int tr = 0; tr < trials; ++tr) {
            sh.shuffle(N);
            if (tr < 50) for (int r = 0; r < M; ++r) for (int c = 0; c < M; ++c) badcov += ((sh.cov[r][c] != 0) != AztecShuffler::in_aztec(r, c, N));
            int h = 0; int hm[32];
            for (int c = 0; c < N + 32; ++c) { if (c >= N) hm[c - N] = h; uint8_t a = sh.cur[N - 1][c]; bool cr = (a == 3 || a == 4); int sg = ((N + c) & 1) ? 1 : -1; h += cr ? (-3 * sg) : sg; }
            double h0 = hm[0]; h0v += h0 * h0; for (int d = 0; d < 32; ++d) { hs[d] += hm[d]; hp[d] += h0 * hm[d]; }
        }
        double m0 = hs[0] / trials; std::printf("GFF seed %d trials %d badcov %d var0 %.4f cov", s, trials, badcov, (h0v / trials - m0 * m0) / 16.0);
        for (int d = 1; d <= 24; ++d) std::printf(" %.5f", ((hp[d] / trials) - m0 * (hs[d] / trials)) / 16.0);
        std::printf("\n");
    }
    return 0;
}
