// Re-benchmark #45's C++ (ERRATA E775-): reuses research/crystal_hippocampus_cpu.cpp as is (main renamed), adds plain-loop baselines.
//   clang++ -O3 -std=c++17 -mcpu=native -Iresearch errata/d45_bench.cpp -o BIN ; BIN export.txt
#define main crystal_main
#include "../research/crystal_hippocampus_cpu.cpp"
#undef main
#include <numeric>

static double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    std::ifstream in(argv[1]);
    int N, D, n_q; in >> N >> D >> n_q;
    std::vector<int8_t> raw((size_t)N * D);
    for (auto& v : raw) { int x; in >> x; v = (int8_t)x; }
    std::vector<int8_t> Q((size_t)n_q * D), EP((size_t)n_q * D); std::vector<int> EI(n_q);
    for (int i = 0; i < n_q; ++i) {
        for (int j = 0; j < D; ++j) { int x; in >> x; Q[(size_t)i * D + j] = (int8_t)x; }
        in >> EI[i];
        for (int j = 0; j < D; ++j) { int x; in >> x; EP[(size_t)i * D + j] = (int8_t)x; }
    }
    HopfieldTL1Memory mem; mem.pack(N, D, raw);
    std::vector<int16_t> sc(N); int8_t out[64];
    int ok_i = 0, ok_p = 0;
    for (int i = 0; i < n_q; ++i) {
        int p = mem.query_tl1_zero_float(&Q[(size_t)i * D], sc.data(), out);
        ok_i += (p == EI[i]); ok_p += (std::memcmp(out, &EP[(size_t)i * D], D) == 0);
    }
    // plain scalar-int8 loop: same scores, same argmax, same aggregation (the #else branch of the script's C++)
    auto plain = [&](const int8_t* q, int16_t* scores, int8_t* o) {
        int16_t mx = -32000; int bi = 0;
        for (int i = 0; i < N; ++i) {
            int16_t s = 0; const int8_t* p = &mem.pats_row[(size_t)i * D];
            for (int j = 0; j < D; ++j) s += (int16_t)p[j] * (int16_t)q[j];
            scores[i] = s; if (s > mx) { mx = s; bi = i; }
        }
        int32_t acc[64] = {0}; int32_t ws = 0;
        for (int i = 0; i < N; ++i) { int diff = mx - scores[i]; if (diff <= 10) { int32_t w = 1 << (10 - diff); ws += w; const int8_t* p = &mem.pats_row[(size_t)i * D];
            for (int j = 0; j < D; ++j) { if (p[j] > 0) acc[j] += w; else if (p[j] < 0) acc[j] -= w; } } }
        int32_t thr = ws >> 1; for (int j = 0; j < D; ++j) o[j] = acc[j] > thr ? 1 : (acc[j] < -thr ? -1 : 0);
        return bi; };
    int ok_plain = 0;
    for (int i = 0; i < n_q; ++i) { int p = plain(&Q[(size_t)i * D], sc.data(), out); ok_plain += (p == EI[i] && std::memcmp(out, &EP[(size_t)i * D], D) == 0); }
    volatile int sink = 0;
    auto bench = [&](auto f, int reps, int distinct) { double t0 = now_us(); for (int r = 0; r < reps; ++r) sink ^= f(&Q[(size_t)(r % distinct) * D]); return (now_us() - t0) / reps; };
    auto f_tl1 = [&](const int8_t* q) { int p = mem.query_tl1_zero_float(q, sc.data(), out); return p ^ out[0]; };
    auto f_plain = [&](const int8_t* q) { int p = plain(q, sc.data(), out); return p ^ out[0]; };
    double tl1_1k = 1e9, tl1_all = 1e9, tl1_one = 1e9, pl_1k = 1e9, pl_all = 1e9;
    for (int rep = 0; rep < 5; ++rep) {
        tl1_1k = std::min(tl1_1k, bench(f_tl1, 20000, 1000)); tl1_all = std::min(tl1_all, bench(f_tl1, 20000, n_q)); tl1_one = std::min(tl1_one, bench(f_tl1, 20000, 1));
        pl_1k = std::min(pl_1k, bench(f_plain, 4000, 1000)); pl_all = std::min(pl_all, bench(f_plain, 4000, n_q));
    }
    // same program's FP32 reference (as in the script) for comparison
    std::vector<float> qf((size_t)n_q * D); for (size_t i = 0; i < qf.size(); ++i) qf[i] = Q[i];
    std::vector<float> scf(N); float of[64], of2[64];
    double t0 = now_us(); for (int r = 0; r < 1000; ++r) sink ^= mem.query_fp32_attention(&qf[(size_t)(r % 1000) * D], 0.7f, scf.data(), of); double fp_scalar = (now_us() - t0) / 1000;
    t0 = now_us(); for (int r = 0; r < 10000; ++r) sink ^= mem.query_fp32_attention_fast(&qf[(size_t)(r % 1000) * D], 0.7f, scf.data(), of2); double fp_fast = (now_us() - t0) / 10000;
    // scores only (argmax of the dot products) with the NEON TL1 kernel vs the plain int8 loop: the same exhaustive search
    // CRT: 12-byte state vs 4-byte (u,v mod 1001) vs int32 counters
    const int S = 1000000; std::vector<uint8_t> walk(S); uint32_t rng = 454545u;
    for (int s = 0; s < S; ++s) { rng = rng * 1664525u + 1013904223u; walk[s] = (rng >> 24) % 6u; }
    double crt12 = 1e9, crt4 = 1e9, crt8 = 1e9; int agree = 0;
    EntorhinalCrtCrystal c; uint16_t u = 0, v = 0; int32_t U = 0, V = 0;
    for (int rep = 0; rep < 7; ++rep) {
        c.reset(); double t = now_us(); for (int s = 0; s < S; ++s) c.step(walk[s]); crt12 = std::min(crt12, now_us() - t);
        u = 0; v = 0; t = now_us(); for (int s = 0; s < S; ++s) { int d = walk[s]; int nu = u + EntorhinalCrtCrystal::DU[d]; int nv = v + EntorhinalCrtCrystal::DV[d];
            u = nu >= 1001 ? nu - 1001 : (nu < 0 ? nu + 1001 : nu); v = nv >= 1001 ? nv - 1001 : (nv < 0 ? nv + 1001 : nv); } crt4 = std::min(crt4, now_us() - t);
        U = 0; V = 0; t = now_us(); for (int s = 0; s < S; ++s) { U += EntorhinalCrtCrystal::DU[walk[s]]; V += EntorhinalCrtCrystal::DV[walk[s]]; } crt8 = std::min(crt8, now_us() - t);
    }
    int m1001u = ((U % 1001) + 1001) % 1001, m1001v = ((V % 1001) + 1001) % 1001;
    agree = (u == m1001u && v == m1001v);
    for (int m = 0; m < 3; ++m) { int M = EntorhinalCrtCrystal::MODS[m]; agree &= (c.u[m] == m1001u % M && c.v[m] == m1001v % M); }
    std::printf("PARITY idx %d/%d pat %d/%d plain_loop_equal %d/%d\n", ok_i, n_q, ok_p, n_q, ok_plain, n_q);
    std::printf("TL1_US 1000q %.3f all%dq %.3f 1q %.3f | PLAIN_US 1000q %.3f all %.3f | FP32_SCALAR_US %.2f FP32_FAST_US %.2f\n", tl1_1k, n_q, tl1_all, tl1_one, pl_1k, pl_all, fp_scalar, fp_fast);
    std::printf("CRT_MSTEPS_S 12B %.1f 4B_mod1001 %.1f 8B_int32 %.1f residues_agree %d state_bytes %zu\n", S / crt12, S / crt4, S / crt8, agree, sizeof(EntorhinalCrtCrystal));
    std::printf("BYTES tl1_packed %zu pats_row %zu fp32 %zu\n", mem.tl1_packed.size(), mem.pats_row.size(), mem.pats_fp32.size() * 4);
    return 0;
}
