// Re-check of #49's C++ (ERRATA E808-): reuses research/ising_turbulence_chaos_cpu.cpp as is (main renamed).
//   clang++ -O3 -std=c++17 -mcpu=native -Iresearch errata/d49_bench.cpp -o BIN ; BIN export.txt [ising|wolff|fig8|wolffscript|all]
#define main ising_main
#include "../research/ising_turbulence_chaos_cpu.cpp"
#undef main
#include <string>
#include <functional>
#include <algorithm>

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

static void ising(const char* path) {
    std::ifstream in(path);
    BitNetTL1Layer l1 = read_layer(in), l2 = read_layer(in), hd = read_layer(in);
    int n; in >> n; std::vector<int8_t> X((size_t)n * 256); std::vector<float> XF((size_t)n * 256); std::vector<int> E(n);
    for (int i = 0; i < n; ++i) { for (int j = 0; j < 256; ++j) { int v; in >> v; X[(size_t)i * 256 + j] = (int8_t)v; XF[(size_t)i * 256 + j] = v / 16.0f; } in >> E[i]; }
    alignas(16) int8_t h1[64], h2[64]; alignas(16) int16_t acc[64]; float fh1[64], fh2[64];
    int ok = 0, okp = 0, okf = 0, okff = 0, nz = 0; int hist[3] = {0, 0, 0};
    for (int i = 0; i < n; ++i) { hist[E[i]]++; ok += run_ising_tl1(l1, l2, hd, &X[(size_t)i * 256], h1, h2, acc) == E[i]; okp += run_plain(l1, l2, hd, &X[(size_t)i * 256], h1, h2, acc) == E[i];
        okf += run_ising_fp32(l1, l2, hd, &XF[(size_t)i * 256], fh1, fh2) == E[i]; okff += run_ising_fp32_fast(l1, l2, hd, &XF[(size_t)i * 256], fh1, fh2) == E[i]; }
    for (int j = 0; j < 256 * n; ++j) nz += (X[j] == 0);
    volatile int sink = 0;
    auto bench = [&](auto f, int reps, int distinct) { double t0 = now_ns(); for (int r = 0; r < reps; ++r) sink ^= f(r % distinct); return (now_ns() - t0) / reps; };
    auto ft = [&](int i) { return run_ising_tl1(l1, l2, hd, &X[(size_t)i * 256], h1, h2, acc); };
    auto fp = [&](int i) { return run_plain(l1, l2, hd, &X[(size_t)i * 256], h1, h2, acc); };
    auto fs = [&](int i) { return run_ising_fp32(l1, l2, hd, &XF[(size_t)i * 256], fh1, fh2); };
    auto ff = [&](int i) { return run_ising_fp32_fast(l1, l2, hd, &XF[(size_t)i * 256], fh1, fh2); };
    std::printf("ISING n %d expected_label_hist %d %d %d parity tl1 %d plain %d fp32scalar %d fp32fast %d zero_input_frac %.4f\n", n, hist[0], hist[1], hist[2], ok, okp, okf, okff, (double)nz / (256.0 * n));
    for (int rep = 0; rep < 5; ++rep) {
        double a = bench(ft, 300000, n), e1 = bench(ft, 300000, 1), b = bench(fp, 100000, n), c = bench(fs, 50000, n), d = bench(ff, 200000, n);
        std::printf("ISING_NS run %d tl1 %.1f tl1_1input %.1f plain_int8 %.1f fp32_scalar %.1f fp32_fast %.1f  ratios scalar/tl1 %.2f fast/tl1 %.2f\n", rep, a, e1, b, c, d, c / a, d / a);
    }
    size_t packed = l1.tl1_packed.size() + l2.tl1_packed.size();
    std::printf("ISING_BYTES packed %zu head_2bit %d biases %d mul_q16 12 -> script_formula %zu ; true_int8_head_bytes %d fp32 %zu\n", packed, (64 * 3 + 3) / 4, (l1.out_dim + l2.out_dim + 3) * 4,
                packed + (64 * 3 + 3) / 4 + (l1.out_dim + l2.out_dim + 3) * 4, 64 * 3, (l1.fp_w.size() + l2.fp_w.size() + hd.fp_w.size() + l1.fp_b.size() + l2.fp_b.size() + hd.fp_b.size()) * 4);
}

// ---- Wolff with seed, size and measurement count as parameters (same algorithm and estimators as the script)
struct Rng { uint64_t s; inline uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; } inline double uniform() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); } };
struct Pt { double m, chi, cv, m2, e; };
static Pt wolff(int L, double T, uint64_t seed, int equil, int meas, bool cold = true) {
    const int N = L * L; std::vector<int8_t> spin(N, 1); std::vector<int> stack(N);
    Rng rng{seed * 2654435761ull + 88172645463325252ull}; for (int i = 0; i < 20; ++i) rng.next();
    if (!cold) for (int i = 0; i < N; ++i) spin[i] = (rng.next() & 1) ? 1 : -1;
    double p_add = 1.0 - std::exp(-2.0 / T);
    auto step = [&]() {
        int seed_i = (int)(rng.next() % N); int8_t old_s = spin[seed_i]; spin[seed_i] = -old_s; int top = 0; stack[top++] = seed_i;
        while (top > 0) { int idx = stack[--top]; int r = idx / L, c = idx % L;
            int nb[4] = {((r + 1) % L) * L + c, ((r + L - 1) % L) * L + c, r * L + (c + 1) % L, r * L + (c + L - 1) % L};
            for (int k = 0; k < 4; ++k) { int ni = nb[k]; if (spin[ni] == old_s && rng.uniform() < p_add) { spin[ni] = -old_s; stack[top++] = ni; } } }
    };
    for (int s = 0; s < equil; ++s) step();
    double sm = 0, sm2 = 0, se = 0, se2 = 0;
    for (int s = 0; s < meas; ++s) { step(); step(); int M = 0, Ee = 0;
        for (int r = 0; r < L; ++r) { int r1 = (r + 1) % L; for (int c = 0; c < L; ++c) { int8_t sv = spin[r * L + c]; M += sv; Ee -= sv * (spin[r1 * L + c] + spin[r * L + (c + 1) % L]); } }
        double m = std::abs((double)M) / N, e = (double)Ee / N; sm += m; sm2 += m * m; se += e; se2 += e * e; }
    double mm = sm / meas, vm = sm2 / meas - mm * mm, me = se / meas, ve = se2 / meas - me * me;
    return Pt{mm, (N / T) * vm, (N / (T * T)) * ve, sm2 / meas, me};
}
static void wolffscan(const char* mode) {
    // (a) the script's own settings (500 equilibration, 1200 measurements, 2 clusters each), 8 seeds
    const double temps[12] = {1.50, 1.80, 2.00, 2.15, 2.22, 2.27, 2.32, 2.40, 2.55, 2.75, 3.00, 3.30};
    for (double T : temps) {
        double a[8], b[8], c[8];
        for (int s = 0; s < 8; ++s) { Pt p = wolff(64, T, 100 + s, 500, 1200); a[s] = p.m; b[s] = p.chi; c[s] = p.cv; }
        auto ms = [](double* v, double& mean, double& sd) { mean = 0; for (int i = 0; i < 8; ++i) mean += v[i]; mean /= 8; sd = 0; for (int i = 0; i < 8; ++i) sd += (v[i] - mean) * (v[i] - mean); sd = std::sqrt(sd / 7); };
        double m1, m2, c1, c2, h1, h2; ms(a, m1, m2); ms(b, c1, c2); ms(c, h1, h2);
        std::printf("SCRIPT_SETTINGS_8SEEDS T %.2f m %.4f +- %.4f chi %.2f +- %.2f cv %.4f +- %.4f\n", T, m1, m2, c1, c2, h1, h2);
    }
    if (std::string(mode) == "wolffscan_fast") return;
    // (b) long runs on a fine grid around Tc for L = 16, 32, 64: peak location and height of chi and cv
    for (int L : {16, 32, 64}) {
        double bestchi = 0, bestchiT = 0, bestcv = 0, bestcvT = 0;
        for (double T = 2.20; T <= 2.4001; T += 0.01) { Pt p = wolff(L, T, 7, 2000, 30000);
            std::printf("FINE L %d T %.2f m %.4f chi %.2f cv %.4f\n", L, T, p.m, p.chi, p.cv);
            if (p.chi > bestchi) { bestchi = p.chi; bestchiT = T; } if (p.cv > bestcv) { bestcv = p.cv; bestcvT = T; } }
        std::printf("FINE_PEAK L %d chi_peak %.2f at T %.2f cv_peak %.4f at T %.2f\n", L, bestchi, bestchiT, bestcv, bestcvT);
    }
    // (c) the low-T end of the "2,110x": chi at T=1.5 and 1.8 with long runs (the script prints 0.03 at 2 decimals)
    for (double T : {1.5, 1.8}) { Pt p = wolff(64, T, 3, 2000, 200000); std::printf("LOWT T %.2f m %.5f chi %.5f cv %.5f\n", T, p.m, p.chi, p.cv); }
}

// ---- 3-body figure-8 with a choice of integrator, steps per period and number of periods
struct St { double x[3], y[3], vx[3], vy[3]; };
static void accel(const St& s, double* ax, double* ay) {
    for (int i = 0; i < 3; ++i) ax[i] = ay[i] = 0;
    for (int i = 0; i < 3; ++i) for (int j = i + 1; j < 3; ++j) { double dx = s.x[j] - s.x[i], dy = s.y[j] - s.y[i], r2 = dx * dx + dy * dy, f = 1.0 / (r2 * std::sqrt(r2)); ax[i] += dx * f; ay[i] += dy * f; ax[j] -= dx * f; ay[j] -= dy * f; }
}
static double energy(const St& s) { double ke = 0, pe = 0; for (int i = 0; i < 3; ++i) ke += 0.5 * (s.vx[i] * s.vx[i] + s.vy[i] * s.vy[i]); for (int i = 0; i < 3; ++i) for (int j = i + 1; j < 3; ++j) pe -= 1.0 / std::hypot(s.x[i] - s.x[j], s.y[i] - s.y[j]); return ke + pe; }
static void yoshida(St& s, double dt) {
    static const double c2 = std::cbrt(2.0), w1 = 1.0 / (2.0 - c2), w0 = -c2 * w1;
    const double yc[4] = {0.5 * w1, 0.5 * (w0 + w1), 0.5 * (w0 + w1), 0.5 * w1}, yd[3] = {w1, w0, w1};
    for (int k = 0; k < 3; ++k) { for (int i = 0; i < 3; ++i) { s.x[i] += yc[k] * dt * s.vx[i]; s.y[i] += yc[k] * dt * s.vy[i]; } double ax[3], ay[3]; accel(s, ax, ay); for (int i = 0; i < 3; ++i) { s.vx[i] += yd[k] * dt * ax[i]; s.vy[i] += yd[k] * dt * ay[i]; } }
    for (int i = 0; i < 3; ++i) { s.x[i] += yc[3] * dt * s.vx[i]; s.y[i] += yc[3] * dt * s.vy[i]; }
}
static void verlet(St& s, double dt) { double ax[3], ay[3]; accel(s, ax, ay); for (int i = 0; i < 3; ++i) { s.vx[i] += .5 * dt * ax[i]; s.vy[i] += .5 * dt * ay[i]; s.x[i] += dt * s.vx[i]; s.y[i] += dt * s.vy[i]; } accel(s, ax, ay); for (int i = 0; i < 3; ++i) { s.vx[i] += .5 * dt * ax[i]; s.vy[i] += .5 * dt * ay[i]; } }
static void rk4(St& s, double dt) {
    auto f = [&](const St& a, St& d) { double ax[3], ay[3]; accel(a, ax, ay); for (int i = 0; i < 3; ++i) { d.x[i] = a.vx[i]; d.y[i] = a.vy[i]; d.vx[i] = ax[i]; d.vy[i] = ay[i]; } };
    auto axpy = [&](const St& a, const St& d, double h) { St r; for (int i = 0; i < 3; ++i) { r.x[i] = a.x[i] + h * d.x[i]; r.y[i] = a.y[i] + h * d.y[i]; r.vx[i] = a.vx[i] + h * d.vx[i]; r.vy[i] = a.vy[i] + h * d.vy[i]; } return r; };
    St k1, k2, k3, k4; f(s, k1); f(axpy(s, k1, .5 * dt), k2); f(axpy(s, k2, .5 * dt), k3); f(axpy(s, k3, dt), k4);
    for (int i = 0; i < 3; ++i) { s.x[i] += dt / 6 * (k1.x[i] + 2 * k2.x[i] + 2 * k3.x[i] + k4.x[i]); s.y[i] += dt / 6 * (k1.y[i] + 2 * k2.y[i] + 2 * k3.y[i] + k4.y[i]); s.vx[i] += dt / 6 * (k1.vx[i] + 2 * k2.vx[i] + 2 * k3.vx[i] + k4.vx[i]); s.vy[i] += dt / 6 * (k1.vy[i] + 2 * k2.vy[i] + 2 * k3.vy[i] + k4.vy[i]); }
}
static void fig8(const char* name, int meth, int per, int nperiods, double dscale) {
    St s = {{-0.97000436, 0.97000436, 0.0}, {0.24308753, -0.24308753, 0.0}, {0.466203685, 0.466203685, -0.93240737}, {0.43236573, 0.43236573, -0.86473146}};
    // optional IC perturbation scale (dscale=1: the script's 8-digit IC; the figure-8 is stable so errors grow slowly)
    St s0 = s; const double E0 = energy(s), T = 6.32591398, dt = T / per; double maxrel = 0, ret1 = 0, retn = 0;
    int chk = std::max(1, per / 20);
    for (long st = 1; st <= (long)nperiods * per; ++st) {
        if (meth == 0) yoshida(s, dt); else if (meth == 1) rk4(s, dt); else verlet(s, dt);
        if (st % chk == 0) maxrel = std::max(maxrel, std::abs(energy(s) - E0) / std::abs(E0));
        if (st == per) { double e = 0; for (int i = 0; i < 3; ++i) e += std::hypot(s.x[i] - s0.x[i], s.y[i] - s0.y[i]); ret1 = e / 3; }
        if (st == (long)nperiods * per) { double e = 0; for (int i = 0; i < 3; ++i) e += std::hypot(s.x[i] - s0.x[i], s.y[i] - s0.y[i]); retn = e / 3; }
    }
    std::printf("FIG8 %s steps_per_period %d periods %d max_relE %.3e return_err_period1 %.3e return_err_end %.3e\n", name, per, nperiods, maxrel, ret1, retn);
}

int main(int argc, char** argv) {
    std::string mode = argc > 2 ? argv[2] : "all";
    if (mode == "ising" || mode == "all") ising(argv[1]);
    if (mode.rfind("wolffscan", 0) == 0 || mode == "all") wolffscan(mode == "all" ? "wolffscan" : mode.c_str());
    if (mode == "wolffscript" || mode == "all") { for (int r = 0; r < 5; ++r) { double ms; auto pts = run_wolff_ising_64(ms); std::printf("WOLFF_SCRIPT run %d ms %.1f cv@2.27 %.4f chi@2.32 %.2f chi@1.50 %.4f\n", r, ms, pts[5].cv, pts[6].chi, pts[0].chi); } }
    if (mode == "fig8" || mode == "all") {
        for (int per : {1000, 2000, 4000, 8000, 16000, 32000}) fig8("yoshida4", 0, per, 10, 1);
        fig8("rk4", 1, 4000, 10, 1); fig8("rk4", 1, 16000, 10, 1); fig8("verlet", 2, 4000, 10, 1); fig8("verlet", 2, 16000, 10, 1);
        for (int per : {4000, 16000}) fig8("yoshida4", 0, per, 100, 1);
        fig8("rk4", 1, 4000, 100, 1); fig8("rk4", 1, 16000, 100, 1);
        { Fig8Result r = run_threebody_fig8(); std::printf("FIG8_SCRIPT max_dE %.3e ret1 %.3e\n", r.max_rel_dE, r.return_err); }
    }
    return 0;
}
