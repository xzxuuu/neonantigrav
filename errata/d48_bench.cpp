// Re-check of #48's C++ (ERRATA E800-): reuses research/symplectic_maxwell_arago_cpu.cpp as is (main renamed).
//   clang++ -O3 -std=c++17 -mcpu=native -Iresearch errata/d48_bench.cpp -o BIN ; BIN export.txt [oam|yee|kepler|gr|fput|all]
#define main arago_main
#include "../research/symplectic_maxwell_arago_cpu.cpp"
#undef main
#include <string>
#include <functional>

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
    for (int c = 1; c < 5; ++c) { int32_t v = (int32_t)acc[c] * hd.mul_q16 + hd.bias_q16[c]; if (v > bv) { bv = v; best = c; } }
    return best;
}

static void oam(const char* path) {
    std::ifstream in(path);
    BitNetTL1Layer l1 = read_layer(in), l2 = read_layer(in), hd = read_layer(in);
    int n; in >> n; std::vector<int8_t> X((size_t)n * 256); std::vector<float> XF((size_t)n * 256); std::vector<int> E(n);
    for (int i = 0; i < n; ++i) { for (int j = 0; j < 256; ++j) { int v; in >> v; X[(size_t)i * 256 + j] = (int8_t)v; XF[(size_t)i * 256 + j] = v / 16.0f; } in >> E[i]; }
    alignas(16) int8_t h1[64], h2[64]; alignas(16) int16_t acc[64]; float fh1[64], fh2[64];
    int ok = 0, okp = 0, okf = 0, okff = 0, nz = 0;
    for (int i = 0; i < n; ++i) { ok += run_oam_tl1(l1, l2, hd, &X[(size_t)i * 256], h1, h2, acc) == E[i]; okp += run_plain(l1, l2, hd, &X[(size_t)i * 256], h1, h2, acc) == E[i];
        okf += run_oam_fp32(l1, l2, hd, &XF[(size_t)i * 256], fh1, fh2) == E[i]; okff += run_oam_fp32_fast(l1, l2, hd, &XF[(size_t)i * 256], fh1, fh2) == E[i]; }
    for (int j = 0; j < 256 * n; ++j) nz += (X[j] == 0);
    volatile int sink = 0;
    auto bench = [&](auto f, int reps, int distinct) { double t0 = now_ns(); for (int r = 0; r < reps; ++r) sink ^= f(r % distinct); return (now_ns() - t0) / reps; };
    auto ft = [&](int i) { return run_oam_tl1(l1, l2, hd, &X[(size_t)i * 256], h1, h2, acc); };
    auto fp = [&](int i) { return run_plain(l1, l2, hd, &X[(size_t)i * 256], h1, h2, acc); };
    auto fs = [&](int i) { return run_oam_fp32(l1, l2, hd, &XF[(size_t)i * 256], fh1, fh2); };
    auto ff = [&](int i) { return run_oam_fp32_fast(l1, l2, hd, &XF[(size_t)i * 256], fh1, fh2); };
    std::printf("OAM n %d parity tl1 %d plain %d fp32scalar %d fp32fast %d zero_input_frac %.4f\n", n, ok, okp, okf, okff, (double)nz / (256.0 * n));
    for (int rep = 0; rep < 5; ++rep) {
        double a = bench(ft, 300000, n), e1 = bench(ft, 300000, 1), b = bench(fp, 100000, n), c = bench(fs, 50000, n), d = bench(ff, 200000, n);
        std::printf("OAM_NS run %d tl1 %.1f tl1_1input %.1f plain_int8 %.1f fp32_scalar %.1f fp32_fast %.1f  ratios scalar/tl1 %.2f fast/tl1 %.2f\n", rep, a, e1, b, c, d, c / a, d / a);
    }
    size_t packed = l1.tl1_packed.size() + l2.tl1_packed.size();
    std::printf("OAM_BYTES packed %zu head_2bit %d biases %d mul_q16 12 -> script_formula %zu ; true_int8_head_bytes %d fp32 %zu\n", packed, (64 * 5 + 3) / 4, (l1.out_dim + l2.out_dim + 5) * 4,
                packed + (64 * 5 + 3) / 4 + (l1.out_dim + l2.out_dim + 5) * 4, 64 * 5, (l1.fp_w.size() + l2.fp_w.size() + hd.fp_w.size() + l1.fp_b.size() + l2.fp_b.size() + hd.fp_b.size()) * 4);
}

// ---- Yee: same scheme as the script, templated; drift sampled every step; naive energy; float vs double ----
template <typename T> static void yee(const char* name, int steps_total, bool timed) {
    constexpr int N = 64; const T S = T(0.5);
    std::vector<T> Ez(N * N, 0), Hx(N * N, 0), Hy(N * N, 0), Hxp(N * N, 0), Hyp(N * N, 0);
    auto I = [](int i, int j) { return i * N + j; };
    for (int i = 1; i < N - 1; ++i) for (int j = 1; j < N - 1; ++j) Ez[I(i, j)] = T(std::sin(2.0 * PI * i / (N - 1)) * std::sin(3.0 * PI * j / (N - 1)));
    for (int i = 0; i < N; ++i) for (int j = 0; j < N - 1; ++j) Hx[I(i, j)] -= T(0.5) * S * (Ez[I(i, j + 1)] - Ez[I(i, j)]);
    for (int i = 0; i < N - 1; ++i) for (int j = 0; j < N; ++j) Hy[I(i, j)] += T(0.5) * S * (Ez[I(i + 1, j)] - Ez[I(i, j)]);
    for (int k = 0; k < N * N; ++k) { Hxp[k] = -Hx[k]; Hyp[k] = -Hy[k]; }
    auto symp = [&]() { double ee = 0, em = 0; for (int k = 0; k < N * N; ++k) { ee += (double)Ez[k] * Ez[k]; em += (double)Hxp[k] * Hx[k] + (double)Hyp[k] * Hy[k]; } return 0.5 * (ee + em); };
    auto naive = [&]() { double s = 0; for (int k = 0; k < N * N; ++k) s += (double)Ez[k] * Ez[k] + (double)Hx[k] * Hx[k] + (double)Hy[k] * Hy[k]; return 0.5 * s; };
    double e0 = symp(), n0 = naive(), maxs = 0, maxs1000 = 0, nmin = 1e9, nmax = -1e9;
    double t0 = now_ns();
    for (int st = 0; st < steps_total; ++st) {
        for (int i = 1; i < N - 1; ++i) for (int j = 1; j < N - 1; ++j) Ez[I(i, j)] += S * ((Hy[I(i, j)] - Hy[I(i - 1, j)]) - (Hx[I(i, j)] - Hx[I(i, j - 1)]));
        Hxp = Hx; Hyp = Hy;
        for (int i = 0; i < N; ++i) for (int j = 0; j < N - 1; ++j) Hx[I(i, j)] -= S * (Ez[I(i, j + 1)] - Ez[I(i, j)]);
        for (int i = 0; i < N - 1; ++i) for (int j = 0; j < N; ++j) Hy[I(i, j)] += S * (Ez[I(i + 1, j)] - Ez[I(i, j)]);
        if (!timed) { double r = std::abs(symp() - e0) / e0; maxs = std::max(maxs, r); if (st % 1000 == 999) maxs1000 = std::max(maxs1000, r); double nv = naive() / n0; nmin = std::min(nmin, nv); nmax = std::max(nmax, nv); }
    }
    double ms = (now_ns() - t0) / 1e6;
    if (timed) std::printf("YEE_TIME %s steps %d ms %.2f Mcells/s(N^2*steps) %.1f (incl. copy of H each step)\n", name, steps_total, ms, 64.0 * 64 * steps_total / (ms * 1000));
    else std::printf("YEE_ENERGY %s steps %d max_rel_staggered_every_step %.3e at_1000_checkpoints %.3e naive_energy_ratio_min %.5f max %.5f\n", name, steps_total, maxs, maxs1000, nmin, nmax);
}

// ---- Kepler: Yoshida-4 vs RK4 vs Verlet, same dt, different run lengths, same metrics (end value and max over run) ----
struct KRes { double dE_end, dE_max, dA_end, dA_max; long evals; };
static const double E_ECC = 0.6;
static double kenergy(double x, double y, double vx, double vy) { return 0.5 * (vx * vx + vy * vy) - 1.0 / std::hypot(x, y); }
static double klrl(double x, double y, double vx, double vy) { double r = std::hypot(x, y), L = x * vy - y * vx; double Ax = vy * L - x / r, Ay = -vx * L - y / r; return std::hypot(Ax - E_ECC, Ay); }
static KRes kepler(int method, int steps, double dt, int every = 200) {
    double x = 1 - E_ECC, y = 0, vx = 0, vy = std::sqrt((1 + E_ECC) / (1 - E_ECC)); double E0 = kenergy(x, y, vx, vy);
    const double cbrt2 = std::cbrt(2.0), w1 = 1.0 / (2.0 - cbrt2), w0 = -cbrt2 * w1;
    const double yc[4] = {0.5 * w1, 0.5 * (w0 + w1), 0.5 * (w0 + w1), 0.5 * w1}, yd[3] = {w1, w0, w1};
    KRes r{0, 0, 0, 0, 0};
    auto acc = [&](double X, double Y, double& ax, double& ay) { double r2 = X * X + Y * Y, ir3 = 1.0 / (r2 * std::sqrt(r2)); ax = -X * ir3; ay = -Y * ir3; r.evals++; };
    for (int st = 0; st < steps; ++st) {
        if (method == 0) { // Yoshida-4
            for (int k = 0; k < 3; ++k) { x += yc[k] * dt * vx; y += yc[k] * dt * vy; double ax, ay; acc(x, y, ax, ay); vx += yd[k] * dt * ax; vy += yd[k] * dt * ay; }
            x += yc[3] * dt * vx; y += yc[3] * dt * vy;
        } else if (method == 1) { // RK4
            double a1x, a1y, a2x, a2y, a3x, a3y, a4x, a4y; acc(x, y, a1x, a1y);
            double x2 = x + 0.5 * dt * vx, y2 = y + 0.5 * dt * vy, vx2 = vx + 0.5 * dt * a1x, vy2 = vy + 0.5 * dt * a1y; acc(x2, y2, a2x, a2y);
            double x3 = x + 0.5 * dt * vx2, y3 = y + 0.5 * dt * vy2, vx3 = vx + 0.5 * dt * a2x, vy3 = vy + 0.5 * dt * a2y; acc(x3, y3, a3x, a3y);
            double x4 = x + dt * vx3, y4 = y + dt * vy3, vx4 = vx + dt * a3x, vy4 = vy + dt * a3y; acc(x4, y4, a4x, a4y);
            x += dt / 6 * (vx + 2 * vx2 + 2 * vx3 + vx4); y += dt / 6 * (vy + 2 * vy2 + 2 * vy3 + vy4);
            vx += dt / 6 * (a1x + 2 * a2x + 2 * a3x + a4x); vy += dt / 6 * (a1y + 2 * a2y + 2 * a3y + a4y);
        } else { // velocity Verlet (1 eval/step if cached; counted 1)
            double ax, ay; acc(x, y, ax, ay); vx += 0.5 * dt * ax; vy += 0.5 * dt * ay; x += dt * vx; y += dt * vy; acc(x, y, ax, ay); r.evals--; vx += 0.5 * dt * ax; vy += 0.5 * dt * ay;
        }
        if (st % every == 0 || st == steps - 1) { r.dE_max = std::max(r.dE_max, std::abs(kenergy(x, y, vx, vy) - E0)); r.dA_max = std::max(r.dA_max, klrl(x, y, vx, vy)); }
    }
    r.dE_end = std::abs(kenergy(x, y, vx, vy) - E0); r.dA_end = klrl(x, y, vx, vy); return r;
}
static void kep() {
    const char* nm[3] = {"Yoshida4", "RK4", "Verlet"};
    for (int steps : {2500, 25000, 250000, 1000000}) {
        std::printf("KEPLER steps %d dt 0.015 (T=%.0f, %.0f orbits)\n", steps, steps * 0.015, steps * 0.015 / (2 * PI));
        for (int m = 0; m < 3; ++m) { KRes r = kepler(m, steps, 0.015); std::printf("  %-8s dE_end %.3e dE_max %.3e LRLerr_end %.3e LRLerr_max %.3e force_evals %ld\n", nm[m], r.dE_end, r.dE_max, r.dA_end, r.dA_max, r.evals); }
        KRes y = kepler(0, steps, 0.015), k = kepler(1, steps, 0.015);
        std::printf("  ratios RK4/Yoshida: dE_end/dE_max (script) %.1f | dE_end/dE_end %.1f | dE_max/dE_max %.1f | LRL_end RK4/Yoshida %.3f (<1 means RK4 better)\n", k.dE_end / y.dE_max, k.dE_end / y.dE_end, k.dE_max / y.dE_max, k.dA_end / y.dA_end);
    }
    // equal cost: Yoshida dt=0.015 (3 evals) vs RK4 dt=0.01125 (4 evals) over the same T=3750
    KRes y = kepler(0, 250000, 0.015), k = kepler(1, 333333, 0.01125);
    std::printf("EQUAL_COST T=3750: Yoshida dt .015 evals %ld dE_end %.3e dE_max %.3e LRL_end %.3e | RK4 dt .01125 evals %ld dE_end %.3e dE_max %.3e LRL_end %.3e\n", y.evals, y.dE_end, y.dE_max, y.dA_end, k.evals, k.dE_end, k.dE_max, k.dA_end);
    for (double dtk : {0.015, 0.0075, 0.00375}) { KRes kk = kepler(1, (int)std::llround(3750 / dtk), dtk); std::printf("RK4 dt %.5f T=3750 dE_end %.3e dE_max %.3e LRL_end %.3e evals %ld\n", dtk, kk.dE_end, kk.dE_max, kk.dA_end, kk.evals); }
    // Yoshida LRL error vs dt: error is a slow apsidal precession from the integrator
    for (double dty : {0.03, 0.015, 0.0075}) { KRes yy = kepler(0, (int)std::llround(3750 / dty), dty); std::printf("Yoshida dt %.4f T=3750 dE_max %.3e LRL_end %.3e LRL_max %.3e\n", dty, yy.dE_max, yy.dA_end, yy.dA_max); }
}

// ---- GR rosette: script's method (grid perihelion, 2 perihelia) vs all consecutive perihelia, parabolic refine, dt scan, Newtonian control ----
static void gr(double inv_c2, double dt, const char* tag) {
    const double cbrt2 = std::cbrt(2.0), w1 = 1.0 / (2.0 - cbrt2), w0 = -cbrt2 * w1;
    const double yc[4] = {0.5 * w1, 0.5 * (w0 + w1), 0.5 * (w0 + w1), 0.5 * w1}, yd[3] = {w1, w0, w1};
    double x = 0.4, y = 0, vx = 0, vy = 2.0; const double L0 = x * vy - y * vx;
    double rp2 = 1e9, rp1 = std::hypot(x, y), php1 = 0, phi_unw = 0, last = 0;
    std::vector<double> grid, refined;
    std::vector<double> rs, ph; // keep last 3 r, unwrapped phi
    double r_m2 = 1e9, r_m1 = rp1, ph_m2 = 0, ph_m1 = 0; double prev_atan = 0;
    int N = (int)std::llround(8.0 * 2 * PI / dt);
    for (int st = 0; st < N; ++st) {
        for (int k = 0; k < 3; ++k) {
            x += yc[k] * dt * vx; y += yc[k] * dt * vy; double r2 = x * x + y * y, r = std::sqrt(r2);
            double f = 1.0 / (r2 * r) + 3.0 * L0 * L0 * inv_c2 / (r2 * r2 * r); vx -= yd[k] * dt * x * f; vy -= yd[k] * dt * y * f;
        }
        x += yc[3] * dt * vx; y += yc[3] * dt * vy;
        double rc = std::hypot(x, y), a = std::atan2(y, x); double d = a - prev_atan; if (d < -PI) d += 2 * PI; if (d > PI) d -= 2 * PI; phi_unw += d; prev_atan = a;
        if (st > 50 && r_m1 < r_m2 && r_m1 < rc) { // grid perihelion at previous sample
            grid.push_back(ph_m1);
            double denom = r_m2 - 2 * r_m1 + rc; double off = (denom != 0) ? 0.5 * (r_m2 - rc) / denom : 0; // parabolic vertex offset in samples
            double slope = (phi_unw - ph_m2) / 2.0; refined.push_back(ph_m1 + off * slope);
        }
        r_m2 = r_m1; r_m1 = rc; ph_m2 = ph_m1; ph_m1 = phi_unw;
    }
    double ex = 6.0 * PI * inv_c2 / (1.0 - 0.36);
    std::printf("GR %s inv_c2 %.4f dt %.4f exact_formula %.6f | perihelia %zu\n", tag, inv_c2, dt, ex, grid.size());
    std::printf("  script-style grid diffs (rad, minus 2pi):");
    for (size_t i = 0; i + 1 < grid.size() && i < 6; ++i) std::printf(" %.6f", grid[i + 1] - grid[i] - 2 * PI); std::printf("\n");
    std::printf("  parabolic-refined diffs:");
    for (size_t i = 0; i + 1 < refined.size() && i < 6; ++i) std::printf(" %.6f", refined[i + 1] - refined[i] - 2 * PI); std::printf("\n");
    if (refined.size() > 2) std::printf("  refined mean over %zu orbits %.6f (ratio to formula %.4f)\n", refined.size() - 1, (refined.back() - refined.front()) / (refined.size() - 1) - 2 * PI, ((refined.back() - refined.front()) / (refined.size() - 1) - 2 * PI) / ex);
}

// ---- FPUT: script's integrator, scan dt / amplitude; energy-sampling cadence ----
static void fput(double dt, double amp, double alpha, int Tend) {
    constexpr int N = 32; double q[N + 1] = {0}, p[N + 1] = {0}, f[N + 1] = {0};
    for (int j = 1; j < N; ++j) q[j] = amp * std::sin(PI * j / N);
    auto force = [&]() { for (int j = 1; j < N; ++j) { double dr = q[j + 1] - q[j], dl = q[j] - q[j - 1]; f[j] = (dr - dl) + alpha * (dr * dr - dl * dl); } };
    auto modeE = [&](int m) { double Q = 0, P = 0, nrm = std::sqrt(2.0 / N); for (int j = 1; j < N; ++j) { double s = nrm * std::sin(PI * m * j / N); Q += s * q[j]; P += s * p[j]; } double w = 2 * std::sin(PI * m / (2.0 * N)); return 0.5 * (P * P + w * w * Q * Q); };
    force(); double E1 = modeE(1); int steps = (int)std::llround(Tend / dt); int every = std::max(1, (int)std::llround(5.0 / dt));
    double mn = 1, peak = 0, tpk = 0, tmin = 0; bool passed = false; double first_cross = -1;
    for (int st = 0; st <= steps; ++st) {
        if (st % every == 0) { double m = modeE(1) / E1; if (m < mn) { mn = m; tmin = st * dt; } if (m < 0.15) passed = true; if (passed && m > peak) { peak = m; tpk = st * dt; } }
        for (int j = 1; j < N; ++j) p[j] += 0.5 * dt * f[j]; for (int j = 1; j < N; ++j) q[j] += dt * p[j]; force(); for (int j = 1; j < N; ++j) p[j] += 0.5 * dt * f[j];
    }
    std::printf("FPUT dt %.3f amp %.2f alpha %.2f T %d: min_mode1 %.4f at t=%.0f ; rebound peak %.4f at t=%.0f (period of mode 1 = %.1f)\n", dt, amp, alpha, Tend, mn, tmin, peak, tpk, 2 * PI / (2 * std::sin(PI / 64.0)));
}

int main(int argc, char** argv) {
    std::string what = argc > 2 ? argv[2] : "all";
    auto on = [&](const char* k) { return what == "all" || what == k; };
    if (on("oam")) oam(argv[1]);
    if (on("yee")) { for (int r = 0; r < 5; ++r) yee<double>("double", 10000, true); for (int r = 0; r < 3; ++r) yee<float>("float", 10000, true); yee<double>("double", 10000, false); yee<float>("float", 10000, false); yee<double>("double", 200000, false); yee<float>("float", 200000, false); }
    if (on("yeeorig")) { for (int r = 0; r < 5; ++r) { YeeResult y = run_yee_fdtd(); std::printf("YEE_SCRIPT run %d max_rel %.3e ms %.2f Mcells/s %.1f\n", r, y.max_rel_drift, y.ms, y.mcells_s); } }
    if (on("kepler")) kep();
    if (on("gr")) { gr(0.002, 0.002, "script"); gr(0.002, 0.001, "dt/2"); gr(0.002, 0.0005, "dt/4"); gr(0.0, 0.002, "Newtonian control"); gr(0.0, 0.0005, "Newtonian control"); gr(0.02, 0.0005, "inv_c2 10x"); }
    if (on("fput")) { for (double dt : {0.2, 0.1, 0.05}) fput(dt, 1.0, 0.25, 13000); fput(0.1, 1.0, 0.0, 13000); fput(0.1, 0.5, 0.25, 40000); fput(0.1, 2.0, 0.25, 13000); }
    return 0;
}
