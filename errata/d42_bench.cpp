// Plain loops next to #42's engine: a 24-state Cayley table, a scalar integer 4x4 loop with ordinary multiplies,
// and D4 vs Z4 rounding on the same Q8 points (+ brute-force check of the D4 quantiser).  clang++ -O3 -std=c++17 -mcpu=native d42_bench.cpp ; ./a.out spec
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
#include <cstring>
struct M { int a[4][4]; };
static M mul(const M& A, const M& B) { M C; for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) { int s = 0; for (int k = 0; k < 4; ++k) s += A.a[i][k] * B.a[k][j]; C.a[i][j] = s >> 1; } return C; }
static bool eq(const M& A, const M& B) { return !memcmp(&A, &B, sizeof(M)); }
static uint32_t xs(uint32_t& s) { uint32_t x = s; x ^= x << 13; x ^= x >> 17; x ^= x << 5; s = x; return x; }
static inline void qd4(const int32_t x[4], int32_t q[4]) {
    int32_t sum = 0; int wi = 0, we = -1, wa = 0;
    for (int i = 0; i < 4; ++i) { int32_t r = (x[i] >= 0) ? ((x[i] + 128) >> 8) : -(((-x[i]) + 128) >> 8); int32_t d = x[i] - (r << 8), ad = d >= 0 ? d : -d; q[i] = r; sum += r; if (ad > we) { we = ad; wi = i; wa = d >= 0 ? r + 1 : r - 1; } }
    if (sum & 1) q[wi] = wa;
}
static inline void qz4(const int32_t x[4], int32_t q[4]) { for (int i = 0; i < 4; ++i) q[i] = (x[i] >= 0) ? ((x[i] + 128) >> 8) : -(((-x[i]) + 128) >> 8); }
int main(int argc, char** argv) {
    std::ifstream in(argv[1]); int G; long long N; uint32_t seed; in >> G >> N >> seed;
    std::vector<M> L(G), T(G); M P;
    auto rd = [&](M& m) { for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) in >> m.a[i][j]; };
    for (auto& m : L) rd(m); for (auto& m : T) rd(m); rd(P);
    std::vector<uint8_t> seq(N); uint32_t r = seed; for (long long i = 0; i < N; ++i) seq[i] = xs(r) % G;
    // closure of the learned generators (Q1 ints)
    M I{}; for (int i = 0; i < 4; ++i) I.a[i][i] = 2;
    std::vector<M> st{I};
    for (size_t h = 0; h < st.size(); ++h) for (int g = 0; g < G; ++g) { M c = mul(L[g], st[h]); bool f = false; for (auto& s : st) if (eq(s, c)) { f = true; break; } if (!f) st.push_back(c); }
    int S = st.size(); std::vector<uint8_t> tab(G * S);
    for (int g = 0; g < G; ++g) for (int s = 0; s < S; ++s) { M c = mul(L[g], st[s]); for (int t = 0; t < S; ++t) if (eq(st[t], c)) tab[g * S + s] = t; }
    printf("GROUP_ORDER=%d\n", S);
    auto t0 = std::chrono::steady_clock::now(); unsigned s = 0;
    for (long long i = 0; i < N; ++i) s = tab[seq[i] * S + s];
    auto t1 = std::chrono::steady_clock::now(); double tb = std::chrono::duration<double>(t1 - t0).count();
    printf("TABLE_MOPS=%.2f\n", N / 1e6 / tb);
    M H = I; t0 = std::chrono::steady_clock::now();
    for (long long i = 0; i < N; ++i) H = mul(L[seq[i]], H);
    t1 = std::chrono::steady_clock::now(); double sc = std::chrono::duration<double>(t1 - t0).count();
    printf("SCALAR_INT_MOPS=%.2f\nTABLE_MATCHES_SCALAR=%d\n", N / 1e6 / sc, (int)eq(st[s], H));
    // D4 vs Z4 on 1M Q8 points
    const long long NV = 1000000; std::vector<int32_t> pts(NV * 4); uint32_t vr = seed ^ 0x9E3779B9u;
    for (long long i = 0; i < NV * 4; ++i) pts[i] = (int32_t)(xs(vr) & 1023) - 512;
    int32_t q[4]; long long chk = 0;
    t0 = std::chrono::steady_clock::now(); for (long long i = 0; i < NV; ++i) { qd4(&pts[i * 4], q); chk += q[0] + q[1] + q[2] + q[3]; } t1 = std::chrono::steady_clock::now();
    printf("D4_NS=%.3f\n", std::chrono::duration<double>(t1 - t0).count() * 1e9 / NV);
    t0 = std::chrono::steady_clock::now(); for (long long i = 0; i < NV; ++i) { qz4(&pts[i * 4], q); chk += q[0] + q[1] + q[2] + q[3]; } t1 = std::chrono::steady_clock::now();
    printf("Z4_NS=%.3f\nCHK=%lld\n", std::chrono::duration<double>(t1 - t0).count() * 1e9 / NV, chk);
    // brute force: nearest even-sum integer point in Q8 units, over first 200k points
    long long bad = 0; for (long long i = 0; i < 200000; ++i) { const int32_t* x = &pts[i * 4]; qd4(x, q); long long dq = 0; for (int k = 0; k < 4; ++k) { long long d = x[k] - (q[k] << 8); dq += d * d; } if (((q[0] + q[1] + q[2] + q[3]) & 1)) { bad++; continue; }
        long long best = 1LL << 60; int b[4]; for (int k = 0; k < 4; ++k) b[k] = (x[k] >= 0) ? ((x[k] + 128) >> 8) : -(((-x[k]) + 128) >> 8);
        for (int m = 0; m < 81; ++m) { int c[4], mm = m, sum = 0; for (int k = 0; k < 4; ++k) { c[k] = b[k] + (mm % 3 - 1); mm /= 3; sum += c[k]; } if (sum & 1) continue; long long d2 = 0; for (int k = 0; k < 4; ++k) { long long d = x[k] - (c[k] << 8); d2 += d * d; } if (d2 < best) best = d2; }
        if (dq != best) bad++; }
    printf("D4_BRUTE_MISMATCH=%lld\n", bad);
}
