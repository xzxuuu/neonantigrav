// d43: same-shape FP32 (NEON gemv) vs a plain scalar ternary-int8 loop vs the fp32 net, per round. clang++ -O3 -std=c++17 -mcpu=native -I research
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <cstring>
#include "fp32_neon.hpp"
static uint32_t rs = 12345;
static inline uint32_t rnd() { rs = rs * 1664525u + 1013904223u; return rs >> 8; }
struct F { int o, i; std::vector<float> w, b; F(int o_, int i_) : o(o_), i(i_), w((size_t)o_ * i_), b(o_) { for (auto& v : w) v = (float)((int)(rnd() % 3) - 1) * 0.1f; for (auto& v : b) v = 0.01f; } };
struct T { int o, i; std::vector<int8_t> w; std::vector<int32_t> b; T(int o_, int i_) : o(o_), i(i_), w((size_t)o_ * i_), b(o_, 5) { for (auto& v : w) v = (int8_t)((int)(rnd() % 3) - 1); } };
static void tmv(const T& L, const int8_t* x, int32_t* acc) {
    for (int r = 0; r < L.o; ++r) { int32_t s = 0; const int8_t* w = &L.w[(size_t)r * L.i]; for (int j = 0; j < L.i; ++j) s += w[j] * x[j]; acc[r] = s; }
}
int main() {
    const int N = 400000;
    // d3: 96->128 (relu) ->64 per round x3, head 64->4 once; d5: 144->64, 64->64 per round x5, readout 96->64, head 64->4 once
    struct Cfg { const char* name; int rounds; int a, b, c, d, e, f, g, h; } cfg[2] = {{"d3", 3, 96, 128, 128, 64, 0, 0, 64, 4}, {"d5", 5, 144, 64, 64, 64, 96, 64, 64, 4}};
    for (auto& c : cfg) {
        F l1(c.b, c.a), l2(c.d, c.c), hd(c.h, c.g); F* r1 = c.e ? new F(64, c.e) : nullptr;
        T t1(c.b, c.a), t2(c.d, c.c), th(c.h, c.g); T* tr = c.e ? new T(64, c.e) : nullptr;
        std::vector<float> x(c.a), u(c.b), h(c.d), o(c.h), ro(64);
        std::vector<int8_t> xi(c.a), ui(c.b), hi(c.d); std::vector<int32_t> acc(256);
        for (auto& v : x) v = (rnd() & 1) * 1.0f; for (auto& v : xi) v = (rnd() & 1) * 16;
        volatile float sink = 0; volatile int32_t sinki = 0;
        auto a0 = std::chrono::steady_clock::now();
        for (int n = 0; n < N; ++n) {
            for (int t = 0; t < c.rounds; ++t) {
                x[0] = (float)(n & 3);
                fp32neon::gemv(l1.w.data(), x.data(), l1.b.data(), u.data(), c.b, c.a);
                for (auto& v : u) v = v > 0 ? v : 0;
                fp32neon::gemv(l2.w.data(), u.data(), l2.b.data(), h.data(), c.d, c.c);
                for (auto& v : h) v = v > 0 ? v : 0;
            }
            if (r1) { fp32neon::gemv(r1->w.data(), x.data(), r1->b.data(), ro.data(), 64, c.e); fp32neon::gemv(hd.w.data(), ro.data(), hd.b.data(), o.data(), c.h, c.g); }
            else fp32neon::gemv(hd.w.data(), h.data(), hd.b.data(), o.data(), c.h, c.g);
            sink = sink + o[0];
        }
        auto a1 = std::chrono::steady_clock::now();
        for (int n = 0; n < N; ++n) {
            for (int t = 0; t < c.rounds; ++t) {
                xi[0] = (int8_t)(n & 3) * 16;
                tmv(t1, xi.data(), acc.data()); for (int j = 0; j < c.b; ++j) { int v = acc[j] + 5; ui[j] = v < 0 ? 0 : (v > 63 ? 63 : v); }
                tmv(t2, ui.data(), acc.data()); for (int j = 0; j < c.d; ++j) { int v = acc[j] + 5; hi[j] = v < 0 ? 0 : (v > 63 ? 63 : v); }
            }
            if (tr) { tmv(*tr, xi.data(), acc.data()); for (int j = 0; j < 64; ++j) hi[j] = acc[j] > 0 ? 1 : 0; }
            tmv(th, hi.data(), acc.data()); sinki = sinki + acc[0];
        }
        auto a2 = std::chrono::steady_clock::now();
        double nf = std::chrono::duration<double, std::nano>(a1 - a0).count() / (double)(N * c.rounds);
        double ni = std::chrono::duration<double, std::nano>(a2 - a1).count() / (double)(N * c.rounds);
        std::printf("%s same-shape net only, per round: FP32 NEON gemv %.1f ns | scalar ternary int8 loop %.1f ns\n", c.name, nf, ni);
    }
}
