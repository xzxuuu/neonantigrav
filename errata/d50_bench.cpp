// Discovery #50 audit: do the five benchmark arms compute the same network? Times them too.
//   python3 -B errata/d50_rerun.py export /tmp/d50_export.txt
//   clang++ -O3 -std=c++17 -mcpu=native -I research errata/d50_bench.cpp -o /tmp/d50_bench && /tmp/d50_bench /tmp/d50_export.txt
#define main engine_main
#include "../research/ternary_completeness_cpu.cpp"
#undef main
#include <algorithm>

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    std::ifstream in(argv[1]);
    MultiPrecLayer l1 = read_layer(in), l2 = read_layer(in), hd = read_layer(in);
    int n = 0; in >> n;
    std::vector<int8_t> X(size_t(n) * 256); std::vector<float> F(size_t(n) * 256);
    std::vector<uint64_t> B(size_t(n) * 4, 0ull); std::vector<int> y(n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < 256; ++j) {
            int v; in >> v; X[size_t(i) * 256 + j] = int8_t(v); F[size_t(i) * 256 + j] = v / 16.0f;
            if (v >= 0) B[size_t(i) * 4 + (j >> 6)] |= 1ull << (j & 63);
        }
        in >> y[i];
    }
    alignas(16) int8_t h1[64], h2[64]; alignas(16) int16_t acc[64]; float f1[64], f2[64];
    int a[6] = {0}, hist[64] = {0}, bhist[64] = {0};
    for (int i = 0; i < n; ++i) {
        const size_t o = size_t(i) * 256;
        int b = run_net_1bit(l1, l2, hd, &B[size_t(i) * 4]);
        a[0] += b == y[i]; bhist[b]++; hist[y[i]]++;
        a[1] += run_net_tl1(l1, l2, hd, &X[o], h1, h2, acc) == y[i];
        a[2] += run_net_int4(l1, l2, hd, &X[o], h1, h2) == y[i];
        a[3] += run_net_int8(l1, l2, hd, &X[o], h1, h2) == y[i];
        a[4] += run_net_fp32(l1, l2, hd, &F[o], f1, f2) == y[i];
        a[5] += run_net_fp32_fast(l1, l2, hd, &F[o], f1, f2) == y[i];
    }
    printf("AGREE of %d: 1bit %d tl1 %d int4 %d int8 %d fp32 %d fp32neon %d\n", n, a[0], a[1], a[2], a[3], a[4], a[5]);
    int nc = 0, nb = 0;
    for (int c = 0; c < 64; ++c) { nc += hist[c] > 0; nb += bhist[c] > 0; }
    printf("LABELS classes_used %d largest %d ; 1bit classes_used %d\n", nc, *std::max_element(hist, hist + 64), nb);
    return 0;
}
