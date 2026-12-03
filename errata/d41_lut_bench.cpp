// Plain lookup-table decoders in the loop shape of cryo_bitnet_qec_cpu.cpp: 1,000,000 cycles over 2,000 stored syndromes + signed-permutation frame update.
// d=3: one 256-entry table (4 classes = 2 bits = 64 B).  d=5: two lookups in the 4,096-bit (512 B) single-sector MWPM table, classes combined.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>
struct SP3 { int8_t p[3]; int8_t s[3]; };
static inline SP3 mul(const SP3& a, const SP3& b) { SP3 r; for (int i = 0; i < 3; ++i) { r.p[i] = a.p[b.p[i]]; r.s[i] = a.s[b.p[i]] * b.s[i]; } return r; }
int main(int, char** argv) {
    std::ifstream in(argv[1]);
    std::vector<uint8_t> t3(256), lut5(4096);
    for (auto& v : t3) { int x; in >> x; v = x; }
    std::vector<uint8_t> bits(512, 0);
    for (int i = 0; i < 4096; ++i) { int x; in >> x; lut5[i] = x; if (x) bits[i >> 3] |= (1 << (i & 7)); }
    std::vector<int> s3(2000), z5(2000), x5(2000);
    for (auto& v : s3) in >> v; for (auto& v : z5) in >> v; for (auto& v : x5) in >> v;
    SP3 ops[4] = {{{0,1,2},{1,1,1}}, {{0,1,2},{-1,-1,1}}, {{0,1,2},{1,-1,-1}}, {{0,1,2},{-1,1,-1}}};
    const int N = 1000000;
    SP3 f = {{0,1,2},{1,1,1}}; uint64_t chk = 0;
    auto a = std::chrono::steady_clock::now();
    for (int c = 0; c < N; ++c) { int pred = t3[s3[c % 2000]]; f = mul(f, ops[pred]); chk += pred; }
    auto b = std::chrono::steady_clock::now();
    double ns3 = std::chrono::duration<double, std::nano>(b - a).count() / N;
    f = {{0,1,2},{1,1,1}};
    a = std::chrono::steady_clock::now();
    for (int c = 0; c < N; ++c) {
        uint32_t kz = z5[c % 2000], kx = x5[c % 2000];
        int by_x = (bits[kz >> 3] >> (kz & 7)) & 1, by_z = (bits[kx >> 3] >> (kx & 7)) & 1;
        int pred = (by_x << 1) | by_z; f = mul(f, ops[pred]); chk += pred;
    }
    b = std::chrono::steady_clock::now();
    double ns5 = std::chrono::duration<double, std::nano>(b - a).count() / N;
    printf("lut3_ns=%.3f lut5_ns=%.3f chk=%llu sg=%d\n", ns3, ns5, (unsigned long long)chk, (int)f.s[0]);
    return 0;
}
