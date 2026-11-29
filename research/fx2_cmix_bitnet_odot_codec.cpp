// NeonAntigrav Discovery #35 — fx2-cmix-BitNet-⊙: Bare-Metal 1-Core C++17 ARM64 NEON
// 1.58-Bit Ternary Lossless Compressor (True Zero-Multiplier TL1 LUT + 64-Wt SDOT2B)
// =====================================================================================
// Combines:
//   - 20-bit 1M-slot cmix-v3 (13 statistical models + 2M Match-4/6/9 slots)
//   - Online 32-context convex log-linear mixer + 64-bit exact arithmetic range coder
//   - 1.58-bit ternary ({-1, 0, +1}) Pure Cartan-SO(16) (5-Zero Architecture, 2-bit packed!)
//   - TWO ultra-fast single-core ARM64 NEON kernels for head-to-head parity & speed audit:
//       (1) TL1    : True ZERO-MULTIPLIER 32-row tiled vqtbl1q_s8 LUT + vaddw_s8 (INT7 [-63,63])
//       (2) SDOT2B : 64-weight block-interleaved 2-bit unpack + vdotq_s32 (INT8 [-127,127])
//   - Optional 1-byte online normalized-LMS fast-weight readout ΔW_head (0 extra archive bytes!)
//
// Compile:
//   clang++ -O3 -std=c++17 -mcpu=native -fno-math-errno research/fx2_cmix_bitnet_odot_codec.cpp -o /tmp/fx2_cmix_bitnet_odot_codec

#include <arm_neon.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// ============================================================================
// 64-BIT EXACT ARITHMETIC CODER
// ============================================================================
struct ArithEncoder {
    static constexpr uint64_t FULL = 1ULL << 32, HALF = 1ULL << 31, QUARTER = 1ULL << 30, MASK = FULL - 1;
    uint64_t low = 0, high = MASK;
    uint32_t pending = 0; uint8_t cur_byte = 0; int nbits = 0;
    std::vector<uint8_t> out;

    inline void emit_bit(int b) {
        cur_byte = (uint8_t)((cur_byte << 1) | (b & 1));
        if (++nbits == 8) { out.push_back(cur_byte); cur_byte = 0; nbits = 0; }
    }
    inline void shift(int b) { emit_bit(b); int inv = 1 - b; while (pending > 0) { emit_bit(inv); --pending; } }
    inline void encode(uint32_t lo, uint32_t hi, uint32_t total) {
        uint64_t rng = high - low + 1;
        high = low + (rng * hi) / total - 1;
        low  = low + (rng * lo) / total;
        for (;;) {
            if (high < HALF) { shift(0); low = (low << 1) & MASK; high = ((high << 1) | 1) & MASK; }
            else if (low >= HALF) { shift(1); low = ((low - HALF) << 1) & MASK; high = (((high - HALF) << 1) | 1) & MASK; }
            else if (low >= QUARTER && high < 3 * QUARTER) { ++pending; low = ((low - QUARTER) << 1) & MASK; high = (((high - QUARTER) << 1) | 1) & MASK; }
            else break;
        }
    }
    void finish() { ++pending; shift(low < QUARTER ? 0 : 1); if (nbits > 0) out.push_back((uint8_t)(cur_byte << (8 - nbits))); }
};

struct ArithDecoder {
    static constexpr uint64_t FULL = 1ULL << 32, HALF = 1ULL << 31, QUARTER = 1ULL << 30, MASK = FULL - 1;
    const uint8_t* data; size_t nbytes, bit_idx = 0;
    uint64_t low = 0, high = MASK, code = 0;

    ArithDecoder(const uint8_t* d, size_t n) : data(d), nbytes(n) {
        for (int i = 0; i < 32; ++i) code = ((code << 1) | read_bit()) & MASK;
    }
    inline uint64_t read_bit() {
        size_t byte_i = bit_idx >> 3;
        if (byte_i >= nbytes) { ++bit_idx; return 0; }
        uint64_t b = (data[byte_i] >> (7 - (bit_idx & 7))) & 1; ++bit_idx; return b;
    }
    inline int decode(const uint32_t* cdf, int V) {
        uint64_t total = cdf[V], rng = high - low + 1;
        uint64_t scaled = ((code - low + 1) * total - 1) / rng;
        int lo_i = 0, hi_i = V;
        while (lo_i + 1 < hi_i) { int mid = (lo_i + hi_i) >> 1; if (cdf[mid] <= scaled) lo_i = mid; else hi_i = mid; }
        int sym = lo_i;
        high = low + (rng * cdf[sym + 1]) / total - 1;
        low  = low + (rng * cdf[sym]) / total;
        for (;;) {
            if (high < HALF) { low = (low << 1) & MASK; high = ((high << 1) | 1) & MASK; code = ((code << 1) | read_bit()) & MASK; }
            else if (low >= HALF) { low = ((low - HALF) << 1) & MASK; high = (((high - HALF) << 1) | 1) & MASK; code = (((code - HALF) << 1) | read_bit()) & MASK; }
            else if (low >= QUARTER && high < 3 * QUARTER) { low = ((low - QUARTER) << 1) & MASK; high = (((high - QUARTER) << 1) | 1) & MASK; code = (((code - QUARTER) << 1) | read_bit()) & MASK; }
            else break;
        }
        return sym;
    }
};

static inline void probs_to_cdf(const float* p, uint32_t* cdf, int V = 256, uint32_t total = 65536) {
    uint32_t rem = total - (uint32_t)V, sum = 0, freqs[256];
    int best_i = 0; float best_p = -1.0f;
    for (int i = 0; i < V; ++i) {
        if (p[i] > best_p) { best_p = p[i]; best_i = i; }
        uint32_t f = 1U + (uint32_t)(p[i] * (float)rem);
        freqs[i] = f; sum += f;
    }
    if (sum < total) freqs[best_i] += (total - sum);
    else if (sum > total) {
        uint32_t diff = sum - total;
        if (freqs[best_i] > diff + 1) freqs[best_i] -= diff;
        else for (int i = 0; i < V && diff > 0; ++i) if (freqs[i] > 1) { uint32_t t = std::min(diff, freqs[i] - 1); freqs[i] -= t; diff -= t; }
    }
    cdf[0] = 0;
    for (int i = 0; i < V; ++i) cdf[i + 1] = cdf[i] + freqs[i];
}

// ============================================================================
// 20-BIT CMIX-V3 STATISTICAL ENGINE (EXACT D#33 MATCH FOR APPLES-TO-APPLES!)
// ============================================================================
struct CtxSlot {
    static constexpr int CAP = 14;
    uint32_t tag = 0; uint16_t total = 0; uint8_t n = 0;
    uint8_t syms[CAP]; uint16_t cnts[CAP];

    inline void reset(uint32_t new_tag) { tag = new_tag; total = 0; n = 0; }
    inline void add(uint8_t sym, uint16_t inc = 2, uint16_t cap_tot = 2048) {
        for (int i = 0; i < n; ++i) {
            if (syms[i] == sym) {
                cnts[i] += inc; total += inc;
                if (total > cap_tot) {
                    total = 0;
                    for (int j = 0; j < n; ++j) { cnts[j] = (uint16_t)((cnts[j] + 1) >> 1); total += cnts[j]; }
                }
                if (i > 0 && cnts[i] > cnts[i - 1]) { std::swap(syms[i], syms[i - 1]); std::swap(cnts[i], cnts[i - 1]); }
                return;
            }
        }
        if (n < CAP) { syms[n] = sym; cnts[n] = inc; total += inc; ++n; }
        else { int mi = CAP - 1; total = (uint16_t)(total - cnts[mi] + inc); syms[mi] = sym; cnts[mi] = inc; }
    }
};

struct CmixV3 {
    static constexpr int HBITS = 20;
    static constexpr uint32_t HMASK = (1U << HBITS) - 1;
    static constexpr int MBITS = 21;
    static constexpr uint32_t MMASK = (1U << MBITS) - 1;

    uint32_t ord0[256], ord0_tot = 256;
    uint16_t ord1[256][256], loc1[256][256];
    uint32_t ord1_tot[256], loc1_tot[256];
    std::vector<CtxSlot> ppm_tbl[6], word_tbl, pword_tbl, skip1_tbl, skip2_tbl, loc2_tbl;
    std::vector<uint8_t> hist;
    std::vector<int32_t> match4, match6, match9;
    uint64_t cur_word_h = 0x12345678ULL, prev_word_h = 0x87654321ULL;
    int word_len = 0;

    CmixV3() {
        for (int i = 0; i < 256; ++i) {
            ord0[i] = 1; ord1_tot[i] = 0; loc1_tot[i] = 0;
            for (int j = 0; j < 256; ++j) { ord1[i][j] = 0; loc1[i][j] = 0; }
        }
        for (int o = 0; o < 6; ++o) ppm_tbl[o].assign(1U << HBITS, CtxSlot{});
        word_tbl.assign(1U << HBITS, CtxSlot{});
        pword_tbl.assign(1U << HBITS, CtxSlot{});
        skip1_tbl.assign(1U << HBITS, CtxSlot{});
        skip2_tbl.assign(1U << HBITS, CtxSlot{});
        loc2_tbl.assign(1U << 18, CtxSlot{});
        match4.assign(1U << MBITS, -1);
        match6.assign(1U << MBITS, -1);
        match9.assign(1U << MBITS, -1);
        hist.reserve(8 * 1024 * 1024);
    }

    static inline uint64_t mix64(uint64_t x) {
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27; x *= 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }
    static inline uint64_t hash_ctx(const uint8_t* h, size_t n, int order) {
        uint64_t x = 0x9e3779b97f4a7c15ULL ^ (uint64_t)order * 0xbf58476d1ce4e5b9ULL;
        for (int i = 0; i < order; ++i) x ^= (uint64_t)h[n - 1 - i] + 0x9e3779b97f4a7c15ULL + (x << 6) + (x >> 2);
        return mix64(x);
    }
    static inline void blend_slot(const CtxSlot& sl, uint32_t tag, float alpha, float* p) {
        if (sl.tag == tag && sl.total > 0) {
            float esc = (alpha * (float)(sl.n + 1)) / ((float)sl.total + alpha * (float)(sl.n + 1));
            float scale = (1.0f - esc) / (float)sl.total;
            for (int i = 0; i < 256; ++i) p[i] *= esc;
            for (int i = 0; i < sl.n; ++i) p[sl.syms[i]] += scale * (float)sl.cnts[i];
        }
    }
    static inline void to_logprobs(float* p, float* lp) {
        float sp = 0.0f;
        for (int i = 0; i < 256; ++i) { if (p[i] < 1e-7f) p[i] = 1e-7f; sp += p[i]; }
        float inv = 1.0f / sp;
        for (int i = 0; i < 256; ++i) lp[i] = logf(p[i] * inv);
    }

    int predict(float* lp_ppm, float* lp_word, float* lp_match, float* lp_local) const {
        const size_t n = hist.size();
        float p_ppm[256], p_word[256], p_loc[256];
        float inv0 = 1.0f / (float)ord0_tot;
        for (int i = 0; i < 256; ++i) { float b0 = (float)ord0[i] * inv0; p_ppm[i] = b0; p_word[i] = b0; p_loc[i] = b0; }
        if (n >= 1) {
            uint8_t prev = hist[n - 1];
            uint32_t t1 = ord1_tot[prev];
            if (t1 > 0) {
                float esc = 10.0f / ((float)t1 + 10.0f), sc = (1.0f - esc) / (float)t1;
                const uint16_t* row = ord1[prev];
                for (int i = 0; i < 256; ++i) p_ppm[i] = esc * p_ppm[i] + sc * (float)row[i];
            }
            uint32_t tl = loc1_tot[prev];
            if (tl > 0) {
                float esc = 8.0f / ((float)tl + 8.0f), sc = (1.0f - esc) / (float)tl;
                const uint16_t* lrow = loc1[prev];
                for (int i = 0; i < 256; ++i) p_loc[i] = esc * p_loc[i] + sc * (float)lrow[i];
            }
        }
        if (n >= 2) {
            uint64_t hv = hash_ctx(hist.data(), n, 2);
            blend_slot(loc2_tbl[(uint32_t)(hv & ((1U << 18) - 1))], (uint32_t)(hv >> 32) | 1U, 0.85f, p_loc);
        }
        const float alpha_ord[6] = { 1.0f, 0.9f, 0.8f, 0.7f, 0.65f, 0.6f };
        for (int o = 0; o < 6; ++o) {
            int ord = o + 2; if ((int)n < ord) break;
            uint64_t hv = hash_ctx(hist.data(), n, ord);
            blend_slot(ppm_tbl[o][(uint32_t)(hv & HMASK)], (uint32_t)(hv >> 32) | 1U, alpha_ord[o], p_ppm);
        }
        if (n >= 2) {
            uint64_t hs1 = mix64((uint64_t)hist[n - 2] * 0x9e3779b97f4a7c15ULL ^ 0x1111ULL);
            blend_slot(skip1_tbl[(uint32_t)(hs1 & HMASK)], (uint32_t)(hs1 >> 32) | 1U, 1.0f, p_word);
        }
        if (n >= 3) {
            uint64_t hs2 = mix64(((uint64_t)hist[n - 3] << 8) | hist[n - 1] ^ 0x222222ULL);
            blend_slot(skip2_tbl[(uint32_t)(hs2 & HMASK)], (uint32_t)(hs2 >> 32) | 1U, 0.85f, p_word);
        }
        {
            uint64_t hw = mix64(cur_word_h ^ ((uint64_t)(n >= 1 ? hist[n - 1] : 0) << 56));
            blend_slot(word_tbl[(uint32_t)(hw & HMASK)], (uint32_t)(hw >> 32) | 1U, 0.75f, p_word);
            uint64_t hpw = mix64(prev_word_h ^ (cur_word_h * 0x9e3779b97f4a7c15ULL));
            blend_slot(pword_tbl[(uint32_t)(hpw & HMASK)], (uint32_t)(hpw >> 32) | 1U, 0.70f, p_word);
        }
        to_logprobs(p_ppm, lp_ppm); to_logprobs(p_word, lp_word); to_logprobs(p_loc, lp_local);

        int match_len = 0, match_pred = -1;
        auto check_pos = [&](int32_t p) {
            if (p < 0 || (size_t)p >= n) return;
            int len = 0, max_l = std::min(128, (int)p);
            while (len < max_l && hist[n - 1 - len] == hist[p - 1 - len]) ++len;
            if (len >= 3 && len > match_len) { match_len = len; match_pred = hist[p]; }
        };
        if (n >= 9) check_pos(match9[hash_ctx(hist.data(), n, 9) & MMASK]);
        if (n >= 6) check_pos(match6[hash_ctx(hist.data(), n, 6) & MMASK]);
        if (n >= 4) check_pos(match4[hash_ctx(hist.data(), n, 4) & MMASK]);

        if (match_len >= 3 && match_pred >= 0) {
            float d = (float)(match_len - 2);
            float conf = std::min(0.992f, 1.0f - 1.0f / (1.0f + 0.42f * d * d));
            float lp_hit = logf(conf), lp_other = logf((1.0f - conf) / 255.0f);
            for (int i = 0; i < 256; ++i) lp_match[i] = lp_other;
            lp_match[match_pred] = lp_hit;
        } else {
            float lp_u = logf(1.0f / 256.0f);
            for (int i = 0; i < 256; ++i) lp_match[i] = lp_u;
        }
        return match_len;
    }

    void update(uint8_t sym) {
        const size_t n = hist.size();
        ord0[sym] += 2; ord0_tot += 2;
        if (ord0_tot > 65536) { ord0_tot = 0; for (int i = 0; i < 256; ++i) { ord0[i] = (ord0[i] + 1) >> 1; ord0_tot += ord0[i]; } }
        if (n >= 1) {
            uint8_t prev = hist[n - 1];
            ord1[prev][sym] += 2; ord1_tot[prev] += 2;
            if (ord1_tot[prev] > 16384) { uint32_t t = 0; for (int i = 0; i < 256; ++i) { ord1[prev][i] >>= 1; t += ord1[prev][i]; } ord1_tot[prev] = t; }
            loc1[prev][sym] += 4; loc1_tot[prev] += 4;
            if (loc1_tot[prev] > 160) { uint32_t t = 0; for (int i = 0; i < 256; ++i) { loc1[prev][i] >>= 1; t += loc1[prev][i]; } loc1_tot[prev] = t; }
        }
        if (n >= 2) {
            uint64_t hv = hash_ctx(hist.data(), n, 2);
            CtxSlot& sl = loc2_tbl[(uint32_t)(hv & ((1U << 18) - 1))];
            uint32_t tag = (uint32_t)(hv >> 32) | 1U;
            if (sl.tag != tag) sl.reset(tag);
            sl.add(sym, 4, 160);
        }
        for (int o = 0; o < 6; ++o) {
            int ord = o + 2; if ((int)n < ord) break;
            uint64_t hv = hash_ctx(hist.data(), n, ord);
            CtxSlot& sl = ppm_tbl[o][(uint32_t)(hv & HMASK)];
            uint32_t tag = (uint32_t)(hv >> 32) | 1U;
            if (sl.tag != tag) sl.reset(tag);
            sl.add(sym);
        }
        if (n >= 2) {
            uint64_t hs1 = mix64((uint64_t)hist[n - 2] * 0x9e3779b97f4a7c15ULL ^ 0x1111ULL);
            CtxSlot& sl = skip1_tbl[(uint32_t)(hs1 & HMASK)]; uint32_t tag = (uint32_t)(hs1 >> 32) | 1U;
            if (sl.tag != tag) sl.reset(tag); sl.add(sym);
        }
        if (n >= 3) {
            uint64_t hs2 = mix64(((uint64_t)hist[n - 3] << 8) | hist[n - 1] ^ 0x222222ULL);
            CtxSlot& sl = skip2_tbl[(uint32_t)(hs2 & HMASK)]; uint32_t tag = (uint32_t)(hs2 >> 32) | 1U;
            if (sl.tag != tag) sl.reset(tag); sl.add(sym);
        }
        {
            uint64_t hw = mix64(cur_word_h ^ ((uint64_t)(n >= 1 ? hist[n - 1] : 0) << 56));
            CtxSlot& slw = word_tbl[(uint32_t)(hw & HMASK)]; uint32_t tw = (uint32_t)(hw >> 32) | 1U;
            if (slw.tag != tw) slw.reset(tw); slw.add(sym);
            uint64_t hpw = mix64(prev_word_h ^ (cur_word_h * 0x9e3779b97f4a7c15ULL));
            CtxSlot& slp = pword_tbl[(uint32_t)(hpw & HMASK)]; uint32_t tp = (uint32_t)(hpw >> 32) | 1U;
            if (slp.tag != tp) slp.reset(tp); slp.add(sym);
        }
        if (n >= 9) match9[hash_ctx(hist.data(), n, 9) & MMASK] = (int32_t)n;
        if (n >= 6) match6[hash_ctx(hist.data(), n, 6) & MMASK] = (int32_t)n;
        if (n >= 4) match4[hash_ctx(hist.data(), n, 4) & MMASK] = (int32_t)n;

        bool is_word_ch = (sym >= 'a' && sym <= 'z') || (sym >= 'A' && sym <= 'Z') || (sym >= '0' && sym <= '9');
        if (is_word_ch) {
            uint8_t lc = (sym >= 'A' && sym <= 'Z') ? (uint8_t)(sym + 32) : sym;
            cur_word_h = cur_word_h * 1315423911ULL ^ (uint64_t)lc; ++word_len;
        } else if (word_len > 0 || sym >= 0x80) {
            prev_word_h = (word_len > 0) ? cur_word_h : (0x55555555ULL ^ sym);
            cur_word_h = 0x12345678ULL ^ (uint64_t)sym; word_len = 0;
        }
        hist.push_back(sym);
    }
};

struct OnlineMixerV2 {
    static constexpr int N_CTX = 32, N_EXP = 5;
    float w[N_CTX][N_EXP];
    bool has_neural;
    explicit OnlineMixerV2(bool neural_on) : has_neural(neural_on) {
        for (int c = 0; c < N_CTX; ++c) {
            int mb = c & 3;
            w[c][0] = 0.65f; w[c][1] = 0.25f;
            w[c][2] = (mb == 0) ? 0.0f : (mb == 1 ? 0.30f : (mb == 2 ? 0.60f : 0.85f));
            w[c][3] = 0.20f; w[c][4] = neural_on ? 0.65f : 0.0f;
        }
    }
    static inline int get_ctx(int match_len, uint8_t prev) {
        int mb = (match_len < 3) ? 0 : (match_len < 6 ? 1 : (match_len < 11 ? 2 : 3));
        int pb = (prev >= 0xF6 && prev <= 0xFD) ? 7 : (prev >= 0x80 ? 6 : ((prev == ' ' || prev == '\n') ? 5 :
                 ((prev == '<' || prev == '>' || prev == '/') ? 4 : ((prev == '[' || prev == ']' || prev == '{' || prev == '}') ? 3 :
                 ((prev >= '0' && prev <= '9') ? 2 : ((prev >= 'A' && prev <= 'Z') ? 1 : 0))))));
        return (pb << 2) | mb;
    }
    inline void mix(int ctx, const float* e0, const float* e1, const float* e2, const float* e3, const float* e4, float* p_out) const {
        float w0 = w[ctx][0], w1 = w[ctx][1], w2 = w[ctx][2], w3 = w[ctx][3], w4 = has_neural ? w[ctx][4] : 0.0f;
        float logits[256], mx = -1e30f;
        for (int i = 0; i < 256; ++i) {
            float v = w0 * e0[i] + w1 * e1[i] + w2 * e2[i] + w3 * e3[i] + (has_neural ? w4 * e4[i] : 0.0f);
            logits[i] = v; if (v > mx) mx = v;
        }
        float sum = 0.0f;
        for (int i = 0; i < 256; ++i) { p_out[i] = expf(logits[i] - mx); sum += p_out[i]; }
        float inv = 1.0f / sum;
        for (int i = 0; i < 256; ++i) p_out[i] *= inv;
    }
    inline void update(int ctx, uint8_t sym, const float* p, const float* e0, const float* e1, const float* e2, const float* e3, const float* e4) {
        float m0 = 0, m1 = 0, m2 = 0, m3 = 0, m4 = 0;
        for (int i = 0; i < 256; ++i) {
            float pi = p[i]; m0 += pi * e0[i]; m1 += pi * e1[i]; m2 += pi * e2[i]; m3 += pi * e3[i];
            if (has_neural) m4 += pi * e4[i];
        }
        const float lr = 0.025f;
        w[ctx][0] = std::clamp(w[ctx][0] - lr * (m0 - e0[sym]), 0.0f, 2.0f);
        w[ctx][1] = std::clamp(w[ctx][1] - lr * (m1 - e1[sym]), 0.0f, 2.0f);
        if ((ctx & 3) > 0) w[ctx][2] = std::clamp(w[ctx][2] - lr * (m2 - e2[sym]), 0.0f, 2.0f);
        w[ctx][3] = std::clamp(w[ctx][3] - lr * (m3 - e3[sym]), 0.0f, 2.0f);
        if (has_neural) w[ctx][4] = std::clamp(w[ctx][4] - lr * (m4 - e4[sym]), 0.0f, 2.0f);
    }
};

// ============================================================================
// BITNET-⊙ DUAL ARM64 NEON ENGINE:
//   (1) TL1    — True Zero-Multiplier 32-Row Tiled vqtbl1q_s8 LUT + vaddw_s8
//   (2) SDOT2B — 64-Weight Block-Interleaved 2-Bit Unpack + vdotq_s32
// ============================================================================
static inline int pad4(int n)  { return (n + 3) & ~3; }
static inline int pad16(int n) { return (n + 15) & ~15; }
static inline int pad32(int n) { return (n + 31) & ~31; }
static inline int pad64(int n) { return (n + 63) & ~63; }

static void read_exact(FILE* f, void* dst, size_t nbytes) {
    if (fread(dst, 1, nbytes, f) != nbytes) { fprintf(stderr, "Unexpected EOF\n"); exit(1); }
}

static inline uint8_t enc2(int8_t w) { return (w > 0) ? 1U : ((w < 0) ? 2U : 0U); }
static inline uint8_t enc_pair(int8_t w0, int8_t w1) {
    return (uint8_t)((w0 + 1) * 3 + (w1 + 1)); // 0..8
}

struct BitLinearDual {
    int in_f, out_f;
    int in_pad64;                // padded for SDOT2B (multiple of 64)
    int in_pad4, out_pad32, nq;  // padded for TL1 (K%4==0, M%32==0, nq = K/4)
    float gamma;
    std::vector<uint8_t> sdot_packed; // [out_f * (in_pad64 / 4)] — 64-wt block-interleaved!
    std::vector<uint8_t> tl1_packed;  // [(out_pad32 / 16) * nq * 16] — 16-row tiled nibble LUT!
    std::vector<float> bias;
};

static BitLinearDual load_bitlinear_dual(FILE* f, int in_f, int out_f, bool has_bias, bool use_tl1) {
    BitLinearDual m;
    m.in_f = in_f; m.out_f = out_f;
    m.in_pad64 = pad64(in_f);
    m.in_pad4  = pad4(in_f);
    m.out_pad32 = pad32(out_f);
    m.nq = m.in_pad4 / 4;
    read_exact(f, &m.gamma, sizeof(float));

    std::vector<int8_t> raw((size_t)out_f * in_f);
    read_exact(f, raw.data(), raw.size());
    if (has_bias) {
        m.bias.resize(out_f);
        read_exact(f, m.bias.data(), (size_t)out_f * sizeof(float));
    }

    if (use_tl1) {
        int n_tiles = m.out_pad32 / 16;
        m.tl1_packed.assign((size_t)n_tiles * m.nq * 16, 0x44); // 0x44 = (0,0) in both nibbles
        auto get_w = [&](int r, int c) -> int8_t {
            if (r >= out_f || c >= in_f) return 0;
            int8_t v = raw[(size_t)r * in_f + c];
            return (v > 0) ? 1 : ((v < 0) ? -1 : 0);
        };
        for (int t = 0; t < n_tiles; ++t) {
            int r0 = t * 16;
            for (int q = 0; q < m.nq; ++q) {
                int c0 = q * 4;
                uint8_t* dst = m.tl1_packed.data() + ((size_t)t * m.nq + q) * 16;
                for (int j = 0; j < 16; ++j) {
                    uint8_t lo = enc_pair(get_w(r0 + j, c0 + 0), get_w(r0 + j, c0 + 1));
                    uint8_t hi = enc_pair(get_w(r0 + j, c0 + 2), get_w(r0 + j, c0 + 3));
                    dst[j] = (uint8_t)(lo | (hi << 4));
                }
            }
        }
    } else {
        int stride_bytes = m.in_pad64 / 4;
        m.sdot_packed.assign((size_t)out_f * stride_bytes, 0);
        auto get_w = [&](int r, int c) -> int8_t { return (c < in_f) ? raw[(size_t)r * in_f + c] : 0; };
        int n_blocks = m.in_pad64 / 64;
        for (int r = 0; r < out_f; ++r) {
            uint8_t* dst_row = m.sdot_packed.data() + (size_t)r * stride_bytes;
            for (int b = 0; b < n_blocks; ++b) {
                int c0 = b * 64;
                uint8_t* dst = dst_row + b * 16;
                for (int j = 0; j < 16; ++j) {
                    uint8_t e0 = enc2(get_w(r, c0 +  0 + j));
                    uint8_t e1 = enc2(get_w(r, c0 + 16 + j));
                    uint8_t e2 = enc2(get_w(r, c0 + 32 + j));
                    uint8_t e3 = enc2(get_w(r, c0 + 48 + j));
                    dst[j] = (uint8_t)(e0 | (e1 << 2) | (e2 << 4) | (e3 << 6));
                }
            }
        }
    }
    return m;
}

// Quantize float vector to INT8 [-qmax, +qmax] (qmax=127 for SDOT2B, qmax=63 for TL1)
static inline float quantize_act_neon(const float* __restrict x, int n, int n_pad, int8_t* __restrict xq, float qmax) {
    float32x4_t vmax = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + i)));
    float amax = vmaxvq_f32(vmax);
    for (; i < n; ++i) amax = std::max(amax, fabsf(x[i]));
    float sc = (amax > 1e-8f) ? (amax / qmax) : 1.0f;
    float32x4_t vinv = vdupq_n_f32(1.0f / sc);
    int iqmax = (int)qmax;
    i = 0;
    if (iqmax == 127) {
        for (; i + 16 <= n; i += 16) {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i), vinv));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 8), vinv));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv));
            vst1q_s8(xq + i, vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))),
                                         vqmovn_s16(vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3)))));
        }
    }
    float inv = 1.0f / sc;
    for (; i < n; ++i) xq[i] = (int8_t)std::clamp((int)lrintf(x[i] * inv), -iqmax, iqmax);
    for (; i < n_pad; ++i) xq[i] = 0;
    return sc;
}

// Build TL1 activation LUTs ONCE per input vector (amortized across qkv/u1/u2/g and all output rows!)
static inline void build_tl1_luts(const int8_t* __restrict xq, int k_pad4, int8x16_t* __restrict luts) {
    int npairs = k_pad4 >> 1;
    for (int p = 0; p < npairs; ++p) {
        int8_t a = xq[2 * p], b = xq[2 * p + 1];
        int8_t tab[16] = {
            (int8_t)(-a - b), (int8_t)(-a), (int8_t)(-a + b),
            (int8_t)(-b),     (int8_t)(0),  (int8_t)(b),
            (int8_t)(a - b),  (int8_t)(a),  (int8_t)(a + b),
            0, 0, 0, 0, 0, 0, 0
        };
        luts[p] = vld1q_s8(tab);
    }
}

// KERNEL 1: TRUE ZERO-MULTIPLIER TL1 (32-Row Tiled vqtbl1q_s8 + vaddw_s8!)
static inline void gemv_tl1_neon(
    const BitLinearDual& m, const int8x16_t* __restrict luts, float xsc, float* __restrict y
) {
    const int nq = m.nq;
    const int n_tiles = m.out_pad32 / 16;
    const int M = m.out_f;
    const uint8_t* W = m.tl1_packed.data();
    const float sc = m.gamma * xsc;
    const float32x4_t vsc = vdupq_n_f32(sc);
    const float* bi = m.bias.empty() ? nullptr : m.bias.data();
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);

    for (int t = 0; t < n_tiles; t += 2) {
        const uint8_t* wa = W + (size_t)t * nq * 16;
        const uint8_t* wb = wa + (size_t)nq * 16;
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
        int32x4_t b0 = vdupq_n_s32(0), b1 = vdupq_n_s32(0), b2 = vdupq_n_s32(0), b3 = vdupq_n_s32(0);

        for (int q0 = 0; q0 < nq; q0 += 64) {
            int q1 = std::min(q0 + 64, nq);
            int16x8_t sa_lo = vdupq_n_s16(0), sa_hi = vdupq_n_s16(0);
            int16x8_t sb_lo = vdupq_n_s16(0), sb_hi = vdupq_n_s16(0);
            for (int q = q0; q < q1; ++q) {
                int8x16_t L0 = luts[2 * q];
                int8x16_t L1 = luts[2 * q + 1];
                uint8x16_t pa = vld1q_u8(wa + q * 16);
                uint8x16_t pb = vld1q_u8(wb + q * 16);
                int8x16_t va0 = vqtbl1q_s8(L0, vandq_u8(pa, mask0f));
                int8x16_t va1 = vqtbl1q_s8(L1, vshrq_n_u8(pa, 4));
                int8x16_t vb0 = vqtbl1q_s8(L0, vandq_u8(pb, mask0f));
                int8x16_t vb1 = vqtbl1q_s8(L1, vshrq_n_u8(pb, 4));
                sa_lo = vaddw_s8(sa_lo, vget_low_s8(va0));
                sa_hi = vaddw_high_s8(sa_hi, va0);
                sa_lo = vaddw_s8(sa_lo, vget_low_s8(va1));
                sa_hi = vaddw_high_s8(sa_hi, va1);
                sb_lo = vaddw_s8(sb_lo, vget_low_s8(vb0));
                sb_hi = vaddw_high_s8(sb_hi, vb0);
                sb_lo = vaddw_s8(sb_lo, vget_low_s8(vb1));
                sb_hi = vaddw_high_s8(sb_hi, vb1);
            }
            a0 = vaddw_s16(a0, vget_low_s16(sa_lo));  a1 = vaddw_high_s16(a1, sa_lo);
            a2 = vaddw_s16(a2, vget_low_s16(sa_hi));  a3 = vaddw_high_s16(a3, sa_hi);
            b0 = vaddw_s16(b0, vget_low_s16(sb_lo));  b1 = vaddw_high_s16(b1, sb_lo);
            b2 = vaddw_s16(b2, vget_low_s16(sb_hi));  b3 = vaddw_high_s16(b3, sb_hi);
        }

        float tmp[32];
        vst1q_f32(tmp +  0, vmulq_f32(vcvtq_f32_s32(a0), vsc));
        vst1q_f32(tmp +  4, vmulq_f32(vcvtq_f32_s32(a1), vsc));
        vst1q_f32(tmp +  8, vmulq_f32(vcvtq_f32_s32(a2), vsc));
        vst1q_f32(tmp + 12, vmulq_f32(vcvtq_f32_s32(a3), vsc));
        vst1q_f32(tmp + 16, vmulq_f32(vcvtq_f32_s32(b0), vsc));
        vst1q_f32(tmp + 20, vmulq_f32(vcvtq_f32_s32(b1), vsc));
        vst1q_f32(tmp + 24, vmulq_f32(vcvtq_f32_s32(b2), vsc));
        vst1q_f32(tmp + 28, vmulq_f32(vcvtq_f32_s32(b3), vsc));
        int r0 = t * 16;
        int n_copy = std::min(32, M - r0);
        if (bi) {
            for (int j = 0; j < n_copy; ++j) y[r0 + j] = tmp[j] + bi[r0 + j];
        } else {
            memcpy(y + r0, tmp, (size_t)n_copy * sizeof(float));
        }
    }
}

// KERNEL 2: 64-WEIGHT BLOCK-INTERLEAVED 2-BIT UNPACK + NEON SDOT (4-Row Unrolled!)
static inline void gemv_sdot2b_neon(
    const BitLinearDual& m, const int8_t* __restrict xq, float xsc, float* __restrict y
) {
    const int K = m.in_pad64;
    const int KB = K >> 2;
    const int M = m.out_f;
    const uint8_t* W = m.sdot_packed.data();
    const float sc = m.gamma * xsc;
    const float* bi = m.bias.empty() ? nullptr : m.bias.data();

    static const int8_t lut_arr[16] = {0, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    const int8x16_t lut = vld1q_s8(lut_arr);
    const uint8x16_t mask3 = vdupq_n_u8(3);

    int r = 0;
    for (; r + 4 <= M; r += 4) {
        const uint8_t *w0 = W + (size_t)r * KB, *w1 = w0 + KB, *w2 = w1 + KB, *w3 = w2 + KB;
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
        for (int c = 0; c < K; c += 64) {
            int cb = c >> 2;
            int8x16_t vx0 = vld1q_s8(xq + c), vx1 = vld1q_s8(xq + c + 16);
            int8x16_t vx2 = vld1q_s8(xq + c + 32), vx3 = vld1q_s8(xq + c + 48);

            uint8x16_t p0 = vld1q_u8(w0 + cb);
            a0 = vdotq_s32(a0, vqtbl1q_s8(lut, vandq_u8(p0, mask3)), vx0);
            a0 = vdotq_s32(a0, vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8(p0, 2), mask3)), vx1);
            a0 = vdotq_s32(a0, vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8(p0, 4), mask3)), vx2);
            a0 = vdotq_s32(a0, vqtbl1q_s8(lut, vshrq_n_u8(p0, 6)), vx3);

            uint8x16_t p1 = vld1q_u8(w1 + cb);
            a1 = vdotq_s32(a1, vqtbl1q_s8(lut, vandq_u8(p1, mask3)), vx0);
            a1 = vdotq_s32(a1, vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8(p1, 2), mask3)), vx1);
            a1 = vdotq_s32(a1, vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8(p1, 4), mask3)), vx2);
            a1 = vdotq_s32(a1, vqtbl1q_s8(lut, vshrq_n_u8(p1, 6)), vx3);

            uint8x16_t p2 = vld1q_u8(w2 + cb);
            a2 = vdotq_s32(a2, vqtbl1q_s8(lut, vandq_u8(p2, mask3)), vx0);
            a2 = vdotq_s32(a2, vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8(p2, 2), mask3)), vx1);
            a2 = vdotq_s32(a2, vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8(p2, 4), mask3)), vx2);
            a2 = vdotq_s32(a2, vqtbl1q_s8(lut, vshrq_n_u8(p2, 6)), vx3);

            uint8x16_t p3 = vld1q_u8(w3 + cb);
            a3 = vdotq_s32(a3, vqtbl1q_s8(lut, vandq_u8(p3, mask3)), vx0);
            a3 = vdotq_s32(a3, vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8(p3, 2), mask3)), vx1);
            a3 = vdotq_s32(a3, vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8(p3, 4), mask3)), vx2);
            a3 = vdotq_s32(a3, vqtbl1q_s8(lut, vshrq_n_u8(p3, 6)), vx3);
        }
        float s0 = (float)vaddvq_s32(a0) * sc, s1 = (float)vaddvq_s32(a1) * sc;
        float s2 = (float)vaddvq_s32(a2) * sc, s3 = (float)vaddvq_s32(a3) * sc;
        if (bi) { s0 += bi[r]; s1 += bi[r + 1]; s2 += bi[r + 2]; s3 += bi[r + 3]; }
        y[r] = s0; y[r + 1] = s1; y[r + 2] = s2; y[r + 3] = s3;
    }
    for (; r < M; ++r) {
        const uint8_t* w0 = W + (size_t)r * KB;
        int32x4_t a0 = vdupq_n_s32(0);
        for (int c = 0; c < K; c += 64) {
            uint8x16_t p0 = vld1q_u8(w0 + (c >> 2));
            a0 = vdotq_s32(a0, vqtbl1q_s8(lut, vandq_u8(p0, mask3)), vld1q_s8(xq + c));
            a0 = vdotq_s32(a0, vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8(p0, 2), mask3)), vld1q_s8(xq + c + 16));
            a0 = vdotq_s32(a0, vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8(p0, 4), mask3)), vld1q_s8(xq + c + 32));
            a0 = vdotq_s32(a0, vqtbl1q_s8(lut, vshrq_n_u8(p0, 6)), vld1q_s8(xq + c + 48));
        }
        float val = (float)vaddvq_s32(a0) * sc;
        if (bi) val += bi[r];
        y[r] = val;
    }
}

struct HeadINT8 {
    int in_f, in_pad, out_f;
    std::vector<int8_t> wq;
    std::vector<float> scale;
};
static inline void gemv_head_int8(const HeadINT8& m, const int8_t* __restrict xq, float xsc, float* __restrict y) {
    const int K = m.in_pad, M = m.out_f;
    const int8_t* W = m.wq.data(); const float* sc = m.scale.data();
    int r = 0;
    for (; r + 4 <= M; r += 4) {
        const int8_t *w0 = W + (size_t)r * K, *w1 = w0 + K, *w2 = w1 + K, *w3 = w2 + K;
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
        for (int c = 0; c < K; c += 16) {
            int8x16_t vx = vld1q_s8(xq + c);
            a0 = vdotq_s32(a0, vld1q_s8(w0 + c), vx); a1 = vdotq_s32(a1, vld1q_s8(w1 + c), vx);
            a2 = vdotq_s32(a2, vld1q_s8(w2 + c), vx); a3 = vdotq_s32(a3, vld1q_s8(w3 + c), vx);
        }
        y[r] = (float)vaddvq_s32(a0) * (sc[r] * xsc); y[r+1] = (float)vaddvq_s32(a1) * (sc[r+1] * xsc);
        y[r+2] = (float)vaddvq_s32(a2) * (sc[r+2] * xsc); y[r+3] = (float)vaddvq_s32(a3) * (sc[r+3] * xsc);
    }
    for (; r < M; ++r) {
        const int8_t* w0 = W + (size_t)r * K; int32x4_t a0 = vdupq_n_s32(0);
        for (int c = 0; c < K; c += 16) a0 = vdotq_s32(a0, vld1q_s8(w0 + c), vld1q_s8(xq + c));
        y[r] = (float)vaddvq_s32(a0) * (sc[r] * xsc);
    }
}

static inline void rmsnorm_neon(const float* x, const float* w, float* out, int d) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int i = 0; i < d; i += 4) { float32x4_t v = vld1q_f32(x + i); acc = vfmaq_f32(acc, v, v); }
    float32x4_t vinv = vdupq_n_f32(1.0f / sqrtf(vaddvq_f32(acc) / (float)d + 1e-6f));
    for (int i = 0; i < d; i += 4) vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i)));
}
static inline void l2_norm16(float* v) {
    float32x4_t a = vdupq_n_f32(0.0f);
    for (int i = 0; i < 16; i += 4) { float32x4_t u = vld1q_f32(v + i); a = vfmaq_f32(a, u, u); }
    float s = sqrtf(vaddvq_f32(a)); float32x4_t inv = vdupq_n_f32(1.0f / (s > 1e-6f ? s : 1e-6f));
    for (int i = 0; i < 16; i += 4) vst1q_f32(v + i, vmulq_f32(vld1q_f32(v + i), inv));
}
static inline void cartan_so16_head(
    float* __restrict S, const float* __restrict q, const float* __restrict k,
    const float* __restrict v, const float* __restrict g, const float* __restrict u1,
    const float* __restrict u2, float* __restrict y
) {
    float32x4_t vg0 = vld1q_f32(g), vg1 = vld1q_f32(g+4), vg2 = vld1q_f32(g+8), vg3 = vld1q_f32(g+12);
    float32x4_t u10 = vld1q_f32(u1), u11 = vld1q_f32(u1+4), u12 = vld1q_f32(u1+8), u13 = vld1q_f32(u1+12);
    float32x4_t u20 = vld1q_f32(u2), u21 = vld1q_f32(u2+4), u22 = vld1q_f32(u2+8), u23 = vld1q_f32(u2+12);
    float32x4_t vv0 = vld1q_f32(v), vv1 = vld1q_f32(v+4), vv2 = vld1q_f32(v+8), vv3 = vld1q_f32(v+12);
    float32x4_t vy0 = vdupq_n_f32(0.0f), vy1 = vdupq_n_f32(0.0f), vy2 = vdupq_n_f32(0.0f), vy3 = vdupq_n_f32(0.0f);
    for (int i = 0; i < 16; ++i) {
        float* row = S + i * 16;
        float32x4_t r0 = vmulq_f32(vld1q_f32(row), vg0), r1 = vmulq_f32(vld1q_f32(row+4), vg1);
        float32x4_t r2 = vmulq_f32(vld1q_f32(row+8), vg2), r3 = vmulq_f32(vld1q_f32(row+12), vg3);
        float32x4_t c1 = vdupq_n_f32(-2.0f * vaddvq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(r0, u10), r1, u11), r2, u12), r3, u13)));
        r0 = vfmaq_f32(r0, c1, u10); r1 = vfmaq_f32(r1, c1, u11); r2 = vfmaq_f32(r2, c1, u12); r3 = vfmaq_f32(r3, c1, u13);
        float32x4_t c2 = vdupq_n_f32(-2.0f * vaddvq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(r0, u20), r1, u21), r2, u22), r3, u23)));
        r0 = vfmaq_f32(r0, c2, u20); r1 = vfmaq_f32(r1, c2, u21); r2 = vfmaq_f32(r2, c2, u22); r3 = vfmaq_f32(r3, c2, u23);
        float32x4_t vk = vdupq_n_f32(k[i]);
        r0 = vfmaq_f32(r0, vk, vv0); r1 = vfmaq_f32(r1, vk, vv1); r2 = vfmaq_f32(r2, vk, vv2); r3 = vfmaq_f32(r3, vk, vv3);
        vst1q_f32(row, r0); vst1q_f32(row+4, r1); vst1q_f32(row+8, r2); vst1q_f32(row+12, r3);
        float32x4_t vq = vdupq_n_f32(q[i]);
        vy0 = vfmaq_f32(vy0, vq, r0); vy1 = vfmaq_f32(vy1, vq, r1); vy2 = vfmaq_f32(vy2, vq, r2); vy3 = vfmaq_f32(vy3, vq, r3);
    }
    vst1q_f32(y, vy0); vst1q_f32(y+4, vy1); vst1q_f32(y+8, vy2); vst1q_f32(y+12, vy3);
}

struct BitBlockDual {
    std::vector<float> n1, n2;
    BitLinearDual qkv, u1_p, u2_p, g_p, out_p, wu, wv, wo;
};

struct BitNetOdotEngine {
    int vocab, d, L, nh, k, ds, hd;
    int d_pad, ds_pad, hd_pad, d_pad64, ds_pad64, hd_pad64;
    bool use_tl1 = true, online_fw = false, has_last = false;
    size_t packed_block_bytes = 0;

    std::vector<float> tok, nf, states, x, xn, last_xn, tmp_d, qkv_buf, u1_buf, u2_buf, g_buf, y_buf, u_buf, v_buf, logits, last_probs;
    std::vector<int8_t> xq_d, xq_ds, xq_hd;
    std::vector<int8x16_t> luts_d, luts_ds, luts_hd;
    std::vector<float> dW_head, db_head;
    HeadINT8 head;
    std::vector<BitBlockDual> blocks;

    void load(const std::string& path, bool enable_online_fw, bool tl1_mode) {
        online_fw = enable_online_fw;
        use_tl1 = tl1_mode;
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) { fprintf(stderr, "Cannot open %s\n", path.c_str()); exit(1); }
        int32_t hdr[6]; read_exact(f, hdr, sizeof(hdr));
        vocab = hdr[0]; d = hdr[1]; L = hdr[2]; nh = hdr[3]; k = hdr[4]; hd = hdr[5];
        ds = nh * k;
        d_pad = pad16(d); ds_pad = pad16(ds); hd_pad = pad16(hd);
        d_pad64 = pad64(d); ds_pad64 = pad64(ds); hd_pad64 = pad64(hd);

        tok.resize((size_t)vocab * d);
        read_exact(f, tok.data(), tok.size() * sizeof(float));

        head.in_f = d; head.in_pad = d_pad; head.out_f = vocab;
        head.wq.assign((size_t)vocab * d_pad, 0); head.scale.resize(vocab);
        for (int r = 0; r < vocab; ++r) {
            const float* row = tok.data() + (size_t)r * d;
            float amax = 0.0f; for (int c = 0; c < d; ++c) amax = std::max(amax, fabsf(row[c]));
            float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f; float inv = 1.0f / sc; head.scale[r] = sc;
            for (int c = 0; c < d; ++c) head.wq[(size_t)r * d_pad + c] = (int8_t)std::clamp((int)lrintf(row[c] * inv), -127, 127);
        }

        packed_block_bytes = 0;
        blocks.resize(L);
        for (int li = 0; li < L; ++li) {
            auto& b = blocks[li];
            b.n1.resize(d); read_exact(f, b.n1.data(), d * sizeof(float));
            b.qkv   = load_bitlinear_dual(f, d, 3 * ds, false, use_tl1);
            b.u1_p  = load_bitlinear_dual(f, d, ds, false, use_tl1);
            b.u2_p  = load_bitlinear_dual(f, d, ds, false, use_tl1);
            b.g_p   = load_bitlinear_dual(f, d, ds, true, use_tl1);
            b.out_p = load_bitlinear_dual(f, ds, d, false, use_tl1);
            b.n2.resize(d); read_exact(f, b.n2.data(), d * sizeof(float));
            b.wu    = load_bitlinear_dual(f, d, hd, false, use_tl1);
            b.wv    = load_bitlinear_dual(f, d, hd, false, use_tl1);
            b.wo    = load_bitlinear_dual(f, hd, d, false, use_tl1);
            auto sz = [&](const BitLinearDual& bl) { return use_tl1 ? bl.tl1_packed.size() : bl.sdot_packed.size(); };
            packed_block_bytes += sz(b.qkv) + sz(b.u1_p) + sz(b.u2_p) + sz(b.g_p) + sz(b.out_p) + sz(b.wu) + sz(b.wv) + sz(b.wo);
        }
        nf.resize(d); read_exact(f, nf.data(), d * sizeof(float));
        fclose(f);

        states.assign((size_t)L * nh * 256, 0.0f);
        x.assign(d_pad64, 0.0f); xn.assign(d_pad64, 0.0f); last_xn.assign(d_pad, 0.0f); tmp_d.assign(d_pad64, 0.0f);
        qkv_buf.resize(3 * ds + 32); u1_buf.resize(ds + 32); u2_buf.resize(ds + 32); g_buf.resize(ds + 32);
        y_buf.assign(ds_pad64, 0.0f); u_buf.assign(hd_pad64, 0.0f); v_buf.assign(hd_pad64, 0.0f);
        logits.assign(vocab, 0.0f); last_probs.assign(vocab, 1.0f / vocab);
        xq_d.assign(d_pad64, 0); xq_ds.assign(ds_pad64, 0); xq_hd.assign(hd_pad64, 0);
        luts_d.resize(pad4(d) / 2); luts_ds.resize(pad4(ds) / 2); luts_hd.resize(pad4(hd) / 2);
        dW_head.assign((size_t)vocab * d_pad, 0.0f); db_head.assign(vocab, 0.0f);
    }

    void adapt_fast_weights(uint8_t sym) {
        if (!online_fw || !has_last) return;
        float32x4_t n2v = vdupq_n_f32(0.0f);
        for (int c = 0; c < d_pad; c += 4) { float32x4_t u = vld1q_f32(last_xn.data() + c); n2v = vfmaq_f32(n2v, u, u); }
        float lr_w = 0.22f / (vaddvq_f32(n2v) + 16.0f), lr_b = 0.03f, decay = 0.9992f;
        float32x4_t vdec = vdupq_n_f32(decay);
        for (int v = 0; v < 256; ++v) {
            float err = last_probs[v] - (v == (int)sym ? 1.0f : 0.0f);
            if (fabsf(err) < 0.0025f) { db_head[v] *= decay; continue; }
            db_head[v] = db_head[v] * decay - lr_b * err;
            float* row = dW_head.data() + (size_t)v * d_pad;
            float32x4_t vstep = vdupq_n_f32(-lr_w * err);
            for (int c = 0; c < d_pad; c += 4) {
                float32x4_t wv = vmulq_f32(vld1q_f32(row + c), vdec);
                vst1q_f32(row + c, vfmaq_f32(wv, vstep, vld1q_f32(last_xn.data() + c)));
            }
        }
    }

    void step_logits(int tok_id) {
        memcpy(x.data(), tok.data() + (size_t)tok_id * d, d * sizeof(float));
        for (int li = 0; li < L; ++li) {
            const auto& b = blocks[li];
            rmsnorm_neon(x.data(), b.n1.data(), xn.data(), d);
            if (use_tl1) {
                float xsc = quantize_act_neon(xn.data(), d, pad4(d), xq_d.data(), 63.0f);
                build_tl1_luts(xq_d.data(), pad4(d), luts_d.data());
                gemv_tl1_neon(b.qkv,  luts_d.data(), xsc, qkv_buf.data());
                gemv_tl1_neon(b.u1_p, luts_d.data(), xsc, u1_buf.data());
                gemv_tl1_neon(b.u2_p, luts_d.data(), xsc, u2_buf.data());
                gemv_tl1_neon(b.g_p,  luts_d.data(), xsc, g_buf.data());
            } else {
                float xsc = quantize_act_neon(xn.data(), d, d_pad64, xq_d.data(), 127.0f);
                gemv_sdot2b_neon(b.qkv,  xq_d.data(), xsc, qkv_buf.data());
                gemv_sdot2b_neon(b.u1_p, xq_d.data(), xsc, u1_buf.data());
                gemv_sdot2b_neon(b.u2_p, xq_d.data(), xsc, u2_buf.data());
                gemv_sdot2b_neon(b.g_p,  xq_d.data(), xsc, g_buf.data());
            }
            for (int i = 0; i < ds; ++i) g_buf[i] = 1.0f / (1.0f + expf(-g_buf[i]));
            float* S_l = states.data() + (size_t)li * nh * 256;
            for (int h = 0; h < nh; ++h) {
                float *kh = qkv_buf.data() + ds + h * 16, *u1h = u1_buf.data() + h * 16, *u2h = u2_buf.data() + h * 16;
                l2_norm16(kh); l2_norm16(u1h); l2_norm16(u2h);
                cartan_so16_head(S_l + h * 256, qkv_buf.data() + h * 16, kh, qkv_buf.data() + 2 * ds + h * 16, g_buf.data() + h * 16, u1h, u2h, y_buf.data() + h * 16);
            }
            if (use_tl1) {
                float ysc = quantize_act_neon(y_buf.data(), ds, pad4(ds), xq_ds.data(), 63.0f);
                build_tl1_luts(xq_ds.data(), pad4(ds), luts_ds.data());
                gemv_tl1_neon(b.out_p, luts_ds.data(), ysc, tmp_d.data());
            } else {
                float ysc = quantize_act_neon(y_buf.data(), ds, ds_pad64, xq_ds.data(), 127.0f);
                gemv_sdot2b_neon(b.out_p, xq_ds.data(), ysc, tmp_d.data());
            }
            for (int i = 0; i < d; i += 4) vst1q_f32(x.data() + i, vaddq_f32(vld1q_f32(x.data() + i), vld1q_f32(tmp_d.data() + i)));

            rmsnorm_neon(x.data(), b.n2.data(), xn.data(), d);
            if (use_tl1) {
                float xsc = quantize_act_neon(xn.data(), d, pad4(d), xq_d.data(), 63.0f);
                build_tl1_luts(xq_d.data(), pad4(d), luts_d.data());
                gemv_tl1_neon(b.wu, luts_d.data(), xsc, u_buf.data());
                gemv_tl1_neon(b.wv, luts_d.data(), xsc, v_buf.data());
            } else {
                float xsc = quantize_act_neon(xn.data(), d, d_pad64, xq_d.data(), 127.0f);
                gemv_sdot2b_neon(b.wu, xq_d.data(), xsc, u_buf.data());
                gemv_sdot2b_neon(b.wv, xq_d.data(), xsc, v_buf.data());
            }
            for (int i = 0; i < hd_pad; i += 4) vst1q_f32(u_buf.data() + i, vmulq_f32(vld1q_f32(u_buf.data() + i), vld1q_f32(v_buf.data() + i)));
            for (int i = hd; i < hd_pad64; ++i) u_buf[i] = 0.0f;
            if (use_tl1) {
                float usc = quantize_act_neon(u_buf.data(), hd, pad4(hd), xq_hd.data(), 63.0f);
                build_tl1_luts(xq_hd.data(), pad4(hd), luts_hd.data());
                gemv_tl1_neon(b.wo, luts_hd.data(), usc, tmp_d.data());
            } else {
                float usc = quantize_act_neon(u_buf.data(), hd, hd_pad64, xq_hd.data(), 127.0f);
                gemv_sdot2b_neon(b.wo, xq_hd.data(), usc, tmp_d.data());
            }
            for (int i = 0; i < d; i += 4) vst1q_f32(x.data() + i, vaddq_f32(vld1q_f32(x.data() + i), vld1q_f32(tmp_d.data() + i)));
        }
        rmsnorm_neon(x.data(), nf.data(), xn.data(), d);
        float xsc = quantize_act_neon(xn.data(), d, d_pad, xq_d.data(), 127.0f);
        gemv_head_int8(head, xq_d.data(), xsc, logits.data());
    }

    void step_logprobs(uint8_t tok_id, float* lp_out) {
        adapt_fast_weights(tok_id);
        step_logits((int)tok_id);
        if (online_fw) {
            for (int v = 0; v < 256; ++v) {
                const float* row = dW_head.data() + (size_t)v * d_pad;
                float32x4_t acc = vdupq_n_f32(0.0f);
                for (int c = 0; c < d_pad; c += 4) acc = vfmaq_f32(acc, vld1q_f32(row + c), vld1q_f32(xn.data() + c));
                logits[v] += vaddvq_f32(acc) + db_head[v];
            }
            memcpy(last_xn.data(), xn.data(), d_pad * sizeof(float)); has_last = true;
        }
        float mx = logits[0]; for (int i = 1; i < 256; ++i) if (logits[i] > mx) mx = logits[i];
        float sum = 0.0f; for (int i = 0; i < 256; ++i) { last_probs[i] = expf(logits[i] - mx); sum += last_probs[i]; }
        float inv = 1.0f / sum, lse = mx + logf(sum);
        for (int i = 0; i < 256; ++i) { last_probs[i] *= inv; lp_out[i] = logits[i] - lse; }
    }
};

static std::vector<uint8_t> read_file_bytes(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb"); if (!f) { fprintf(stderr, "Cannot open %s\n", path.c_str()); exit(1); }
    fseek(f, 0, SEEK_END); size_t n = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf(n); if (n > 0) read_exact(f, buf.data(), n); fclose(f); return buf;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <bench_kernels|encode_bitnet|decode_bitnet|encode_stat|decode_stat|encode_ext> ...\n", argv[0]);
        return 1;
    }
    std::string cmd = argv[1];

    if (cmd == "bench_kernels") {
        // bench_kernels <w.bin> <toks_u8.bin> <n_warm> <n_bench> <tl1|sdot2b> [logits_out.bin]
        std::string w_p = argv[2], t_p = argv[3];
        int n_warm = atoi(argv[4]), n_bench = atoi(argv[5]);
        bool use_tl1 = (std::string(argv[6]) == "tl1");
        std::string out_p = (argc >= 8) ? argv[7] : "";
        BitNetOdotEngine eng; eng.load(w_p, false, use_tl1);
        auto toks = read_file_bytes(t_p);
        for (int i = 0; i < n_warm; ++i) eng.step_logits(toks[(size_t)i % toks.size()]);
        if (!out_p.empty()) {
            FILE* of = fopen(out_p.c_str(), "wb");
            fwrite(eng.logits.data(), sizeof(float), (size_t)eng.vocab, of);
            fclose(of);
        }
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n_bench; ++i) eng.step_logits(toks[(size_t)(n_warm + i) % toks.size()]);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double tok_s = (double)n_bench / sec;
        // On official enwik8 fx-v2, 1 GB raw -> ~618.1M fx tokens! Report both pure 618M-tok hrs & raw tok/s!
        double hrs_enwik9_fx = (618.1e6 / tok_s) / 3600.0;
        printf("BENCH KERNEL=%s TOK_S=%.1f ENWIK9_FX_HRS=%.2f RAM_PACKED_KB=%.1f SEC=%.4f\n",
               use_tl1 ? "tl1" : "sdot2b", tok_s, hrs_enwik9_fx, (double)eng.packed_block_bytes / 1024.0, sec);
        return 0;
    }

    auto warm_cmix = [&](CmixV3& cmix, const std::string& warm_path, BitNetOdotEngine* eng = nullptr, float* e4 = nullptr) {
        if (warm_path.empty()) return;
        auto wb = read_file_bytes(warm_path);
        size_t nn_start = (wb.size() > 16384) ? (wb.size() - 16384) : 0;
        for (size_t i = 0; i < wb.size(); ++i) {
            cmix.update(wb[i]);
            if (eng && i >= nn_start) eng->step_logprobs(wb[i], e4);
        }
    };

    if (cmd == "encode_stat" || cmd == "decode_stat") {
        bool is_enc = (cmd == "encode_stat");
        std::string in_p = argv[2], out_p = argv[3], warm_p = (argc >= 5) ? argv[4] : "";
        CmixV3 cmix; warm_cmix(cmix, warm_p);
        OnlineMixerV2 mixer(false);
        float e0[256], e1[256], e2[256], e3[256], e4[256] = {0}, p_mix[256];
        uint32_t cdf[257];
        auto t0 = std::chrono::steady_clock::now();
        if (is_enc) {
            auto inp = read_file_bytes(in_p); ArithEncoder enc;
            for (size_t i = 0; i < inp.size(); ++i) {
                int ml = cmix.predict(e0, e1, e2, e3);
                int ctx = OnlineMixerV2::get_ctx(ml, cmix.hist.empty() ? 0 : cmix.hist.back());
                mixer.mix(ctx, e0, e1, e2, e3, e4, p_mix); probs_to_cdf(p_mix, cdf);
                uint8_t sym = inp[i]; enc.encode(cdf[sym], cdf[sym + 1], 65536);
                mixer.update(ctx, sym, p_mix, e0, e1, e2, e3, e4); cmix.update(sym);
            }
            enc.finish();
            FILE* f = fopen(out_p.c_str(), "wb"); uint32_t n32 = (uint32_t)inp.size();
            fwrite(&n32, 4, 1, f); fwrite(enc.out.data(), 1, enc.out.size(), f); fclose(f);
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("STAT_ENC FX_BYTES=%zu CSO_BYTES=%zu SEC=%.4f\n", inp.size(), enc.out.size() + 4, sec);
        } else {
            auto blob = read_file_bytes(in_p); uint32_t n32 = 0; memcpy(&n32, blob.data(), 4);
            ArithDecoder dec(blob.data() + 4, blob.size() - 4); std::vector<uint8_t> out(n32);
            for (uint32_t i = 0; i < n32; ++i) {
                int ml = cmix.predict(e0, e1, e2, e3);
                int ctx = OnlineMixerV2::get_ctx(ml, cmix.hist.empty() ? 0 : cmix.hist.back());
                mixer.mix(ctx, e0, e1, e2, e3, e4, p_mix); probs_to_cdf(p_mix, cdf);
                uint8_t sym = (uint8_t)dec.decode(cdf, 256); out[i] = sym;
                mixer.update(ctx, sym, p_mix, e0, e1, e2, e3, e4); cmix.update(sym);
            }
            FILE* f = fopen(out_p.c_str(), "wb"); fwrite(out.data(), 1, out.size(), f); fclose(f);
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("STAT_DEC FX_BYTES=%u SEC=%.4f\n", n32, sec);
        }
        return 0;
    }

    if (cmd == "encode_bitnet" || cmd == "decode_bitnet") {
        bool is_enc = (cmd == "encode_bitnet");
        std::string w_p = argv[2], in_p = argv[3], out_p = argv[4];
        bool online_fw = (std::string(argv[5]) == "online_fw");
        bool use_tl1   = (std::string(argv[6]) == "tl1");
        std::string warm_p = (argc >= 8) ? argv[7] : "";
        BitNetOdotEngine eng; eng.load(w_p, online_fw, use_tl1);
        CmixV3 cmix; float e0[256], e1[256], e2[256], e3[256], e4[256], p_mix[256];
        for (int i = 0; i < 256; ++i) e4[i] = logf(1.0f / 256.0f);
        warm_cmix(cmix, warm_p, &eng, e4);
        OnlineMixerV2 mixer(true); uint32_t cdf[257];
        auto t0 = std::chrono::steady_clock::now();
        double nn_bits = 0.0;
        if (is_enc) {
            auto inp = read_file_bytes(in_p); ArithEncoder enc;
            for (size_t i = 0; i < inp.size(); ++i) {
                int ml = cmix.predict(e0, e1, e2, e3);
                int ctx = OnlineMixerV2::get_ctx(ml, cmix.hist.empty() ? 0 : cmix.hist.back());
                mixer.mix(ctx, e0, e1, e2, e3, e4, p_mix); probs_to_cdf(p_mix, cdf);
                uint8_t sym = inp[i]; nn_bits += -e4[sym] / log(2.0);
                enc.encode(cdf[sym], cdf[sym + 1], 65536);
                mixer.update(ctx, sym, p_mix, e0, e1, e2, e3, e4); cmix.update(sym);
                eng.step_logprobs(sym, e4);
            }
            enc.finish();
            FILE* f = fopen(out_p.c_str(), "wb"); uint32_t n32 = (uint32_t)inp.size();
            fwrite(&n32, 4, 1, f); fwrite(enc.out.data(), 1, enc.out.size(), f); fclose(f);
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("BITNET_ENC KERNEL=%s MODE=%s FX_BYTES=%zu CSO_BYTES=%zu NN_BITS=%.1f RAM_KB=%.1f SEC=%.4f\n",
                   use_tl1 ? "tl1" : "sdot2b", online_fw ? "online_fw" : "static",
                   inp.size(), enc.out.size() + 4, nn_bits, (double)eng.packed_block_bytes / 1024.0, sec);
        } else {
            auto blob = read_file_bytes(in_p); uint32_t n32 = 0; memcpy(&n32, blob.data(), 4);
            ArithDecoder dec(blob.data() + 4, blob.size() - 4); std::vector<uint8_t> out(n32);
            for (uint32_t i = 0; i < n32; ++i) {
                int ml = cmix.predict(e0, e1, e2, e3);
                int ctx = OnlineMixerV2::get_ctx(ml, cmix.hist.empty() ? 0 : cmix.hist.back());
                mixer.mix(ctx, e0, e1, e2, e3, e4, p_mix); probs_to_cdf(p_mix, cdf);
                uint8_t sym = (uint8_t)dec.decode(cdf, 256); out[i] = sym;
                mixer.update(ctx, sym, p_mix, e0, e1, e2, e3, e4); cmix.update(sym);
                eng.step_logprobs(sym, e4);
            }
            FILE* f = fopen(out_p.c_str(), "wb"); fwrite(out.data(), 1, out.size(), f); fclose(f);
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("BITNET_DEC KERNEL=%s MODE=%s FX_BYTES=%u SEC=%.4f\n",
                   use_tl1 ? "tl1" : "sdot2b", online_fw ? "online_fw" : "static", n32, sec);
        }
        return 0;
    }

    if (cmd == "encode_ext") {
        std::string in_p = argv[2], lp_p = argv[3], out_p = argv[4], warm_p = (argc >= 6) ? argv[5] : "";
        auto inp = read_file_bytes(in_p);
        FILE* lf = fopen(lp_p.c_str(), "rb"); std::vector<float> ext_lp((size_t)inp.size() * 256);
        read_exact(lf, ext_lp.data(), ext_lp.size() * sizeof(float)); fclose(lf);
        CmixV3 cmix; warm_cmix(cmix, warm_p);
        OnlineMixerV2 mixer(true); float e0[256], e1[256], e2[256], e3[256], p_mix[256]; uint32_t cdf[257];
        ArithEncoder enc;
        for (size_t i = 0; i < inp.size(); ++i) {
            const float* e4 = ext_lp.data() + i * 256;
            int ml = cmix.predict(e0, e1, e2, e3);
            int ctx = OnlineMixerV2::get_ctx(ml, cmix.hist.empty() ? 0 : cmix.hist.back());
            mixer.mix(ctx, e0, e1, e2, e3, e4, p_mix); probs_to_cdf(p_mix, cdf);
            uint8_t sym = inp[i]; enc.encode(cdf[sym], cdf[sym + 1], 65536);
            mixer.update(ctx, sym, p_mix, e0, e1, e2, e3, e4); cmix.update(sym);
        }
        enc.finish();
        FILE* f = fopen(out_p.c_str(), "wb"); uint32_t n32 = (uint32_t)inp.size();
        fwrite(&n32, 4, 1, f); fwrite(enc.out.data(), 1, enc.out.size(), f); fclose(f);
        printf("EXT_ENC FX_BYTES=%zu CSO_BYTES=%zu\n", inp.size(), enc.out.size() + 4);
        return 0;
    }
    return 1;
}
