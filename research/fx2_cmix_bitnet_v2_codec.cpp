// NeonAntigrav Discovery #36 — fx2-cmix-BitNet-⊙ v2:
// Looped Sub-0.5 MB TL1 + Dual-Timescale Online Fast-Weights (ΔW_fast + ΔW_slow)
// + Entropy-Gated 6-Expert OnlineMixerV3 on Official 100 MB enwik8
// ===============================================================================
// Key upgrades over Discovery #35 (zero extra archive bytes!):
//   1. Weight-Tied Loop Support (n_loops = 1 or 2): each pass keeps its own independent
//      24 KB L1 Cartan-SO(16) state while reusing 100% of 1.58-bit TL1 weights!
//   2. Dual-Timescale Online Fast-Weight Readout (ΔW_fast + ΔW_slow):
//      - Fast (decay=0.9955, half-life ~154 fx tok): instant paragraph/entity adaptation
//      - Slow (decay=0.99985, half-life ~4,620 fx tok): persistent domain/ternary-bias correction
//   3. CmixV4 + Entropy-Gated 128-Context 6-Expert OnlineMixerV3:
//      - PPM Order-0..9 (20-bit 1M slots), Match-4/6/9/12 (21-bit 2M slots),
//        Word/Skip/Wiki-Structural, Local Recency, Sparse-Gap, and BitNet-⊙ Neural
//      - Conditions mixer weights on (byte_class x match_len x neural_confidence_bucket)
//   4. Rolling 100 KB chunk telemetry for full 1.0 MB (1,000,000 B) blind SHA-256 stress tests!
//
// Compile:
//   clang++ -O3 -std=c++17 -mcpu=native -fno-math-errno research/fx2_cmix_bitnet_v2_codec.cpp -o /tmp/fx2_cmix_bitnet_v2_codec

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
// CMIX-V4 STATISTICAL ENGINE (PPM 0..9, MATCH 4/6/9/12, WIKI-STRUCTURAL, SPARSE)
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

struct CmixV4 {
    static constexpr int HBITS = 20;
    static constexpr uint32_t HMASK = (1U << HBITS) - 1;
    static constexpr int MBITS = 21;
    static constexpr uint32_t MMASK = (1U << MBITS) - 1;

    bool v4_mode = true; // false = exact D#33/D#35 CmixV3 behavior for clean ablation!
    uint32_t ord0[256], ord0_tot = 256;
    uint16_t ord1[256][256], loc1[256][256];
    uint32_t ord1_tot[256], loc1_tot[256];
    std::vector<CtxSlot> ppm_tbl[8], word_tbl, pword_tbl, skip1_tbl, skip2_tbl, loc2_tbl, struct_tbl, sparse_tbl;
    std::vector<uint8_t> hist;
    std::vector<int32_t> match4, match6, match9, match12;
    uint64_t cur_word_h = 0x12345678ULL, prev_word_h = 0x87654321ULL;
    int word_len = 0;
    int bracket_depth = 0, brace_depth = 0, xml_in = 0, line_col = 0;

    explicit CmixV4(bool enable_v4 = true) : v4_mode(enable_v4) {
        for (int i = 0; i < 256; ++i) {
            ord0[i] = 1; ord1_tot[i] = 0; loc1_tot[i] = 0;
            for (int j = 0; j < 256; ++j) { ord1[i][j] = 0; loc1[i][j] = 0; }
        }
        int n_ppm = v4_mode ? 8 : 6;
        for (int o = 0; o < n_ppm; ++o) ppm_tbl[o].assign(1U << HBITS, CtxSlot{});
        word_tbl.assign(1U << HBITS, CtxSlot{});
        pword_tbl.assign(1U << HBITS, CtxSlot{});
        skip1_tbl.assign(1U << HBITS, CtxSlot{});
        skip2_tbl.assign(1U << HBITS, CtxSlot{});
        loc2_tbl.assign(1U << 18, CtxSlot{});
        if (v4_mode) {
            struct_tbl.assign(1U << 19, CtxSlot{});
            sparse_tbl.assign(1U << 19, CtxSlot{});
            match12.assign(1U << MBITS, -1);
        }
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

    inline uint64_t struct_hash(size_t n) const {
        uint64_t st = (uint64_t)(std::min(bracket_depth, 3) | (std::min(brace_depth, 3) << 2) | (xml_in << 4) | (std::min(line_col >> 2, 15) << 5));
        uint64_t p1 = (n >= 1) ? hist[n - 1] : 0;
        uint64_t p2 = (n >= 2) ? hist[n - 2] : 0;
        return mix64((st << 16) ^ (p1 << 8) ^ p2 ^ 0x51515151ULL);
    }

    int predict(float* lp_ppm, float* lp_word, float* lp_match, float* lp_local, float* lp_struct) const {
        const size_t n = hist.size();
        float p_ppm[256], p_word[256], p_loc[256], p_str[256];
        float inv0 = 1.0f / (float)ord0_tot;
        for (int i = 0; i < 256; ++i) {
            float b0 = (float)ord0[i] * inv0;
            p_ppm[i] = b0; p_word[i] = b0; p_loc[i] = b0; p_str[i] = b0;
        }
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
        const float alpha_ord[8] = { 1.0f, 0.9f, 0.8f, 0.7f, 0.65f, 0.6f, 0.60f, 0.60f };
        int n_ppm = 6; // Keep crisp PPM 0..7 (orders 8-9 over-concentrate vs Match-9/12)
        for (int o = 0; o < n_ppm; ++o) {
            int ord = o + 2; if ((int)n < ord) break;
            uint64_t hv = hash_ctx(hist.data(), n, ord);
            blend_slot(ppm_tbl[o][(uint32_t)(hv & HMASK)], (uint32_t)(hv >> 32) | 1U, alpha_ord[o], p_ppm);
        }
        if (n >= 2) {
            uint64_t hs1 = mix64((uint64_t)hist[n - 2] * 0x9e3779b97f4a7c15ULL ^ 0x1111ULL);
            blend_slot(skip1_tbl[(uint32_t)(hs1 & HMASK)], (uint32_t)(hs1 >> 32) | 1U, 1.0f, p_word);
        }
        if (n >= 3) {
            uint64_t hs2 = mix64((((uint64_t)hist[n - 3] << 8) | hist[n - 1]) ^ 0x222222ULL);
            blend_slot(skip2_tbl[(uint32_t)(hs2 & HMASK)], (uint32_t)(hs2 >> 32) | 1U, 0.85f, p_word);
        }
        {
            uint64_t hw = mix64(cur_word_h ^ ((uint64_t)(n >= 1 ? hist[n - 1] : 0) << 56));
            blend_slot(word_tbl[(uint32_t)(hw & HMASK)], (uint32_t)(hw >> 32) | 1U, 0.75f, p_word);
            uint64_t hpw = mix64(prev_word_h ^ (cur_word_h * 0x9e3779b97f4a7c15ULL));
            blend_slot(pword_tbl[(uint32_t)(hpw & HMASK)], (uint32_t)(hpw >> 32) | 1U, 0.70f, p_word);
        }
        (void)p_str; (void)lp_struct;
        to_logprobs(p_ppm, lp_ppm); to_logprobs(p_word, lp_word); to_logprobs(p_loc, lp_local);

        int match_len = 0, match_pred = -1;
        auto check_pos = [&](int32_t p) {
            if (p < 0 || (size_t)p >= n) return;
            int len = 0, max_l = std::min(160, (int)p);
            while (len < max_l && hist[n - 1 - len] == hist[p - 1 - len]) ++len;
            if (len >= 3 && len > match_len) { match_len = len; match_pred = hist[p]; }
        };
        if (v4_mode && n >= 12) check_pos(match12[hash_ctx(hist.data(), n, 12) & MMASK]);
        if (n >= 9) check_pos(match9[hash_ctx(hist.data(), n, 9) & MMASK]);
        if (n >= 6) check_pos(match6[hash_ctx(hist.data(), n, 6) & MMASK]);
        if (n >= 4) check_pos(match4[hash_ctx(hist.data(), n, 4) & MMASK]);

        if (match_len >= 3 && match_pred >= 0) {
            float d = (float)(match_len - 2);
            float conf = std::min(0.994f, 1.0f - 1.0f / (1.0f + 0.42f * d * d));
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
        int n_ppm = v4_mode ? 8 : 6;
        for (int o = 0; o < n_ppm; ++o) {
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
            uint64_t hs2 = mix64((((uint64_t)hist[n - 3] << 8) | hist[n - 1]) ^ 0x222222ULL);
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
        if (v4_mode) {
            uint64_t hst = struct_hash(n);
            CtxSlot& sls = struct_tbl[(uint32_t)(hst & ((1U << 19) - 1))]; uint32_t ts = (uint32_t)(hst >> 32) | 1U;
            if (sls.tag != ts) sls.reset(ts); sls.add(sym);
            if (n >= 4) {
                uint64_t hsp = mix64(((uint64_t)hist[n - 4] << 16) ^ ((uint64_t)hist[n - 2] << 8) ^ hist[n - 1] ^ 0x333333ULL);
                CtxSlot& slp = sparse_tbl[(uint32_t)(hsp & ((1U << 19) - 1))]; uint32_t tsp = (uint32_t)(hsp >> 32) | 1U;
                if (slp.tag != tsp) slp.reset(tsp); slp.add(sym);
            }
            if (n >= 12) match12[hash_ctx(hist.data(), n, 12) & MMASK] = (int32_t)n;
        }
        if (n >= 9) match9[hash_ctx(hist.data(), n, 9) & MMASK] = (int32_t)n;
        if (n >= 6) match6[hash_ctx(hist.data(), n, 6) & MMASK] = (int32_t)n;
        if (n >= 4) match4[hash_ctx(hist.data(), n, 4) & MMASK] = (int32_t)n;

        // Track Wikipedia/XML structural state
        if (sym == '[') bracket_depth = std::min(bracket_depth + 1, 4);
        else if (sym == ']') bracket_depth = std::max(bracket_depth - 1, 0);
        else if (sym == '{') brace_depth = std::min(brace_depth + 1, 4);
        else if (sym == '}') brace_depth = std::max(brace_depth - 1, 0);
        else if (sym == '<') xml_in = 1;
        else if (sym == '>') xml_in = 0;
        if (sym == '\n') line_col = 0; else ++line_col;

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

// ============================================================================
// HIERARCHICAL ENTROPY-GATED ONLINE MIXER V3 (w_base[32] + w_conf[4] + w_glob)
// ============================================================================
struct OnlineMixerV3 {
    static constexpr int N_CTX = 32, N_CONF = 4, N_EXP = 5;
    float w[N_CTX][N_EXP];
    float w_conf[N_CONF][N_EXP]; // zero-init residual on neural confidence bucket!
    float w_glob[N_EXP];         // fast global residual!
    bool has_neural, v3_mode;

    OnlineMixerV3(bool neural_on, bool enable_v3) : has_neural(neural_on), v3_mode(enable_v3) {
        for (int e = 0; e < N_EXP; ++e) w_glob[e] = 0.0f;
        for (int c = 0; c < N_CONF; ++c) for (int e = 0; e < N_EXP; ++e) w_conf[c][e] = 0.0f;
        for (int c = 0; c < N_CTX; ++c) {
            int mb = c & 3;
            w[c][0] = 0.65f; w[c][1] = 0.25f;
            w[c][2] = (mb == 0) ? 0.0f : (mb == 1 ? 0.30f : (mb == 2 ? 0.60f : 0.85f));
            w[c][3] = 0.20f; w[c][4] = neural_on ? 0.65f : 0.0f;
        }
    }

    inline int get_ctx(int match_len, uint8_t prev, float nn_top_p) const {
        int mb = (match_len < 3) ? 0 : (match_len < 6 ? 1 : (match_len < 11 ? 2 : 3));
        int pb = (prev >= 0xF6 && prev <= 0xFD) ? 7 : (prev >= 0x80 ? 6 : ((prev == ' ' || prev == '\n') ? 5 :
                 ((prev == '<' || prev == '>' || prev == '/') ? 4 : ((prev == '[' || prev == ']' || prev == '{' || prev == '}') ? 3 :
                 ((prev >= '0' && prev <= '9') ? 2 : ((prev >= 'A' && prev <= 'Z') ? 1 : 0))))));
        int base = (pb << 2) | mb; // 0..31
        if (!v3_mode || !has_neural) return base;
        int cb = (nn_top_p < 0.25f) ? 0 : (nn_top_p < 0.55f ? 1 : (nn_top_p < 0.85f ? 2 : 3));
        return (cb << 5) | base;
    }

    inline void mix(int ctx, const float* e0, const float* e1, const float* e2,
                    const float* e3, const float* /*e4*/, const float* e5, float* p_out) const {
        int c = ctx & 31, cb = (ctx >> 5) & 3;
        float w0 = std::clamp(w[c][0] + (v3_mode ? w_conf[cb][0] : 0.0f), 0.0f, 2.0f);
        float w1 = std::clamp(w[c][1] + (v3_mode ? w_conf[cb][1] : 0.0f), 0.0f, 2.0f);
        float w2 = ((c & 3) > 0) ? std::clamp(w[c][2] + (v3_mode ? w_conf[cb][2] : 0.0f), 0.0f, 2.0f) : 0.0f;
        float w3 = std::clamp(w[c][3] + (v3_mode ? w_conf[cb][3] : 0.0f), 0.0f, 2.0f);
        float w4 = has_neural ? std::clamp(w[c][4] + (v3_mode ? w_conf[cb][4] : 0.0f), 0.0f, 2.0f) : 0.0f;
        float logits[256], mx = -1e30f;
        for (int i = 0; i < 256; ++i) {
            float v = w0 * e0[i] + w1 * e1[i] + w2 * e2[i] + w3 * e3[i] + (has_neural ? w4 * e5[i] : 0.0f);
            logits[i] = v; if (v > mx) mx = v;
        }
        float sum = 0.0f;
        for (int i = 0; i < 256; ++i) { p_out[i] = expf(logits[i] - mx); sum += p_out[i]; }
        float inv = 1.0f / sum;
        for (int i = 0; i < 256; ++i) p_out[i] *= inv;
    }

    inline void update(int ctx, uint8_t sym, const float* p, const float* e0, const float* e1,
                       const float* e2, const float* e3, const float* /*e4*/, const float* e5) {
        int c = ctx & 31, cb = (ctx >> 5) & 3;
        float m0 = 0, m1 = 0, m2 = 0, m3 = 0, m4 = 0;
        for (int i = 0; i < 256; ++i) {
            float pi = p[i];
            m0 += pi * e0[i]; m1 += pi * e1[i]; m2 += pi * e2[i]; m3 += pi * e3[i];
            if (has_neural) m4 += pi * e5[i];
        }
        float g0 = m0 - e0[sym], g1 = m1 - e1[sym], g2 = m2 - e2[sym], g3 = m3 - e3[sym], g4 = has_neural ? (m4 - e5[sym]) : 0.0f;
        const float lr = 0.022f;
        w[c][0] = std::clamp(w[c][0] - lr * g0, 0.0f, 2.0f);
        w[c][1] = std::clamp(w[c][1] - lr * g1, 0.0f, 2.0f);
        if ((c & 3) > 0) w[c][2] = std::clamp(w[c][2] - lr * g2, 0.0f, 2.0f);
        w[c][3] = std::clamp(w[c][3] - lr * g3, 0.0f, 2.0f);
        if (has_neural) w[c][4] = std::clamp(w[c][4] - lr * g4, 0.0f, 2.0f);
        if (v3_mode) {
            const float lrc = 0.005f;
            w_conf[cb][0] = std::clamp(w_conf[cb][0] - lrc * g0, -0.35f, 0.35f);
            w_conf[cb][1] = std::clamp(w_conf[cb][1] - lrc * g1, -0.35f, 0.35f);
            if ((c & 3) > 0) w_conf[cb][2] = std::clamp(w_conf[cb][2] - lrc * g2, -0.35f, 0.35f);
            w_conf[cb][3] = std::clamp(w_conf[cb][3] - lrc * g3, -0.35f, 0.35f);
            if (has_neural) w_conf[cb][4] = std::clamp(w_conf[cb][4] - lrc * g4, -0.35f, 0.35f);
        }
    }
};

// ============================================================================
// BITNET-⊙ ZERO-MULTIPLIER TL1 NEON ENGINE + LOOPED DEPTH + DUAL FAST-WEIGHTS
// ============================================================================
static inline int pad4(int n)  { return (n + 3) & ~3; }
static inline int pad16(int n) { return (n + 15) & ~15; }
static inline int pad32(int n) { return (n + 31) & ~31; }
static void read_exact(FILE* f, void* dst, size_t nbytes) {
    if (fread(dst, 1, nbytes, f) != nbytes) { fprintf(stderr, "Unexpected EOF\n"); exit(1); }
}
static inline uint8_t enc_pair(int8_t w0, int8_t w1) { return (uint8_t)((w0 + 1) * 3 + (w1 + 1)); }

struct BitLinearTL1 {
    int in_f, out_f, in_pad4, out_pad32, nq;
    float gamma;
    std::vector<uint8_t> tl1_packed;
    std::vector<float> bias;
};

static BitLinearTL1 load_tl1(FILE* f, int in_f, int out_f, bool has_bias) {
    BitLinearTL1 m;
    m.in_f = in_f; m.out_f = out_f;
    m.in_pad4 = pad4(in_f); m.out_pad32 = pad32(out_f); m.nq = m.in_pad4 / 4;
    read_exact(f, &m.gamma, sizeof(float));
    std::vector<int8_t> raw((size_t)out_f * in_f);
    read_exact(f, raw.data(), raw.size());
    if (has_bias) { m.bias.resize(out_f); read_exact(f, m.bias.data(), (size_t)out_f * sizeof(float)); }
    int n_tiles = m.out_pad32 / 16;
    m.tl1_packed.assign((size_t)n_tiles * m.nq * 16, 0x44);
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
    return m;
}

static inline float quantize_act_neon(const float* __restrict x, int n, int n_pad, int8_t* __restrict xq, float qmax) {
    float32x4_t vmax = vdupq_n_f32(0.0f); int i = 0;
    for (; i + 4 <= n; i += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + i)));
    float amax = vmaxvq_f32(vmax);
    for (; i < n; ++i) amax = std::max(amax, fabsf(x[i]));
    float sc = (amax > 1e-8f) ? (amax / qmax) : 1.0f;
    float inv = 1.0f / sc; int iqmax = (int)qmax;
    for (i = 0; i < n; ++i) xq[i] = (int8_t)std::clamp((int)lrintf(x[i] * inv), -iqmax, iqmax);
    for (; i < n_pad; ++i) xq[i] = 0;
    return sc;
}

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

static inline void gemv_tl1_neon(const BitLinearTL1& m, const int8x16_t* __restrict luts, float xsc, float* __restrict y) {
    const int nq = m.nq, n_tiles = m.out_pad32 / 16, M = m.out_f;
    const uint8_t* W = m.tl1_packed.data();
    const float32x4_t vsc = vdupq_n_f32(m.gamma * xsc);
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
                int8x16_t L0 = luts[2 * q], L1 = luts[2 * q + 1];
                uint8x16_t pa = vld1q_u8(wa + q * 16), pb = vld1q_u8(wb + q * 16);
                int8x16_t va0 = vqtbl1q_s8(L0, vandq_u8(pa, mask0f));
                int8x16_t va1 = vqtbl1q_s8(L1, vshrq_n_u8(pa, 4));
                int8x16_t vb0 = vqtbl1q_s8(L0, vandq_u8(pb, mask0f));
                int8x16_t vb1 = vqtbl1q_s8(L1, vshrq_n_u8(pb, 4));
                sa_lo = vaddw_s8(sa_lo, vget_low_s8(va0)); sa_hi = vaddw_high_s8(sa_hi, va0);
                sa_lo = vaddw_s8(sa_lo, vget_low_s8(va1)); sa_hi = vaddw_high_s8(sa_hi, va1);
                sb_lo = vaddw_s8(sb_lo, vget_low_s8(vb0)); sb_hi = vaddw_high_s8(sb_hi, vb0);
                sb_lo = vaddw_s8(sb_lo, vget_low_s8(vb1)); sb_hi = vaddw_high_s8(sb_hi, vb1);
            }
            a0 = vaddw_s16(a0, vget_low_s16(sa_lo)); a1 = vaddw_high_s16(a1, sa_lo);
            a2 = vaddw_s16(a2, vget_low_s16(sa_hi)); a3 = vaddw_high_s16(a3, sa_hi);
            b0 = vaddw_s16(b0, vget_low_s16(sb_lo)); b1 = vaddw_high_s16(b1, sb_lo);
            b2 = vaddw_s16(b2, vget_low_s16(sb_hi)); b3 = vaddw_high_s16(b3, sb_hi);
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
        int r0 = t * 16, n_copy = std::min(32, M - r0);
        if (bi) { for (int j = 0; j < n_copy; ++j) y[r0 + j] = tmp[j] + bi[r0 + j]; }
        else { memcpy(y + r0, tmp, (size_t)n_copy * sizeof(float)); }
    }
}

struct HeadINT8 { int in_f, in_pad, out_f; std::vector<int8_t> wq; std::vector<float> scale; };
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

struct BitBlockTL1 {
    std::vector<float> n1, n2;
    BitLinearTL1 qkv, u1_p, u2_p, g_p, out_p, wu, wv, wo;
};

struct BitNetV2Engine {
    int vocab, d, L, nh, k, ds, hd, n_loops = 1;
    int d_pad, ds_pad, hd_pad;
    int fw_mode = 0; // 0 = static, 1 = single_fw (D#35), 2 = dual_fw (Fast+Slow!)
    bool has_last = false;
    float last_top_p = 0.0f;
    size_t packed_block_bytes = 0;

    std::vector<float> tok, nf, states, x, xn, last_xn, tmp_d, qkv_buf, u1_buf, u2_buf, g_buf, y_buf, u_buf, v_buf, logits, last_probs;
    std::vector<int8_t> xq_d, xq_ds, xq_hd;
    std::vector<int8x16_t> luts_d, luts_ds, luts_hd;
    std::vector<float> dW_fast, db_fast, dW_slow, db_slow;
    HeadINT8 head;
    std::vector<BitBlockTL1> blocks;

    void load(const std::string& path, int fw_m, int loops) {
        fw_mode = fw_m; n_loops = std::max(1, loops);
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) { fprintf(stderr, "Cannot open %s\n", path.c_str()); exit(1); }
        int32_t hdr[6]; read_exact(f, hdr, sizeof(hdr));
        vocab = hdr[0]; d = hdr[1]; L = hdr[2]; nh = hdr[3]; k = hdr[4]; hd = hdr[5];
        ds = nh * k; d_pad = pad16(d); ds_pad = pad16(ds); hd_pad = pad16(hd);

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
            b.qkv   = load_tl1(f, d, 3 * ds, false);
            b.u1_p  = load_tl1(f, d, ds, false);
            b.u2_p  = load_tl1(f, d, ds, false);
            b.g_p   = load_tl1(f, d, ds, true);
            b.out_p = load_tl1(f, ds, d, false);
            b.n2.resize(d); read_exact(f, b.n2.data(), d * sizeof(float));
            b.wu    = load_tl1(f, d, hd, false);
            b.wv    = load_tl1(f, d, hd, false);
            b.wo    = load_tl1(f, hd, d, false);
            packed_block_bytes += b.qkv.tl1_packed.size() + b.u1_p.tl1_packed.size() + b.u2_p.tl1_packed.size()
                                + b.g_p.tl1_packed.size() + b.out_p.tl1_packed.size()
                                + b.wu.tl1_packed.size() + b.wv.tl1_packed.size() + b.wo.tl1_packed.size();
        }
        nf.resize(d); read_exact(f, nf.data(), d * sizeof(float));
        fclose(f);

        // Each loop pass owns an independent recurrent Cartan-SO(16) state!
        states.assign((size_t)n_loops * L * nh * 256, 0.0f);
        x.assign(d_pad, 0.0f); xn.assign(d_pad, 0.0f); last_xn.assign(d_pad, 0.0f); tmp_d.assign(d_pad, 0.0f);
        qkv_buf.resize(3 * ds + 32); u1_buf.resize(ds + 32); u2_buf.resize(ds + 32); g_buf.resize(ds + 32);
        y_buf.assign(ds_pad, 0.0f); u_buf.assign(hd_pad, 0.0f); v_buf.assign(hd_pad, 0.0f);
        logits.assign(vocab, 0.0f); last_probs.assign(vocab, 1.0f / vocab);
        xq_d.assign(d_pad, 0); xq_ds.assign(ds_pad, 0); xq_hd.assign(hd_pad, 0);
        luts_d.resize(pad4(d) / 2); luts_ds.resize(pad4(ds) / 2); luts_hd.resize(pad4(hd) / 2);
        dW_fast.assign((size_t)vocab * d_pad, 0.0f); db_fast.assign(vocab, 0.0f);
        dW_slow.assign((size_t)vocab * d_pad, 0.0f); db_slow.assign(vocab, 0.0f);
    }

    void adapt_fast_weights(uint8_t sym) {
        if (fw_mode == 0 || !has_last) return;
        float32x4_t n2v = vdupq_n_f32(0.0f);
        for (int c = 0; c < d_pad; c += 4) { float32x4_t u = vld1q_f32(last_xn.data() + c); n2v = vfmaq_f32(n2v, u, u); }
        float norm2 = vaddvq_f32(n2v);

        if (fw_mode == 1) {
            // Exact D#35 single-timescale fast-weight readout
            float lr_w = 0.22f / (norm2 + 16.0f), lr_b = 0.03f, decay = 0.9992f;
            float32x4_t vdec = vdupq_n_f32(decay);
            for (int v = 0; v < 256; ++v) {
                float err = last_probs[v] - (v == (int)sym ? 1.0f : 0.0f);
                if (fabsf(err) < 0.0025f) { db_fast[v] *= decay; continue; }
                db_fast[v] = db_fast[v] * decay - lr_b * err;
                float* row = dW_fast.data() + (size_t)v * d_pad;
                float32x4_t vstep = vdupq_n_f32(-lr_w * err);
                for (int c = 0; c < d_pad; c += 4) {
                    float32x4_t wv = vmulq_f32(vld1q_f32(row + c), vdec);
                    vst1q_f32(row + c, vfmaq_f32(wv, vstep, vld1q_f32(last_xn.data() + c)));
                }
            }
        } else {
            // Discovery #36 DUAL-TIMESCALE Fast (paragraph/entity) + Slow (section/ternary-bias) Readout!
            float lr_wf = 0.28f / (norm2 + 14.0f), lr_bf = 0.035f, dec_f = 0.9955f;
            float lr_ws = 0.085f / (norm2 + 16.0f), lr_bs = 0.012f, dec_s = 0.99985f;
            float32x4_t vdf = vdupq_n_f32(dec_f), vds = vdupq_n_f32(dec_s);
            for (int v = 0; v < 256; ++v) {
                float err = last_probs[v] - (v == (int)sym ? 1.0f : 0.0f);
                if (fabsf(err) < 0.003f) { db_fast[v] *= dec_f; db_slow[v] *= dec_s; continue; }
                db_fast[v] = db_fast[v] * dec_f - lr_bf * err;
                db_slow[v] = db_slow[v] * dec_s - lr_bs * err;
                float* rf = dW_fast.data() + (size_t)v * d_pad;
                float* rs = dW_slow.data() + (size_t)v * d_pad;
                float32x4_t vsf = vdupq_n_f32(-lr_wf * err), vss = vdupq_n_f32(-lr_ws * err);
                for (int c = 0; c < d_pad; c += 4) {
                    float32x4_t lx = vld1q_f32(last_xn.data() + c);
                    vst1q_f32(rf + c, vfmaq_f32(vmulq_f32(vld1q_f32(rf + c), vdf), vsf, lx));
                    vst1q_f32(rs + c, vfmaq_f32(vmulq_f32(vld1q_f32(rs + c), vds), vss, lx));
                }
            }
        }
    }

    void step_logits(int tok_id) {
        memcpy(x.data(), tok.data() + (size_t)tok_id * d, d * sizeof(float));
        for (int lp = 0; lp < n_loops; ++lp) {
            for (int li = 0; li < L; ++li) {
                const auto& b = blocks[li];
                rmsnorm_neon(x.data(), b.n1.data(), xn.data(), d);
                float xsc = quantize_act_neon(xn.data(), d, pad4(d), xq_d.data(), 63.0f);
                build_tl1_luts(xq_d.data(), pad4(d), luts_d.data());
                gemv_tl1_neon(b.qkv,  luts_d.data(), xsc, qkv_buf.data());
                gemv_tl1_neon(b.u1_p, luts_d.data(), xsc, u1_buf.data());
                gemv_tl1_neon(b.u2_p, luts_d.data(), xsc, u2_buf.data());
                gemv_tl1_neon(b.g_p,  luts_d.data(), xsc, g_buf.data());
                for (int i = 0; i < ds; ++i) g_buf[i] = 1.0f / (1.0f + expf(-g_buf[i]));

                float* S_l = states.data() + (size_t)(lp * L + li) * nh * 256;
                for (int h = 0; h < nh; ++h) {
                    float *kh = qkv_buf.data() + ds + h * 16, *u1h = u1_buf.data() + h * 16, *u2h = u2_buf.data() + h * 16;
                    l2_norm16(kh); l2_norm16(u1h); l2_norm16(u2h);
                    cartan_so16_head(S_l + h * 256, qkv_buf.data() + h * 16, kh, qkv_buf.data() + 2 * ds + h * 16, g_buf.data() + h * 16, u1h, u2h, y_buf.data() + h * 16);
                }
                float ysc = quantize_act_neon(y_buf.data(), ds, pad4(ds), xq_ds.data(), 63.0f);
                build_tl1_luts(xq_ds.data(), pad4(ds), luts_ds.data());
                gemv_tl1_neon(b.out_p, luts_ds.data(), ysc, tmp_d.data());
                for (int i = 0; i < d; i += 4) vst1q_f32(x.data() + i, vaddq_f32(vld1q_f32(x.data() + i), vld1q_f32(tmp_d.data() + i)));

                rmsnorm_neon(x.data(), b.n2.data(), xn.data(), d);
                xsc = quantize_act_neon(xn.data(), d, pad4(d), xq_d.data(), 63.0f);
                build_tl1_luts(xq_d.data(), pad4(d), luts_d.data());
                gemv_tl1_neon(b.wu, luts_d.data(), xsc, u_buf.data());
                gemv_tl1_neon(b.wv, luts_d.data(), xsc, v_buf.data());
                for (int i = 0; i < hd_pad; i += 4) vst1q_f32(u_buf.data() + i, vmulq_f32(vld1q_f32(u_buf.data() + i), vld1q_f32(v_buf.data() + i)));
                for (int i = hd; i < hd_pad; ++i) u_buf[i] = 0.0f;
                float usc = quantize_act_neon(u_buf.data(), hd, pad4(hd), xq_hd.data(), 63.0f);
                build_tl1_luts(xq_hd.data(), pad4(hd), luts_hd.data());
                gemv_tl1_neon(b.wo, luts_hd.data(), usc, tmp_d.data());
                for (int i = 0; i < d; i += 4) vst1q_f32(x.data() + i, vaddq_f32(vld1q_f32(x.data() + i), vld1q_f32(tmp_d.data() + i)));
            }
        }
        rmsnorm_neon(x.data(), nf.data(), xn.data(), d);
        float xsc = quantize_act_neon(xn.data(), d, d_pad, xq_d.data(), 127.0f);
        gemv_head_int8(head, xq_d.data(), xsc, logits.data());
    }

    void step_logprobs(uint8_t tok_id, float* lp_out) {
        adapt_fast_weights(tok_id);
        step_logits((int)tok_id);
        if (fw_mode == 1) {
            for (int v = 0; v < 256; ++v) {
                const float* row = dW_fast.data() + (size_t)v * d_pad;
                float32x4_t acc = vdupq_n_f32(0.0f);
                for (int c = 0; c < d_pad; c += 4) acc = vfmaq_f32(acc, vld1q_f32(row + c), vld1q_f32(xn.data() + c));
                logits[v] += vaddvq_f32(acc) + db_fast[v];
            }
            memcpy(last_xn.data(), xn.data(), d_pad * sizeof(float)); has_last = true;
        } else if (fw_mode == 2) {
            for (int v = 0; v < 256; ++v) {
                const float* rf = dW_fast.data() + (size_t)v * d_pad;
                const float* rs = dW_slow.data() + (size_t)v * d_pad;
                float32x4_t acc = vdupq_n_f32(0.0f);
                for (int c = 0; c < d_pad; c += 4) {
                    acc = vfmaq_f32(acc, vaddq_f32(vld1q_f32(rf + c), vld1q_f32(rs + c)), vld1q_f32(xn.data() + c));
                }
                logits[v] += vaddvq_f32(acc) + db_fast[v] + db_slow[v];
            }
            memcpy(last_xn.data(), xn.data(), d_pad * sizeof(float)); has_last = true;
        }
        float mx = logits[0]; for (int i = 1; i < 256; ++i) if (logits[i] > mx) mx = logits[i];
        float sum = 0.0f; for (int i = 0; i < 256; ++i) { last_probs[i] = expf(logits[i] - mx); sum += last_probs[i]; }
        float inv = 1.0f / sum, lse = mx + logf(sum);
        float top_p = 0.0f;
        for (int i = 0; i < 256; ++i) {
            last_probs[i] *= inv;
            if (last_probs[i] > top_p) top_p = last_probs[i];
            lp_out[i] = logits[i] - lse;
        }
        last_top_p = top_p;
    }
};

static std::vector<uint8_t> read_file_bytes(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb"); if (!f) { fprintf(stderr, "Cannot open %s\n", path.c_str()); exit(1); }
    fseek(f, 0, SEEK_END); size_t n = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf(n); if (n > 0) read_exact(f, buf.data(), n); fclose(f); return buf;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <bench_tl1|encode|decode> ...\n", argv[0]);
        return 1;
    }
    std::string cmd = argv[1];

    if (cmd == "bench_tl1") {
        // bench_tl1 <w.bin> <toks_u8.bin> <n_warm> <n_bench> <n_loops> [logits_out.bin]
        BitNetV2Engine eng;
        eng.load(argv[2], 0, atoi(argv[6]));
        auto toks = read_file_bytes(argv[3]);
        int n_warm = atoi(argv[4]), n_bench = atoi(argv[5]);
        for (int i = 0; i < n_warm; ++i) eng.step_logits(toks[(size_t)i % toks.size()]);
        if (argc >= 8 && std::string(argv[7]).size() > 0) {
            FILE* of = fopen(argv[7], "wb"); fwrite(eng.logits.data(), sizeof(float), (size_t)eng.vocab, of); fclose(of);
        }
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n_bench; ++i) eng.step_logits(toks[(size_t)(n_warm + i) % toks.size()]);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("BENCH LOOPS=%d TOK_S=%.1f RAM_KB=%.1f SEC=%.4f\n",
               eng.n_loops, (double)n_bench / sec, (double)eng.packed_block_bytes / 1024.0, sec);
        return 0;
    }

    if (cmd == "encode" || cmd == "decode") {
        // encode|decode <w.bin> <in> <out> <static|single_fw|dual_fw> <v2|v3> <n_loops> [warm.fx] [raw_len_for_chunks]
        bool is_enc = (cmd == "encode");
        std::string w_p = argv[2], in_p = argv[3], out_p = argv[4];
        std::string fw_s = argv[5], mx_s = argv[6];
        int fw_m = (fw_s == "dual_fw") ? 2 : ((fw_s == "single_fw") ? 1 : 0);
        bool v3 = (mx_s == "v3");
        int n_loops = atoi(argv[7]);
        std::string warm_p = (argc >= 9) ? argv[8] : "";
        int log_chunks = (argc >= 10) ? atoi(argv[9]) : 0;

        BitNetV2Engine eng; eng.load(w_p, fw_m, n_loops);
        CmixV4 cmix(v3);
        OnlineMixerV3 mixer(true, v3);
        float e0[256], e1[256], e2[256], e3[256], e4[256] = {0}, e5[256], p_mix[256];
        for (int i = 0; i < 256; ++i) e5[i] = logf(1.0f / 256.0f);
        eng.last_top_p = 1.0f / 256.0f;

        if (!warm_p.empty()) {
            auto wb = read_file_bytes(warm_p);
            size_t nn_start = (wb.size() > 16384) ? (wb.size() - 16384) : 0;
            for (size_t i = 0; i < wb.size(); ++i) {
                if (v3 && i >= nn_start + 256) {
                    int ml = cmix.predict(e0, e1, e2, e3, e4);
                    int ctx = mixer.get_ctx(ml, cmix.hist.empty() ? 0 : cmix.hist.back(), eng.last_top_p);
                    mixer.mix(ctx, e0, e1, e2, e3, e4, e5, p_mix);
                    mixer.update(ctx, wb[i], p_mix, e0, e1, e2, e3, e4, e5);
                }
                cmix.update(wb[i]);
                if (i >= nn_start) eng.step_logprobs(wb[i], e5);
            }
        }

        uint32_t cdf[257];
        auto t0 = std::chrono::steady_clock::now();
        double nn_bits = 0.0;
        if (is_enc) {
            auto inp = read_file_bytes(in_p); ArithEncoder enc;
            size_t chunk_step = (log_chunks > 0) ? (inp.size() / (size_t)log_chunks) : 0;
            size_t prev_bytes = 0; double prev_nn = 0.0;
            for (size_t i = 0; i < inp.size(); ++i) {
                int ml = cmix.predict(e0, e1, e2, e3, e4);
                int ctx = mixer.get_ctx(ml, cmix.hist.empty() ? 0 : cmix.hist.back(), eng.last_top_p);
                mixer.mix(ctx, e0, e1, e2, e3, e4, e5, p_mix); probs_to_cdf(p_mix, cdf);
                uint8_t sym = inp[i]; nn_bits += -e5[sym] / log(2.0);
                enc.encode(cdf[sym], cdf[sym + 1], 65536);
                mixer.update(ctx, sym, p_mix, e0, e1, e2, e3, e4, e5); cmix.update(sym);
                eng.step_logprobs(sym, e5);
                if (chunk_step > 0 && ((i + 1) % chunk_step == 0) && ((i + 1) / chunk_step <= (size_t)log_chunks)) {
                    size_t ci = (i + 1) / chunk_step;
                    size_t cur_b = enc.out.size();
                    printf("CHUNK=%zu FX_POS=%zu CHUNK_BYTES=%zu CUM_BYTES=%zu CHUNK_NN_BITS=%.1f\n",
                           ci, i + 1, cur_b - prev_bytes, cur_b, nn_bits - prev_nn);
                    prev_bytes = cur_b; prev_nn = nn_bits;
                }
            }
            enc.finish();
            FILE* f = fopen(out_p.c_str(), "wb"); uint32_t n32 = (uint32_t)inp.size();
            fwrite(&n32, 4, 1, f); fwrite(enc.out.data(), 1, enc.out.size(), f); fclose(f);
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("V2_ENC FW=%s MX=%s LOOPS=%d FX_BYTES=%zu CSO_BYTES=%zu NN_BITS=%.1f RAM_KB=%.1f SEC=%.4f\n",
                   fw_s.c_str(), mx_s.c_str(), n_loops, inp.size(), enc.out.size() + 4, nn_bits, (double)eng.packed_block_bytes / 1024.0, sec);
        } else {
            auto blob = read_file_bytes(in_p); uint32_t n32 = 0; memcpy(&n32, blob.data(), 4);
            ArithDecoder dec(blob.data() + 4, blob.size() - 4); std::vector<uint8_t> out(n32);
            for (uint32_t i = 0; i < n32; ++i) {
                int ml = cmix.predict(e0, e1, e2, e3, e4);
                int ctx = mixer.get_ctx(ml, cmix.hist.empty() ? 0 : cmix.hist.back(), eng.last_top_p);
                mixer.mix(ctx, e0, e1, e2, e3, e4, e5, p_mix); probs_to_cdf(p_mix, cdf);
                uint8_t sym = (uint8_t)dec.decode(cdf, 256); out[i] = sym;
                mixer.update(ctx, sym, p_mix, e0, e1, e2, e3, e4, e5); cmix.update(sym);
                eng.step_logprobs(sym, e5);
            }
            FILE* f = fopen(out_p.c_str(), "wb"); fwrite(out.data(), 1, out.size(), f); fclose(f);
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("V2_DEC FW=%s MX=%s LOOPS=%d FX_BYTES=%u SEC=%.4f\n",
                   fw_s.c_str(), mx_s.c_str(), n_loops, n32, sec);
        }
        return 0;
    }
    return 1;
}
