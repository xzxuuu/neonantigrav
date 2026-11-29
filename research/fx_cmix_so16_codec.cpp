// NeonAntigrav Discovery #31 — Native Single-Core C++17 ARM64 NEON INT8 Lossless Codec
// Full fx-cmix-SO16 Architecture: Multi-Order PPM(0..6) + Longest-Match Model +
// Pure Cartan-SO(16) ARM64 NEON SDOT (vdotq_s32) INT8 Neural Engine (0% KV, 8 KB L1) +
// Online Context-Adaptive Log-Linear Mixer + Exact 32-Bit Integer Arithmetic Coder
// ====================================================================================
// Compile: clang++ -O3 -std=c++17 -mcpu=native -fno-math-errno research/fx_cmix_so16_codec.cpp -o /tmp/fx_cmix_so16_codec
// Strictly single-threaded (zero threads, zero external libraries). Bit-for-bit exact lossless round-trip.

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
// 1. EXACT 32-BIT INTEGER ARITHMETIC ENCODER & STRICTLY BLIND DECODER
// ============================================================================
struct ArithEncoder {
    static constexpr uint64_t FULL    = 1ULL << 32;
    static constexpr uint64_t HALF    = 1ULL << 31;
    static constexpr uint64_t QUARTER = 1ULL << 30;
    static constexpr uint64_t MASK    = FULL - 1;

    uint64_t low = 0, high = MASK;
    uint32_t pending = 0;
    uint8_t cur_byte = 0;
    int nbits = 0;
    std::vector<uint8_t> out;

    inline void emit_bit(int b) {
        cur_byte = (uint8_t)((cur_byte << 1) | (b & 1));
        if (++nbits == 8) { out.push_back(cur_byte); cur_byte = 0; nbits = 0; }
    }
    inline void shift(int b) {
        emit_bit(b);
        int inv = 1 - b;
        while (pending > 0) { emit_bit(inv); --pending; }
    }
    inline void encode(uint32_t lo, uint32_t hi, uint32_t total) {
        uint64_t rng = high - low + 1;
        high = low + (rng * hi) / total - 1;
        low  = low + (rng * lo) / total;
        for (;;) {
            if (high < HALF) {
                shift(0);
                low = (low << 1) & MASK;
                high = ((high << 1) | 1) & MASK;
            } else if (low >= HALF) {
                shift(1);
                low = ((low - HALF) << 1) & MASK;
                high = (((high - HALF) << 1) | 1) & MASK;
            } else if (low >= QUARTER && high < 3 * QUARTER) {
                ++pending;
                low = ((low - QUARTER) << 1) & MASK;
                high = (((high - QUARTER) << 1) | 1) & MASK;
            } else break;
        }
    }
    void finish() {
        ++pending;
        shift(low < QUARTER ? 0 : 1);
        if (nbits > 0) out.push_back((uint8_t)(cur_byte << (8 - nbits)));
    }
};

struct ArithDecoder {
    static constexpr uint64_t FULL    = 1ULL << 32;
    static constexpr uint64_t HALF    = 1ULL << 31;
    static constexpr uint64_t QUARTER = 1ULL << 30;
    static constexpr uint64_t MASK    = FULL - 1;

    const uint8_t* data;
    size_t nbytes, bit_idx = 0;
    uint64_t low = 0, high = MASK, code = 0;

    ArithDecoder(const uint8_t* d, size_t n) : data(d), nbytes(n) {
        for (int i = 0; i < 32; ++i) code = ((code << 1) | read_bit()) & MASK;
    }
    inline uint64_t read_bit() {
        size_t byte_i = bit_idx >> 3;
        if (byte_i >= nbytes) { ++bit_idx; return 0; }
        uint64_t b = (data[byte_i] >> (7 - (bit_idx & 7))) & 1;
        ++bit_idx;
        return b;
    }
    inline int decode(const uint32_t* cdf, int V) {
        uint64_t total = cdf[V];
        uint64_t rng = high - low + 1;
        uint64_t scaled = ((code - low + 1) * total - 1) / rng;
        // Binary search in cdf[0..V]
        int lo_i = 0, hi_i = V;
        while (lo_i + 1 < hi_i) {
            int mid = (lo_i + hi_i) >> 1;
            if (cdf[mid] <= scaled) lo_i = mid;
            else hi_i = mid;
        }
        int sym = lo_i;
        high = low + (rng * cdf[sym + 1]) / total - 1;
        low  = low + (rng * cdf[sym]) / total;
        for (;;) {
            if (high < HALF) {
                low = (low << 1) & MASK;
                high = ((high << 1) | 1) & MASK;
                code = ((code << 1) | read_bit()) & MASK;
            } else if (low >= HALF) {
                low = ((low - HALF) << 1) & MASK;
                high = (((high - HALF) << 1) | 1) & MASK;
                code = (((code - HALF) << 1) | read_bit()) & MASK;
            } else if (low >= QUARTER && high < 3 * QUARTER) {
                low = ((low - QUARTER) << 1) & MASK;
                high = (((high - QUARTER) << 1) | 1) & MASK;
                code = (((code - QUARTER) << 1) | read_bit()) & MASK;
            } else break;
        }
        return sym;
    }
};

static inline void probs_to_cdf(const float* p, uint32_t* cdf, int V = 256, uint32_t total = 65536) {
    uint32_t rem = total - (uint32_t)V;
    uint32_t sum = 0;
    int best_i = 0;
    float best_p = -1.0f;
    uint32_t freqs[256];
    for (int i = 0; i < V; ++i) {
        float pi = p[i];
        if (pi > best_p) { best_p = pi; best_i = i; }
        uint32_t f = 1U + (uint32_t)(pi * (float)rem);
        freqs[i] = f;
        sum += f;
    }
    if (sum < total) freqs[best_i] += (total - sum);
    else if (sum > total) {
        uint32_t diff = sum - total;
        if (freqs[best_i] > diff + 1) freqs[best_i] -= diff;
        else {
            for (int i = 0; i < V && diff > 0; ++i) {
                if (freqs[i] > 1) { uint32_t take = std::min(diff, freqs[i] - 1); freqs[i] -= take; diff -= take; }
            }
        }
    }
    cdf[0] = 0;
    for (int i = 0; i < V; ++i) cdf[i + 1] = cdf[i] + freqs[i];
}

// ============================================================================
// 2. CMIX-LITE STATISTICAL ENGINE: PPM(0..6) + LONGEST-MATCH MODEL
// ============================================================================
struct CtxSlot {
    static constexpr int CAP = 12;
    uint32_t tag = 0;
    uint16_t total = 0;
    uint8_t n = 0;
    uint8_t syms[CAP];
    uint16_t cnts[CAP];

    inline void reset(uint32_t new_tag) { tag = new_tag; total = 0; n = 0; }
    inline void add(uint8_t sym) {
        for (int i = 0; i < n; ++i) {
            if (syms[i] == sym) {
                cnts[i] += 2;
                total += 2;
                if (total > 2048) {
                    total = 0;
                    for (int j = 0; j < n; ++j) { cnts[j] = (uint16_t)((cnts[j] + 1) >> 1); total += cnts[j]; }
                }
                // Move-to-front heuristic for fast lookup
                if (i > 0 && cnts[i] > cnts[i - 1]) {
                    std::swap(syms[i], syms[i - 1]);
                    std::swap(cnts[i], cnts[i - 1]);
                }
                return;
            }
        }
        if (n < CAP) {
            syms[n] = sym;
            cnts[n] = 2;
            total += 2;
            ++n;
        } else {
            // Replace smallest count entry
            int min_i = CAP - 1;
            total = (uint16_t)(total - cnts[min_i] + 2);
            syms[min_i] = sym;
            cnts[min_i] = 2;
        }
    }
};

struct CmixLite {
    static constexpr int HBITS = 18;
    static constexpr uint32_t HMASK = (1U << HBITS) - 1;
    static constexpr int MBITS = 19;
    static constexpr uint32_t MMASK = (1U << MBITS) - 1;

    // Order-0 & Order-1 exact dense tables
    uint32_t ord0[256];
    uint32_t ord0_tot = 256;
    uint16_t ord1[256][256];
    uint32_t ord1_tot[256];

    // Order-2..6 hashed PPM tables
    std::vector<CtxSlot> tables[5]; // idx 0..4 => Order 2..6

    // History buffer & Longest-Match hash tables (4-byte and 7-byte suffix hashes)
    std::vector<uint8_t> hist;
    std::vector<int32_t> match4;
    std::vector<int32_t> match7;

    CmixLite() {
        for (int i = 0; i < 256; ++i) {
            ord0[i] = 1;
            ord1_tot[i] = 0;
            for (int j = 0; j < 256; ++j) ord1[i][j] = 0;
        }
        for (int o = 0; o < 5; ++o) tables[o].assign(1U << HBITS, CtxSlot{});
        match4.assign(1U << MBITS, -1);
        match7.assign(1U << MBITS, -1);
        hist.reserve(256 * 1024);
    }

    static inline uint64_t hash_ctx(const uint8_t* h, size_t n, int order) {
        uint64_t x = 0x9e3779b97f4a7c15ULL ^ (uint64_t)order * 0xbf58476d1ce4e5b9ULL;
        for (int i = 0; i < order; ++i) {
            x ^= (uint64_t)h[n - 1 - i] + 0x9e3779b97f4a7c15ULL + (x << 6) + (x >> 2);
        }
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27; x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return x;
    }

    // Outputs log-probabilities lp_ppm[256], lp_match[256], and returns match_len (0 if none)
    int predict(float* lp_ppm, float* lp_match) const {
        const size_t n = hist.size();
        float p_ppm[256];
        // Base Order-0 distribution
        float inv0 = 1.0f / (float)ord0_tot;
        for (int i = 0; i < 256; ++i) p_ppm[i] = (float)ord0[i] * inv0;

        // Interpolate Order-1
        if (n >= 1) {
            uint8_t prev = hist[n - 1];
            uint32_t t1 = ord1_tot[prev];
            if (t1 > 0) {
                float esc = 12.0f / ((float)t1 + 12.0f);
                float scale = (1.0f - esc) / (float)t1;
                const uint16_t* row = ord1[prev];
                for (int i = 0; i < 256; ++i) p_ppm[i] = esc * p_ppm[i] + scale * (float)row[i];
            }
        }

        // Interpolate Order-2..6 via PPM-D escape blending
        const float alpha_ord[5] = { 1.0f, 0.9f, 0.8f, 0.7f, 0.65f };
        for (int o = 0; o < 5; ++o) {
            int ord = o + 2;
            if ((int)n < ord) break;
            uint64_t hv = hash_ctx(hist.data(), n, ord);
            uint32_t idx = (uint32_t)(hv & HMASK);
            uint32_t tag = (uint32_t)(hv >> 32) | 1U;
            const CtxSlot& sl = tables[o][idx];
            if (sl.tag == tag && sl.total > 0) {
                float esc = (alpha_ord[o] * (float)(sl.n + 1)) / ((float)sl.total + alpha_ord[o] * (float)(sl.n + 1));
                float scale = (1.0f - esc) / (float)sl.total;
                for (int i = 0; i < 256; ++i) p_ppm[i] *= esc;
                for (int i = 0; i < sl.n; ++i) p_ppm[sl.syms[i]] += scale * (float)sl.cnts[i];
            }
        }

        // Normalize & log
        float sp = 0.0f;
        for (int i = 0; i < 256; ++i) { if (p_ppm[i] < 1e-7f) p_ppm[i] = 1e-7f; sp += p_ppm[i]; }
        float inv_sp = 1.0f / sp;
        for (int i = 0; i < 256; ++i) lp_ppm[i] = logf(p_ppm[i] * inv_sp);

        // Longest-Match Model (check 7-byte hash first, then 4-byte hash)
        int match_len = 0;
        int match_pred = -1;
        auto check_pos = [&](int32_t p) {
            if (p < 0 || (size_t)p >= n) return;
            int len = 0;
            int max_l = std::min(64, (int)p);
            while (len < max_l && hist[n - 1 - len] == hist[p - 1 - len]) ++len;
            if (len >= 4 && len > match_len) {
                match_len = len;
                match_pred = hist[p];
            }
        };
        if (n >= 7) {
            uint64_t h7 = hash_ctx(hist.data(), n, 7);
            check_pos(match7[h7 & MMASK]);
        }
        if (n >= 4) {
            uint64_t h4 = hash_ctx(hist.data(), n, 4);
            check_pos(match4[h4 & MMASK]);
        }

        if (match_len >= 4 && match_pred >= 0) {
            // Confidence increases smoothly with exact match length
            float conf = 1.0f - 1.0f / (1.0f + 0.35f * (float)(match_len - 2) * (float)(match_len - 2));
            if (conf > 0.985f) conf = 0.985f;
            float lp_hit = logf(conf);
            float lp_other = logf((1.0f - conf) / 255.0f);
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
        // Update Order-0
        ord0[sym] += 2;
        ord0_tot += 2;
        if (ord0_tot > 65536) {
            ord0_tot = 0;
            for (int i = 0; i < 256; ++i) { ord0[i] = (ord0[i] + 1) >> 1; ord0_tot += ord0[i]; }
        }
        // Update Order-1
        if (n >= 1) {
            uint8_t prev = hist[n - 1];
            ord1[prev][sym] += 2;
            ord1_tot[prev] += 2;
            if (ord1_tot[prev] > 16384) {
                uint32_t t = 0;
                for (int i = 0; i < 256; ++i) { ord1[prev][i] >>= 1; t += ord1[prev][i]; }
                ord1_tot[prev] = t;
            }
        }
        // Update Order-2..6
        for (int o = 0; o < 5; ++o) {
            int ord = o + 2;
            if ((int)n < ord) break;
            uint64_t hv = hash_ctx(hist.data(), n, ord);
            uint32_t idx = (uint32_t)(hv & HMASK);
            uint32_t tag = (uint32_t)(hv >> 32) | 1U;
            CtxSlot& sl = tables[o][idx];
            if (sl.tag != tag) sl.reset(tag);
            sl.add(sym);
        }
        // Update Match tables to point to position n (where sym sits!)
        if (n >= 7) {
            uint64_t h7 = hash_ctx(hist.data(), n, 7);
            match7[h7 & MMASK] = (int32_t)n;
        }
        if (n >= 4) {
            uint64_t h4 = hash_ctx(hist.data(), n, 4);
            match4[h4 & MMASK] = (int32_t)n;
        }
        hist.push_back(sym);
    }
};

// ============================================================================
// 3. ONLINE CONTEXT-ADAPTIVE LOG-LINEAR MIXER (EXACT CONVEX SGD)
// ============================================================================
struct OnlineMixer {
    // 16 contexts: (match_bucket 0..3) x (prev_byte_class 0..3)
    float w[16][3]; // weights for [ppm, match, neural]
    bool has_neural;

    explicit OnlineMixer(bool neural_on) : has_neural(neural_on) {
        for (int c = 0; c < 16; ++c) {
            int mb = c & 3;
            w[c][0] = 0.85f;
            w[c][1] = (mb == 0) ? 0.0f : (mb == 1 ? 0.35f : 0.70f);
            w[c][2] = neural_on ? 0.55f : 0.0f;
        }
    }

    static inline int get_ctx(int match_len, uint8_t prev) {
        int mb = (match_len < 4) ? 0 : (match_len < 7 ? 1 : (match_len < 12 ? 2 : 3));
        int pb = (prev >= 128) ? 3 : ((prev == ' ' || prev == '\n') ? 1 : ((prev == '<' || prev == '>' || prev == '[' || prev == ']') ? 2 : 0));
        return (pb << 2) | mb;
    }

    inline void mix(int ctx, const float* lp_ppm, const float* lp_match, const float* lp_nn, float* p_out) const {
        float w0 = w[ctx][0], w1 = w[ctx][1], w2 = has_neural ? w[ctx][2] : 0.0f;
        float logits[256];
        float mx = -1e30f;
        for (int i = 0; i < 256; ++i) {
            float v = w0 * lp_ppm[i] + w1 * lp_match[i] + (has_neural ? w2 * lp_nn[i] : 0.0f);
            logits[i] = v;
            if (v > mx) mx = v;
        }
        float sum = 0.0f;
        for (int i = 0; i < 256; ++i) { p_out[i] = expf(logits[i] - mx); sum += p_out[i]; }
        float inv = 1.0f / sum;
        for (int i = 0; i < 256; ++i) p_out[i] *= inv;
    }

    inline void update(int ctx, uint8_t sym, const float* p_mix, const float* lp_ppm, const float* lp_match, const float* lp_nn) {
        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f;
        for (int i = 0; i < 256; ++i) {
            float pi = p_mix[i];
            e0 += pi * lp_ppm[i];
            e1 += pi * lp_match[i];
            if (has_neural) e2 += pi * lp_nn[i];
        }
        const float lr = 0.025f;
        w[ctx][0] = std::clamp(w[ctx][0] - lr * (e0 - lp_ppm[sym]), 0.05f, 2.0f);
        if ((ctx & 3) > 0) w[ctx][1] = std::clamp(w[ctx][1] - lr * (e1 - lp_match[sym]), 0.0f, 2.0f);
        if (has_neural) w[ctx][2] = std::clamp(w[ctx][2] - lr * (e2 - lp_nn[sym]), 0.0f, 2.0f);
    }
};

// ============================================================================
// 4. ARM64 NEON INT8 SDOT PURE CARTAN-SO(16) ENGINE (VERIFIED IN DISCOVERY #30)
// ============================================================================
struct LinearINT8 {
    int in_f, in_pad, out_f;
    std::vector<int8_t> wq;
    std::vector<float> scale, bias, wf;
};
static inline int pad16(int n) { return (n + 15) & ~15; }
static void read_exact(FILE* f, void* dst, size_t nbytes) {
    if (fread(dst, 1, nbytes, f) != nbytes) { fprintf(stderr, "Unexpected EOF\n"); exit(1); }
}
static LinearINT8 load_linear(FILE* f, int in_f, int out_f, bool has_bias) {
    LinearINT8 m; m.in_f = in_f; m.in_pad = pad16(in_f); m.out_f = out_f;
    m.wq.assign((size_t)out_f * m.in_pad, 0);
    m.wf.assign((size_t)out_f * m.in_pad, 0.0f);
    m.scale.resize(out_f);
    std::vector<float> row(in_f);
    for (int r = 0; r < out_f; ++r) {
        read_exact(f, row.data(), (size_t)in_f * sizeof(float));
        float amax = 0.0f;
        for (int c = 0; c < in_f; ++c) { amax = std::max(amax, fabsf(row[c])); m.wf[(size_t)r * m.in_pad + c] = row[c]; }
        float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        float inv = 1.0f / sc; m.scale[r] = sc;
        int8_t* dst = m.wq.data() + (size_t)r * m.in_pad;
        for (int c = 0; c < in_f; ++c) {
            int q = std::clamp((int)lrintf(row[c] * inv), -127, 127);
            dst[c] = (int8_t)q;
        }
    }
    if (has_bias) { m.bias.resize(out_f); read_exact(f, m.bias.data(), (size_t)out_f * sizeof(float)); }
    return m;
}
static inline float quantize_vec_neon(const float* __restrict x, int n, int n_pad, int8_t* __restrict xq) {
    float32x4_t vmax = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + i)));
    float amax = vmaxvq_f32(vmax);
    for (; i < n; ++i) amax = std::max(amax, fabsf(x[i]));
    float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    float32x4_t vinv = vdupq_n_f32(1.0f / sc);
    i = 0;
    for (; i + 16 <= n; i += 16) {
        int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i), vinv));
        int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv));
        int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 8), vinv));
        int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv));
        int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
        vst1q_s8(xq + i, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
    }
    float inv = 1.0f / sc;
    for (; i < n; ++i) xq[i] = (int8_t)std::clamp((int)lrintf(x[i] * inv), -127, 127);
    for (; i < n_pad; ++i) xq[i] = 0;
    return sc;
}
static inline void gemv_int8_neon(const LinearINT8& m, const int8_t* __restrict xq, float xsc, float* __restrict y) {
    const int K = m.in_pad, M = m.out_f;
    const int8_t* W = m.wq.data();
    const float* sc = m.scale.data();
    const float* bi = m.bias.empty() ? nullptr : m.bias.data();
    int r = 0;
    for (; r + 4 <= M; r += 4) {
        const int8_t *w0 = W + (size_t)r * K, *w1 = w0 + K, *w2 = w1 + K, *w3 = w2 + K;
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
        int c = 0;
        for (; c + 32 <= K; c += 32) {
            int8x16_t vx0 = vld1q_s8(xq + c), vx1 = vld1q_s8(xq + c + 16);
            a0 = vdotq_s32(vdotq_s32(a0, vld1q_s8(w0 + c), vx0), vld1q_s8(w0 + c + 16), vx1);
            a1 = vdotq_s32(vdotq_s32(a1, vld1q_s8(w1 + c), vx0), vld1q_s8(w1 + c + 16), vx1);
            a2 = vdotq_s32(vdotq_s32(a2, vld1q_s8(w2 + c), vx0), vld1q_s8(w2 + c + 16), vx1);
            a3 = vdotq_s32(vdotq_s32(a3, vld1q_s8(w3 + c), vx0), vld1q_s8(w3 + c + 16), vx1);
        }
        for (; c < K; c += 16) {
            int8x16_t vx = vld1q_s8(xq + c);
            a0 = vdotq_s32(a0, vld1q_s8(w0 + c), vx); a1 = vdotq_s32(a1, vld1q_s8(w1 + c), vx);
            a2 = vdotq_s32(a2, vld1q_s8(w2 + c), vx); a3 = vdotq_s32(a3, vld1q_s8(w3 + c), vx);
        }
        float s0 = (float)vaddvq_s32(a0) * (sc[r] * xsc), s1 = (float)vaddvq_s32(a1) * (sc[r+1] * xsc);
        float s2 = (float)vaddvq_s32(a2) * (sc[r+2] * xsc), s3 = (float)vaddvq_s32(a3) * (sc[r+3] * xsc);
        if (bi) { s0 += bi[r]; s1 += bi[r+1]; s2 += bi[r+2]; s3 += bi[r+3]; }
        y[r] = s0; y[r+1] = s1; y[r+2] = s2; y[r+3] = s3;
    }
    for (; r < M; ++r) {
        const int8_t* w0 = W + (size_t)r * K;
        int32x4_t a0 = vdupq_n_s32(0);
        for (int c = 0; c < K; c += 16) a0 = vdotq_s32(a0, vld1q_s8(w0 + c), vld1q_s8(xq + c));
        float val = (float)vaddvq_s32(a0) * (sc[r] * xsc);
        if (bi) val += bi[r];
        y[r] = val;
    }
}
static inline void gemv_fp32_neon(const LinearINT8& m, const float* __restrict x, float* __restrict y) {
    const int K = m.in_pad, M = m.out_f;
    const float* W = m.wf.data();
    const float* bi = m.bias.empty() ? nullptr : m.bias.data();
    for (int r = 0; r < M; ++r) {
        const float* w0 = W + (size_t)r * K;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        for (int c = 0; c < K; c += 4) a0 = vfmaq_f32(a0, vld1q_f32(w0 + c), vld1q_f32(x + c));
        float val = vaddvq_f32(a0);
        if (bi) val += bi[r];
        y[r] = val;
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
    float s = sqrtf(vaddvq_f32(a));
    float32x4_t inv = vdupq_n_f32(1.0f / (s > 1e-6f ? s : 1e-6f));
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

struct BlockW {
    std::vector<float> n1, n2;
    LinearINT8 qkv, u1_p, u2_p, g_p, out_p, wu, wv, wo;
};

struct SO16Engine {
    int vocab, d, L, nh, k, ds, hd, d_pad, ds_pad, hd_pad;
    bool use_int8 = true;
    std::vector<float> tok, nf, states, x, xn, tmp_d, qkv_buf, u1_buf, u2_buf, g_buf, y_buf, u_buf, v_buf, logits;
    std::vector<int8_t> xq_d, xq_ds, xq_hd;
    LinearINT8 head;
    std::vector<BlockW> blocks;

    void load(const std::string& path, bool int8_mode) {
        use_int8 = int8_mode;
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) { fprintf(stderr, "Cannot open weights %s\n", path.c_str()); exit(1); }
        int32_t hdr[6]; read_exact(f, hdr, sizeof(hdr));
        vocab = hdr[0]; d = hdr[1]; L = hdr[2]; nh = hdr[3]; k = hdr[4]; hd = hdr[5];
        ds = nh * k; d_pad = pad16(d); ds_pad = pad16(ds); hd_pad = pad16(hd);
        tok.resize((size_t)vocab * d); read_exact(f, tok.data(), tok.size() * sizeof(float));

        head.in_f = d; head.in_pad = d_pad; head.out_f = vocab;
        head.wq.assign((size_t)vocab * d_pad, 0); head.wf.assign((size_t)vocab * d_pad, 0.0f); head.scale.resize(vocab);
        for (int r = 0; r < vocab; ++r) {
            const float* row = tok.data() + (size_t)r * d;
            float amax = 0.0f;
            for (int c = 0; c < d; ++c) { amax = std::max(amax, fabsf(row[c])); head.wf[(size_t)r * d_pad + c] = row[c]; }
            float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f; float inv = 1.0f / sc; head.scale[r] = sc;
            for (int c = 0; c < d; ++c) head.wq[(size_t)r * d_pad + c] = (int8_t)std::clamp((int)lrintf(row[c] * inv), -127, 127);
        }
        blocks.resize(L);
        for (int li = 0; li < L; ++li) {
            auto& b = blocks[li];
            b.n1.resize(d); read_exact(f, b.n1.data(), d * sizeof(float));
            b.qkv = load_linear(f, d, 3 * ds, false); b.u1_p = load_linear(f, d, ds, false);
            b.u2_p = load_linear(f, d, ds, false); b.g_p = load_linear(f, d, ds, true);
            b.out_p = load_linear(f, ds, d, false);
            b.n2.resize(d); read_exact(f, b.n2.data(), d * sizeof(float));
            b.wu = load_linear(f, d, hd, false); b.wv = load_linear(f, d, hd, false); b.wo = load_linear(f, hd, d, false);
        }
        nf.resize(d); read_exact(f, nf.data(), d * sizeof(float));
        fclose(f);

        states.assign((size_t)L * nh * k * k, 0.0f);
        x.assign(d_pad, 0.0f); xn.assign(d_pad, 0.0f); tmp_d.assign(d_pad, 0.0f);
        qkv_buf.resize(3 * ds); u1_buf.resize(ds); u2_buf.resize(ds); g_buf.resize(ds); y_buf.assign(ds_pad, 0.0f);
        u_buf.assign(hd_pad, 0.0f); v_buf.assign(hd_pad, 0.0f); logits.resize(vocab);
        xq_d.assign(d_pad, 0); xq_ds.assign(ds_pad, 0); xq_hd.assign(hd_pad, 0);
    }

    void reset() { std::fill(states.begin(), states.end(), 0.0f); }

    void step_logprobs(uint8_t tok_id, float* lp_out) {
        memcpy(x.data(), tok.data() + (size_t)tok_id * d, d * sizeof(float));
        for (int li = 0; li < L; ++li) {
            const auto& b = blocks[li];
            rmsnorm_neon(x.data(), b.n1.data(), xn.data(), d);
            if (use_int8) {
                float xsc = quantize_vec_neon(xn.data(), d, d_pad, xq_d.data());
                gemv_int8_neon(b.qkv, xq_d.data(), xsc, qkv_buf.data());
                gemv_int8_neon(b.u1_p, xq_d.data(), xsc, u1_buf.data());
                gemv_int8_neon(b.u2_p, xq_d.data(), xsc, u2_buf.data());
                gemv_int8_neon(b.g_p, xq_d.data(), xsc, g_buf.data());
            } else {
                gemv_fp32_neon(b.qkv, xn.data(), qkv_buf.data());
                gemv_fp32_neon(b.u1_p, xn.data(), u1_buf.data());
                gemv_fp32_neon(b.u2_p, xn.data(), u2_buf.data());
                gemv_fp32_neon(b.g_p, xn.data(), g_buf.data());
            }
            for (int i = 0; i < ds; ++i) g_buf[i] = 1.0f / (1.0f + expf(-g_buf[i]));
            float* S_l = states.data() + (size_t)li * nh * 256;
            for (int h = 0; h < nh; ++h) {
                float *kh = qkv_buf.data() + ds + h * 16, *u1h = u1_buf.data() + h * 16, *u2h = u2_buf.data() + h * 16;
                l2_norm16(kh); l2_norm16(u1h); l2_norm16(u2h);
                cartan_so16_head(S_l + h * 256, qkv_buf.data() + h * 16, kh, qkv_buf.data() + 2 * ds + h * 16, g_buf.data() + h * 16, u1h, u2h, y_buf.data() + h * 16);
            }
            if (use_int8) {
                float ysc = quantize_vec_neon(y_buf.data(), ds, ds_pad, xq_ds.data());
                gemv_int8_neon(b.out_p, xq_ds.data(), ysc, tmp_d.data());
            } else gemv_fp32_neon(b.out_p, y_buf.data(), tmp_d.data());
            for (int i = 0; i < d; i += 4) vst1q_f32(x.data() + i, vaddq_f32(vld1q_f32(x.data() + i), vld1q_f32(tmp_d.data() + i)));

            rmsnorm_neon(x.data(), b.n2.data(), xn.data(), d);
            if (use_int8) {
                float xsc = quantize_vec_neon(xn.data(), d, d_pad, xq_d.data());
                gemv_int8_neon(b.wu, xq_d.data(), xsc, u_buf.data());
                gemv_int8_neon(b.wv, xq_d.data(), xsc, v_buf.data());
            } else {
                gemv_fp32_neon(b.wu, xn.data(), u_buf.data());
                gemv_fp32_neon(b.wv, xn.data(), v_buf.data());
            }
            for (int i = 0; i < hd_pad; i += 4) vst1q_f32(u_buf.data() + i, vmulq_f32(vld1q_f32(u_buf.data() + i), vld1q_f32(v_buf.data() + i)));
            for (int i = hd; i < hd_pad; ++i) u_buf[i] = 0.0f;
            if (use_int8) {
                float usc = quantize_vec_neon(u_buf.data(), hd, hd_pad, xq_hd.data());
                gemv_int8_neon(b.wo, xq_hd.data(), usc, tmp_d.data());
            } else gemv_fp32_neon(b.wo, u_buf.data(), tmp_d.data());
            for (int i = 0; i < d; i += 4) vst1q_f32(x.data() + i, vaddq_f32(vld1q_f32(x.data() + i), vld1q_f32(tmp_d.data() + i)));
        }
        rmsnorm_neon(x.data(), nf.data(), xn.data(), d);
        if (use_int8) {
            float xsc = quantize_vec_neon(xn.data(), d, d_pad, xq_d.data());
            gemv_int8_neon(head, xq_d.data(), xsc, logits.data());
        } else gemv_fp32_neon(head, xn.data(), logits.data());

        float mx = logits[0];
        for (int i = 1; i < 256; ++i) if (logits[i] > mx) mx = logits[i];
        float sum = 0.0f;
        for (int i = 0; i < 256; ++i) sum += expf(logits[i] - mx);
        float lse = mx + logf(sum);
        for (int i = 0; i < 256; ++i) lp_out[i] = logits[i] - lse;
    }
};

static std::vector<uint8_t> read_file_bytes(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path.c_str()); exit(1); }
    fseek(f, 0, SEEK_END); size_t n = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf(n);
    if (n > 0) read_exact(f, buf.data(), n);
    fclose(f);
    return buf;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage:\n"
                        "  %s encode_stat   <fx_in.bin> <out.cso> [warmup_fx.bin]\n"
                        "  %s decode_stat   <in.cso> <fx_out.bin> [warmup_fx.bin]\n"
                        "  %s encode_neon   <weights.bin> <fx_in.bin> <out.cso> <int8|fp32> [warmup_fx.bin]\n"
                        "  %s decode_neon   <weights.bin> <in.cso> <fx_out.bin> <int8|fp32> [warmup_fx.bin]\n"
                        "  %s encode_ext    <fx_in.bin> <ext_logprobs.f32> <out.cso> [warmup_fx.bin]\n",
                        argv[0], argv[0], argv[0], argv[0], argv[0]);
        return 1;
    }
    std::string cmd = argv[1];

    auto warm_cmix = [&](CmixLite& cmix, const std::string& warm_path) {
        if (warm_path.empty()) return;
        auto wb = read_file_bytes(warm_path);
        for (uint8_t b : wb) cmix.update(b);
    };

    if (cmd == "encode_stat" || cmd == "decode_stat") {
        bool is_enc = (cmd == "encode_stat");
        std::string in_p = argv[2], out_p = argv[3];
        std::string warm_p = (argc >= 5) ? argv[4] : "";
        CmixLite cmix; warm_cmix(cmix, warm_p);
        OnlineMixer mixer(false);
        float lp_ppm[256], lp_match[256], lp_dummy[256] = {0}, p_mix[256];
        uint32_t cdf[257];
        auto t0 = std::chrono::steady_clock::now();

        if (is_enc) {
            auto inp = read_file_bytes(in_p);
            ArithEncoder enc;
            for (size_t i = 0; i < inp.size(); ++i) {
                int ml = cmix.predict(lp_ppm, lp_match);
                uint8_t prev = cmix.hist.empty() ? 0 : cmix.hist.back();
                int ctx = OnlineMixer::get_ctx(ml, prev);
                mixer.mix(ctx, lp_ppm, lp_match, lp_dummy, p_mix);
                probs_to_cdf(p_mix, cdf);
                uint8_t sym = inp[i];
                enc.encode(cdf[sym], cdf[sym + 1], 65536);
                mixer.update(ctx, sym, p_mix, lp_ppm, lp_match, lp_dummy);
                cmix.update(sym);
            }
            enc.finish();
            FILE* f = fopen(out_p.c_str(), "wb");
            uint32_t n32 = (uint32_t)inp.size();
            fwrite(&n32, 4, 1, f);
            fwrite(enc.out.data(), 1, enc.out.size(), f);
            fclose(f);
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("STAT_ENC FX_BYTES=%zu CSO_BYTES=%zu SEC=%.4f FX_BPS=%.1f\n", inp.size(), enc.out.size() + 4, sec, (double)inp.size() / sec);
        } else {
            auto blob = read_file_bytes(in_p);
            uint32_t n32 = 0; memcpy(&n32, blob.data(), 4);
            ArithDecoder dec(blob.data() + 4, blob.size() - 4);
            std::vector<uint8_t> out(n32);
            for (uint32_t i = 0; i < n32; ++i) {
                int ml = cmix.predict(lp_ppm, lp_match);
                uint8_t prev = cmix.hist.empty() ? 0 : cmix.hist.back();
                int ctx = OnlineMixer::get_ctx(ml, prev);
                mixer.mix(ctx, lp_ppm, lp_match, lp_dummy, p_mix);
                probs_to_cdf(p_mix, cdf);
                uint8_t sym = (uint8_t)dec.decode(cdf, 256);
                out[i] = sym;
                mixer.update(ctx, sym, p_mix, lp_ppm, lp_match, lp_dummy);
                cmix.update(sym);
            }
            FILE* f = fopen(out_p.c_str(), "wb"); fwrite(out.data(), 1, out.size(), f); fclose(f);
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("STAT_DEC FX_BYTES=%u SEC=%.4f FX_BPS=%.1f\n", n32, sec, (double)n32 / sec);
        }
        return 0;
    }

    if (cmd == "encode_neon" || cmd == "decode_neon") {
        bool is_enc = (cmd == "encode_neon");
        std::string w_p = argv[2], in_p = argv[3], out_p = argv[4];
        bool use_int8 = (std::string(argv[5]) == "int8");
        std::string warm_p = (argc >= 7) ? argv[6] : "";

        SO16Engine eng; eng.load(w_p, use_int8);
        CmixLite cmix; warm_cmix(cmix, warm_p);
        OnlineMixer mixer(true);

        float lp_ppm[256], lp_match[256], lp_nn[256], p_mix[256];
        uint32_t cdf[257];
        for (int i = 0; i < 256; ++i) lp_nn[i] = logf(1.0f / 256.0f);

        auto t0 = std::chrono::steady_clock::now();
        if (is_enc) {
            auto inp = read_file_bytes(in_p);
            ArithEncoder enc;
            for (size_t i = 0; i < inp.size(); ++i) {
                int ml = cmix.predict(lp_ppm, lp_match);
                uint8_t prev = cmix.hist.empty() ? 0 : cmix.hist.back();
                int ctx = OnlineMixer::get_ctx(ml, prev);
                mixer.mix(ctx, lp_ppm, lp_match, lp_nn, p_mix);
                probs_to_cdf(p_mix, cdf);
                uint8_t sym = inp[i];
                enc.encode(cdf[sym], cdf[sym + 1], 65536);
                mixer.update(ctx, sym, p_mix, lp_ppm, lp_match, lp_nn);
                cmix.update(sym);
                eng.step_logprobs(sym, lp_nn);
            }
            enc.finish();
            FILE* f = fopen(out_p.c_str(), "wb");
            uint32_t n32 = (uint32_t)inp.size();
            fwrite(&n32, 4, 1, f);
            fwrite(enc.out.data(), 1, enc.out.size(), f);
            fclose(f);
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("NEON_ENC MODE=%s FX_BYTES=%zu CSO_BYTES=%zu SEC=%.4f FX_BPS=%.1f\n",
                   use_int8 ? "int8" : "fp32", inp.size(), enc.out.size() + 4, sec, (double)inp.size() / sec);
        } else {
            auto blob = read_file_bytes(in_p);
            uint32_t n32 = 0; memcpy(&n32, blob.data(), 4);
            ArithDecoder dec(blob.data() + 4, blob.size() - 4);
            std::vector<uint8_t> out(n32);
            for (uint32_t i = 0; i < n32; ++i) {
                int ml = cmix.predict(lp_ppm, lp_match);
                uint8_t prev = cmix.hist.empty() ? 0 : cmix.hist.back();
                int ctx = OnlineMixer::get_ctx(ml, prev);
                mixer.mix(ctx, lp_ppm, lp_match, lp_nn, p_mix);
                probs_to_cdf(p_mix, cdf);
                uint8_t sym = (uint8_t)dec.decode(cdf, 256);
                out[i] = sym;
                mixer.update(ctx, sym, p_mix, lp_ppm, lp_match, lp_nn);
                cmix.update(sym);
                eng.step_logprobs(sym, lp_nn);
            }
            FILE* f = fopen(out_p.c_str(), "wb"); fwrite(out.data(), 1, out.size(), f); fclose(f);
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("NEON_DEC MODE=%s FX_BYTES=%u SEC=%.4f FX_BPS=%.1f\n",
                   use_int8 ? "int8" : "fp32", n32, sec, (double)n32 / sec);
        }
        return 0;
    }

    if (cmd == "encode_ext") {
        std::string in_p = argv[2], lp_p = argv[3], out_p = argv[4];
        std::string warm_p = (argc >= 6) ? argv[5] : "";
        auto inp = read_file_bytes(in_p);
        FILE* lf = fopen(lp_p.c_str(), "rb");
        std::vector<float> ext_lp((size_t)inp.size() * 256);
        read_exact(lf, ext_lp.data(), ext_lp.size() * sizeof(float));
        fclose(lf);

        CmixLite cmix; warm_cmix(cmix, warm_p);
        OnlineMixer mixer(true);
        float lp_ppm[256], lp_match[256], p_mix[256];
        uint32_t cdf[257];
        ArithEncoder enc;
        for (size_t i = 0; i < inp.size(); ++i) {
            const float* lp_nn = ext_lp.data() + i * 256;
            int ml = cmix.predict(lp_ppm, lp_match);
            uint8_t prev = cmix.hist.empty() ? 0 : cmix.hist.back();
            int ctx = OnlineMixer::get_ctx(ml, prev);
            mixer.mix(ctx, lp_ppm, lp_match, lp_nn, p_mix);
            probs_to_cdf(p_mix, cdf);
            uint8_t sym = inp[i];
            enc.encode(cdf[sym], cdf[sym + 1], 65536);
            mixer.update(ctx, sym, p_mix, lp_ppm, lp_match, lp_nn);
            cmix.update(sym);
        }
        enc.finish();
        FILE* f = fopen(out_p.c_str(), "wb");
        uint32_t n32 = (uint32_t)inp.size();
        fwrite(&n32, 4, 1, f);
        fwrite(enc.out.data(), 1, enc.out.size(), f);
        fclose(f);
        printf("EXT_ENC FX_BYTES=%zu CSO_BYTES=%zu\n", inp.size(), enc.out.size() + 4);
        return 0;
    }

    fprintf(stderr, "Unknown command: %s\n", cmd.c_str());
    return 1;
}
