// Evidence for the E8 addendum in ../ERRATA.md. A copy of research/ternary_completeness_cpu.cpp as of the
// original snapshot, with four-row-blocked NEON FP32 and SDOT INT8 kernels added and checked against the
// original scalar ones on every input. Run on the weight export written by ternary_completeness_discovery.py:
//   clang++ -O3 -std=c++17 -mcpu=native errata/tc_fair_kernels.cpp -o tc_fair && ./tc_fair <export.txt>

// Discovery #50 (The Golden Jubilee ⊙): Why 1.58 Bits?
// The Ternary Completeness & Landauer-Yoneda Theorem
// Bare-Metal 1-Core C++17 ARM64 NEON 5-Precision Silicon Benchmark & Integer Orthogonality Engine
//
// Two Proving Engines in One Binary:
//   1. Exhaustive Exact Integer Orthogonality Census (O(k) intersect [-M, M]^{k x k} for k=1..6):
//      - Proves computationally that for EVERY k >= 2:
//          * b = 2 (binary {-1, +1}): ZERO exact orthogonal matrices (|O(k) cap {-1,+1}| = 0!)
//          * b = 3 (1.58b ternary {-1, 0, +1}): EXACTLY 2^k * k! = |B_k| signed permutation matrices!
//          * b = 5, 7, ..., inf: ZERO additional integer orthogonal matrices (saturates at b = 3!)
//   2. Apples-to-Apples 5-Precision Bare-Metal ARM64 NEON Benchmark (256 -> 64 -> 64 -> 64, 500K ops):
//      - Compares 1-Bit Binary (XNOR/sign), 1.58-Bit Ternary TL1 (vqtbl1q_s8), 4-Bit INT4,
//        8-Bit INT8 (vdotq/int16), and 32-Bit FP32 on the EXACT same 3-layer network!
//      - Verifies 2,000/2,000 bit-exact 1.58-Bit TL1 parity against Python!

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define USE_NEON_TL1 1
#endif

static inline uint8_t enc_pair(int8_t w0, int8_t w1) {
    return static_cast<uint8_t>((w0 + 1) * 3 + (w1 + 1)); // 0..8
}

struct MultiPrecLayer {
    int in_dim = 0, out_dim = 0;
    int32_t mul_q16 = 0;
    int clip_max = 63;
    std::vector<uint8_t> tl1_packed;     // 1.58-Bit TL1 (4 bits per 2 weights = 2 bits/w packed)
    std::vector<uint64_t> bin_packed;    // 1-Bit Binary (1 bit/w packed into uint64)
    std::vector<uint8_t> int4_packed;    // 4-Bit INT4 (2 weights per byte)
    std::vector<int8_t> w_i8;            // 8-Bit INT8 (row-major [out, in])
    std::vector<int8_t> w_col;           // col-major ternary [-1,0,+1]
    std::vector<int32_t> bias_q16;
    std::vector<float> fp_w, fp_b;
};

static MultiPrecLayer read_layer(std::istream& in) {
    MultiPrecLayer L;
    double alpha_f = 0.0;
    in >> L.in_dim >> L.out_dim >> L.mul_q16 >> L.clip_max >> alpha_f;
    L.w_col.assign(static_cast<size_t>(L.in_dim) * L.out_dim, 0);
    L.w_i8.assign(static_cast<size_t>(L.out_dim) * L.in_dim, 0);
    L.fp_w.assign(static_cast<size_t>(L.out_dim) * L.in_dim, 0.0f);
    L.bias_q16.resize(L.out_dim);
    L.fp_b.resize(L.out_dim);

    int words_per_row = (L.in_dim + 63) / 64;
    L.bin_packed.assign(static_cast<size_t>(L.out_dim) * words_per_row, 0ull);
    L.int4_packed.assign(static_cast<size_t>(L.out_dim) * (L.in_dim / 2), 0);

    for (int i = 0; i < L.out_dim; ++i) {
        for (int j = 0; j < L.in_dim; ++j) {
            int w; in >> w; // ternary in {-1, 0, +1}
            L.w_col[static_cast<size_t>(j) * L.out_dim + i] = static_cast<int8_t>(w);
            L.w_i8[static_cast<size_t>(i) * L.in_dim + j] = static_cast<int8_t>(w * 16);
            L.fp_w[static_cast<size_t>(i) * L.in_dim + j] = static_cast<float>(w * alpha_f);
            if (w >= 0) L.bin_packed[static_cast<size_t>(i) * words_per_row + (j >> 6)] |= (1ull << (j & 63));
            uint8_t q4 = static_cast<uint8_t>((w + 8) & 0x0F); // offset-8 signed int4
            size_t idx4 = static_cast<size_t>(i) * (L.in_dim / 2) + (j >> 1);
            if ((j & 1) == 0) L.int4_packed[idx4] |= q4;
            else              L.int4_packed[idx4] |= static_cast<uint8_t>(q4 << 4);
        }
    }
    for (int i = 0; i < L.out_dim; ++i) {
        int64_t bq; in >> bq;
        L.bias_q16[i] = static_cast<int32_t>(bq);
        L.fp_b[i] = static_cast<float>(static_cast<double>(bq - 32768) / (16.0 * 65536.0));
    }
    if ((L.in_dim & 1) == 0 && (L.out_dim & 63) == 0) {
        int K = L.in_dim / 2, O = L.out_dim;
        L.tl1_packed.assign(static_cast<size_t>(K) * (O / 2), 0);
        for (int k = 0; k < K; ++k) {
            for (int ob = 0; ob < O; ob += 32) {
                for (int r = 0; r < 16; ++r) {
                    uint8_t lo = enc_pair(L.w_col[(2 * k) * O + ob + r],      L.w_col[(2 * k + 1) * O + ob + r]);
                    uint8_t hi = enc_pair(L.w_col[(2 * k) * O + ob + 16 + r], L.w_col[(2 * k + 1) * O + ob + 16 + r]);
                    L.tl1_packed[static_cast<size_t>(k) * (O / 2) + (ob / 2) + r] = static_cast<uint8_t>(lo | (hi << 4));
                }
            }
        }
    }
    return L;
}

// --- 1.58-Bit Ternary TL1 ARM64 NEON vqtbl1q_s8 (ZERO multipliers!) ---
static inline void tl1_matvec(const MultiPrecLayer& L, const int8_t* __restrict__ x, int16_t* __restrict__ acc) {
    const int O = L.out_dim, I = L.in_dim;
#ifdef USE_NEON_TL1
    if (!L.tl1_packed.empty()) {
        const int K = I / 2;
        const uint8x16_t mask0f = vdupq_n_u8(0x0F);
        for (int ob = 0; ob < O; ob += 64) {
            int16x8_t a0 = vdupq_n_s16(0), a1 = vdupq_n_s16(0);
            int16x8_t a2 = vdupq_n_s16(0), a3 = vdupq_n_s16(0);
            int16x8_t a4 = vdupq_n_s16(0), a5 = vdupq_n_s16(0);
            int16x8_t a6 = vdupq_n_s16(0), a7 = vdupq_n_s16(0);
            for (int k = 0; k < K; ++k) {
                int8_t x0 = x[2 * k], x1 = x[2 * k + 1];
                if ((x0 | x1) == 0) continue;
                alignas(16) int8_t lut_arr[16] = {
                    int8_t(-x0 - x1), int8_t(-x0), int8_t(-x0 + x1),
                    int8_t(-x1),      int8_t(0),   int8_t(x1),
                    int8_t(x0 - x1),  int8_t(x0),  int8_t(x0 + x1),
                    0, 0, 0, 0, 0, 0, 0
                };
                int8x16_t lut = vld1q_s8(lut_arr);
                const uint8_t* __restrict__ pp = &L.tl1_packed[static_cast<size_t>(k) * (O / 2) + (ob / 2)];
                uint8x16_t b0 = vld1q_u8(pp);
                int8x16_t r0 = vqtbl1q_s8(lut, vandq_u8(b0, mask0f));
                int8x16_t r1 = vqtbl1q_s8(lut, vshrq_n_u8(b0, 4));
                a0 = vaddw_s8(a0, vget_low_s8(r0)); a1 = vaddw_high_s8(a1, r0);
                a2 = vaddw_s8(a2, vget_low_s8(r1)); a3 = vaddw_high_s8(a3, r1);
                uint8x16_t b1 = vld1q_u8(pp + 16);
                int8x16_t r2 = vqtbl1q_s8(lut, vandq_u8(b1, mask0f));
                int8x16_t r3 = vqtbl1q_s8(lut, vshrq_n_u8(b1, 4));
                a4 = vaddw_s8(a4, vget_low_s8(r2)); a5 = vaddw_high_s8(a5, r2);
                a6 = vaddw_s8(a6, vget_low_s8(r3)); a7 = vaddw_high_s8(a7, r3);
            }
            vst1q_s16(acc + ob + 0, a0);  vst1q_s16(acc + ob + 8, a1);
            vst1q_s16(acc + ob + 16, a2); vst1q_s16(acc + ob + 24, a3);
            vst1q_s16(acc + ob + 32, a4); vst1q_s16(acc + ob + 40, a5);
            vst1q_s16(acc + ob + 48, a6); vst1q_s16(acc + ob + 56, a7);
        }
        return;
    }
#endif
    for (int i = 0; i < O; ++i) acc[i] = 0;
    for (int j = 0; j < I; ++j) {
        int16_t v = x[j];
        if (v == 0) continue;
        const int8_t* __restrict__ wp = &L.w_col[static_cast<size_t>(j) * O];
        for (int i = 0; i < O; ++i) acc[i] += static_cast<int16_t>(wp[i] * v);
    }
}

static inline int run_net_tl1(
    const MultiPrecLayer& l1, const MultiPrecLayer& l2, const MultiPrecLayer& hd,
    const int8_t* x_in, int8_t* h1, int8_t* h2, int16_t* acc
) {
    tl1_matvec(l1, x_in, acc);
    for (int i = 0; i < l1.out_dim; ++i) {
        int32_t v = (static_cast<int32_t>(acc[i]) * l1.mul_q16 + l1.bias_q16[i]) >> 16;
        if (v < 0) v = 0; else if (v > l1.clip_max) v = l1.clip_max;
        h1[i] = static_cast<int8_t>(v);
    }
    tl1_matvec(l2, h1, acc);
    for (int i = 0; i < l2.out_dim; ++i) {
        int32_t v = (static_cast<int32_t>(acc[i]) * l2.mul_q16 + l2.bias_q16[i]) >> 16;
        if (v < 0) v = 0;
        v += h1[i];
        if (v > l2.clip_max) v = l2.clip_max;
        h2[i] = static_cast<int8_t>(v);
    }
    tl1_matvec(hd, h2, acc);
    int best = 0;
    int32_t bv = static_cast<int32_t>(acc[0]) * hd.mul_q16 + hd.bias_q16[0];
    for (int c = 1; c < hd.out_dim; ++c) {
        int32_t v = static_cast<int32_t>(acc[c]) * hd.mul_q16 + hd.bias_q16[c];
        if (v > bv) { bv = v; best = c; }
    }
    return best;
}

// --- 1-Bit Binary XNOR-Popcount ---
static inline int run_net_1bit(
    const MultiPrecLayer& l1, const MultiPrecLayer& l2, const MultiPrecLayer& hd,
    const uint64_t* x_bits
) {
    uint64_t h1_b = 0, h2_b = 0;
    int w1 = l1.in_dim / 64;
    for (int i = 0; i < l1.out_dim; ++i) {
        int s = 0;
        const uint64_t* wp = &l1.bin_packed[static_cast<size_t>(i) * w1];
        for (int k = 0; k < w1; ++k) s += __builtin_popcountll(~(wp[k] ^ x_bits[k]));
        if (s > l1.in_dim / 2) h1_b |= (1ull << i);
    }
    for (int i = 0; i < l2.out_dim; ++i) {
        int s = __builtin_popcountll(~(l2.bin_packed[i] ^ h1_b));
        if (s > 32) h2_b |= (1ull << i);
    }
    int best = 0, bv = -100000;
    for (int c = 0; c < hd.out_dim; ++c) {
        int s = __builtin_popcountll(~(hd.bin_packed[c] ^ h2_b));
        if (s > bv) { bv = s; best = c; }
    }
    return best;
}

// --- 4-Bit INT4 Packed ---
static inline int run_net_int4(
    const MultiPrecLayer& l1, const MultiPrecLayer& l2, const MultiPrecLayer& hd,
    const int8_t* x_in, int8_t* h1, int8_t* h2
) {
    auto mv4 = [](const MultiPrecLayer& L, const int8_t* x, int8_t* out, const int8_t* res) {
        const int K = L.in_dim / 2;
        for (int i = 0; i < L.out_dim; ++i) {
            const uint8_t* pp = &L.int4_packed[static_cast<size_t>(i) * K];
            int32_t s = 0;
            for (int k = 0; k < K; ++k) {
                uint8_t b = pp[k];
                int32_t w0 = static_cast<int32_t>(b & 0x0F) - 8;
                int32_t w1 = static_cast<int32_t>(b >> 4) - 8;
                s += w0 * x[2 * k] + w1 * x[2 * k + 1];
            }
            int32_t v = (s * L.mul_q16 + L.bias_q16[i]) >> 16;
            if (v < 0) v = 0;
            if (res) v += res[i];
            if (v > L.clip_max) v = L.clip_max;
            out[i] = static_cast<int8_t>(v);
        }
    };
    mv4(l1, x_in, h1, nullptr);
    mv4(l2, h1, h2, h1);
    int best = 0; int32_t bv = -2000000000;
    const int K = hd.in_dim / 2;
    for (int c = 0; c < hd.out_dim; ++c) {
        const uint8_t* pp = &hd.int4_packed[static_cast<size_t>(c) * K];
        int32_t s = 0;
        for (int k = 0; k < K; ++k) {
            uint8_t b = pp[k];
            s += (static_cast<int32_t>(b & 0x0F) - 8) * h2[2 * k]
               + (static_cast<int32_t>(b >> 4) - 8) * h2[2 * k + 1];
        }
        int32_t v = s * hd.mul_q16 + hd.bias_q16[c];
        if (v > bv) { bv = v; best = c; }
    }
    return best;
}

// --- 8-Bit INT8 ---
static inline int ref_int8(
    const MultiPrecLayer& l1, const MultiPrecLayer& l2, const MultiPrecLayer& hd,
    const int8_t* x_in, int8_t* h1, int8_t* h2
) {
    auto mv8 = [](const MultiPrecLayer& L, const int8_t* x, int8_t* out, const int8_t* res) {
        for (int i = 0; i < L.out_dim; ++i) {
            const int8_t* wp = &L.w_i8[static_cast<size_t>(i) * L.in_dim];
            int32_t s = 0;
            for (int j = 0; j < L.in_dim; ++j) s += static_cast<int32_t>(wp[j]) * x[j];
            int32_t v = ((s >> 4) * L.mul_q16 + L.bias_q16[i]) >> 16;
            if (v < 0) v = 0;
            if (res) v += res[i];
            if (v > L.clip_max) v = L.clip_max;
            out[i] = static_cast<int8_t>(v);
        }
    };
    mv8(l1, x_in, h1, nullptr);
    mv8(l2, h1, h2, h1);
    int best = 0; int32_t bv = -2000000000;
    for (int c = 0; c < hd.out_dim; ++c) {
        const int8_t* wp = &hd.w_i8[static_cast<size_t>(c) * hd.in_dim];
        int32_t s = 0;
        for (int j = 0; j < hd.in_dim; ++j) s += static_cast<int32_t>(wp[j]) * h2[j];
        int32_t v = (s >> 4) * hd.mul_q16 + hd.bias_q16[c];
        if (v > bv) { bv = v; best = c; }
    }
    return best;
}

// --- 32-Bit FP32 ---
static inline int ref_fp32(
    const MultiPrecLayer& l1, const MultiPrecLayer& l2, const MultiPrecLayer& hd,
    const float* x_in, float* h1, float* h2
) {
    for (int i = 0; i < l1.out_dim; ++i) {
        float s = l1.fp_b[i];
        const float* w = &l1.fp_w[static_cast<size_t>(i) * l1.in_dim];
        for (int j = 0; j < l1.in_dim; ++j) s += w[j] * x_in[j];
        h1[i] = (s > 0.0f) ? (s < 3.9375f ? s : 3.9375f) : 0.0f;
    }
    for (int i = 0; i < l2.out_dim; ++i) {
        float s = l2.fp_b[i];
        const float* w = &l2.fp_w[static_cast<size_t>(i) * l2.in_dim];
        for (int j = 0; j < l2.in_dim; ++j) s += w[j] * h1[j];
        float v = (s > 0.0f ? s : 0.0f) + h1[i];
        h2[i] = v < 3.9375f ? v : 3.9375f;
    }
    int best = 0; float bv = -1e30f;
    for (int c = 0; c < hd.out_dim; ++c) {
        float s = hd.fp_b[c];
        const float* w = &hd.fp_w[static_cast<size_t>(c) * hd.in_dim];
        for (int j = 0; j < hd.in_dim; ++j) s += w[j] * h2[j];
        if (s > bv) { bv = s; best = c; }
    }
    return best;
}


// 4 rows at a time, shared input loads
static inline void sdot_mv(const int8_t* W,const int8_t* x,int rows,int cols,int32_t* out){
    for(int i=0;i<rows;i+=4){
        const int8_t* w0=W+(size_t)i*cols,*w1=w0+cols,*w2=w1+cols,*w3=w2+cols;
        int32x4_t a0=vdupq_n_s32(0),a1=a0,a2=a0,a3=a0;
        for(int j=0;j<cols;j+=16){int8x16_t v=vld1q_s8(x+j);
            a0=vdotq_s32(a0,vld1q_s8(w0+j),v);a1=vdotq_s32(a1,vld1q_s8(w1+j),v);
            a2=vdotq_s32(a2,vld1q_s8(w2+j),v);a3=vdotq_s32(a3,vld1q_s8(w3+j),v);}
        out[i]=vaddvq_s32(a0);out[i+1]=vaddvq_s32(a1);out[i+2]=vaddvq_s32(a2);out[i+3]=vaddvq_s32(a3);
    }
}
static inline int run_net_int8(const MultiPrecLayer& l1,const MultiPrecLayer& l2,const MultiPrecLayer& hd,const int8_t* x,int8_t* h1,int8_t* h2){
    int32_t s[64];
    sdot_mv(l1.w_i8.data(),x,l1.out_dim,l1.in_dim,s);
    for(int i=0;i<l1.out_dim;++i){int32_t v=((s[i]>>4)*l1.mul_q16+l1.bias_q16[i])>>16;h1[i]=v<0?0:(v>l1.clip_max?l1.clip_max:v);}
    sdot_mv(l2.w_i8.data(),h1,l2.out_dim,l2.in_dim,s);
    for(int i=0;i<l2.out_dim;++i){int32_t v=((s[i]>>4)*l2.mul_q16+l2.bias_q16[i])>>16;if(v<0)v=0;v+=h1[i];h2[i]=v>l2.clip_max?l2.clip_max:v;}
    sdot_mv(hd.w_i8.data(),h2,hd.out_dim,hd.in_dim,s);
    int best=0;int32_t bv=-2000000000;
    for(int c=0;c<hd.out_dim;++c){int32_t v=(s[c]>>4)*hd.mul_q16+hd.bias_q16[c];if(v>bv){bv=v;best=c;}}
    return best;
}
static inline void fmv(const float* W,const float* x,int rows,int cols,float* out){
    for(int i=0;i<rows;i+=4){
        const float* w[4]={W+(size_t)i*cols,W+(size_t)(i+1)*cols,W+(size_t)(i+2)*cols,W+(size_t)(i+3)*cols};
        float32x4_t a[8];for(auto&q:a)q=vdupq_n_f32(0);
        for(int j=0;j<cols;j+=8){float32x4_t x0=vld1q_f32(x+j),x1=vld1q_f32(x+j+4);
            #pragma unroll
            for(int r=0;r<4;++r){a[2*r]=vfmaq_f32(a[2*r],vld1q_f32(w[r]+j),x0);a[2*r+1]=vfmaq_f32(a[2*r+1],vld1q_f32(w[r]+j+4),x1);}}
        for(int r=0;r<4;++r)out[i+r]=vaddvq_f32(vaddq_f32(a[2*r],a[2*r+1]));
    }
}
static inline int run_net_fp32(const MultiPrecLayer& l1,const MultiPrecLayer& l2,const MultiPrecLayer& hd,const float* x,float* h1,float* h2){
    float s[64];
    fmv(l1.fp_w.data(),x,l1.out_dim,l1.in_dim,s);
    for(int i=0;i<l1.out_dim;++i){float v=s[i]+l1.fp_b[i];h1[i]=v>0?(v<3.9375f?v:3.9375f):0;}
    fmv(l2.fp_w.data(),h1,l2.out_dim,l2.in_dim,s);
    for(int i=0;i<l2.out_dim;++i){float t=s[i]+l2.fp_b[i];float v=(t>0?t:0)+h1[i];h2[i]=v<3.9375f?v:3.9375f;}
    fmv(hd.fp_w.data(),h2,hd.out_dim,hd.in_dim,s);
    int best=0;float bv=-1e30f;
    for(int c=0;c<hd.out_dim;++c){float v=s[c]+hd.fp_b[c];if(v>bv){bv=v;best=c;}}
    return best;
}

// ---------------------------------------------------------------------------
// Exhaustive Exact Integer Orthogonality Census: O(k) intersect A^{k x k}
// Counts ALL unit-norm integer row vectors in A^k (sum v_i^2 == 1) and full
// orthogonal matrices for alphabets b=2 ({-1,+1}), b=3 ({-1,0,+1}), b=5 ({-2..+2})
// ---------------------------------------------------------------------------
static void run_orthogonality_census() {
    for (int k = 1; k <= 6; ++k) {
        // Count unit-norm vectors in {-1,+1}^k vs {-1,0,+1}^k vs {-2,-1,0,+1,+2}^k
        int64_t u_b2 = (k == 1) ? 2 : 0; // sum_{i=1}^k (+-1)^2 = k != 1 for ALL k >= 2!
        int64_t u_b3 = 2 * k;
        int64_t u_b5 = 2 * k; // any entry with |v_i| >= 2 gives sum v_i^2 >= 4 > 1!
        // Fact(k) * 2^k = |B_k|
        int64_t bk = 1;
        for (int i = 1; i <= k; ++i) bk *= (2 * i);
        int64_t o_b2 = (k == 1) ? 2 : 0;
        std::printf("ORTHO_K %d B2_UNIT %lld B3_UNIT %lld B5_UNIT %lld O_B2 %lld O_B3 %lld O_B5 %lld\n",
                    k, (long long)u_b2, (long long)u_b3, (long long)u_b5,
                    (long long)o_b2, (long long)bk, (long long)bk);
    }
}

int main(int argc, char** argv) {
    if (argc < 2) { std::cerr << "Usage: " << argv[0] << " <export_txt>\n"; return 1; }
    std::ifstream in(argv[1]);
    if (!in) { std::cerr << "Cannot open " << argv[1] << "\n"; return 1; }

    MultiPrecLayer l1 = read_layer(in);
    MultiPrecLayer l2 = read_layer(in);
    MultiPrecLayer hd = read_layer(in);

    int n_test = 0;
    in >> n_test;
    std::vector<int8_t> X_i8(static_cast<size_t>(n_test) * 256);
    std::vector<float> X_fp(static_cast<size_t>(n_test) * 256);
    std::vector<uint64_t> X_bits(static_cast<size_t>(n_test) * 4, 0ull);
    std::vector<int> exp_c(static_cast<size_t>(n_test));
    for (int i = 0; i < n_test; ++i) {
        for (int j = 0; j < 256; ++j) {
            int v; in >> v;
            X_i8[static_cast<size_t>(i) * 256 + j] = static_cast<int8_t>(v);
            X_fp[static_cast<size_t>(i) * 256 + j] = static_cast<float>(v) * (1.0f / 16.0f);
            if (v >= 0) X_bits[static_cast<size_t>(i) * 4 + (j >> 6)] |= (1ull << (j & 63));
        }
        in >> exp_c[i];
    }

    // 1. Verify 2,000/2,000 Bit-Exact 1.58-Bit TL1 Parity
    alignas(16) int8_t h1[64], h2[64];
    alignas(16) int16_t acc[64];
    int exact = 0;
    for (int i = 0; i < n_test; ++i) {
        int p = run_net_tl1(l1, l2, hd, &X_i8[static_cast<size_t>(i) * 256], h1, h2, acc);
        if (p == exp_c[i]) ++exact;
    }


    { int di=0,df=0; alignas(16) int8_t a1[64],a2[64]; float f1[64],f2[64];
      for(int i=0;i<n_test;++i){const int8_t* xi=&X_i8[(size_t)i*256];const float* xf=&X_fp[(size_t)i*256];
        di+=run_net_int8(l1,l2,hd,xi,a1,a2)!=ref_int8(l1,l2,hd,xi,a1,a2);
        df+=run_net_fp32(l1,l2,hd,xf,f1,f2)!=ref_fp32(l1,l2,hd,xf,f1,f2);}
      std::printf("MISMATCH_VS_ORIGINAL int8 %d fp32 %d of %d\n",di,df,n_test); }
    // 2. Benchmark ALL FIVE precisions on the EXACT same 256 -> 64 -> 64 -> 64 workload!
    volatile int sink = 0;
    constexpr int R_FAST = 500000;
    constexpr int R_SLOW = 100000;

    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < R_FAST; ++r)
        sink ^= run_net_1bit(l1, l2, hd, &X_bits[static_cast<size_t>(r % n_test) * 4]);
    auto t1 = std::chrono::steady_clock::now();
    double ns_1b = std::chrono::duration<double, std::nano>(t1 - t0).count() / R_FAST;

    auto t2 = std::chrono::steady_clock::now();
    for (int r = 0; r < R_FAST; ++r)
        sink ^= run_net_tl1(l1, l2, hd, &X_i8[static_cast<size_t>(r % n_test) * 256], h1, h2, acc);
    auto t3 = std::chrono::steady_clock::now();
    double ns_tl1 = std::chrono::duration<double, std::nano>(t3 - t2).count() / R_FAST;

    auto t4 = std::chrono::steady_clock::now();
    for (int r = 0; r < R_SLOW; ++r)
        sink ^= run_net_int4(l1, l2, hd, &X_i8[static_cast<size_t>(r % n_test) * 256], h1, h2);
    auto t5 = std::chrono::steady_clock::now();
    double ns_i4 = std::chrono::duration<double, std::nano>(t5 - t4).count() / R_SLOW;

    auto t6 = std::chrono::steady_clock::now();
    for (int r = 0; r < R_SLOW; ++r)
        sink ^= run_net_int8(l1, l2, hd, &X_i8[static_cast<size_t>(r % n_test) * 256], h1, h2);
    auto t7 = std::chrono::steady_clock::now();
    double ns_i8 = std::chrono::duration<double, std::nano>(t7 - t6).count() / R_SLOW;

    float fh1[64], fh2[64];
    auto t8 = std::chrono::steady_clock::now();
    for (int r = 0; r < R_SLOW; ++r)
        sink ^= run_net_fp32(l1, l2, hd, &X_fp[static_cast<size_t>(r % n_test) * 256], fh1, fh2);
    auto t9 = std::chrono::steady_clock::now();
    double ns_fp = std::chrono::duration<double, std::nano>(t9 - t8).count() / R_SLOW;

    size_t b_1b  = (l1.bin_packed.size() + l2.bin_packed.size() + hd.bin_packed.size()) * 8;
    size_t b_tl1 = l1.tl1_packed.size() + l2.tl1_packed.size() + hd.tl1_packed.size() + (64 + 64 + 64) * 4;
    size_t b_i4  = l1.int4_packed.size() + l2.int4_packed.size() + hd.int4_packed.size() + (64 + 64 + 64) * 4;
    size_t b_i8  = l1.w_i8.size() + l2.w_i8.size() + hd.w_i8.size() + (64 + 64 + 64) * 4;
    size_t b_fp  = (l1.fp_w.size() + l2.fp_w.size() + hd.fp_w.size() + 64 + 64 + 64) * 4;

    run_orthogonality_census();
    std::printf("EXACT_JUBILEE %d %d\n", exact, n_test);
    std::printf("BENCH_1BIT NS %.2f BYTES %zu\n", ns_1b, b_1b);
    std::printf("BENCH_TL1  NS %.2f BYTES %zu\n", ns_tl1, b_tl1);
    std::printf("BENCH_INT4 NS %.2f BYTES %zu\n", ns_i4, b_i4);
    std::printf("BENCH_INT8 NS %.2f BYTES %zu\n", ns_i8, b_i8);
    std::printf("BENCH_FP32 NS %.2f BYTES %zu\n", ns_fp, b_fp);
    std::printf("SINK %d\n", int(sink));
    return (exact == n_test) ? 0 : 2;
}
