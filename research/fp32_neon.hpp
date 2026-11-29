// Single-core NEON FP32 kernels used as the floating-point baseline by the benchmark engines.
//
// Why this exists: clang -O3 does not vectorize floating-point reductions, so the plain C++ loops
// the engines originally timed ran FP32 one multiply-add at a time (ERRATA.md, E8).
// Every engine still contains its original scalar kernel and times both in the same run.
//
// Two backends:
//   default                     hand-written NEON, the like-for-like comparison with the NEON integer kernels
//   -DFP32_ACCELERATE           Apple Accelerate (BLAS), which may use the matrix coprocessor; stronger still
//                               on the larger matrices (link with -framework Accelerate)
// Results can differ from the scalar loops in the last bits because the summation order differs.
// Test: research/fp32_neon_test.cpp
#pragma once
#include <arm_neon.h>
#include <cmath>
#include <cstddef>
#include <cstdio>
#ifdef FP32_ACCELERATE
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#endif

namespace fp32neon {

#ifdef FP32_ACCELERATE
constexpr const char* kBackend = "accelerate";
#else
constexpr const char* kBackend = "neon";
#endif

inline float dot(const float* __restrict__ a, const float* __restrict__ b, int n) {
#ifdef FP32_ACCELERATE
    return cblas_sdot(n, a, 1, b, 1);
#endif
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
    int j = 0;
    for (; j + 16 <= n; j += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + j), vld1q_f32(b + j));
        s1 = vfmaq_f32(s1, vld1q_f32(a + j + 4), vld1q_f32(b + j + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + j + 8), vld1q_f32(b + j + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + j + 12), vld1q_f32(b + j + 12));
    }
    for (; j + 4 <= n; j += 4) s0 = vfmaq_f32(s0, vld1q_f32(a + j), vld1q_f32(b + j));
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; j < n; ++j) s += a[j] * b[j];
    return s;
}

// y[r] = bias[r] + W[r,:] . x   with W row-major [out, in]. bias may be null. Four rows at a time.
inline void gemv(const float* __restrict__ W, const float* __restrict__ x, const float* __restrict__ bias,
                 float* __restrict__ y, int out, int in) {
#ifdef FP32_ACCELERATE
    for (int i = 0; i < out; ++i) y[i] = bias ? bias[i] : 0.0f;
    cblas_sgemv(CblasRowMajor, CblasNoTrans, out, in, 1.0f, W, in, x, 1, 1.0f, y, 1);
    return;
#endif
    int r = 0;
    for (; r + 4 <= out; r += 4) {
        const float* w0 = W + static_cast<size_t>(r) * in;
        const float* w1 = w0 + in;
        const float* w2 = w1 + in;
        const float* w3 = w2 + in;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
        float32x4_t b0 = a0, b1 = a0, b2 = a0, b3 = a0;
        int j = 0;
        for (; j + 8 <= in; j += 8) {
            const float32x4_t u = vld1q_f32(x + j), v = vld1q_f32(x + j + 4);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + j), u);  b0 = vfmaq_f32(b0, vld1q_f32(w0 + j + 4), v);
            a1 = vfmaq_f32(a1, vld1q_f32(w1 + j), u);  b1 = vfmaq_f32(b1, vld1q_f32(w1 + j + 4), v);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + j), u);  b2 = vfmaq_f32(b2, vld1q_f32(w2 + j + 4), v);
            a3 = vfmaq_f32(a3, vld1q_f32(w3 + j), u);  b3 = vfmaq_f32(b3, vld1q_f32(w3 + j + 4), v);
        }
        a0 = vaddq_f32(a0, b0);  a1 = vaddq_f32(a1, b1);
        a2 = vaddq_f32(a2, b2);  a3 = vaddq_f32(a3, b3);
        float32x4_t s = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
        if (bias) s = vaddq_f32(s, vld1q_f32(bias + r));
        vst1q_f32(y + r, s);
        for (; j < in; ++j) {
            y[r] += w0[j] * x[j];
            y[r + 1] += w1[j] * x[j];
            y[r + 2] += w2[j] * x[j];
            y[r + 3] += w3[j] * x[j];
        }
    }
    for (; r < out; ++r)
        y[r] = (bias ? bias[r] : 0.0f) + dot(W + static_cast<size_t>(r) * in, x, in);
}

// y += w * p
inline void axpy(float* __restrict__ y, const float* __restrict__ p, float w, int n) {
#ifdef FP32_ACCELERATE
    cblas_saxpy(n, w, p, 1, y, 1);
    return;
#endif
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        vst1q_f32(y + j, vfmaq_n_f32(vld1q_f32(y + j), vld1q_f32(p + j), w));
        vst1q_f32(y + j + 4, vfmaq_n_f32(vld1q_f32(y + j + 4), vld1q_f32(p + j + 4), w));
    }
    for (; j < n; ++j) y[j] += w * p[j];
}

// Square matrices are stored with each row padded to a multiple of four.
template <int K>
constexpr int stride() { return (K + 3) / 4 * 4; }

// R consecutive rows of C = A * B. Interleaving rows keeps several independent FMA chains in flight.
template <int K, int R>
inline void matmul_rows(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C) {
    constexpr int S = stride<K>(), Q = S / 4;
    float32x4_t acc[R][Q];
#pragma clang loop unroll(full)
    for (int i = 0; i < R; ++i)
        for (int q = 0; q < Q; ++q) acc[i][q] = vdupq_n_f32(0.0f);
    for (int m = 0; m < K; ++m) {
        float32x4_t b[Q];
#pragma clang loop unroll(full)
        for (int q = 0; q < Q; ++q) b[q] = vld1q_f32(B + m * S + 4 * q);
#pragma clang loop unroll(full)
        for (int i = 0; i < R; ++i) {
            const float a = A[i * S + m];
#pragma clang loop unroll(full)
            for (int q = 0; q < Q; ++q) acc[i][q] = vfmaq_n_f32(acc[i][q], b[q], a);
        }
    }
#pragma clang loop unroll(full)
    for (int i = 0; i < R; ++i)
        for (int q = 0; q < Q; ++q) vst1q_f32(C + i * S + 4 * q, acc[i][q]);
}

// C = A * B  (C must not alias A or B)
template <int K>
inline void matmul(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C) {
    constexpr int S = stride<K>();
#ifdef FP32_ACCELERATE
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, K, K, K, 1.0f, A, S, B, S, 0.0f, C, S);
    return;
#endif
    constexpr int BLOCK = 4, full = K / BLOCK * BLOCK, rest = K - full;
    for (int i = 0; i < full; i += BLOCK) matmul_rows<K, BLOCK>(A + i * S, B, C + i * S);
    if constexpr (rest > 0) matmul_rows<K, rest>(A + full * S, B, C + full * S);
}

// exp for four floats (range reduction by ln 2 and a degree-6 polynomial; relative error ~1e-6)
inline float32x4_t exp4(float32x4_t x) {
    x = vmaxq_f32(vdupq_n_f32(-87.0f), vminq_f32(x, vdupq_n_f32(88.0f)));
    const float32x4_t k = vrndnq_f32(vmulq_n_f32(x, 1.44269504f));
    float32x4_t r = vfmsq_n_f32(x, k, 0.693359375f);
    r = vfmsq_n_f32(r, k, -2.12194440e-4f);
    float32x4_t p = vdupq_n_f32(1.0f / 720.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    const int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(k), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(e));
}

// One line per measured case, on stderr so that the stdout format the experiment scripts parse is
// unchanged. research/rebenchmark_fp32.py reads it.
inline void report(const char* label, double ours_ns, double scalar_ns, double neon_ns,
                   long long agree, long long n) {
    std::fprintf(stderr, "FP32BASE label=%s backend=%s ours_ns=%.4f scalar_ns=%.4f fast_ns=%.4f agree=%lld n=%lld\n",
                 label, kBackend, ours_ns, scalar_ns, neon_ns, agree, n);
}

}  // namespace fp32neon
