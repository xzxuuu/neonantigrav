// Correctness and sanity-speed test for fp32_neon.hpp.
//   clang++ -O3 -std=c++17 -mcpu=native research/fp32_neon_test.cpp -framework Accelerate -o /tmp/t && /tmp/t
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <random>
#include <vector>

#include "fp32_neon.hpp"

static std::mt19937 rng(7);
static std::vector<float> randv(size_t n) {
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

static double worst = 0.0;
static void check(float got, double want, double scale) {
    worst = std::max(worst, std::fabs(got - want) / std::max(1.0, scale));
}

template <int K>
static void test_matmul() {
    constexpr int S = fp32neon::stride<K>();
    std::vector<float> A = randv(K * S), B = randv(K * S), C(K * S, 0.0f);
    fp32neon::matmul<K>(A.data(), B.data(), C.data());
    for (int i = 0; i < K; ++i)
        for (int j = 0; j < K; ++j) {
            double s = 0.0;
            for (int m = 0; m < K; ++m) s += double(A[i * S + m]) * B[m * S + j];
            check(C[i * S + j], s, K);
        }
}

int main() {
    for (int out : {1, 2, 3, 4, 5, 7, 64, 256})
        for (int in : {1, 3, 4, 7, 8, 12, 15, 16, 64, 80, 256, 336}) {
            std::vector<float> W = randv(size_t(out) * in), x = randv(in), b = randv(out), y(out);
            fp32neon::gemv(W.data(), x.data(), b.data(), y.data(), out, in);
            for (int r = 0; r < out; ++r) {
                double s = b[r];
                for (int j = 0; j < in; ++j) s += double(W[size_t(r) * in + j]) * x[j];
                check(y[r], s, in);
            }
            std::vector<float> z = randv(in), z0 = z;
            fp32neon::axpy(z.data(), x.data(), 0.37f, in);
            for (int j = 0; j < in; ++j) check(z[j], z0[j] + 0.37 * x[j], 1);
        }
    test_matmul<3>();
    test_matmul<4>();
    test_matmul<5>();
    test_matmul<15>();
    double exp_err = 0.0;
    for (float t = -60.0f; t <= 20.0f; t += 0.00137f) {
        const float got = vgetq_lane_f32(fp32neon::exp4(vdupq_n_f32(t)), 0);
        exp_err = std::max(exp_err, std::fabs(got / std::exp(double(t)) - 1.0));
    }
    std::printf("kernel max relative error %.2e, exp max relative error %.2e\n", worst, exp_err);

    // Speed sanity check against Apple's BLAS on the matrix shapes the engines use.
    for (auto shape : {std::pair<int, int>{64, 256}, std::pair<int, int>{256, 336}}) {
        const int out = shape.first, in = shape.second, reps = 40000;
        std::vector<float> W = randv(size_t(out) * in), x = randv(in), y(out);
        volatile float sink = 0.0f;
        auto time = [&](auto&& f) {  // best of 9, so clock ramp-up does not decide the result
            double best = 1e30;
            for (int k = 0; k < 9; ++k) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < reps; ++r) { x[r % in] += 1e-7f; f(); sink = sink + y[0]; }
                best = std::min(best, std::chrono::duration<double, std::nano>(
                                          std::chrono::steady_clock::now() - t0).count() / reps);
            }
            return best;
        };
        const double neon = time([&] { fp32neon::gemv(W.data(), x.data(), nullptr, y.data(), out, in); });
        const double blas = time([&] {
            cblas_sgemv(CblasRowMajor, CblasNoTrans, out, in, 1.0f, W.data(), in, x.data(), 1, 0.0f, y.data(), 1);
        });
        std::printf("gemv %dx%d: this header %.1f ns, Accelerate %.1f ns\n", out, in, neon, blas);
    }
    return (worst < 1e-6 && exp_err < 5e-6) ? 0 : 1;
}
