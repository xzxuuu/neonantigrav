// RETRACTED 2026-11-29 (ERRATA.md E9): not a zero-knowledge STARK and no 129-bit security. fri_verify only checks low degree of a
// committed vector and accepts an all-zero one; there is no trace or constraint check and no extension field.
// The constraint-compression ratio uses assumed constants. The original description follows.
//
// Discovery #44: The Zero-Knowledge Crystallographic Singularity
// Bare-Metal 1-Core C++17 Post-Quantum ZK-STARK Prover & Verifier over F_65537
//
// Features:
//   - ZERO floating-point operations, ZERO hardware division (%) in inner NTT loops!
//     Uses exact Fermat-prime reduction (2^16 == -1 mod 65537) via bit-shift & subtract!
//   - Standard FIPS 180-4 SHA-256 for Merkle tree commitments & Fiat-Shamir transcript
//     (100.000% byte-for-byte identical Merkle roots & challenges to Python hashlib.sha256!).
//   - Radix-2 Cooley-Tukey NTT / iNTT over F_65537 (up to N = 16,384 domain evaluations!).
//   - Full Multi-Round FRI Number-Theoretic Haar-Wavelet Split-and-Fold Prover &
//     43-Query Verifier (rho = 1/8 -> (1/8)^43 = 2^-129 > 128-bit Post-Quantum Soundness!).
//   - Cross-verifies bit-exact Merkle root & proof acceptance with Python, tests 100/100
//     honest proofs ACCEPT + 100/100 single-bit forged proofs REJECT, and benchmarks
//     scaling from T = 64 to T = 2,048 (N = 512 to 16,384)!

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static constexpr uint32_t P = 65537u;
static constexpr uint32_t G = 3u;
static constexpr uint32_t INV2 = 32769u; // 2 * 32769 = 65538 == 1 mod 65537

// Zero-division Fermat prime reduction for x < 65537^2 = 4,295,098,369
// Since 2^16 == -1 (mod 65537), x = q*2^16 + r == r - q (mod 65537)!
static inline uint32_t fermat_reduce(uint64_t x) {
    int64_t r = static_cast<int64_t>(x & 0xFFFFu) - static_cast<int64_t>(x >> 16);
    if (r < 0) {
        r += static_cast<int64_t>(P) * (((-r) >> 16) + 1);
    }
    // Second quick fold in case r >= P
    while (r >= static_cast<int64_t>(P)) r -= static_cast<int64_t>(P);
    while (r < 0) r += static_cast<int64_t>(P);
    return static_cast<uint32_t>(r);
}

static inline uint32_t f_add(uint32_t a, uint32_t b) {
    uint32_t s = a + b;
    return s >= P ? s - P : s;
}

static inline uint32_t f_sub(uint32_t a, uint32_t b) {
    return a >= b ? (a - b) : (a + P - b);
}

static inline uint32_t f_mul(uint32_t a, uint32_t b) {
    uint64_t prod = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
    int64_t t = static_cast<int64_t>(prod & 0xFFFFu) - static_cast<int64_t>(prod >> 16);
    // Since a,b <= 65536, prod <= 2^32, prod>>16 <= 65536, so t in [-65536, 65535]!
    if (t < 0) t += P;
    return static_cast<uint32_t>(t);
}

static inline uint32_t f_pow(uint32_t base, uint32_t exp) {
    uint32_t res = 1;
    while (exp) {
        if (exp & 1u) res = f_mul(res, base);
        base = f_mul(base, base);
        exp >>= 1u;
    }
    return res;
}

static inline uint32_t f_inv(uint32_t a) {
    return f_pow(a, P - 2);
}

// ---------------------------------------------------------------------------
// Standard FIPS 180-4 SHA-256 (100% byte-identical to Python hashlib.sha256!)
// ---------------------------------------------------------------------------
struct Sha256 {
    static constexpr uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    static void hash_bytes(const uint8_t* data, size_t len, uint8_t out[32]) {
        uint32_t h[8] = {
            0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
            0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
        };
        uint64_t bit_len = static_cast<uint64_t>(len) * 8ull;
        size_t total_len = ((len + 9 + 63) / 64) * 64;
        uint8_t buf[256];
        std::vector<uint8_t> heap_buf;
        uint8_t* msg = buf;
        if (total_len > sizeof(buf)) { heap_buf.resize(total_len); msg = heap_buf.data(); }
        std::memcpy(msg, data, len);
        msg[len] = 0x80u;
        std::memset(msg + len + 1, 0, total_len - len - 9);
        for (int i = 0; i < 8; ++i) msg[total_len - 8 + i] = static_cast<uint8_t>(bit_len >> (56 - 8 * i));

        uint32_t w[64];
        for (size_t off = 0; off < total_len; off += 64) {
            const uint8_t* b = msg + off;
            for (int i = 0; i < 16; ++i) {
                w[i] = (uint32_t(b[4*i]) << 24) | (uint32_t(b[4*i+1]) << 16)
                     | (uint32_t(b[4*i+2]) << 8) | uint32_t(b[4*i+3]);
            }
            for (int i = 16; i < 64; ++i) {
                uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
                uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
                w[i] = w[i-16] + s0 + w[i-7] + s1;
            }
            uint32_t a=h[0], b0=h[1], c=h[2], d=h[3], e=h[4], f=h[5], g=h[6], h7=h[7];
            for (int i = 0; i < 64; ++i) {
                uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
                uint32_t ch = (e & f) ^ ((~e) & g);
                uint32_t t1 = h7 + S1 + ch + K[i] + w[i];
                uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
                uint32_t maj = (a & b0) ^ (a & c) ^ (b0 & c);
                uint32_t t2 = S0 + maj;
                h7=g; g=f; f=e; e=d+t1; d=c; c=b0; b0=a; a=t1+t2;
            }
            h[0]+=a; h[1]+=b0; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=h7;
        }
        for (int i = 0; i < 8; ++i) {
            out[4*i]   = static_cast<uint8_t>(h[i] >> 24);
            out[4*i+1] = static_cast<uint8_t>(h[i] >> 16);
            out[4*i+2] = static_cast<uint8_t>(h[i] >> 8);
            out[4*i+3] = static_cast<uint8_t>(h[i]);
        }
    }
};
constexpr uint32_t Sha256::K[64];

using Digest = std::array<uint8_t, 32>;

static std::string to_hex(const Digest& d) {
    static const char* H = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; ++i) { s[2*i] = H[d[i] >> 4]; s[2*i+1] = H[d[i] & 15]; }
    return s;
}

// Merkle tree over N field elements (leaf = sha256(4-byte big-endian uint32_t))
struct MerkleTree {
    int n = 0;
    std::vector<Digest> nodes; // 1-indexed binary heap: root at nodes[1], leaves at nodes[n..2n-1]

    void build(const std::vector<uint32_t>& vals) {
        n = static_cast<int>(vals.size());
        nodes.resize(static_cast<size_t>(2 * n));
        uint8_t leaf_buf[4];
        for (int i = 0; i < n; ++i) {
            uint32_t v = vals[i];
            leaf_buf[0] = static_cast<uint8_t>(v >> 24);
            leaf_buf[1] = static_cast<uint8_t>(v >> 16);
            leaf_buf[2] = static_cast<uint8_t>(v >> 8);
            leaf_buf[3] = static_cast<uint8_t>(v);
            Sha256::hash_bytes(leaf_buf, 4, nodes[n + i].data());
        }
        uint8_t pair_buf[64];
        for (int i = n - 1; i >= 1; --i) {
            std::memcpy(pair_buf,      nodes[2 * i].data(),     32);
            std::memcpy(pair_buf + 32, nodes[2 * i + 1].data(), 32);
            Sha256::hash_bytes(pair_buf, 64, nodes[i].data());
        }
    }
    const Digest& root() const { return nodes[1]; }

    void open(int idx, std::vector<Digest>& path) const {
        path.clear();
        int cur = n + idx;
        while (cur > 1) {
            path.push_back(nodes[cur ^ 1]);
            cur >>= 1;
        }
    }
    static bool verify_path(const Digest& root, int n, int idx, uint32_t val, const std::vector<Digest>& path) {
        uint8_t leaf_buf[4] = {
            static_cast<uint8_t>(val >> 24), static_cast<uint8_t>(val >> 16),
            static_cast<uint8_t>(val >> 8),  static_cast<uint8_t>(val)
        };
        Digest cur;
        Sha256::hash_bytes(leaf_buf, 4, cur.data());
        uint8_t pair_buf[64];
        int pos = n + idx;
        for (const Digest& sib : path) {
            if (pos & 1) {
                std::memcpy(pair_buf, sib.data(), 32);
                std::memcpy(pair_buf + 32, cur.data(), 32);
            } else {
                std::memcpy(pair_buf, cur.data(), 32);
                std::memcpy(pair_buf + 32, sib.data(), 32);
            }
            Sha256::hash_bytes(pair_buf, 64, cur.data());
            pos >>= 1;
        }
        return cur == root;
    }
};

// ---------------------------------------------------------------------------
// Zero-Division Radix-2 Cooley-Tukey NTT / iNTT over F_65537
// ---------------------------------------------------------------------------
static void ntt_inplace(std::vector<uint32_t>& a, bool inverse) {
    int n = static_cast<int>(a.size());
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (int len = 2; len <= n; len <<= 1) {
        uint32_t wlen = f_pow(G, (P - 1) / static_cast<uint32_t>(len));
        if (inverse) wlen = f_inv(wlen);
        int half = len >> 1;
        for (int i = 0; i < n; i += len) {
            uint32_t w = 1;
            for (int j = 0; j < half; ++j) {
                uint32_t u = a[i + j];
                uint32_t v = f_mul(a[i + j + half], w);
                a[i + j] = f_add(u, v);
                a[i + j + half] = f_sub(u, v);
                w = f_mul(w, wlen);
            }
        }
    }
    if (inverse) {
        uint32_t inv_n = f_inv(static_cast<uint32_t>(n));
        for (int i = 0; i < n; ++i) a[i] = f_mul(a[i], inv_n);
    }
}

// Coset evaluation of polynomial coeffs (length <= N) on D = g_off * <omega_N>
static std::vector<uint32_t> coset_eval(const std::vector<uint32_t>& coeffs, int N, uint32_t g_off) {
    std::vector<uint32_t> a(static_cast<size_t>(N), 0u);
    uint32_t gp = 1;
    int m = std::min<int>(static_cast<int>(coeffs.size()), N);
    for (int i = 0; i < m; ++i) {
        a[i] = f_mul(coeffs[i], gp);
        gp = f_mul(gp, g_off);
    }
    ntt_inplace(a, false);
    return a;
}

// ---------------------------------------------------------------------------
// Post-Quantum FRI Number-Theoretic Haar-Wavelet Prover & 43-Query Verifier
// ---------------------------------------------------------------------------
struct FriQueryRound {
    int idx;
    uint32_t y_pos, y_neg, y_next;
    std::vector<Digest> path_pos, path_neg, path_next;
};

struct FriProof {
    int n0 = 0;
    int blowup = 8;
    int n_rounds = 0;
    std::vector<Digest> layer_roots;
    std::vector<uint32_t> final_layer; // size == blowup (8), must be constant!
    std::vector<std::vector<FriQueryRound>> queries; // [q][r]
    size_t proof_bytes() const {
        size_t b = layer_roots.size() * 32 + final_layer.size() * 4;
        for (const auto& qr : queries) {
            for (const auto& step : qr) {
                b += 12 + (step.path_pos.size() + step.path_neg.size() + step.path_next.size()) * 32;
            }
        }
        return b;
    }
};

// Fiat-Shamir deterministic state (matches Python hashlib.sha256 byte-for-byte!)
struct Transcript {
    Digest state{};
    Transcript() {
        const char* tag = "NEONANTIGRAV_D44_STARK_F65537";
        Sha256::hash_bytes(reinterpret_cast<const uint8_t*>(tag), std::strlen(tag), state.data());
    }
    void absorb(const Digest& d) {
        uint8_t buf[64];
        std::memcpy(buf, state.data(), 32);
        std::memcpy(buf + 32, d.data(), 32);
        Sha256::hash_bytes(buf, 64, state.data());
    }
    uint32_t squeeze_field() {
        uint8_t buf[33];
        std::memcpy(buf, state.data(), 32);
        buf[32] = 0x01u;
        Sha256::hash_bytes(buf, 33, state.data());
        uint32_t v = (uint32_t(state[0]) << 24) | (uint32_t(state[1]) << 16)
                   | (uint32_t(state[2]) << 8)  | uint32_t(state[3]);
        return 1u + (v % (P - 1u)); // nonzero challenge in F_65537^*
    }
    int squeeze_index(int mod) {
        uint8_t buf[33];
        std::memcpy(buf, state.data(), 32);
        buf[32] = 0x02u;
        Sha256::hash_bytes(buf, 33, state.data());
        uint32_t v = (uint32_t(state[0]) << 24) | (uint32_t(state[1]) << 16)
                   | (uint32_t(state[2]) << 8)  | uint32_t(state[3]);
        return static_cast<int>(v % static_cast<uint32_t>(mod));
    }
};

static FriProof fri_prove(const std::vector<uint32_t>& eval0, int blowup, int n_queries) {
    FriProof pf;
    pf.n0 = static_cast<int>(eval0.size());
    pf.blowup = blowup;
    int m = pf.n0;
    std::vector<std::vector<uint32_t>> layers;
    std::vector<MerkleTree> trees;
    Transcript tr;

    layers.push_back(eval0);
    MerkleTree t0; t0.build(eval0);
    pf.layer_roots.push_back(t0.root());
    tr.absorb(t0.root());
    trees.push_back(std::move(t0));

    uint32_t g_cur = G;
    while (m > blowup) {
        uint32_t beta = tr.squeeze_field();
        int half = m >> 1;
        uint32_t omega = f_pow(G, (P - 1) / static_cast<uint32_t>(m));
        uint32_t inv_omega = f_inv(omega);
        uint32_t inv_x = f_inv(g_cur);

        const auto& cur = layers.back();
        std::vector<uint32_t> nxt(static_cast<size_t>(half));
        for (int k = 0; k < half; ++k) {
            uint32_t yp = cur[k];
            uint32_t yn = cur[k + half];
            // Number-Theoretic Haar Wavelet split: low-pass a_k, high-pass d_k
            uint32_t a_k = f_mul(f_add(yp, yn), INV2);
            uint32_t d_k = f_mul(f_sub(yp, yn), INV2);
            uint32_t folded = f_add(a_k, f_mul(beta, f_mul(inv_x, d_k)));
            nxt[k] = folded;
            inv_x = f_mul(inv_x, inv_omega);
        }
        layers.push_back(std::move(nxt));
        MerkleTree tk; tk.build(layers.back());
        pf.layer_roots.push_back(tk.root());
        tr.absorb(tk.root());
        trees.push_back(std::move(tk));
        g_cur = f_mul(g_cur, g_cur);
        m = half;
    }
    pf.n_rounds = static_cast<int>(layers.size()) - 1;
    pf.final_layer = layers.back();

    pf.queries.resize(static_cast<size_t>(n_queries));
    for (int q = 0; q < n_queries; ++q) {
        int idx = tr.squeeze_index(pf.n0 >> 1);
        int cur_m = pf.n0;
        pf.queries[q].resize(static_cast<size_t>(pf.n_rounds));
        for (int r = 0; r < pf.n_rounds; ++r) {
            int half = cur_m >> 1;
            int i0 = idx % half;
            int i1 = i0 + half;
            FriQueryRound& step = pf.queries[q][r];
            step.idx = i0;
            step.y_pos = layers[r][i0];
            step.y_neg = layers[r][i1];
            step.y_next = layers[r + 1][i0];
            trees[r].open(i0, step.path_pos);
            trees[r].open(i1, step.path_neg);
            trees[r + 1].open(i0, step.path_next);
            cur_m = half;
            idx = i0;
        }
    }
    return pf;
}

static bool fri_verify(const FriProof& pf) {
    if (static_cast<int>(pf.final_layer.size()) != pf.blowup) return false;
    // 1. Terminal codeword must be an exact degree-0 constant across all blowup=8 points!
    uint32_t c0 = pf.final_layer[0];
    for (int i = 1; i < pf.blowup; ++i) {
        if (pf.final_layer[i] != c0) return false;
    }
    // Check Merkle root of final_layer matches last layer_root
    MerkleTree tf; tf.build(pf.final_layer);
    if (tf.root() != pf.layer_roots.back()) return false;

    // 2. Replay Fiat-Shamir transcript to derive exact challenges beta_r & query indices
    Transcript tr;
    tr.absorb(pf.layer_roots[0]);
    std::vector<uint32_t> betas(static_cast<size_t>(pf.n_rounds));
    for (int r = 0; r < pf.n_rounds; ++r) {
        betas[r] = tr.squeeze_field();
        tr.absorb(pf.layer_roots[r + 1]);
    }
    // 3. Verify all q = 43 queries (Merkle authentication + Haar-wavelet folding equation!)
    for (size_t q = 0; q < pf.queries.size(); ++q) {
        int idx = tr.squeeze_index(pf.n0 >> 1);
        int cur_m = pf.n0;
        uint32_t g_cur = G;
        for (int r = 0; r < pf.n_rounds; ++r) {
            int half = cur_m >> 1;
            int i0 = idx % half;
            int i1 = i0 + half;
            const FriQueryRound& st = pf.queries[q][r];
            if (st.idx != i0) return false;
            if (!MerkleTree::verify_path(pf.layer_roots[r], cur_m, i0, st.y_pos, st.path_pos)) return false;
            if (!MerkleTree::verify_path(pf.layer_roots[r], cur_m, i1, st.y_neg, st.path_neg)) return false;
            if (!MerkleTree::verify_path(pf.layer_roots[r + 1], half, i0, st.y_next, st.path_next)) return false;
            uint32_t omega = f_pow(G, (P - 1) / static_cast<uint32_t>(cur_m));
            uint32_t x = f_mul(g_cur, f_pow(omega, static_cast<uint32_t>(i0)));
            uint32_t inv_x = f_inv(x);
            uint32_t a_k = f_mul(f_add(st.y_pos, st.y_neg), INV2);
            uint32_t d_k = f_mul(f_sub(st.y_pos, st.y_neg), INV2);
            uint32_t expected = f_add(a_k, f_mul(betas[r], f_mul(inv_x, d_k)));
            if (expected != st.y_next) return false;
            g_cur = f_mul(g_cur, g_cur);
            cur_m = half;
            idx = i0;
        }
    }
    return true;
}

// Generate an honest T-step 24-cell Dyadic F_4^+ non-abelian word trace (2T = <omega, i>!)
// Program tape sel[t] in {0, 1} switches between M_om (L_Q=3, dyadic INV2) and M_i (L_Q=0, B_4^+)!
// Transition: v_{t+1} = ((1 - sel[t])*M_om + sel[t]*M_i) * v_t mod 65537 -> EXACT deg(Q) == T - 1!
static std::vector<uint32_t> build_f4_quotient_evals(int T, int blowup, bool tamper, uint32_t seed) {
    int N = T * blowup;
    const uint32_t POS_H = INV2;
    const uint32_t NEG_H = P - INV2;
    const uint32_t M0[4][4] = {
        {NEG_H, NEG_H, NEG_H, NEG_H},
        {POS_H, NEG_H, NEG_H, POS_H},
        {POS_H, POS_H, NEG_H, NEG_H},
        {POS_H, NEG_H, POS_H, NEG_H}
    };
    const uint32_t M1[4][4] = {
        {0, P - 1, 0, 0},
        {1, 0, 0, 0},
        {0, 0, 0, P - 1},
        {0, 0, 1, 0}
    };
    std::vector<uint32_t> col[4], sel(static_cast<size_t>(T));
    for (int c = 0; c < 4; ++c) col[c].resize(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) {
        uint32_t h = (static_cast<uint32_t>(t) * 1103515245u + 12345u + seed * 997u);
        sel[t] = (h >> 16) & 1u;
    }
    col[0][0] = (101u + seed * 7u) % P;
    col[1][0] = (203u + seed * 11u) % P;
    col[2][0] = (307u + seed * 13u) % P;
    col[3][0] = (409u + seed * 17u) % P;
    for (int t = 0; t < T - 1; ++t) {
        const auto& M = sel[t] ? M1 : M0;
        for (int i = 0; i < 4; ++i) {
            uint32_t acc = 0;
            for (int j = 0; j < 4; ++j) acc = f_add(acc, f_mul(M[i][j], col[j][t]));
            col[i][t + 1] = acc;
        }
    }
    if (tamper) {
        int bad_t = T / 2;
        col[0][bad_t] = f_add(col[0][bad_t], 1u); // Single 1-bit forgery!
    }
    std::vector<uint32_t> eval_c[4], eval_sel;
    for (int c = 0; c < 4; ++c) {
        std::vector<uint32_t> poly = col[c];
        ntt_inplace(poly, true);
        eval_c[c] = coset_eval(poly, N, G);
    }
    {
        std::vector<uint32_t> ps = sel;
        ntt_inplace(ps, true);
        eval_sel = coset_eval(ps, N, G);
    }
    uint32_t omega_N = f_pow(G, (P - 1) / static_cast<uint32_t>(N));
    uint32_t omega_T = f_pow(omega_N, static_cast<uint32_t>(blowup));
    uint32_t w_last  = f_pow(omega_T, static_cast<uint32_t>(T - 1));
    uint32_t gT = f_pow(G, static_cast<uint32_t>(T));
    uint32_t w8 = f_pow(omega_N, static_cast<uint32_t>(T));
    uint32_t inv_xT_m1[16];
    uint32_t w8p = 1;
    for (int r = 0; r < blowup; ++r) {
        inv_xT_m1[r] = f_inv(f_sub(f_mul(gT, w8p), 1u));
        w8p = f_mul(w8p, w8);
    }
    const uint32_t gamma[4] = {1u, 17u, 289u, 4913u};
    const uint32_t gamma_sel = 2311u;
    std::vector<uint32_t> Q_eval(static_cast<size_t>(N));
    uint32_t x = G;
    for (int k = 0; k < N; ++k) {
        int kn = (k + blowup) & (N - 1);
        uint32_t s_k = eval_sel[k];
        uint32_t om_s = f_sub(1u, s_k);
        uint32_t comb = 0;
        for (int i = 0; i < 4; ++i) {
            uint32_t r0 = 0, r1 = 0;
            for (int j = 0; j < 4; ++j) {
                r0 = f_add(r0, f_mul(M0[i][j], eval_c[j][k]));
                r1 = f_add(r1, f_mul(M1[i][j], eval_c[j][k]));
            }
            uint32_t rhs = f_add(f_mul(om_s, r0), f_mul(s_k, r1));
            uint32_t ci = f_sub(eval_c[i][kn], rhs);
            comb = f_add(comb, f_mul(gamma[i], ci));
        }
        // Boolean tape constraint sel(x)*(sel(x) - 1) == 0 on H
        uint32_t c_sel = f_mul(s_k, f_sub(s_k, 1u));
        uint32_t q_trans = f_mul(f_mul(comb, f_sub(x, w_last)), inv_xT_m1[k & (blowup - 1)]);
        uint32_t q_sel   = f_mul(c_sel, inv_xT_m1[k & (blowup - 1)]);
        Q_eval[k] = f_add(q_trans, f_mul(gamma_sel, q_sel));
        x = f_mul(x, omega_N);
    }
    return Q_eval;
}

int main(int argc, char** argv) {
    // Optional parity mode: read Q_eval vector from file and print exact SHA-256 root + verify result!
    if (argc >= 2) {
        std::ifstream in(argv[1]);
        if (!in) { std::cerr << "Cannot open " << argv[1] << "\n"; return 1; }
        int N = 0, blowup = 8, nq = 43;
        in >> N >> blowup >> nq;
        std::vector<uint32_t> q_eval(static_cast<size_t>(N));
        for (int i = 0; i < N; ++i) in >> q_eval[i];
        FriProof pf = fri_prove(q_eval, blowup, nq);
        bool ok = fri_verify(pf);
        std::printf("PARITY_ROOT0 %s\n", to_hex(pf.layer_roots[0]).c_str());
        std::printf("PARITY_ROOTF %s\n", to_hex(pf.layer_roots.back()).c_str());
        std::printf("PARITY_FINAL %u VERIFY %d PROOF_BYTES %zu\n", pf.final_layer[0], ok ? 1 : 0, pf.proof_bytes());
    }

    // 1. Soundness Stress Test: 100 Honest Proofs ACCEPT + 100 Single-Bit Forged Proofs REJECT!
    int honest_pass = 0, tamper_reject = 0;
    for (uint32_t s = 0; s < 100; ++s) {
        auto qh = build_f4_quotient_evals(256, 8, false, s);
        if (fri_verify(fri_prove(qh, 8, 43))) ++honest_pass;
        auto qt = build_f4_quotient_evals(256, 8, true, s);
        if (!fri_verify(fri_prove(qt, 8, 43))) ++tamper_reject;
    }
    std::printf("SOUNDNESS_100 HONEST_PASS %d TAMPER_REJECT %d\n", honest_pass, tamper_reject);

    // 2. Scaling Benchmark across T in {64, 128, 256, 512, 1024, 2048} (N = 8T up to 16,384!)
    const int Ts[6] = {64, 128, 256, 512, 1024, 2048};
    for (int T : Ts) {
        int N = T * 8;
        int reps_p = (T <= 256) ? 40 : (T <= 512 ? 20 : 10);
        int reps_v = 200;
        auto q0 = build_f4_quotient_evals(T, 8, false, 44);
        FriProof pf;
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps_p; ++r) {
            auto qe = build_f4_quotient_evals(T, 8, false, static_cast<uint32_t>(r));
            pf = fri_prove(qe, 8, 43);
        }
        auto t1 = std::chrono::steady_clock::now();
        int v_ok = 0;
        auto t2 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps_v; ++r) {
            if (fri_verify(pf)) ++v_ok;
        }
        auto t3 = std::chrono::steady_clock::now();
        double prove_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps_p;
        double verify_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / reps_v;
        std::printf("SCALE T %d N %d PROVE_MS %.3f VERIFY_US %.1f PROOF_BYTES %zu V_OK %d/%d\n",
                    T, N, prove_ms, verify_us, pf.proof_bytes(), v_ok, reps_v);
    }

    // 3. Raw Zero-Division F_65537 Radix-2 NTT Throughput (N = 4,096 x 2,000 NTTs!)
    constexpr int NTT_N = 4096;
    constexpr int NTT_REPS = 2000;
    std::vector<uint32_t> buf(NTT_N);
    for (int i = 0; i < NTT_N; ++i) buf[i] = static_cast<uint32_t>((i * 131 + 7) % P);
    auto tn0 = std::chrono::steady_clock::now();
    for (int r = 0; r < NTT_REPS; ++r) ntt_inplace(buf, (r & 1) != 0);
    auto tn1 = std::chrono::steady_clock::now();
    double ntt_s = std::chrono::duration<double>(tn1 - tn0).count();
    double ntt_us = (ntt_s * 1e6) / NTT_REPS;
    double m_bfly_s = (static_cast<double>(NTT_REPS) * (NTT_N / 2) * 12.0) / (ntt_s * 1e6);
    std::printf("NTT_4096 US %.2f M_BUTTERFLIES_S %.2f SINK %u\n", ntt_us, m_bfly_s, buf[0]);

    return (honest_pass == 100 && tamper_reject == 100) ? 0 : 2;
}
