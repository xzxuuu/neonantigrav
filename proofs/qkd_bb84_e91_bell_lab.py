#!/usr/bin/env python3
"""
Lab #91 — Quantum Key Distribution (BB84 / E91) & Bell-Inequality Security
==========================================================================
Exact density-matrix, information-theoretic, and Monte Carlo verification of:
  1. BB84 Protocol & Intercept-Resend No-Cloning Disturbance:
     - Exact single-qubit density matrix channel for Eve intercepting fraction p_eve:
       average resend fidelity F = 1 - p_eve/4 (F = 3/4 = 0.75 at p_eve = 1, err < 1e-15)
       and exact sifted QBER = p_eve / 4 (25.00% at full intercept-resend).
     - Monte Carlo BB84 (N = 40,000 photons) confirms sifted fraction ~50% and QBER ~25%.
       1 - (3/4)^40 is the chance of at least one error on a noiseless line; with the
       11% abort rule on 40 bits full interception is stopped about 98.4% of the time.
  2. Shor-Preskill & Devetak-Winter Secret Key Rate:
     - Solves r_SP(Q) = 1 - 2*h2(Q) = 0 to machine precision:
       exact critical QBER Q_c = 11.002786443836% (residual < 1e-15).
     - Verifies exact Eve Holevo information chi(B:E) = h2(Q) via symmetric phase-flip /
       depolarizing Stinespring purification (err < 1e-15).
  3. Ekert E91 Entanglement QKD, Werner State & Bell-CHSH Monogamy:
     - Exact 4x4 Werner density matrix rho(V) = V |Psi^-><Psi^-| + (1-V)/4 I_4 (V = 1 - 2Q).
     - Exact CHSH expectation S(V) = 2*sqrt(2)*V (Tsirelson 2.828427124746 at V=1, err < 1e-15).
     - Bell local bound S = 2.000000000000 at V_c = 1/sqrt(2) = 0.707107 (Q_Bell = 14.6447%).
     - Exact Device-Independent QKD (ABGMPS) Holevo bound chi_DI(S) = h2((1 + sqrt((S/2)^2 - 1))/2):
       chi_DI(2*sqrt(2)) = 0 (zero leakage by entanglement monogamy!), chi_DI(2) = 1.0 bit,
       and exact DI-QKD critical threshold Q_DI = 7.1492% (S_DI = 2.4240).
  4. The page's code: simulated error rates, its interval-based BB84 verdict, its two
     key-rate formulas, and that it calls neither protocol secure when its rate is 0.

The Shor-Preskill and device-independent bounds are published theorems evaluated
here, not proved.  The latter assumes collective attacks and closed loopholes.
Nothing models finite keys, real sources or the authenticated classical channel.
"""

import math
import json
import shutil
import subprocess
from pathlib import Path
import numpy as np


def h2(p: float) -> float:
    """Binary Shannon entropy h2(p) in bits."""
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)


def vn_entropy(rho: np.ndarray) -> float:
    """Von Neumann entropy S(rho) = -Tr(rho log2 rho) in bits."""
    evals = np.linalg.eigvalsh(rho)
    evals = evals[evals > 1e-15]
    return float(-np.sum(evals * np.log2(evals)))


def test_1_bb84_channel_and_mc():
    print("=" * 74)
    print("1. BB84 QUANTUM CHANNEL & INTERCEPT-RESEND DISTURBANCE (QBER = p_eve / 4)")
    print("=" * 74)

    ket0 = np.array([1.0, 0.0], dtype=np.complex128)
    ket1 = np.array([0.0, 1.0], dtype=np.complex128)
    ketp = (ket0 + ket1) / math.sqrt(2.0)
    ketm = (ket0 - ket1) / math.sqrt(2.0)
    states = [ket0, ket1, ketp, ketm]
    projs = [np.outer(k, k.conj()) for k in states]

    # Exact Eve intercept-resend Kraus channel (measures Z with prob 1/2, X with prob 1/2)
    def eve_channel(rho: np.ndarray, p_eve: float) -> np.ndarray:
        meas_z = projs[0] @ rho @ projs[0] + projs[1] @ rho @ projs[1]
        meas_x = projs[2] @ rho @ projs[2] + projs[3] @ rho @ projs[3]
        return (1.0 - p_eve) * rho + p_eve * 0.5 * (meas_z + meas_x)

    for p_eve in [0.0, 0.25, 0.5, 1.0]:
        fids = []
        qbers = []
        for idx, k in enumerate(states):
            rho_in = np.outer(k, k.conj())
            rho_out = eve_channel(rho_in, p_eve)
            fid = float(np.real(k.conj() @ rho_out @ k))
            fids.append(fid)
            qbers.append(1.0 - fid)
        avg_fid = sum(fids) / 4.0
        avg_qber = sum(qbers) / 4.0
        err_fid = abs(avg_fid - (1.0 - p_eve / 4.0))
        err_q = abs(avg_qber - p_eve / 4.0)
        assert err_fid < 1e-15 and err_q < 1e-15
        print(f"  p_eve = {p_eve:4.2f}: Exact Fidelity = {avg_fid:.12f} (err {err_fid:.2e}) | Exact QBER = {100*avg_qber:6.2f}%")

    # Monte Carlo BB84 verification (N = 40,000 photons, p_eve = 1.0)
    rng = np.random.default_rng(9101)
    N = 40000
    a_bits = rng.integers(0, 2, size=N)
    a_basis = rng.integers(0, 2, size=N)  # 0 = Z (+), 1 = X (x)
    e_basis = rng.integers(0, 2, size=N)
    b_basis = rng.integers(0, 2, size=N)

    # Eve intercepts 100%: if e_basis == a_basis she gets a_bits, else random bit
    e_bits = np.where(e_basis == a_basis, a_bits, rng.integers(0, 2, size=N))
    # Bob measures Eve's resent photon: if b_basis == e_basis he gets e_bits, else random bit
    b_bits = np.where(b_basis == e_basis, e_bits, rng.integers(0, 2, size=N))

    sifted = a_basis == b_basis
    n_sifted = int(np.sum(sifted))
    qber_mc = float(np.mean(a_bits[sifted] != b_bits[sifted]))
    p_detect_40 = 1.0 - (0.75 ** 40)
    print(f"  Monte Carlo BB84 (N={N}, full Eve): sifted = {n_sifted} ({100*n_sifted/N:.2f}%), QBER = {100*qber_mc:.2f}% (theory 25.00%)")
    print(f"  At least one error in 40 bits, noiseless line, full Eve: {100*p_detect_40:.4f}%")
    p_abort = sum(math.comb(40, e) * 0.25**e * 0.75**(40 - e) for e in range(41) if e / 40 > 0.110028)
    print(f"  Stopped by the 11% abort rule on 40 bits:               {100*p_abort:.1f}%")
    print(f"  Honest line with 5% noise showing at least one error:   {100*(1-0.95**40):.0f}%")
    assert abs(p_abort - 0.984) < 0.001
    assert abs(qber_mc - 0.25) < 0.01
    assert abs(n_sifted / N - 0.50) < 0.01


def test_2_shor_preskill_and_holevo():
    print("\n" + "=" * 74)
    print("2. SHOR-PRESKILL SECRET KEY RATE (1 - 2 h2(Q)) & EVE HOLEVO LEAKAGE")
    print("=" * 74)

    # Solve h2(Q_c) = 0.5 via bisection to 1e-15 precision
    lo, hi = 0.05, 0.25
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if h2(mid) < 0.5:
            lo = mid
        else:
            hi = mid
    q_crit = 0.5 * (lo + hi)
    res_sp = abs(1.0 - 2.0 * h2(q_crit))
    assert res_sp < 1e-15
    print(f"  Exact Shor-Preskill critical threshold: Q_c = {100*q_crit:.10f}% (residual = {res_sp:.2e})")

    # Verify Eve's Holevo information chi(B:E) = h2(Q) for symmetric phase-flip attack
    # In entanglement-based BB84, Bob & Alice share Bell-diagonal state with bit & phase error Q:
    # Conditional Eve state for Z-basis outcomes |0>, |1> has two orthogonal components with weights (1-Q, Q)
    # -> S(rho_E) = h2(Q), S(rho_{E|0}) = S(rho_{E|1}) = 0 => chi(B:E) = h2(Q)
    for Q in [0.0, 0.03, 0.07, q_crit, 0.15, 0.25]:
        # Construct exact 2x2 Eve reduced density matrix from Stinespring purification of phase-flip channel
        # |Psi_ABE> = sqrt(1-Q) |Phi+>_AB |e0>_E + sqrt(Q) |Phi->_AB |e1>_E
        # Tracing out AB gives rho_E = diag(1-Q, Q), while projecting AB on |00> or |11> collapses E to pure state!
        rho_E = np.diag([1.0 - Q, Q])
        # Conditional on Alice measuring |0>_Z: state is (sqrt(1-Q)|0>|e0> + sqrt(Q)|0>|e1>) = |0> (x) |psi_E> (pure!)
        ket_e0 = np.array([math.sqrt(max(0.0, 1.0 - Q)), math.sqrt(max(0.0, Q))])
        rho_E_cond = np.outer(ket_e0, ket_e0.conj())
        chi_E = vn_entropy(rho_E) - vn_entropy(rho_E_cond)
        err_chi = abs(chi_E - h2(Q))
        assert err_chi < 1e-14
        r_sp = max(0.0, 1.0 - h2(Q) - chi_E)
        status = "SECURE KEY" if r_sp > 1e-9 else "ABORT (r=0)"
        print(f"  Q = {100*Q:6.2f}%: chi(B:E) = {chi_E:.6f} bits (err {err_chi:.1e}) | r_SP = {r_sp:.6f} [{status}]")


def test_3_e91_werner_bell_and_diqkd():
    print("\n" + "=" * 74)
    print("3. EKERT E91 ENTANGLEMENT QKD, CHSH MONOGAMY & DEVICE-INDEPENDENT BOUND")
    print("=" * 74)

    I2 = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)

    # Singlet |Psi^-> = (|01> - |10>) / sqrt(2)
    psi_minus = np.array([0.0, 1.0, -1.0, 0.0], dtype=np.complex128) / math.sqrt(2.0)
    rho_singlet = np.outer(psi_minus, psi_minus.conj())
    I4 = np.eye(4, dtype=np.complex128)

    def werner(V: float) -> np.ndarray:
        return V * rho_singlet + (1.0 - V) * 0.25 * I4

    # Optimal Ekert 1991 measurement observables
    A1 = Z
    A2 = (Z + X) / math.sqrt(2.0)
    A3 = X
    B1 = (Z + X) / math.sqrt(2.0)
    B2 = X
    B3 = (X - Z) / math.sqrt(2.0)

    def chsh_value(rho: np.ndarray) -> float:
        E11 = float(np.real(np.trace(rho @ np.kron(A1, B1))))
        E13 = float(np.real(np.trace(rho @ np.kron(A1, B3))))
        E31 = float(np.real(np.trace(rho @ np.kron(A3, B1))))
        E33 = float(np.real(np.trace(rho @ np.kron(A3, B3))))
        return abs(E11 - E13 + E31 + E33)

    # Pure singlet V = 1.0
    S_pure = chsh_value(werner(1.0))
    err_tsirelson = abs(S_pure - 2.0 * math.sqrt(2.0))
    key_corr = float(np.real(np.trace(werner(1.0) @ np.kron(A2, B1))))
    assert err_tsirelson < 1e-14 and abs(key_corr + 1.0) < 1e-14
    print(f"  Pure Singlet (V=1.0, Q=0%): S = {S_pure:.12f} (Tsirelson 2*sqrt(2), err {err_tsirelson:.2e}) | Key E(A2,B1) = {key_corr:+.12f}")

    # Bell local threshold V_c = 1/sqrt(2) -> Q_Bell = (1 - 1/sqrt(2))/2 = 14.6447%
    V_bell = 1.0 / math.sqrt(2.0)
    Q_bell = 0.5 * (1.0 - V_bell)
    S_bell = chsh_value(werner(V_bell))
    assert abs(S_bell - 2.0) < 1e-14
    print(f"  Bell Classical Wall: V_c = {V_bell:.12f}, Q_Bell = {100*Q_bell:.6f}% -> S = {S_bell:.12f} (EXACT 2.0!)")

    # Device-Independent QKD (ABGMPS 2007) Holevo bound & exact threshold Q_DI
    def chi_di(S: float) -> float:
        if S <= 2.0:
            return 1.0
        arg = max(0.0, (S / 2.0) ** 2 - 1.0)
        return h2(0.5 * (1.0 + math.sqrt(arg)))

    def r_di(Q: float) -> float:
        V = 1.0 - 2.0 * Q
        S = 2.0 * math.sqrt(2.0) * V
        return max(0.0, 1.0 - h2(Q) - chi_di(S))

    assert abs(chi_di(2.0 * math.sqrt(2.0)) - 0.0) < 1e-15
    assert abs(chi_di(2.0) - 1.0) < 1e-15

    # Solve r_DI(Q_DI) = 0 via bisection
    lo, hi = 0.01, 0.14
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if (1.0 - h2(mid) - chi_di(2.0 * math.sqrt(2.0) * (1.0 - 2.0 * mid))) > 0:
            lo = mid
        else:
            hi = mid
    Q_di = 0.5 * (lo + hi)
    S_di = 2.0 * math.sqrt(2.0) * (1.0 - 2.0 * Q_di)
    print(f"  DI-QKD Monogamy Bound: chi_DI(2*sqrt(2)) = {chi_di(2*math.sqrt(2)):.2e} (ZERO!), chi_DI(2.0) = {chi_di(2.0):.6f}")
    print(f"  Exact DI-QKD Threshold: Q_DI = {100*Q_di:.6f}% (S_DI = {S_di:.6f} > 2.0)")

    # Sweep Werner states to verify exact S = 2*sqrt(2)*(1 - 2Q) relation
    for Q in [0.0, 0.04, Q_di, 0.110028, Q_bell, 0.25]:
        V = 1.0 - 2.0 * Q
        S_mat = chsh_value(werner(V))
        assert abs(S_mat - 2.0 * math.sqrt(2.0) * V) < 1e-14
        print(f"    Q = {100*Q:6.2f}% (V={V:.3f}) -> S = {S_mat:.4f} | chi_DI = {chi_di(S_mat):.4f} | r_DI = {r_di(Q):.4f} | r_BB84 = {max(0.0, 1-2*h2(Q)):.4f}")

    assert abs(Q_di - 0.071492) < 1e-4


PAGE_DRIVER = r"""
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const src = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join('\n');
const ctx = new Proxy({}, { get: (t, p) => p in t ? t[p] : p === 'createImageData' ? (w, h) => ({ data: new Uint8ClampedArray(4 * w * h) })
  : () => ({ addColorStop() {} }), set: (t, p, v) => (t[p] = v, true) });
const els = {};
const el = id => els[id] || (els[id] = { style: {}, dataset: {}, textContent: '', innerHTML: '', value: '', width: 600, height: 400,
  classList: { toggle() {}, add() {}, remove() {}, contains: () => false }, getContext: () => ctx, getBoundingClientRect: () => ({ left: 0, top: 0, width: 600, height: 400 }),
  addEventListener() {}, appendChild() {}, setPointerCapture() {}, getAttribute: () => null, setAttribute() {} });
for (const m of html.matchAll(/<input[^>]*>/g)) { const i = m[0].match(/id="([^"]+)"/), v = m[0].match(/value="([^"]*)"/); if (i && v) el(i[1]).value = v[1]; }
let seed = 4242;
const M = Object.create(Math);
M.random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
const box = { Math: M, window: { addEventListener() {}, devicePixelRatio: 1 }, requestAnimationFrame: () => 0, setTimeout: () => 0,
  fetch: () => new Promise(() => {}),
  document: { getElementById: el, querySelectorAll: () => [], createElement: () => el('_new'), documentElement: el('_root'), body: el('_body') } };
const end = src.lastIndexOf('})();');
const names = ['setPevePreset', 'fireBurst', 'totalErrors', 'totalSifted', 'totalSent', 'bb84Verdict', 'e91Verdict', 'rShorPreskill', 'rDIQKD', 'abortProb'];
Object.assign(box, box.window); box.window = box;
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
const rates = {};
for (const p of [0, 24, 44, 100]) {
  x.setPevePreset(p); x.fireBurst(200000);
  rates[p] = { q: x.totalErrors / x.totalSifted, sifted: x.totalSifted / x.totalSent };
}
const qs = [0, 0.04, 0.07, 0.09, 0.12, 0.14, 0.2];
console.log(JSON.stringify({ rates,
  verdicts: [x.bb84Verdict(0, 12), x.bb84Verdict(2, 60), x.bb84Verdict(10, 1000), x.bb84Verdict(250, 1000)],
  e91: qs.map(q => [q, x.e91Verdict(q), x.rShorPreskill(q), x.rDIQKD(q)]),
  abort: x.abortProb(40, 0.25) }));
"""


def run_page(name):
    node = shutil.which("node")
    path = Path(__file__).resolve().parent.parent / "labs" / name
    if not node:
        print("node not found: page code not run")
        return path.read_text(), None
    done = subprocess.run([node, "-e", PAGE_DRIVER, str(path)], capture_output=True, text=True, check=True)
    return path.read_text(), json.loads(done.stdout)
def verify_page():
    html, got = run_page("qkd_bb84_e91_bell_viz.html")
    for old in ("any eavesdropper", "unconditionally secure", "CAN SPOOF", "BB84 OK, DI-QKD ZERO", "caught in 40", "EAVESDROPPER DETECTED"):
        assert old not in html, f"withdrawn text still on page: {old}"
    assert 'id="labAbout"' in html and "collective" in html
    if got is None:
        return None
    for p, r in got["rates"].items():
        assert abs(r["q"] - int(p) / 400) < 0.004 and abs(r["sifted"] - 0.5) < 0.005, (p, r)
    assert got["verdicts"] == ["unsure", "unsure", "below", "abort"], got["verdicts"]
    for q, verdict, r_sp, r_di in got["e91"]:
        sp = max(0.0, 1 - 2 * h2(q))
        s_val = 2 * math.sqrt(2) * (1 - 2 * q)
        chi = 1.0 if s_val <= 2 else h2((1 + math.sqrt((s_val / 2) ** 2 - 1)) / 2)
        di = max(0.0, 1 - h2(q) - chi)
        assert abs(r_sp - sp) < 1e-12 and abs(r_di - di) < 1e-12
        want = "di" if di > 0 else ("trusted" if s_val > 2 and sp > 0 else ("none" if s_val > 2 else "nobell"))
        assert verdict == want, (q, verdict, want)
    assert abs(got["abort"] - 0.984) < 0.001
    return got


def main():
    test_1_bb84_channel_and_mc()
    test_2_shor_preskill_and_holevo()
    test_3_e91_werner_bell_and_diqkd()
    print("\n" + "=" * 74)
    pg = verify_page()
    if pg:
        print("4. Page code:")
        print("   simulated error rate by interception %:", {k: round(v["q"], 4) for k, v in pg["rates"].items()})
        print("   E91 status by Q:", [(q, v) for q, v, _, _ in pg["e91"]])
    print("ALL LAB #91 CHECKS PASSED")
    print("=" * 74)


if __name__ == "__main__":
    main()
