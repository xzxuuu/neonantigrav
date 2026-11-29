"""
Verification lab for Topological Phases of Matter (Bulk-Boundary Correspondence):
1. 1D Su-Schrieffer-Heeger (SSH) Chain:
   - Bloch winding number W in {0, 1} (origin outside vs inside d(k) circle)
   - Finite open-chain edge states & immunity to +/-30% chiral-symmetric bond disorder
2. 2D Qi-Wu-Zhang (QWZ) Chern Insulator:
   - Exact Fukui-Hatsugai-Suzuki gauge-invariant Chern number C in {-1, 0, +1}
   - Ribbon spectrum mid-gap chiral edge modes & opposite edge group velocities
"""
import json
import numpy as np

rng = np.random.default_rng(2016)

# ============================================================
# 1. 1D SSH TOPOLOGICAL INSULATOR
# ============================================================
def ssh_winding(v, w, nk=2000):
    ks = np.linspace(0, 2 * np.pi, nk, endpoint=False)
    z = v + w * np.exp(-1j * ks)
    ang = np.angle(z)
    d_ang = (np.roll(ang, -1) - ang + np.pi) % (2 * np.pi) - np.pi
    return float(np.sum(d_ang) / (2 * np.pi))

def ssh_open_chain(v, w, n_cells=20, disorder=0.0):
    N = 2 * n_cells
    H = np.zeros((N, N), dtype=np.float64)
    for c in range(n_cells):
        vc = v * (1.0 + disorder * rng.uniform(-1.0, 1.0))
        H[2 * c, 2 * c + 1] = vc
        H[2 * c + 1, 2 * c] = vc
        if c + 1 < n_cells:
            wc = w * (1.0 + disorder * rng.uniform(-1.0, 1.0))
            H[2 * c + 1, 2 * c + 2] = wc
            H[2 * c + 2, 2 * c + 1] = wc
    evals, evecs = np.linalg.eigh(H)
    idx_min = np.argsort(np.abs(evals))[:2]
    edge_E = [float(abs(evals[i])) for i in idx_min]
    # Fraction of probability on the outermost 4 sites (2 left + 2 right)
    edge_weight = float(np.mean([
        np.sum(np.abs(evecs[:4, i]) ** 2) + np.sum(np.abs(evecs[-4:, i]) ** 2)
        for i in idx_min
    ]))
    return {
        "v": v,
        "w": w,
        "disorder": disorder,
        "winding_W": round(abs(ssh_winding(v, w)), 6) if abs(v - w) > 1e-6 else "critical",
        "min_abs_E": float(f"{min(edge_E):.3e}"),
        "edge_4site_weight": round(edge_weight, 5),
    }

ssh_results = {
    "trivial_w0.5": ssh_open_chain(1.0, 0.5, disorder=0.0),
    "topological_w1.8_clean": ssh_open_chain(1.0, 1.8, disorder=0.0),
    "topological_w1.8_disorder_30pct": ssh_open_chain(1.0, 1.8, disorder=0.30),
}

# ============================================================
# 2. 2D QWZ CHERN INSULATOR
# ============================================================
def qwz_chern_fhs(m, nk=41):
    """Exact gauge-invariant Fukui-Hatsugai-Suzuki Chern number on nk x nk BZ torus."""
    ks = np.linspace(-np.pi, np.pi, nk, endpoint=False)
    # Lower band eigenstate |u_-(kx, ky)> at every grid point
    vecs = np.zeros((nk, nk, 2), dtype=np.complex128)
    for ix, kx in enumerate(ks):
        for iy, ky in enumerate(ks):
            dx = np.sin(kx)
            dy = np.sin(ky)
            dz = m + np.cos(kx) + np.cos(ky)
            H = np.array([[dz, dx - 1j * dy], [dx + 1j * dy, -dz]], dtype=np.complex128)
            _, ev = np.linalg.eigh(H)
            vecs[ix, iy] = ev[:, 0]

    total_flux = 0.0
    for ix in range(nk):
        ix1 = (ix + 1) % nk
        for iy in range(nk):
            iy1 = (iy + 1) % nk
            u1 = np.vdot(vecs[ix, iy], vecs[ix1, iy])
            u2 = np.vdot(vecs[ix1, iy], vecs[ix1, iy1])
            u3 = np.vdot(vecs[ix1, iy1], vecs[ix, iy1])
            u4 = np.vdot(vecs[ix, iy1], vecs[ix, iy])
            plaq = u1 * u2 * u3 * u4
            total_flux += np.angle(plaq)
    return float(total_flux / (2.0 * np.pi))

def qwz_ribbon_midgap(m, kx_probe, ny=16):
    """Diagonalize ny-row QWZ ribbon (periodic x, open y) at kx_probe and check edge velocity."""
    def H_ribbon(kx):
        N = 2 * ny
        H = np.zeros((N, N), dtype=np.complex128)
        sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
        sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
        sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
        onsite = np.sin(kx) * sx + (m + np.cos(kx)) * sz
        hop_y = 0.5 * sz - 0.5j * sy  # e^{i ky} coefficient: cos(ky)sz + sin(ky)sy
        for y in range(ny):
            H[2 * y:2 * y + 2, 2 * y:2 * y + 2] = onsite
            if y + 1 < ny:
                H[2 * y:2 * y + 2, 2 * (y + 1):2 * (y + 1) + 2] = hop_y
                H[2 * (y + 1):2 * (y + 1) + 2, 2 * y:2 * y + 2] = hop_y.conj().T
        return H

    evals, evecs = np.linalg.eigh(H_ribbon(kx_probe))
    # Find the 2 closest-to-zero states and compute their <y> and group velocity dE/dkx via Hellmann-Feynman
    dk = 1e-5
    dH_dk = (H_ribbon(kx_probe + dk) - H_ribbon(kx_probe - dk)) / (2 * dk)
    idx = np.argsort(np.abs(evals))[:2]
    modes = []
    ys = np.repeat(np.arange(ny), 2)
    for i in idx:
        psi = evecs[:, i]
        y_mean = float(np.sum((np.abs(psi) ** 2) * ys))
        vg = float(np.real(np.vdot(psi, dH_dk @ psi)))
        modes.append({
            "E": float(f"{evals[i]:.3e}"),
            "y_mean_of_0_to_15": round(y_mean, 3),
            "group_velocity_vg": round(vg, 4),
        })
    modes.sort(key=lambda d: d["y_mean_of_0_to_15"])
    return modes

qwz_chern_table = {
    f"m={m_val:+.1f}": round(qwz_chern_fhs(m_val), 8)
    for m_val in [-2.5, -1.0, +1.0, +2.5]
}

out = {
    "ssh_1d": ssh_results,
    "qwz_chern_numbers": qwz_chern_table,
    "qwz_ribbon_chiral_edges_m_minus1_at_kx0": qwz_ribbon_midgap(-1.0, 0.0),
    "qwz_ribbon_chiral_edges_m_plus1_at_kxpi": qwz_ribbon_midgap(+1.0, np.pi),
}
print(json.dumps(out, indent=2))

# Checks that can fail (the sign of the chain's winding is only an orientation convention)
assert abs(ssh_winding(1.0, 0.5)) < 1e-6 and abs(abs(ssh_winding(1.0, 1.8)) - 1.0) < 1e-6
assert abs(qwz_chern_fhs(-1.0) + 1) < 1e-6 and abs(qwz_chern_fhs(1.0) - 1) < 1e-6 and abs(qwz_chern_fhs(-2.4)) < 1e-6
print("Lab #19 checks passed")
