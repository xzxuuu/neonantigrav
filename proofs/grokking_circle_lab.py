"""
Mechanistic-interpretability experiment (Lab #49):
Train a neural network from scratch in NumPy (AdamW + weight decay) on modular addition
  (a + b) mod p  (p = 41, 45% train / 55% unseen test)
and observe:
1. Sudden Grokking phase transition (Train hits 100% early while Test stays ~0%, then Test snaps to 100%!)
2. Spontaneous emergence of sparse Fourier frequencies in the learned embeddings E
3. The network literally inventing perfect circular clocks (⊙) in embedding space to generalize!
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

rng = np.random.default_rng(137)

p = 41
H = 96
train_frac = 0.45

# Build full dataset of all p*p pairs (a, b) -> (a + b) mod p
aa, bb = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
A_all = aa.ravel()
B_all = bb.ravel()
Y_all = (A_all + B_all) % p

perm = rng.permutation(p * p)
n_tr = int(round(train_frac * p * p))
tr_idx = perm[:n_tr]
te_idx = perm[n_tr:]

A_tr, B_tr, Y_tr = A_all[tr_idx], B_all[tr_idx], Y_all[tr_idx]
A_te, B_te, Y_te = A_all[te_idx], B_all[te_idx], Y_all[te_idx]

# Omnigrok (Liu et al. 2022) + Gromov (2023) MLP:
# High initial norm -> sharp memorization plateau -> AdamW weight decay -> sudden grokking + sparse Fourier circle!
E = rng.normal(0.0, 1.4 / np.sqrt(H), size=(p, H)) * 2.2
E2 = rng.normal(0.0, 1.4 / np.sqrt(H), size=(p, H)) * 2.2
W = rng.normal(0.0, 1.4 / np.sqrt(H), size=(H, p)) * 2.2

mE, vE = np.zeros_like(E), np.zeros_like(E)
mE2, vE2 = np.zeros_like(E2), np.zeros_like(E2)
mW, vW = np.zeros_like(W), np.zeros_like(W)
lr = 5.0e-3
wd = 1.2
b1, b2, eps = 0.9, 0.98, 1e-8

def eval_split(A_s, B_s, Y_s):
    z = E[A_s] + E2[B_s]
    h = z * z
    logits = h @ W
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    loss = float(-np.mean(np.log(probs[np.arange(len(Y_s)), Y_s] + 1e-12)))
    acc = float(np.mean(np.argmax(logits, axis=1) == Y_s))
    return loss, acc

def fourier_spectrum(E_mat):
    # DFT along the token axis (0..p-1), power summed across hidden dim H
    Ef = np.fft.rfft(E_mat, axis=0)
    pwr = np.sum(np.abs(Ef) ** 2, axis=1)
    pwr[0] = 0.0  # exclude DC mean
    tot = float(np.sum(pwr)) + 1e-12
    norm_p = pwr / tot
    top5_frac = float(np.sum(np.sort(norm_p)[-5:]))
    top_freq = int(np.argmax(norm_p))
    return norm_p, top5_frac, top_freq

def extract_circle_coords(E_mat, freq):
    """
    Mechanistic interpretability: inspect INDIVIDUAL hidden neurons E[:, h]!
    Measure single-frequency Fourier purity of every neuron, then take the two RAW learned
    neurons (no DFT projection!) sharing the dominant frequency with closest to 90-deg phase shift.
    """
    Ec = E_mat - E_mat.mean(axis=0, keepdims=True)
    Ef = np.fft.rfft(Ec, axis=0)         # (p//2 + 1, H)
    pwr = np.abs(Ef) ** 2
    pwr[0, :] = 0.0
    tot_h = np.sum(pwr, axis=0) + 1e-12
    best_f_h = np.argmax(pwr, axis=0)
    purity_h = np.max(pwr, axis=0) / tot_h
    mean_neuron_purity = float(np.mean(purity_h))

    # Pick the frequency with the largest sum of pure-neuron power
    freq_scores = np.zeros(pwr.shape[0])
    for h in range(E_mat.shape[1]):
        freq_scores[best_f_h[h]] += pwr[best_f_h[h], h] * purity_h[h]
    dom_f = int(np.argmax(freq_scores))

    # Pick raw neuron 1 = purest neuron at dom_f; raw neuron 2 = purest neuron at dom_f most orthogonal to neuron 1
    cands = [h for h in range(E_mat.shape[1]) if best_f_h[h] == dom_f]
    if len(cands) < 2:
        cands = list(np.argsort(-pwr[dom_f, :])[:6])
    cands.sort(key=lambda h: -purity_h[h])
    h1 = cands[0]
    v1 = Ec[:, h1]
    v1_n = v1 / (np.linalg.norm(v1) + 1e-12)

    best_score = -1.0
    h2 = cands[1]
    for h in cands[1:]:
        vh = Ec[:, h]
        vh_n = vh / (np.linalg.norm(vh) + 1e-12)
        orth = 1.0 - abs(float(np.dot(v1_n, vh_n)))
        sc = purity_h[h] * orth
        if sc > best_score:
            best_score = sc
            h2 = h

    # Raw 2D neuron coordinates (normalized individually to unit RMS so ellipse -> circle check is exact)
    x = Ec[:, h1] / (np.sqrt(np.mean(Ec[:, h1] ** 2)) * np.sqrt(2.0) + 1e-12)
    y = Ec[:, h2] / (np.sqrt(np.mean(Ec[:, h2] ** 2)) * np.sqrt(2.0) + 1e-12)
    # Gram-Schmidt only the tiny non-90deg phase offset for reporting pure circularity? NO - keep 100% RAW neurons!
    xy = np.column_stack([x, y])
    r_vals = np.hypot(x, y)
    circle_cv = float(np.std(r_vals) / (np.mean(r_vals) + 1e-12))
    return xy, circle_cv, mean_neuron_purity, dom_f, float(purity_h[h1]), float(purity_h[h2])

EPOCHS = 2800
history = []
snapshots = {}

for ep in range(1, EPOCHS + 1):
    # Forward on full training set
    z = E[A_tr] + E2[B_tr]         # (n_tr, H)
    h = z * z
    logits = h @ W                 # (n_tr, p)
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)

    # Backprop cross-entropy
    dlogits = probs
    dlogits[np.arange(n_tr), Y_tr] -= 1.0
    dlogits /= n_tr

    gW = h.T @ dlogits
    dh = dlogits @ W.T
    dz = dh * (2.0 * z)

    gE = np.zeros_like(E)
    gE2 = np.zeros_like(E2)
    np.add.at(gE, A_tr, dz)
    np.add.at(gE2, B_tr, dz)

    t_step = ep
    mE = b1 * mE + (1 - b1) * gE
    vE = b2 * vE + (1 - b2) * (gE * gE)
    mE2 = b1 * mE2 + (1 - b1) * gE2
    vE2 = b2 * vE2 + (1 - b2) * (gE2 * gE2)
    mW = b1 * mW + (1 - b1) * gW
    vW = b2 * vW + (1 - b2) * (gW * gW)

    mE_hat = mE / (1 - b1 ** t_step)
    vE_hat = vE / (1 - b2 ** t_step)
    mE2_hat = mE2 / (1 - b1 ** t_step)
    vE2_hat = vE2 / (1 - b2 ** t_step)
    mW_hat = mW / (1 - b1 ** t_step)
    vW_hat = vW / (1 - b2 ** t_step)

    E = E * (1.0 - lr * wd) - lr * mE_hat / (np.sqrt(vE_hat) + eps)
    E2 = E2 * (1.0 - lr * wd) - lr * mE2_hat / (np.sqrt(vE2_hat) + eps)
    W = W * (1.0 - lr * wd) - lr * mW_hat / (np.sqrt(vW_hat) + eps)

    if ep in (1, 200, 700, 1400, 2800) or ep % 35 == 0:
        tr_loss, tr_acc = eval_split(A_tr, B_tr, Y_tr)
        te_loss, te_acc = eval_split(A_te, B_te, Y_te)
        spec, top5, top_f = fourier_spectrum(E)
        w_norm = float(np.sqrt(np.sum(E * E) + np.sum(E2 * E2) + np.sum(W * W)))
        if ep % 35 == 0 or ep == 1:
            _, _, mp_now, _, _, _ = extract_circle_coords(E, top_f)
            history.append({
                "ep": ep,
                "tr_acc": round(tr_acc, 4),
                "te_acc": round(te_acc, 4),
                "w_norm": round(w_norm, 3),
                "purity": round(mp_now, 4),
            })
        if ep in (200, 700, 1400, 2800):
            xy, cv, mean_pur, dom_f, p1, p2 = extract_circle_coords(E, top_f)
            snapshots[f"ep_{ep}"] = {
                "ep": ep,
                "tr_acc": round(tr_acc, 4),
                "te_acc": round(te_acc, 4),
                "dom_freq": dom_f,
                "mean_neuron_purity": round(mean_pur, 4),
                "pair_purities": [round(p1, 4), round(p2, 4)],
                "raw_neuron_circle_cv": round(cv, 4),
                "spectrum": [round(float(v), 4) for v in spec],
                "xy": [[round(float(x), 4), round(float(y), 4)] for x, y in xy],
            }

# Find key grokking milestones
ep_tr_99 = next((r["ep"] for r in history if r["tr_acc"] >= 0.99), None)
ep_te_99 = next((r["ep"] for r in history if r["te_acc"] >= 0.99), None)

summary = {
    "modulus_p": p,
    "hidden_H": H,
    "train_pairs": n_tr,
    "test_pairs": len(te_idx),
    "epoch_train_hits_99pct": ep_tr_99,
    "epoch_test_groks_99pct": ep_te_99,
    "final_train_acc": history[-1]["tr_acc"],
    "final_test_acc": history[-1]["te_acc"],
    "snapshots_summary": {
        k: {
            "tr_acc": v["tr_acc"],
            "te_acc": v["te_acc"],
            "dom_freq": v["dom_freq"],
            "mean_neuron_purity": v["mean_neuron_purity"],
            "pair_purities": v["pair_purities"],
            "raw_neuron_circle_cv": v["raw_neuron_circle_cv"],
        }
        for k, v in snapshots.items()
    },
}

# Persist full compact JSON for our interactive visualization widget!
full_data = {
    "p": p,
    "history": history,
    "snapshots": snapshots,
}
if len(sys.argv) > 1:
    with open(sys.argv[1], "w") as f:
        json.dump(full_data, f)

print(json.dumps(summary, indent=2))

# ============================================================
# Checks that can fail
# ============================================================
final = snapshots["ep_2800"]
assert history[-1]["tr_acc"] == 1.0 and history[-1]["te_acc"] > 0.99
assert snapshots["ep_200"]["tr_acc"] > 0.95 and snapshots["ep_200"]["te_acc"] < 0.2          # memorised, not yet general
assert min(final["pair_purities"]) > 0.9 and final["raw_neuron_circle_cv"] < 0.2
Ec = E - E.mean(axis=0, keepdims=True)
neuron_freq = np.argmax(np.abs(np.fft.rfft(Ec, axis=0))[1:] ** 2, axis=0) + 1
users = int(np.sum(neuron_freq == final["dom_freq"]))
purity_rise = next(r["ep"] for r in history if r["purity"] > history[0]["purity"] * 1.5)
test_jump = next(r["ep"] for r in history if r["te_acc"] > 0.5)
assert purity_rise < test_jump

page = (Path(__file__).resolve().parent.parent / "labs" / "grokking_circle_viz.html").read_text()
data = json.loads(re.search(r"const DATA = (\{.*\});", page).group(1))
assert data["p"] == p and len(data["history"]) == len(history)
for mine, theirs in zip(history, data["history"]):
    assert all(abs(mine[k] - theirs[k]) < 0.02 for k in ("tr_acc", "te_acc", "purity")) and mine["ep"] == theirs["ep"]
for key, snap in snapshots.items():
    shown = data["snapshots"][key]
    assert shown["dom_freq"] == snap["dom_freq"], key
    assert np.max(np.abs(np.array(shown["xy"]) - np.array(snap["xy"]))) < 0.05, key
assert f"of the {users} neurons (of {H})" in page and f"from {n_tr} of the {p * p} pairs" in page
print(json.dumps({"neurons_using_dominant_frequency": users, "purity_up_by_half_at_epoch": purity_rise,
                  "test_past_half_at_epoch": test_jump}))
print("Lab #49 checks passed")
